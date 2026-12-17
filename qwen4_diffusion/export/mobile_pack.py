"""Mobile compression and ABI validation for Qwen4 Hybrid Block-Diffusion.

Responsibilities
----------------
* Reference Q4_0 quantization (18 bytes / 32 weights: fp16 scale + 16 nibbles)
  and dequantization with the GGML nibble mapping ``(v - 8) * scale``.
* Flatten and zero-pad LoRA tensors to 32-weight boundaries, store them as
  Q4_0 raw tensors in a GGUF v3 LoRA adapter via GGUFWriter, and preserve the
  original tensor shapes in metadata.
* Generate the selective IQ4_XS / IQ2_S re-quantization manifest for the
  40-layer x 256-expert Qwen4 MoE anatomy, with 82 MB target reporting.
* Compile and run a C99 probe against ``include/qwen4_diffusion_abi.h`` and
  compare every struct size/field offset and known constant against a Python
  mirror (or report a deferral when the header has not landed yet).
* ``--dry-run`` builds a tiny adapter, writes + parses the GGUF adapter, emits
  the manifest and ABI report, and prints a JSON summary without network use.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Shared defaults (mirrors qwen4_diffusion constants, safe without package)
# ---------------------------------------------------------------------------

Q4_0_BLOCK_WEIGHTS = 32
Q4_0_BLOCK_BYTES = 18
Q8_0_BLOCK_WEIGHTS = 32
Q8_0_BLOCK_BYTES = 34
IQ3_XXS_BLOCK_WEIGHTS = 256
IQ3_XXS_BLOCK_BYTES = 98
IQ4_XS_BLOCK_WEIGHTS = 256
IQ4_XS_BLOCK_BYTES = 136
IQ2_S_BLOCK_WEIGHTS = 256
IQ2_S_BLOCK_BYTES = 82

QWEN4_TOTAL_LAYERS = 40
QWEN4_DELTANET_LAYERS = 30
QWEN4_SPARSE_ATTN_LAYERS = 10
QWEN4_BLOCK_SIZE = 16
QWEN4_ROUTED_EXPERTS = 256
QWEN4_TOP_K = 8
QWEN4_MTP_DRAFT_TOKENS = 3
QWEN4_PLE_PAGE_BYTES = 4096
QWEN4_PLE_TABLE_BYTES = 21_760_000_000
QWEN4_TARGET_MB = 82.0
TARGET_TOLERANCE = 0.15
ABI_VERSION = 0x04000000
ABI_MAGIC = 0x34574E51

try:
    from qwen4_diffusion import __version__ as PACKAGE_VERSION  # type: ignore
except Exception:
    PACKAGE_VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# Q4_0 reference quantization
# ---------------------------------------------------------------------------


def quantize_q4_0(values: Any) -> bytes:
    """Quantize a flat float vector to GGML Q4_0 blocks (18 bytes / 32 weights).

    Each block stores a little-endian fp16 scale (signed according to the
    extremal value, matching llama.cpp's GGML layout) plus 16 packed bytes of
    nibbles: low nibble = weight j, high nibble = weight j + 16, mapping back
    through ``(nibble - 8) * scale``.
    """

    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size % Q4_0_BLOCK_WEIGHTS != 0:
        raise ValueError(
            f"Q4_0 requires a multiple of {Q4_0_BLOCK_WEIGHTS} values; got {arr.size}"
        )
    if arr.size == 0:
        return b""
    n_blocks = arr.size // Q4_0_BLOCK_WEIGHTS
    blocks = arr.reshape(n_blocks, Q4_0_BLOCK_WEIGHTS).astype(np.float32)
    abs_blocks = np.abs(blocks)
    extreme_indices = np.argmax(abs_blocks, axis=1)
    row_indices = np.arange(n_blocks)
    extreme_values = blocks[row_indices, extreme_indices]
    # Standard GGML Q4_0: d = max / -8 where max is the signed extremum.
    scales_f32 = extreme_values / -8.0
    scales_fp16 = scales_f32.astype(np.float16)
    stored_scales = scales_fp16.astype(np.float32)
    inverse = np.zeros_like(stored_scales)
    nonzero = stored_scales != 0.0
    inverse[nonzero] = 1.0 / stored_scales[nonzero]
    scaled = blocks * inverse[:, None] + 8.5
    nibbles = np.floor(scaled).astype(np.int32)
    nibbles = np.clip(nibbles, 0, 15).astype(np.uint8)
    low = nibbles[:, :16]
    high = nibbles[:, 16:]
    packed_nibbles = (low | (high << np.uint8(4))).astype(np.uint8)
    out = np.empty((n_blocks, Q4_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = np.frombuffer(
        scales_fp16.astype("<f2").tobytes(), dtype=np.uint8
    ).reshape(n_blocks, 2)
    out[:, 2:] = packed_nibbles
    return out.tobytes()


def dequantize_q4_0(packed: Any, n: int) -> np.ndarray:
    """Dequantize ``packed`` Q4_0 bytes into ``n`` float32 values."""

    n_int = int(n)
    if n_int < 0 or n_int % Q4_0_BLOCK_WEIGHTS != 0:
        raise ValueError(
            f"Q4_0 dequantize expects n multiple of {Q4_0_BLOCK_WEIGHTS}; got {n_int}"
        )
    data = bytes(packed)
    n_blocks = n_int // Q4_0_BLOCK_WEIGHTS
    expected = n_blocks * Q4_0_BLOCK_BYTES
    if len(data) != expected:
        raise ValueError(
            f"Q4_0 packed byte length mismatch: expected {expected}, got {len(data)}"
        )
    if n_blocks == 0:
        return np.empty(0, dtype=np.float32)
    raw = np.frombuffer(data, dtype=np.uint8).reshape(n_blocks, Q4_0_BLOCK_BYTES)
    scales = (
        raw[:, :2]
        .copy()
        .view("<f2")
        .reshape(-1)
        .astype(np.float32)
    )
    nibbles = raw[:, 2:]
    low = nibbles & np.uint8(0x0F)
    high = nibbles >> np.uint8(4)
    q = np.concatenate([low, high], axis=1).astype(np.float32)
    values = (q - 8.0) * scales[:, None]
    return values.reshape(-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Minimal valid GGUF v3 writer / reader fallback
# ---------------------------------------------------------------------------

_GGML_TYPE_IDS: Dict[str, int] = {
    "F32": 0,
    "F16": 1,
    "Q4_0": 2,
    "Q4_1": 3,
    "Q5_0": 6,
    "Q5_1": 7,
    "Q8_0": 8,
    "Q8_1": 9,
    "Q2_K": 10,
    "Q3_K": 11,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "Q8_K": 15,
    "IQ2_XXS": 16,
    "IQ2_XS": 17,
    "IQ3_XXS": 18,
    "IQ1_S": 19,
    "IQ4_NL": 20,
    "IQ3_S": 21,
    "IQ2_S": 22,
    "IQ4_XS": 23,
    "I8": 24,
    "I16": 25,
    "I32": 26,
    "I64": 27,
    "F64": 28,
    "IQ1_M": 29,
    "BF16": 30,
}
_GGML_TYPE_NAMES: Dict[int, str] = {v: k for k, v in _GGML_TYPE_IDS.items()}

_GGUF_UINT8 = 0
_GGUF_INT8 = 1
_GGUF_UINT16 = 2
_GGUF_INT16 = 3
_GGUF_UINT32 = 4
_GGUF_INT32 = 5
_GGUF_FLOAT32 = 6
_GGUF_BOOL = 7
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT64 = 10
_GGUF_INT64 = 11
_GGUF_FLOAT64 = 12


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _encode_gguf_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _gguf_type_for_value(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        return _GGUF_BOOL
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if 0 <= iv <= 0xFFFFFFFF:
            return _GGUF_UINT32
        if 0 <= iv <= 0xFFFFFFFFFFFFFFFF:
            return _GGUF_UINT64
        return _GGUF_INT64
    if isinstance(value, (float, np.floating)):
        return _GGUF_FLOAT32
    if isinstance(value, str):
        return _GGUF_STRING
    if isinstance(value, (list, tuple)):
        return _GGUF_ARRAY
    raise TypeError(f"Unsupported GGUF metadata value type: {type(value)!r}")


def _encode_gguf_value(value: Any, value_type: Optional[int] = None) -> bytes:
    if isinstance(value, np.generic):
        value = value.item()
    vtype = value_type if value_type is not None else _gguf_type_for_value(value)
    if vtype == _GGUF_UINT8:
        return struct.pack("<B", int(value))
    if vtype == _GGUF_INT8:
        return struct.pack("<b", int(value))
    if vtype == _GGUF_UINT16:
        return struct.pack("<H", int(value))
    if vtype == _GGUF_INT16:
        return struct.pack("<h", int(value))
    if vtype == _GGUF_UINT32:
        return struct.pack("<I", int(value))
    if vtype == _GGUF_INT32:
        return struct.pack("<i", int(value))
    if vtype == _GGUF_FLOAT32:
        return struct.pack("<f", float(value))
    if vtype == _GGUF_BOOL:
        return struct.pack("<?", bool(value))
    if vtype == _GGUF_STRING:
        return _encode_gguf_string(str(value))
    if vtype == _GGUF_UINT64:
        return struct.pack("<Q", int(value))
    if vtype == _GGUF_INT64:
        return struct.pack("<q", int(value))
    if vtype == _GGUF_FLOAT64:
        return struct.pack("<d", float(value))
    if vtype == _GGUF_ARRAY:
        seq = list(value)
        if seq:
            element_type = _gguf_type_for_value(seq[0])
            if element_type == _GGUF_ARRAY:
                raise TypeError("Nested GGUF metadata arrays are not supported")
        else:
            element_type = _GGUF_UINT32
        payload = bytearray()
        payload.extend(struct.pack("<IQ", element_type, len(seq)))
        for item in seq:
            payload.extend(_encode_gguf_value(item, element_type))
        return bytes(payload)
    raise ValueError(f"Unknown GGUF value type id: {vtype}")


def _decode_gguf_value(buf: memoryview, offset: int, vtype: int) -> Tuple[Any, int]:
    if vtype == _GGUF_UINT8:
        return struct.unpack_from("<B", buf, offset)[0], offset + 1
    if vtype == _GGUF_INT8:
        return struct.unpack_from("<b", buf, offset)[0], offset + 1
    if vtype == _GGUF_UINT16:
        return struct.unpack_from("<H", buf, offset)[0], offset + 2
    if vtype == _GGUF_INT16:
        return struct.unpack_from("<h", buf, offset)[0], offset + 2
    if vtype == _GGUF_UINT32:
        return struct.unpack_from("<I", buf, offset)[0], offset + 4
    if vtype == _GGUF_INT32:
        return struct.unpack_from("<i", buf, offset)[0], offset + 4
    if vtype == _GGUF_FLOAT32:
        return struct.unpack_from("<f", buf, offset)[0], offset + 4
    if vtype == _GGUF_BOOL:
        return bool(struct.unpack_from("<?", buf, offset)[0]), offset + 1
    if vtype == _GGUF_UINT64:
        return struct.unpack_from("<Q", buf, offset)[0], offset + 8
    if vtype == _GGUF_INT64:
        return struct.unpack_from("<q", buf, offset)[0], offset + 8
    if vtype == _GGUF_FLOAT64:
        return struct.unpack_from("<d", buf, offset)[0], offset + 8
    if vtype == _GGUF_STRING:
        length = struct.unpack_from("<Q", buf, offset)[0]
        start = offset + 8
        end = start + length
        return bytes(buf[start:end]).decode("utf-8", errors="replace"), end
    if vtype == _GGUF_ARRAY:
        element_type, count = struct.unpack_from("<IQ", buf, offset)
        cursor = offset + 12
        values: List[Any] = []
        for _ in range(int(count)):
            item, cursor = _decode_gguf_value(buf, cursor, element_type)
            values.append(item)
        return values, cursor
    raise ValueError(f"Unknown GGUF metadata value type id: {vtype}")


class _FallbackGGUFWriter:
    """Small but complete GGUF v3 writer used when qwen4 io is unavailable."""

    def __init__(self, path: Any, alignment: int = 32) -> None:
        self.path = Path(path)
        self.alignment = int(alignment)
        self._metadata: Dict[str, Any] = {}
        self._tensors: List[Tuple[str, List[int], int, bytes]] = []

    def add_metadata(self, key: str, value: Any) -> None:
        self._metadata[str(key)] = value

    def add_tensor(self, name: str, array: Any, qtype: str = "F32") -> None:
        arr = np.asarray(array)
        qtype_upper = str(qtype).upper()
        if qtype_upper == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif qtype_upper == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif qtype_upper == "Q4_0":
            raw = quantize_q4_0(arr.reshape(-1))
        else:
            raise ValueError(f"add_tensor does not support qtype {qtype!r}")
        self.add_raw_tensor(name, list(arr.shape), qtype_upper, raw)

    def add_raw_tensor(
        self, name: str, shape: Sequence[int], qtype: Any, raw_bytes: Any
    ) -> None:
        normalized_shape = [int(dim) for dim in shape]
        if not normalized_shape:
            raise ValueError(f"Tensor {name!r} requires at least one dimension")
        if isinstance(qtype, str):
            type_name = qtype.upper()
            if type_name not in _GGML_TYPE_IDS:
                raise ValueError(f"Unsupported GGUF qtype: {qtype!r}")
            type_id = _GGML_TYPE_IDS[type_name]
        else:
            type_id = int(qtype)
        if type_id == _GGML_TYPE_IDS["Q4_0"]:
            n_elements = int(math.prod(normalized_shape))
            if n_elements % Q4_0_BLOCK_WEIGHTS != 0:
                raise ValueError(
                    f"Q4_0 tensor {name!r} element count {n_elements} not a multiple of 32"
                )
            expected = (n_elements // Q4_0_BLOCK_WEIGHTS) * Q4_0_BLOCK_BYTES
            if len(raw_bytes) != expected:
                raise ValueError(
                    f"Q4_0 tensor {name!r} expects {expected} bytes, got {len(raw_bytes)}"
                )
        self._tensors.append(
            (str(name), normalized_shape, int(type_id), bytes(raw_bytes))
        )

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(self._metadata)
        if "general.alignment" not in metadata:
            metadata["general.alignment"] = int(self.alignment)
        alignment = int(metadata.get("general.alignment", self.alignment))
        if alignment < 1:
            raise ValueError("GGUF alignment must be >= 1")

        offsets: List[int] = []
        cursor = 0
        for _name, _shape, _type_id, data in self._tensors:
            cursor = _align_up(cursor, alignment)
            offsets.append(cursor)
            cursor += len(data)

        buffer = bytearray()
        buffer.extend(b"GGUF")
        buffer.extend(struct.pack("<IQQ", 3, len(self._tensors), len(metadata)))
        for key, value in metadata.items():
            buffer.extend(_encode_gguf_string(key))
            vtype = _gguf_type_for_value(value)
            buffer.extend(struct.pack("<I", vtype))
            buffer.extend(_encode_gguf_value(value, vtype))
        for (name, shape, type_id, _data), offset in zip(self._tensors, offsets):
            buffer.extend(_encode_gguf_string(name))
            buffer.extend(struct.pack("<I", len(shape)))
            for dim in shape:
                buffer.extend(struct.pack("<Q", int(dim)))
            buffer.extend(struct.pack("<IQ", int(type_id), int(offset)))
        while len(buffer) % alignment != 0:
            buffer.append(0)
        data_start = len(buffer)
        for (name, shape, type_id, data), offset in zip(self._tensors, offsets):
            _ = name, shape, type_id
            target = data_start + offset
            if len(buffer) < target:
                buffer.extend(b"\x00" * (target - len(buffer)))
            buffer.extend(data)
        self.path.write_bytes(bytes(buffer))


@dataclass
class _FallbackTensorInfo:
    name: str
    shape: Tuple[int, ...]
    qtype: str
    ggml_type_id: int
    offset: int
    n_elements: int
    n_bytes: int
    absolute_offset: int = 0


def _ggml_type_nbytes(type_id: int, n_elements: int) -> Optional[int]:
    if type_id == 0:
        return n_elements * 4
    if type_id == 1:
        return n_elements * 2
    if type_id == 2:
        return (n_elements // 32) * 18 if n_elements % 32 == 0 else None
    if type_id == 8:
        return (n_elements // 32) * 34 if n_elements % 32 == 0 else None
    if type_id == 18:
        return (n_elements // 256) * 98 if n_elements % 256 == 0 else None
    if type_id == 22:
        return (n_elements // 256) * 82 if n_elements % 256 == 0 else None
    if type_id == 23:
        return (n_elements // 256) * 136 if n_elements % 256 == 0 else None
    if type_id == 30:
        return n_elements * 2
    if type_id == 28:
        return n_elements * 8
    return None


class _FallbackGGUFReader:
    """Memory-mapped GGUF v3 reader fallback with the Slice-1 reader API."""

    def __init__(self, path: Any) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._view = memoryview(self._mm)
        try:
            self._parse()
        except Exception:
            self.close()
            raise

    def _parse(self) -> None:
        view = self._view
        if len(view) < 24:
            raise ValueError("GGUF file too short")
        magic = bytes(view[:4])
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic: {magic!r}")
        version, tensor_count, kv_count = struct.unpack_from("<IQQ", view, 4)
        if version != 3:
            raise ValueError(f"Unsupported GGUF version: {version}")
        self.version = int(version)
        cursor = 24
        metadata: Dict[str, Any] = {}
        for _ in range(int(kv_count)):
            key_len = struct.unpack_from("<Q", view, cursor)[0]
            cursor += 8
            key = bytes(view[cursor : cursor + key_len]).decode("utf-8", errors="replace")
            cursor += int(key_len)
            vtype = struct.unpack_from("<I", view, cursor)[0]
            cursor += 4
            value, cursor = _decode_gguf_value(view, cursor, int(vtype))
            metadata[key] = value
        alignment_raw = metadata.get("general.alignment", 32)
        self.alignment = int(alignment_raw) if isinstance(alignment_raw, (int, float)) else 32
        self.metadata = metadata
        raw_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(int(tensor_count)):
            name_len = struct.unpack_from("<Q", view, cursor)[0]
            cursor += 8
            name = bytes(view[cursor : cursor + name_len]).decode("utf-8", errors="replace")
            cursor += int(name_len)
            n_dims = struct.unpack_from("<I", view, cursor)[0]
            cursor += 4
            dims = []
            for _dim in range(int(n_dims)):
                dims.append(struct.unpack_from("<Q", view, cursor)[0])
                cursor += 8
            type_id, offset = struct.unpack_from("<IQ", view, cursor)
            cursor += 12
            raw_infos.append((name, tuple(int(d) for d in dims), int(type_id), int(offset)))
        self.data_offset = _align_up(cursor, self.alignment)
        self.tensor_count = int(tensor_count)
        self.tensors: Dict[str, _FallbackTensorInfo] = {}
        for index, (name, shape, type_id, offset) in enumerate(raw_infos):
            n_elements = int(math.prod(shape)) if shape else 1
            n_bytes = _ggml_type_nbytes(type_id, n_elements)
            if n_bytes is None:
                if index + 1 < len(raw_infos):
                    n_bytes = raw_infos[index + 1][3] - offset
                else:
                    n_bytes = len(view) - (self.data_offset + offset)
            info = _FallbackTensorInfo(
                name=name,
                shape=shape,
                qtype=_GGML_TYPE_NAMES.get(type_id, f"UNKNOWN_{type_id}"),
                ggml_type_id=type_id,
                offset=offset,
                n_elements=n_elements,
                n_bytes=int(n_bytes),
                absolute_offset=self.data_offset + offset,
            )
            self.tensors[name] = info

    def tensor_info(self, name: str) -> _FallbackTensorInfo:
        return self.tensors[name]

    def tensor_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = info.absolute_offset
        end = start + info.n_bytes
        return self._view[start:end]

    def summary(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "version": int(getattr(self, "version", 3)),
            "alignment": int(self.alignment),
            "data_offset": int(self.data_offset),
            "tensor_count": int(len(self.tensors)),
            "metadata_count": int(len(self.metadata)),
            "tensors": {
                name: {
                    "shape": list(info.shape),
                    "qtype": info.qtype,
                    "ggml_type_id": int(info.ggml_type_id),
                    "n_elements": int(info.n_elements),
                    "n_bytes": int(info.n_bytes),
                }
                for name, info in self.tensors.items()
            },
        }

    def validate_qwen4_anatomy(self) -> Dict[str, Any]:
        return {
            "tensor_count": int(len(self.tensors)),
            "metadata_keys": sorted(str(key) for key in self.metadata.keys()),
        }

    def close(self) -> None:
        if getattr(self, "_view", None) is not None:
            try:
                self._view.release()
            except Exception:
                self._view = self._view
            self._view = None
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except Exception:
                self._mm = self._mm
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            try:
                self._fh.close()
            except Exception:
                self._fh = self._fh
            self._fh = None

    def __enter__(self) -> "_FallbackGGUFReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = exc_type, exc, tb
        self.close()


def _resolve_gguf_backend() -> Tuple[Any, Any, str]:
    try:
        from qwen4_diffusion.io.gguf_reader import (  # type: ignore
            GGUFReader,
            GGUFWriter,
        )

        return GGUFWriter, GGUFReader, "qwen4_diffusion.io.gguf_reader"
    except Exception as exc:
        _ = exc
        return _FallbackGGUFWriter, _FallbackGGUFReader, "internal_gguf_fallback"


def _safe_jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _safe_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# Config / model fallbacks
# ---------------------------------------------------------------------------


@dataclass
class _FallbackConfig:
    vocab_size: int = 151936
    hidden_size: int = 2048
    num_hidden_layers: int = QWEN4_TOTAL_LAYERS
    block_size: int = QWEN4_BLOCK_SIZE
    num_routed_experts: int = QWEN4_ROUTED_EXPERTS
    num_experts_per_tok: int = QWEN4_TOP_K
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    deltanet_num_heads: int = 16
    deltanet_key_dim: int = 128
    deltanet_value_dim: int = 128
    deltanet_conv_kernel: int = 4
    lora_rank: int = 32
    lora_alpha: int = 64
    mtp_draft_tokens: int = QWEN4_MTP_DRAFT_TOKENS
    ple_row_bytes: int = QWEN4_PLE_PAGE_BYTES
    ple_cache_bytes: int = 512 * 1024 * 1024
    gsq_grid_id: str = "qwen4-iq3xxs-gumbel-v1"

    def layer_kind(self, idx: int) -> str:
        return "sparse_attention" if idx % 4 == 3 else "deltanet"

    @property
    def num_sparse_attention_layers(self) -> int:
        return sum(1 for idx in range(self.num_hidden_layers) if self.layer_kind(idx) == "sparse_attention")

    @property
    def num_deltanet_layers(self) -> int:
        return self.num_hidden_layers - self.num_sparse_attention_layers

    @classmethod
    def tiny(cls, num_hidden_layers: int = QWEN4_TOTAL_LAYERS) -> "_FallbackConfig":
        return cls(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=int(num_hidden_layers),
            block_size=16,
            num_routed_experts=256,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            deltanet_num_heads=4,
            deltanet_key_dim=8,
            deltanet_value_dim=8,
            deltanet_conv_kernel=4,
            lora_rank=32,
            lora_alpha=64,
            mtp_draft_tokens=3,
            ple_row_bytes=4096,
            ple_cache_bytes=1 << 20,
        )


def _config_summary(config: Any) -> Dict[str, Any]:
    fields = [
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "block_size",
        "num_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "deltanet_num_heads",
        "deltanet_key_dim",
        "deltanet_value_dim",
        "deltanet_conv_kernel",
        "lora_rank",
        "lora_alpha",
        "mtp_draft_tokens",
        "ple_row_bytes",
        "ple_cache_bytes",
        "gsq_grid_id",
    ]
    result: Dict[str, Any] = {}
    for name in fields:
        value = getattr(config, name, None)
        if isinstance(value, np.generic):
            value = value.item()
        if value is not None:
            result[name] = value
    return _safe_jsonable(result)


def _layer_kind(config: Any, layer_idx: int) -> str:
    method = getattr(config, "layer_kind", None)
    if callable(method):
        try:
            return str(method(layer_idx))
        except Exception as exc:
            _ = exc
    return "sparse_attention" if layer_idx % 4 == 3 else "deltanet"


def _num_layers(config: Any) -> int:
    return int(getattr(config, "num_hidden_layers", QWEN4_TOTAL_LAYERS))


def _num_experts(config: Any) -> int:
    return int(getattr(config, "num_routed_experts", QWEN4_ROUTED_EXPERTS))


def _build_synthetic_adapter_state(config: Any, seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    state: Dict[str, np.ndarray] = {}
    hidden = int(getattr(config, "hidden_size", 32))
    rank = int(getattr(config, "lora_rank", 32))
    inter = int(getattr(config, "shared_expert_intermediate_size", 8))
    experts = int(getattr(config, "num_routed_experts", 256))
    heads = int(getattr(config, "num_attention_heads", 4))
    kv_heads = int(getattr(config, "num_key_value_heads", 2))
    head_dim = int(getattr(config, "head_dim", 8))
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim

    def add(name: str, rows: int, cols: int) -> None:
        state[name] = (
            rng.standard_normal((int(rows), int(cols))).astype(np.float32) * 0.02
        )

    for layer in range(_num_layers(config)):
        if _layer_kind(config, layer) == "sparse_attention":
            for projection, in_dim, out_dim in (
                ("q", hidden, q_out),
                ("k", hidden, kv_out),
                ("v", hidden, kv_out),
                ("o", q_out, hidden),
            ):
                add(f"blk.{layer}.attn.{projection}.lora_A", rank, in_dim)
                add(f"blk.{layer}.attn.{projection}.lora_B", out_dim, rank)
        for projection in ("gate", "up"):
            add(f"blk.{layer}.moe.shared.{projection}.lora_A", rank, hidden)
            add(f"blk.{layer}.moe.shared.{projection}.lora_B", inter, rank)
        add(f"blk.{layer}.moe.shared.down.lora_A", rank, inter)
        add(f"blk.{layer}.moe.shared.down.lora_B", hidden, rank)
        add(f"blk.{layer}.moe.router.lora_A", rank, hidden)
        add(f"blk.{layer}.moe.router.lora_B", experts, rank)
    return state


def _load_config_and_adapter(
    *, dry_run: bool, seed: int = 0
) -> Tuple[Any, Dict[str, np.ndarray], str, str]:
    config_cls = None
    model_cls = None
    note_parts: List[str] = []
    try:
        from qwen4_diffusion import Qwen4Config as config_cls  # type: ignore
    except Exception as exc:
        config_cls = None
        note_parts.append(f"config import: {type(exc).__name__}")
    try:
        from qwen4_diffusion.model.qwen4_hybrid import (  # type: ignore
            Qwen4HybridModel as model_cls,
        )
    except Exception as exc:
        model_cls = None
        note_parts.append(f"model import: {type(exc).__name__}")

    if dry_run and config_cls is not None and model_cls is not None:
        try:
            config = config_cls.tiny()
            model = model_cls(config, backend="numpy", seed=int(seed), synthetic=True)
            state = model.trainable_state_numpy()
            if not state:
                raise ValueError("trainable_state_numpy() returned no tensors")
            normalized = {
                str(name): np.asarray(value, dtype=np.float32)
                for name, value in dict(state).items()
            }
            return config, normalized, "qwen4_hybrid_model", "ok"
        except Exception as exc:
            note_parts.append(f"model construct: {type(exc).__name__}: {str(exc)[:160]}")

    if dry_run:
        config = _FallbackConfig.tiny()
        state = _build_synthetic_adapter_state(config, seed=seed)
        note = "; ".join(note_parts) if note_parts else "sibling model unavailable"
        return config, state, "synthetic_fallback", note

    if config_cls is not None:
        try:
            config = config_cls()
        except Exception as exc:
            note_parts.append(f"full config: {type(exc).__name__}")
            config = _FallbackConfig()
    else:
        config = _FallbackConfig()
    return config, {}, "config_only", "; ".join(note_parts) if note_parts else "ok"


def _load_adapter_file(path: Path) -> Dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {
                str(name): np.asarray(archive[name])
                for name in archive.files
            }
    if suffix == ".safetensors":
        return _load_safetensors_numpy(path)
    raise ValueError(f"Unsupported adapter format: {path.suffix!r} (expected .npz or .safetensors)")


def _load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("safetensors file too short")
    header_len = struct.unpack_from("<Q", data, 0)[0]
    header_end = 8 + header_len
    header = json.loads(data[8:header_end].decode("utf-8"))
    dtype_map = {
        "F32": "<f4",
        "F16": "<f2",
        "BF16": "<u2",
        "F64": "<f8",
        "I64": "<i8",
        "I32": "<i4",
        "I16": "<i2",
        "I8": "i1",
        "U8": "u1",
        "BOOL": "u1",
    }
    tensors: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype_name = str(info.get("dtype", "F32")).upper()
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for {name!r}")
        shape = [int(dim) for dim in info.get("shape", [])]
        start, end = [int(x) for x in info.get("data_offsets", [0, 0])]
        raw = data[header_end + start : header_end + end]
        if dtype_name == "BF16":
            raw_f16 = np.frombuffer(raw, dtype="<u2").astype(np.uint16)
            arr = (raw_f16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        else:
            arr = np.frombuffer(raw, dtype=dtype_map[dtype_name]).reshape(shape).copy()
        tensors[str(name)] = arr
    return tensors


# ---------------------------------------------------------------------------
# LoRA GGUF packing and verification
# ---------------------------------------------------------------------------


def _prepare_lora_records(
    adapter_tensors: Dict[str, np.ndarray]
) -> Tuple[List[Dict[str, Any]], Dict[str, List[int]], int]:
    records: List[Dict[str, Any]] = []
    original_shapes: Dict[str, List[int]] = {}
    total_raw_bytes = 0
    for name in sorted(adapter_tensors.keys()):
        tensor = np.asarray(adapter_tensors[name], dtype=np.float32)
        original_shape = [int(dim) for dim in tensor.shape]
        flat = tensor.reshape(-1)
        padded_len = int(math.ceil(flat.size / Q4_0_BLOCK_WEIGHTS) * Q4_0_BLOCK_WEIGHTS)
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[: flat.size] = flat
        quant_bytes = quantize_q4_0(padded)
        original_shapes[name] = original_shape
        total_raw_bytes += len(quant_bytes)
        records.append(
            {
                "name": name,
                "original_shape": original_shape,
                "original_size": int(flat.size),
                "padded": int(padded_len),
                "quant_bytes": quant_bytes,
                "original_flat": padded,
            }
        )
    return records, original_shapes, total_raw_bytes


def write_lora_gguf(
    adapter_tensors: Dict[str, np.ndarray],
    out_path: Path,
    version: str,
    config: Any,
    *,
    target_mb: float = QWEN4_TARGET_MB,
    alignment: int = 32,
    writer_cls: Any = None,
) -> Dict[str, Any]:
    if writer_cls is None:
        writer_cls, _reader_cls, _backend = _resolve_gguf_backend()
        backend_source = _backend
    else:
        backend_source = getattr(writer_cls, "__module__", "external")
    records, original_shapes, total_raw_bytes = _prepare_lora_records(adapter_tensors)
    writer = writer_cls(str(out_path), alignment=int(alignment))
    config_json = _config_summary(config)
    padded_sizes = {record["name"]: record["padded"] for record in records}
    tensor_names = [record["name"] for record in records]

    metadata: Dict[str, Any] = {
        "general.type": "adapter",
        "general.architecture": "qwen4",
        "general.name": f"qwen4-diffusion-lora-{version}",
        "adapter.type": "lora",
        "adapter.lora.alpha": float(getattr(config, "lora_alpha", 64)),
        "adapter.lora.rank": int(getattr(config, "lora_rank", 32)),
        "qwen4.adapter.version": str(version),
        "qwen4.adapter.tensor_count": int(len(records)),
        "qwen4.adapter.quantization": "Q4_0",
        "qwen4.adapter.block_weights": Q4_0_BLOCK_WEIGHTS,
        "qwen4.adapter.block_bytes": Q4_0_BLOCK_BYTES,
        "qwen4.adapter.lora_bytes": int(total_raw_bytes),
        "qwen4.adapter.target_bytes": int(round(target_mb * 1024 * 1024)),
        "qwen4.lora.original_shapes": json.dumps(
            original_shapes, sort_keys=True, separators=(",", ":")
        ),
        "qwen4.lora.padded_sizes": json.dumps(
            padded_sizes, sort_keys=True, separators=(",", ":")
        ),
        "qwen4.lora.tensor_names": json.dumps(
            tensor_names, separators=(",", ":")
        ),
        "qwen4.config": json.dumps(config_json, sort_keys=True, separators=(",", ":")),
        "qwen4.block_size": int(getattr(config, "block_size", QWEN4_BLOCK_SIZE)),
        "qwen4.num_hidden_layers": int(getattr(config, "num_hidden_layers", QWEN4_TOTAL_LAYERS)),
        "qwen4.routed_experts": int(getattr(config, "num_routed_experts", QWEN4_ROUTED_EXPERTS)),
        "qwen4.top_k": int(getattr(config, "num_experts_per_tok", QWEN4_TOP_K)),
        "qwen4.hidden_size": int(getattr(config, "hidden_size", 2048)),
        "qwen4.moe_intermediate_size": int(getattr(config, "moe_intermediate_size", 512)),
        "qwen4.shared_expert_intermediate_size": int(
            getattr(config, "shared_expert_intermediate_size", 512)
        ),
        "qwen4.num_attention_heads": int(getattr(config, "num_attention_heads", 16)),
        "qwen4.num_key_value_heads": int(getattr(config, "num_key_value_heads", 4)),
        "qwen4.head_dim": int(getattr(config, "head_dim", 128)),
        "qwen4.lora_rank": int(getattr(config, "lora_rank", 32)),
        "qwen4.lora_alpha": int(getattr(config, "lora_alpha", 64)),
        "qwen4.gsq_grid_id": str(getattr(config, "gsq_grid_id", "qwen4-iq3xxs-gumbel-v1")),
        "qwen4.mtp_draft_tokens": int(getattr(config, "mtp_draft_tokens", 3)),
        "qwen4.ple_row_bytes": int(getattr(config, "ple_row_bytes", 4096)),
        "qwen4.ple_cache_bytes": int(getattr(config, "ple_cache_bytes", 512 * 1024 * 1024)),
    }
    for key, value in metadata.items():
        writer.add_metadata(key, value)
    for record in records:
        writer.add_raw_tensor(
            record["name"],
            [record["padded"]],
            "Q4_0",
            record["quant_bytes"],
        )
    writer.write()
    file_bytes = out_path.stat().st_size
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "writer_backend": backend_source,
        "tensor_count": int(len(records)),
        "raw_q4_0_bytes": int(total_raw_bytes),
        "file_bytes": int(file_bytes),
        "sha256": sha256,
        "original_shapes": original_shapes,
        "records": records,
        "alignment": int(alignment),
    }


def _metadata_get(metadata: Dict[str, Any], key: str, default: Any = None) -> Any:
    for raw_key, value in metadata.items():
        candidate = raw_key.decode("utf-8", errors="replace") if isinstance(raw_key, bytes) else str(raw_key)
        if candidate == key:
            return value
    return default


def _tensor_info_get(info: Any, field_name: str) -> Any:
    if isinstance(info, dict):
        return info.get(field_name)
    return getattr(info, field_name, None)


def _verify_with_reader(
    reader_cls: Any,
    path: Path,
    records: List[Dict[str, Any]],
    original_shapes: Dict[str, List[int]],
) -> Dict[str, Any]:
    reader = reader_cls(str(path))
    try:
        metadata = getattr(reader, "metadata", {}) or {}
        raw_shapes_meta = _metadata_get(metadata, "qwen4.lora.original_shapes")
        if isinstance(raw_shapes_meta, bytes):
            raw_shapes_meta = raw_shapes_meta.decode("utf-8", errors="replace")
        shapes_ok = False
        shapes_from_file: Dict[str, Any] = {}
        if isinstance(raw_shapes_meta, str):
            try:
                shapes_from_file = json.loads(raw_shapes_meta)
                shapes_ok = shapes_from_file == original_shapes
            except Exception:
                shapes_ok = False
        adapter_type = _metadata_get(metadata, "general.type")
        if isinstance(adapter_type, bytes):
            adapter_type = adapter_type.decode("utf-8", errors="replace")
        lora_type = _metadata_get(metadata, "adapter.type")
        if isinstance(lora_type, bytes):
            lora_type = lora_type.decode("utf-8", errors="replace")

        if hasattr(reader, "tensor_info") and callable(reader.tensor_info):
            info_lookup = reader.tensor_info
        else:
            tensors_dict = getattr(reader, "tensors", {})

            def info_lookup(name: str) -> Any:
                return tensors_dict[name]

        tensors_attr = getattr(reader, "tensors", None)
        tensor_count = len(tensors_attr) if tensors_attr is not None else None
        max_abs_error = 0.0
        max_rel_error = 0.0
        total_compared = 0
        tensor_checks_ok = True
        per_tensor_errors: List[Dict[str, Any]] = []
        for record in records:
            name = record["name"]
            info = info_lookup(name)
            shape = _tensor_info_get(info, "shape")
            if shape is None:
                shape = _tensor_info_get(info, "dims")
            shape_list = [int(dim) for dim in (shape or [])]
            qtype = _tensor_info_get(info, "qtype")
            type_id = _tensor_info_get(info, "ggml_type_id")
            if type_id is None:
                type_id = _tensor_info_get(info, "type")
            qtype_name = (
                str(qtype).upper()
                if qtype is not None
                else _GGML_TYPE_NAMES.get(int(type_id if type_id is not None else -1), "")
            )
            is_q4_0 = (
                qtype_name in ("Q4_0", "GGML_TYPE_Q4_0")
                or (type_id is not None and int(type_id) == _GGML_TYPE_IDS["Q4_0"])
            )
            raw_bytes = bytes(reader.tensor_bytes(name))
            bytes_match = raw_bytes == record["quant_bytes"]
            shape_ok = len(shape_list) == 1 and shape_list[0] == record["padded"]
            dequant = dequantize_q4_0(raw_bytes, record["padded"])
            original_flat = record["original_flat"]
            diff = np.abs(dequant - original_flat)
            if diff.size:
                block_error = float(np.max(diff))
                max_abs_value = float(np.max(np.abs(original_flat)))
                block_rel = block_error / max(max_abs_value, 1e-6)
                max_abs_error = max(max_abs_error, block_error)
                max_rel_error = max(max_rel_error, block_rel)
                # Q4_0 step is ~|scale|; allow 0.20 relative headroom for
                # fp16 scale storage + nibble rounding on tiny synthetic data.
                error_ok = block_error <= max(1e-3, 0.20 * max(max_abs_value, 1e-3))
            else:
                block_error = 0.0
                block_rel = 0.0
                error_ok = True
            total_compared += int(record["original_size"])
            tensor_ok = bool(is_q4_0 and shape_ok and bytes_match and error_ok)
            if not tensor_ok:
                tensor_checks_ok = False
            per_tensor_errors.append(
                {
                    "name": name,
                    "qtype": qtype_name,
                    "shape": shape_list,
                    "shape_ok": bool(shape_ok),
                    "bytes_match": bool(bytes_match),
                    "max_abs_error": float(block_error),
                    "max_rel_error": float(block_rel),
                    "ok": bool(tensor_ok),
                }
            )
        summary_value = None
        if hasattr(reader, "summary") and callable(reader.summary):
            try:
                summary_value = _safe_jsonable(reader.summary())
            except Exception as exc:
                summary_value = {"error": f"{type(exc).__name__}: {exc}"}
        checks = {
            "adapter_type_ok": adapter_type == "adapter" and lora_type == "lora",
            "original_shapes_match": bool(shapes_ok),
            "tensor_count_ok": tensor_count is None or int(tensor_count) == len(records),
            "tensor_checks_ok": bool(tensor_checks_ok),
        }
        ok = all(checks.values())
        return {
            "ok": bool(ok),
            "checks": checks,
            "tensor_count": int(len(records)),
            "reader_tensor_count": None if tensor_count is None else int(tensor_count),
            "metadata_key_count": int(len(metadata)),
            "general_type": _safe_jsonable(adapter_type),
            "adapter_type": _safe_jsonable(lora_type),
            "original_shapes": shapes_from_file,
            "max_abs_error": float(max_abs_error),
            "max_rel_error": float(max_rel_error),
            "values_compared": int(total_compared),
            "tensor_errors": per_tensor_errors,
            "reader_summary": summary_value,
        }
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                _ = exc


def verify_lora_gguf(
    path: Path,
    records: List[Dict[str, Any]],
    original_shapes: Dict[str, List[int]],
    reader_cls: Any = None,
    *,
    reader_backend: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_note = ""
    if reader_cls is None:
        _writer_cls, reader_cls, backend = _resolve_gguf_backend()
        reader_backend = backend
    try:
        result = _verify_with_reader(reader_cls, path, records, original_shapes)
        result["reader_backend"] = reader_backend or getattr(reader_cls, "__module__", "external")
        return result
    except Exception as exc:
        if reader_cls is not _FallbackGGUFReader:
            try:
                result = _verify_with_reader(
                    _FallbackGGUFReader, path, records, original_shapes
                )
                result["reader_backend"] = "internal_gguf_fallback"
                result["fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                resolved_note = "fallback_reader_used"
                result["note"] = resolved_note
                return result
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"GGUF verification failed with {reader_backend}: {exc}; "
                    f"fallback also failed: {fallback_exc}"
                ) from fallback_exc
        raise


# ---------------------------------------------------------------------------
# Selective IQ4_XS / IQ2_S manifest
# ---------------------------------------------------------------------------

_LAYER_TENSOR_RE = re.compile(r"^blk\.(\d+)\.")


def _estimate_base_gguf_bytes(config: Any) -> int:
    layers = _num_layers(config)
    experts = _num_experts(config)
    hidden = int(getattr(config, "hidden_size", 2048))
    moe_inter = int(getattr(config, "moe_intermediate_size", 512))
    shared_inter = int(getattr(config, "shared_expert_intermediate_size", 512))
    heads = int(getattr(config, "num_attention_heads", 16))
    kv_heads = int(getattr(config, "num_key_value_heads", 4))
    head_dim = int(getattr(config, "head_dim", 128))
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim
    expert_blocks = int(math.ceil(moe_inter * hidden / IQ3_XXS_BLOCK_WEIGHTS))
    expert_bytes = layers * experts * 3 * expert_blocks * IQ3_XXS_BLOCK_BYTES
    shared_blocks = int(math.ceil(shared_inter * hidden / IQ4_XS_BLOCK_WEIGHTS))
    shared_bytes = layers * 3 * shared_blocks * IQ4_XS_BLOCK_BYTES
    sparse_layers = int(
        getattr(config, "num_sparse_attention_layers", 10)
    )
    attn_weights = hidden * q_out + 2 * hidden * kv_out + q_out * hidden
    attn_blocks = int(math.ceil(attn_weights / IQ4_XS_BLOCK_WEIGHTS))
    attn_bytes = sparse_layers * attn_blocks * IQ4_XS_BLOCK_BYTES
    router_blocks = int(math.ceil(hidden * experts / IQ4_XS_BLOCK_WEIGHTS))
    router_bytes = layers * router_blocks * IQ4_XS_BLOCK_BYTES
    return int(expert_bytes + shared_bytes + attn_bytes + router_bytes)


def generate_selective_manifest(
    config: Any,
    adapter_tensors: Dict[str, np.ndarray],
    lora_bytes: int,
    version: str,
    *,
    target_mb: float = QWEN4_TARGET_MB,
    lora_tensor_bytes: Optional[int] = None,
    base_gguf_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    layers_count = _num_layers(config)
    experts_count = _num_experts(config)
    top_k = int(getattr(config, "num_experts_per_tok", QWEN4_TOP_K))
    grid_id = str(getattr(config, "gsq_grid_id", "qwen4-iq3xxs-gumbel-v1"))
    block_sizes = {
        "Q4_0": {"block_bytes": Q4_0_BLOCK_BYTES, "block_weights": Q4_0_BLOCK_WEIGHTS},
        "Q8_0": {"block_bytes": Q8_0_BLOCK_BYTES, "block_weights": Q8_0_BLOCK_WEIGHTS},
        "IQ3_XXS": {
            "block_bytes": IQ3_XXS_BLOCK_BYTES,
            "block_weights": IQ3_XXS_BLOCK_WEIGHTS,
        },
        "IQ4_XS": {
            "block_bytes": IQ4_XS_BLOCK_BYTES,
            "block_weights": IQ4_XS_BLOCK_WEIGHTS,
        },
        "IQ2_S": {
            "block_bytes": IQ2_S_BLOCK_BYTES,
            "block_weights": IQ2_S_BLOCK_WEIGHTS,
        },
    }
    adapter_by_layer: Dict[int, List[str]] = defaultdict(list)
    for name in sorted(adapter_tensors.keys()):
        match = _LAYER_TENSOR_RE.match(str(name))
        if match:
            adapter_by_layer[int(match.group(1))].append(str(name))

    layers: List[Dict[str, Any]] = []
    iq4_xs_tensor_count = 0
    for layer_idx in range(layers_count):
        kind = _layer_kind(config, layer_idx)
        iq4_targets = [
            f"blk.{layer_idx}.moe.shared.gate",
            f"blk.{layer_idx}.moe.shared.up",
            f"blk.{layer_idx}.moe.shared.down",
            f"blk.{layer_idx}.moe.router",
        ]
        if kind == "sparse_attention":
            iq4_targets.extend(
                [
                    f"blk.{layer_idx}.attn.q",
                    f"blk.{layer_idx}.attn.k",
                    f"blk.{layer_idx}.attn.v",
                    f"blk.{layer_idx}.attn.o",
                ]
            )
        iq4_xs_tensor_count += len(iq4_targets)
        adapted = sorted(adapter_by_layer.get(layer_idx, []))
        layers.append(
            {
                "layer": layer_idx,
                "layer_idx": layer_idx,
                "kind": kind,
                "adapted_lora_tensors": adapted,
                "adapted_lora_tensor_count": len(adapted),
                "target_qtype": "IQ4_XS",
                "iq4_xs_tensors": iq4_targets,
                "iq4_xs_tensor_count": len(iq4_targets),
                "routed_experts": experts_count,
                "expert_target_qtype": "IQ2_S",
                "expert_projections": ["gate", "up", "down"],
                "expert_rco_grid_id": grid_id,
                "expert_block_bytes": IQ2_S_BLOCK_BYTES,
            }
        )

    expert_tensor_count = layers_count * experts_count * 3
    expert_indices = list(range(experts_count))
    routed_experts = {
        "total_layers": layers_count,
        "layers": layers_count,
        "experts_per_layer": experts_count,
        "projections": ["gate", "up", "down"],
        "rco_grid_id": grid_id,
        "target_qtype": "IQ2_S",
        "block_bytes": IQ2_S_BLOCK_BYTES,
        "block_weights": IQ2_S_BLOCK_WEIGHTS,
        "expert_tensor_count": expert_tensor_count,
        "total_tensors": expert_tensor_count,
        "per_layer": [
            {
                "layer": layer_idx,
                "experts": experts_count,
                "expert_indices": expert_indices,
                "projections": ["gate", "up", "down"],
                "target_qtype": "IQ2_S",
                "rco_grid_id": grid_id,
                "block_bytes": IQ2_S_BLOCK_BYTES,
            }
            for layer_idx in range(layers_count)
        ],
    }

    target_bytes = int(round(float(target_mb) * 1024 * 1024))
    actual_bytes = int(lora_bytes)
    tensor_bytes_value = int(
        lora_tensor_bytes if lora_tensor_bytes is not None else lora_bytes
    )
    delta_bytes = int(actual_bytes - target_bytes)
    tolerance = float(TARGET_TOLERANCE)
    within_tolerance = bool(abs(delta_bytes) <= target_bytes * tolerance)
    within_budget = bool(actual_bytes <= target_bytes * (1.0 + tolerance))
    estimated_base = int(
        base_gguf_bytes if base_gguf_bytes is not None else _estimate_base_gguf_bytes(config)
    )

    manifest: Dict[str, Any] = {
        "schema": "qwen4-mobile-manifest-v1",
        "version": str(version),
        "generated_by": "qwen4_diffusion.export.mobile_pack",
        "quant_block_sizes": block_sizes,
        "quantized_lora_bytes": int(actual_bytes),
        "lora_bytes": int(actual_bytes),
        "q4_0_lora_bytes": int(tensor_bytes_value),
        "q4_0_lora_file_bytes": int(actual_bytes),
        "q4_0_lora_tensor_bytes": int(tensor_bytes_value),
        "target_bytes": target_bytes,
        "target_mb": float(target_mb),
        "actual_bytes": int(actual_bytes),
        "actual_mb": float(actual_bytes) / (1024.0 * 1024.0),
        "delta_bytes": delta_bytes,
        "target_tolerance": tolerance,
        "within_target_tolerance": within_tolerance,
        "within_budget": within_budget,
        "iq4_xs_tensor_count": int(iq4_xs_tensor_count),
        "iq2_s_tensor_count": int(expert_tensor_count),
        "total_quantized_tensor_count": int(iq4_xs_tensor_count + expert_tensor_count),
        "adapted_lora_tensor_count": int(len(adapter_tensors)),
        "rco_grid_id": grid_id,
        "layers": layers,
        "routed_experts": routed_experts,
        "ple": {
            "qtype": "Q8_0",
            "external": True,
            "file": "ngram-Q8_0.gguf",
            "table_bytes": QWEN4_PLE_TABLE_BYTES,
            "row_bytes": int(getattr(config, "ple_row_bytes", QWEN4_PLE_PAGE_BYTES)),
            "page_bytes": QWEN4_PLE_PAGE_BYTES,
            "cache_bytes": int(getattr(config, "ple_cache_bytes", 512 * 1024 * 1024)),
            "block_bytes": Q8_0_BLOCK_BYTES,
            "block_weights": Q8_0_BLOCK_WEIGHTS,
        },
        "ple_table_bytes": QWEN4_PLE_TABLE_BYTES,
        "ple_qtype": "Q8_0",
        "base_gguf_bytes": estimated_base,
        "mobile": {
            "device": "Xiaomi 15",
            "soc": "Snapdragon 8 Elite",
            "npu": "Hexagon v79",
            "ram_bytes": 12 * 1024 * 1024 * 1024,
            "lpddr5x_bandwidth_gbps": 68.3,
            "vtcm_bytes": 8 * 1024 * 1024,
            "ufs4_bandwidth_gbps": 4.2,
            "ufs_alignment": 4096,
            "page_bytes": 4096,
            "abi_version": f"0x{ABI_VERSION:08x}",
            "abi_magic": f"0x{ABI_MAGIC:08x}",
        },
        "config": _config_summary(config),
        "lora": {
            "qtype": "Q4_0",
            "gguf_name": f"qwen4_lora_q4_0_{version}.gguf",
            "rank": int(getattr(config, "lora_rank", 32)),
            "alpha": int(getattr(config, "lora_alpha", 64)),
            "tensor_count": int(len(adapter_tensors)),
            "file_bytes": int(actual_bytes),
            "tensor_bytes": int(tensor_bytes_value),
        },
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest


def write_manifest_json(manifest: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def manifest_sha256_valid(manifest: Dict[str, Any]) -> bool:
    if "sha256" not in manifest:
        return False
    payload = {key: value for key, value in manifest.items() if key != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest() == manifest.get("sha256")


# ---------------------------------------------------------------------------
# C99 ABI probe and Python mirror comparison
# ---------------------------------------------------------------------------


class _Qwen4TensorDesc(ctypes.Structure):
    _fields_ = [
        ("offset_bytes", ctypes.c_uint64),
        ("n_bytes", ctypes.c_uint64),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("qtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 3),
        ("crc32c", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
    ]


class _Qwen4LayerDesc(ctypes.Structure):
    _fields_ = [
        ("layer_idx", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("active_expert_bytes", ctypes.c_uint32),
        ("router_tensor", ctypes.c_uint64),
        ("shared_gate", ctypes.c_uint64),
        ("shared_up", ctypes.c_uint64),
        ("shared_down", ctypes.c_uint64),
        ("expert_gate", ctypes.c_uint64),
        ("expert_up", ctypes.c_uint64),
        ("expert_down", ctypes.c_uint64),
        ("kv_cache_bytes", ctypes.c_uint64),
        ("state_bytes", ctypes.c_uint64),
        ("lora_offset", ctypes.c_uint64),
        ("lora_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class _Qwen4VtcmTile(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_uint64),
        ("src_offset", ctypes.c_uint64),
        ("src_bytes", ctypes.c_uint32),
        ("dst_offset", ctypes.c_uint32),
        ("tile_rows", ctypes.c_uint32),
        ("tile_cols", ctypes.c_uint32),
        ("qtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("lora_offset", ctypes.c_uint64),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class _Qwen4UfsExtent(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("length_bytes", ctypes.c_uint64),
        ("memory_offset", ctypes.c_uint64),
        ("token_row", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ngram_hash", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 3),
    ]


class _Qwen4BlockPlan(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("block_tokens", ctypes.c_uint32),
        ("mtp_seed_tokens", ctypes.c_uint32),
        ("denoise_passes", ctypes.c_uint32),
        ("mask_token_id", ctypes.c_uint32),
        ("confidence_threshold", ctypes.c_float),
        ("anneal_floor", ctypes.c_float),
        ("prefix_len", ctypes.c_uint64),
        ("ple_extent_offset", ctypes.c_uint64),
        ("tensor_table_offset", ctypes.c_uint64),
        ("checksum", ctypes.c_uint64),
    ]


class _Qwen4MobileManifest(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("total_layers", ctypes.c_uint32),
        ("deltanet_layers", ctypes.c_uint32),
        ("sparse_attn_layers", ctypes.c_uint32),
        ("routed_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("quantized_lora_bytes", ctypes.c_uint32),
        ("base_gguf_bytes", ctypes.c_uint64),
        ("ple_table_bytes", ctypes.c_uint64),
        ("iq4_xs_tensor_count", ctypes.c_uint64),
        ("iq2_s_tensor_count", ctypes.c_uint64),
        ("vtcm_max_tile_bytes", ctypes.c_uint64),
        ("ufs_alignment", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("crc32c", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 5),
    ]


_ABI_STRUCT_CLASSES = {
    "qwen4_tensor_desc_t": _Qwen4TensorDesc,
    "qwen4_layer_desc_t": _Qwen4LayerDesc,
    "qwen4_vtcm_tile_t": _Qwen4VtcmTile,
    "qwen4_ufs_extent_t": _Qwen4UfsExtent,
    "qwen4_block_plan_t": _Qwen4BlockPlan,
    "qwen4_mobile_manifest_t": _Qwen4MobileManifest,
}


def _build_abi_mirror() -> Dict[str, Any]:
    structs: Dict[str, Any] = {}
    for name, cls in _ABI_STRUCT_CLASSES.items():
        fields = {
            field_name: int(getattr(cls, field_name).offset)
            for field_name, _ctype in cls._fields_
        }
        structs[name] = {
            "size": int(ctypes.sizeof(cls)),
            "align": int(ctypes.alignment(cls)),
            "fields": fields,
        }
    constants = {
        "abi_version": ABI_VERSION,
        "magic": ABI_MAGIC,
        "page_alignment": 4096,
        "ufs_alignment": 4096,
        "cacheline_bytes": 64,
        "vtcm_bytes": 8 * 1024 * 1024,
        "block_tokens": QWEN4_BLOCK_SIZE,
        "mtp_seed_tokens": QWEN4_MTP_DRAFT_TOKENS,
        "total_layers": QWEN4_TOTAL_LAYERS,
        "deltanet_layers": QWEN4_DELTANET_LAYERS,
        "sparse_attn_layers": QWEN4_SPARSE_ATTN_LAYERS,
        "routed_experts": QWEN4_ROUTED_EXPERTS,
        "top_k": QWEN4_TOP_K,
        "q4_0_block_bytes": Q4_0_BLOCK_BYTES,
        "q4_0_block_weights": Q4_0_BLOCK_WEIGHTS,
        "q8_0_block_bytes": Q8_0_BLOCK_BYTES,
        "q8_0_block_weights": Q8_0_BLOCK_WEIGHTS,
        "iq3_xxs_block_bytes": IQ3_XXS_BLOCK_BYTES,
        "iq3_xxs_block_weights": IQ3_XXS_BLOCK_WEIGHTS,
        "iq4_xs_block_bytes": IQ4_XS_BLOCK_BYTES,
        "iq4_xs_block_weights": IQ4_XS_BLOCK_WEIGHTS,
        "iq2_s_block_bytes": IQ2_S_BLOCK_BYTES,
        "iq2_s_block_weights": IQ2_S_BLOCK_WEIGHTS,
        "ple_page_bytes": QWEN4_PLE_PAGE_BYTES,
        "tensor_desc_size": structs["qwen4_tensor_desc_t"]["size"],
        "layer_desc_size": structs["qwen4_layer_desc_t"]["size"],
        "vtcm_tile_size": structs["qwen4_vtcm_tile_t"]["size"],
        "ufs_extent_size": structs["qwen4_ufs_extent_t"]["size"],
        "block_plan_size": structs["qwen4_block_plan_t"]["size"],
        "mobile_manifest_size": structs["qwen4_mobile_manifest_t"]["size"],
    }
    return {"structs": structs, "constants": constants}


ABI_MIRROR = _build_abi_mirror()

_ABI_CONSTANT_ALIASES: Dict[str, List[str]] = {
    "abi_version": [
        "QWEN4_ABI_VERSION",
        "QWEN4_DIFFUSION_ABI_VERSION",
        "QWEN4_ABI_VER",
    ],
    "magic": ["QWEN4_ABI_MAGIC", "QWEN4_MAGIC"],
    "page_alignment": [
        "QWEN4_ABI_PAGE_ALIGNMENT",
        "QWEN4_ABI_PAGE_SIZE",
        "QWEN4_PAGE_ALIGNMENT",
        "QWEN4_PAGE_BYTES",
    ],
    "ufs_alignment": [
        "QWEN4_ABI_UFS_ALIGNMENT",
        "QWEN4_UFS_ALIGNMENT",
        "QWEN4_UFS_ALIGN_BYTES",
    ],
    "cacheline_bytes": [
        "QWEN4_ABI_CACHELINE_BYTES",
        "QWEN4_ABI_CACHELINE_SIZE",
        "QWEN4_CACHELINE_BYTES",
        "QWEN4_CACHELINE_SIZE",
    ],
    "vtcm_bytes": [
        "QWEN4_ABI_VTCM_BYTES",
        "QWEN4_ABI_VTCM_MAX_TILE_BYTES",
        "QWEN4_VTCM_BYTES",
        "QWEN4_VTCM_SIZE",
        "QWEN4_VTCM_BYTES_MAX",
    ],
    "block_tokens": [
        "QWEN4_ABI_BLOCK_TOKENS",
        "QWEN4_ABI_BLOCK_SIZE",
        "QWEN4_BLOCK_TOKENS",
        "QWEN4_BLOCK_SIZE",
    ],
    "mtp_seed_tokens": [
        "QWEN4_ABI_MTP_DRAFT_TOKENS",
        "QWEN4_ABI_MTP_TOKENS",
        "QWEN4_MTP_SEED_TOKENS",
        "QWEN4_MTP_DRAFT_TOKENS",
    ],
    "total_layers": [
        "QWEN4_ABI_TOTAL_LAYERS",
        "QWEN4_TOTAL_LAYERS",
        "QWEN4_NUM_LAYERS",
    ],
    "deltanet_layers": [
        "QWEN4_ABI_DELTANET_LAYERS",
        "QWEN4_DELTANET_LAYERS",
    ],
    "sparse_attn_layers": [
        "QWEN4_ABI_SPARSE_ATTN_LAYERS",
        "QWEN4_SPARSE_ATTN_LAYERS",
    ],
    "routed_experts": [
        "QWEN4_ABI_ROUTED_EXPERTS",
        "QWEN4_ROUTED_EXPERTS",
        "QWEN4_NUM_EXPERTS",
    ],
    "top_k": ["QWEN4_ABI_TOP_K", "QWEN4_TOP_K"],
    "q4_0_block_bytes": [
        "QWEN4_ABI_Q4_0_BLOCK_BYTES",
        "QWEN4_Q4_0_BLOCK_BYTES",
    ],
    "q4_0_block_weights": [
        "QWEN4_ABI_Q4_0_BLOCK_WEIGHTS",
        "QWEN4_Q4_0_BLOCK_WEIGHTS",
    ],
    "q8_0_block_bytes": [
        "QWEN4_ABI_Q8_0_BLOCK_BYTES",
        "QWEN4_Q8_0_BLOCK_BYTES",
    ],
    "q8_0_block_weights": [
        "QWEN4_ABI_Q8_0_BLOCK_WEIGHTS",
        "QWEN4_Q8_0_BLOCK_WEIGHTS",
    ],
    "iq3_xxs_block_bytes": [
        "QWEN4_ABI_IQ3_XXS_BLOCK_BYTES",
        "QWEN4_IQ3_XXS_BLOCK_BYTES",
    ],
    "iq3_xxs_block_weights": [
        "QWEN4_ABI_IQ3_XXS_BLOCK_WEIGHTS",
        "QWEN4_IQ3_XXS_BLOCK_WEIGHTS",
    ],
    "iq4_xs_block_bytes": [
        "QWEN4_ABI_IQ4_XS_BLOCK_BYTES",
        "QWEN4_IQ4_XS_BLOCK_BYTES",
    ],
    "iq4_xs_block_weights": [
        "QWEN4_ABI_IQ4_XS_BLOCK_WEIGHTS",
        "QWEN4_IQ4_XS_BLOCK_WEIGHTS",
    ],
    "iq2_s_block_bytes": [
        "QWEN4_ABI_IQ2_S_BLOCK_BYTES",
        "QWEN4_IQ2_S_BLOCK_BYTES",
    ],
    "iq2_s_block_weights": [
        "QWEN4_ABI_IQ2_S_BLOCK_WEIGHTS",
        "QWEN4_IQ2_S_BLOCK_WEIGHTS",
    ],
    "ple_page_bytes": ["QWEN4_PLE_PAGE_BYTES"],
    "tensor_desc_size": ["QWEN4_ABI_TENSOR_DESC_SIZE"],
    "layer_desc_size": ["QWEN4_ABI_LAYER_DESC_SIZE"],
    "vtcm_tile_size": ["QWEN4_ABI_VTCM_TILE_SIZE"],
    "ufs_extent_size": ["QWEN4_ABI_UFS_EXTENT_SIZE"],
    "block_plan_size": ["QWEN4_ABI_BLOCK_PLAN_SIZE"],
    "mobile_manifest_size": ["QWEN4_ABI_MOBILE_MANIFEST_SIZE"],
}
_ALIAS_TO_SEMANTIC: Dict[str, str] = {
    macro: semantic
    for semantic, macros in _ABI_CONSTANT_ALIASES.items()
    for macro in macros
}

_HEADER_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+([^\n]+)$", re.MULTILINE)
_NUMERIC_EXPR_RE = re.compile(r"^[0-9a-fA-FxXuUlL\s()+\-*/%<>&|^~]+$")


def _discover_numeric_macros(header_text: str) -> List[str]:
    macros: List[str] = []
    for match in _HEADER_DEFINE_RE.finditer(header_text):
        name = match.group(1)
        if "(" in match.group(0).split(name, 1)[1][:1]:
            continue
        rhs = match.group(2)
        rhs = rhs.split("//", 1)[0]
        rhs = re.sub(r"/\*.*?\*/", "", rhs).strip()
        if not rhs:
            continue
        if not any(ch.isdigit() for ch in rhs):
            continue
        if not _NUMERIC_EXPR_RE.fullmatch(rhs):
            continue
        macros.append(name)
    return sorted(set(macros))


def _generate_abi_probe_source(
    mirror: Dict[str, Any], header_text: str
) -> str:
    macros = _discover_numeric_macros(header_text)
    lines = [
        "#include <stdio.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        '#include "qwen4_diffusion_abi.h"',
        "",
        "int main(void) {",
    ]
    for struct_name, info in mirror["structs"].items():
        lines.append(
            f'    printf("STRUCT {struct_name} %llu\\n", '
            f"(unsigned long long)sizeof({struct_name}));"
        )
        for field_name in info["fields"].keys():
            lines.append(
                f'    printf("FIELD {struct_name} {field_name} %llu\\n", '
                f"(unsigned long long)offsetof({struct_name}, {field_name}));"
            )
    for macro in macros:
        lines.append(f"#ifdef {macro}")
        lines.append(
            f'    printf("CONST {macro} %lld\\n", (long long)({macro}));'
        )
        lines.append("#endif")
    lines.extend(
        [
            '    printf("RUNTIME_CHECK %d\\n", (int)qwen4_abi_runtime_check());',
            "    return 0;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_probe_output(output: str) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]], Dict[str, int], Optional[int]]:
    structs: Dict[str, int] = {}
    fields: Dict[str, Dict[str, int]] = {}
    constants: Dict[str, int] = {}
    runtime_check: Optional[int] = None
    for line in output.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "STRUCT" and len(parts) >= 3:
            structs[parts[1]] = int(parts[2])
        elif tag == "FIELD" and len(parts) >= 4:
            fields.setdefault(parts[1], {})[parts[2]] = int(parts[3])
        elif tag == "CONST" and len(parts) >= 3:
            constants[parts[1]] = int(parts[2])
        elif tag == "RUNTIME_CHECK" and len(parts) >= 2:
            runtime_check = int(parts[1])
    return structs, fields, constants, runtime_check


def validate_abi(
    *,
    repo_root: Optional[Path] = None,
    header_path: Optional[Path] = None,
    compiler: Optional[str] = None,
) -> Dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    header = Path(header_path) if header_path is not None else root / "include" / "qwen4_diffusion_abi.h"
    if not header.exists():
        return {
            "status": "deferred",
            "deferred": True,
            "header_present": False,
            "header": str(header),
            "reason": "include/qwen4_diffusion_abi.h not present yet (parallel slice work)",
            "checked_structs": 0,
            "checked_fields": 0,
            "checked_constants": 0,
            "mismatches": [],
        }
    try:
        header_text = header.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {
            "status": "header_read_error",
            "header_present": True,
            "header": str(header),
            "reason": f"{type(exc).__name__}: {exc}",
            "mismatches": [],
        }
    source = _generate_abi_probe_source(ABI_MIRROR, header_text)
    cc = compiler or os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return {
            "status": "compile_error",
            "header_present": True,
            "header": str(header),
            "reason": "no C compiler found (cc/gcc/clang)",
            "mismatches": [],
        }
    with tempfile.TemporaryDirectory(prefix="qwen4_abi_probe_") as tmp:
        probe_dir = Path(tmp)
        probe_c = probe_dir / "abi_probe.c"
        probe_bin = probe_dir / "abi_probe"
        probe_c.write_text(source, encoding="utf-8")
        include_dir = header.parent
        compile_cmd = [cc, "-std=c99", "-I", str(include_dir), str(probe_c), "-o", str(probe_bin)]
        compile_proc = subprocess.run(
            compile_cmd, capture_output=True, text=True, timeout=60
        )
        if compile_proc.returncode != 0:
            return {
                "status": "compile_error",
                "header_present": True,
                "header": str(header),
                "compiler": cc,
                "compile_command": compile_cmd,
                "stderr": (compile_proc.stderr or "")[-2000:],
                "mismatches": [],
                "checked_structs": 0,
                "checked_fields": 0,
                "checked_constants": 0,
            }
        run_proc = subprocess.run(
            [str(probe_bin)], capture_output=True, text=True, timeout=30
        )
        if run_proc.returncode != 0:
            return {
                "status": "probe_runtime_error",
                "header_present": True,
                "header": str(header),
                "compiler": cc,
                "stderr": (run_proc.stderr or "")[-2000:],
                "mismatches": [],
            }
        probe_structs, probe_fields, probe_constants, runtime_check = _parse_probe_output(
            run_proc.stdout or ""
        )

    mismatches: List[Dict[str, Any]] = []
    checked_structs = 0
    checked_fields = 0
    checked_constants = 0
    for struct_name, expected in ABI_MIRROR["structs"].items():
        actual_size = probe_structs.get(struct_name)
        if actual_size is None:
            mismatches.append(
                {
                    "kind": "struct_missing",
                    "struct": struct_name,
                    "expected": expected["size"],
                    "actual": None,
                }
            )
            continue
        checked_structs += 1
        if int(actual_size) != int(expected["size"]):
            mismatches.append(
                {
                    "kind": "struct_size",
                    "struct": struct_name,
                    "expected": int(expected["size"]),
                    "actual": int(actual_size),
                }
            )
        actual_fields = probe_fields.get(struct_name, {})
        for field_name, expected_offset in expected["fields"].items():
            if field_name not in actual_fields:
                mismatches.append(
                    {
                        "kind": "field_missing",
                        "struct": struct_name,
                        "field": field_name,
                        "expected": int(expected_offset),
                        "actual": None,
                    }
                )
                continue
            checked_fields += 1
            if int(actual_fields[field_name]) != int(expected_offset):
                mismatches.append(
                    {
                        "kind": "field_offset",
                        "struct": struct_name,
                        "field": field_name,
                        "expected": int(expected_offset),
                        "actual": int(actual_fields[field_name]),
                    }
                )
    for macro, actual_value in probe_constants.items():
        semantic = _ALIAS_TO_SEMANTIC.get(macro)
        if semantic is None:
            continue
        checked_constants += 1
        expected_value = int(ABI_MIRROR["constants"][semantic])
        if int(actual_value) != expected_value:
            mismatches.append(
                {
                    "kind": "constant",
                    "macro": macro,
                    "semantic": semantic,
                    "expected": expected_value,
                    "actual": int(actual_value),
                }
            )
    if runtime_check is not None and int(runtime_check) != 0:
        mismatches.append(
            {
                "kind": "runtime_check",
                "function": "qwen4_abi_runtime_check",
                "expected": 0,
                "actual": int(runtime_check),
            }
        )
    mirror_hash = hashlib.sha256(
        json.dumps(ABI_MIRROR, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    status = "ok" if not mismatches else "mismatch"
    return {
        "status": status,
        "deferred": False,
        "header_present": True,
        "header": str(header),
        "compiler": cc,
        "compile_command": compile_cmd,
        "runtime_check": runtime_check,
        "checked_structs": checked_structs,
        "checked_fields": checked_fields,
        "checked_constants": checked_constants,
        "mismatches": mismatches,
        "mirror_sha256": mirror_hash,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack Qwen4 LoRA adapter into Q4_0 GGUF and build mobile manifest"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build tiny adapter, verify GGUF round-trip, and emit manifest/ABI report",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Path to trained adapter (.safetensors or .npz) for live packing",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/tmp/qwen4_mobile_pack",
        help="Directory for GGUF, manifest, and ABI report outputs",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=PACKAGE_VERSION,
        help="Adapter/mobile pack version string",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional explicit path for the generated manifest JSON",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=QWEN4_TARGET_MB,
        help="Reference Q4_0 LoRA budget in MiB (default: 82)",
    )
    parser.add_argument(
        "--check-abi",
        action="store_true",
        default=True,
        help="Compile and compare the C99 ABI probe when the header exists (default)",
    )
    parser.add_argument(
        "--no-check-abi", dest="check_abi", action="store_false", help="Skip ABI probe"
    )
    parser.add_argument("--seed", type=int, default=0, help="Synthetic adapter seed")
    return parser


def _expected_manifest_counts(config: Any, manifest: Dict[str, Any]) -> Dict[str, Any]:
    layers = _num_layers(config)
    experts = _num_experts(config)
    expected_iq2 = layers * experts * 3
    expected_iq4 = 0
    for layer_idx in range(layers):
        kind = _layer_kind(config, layer_idx)
        expected_iq4 += 4
        if kind == "sparse_attention":
            expected_iq4 += 4
    actual_iq2 = int(manifest.get("iq2_s_tensor_count", -1))
    actual_iq4 = int(manifest.get("iq4_xs_tensor_count", -1))
    layers_list = manifest.get("layers", [])
    layer_count = len(layers_list) if isinstance(layers_list, list) else -1
    routed = manifest.get("routed_experts", {}) if isinstance(manifest.get("routed_experts"), dict) else {}
    per_layer = routed.get("per_layer", []) if isinstance(routed, dict) else []
    expert_enum_count = (
        sum(len(item.get("expert_indices", [])) for item in per_layer if isinstance(item, dict))
        if isinstance(per_layer, list)
        else -1
    )
    ok = (
        actual_iq2 == expected_iq2
        and actual_iq4 == expected_iq4
        and layer_count == layers
        and int(routed.get("total_tensors", -1)) == expected_iq2
        and expert_enum_count == layers * experts
    )
    return {
        "ok": bool(ok),
        "expected_iq2_s_tensor_count": int(expected_iq2),
        "actual_iq2_s_tensor_count": int(actual_iq2),
        "expected_iq4_xs_tensor_count": int(expected_iq4),
        "actual_iq4_xs_tensor_count": int(actual_iq4),
        "expected_layers": int(layers),
        "actual_layers": int(layer_count),
        "expected_enumerated_experts": int(layers * experts),
        "actual_enumerated_experts": int(expert_enum_count),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.target_mb <= 0:
        parser.error("--target-mb must be positive")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    version = str(args.version)
    safe_version = re.sub(r"[^A-Za-z0-9._-]+", "_", version) or "0.1.0"

    config, adapter_tensors, model_source, model_note = _load_config_and_adapter(
        dry_run=bool(args.dry_run), seed=int(args.seed)
    )
    if not args.dry_run:
        if not args.adapter:
            print(
                json.dumps(
                    {"ok": False, "error": "--adapter is required when not using --dry-run"},
                    indent=2,
                )
            )
            return 2
        adapter_path = Path(args.adapter)
        if not adapter_path.exists():
            print(
                json.dumps(
                    {"ok": False, "error": f"adapter not found: {adapter_path}"},
                    indent=2,
                )
            )
            return 2
        adapter_tensors = _load_adapter_file(adapter_path)
        if not adapter_tensors:
            print(json.dumps({"ok": False, "error": "adapter has no tensors"}, indent=2))
            return 2

    writer_cls, reader_cls, gguf_backend = _resolve_gguf_backend()
    gguf_path = out_dir / f"qwen4_lora_q4_0_{safe_version}.gguf"
    write_info = write_lora_gguf(
        adapter_tensors,
        gguf_path,
        version,
        config,
        target_mb=float(args.target_mb),
        writer_cls=writer_cls,
    )
    verify_info = verify_lora_gguf(
        gguf_path,
        write_info["records"],
        write_info["original_shapes"],
        reader_cls,
        reader_backend=gguf_backend,
    )
    manifest = generate_selective_manifest(
        config,
        adapter_tensors,
        write_info["file_bytes"],
        version,
        target_mb=float(args.target_mb),
        lora_tensor_bytes=write_info["raw_q4_0_bytes"],
    )
    manifest_path = Path(args.manifest) if args.manifest else out_dir / "manifest.json"
    write_manifest_json(manifest, manifest_path)
    manifest_counts = _expected_manifest_counts(config, manifest)
    manifest_sha_ok = manifest_sha256_valid(manifest)

    abi_report: Dict[str, Any]
    if args.check_abi:
        abi_report = validate_abi()
    else:
        abi_report = {
            "status": "skipped",
            "deferred": False,
            "header_present": (Path(__file__).resolve().parents[2] / "include" / "qwen4_diffusion_abi.h").exists(),
            "checked_structs": 0,
            "checked_fields": 0,
            "checked_constants": 0,
            "mismatches": [],
        }
    abi_report_path = out_dir / "abi_report.json"
    abi_report_path.write_text(
        json.dumps(_safe_jsonable(abi_report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    abi_status = abi_report.get("status")
    abi_ok = abi_status in ("ok", "deferred", "skipped")
    roundtrip_ok = bool(verify_info.get("ok"))
    ok = bool(roundtrip_ok and manifest_counts["ok"] and manifest_sha_ok and abi_ok)
    summary = {
        "ok": ok,
        "mode": "dry-run" if args.dry_run else "live",
        "dry_run": bool(args.dry_run),
        "version": version,
        "model_source": model_source,
        "model_note": model_note,
        "gguf": {
            "path": str(gguf_path),
            "writer_backend": write_info["writer_backend"],
            "reader_backend": verify_info.get("reader_backend"),
            "tensor_count": write_info["tensor_count"],
            "raw_q4_0_bytes": write_info["raw_q4_0_bytes"],
            "file_bytes": write_info["file_bytes"],
            "sha256": write_info["sha256"],
            "alignment": write_info["alignment"],
        },
        "gguf_roundtrip": {
            "ok": roundtrip_ok,
            "checks": verify_info.get("checks"),
            "tensor_count": verify_info.get("tensor_count"),
            "reader_tensor_count": verify_info.get("reader_tensor_count"),
            "metadata_key_count": verify_info.get("metadata_key_count"),
            "general_type": verify_info.get("general_type"),
            "adapter_type": verify_info.get("adapter_type"),
            "original_shapes_match": verify_info.get("checks", {}).get("original_shapes_match")
            if isinstance(verify_info.get("checks"), dict)
            else None,
            "max_abs_error": verify_info.get("max_abs_error"),
            "max_rel_error": verify_info.get("max_rel_error"),
            "values_compared": verify_info.get("values_compared"),
            "note": verify_info.get("note"),
            "fallback_reason": verify_info.get("fallback_reason"),
        },
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest.get("sha256"),
            "sha256_valid": manifest_sha_ok,
            "version": manifest.get("version"),
            "layers": len(manifest.get("layers", [])),
            "iq4_xs_tensor_count": manifest.get("iq4_xs_tensor_count"),
            "iq2_s_tensor_count": manifest.get("iq2_s_tensor_count"),
            "routed_experts_total_tensors": manifest.get("routed_experts", {}).get("total_tensors"),
            "adapted_lora_tensor_count": manifest.get("adapted_lora_tensor_count"),
            "target_bytes": manifest.get("target_bytes"),
            "target_mb": manifest.get("target_mb"),
            "actual_bytes": manifest.get("actual_bytes"),
            "actual_mb": manifest.get("actual_mb"),
            "delta_bytes": manifest.get("delta_bytes"),
            "within_target_tolerance": manifest.get("within_target_tolerance"),
            "within_budget": manifest.get("within_budget"),
            "ple_table_bytes": manifest.get("ple_table_bytes"),
            "base_gguf_bytes": manifest.get("base_gguf_bytes"),
        },
        "manifest_counts": manifest_counts,
        "abi": {
            "status": abi_report.get("status"),
            "deferred": abi_report.get("deferred", False),
            "header": abi_report.get("header"),
            "header_present": abi_report.get("header_present"),
            "compiler": abi_report.get("compiler"),
            "runtime_check": abi_report.get("runtime_check"),
            "checked_structs": abi_report.get("checked_structs", 0),
            "checked_fields": abi_report.get("checked_fields", 0),
            "checked_constants": abi_report.get("checked_constants", 0),
            "mismatch_count": len(abi_report.get("mismatches", [])),
            "mismatches": abi_report.get("mismatches", []),
            "reason": abi_report.get("reason"),
            "report_path": str(abi_report_path),
        },
    }
    print(json.dumps(_safe_jsonable(summary), indent=2, sort_keys=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
