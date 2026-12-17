"""GGUF v3 reader/writer and bounded synthetic Qwen4 model builder.

The implementation is pure Python + NumPy (NumPy is imported lazily by helpers
that need it, but the reader path itself only uses the standard library and an
mmap).  It supports the metadata value kinds used by GGUF v3, aligned
mmap-backed tensor access, and the quant block geometries required by the
Qwen4 hybrid architecture.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import mmap
import os
import re
import struct
import sys
import tempfile
import time

import numpy as np

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "DEFAULT_ALIGNMENT",
    "TensorInfo",
    "GGUFReader",
    "GGUFWriter",
    "build_synthetic_qwen4_gguf",
    "canonical_qtype",
    "qtype_n_bytes",
    "GGML_TYPE_IDS",
    "GGML_QTYPE_INFO",
]

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# GGUF metadata value type ids.
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<B",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# ggml type ids and block geometry (bytes per block, weights per block).
# Rows are: canonical name -> (ggml_type_id, block_bytes, block_weights).
GGML_QTYPE_INFO: Dict[str, Tuple[int, int, int]] = {
    "F32": (0, 4, 1),
    "F16": (1, 2, 1),
    "Q4_0": (2, 18, 32),
    "Q4_1": (3, 20, 32),
    "Q5_0": (6, 22, 32),
    "Q5_1": (7, 24, 32),
    "Q8_0": (8, 34, 32),
    "Q8_1": (9, 36, 32),
    "Q2_K": (10, 84, 256),
    "Q3_K": (11, 110, 256),
    "Q4_K": (12, 144, 256),
    "Q5_K": (13, 176, 256),
    "Q6_K": (14, 210, 256),
    "Q8_K": (15, 292, 256),
    "IQ2_XXS": (16, 66, 256),
    "IQ2_XS": (17, 74, 256),
    "IQ3_XXS": (18, 98, 256),
    "IQ1_S": (19, 50, 256),
    "IQ4_NL": (20, 18, 32),
    "IQ3_S": (21, 110, 256),
    "IQ2_S": (22, 82, 256),
    "IQ4_XS": (23, 136, 256),
    "I8": (24, 1, 1),
    "I16": (25, 2, 1),
    "I32": (26, 4, 1),
    "I64": (27, 8, 1),
    "F64": (28, 8, 1),
    "IQ1_M": (29, 56, 256),
    "BF16": (30, 2, 1),
    "TQ1_0": (34, 54, 256),
    "TQ2_0": (35, 66, 256),
}

GGML_TYPE_IDS: Dict[str, int] = {
    name: info[0] for name, info in GGML_QTYPE_INFO.items()
}
GGML_ID_TO_QTYPE: Dict[int, str] = {
    info[0]: name for name, info in GGML_QTYPE_INFO.items()
}

_QTYPE_ALIASES = {
    "FP32": "F32",
    "FLOAT32": "F32",
    "FP16": "F16",
    "FLOAT16": "F16",
    "BFLOAT16": "BF16",
    "INT8": "I8",
    "INT16": "I16",
    "INT32": "I32",
    "INT64": "I64",
    "FLOAT64": "F64",
    "FP64": "F64",
}


def canonical_qtype(qtype: str) -> str:
    """Normalize a quantization type name to its canonical GGUF spelling."""

    if not isinstance(qtype, str):
        raise TypeError("qtype must be a string")
    name = qtype.strip().upper().replace("-", "_")
    name = _QTYPE_ALIASES.get(name, name)
    if name not in GGML_QTYPE_INFO:
        raise ValueError(
            f"unsupported quantization type {qtype!r}; "
            f"known types: {', '.join(sorted(GGML_QTYPE_INFO))}"
        )
    return name


def qtype_n_bytes(qtype: str, n_elements: int) -> int:
    """Return packed byte size for ``n_elements`` weights of ``qtype``."""

    name = canonical_qtype(qtype)
    _, block_bytes, block_weights = GGML_QTYPE_INFO[name]
    n_elements = int(n_elements)
    if n_elements < 0:
        raise ValueError("n_elements must be non-negative")
    if block_weights == 1:
        return n_elements * block_bytes
    if n_elements % block_weights != 0:
        raise ValueError(
            f"n_elements={n_elements} is not divisible by block weights "
            f"{block_weights} for {name}"
        )
    return (n_elements // block_weights) * block_bytes


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return ((value + alignment - 1) // alignment) * alignment


def _pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


@dataclass
class TensorInfo:
    """Parsed GGUF tensor table entry."""

    name: str
    shape: Tuple[int, ...]
    qtype: str
    ggml_type_id: int
    offset: int
    n_elements: int
    n_bytes: int


class GGUFReader:
    """mmap-backed reader for little-endian GGUF v3 files."""

    def __init__(self, path: os.PathLike | str):
        self.path = os.fspath(path)
        self._fh = None
        self._mm: Optional[mmap.mmap] = None
        self._closed = False
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, TensorInfo] = {}
        self.alignment: int = DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self.version: int = 0
        self.tensor_count: int = 0
        self.file_size: int = 0
        try:
            self._fh = open(self.path, "rb")
            self.file_size = os.fstat(self._fh.fileno()).st_size
            if self.file_size <= 0:
                raise ValueError(f"GGUF file is empty: {self.path}")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse()
        except Exception:
            self._close_unchecked()
            raise

    # -- parsing ---------------------------------------------------------
    def _require_bytes(self, pos: int, n: int, what: str = "data") -> None:
        if pos < 0 or n < 0 or pos + n > self.file_size:
            raise ValueError(
                f"truncated GGUF {what} at offset {pos} (need {n} bytes, "
                f"file size {self.file_size})"
            )

    def _read_string(self, pos: int) -> Tuple[str, int]:
        self._require_bytes(pos, 8, "string length")
        (length,) = struct.unpack_from("<Q", self._mm, pos)
        pos += 8
        if length > self.file_size - pos:
            raise ValueError("GGUF string length exceeds file bounds")
        self._require_bytes(pos, int(length), "string")
        raw = bytes(self._mm[pos : pos + length])
        pos += int(length)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 in GGUF string") from exc
        return text, pos

    def _min_value_bytes(self, type_id: int) -> int:
        if type_id == GGUF_TYPE_STRING:
            return 8
        if type_id == GGUF_TYPE_ARRAY:
            return 12
        if type_id in _GGUF_SCALAR_FORMATS:
            return struct.calcsize(_GGUF_SCALAR_FORMATS[type_id])
        raise ValueError(f"unsupported GGUF metadata type id {type_id}")

    def _read_value(self, pos: int, type_id: int) -> Tuple[Any, int]:
        if type_id == GGUF_TYPE_STRING:
            return self._read_string(pos)
        if type_id == GGUF_TYPE_ARRAY:
            self._require_bytes(pos, 12, "array header")
            element_type, count = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            min_size = self._min_value_bytes(element_type)
            if min_size <= 0:
                raise ValueError("invalid GGUF array element size")
            if count > (self.file_size - pos) // min_size:
                raise ValueError("GGUF array count exceeds file bounds")
            if element_type == GGUF_TYPE_ARRAY:
                raise ValueError("nested GGUF metadata arrays are not supported")
            values: List[Any] = []
            for _ in range(int(count)):
                value, pos = self._read_array_element(pos, element_type)
                values.append(value)
            return values, pos
        fmt = _GGUF_SCALAR_FORMATS.get(type_id)
        if fmt is None:
            raise ValueError(f"unsupported GGUF metadata type id {type_id}")
        size = struct.calcsize(fmt)
        self._require_bytes(pos, size, "metadata value")
        value = struct.unpack_from(fmt, self._mm, pos)[0]
        pos += size
        if type_id == GGUF_TYPE_BOOL:
            value = bool(value)
        return value, pos

    def _read_array_element(self, pos: int, element_type: int) -> Tuple[Any, int]:
        if element_type == GGUF_TYPE_STRING:
            return self._read_string(pos)
        fmt = _GGUF_SCALAR_FORMATS.get(element_type)
        if fmt is None:
            raise ValueError(
                f"unsupported GGUF array element type id {element_type}"
            )
        size = struct.calcsize(fmt)
        self._require_bytes(pos, size, "array element")
        value = struct.unpack_from(fmt, self._mm, pos)[0]
        pos += size
        if element_type == GGUF_TYPE_BOOL:
            value = bool(value)
        return value, pos

    def _parse(self) -> None:
        self._require_bytes(0, 24, "header")
        magic, version, tensor_count, metadata_count = struct.unpack_from(
            "<IIQQ", self._mm, 0
        )
        if magic != GGUF_MAGIC:
            raise ValueError(
                f"bad GGUF magic 0x{magic:08X}; expected 0x{GGUF_MAGIC:08X}"
            )
        if version != GGUF_VERSION:
            raise ValueError(
                f"unsupported GGUF version {version}; expected {GGUF_VERSION}"
            )
        if metadata_count > self.file_size or tensor_count > self.file_size:
            raise ValueError("GGUF header counts exceed file size")
        self.version = version
        self.tensor_count = int(tensor_count)
        pos = 24

        metadata: Dict[str, Any] = {}
        for _ in range(int(metadata_count)):
            key, pos = self._read_string(pos)
            self._require_bytes(pos, 4, "metadata type")
            (type_id,) = struct.unpack_from("<I", self._mm, pos)
            pos += 4
            value, pos = self._read_value(pos, type_id)
            metadata[key] = value

        alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        if isinstance(alignment, bool) or not isinstance(alignment, int):
            raise ValueError("general.alignment must be an integer")
        if alignment <= 0 or alignment > (1 << 30):
            raise ValueError(f"invalid GGUF alignment {alignment}")
        self.alignment = int(alignment)
        self.metadata = metadata

        tensors: Dict[str, TensorInfo] = {}
        for _ in range(int(tensor_count)):
            name, pos = self._read_string(pos)
            self._require_bytes(pos, 4, "tensor dimension count")
            (n_dims,) = struct.unpack_from("<I", self._mm, pos)
            pos += 4
            if n_dims > 16:
                raise ValueError(f"tensor {name!r} has too many dimensions: {n_dims}")
            self._require_bytes(pos, 8 * int(n_dims) + 12, "tensor info")
            dims: List[int] = []
            for _ in range(int(n_dims)):
                (dim,) = struct.unpack_from("<Q", self._mm, pos)
                pos += 8
                if dim == 0:
                    raise ValueError(f"tensor {name!r} has zero dimension")
                dims.append(int(dim))
            raw_type, offset = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            qtype = GGML_ID_TO_QTYPE.get(int(raw_type))
            if qtype is None:
                raise ValueError(
                    f"tensor {name!r} uses unsupported ggml type id {raw_type}"
                )
            # GGUF stores dimensions fastest-first (ne[0] first); expose the
            # conventional NumPy shape order (slowest-first).
            shape = tuple(reversed(dims)) if dims else ()
            n_elements = math.prod(shape) if shape else 1
            n_bytes = qtype_n_bytes(qtype, n_elements)
            if offset % self.alignment != 0:
                raise ValueError(
                    f"tensor {name!r} offset {offset} is not aligned to "
                    f"{self.alignment}"
                )
            if name in tensors:
                raise ValueError(f"duplicate tensor name {name!r}")
            tensors[name] = TensorInfo(
                name=name,
                shape=shape,
                qtype=qtype,
                ggml_type_id=int(raw_type),
                offset=int(offset),
                n_elements=int(n_elements),
                n_bytes=int(n_bytes),
            )

        data_offset = _align_up(pos, self.alignment)
        if data_offset > self.file_size:
            raise ValueError(
                f"GGUF data offset {data_offset} exceeds file size {self.file_size}"
            )
        self.data_offset = int(data_offset)
        self.tensors = tensors
        for info in tensors.values():
            absolute = self.data_offset + info.offset
            if absolute + info.n_bytes > self.file_size:
                raise ValueError(
                    f"tensor {info.name!r} data at {absolute}+{info.n_bytes} "
                    f"exceeds file size {self.file_size}"
                )

    # -- public API ------------------------------------------------------
    def _ensure_open(self) -> None:
        if self._closed or self._mm is None:
            raise ValueError("GGUFReader is closed")

    def tensor_info(self, name: str) -> TensorInfo:
        self._ensure_open()
        try:
            return self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"unknown tensor {name!r}") from exc

    def tensor_bytes(self, name: str) -> memoryview:
        """Return a zero-copy read-only memoryview of a tensor's raw bytes."""

        self._ensure_open()
        info = self.tensor_info(name)
        start = self.data_offset + info.offset
        end = start + info.n_bytes
        base = memoryview(self._mm)
        return base[start:end].toreadonly()

    def summary(self) -> Dict[str, Any]:
        self._ensure_open()
        quant_counts = Counter(info.qtype for info in self.tensors.values())
        quant_bytes: Dict[str, int] = defaultdict(int)
        for info in self.tensors.values():
            quant_bytes[info.qtype] += info.n_bytes
        return {
            "path": self.path,
            "gguf_version": self.version,
            "alignment": self.alignment,
            "data_offset": self.data_offset,
            "file_size": self.file_size,
            "metadata_count": len(self.metadata),
            "tensor_count": len(self.tensors),
            "tensor_bytes": sum(info.n_bytes for info in self.tensors.values()),
            "quant_types": dict(sorted(quant_counts.items())),
            "quant_type_bytes": dict(sorted(quant_bytes.items())),
            "architecture": self.metadata.get("general.architecture"),
        }

    def ple_table_info(self) -> Optional[Dict[str, Any]]:
        """Return metadata for a Q8_0 PLE tensor if this GGUF carries one."""

        self._ensure_open()
        preferred = ("per_layer_token_embd.weight", "ple.ngram.q8_0")
        for name in preferred:
            info = self.tensors.get(name)
            if info is not None and info.qtype == "Q8_0" and len(info.shape) >= 2:
                return self._ple_info_dict(info)
        candidates: List[TensorInfo] = []
        for name, info in self.tensors.items():
            if info.qtype != "Q8_0" or len(info.shape) < 2:
                continue
            lowered = name.lower()
            if any(tok in lowered for tok in ("ple", "ngram", "per_layer_token_embd")):
                candidates.append(info)
        if len(candidates) == 1:
            return self._ple_info_dict(candidates[0])
        return None

    def _ple_info_dict(self, info: TensorInfo) -> Dict[str, Any]:
        rows = int(info.shape[0])
        row_elements = int(math.prod(info.shape[1:])) if len(info.shape) > 1 else 1
        try:
            row_stride = qtype_n_bytes(info.qtype, row_elements)
        except ValueError:
            row_stride = 0
        return {
            "present": True,
            "tensor": info.name,
            "name": info.name,
            "shape": list(info.shape),
            "rows": rows,
            "row_count": rows,
            "row_elements": row_elements,
            "row_stride": int(row_stride),
            "row_bytes": int(row_stride),
            "qtype": info.qtype,
            "ggml_type_id": info.ggml_type_id,
            "offset": info.offset,
            "n_elements": info.n_elements,
            "n_bytes": info.n_bytes,
            "tensor_n_bytes": info.n_bytes,
            "data_offset": self.data_offset,
            "absolute_offset": self.data_offset + info.offset,
            "header_bytes": self.data_offset,
        }

    def validate_qwen4_anatomy(self) -> Dict[str, Any]:
        """Audit Qwen4/Qwen4-Exp layer/MoE/PLE/MTP structure and quant grids."""

        self._ensure_open()
        from qwen4_diffusion import (
            QWEN4_BLOCK_SIZE,
            QWEN4_DELTANET_LAYERS,
            QWEN4_IQ2_S_BLOCK_BYTES,
            QWEN4_IQ2_S_BLOCK_WEIGHTS,
            QWEN4_IQ3_XXS_BLOCK_BYTES,
            QWEN4_IQ3_XXS_BLOCK_WEIGHTS,
            QWEN4_IQ4_XS_BLOCK_BYTES,
            QWEN4_IQ4_XS_BLOCK_WEIGHTS,
            QWEN4_Q4_0_BLOCK_BYTES,
            QWEN4_Q4_0_BLOCK_WEIGHTS,
            QWEN4_Q8_0_BLOCK_BYTES,
            QWEN4_Q8_0_BLOCK_WEIGHTS,
            QWEN4_ROUTED_EXPERTS,
            QWEN4_SPARSE_ATTN_LAYERS,
            QWEN4_TOTAL_LAYERS,
            QWEN4_TOP_K,
            Qwen4Config,
        )

        errors: List[str] = []
        warnings: List[str] = []
        metadata = self.metadata
        arch = metadata.get("general.architecture")
        layer_re = re.compile(r"^blk\.(\d+)\.(.+)$")

        def _quant_summary() -> Tuple[Dict[str, int], Dict[str, int]]:
            counts = Counter(info.qtype for info in self.tensors.values())
            byte_counts: Dict[str, int] = defaultdict(int)
            for info in self.tensors.values():
                byte_counts[info.qtype] += info.n_bytes
            return dict(sorted(counts.items())), dict(sorted(byte_counts.items()))

        packed_quant_types = frozenset(
            name
            for name, (_tid, _block_bytes, block_weights) in GGML_QTYPE_INFO.items()
            if block_weights > 1
        )

        adapter_type = metadata.get("adapter.type")
        has_any_blocks = any(name.startswith("blk.") for name in self.tensors)
        if isinstance(adapter_type, str) and adapter_type.lower() == "lora":
            quant_counts, quant_bytes = _quant_summary()
            tensor_total = sum(info.n_bytes for info in self.tensors.values())
            footprint = {
                "file_bytes": int(self.file_size),
                "file_mb": round(self.file_size / (1024.0 * 1024.0), 4),
                "data_offset": int(self.data_offset),
                "header_bytes": int(self.data_offset),
                "header_bounded": bool(self.data_offset <= 32 * 1024 * 1024),
                "tensor_bytes": int(tensor_total),
                "by_qtype": dict(sorted(quant_bytes.items())),
                "bounded_max_bytes": 32 * 1024 * 1024,
                "bounded": bool(self.file_size <= 32 * 1024 * 1024),
            }
            return {
                "valid": True,
                "format": "lora_gguf",
                "errors": [],
                "warnings": [],
                "architecture": arch,
                "adapter_type": adapter_type,
                "is_qwen4exp": bool(arch == "qwen4exp"),
                "total_layers": 0,
                "layer_count": 0,
                "block_count": 0,
                "core_layers": 0,
                "core_layer_count": 0,
                "core_layers_present": 0,
                "mtp_layers": 0,
                "mtp_layer_count": 0,
                "mtp_layer_indices": [],
                "deltanet_layers": 0,
                "sparse_attention_layers": 0,
                "expected_deltanet_layers": 0,
                "expected_sparse_attention_layers": 0,
                "routed_experts": None,
                "experts": None,
                "top_k": None,
                "block_size": QWEN4_BLOCK_SIZE,
                "tensor_count": len(self.tensors),
                "quant_types": quant_counts,
                "quant_type_bytes": quant_bytes,
                "expert_packed_tensors": 0,
                "core_expert_packed_tensors": 0,
                "expert_iq3_xxs_tensors": 0,
                "expert_quant_types": {},
                "core_expert_quant_types": {},
                "heterogeneous_expert_quant": False,
                "layer_details": [],
                "ple": {"present": False, "external": True, "qtype": None},
                "ple_table": None,
                "mtp": {"tensor_count": 0, "tensors": [], "bytes": 0, "layer_indices": []},
                "immutable_grids": {
                    "grid_id": "qwen4-lora-adapter",
                    "levels": 8,
                    "values": list(_FALLBACK_GSQ_GRID),
                    "immutable": True,
                    "symmetric": True,
                    "normalized": True,
                    "block_bytes": QWEN4_Q4_0_BLOCK_BYTES,
                    "block_weights": QWEN4_Q4_0_BLOCK_WEIGHTS,
                    "expert_tensors": 0,
                    "expert_bytes": 0,
                    "packed_raw_preserved": True,
                    "verified": True,
                    "heterogeneous": False,
                    "expert_quant_types": {},
                    "grids_by_qtype": {},
                },
                "footprint": footprint,
            }

        # A standalone GGUF PLE n-gram table has no language-model layers.
        if arch not in ("qwen4", "qwen4exp"):
            has_blocks = any(name.startswith("blk.") for name in self.tensors)
            ple_only = self.ple_table_info()
            if ple_only is not None and not has_blocks:
                quant_counts, quant_bytes = _quant_summary()
                tensor_total = sum(info.n_bytes for info in self.tensors.values())
                footprint = {
                    "file_bytes": int(self.file_size),
                    "file_mb": round(self.file_size / (1024.0 * 1024.0), 4),
                    "data_offset": int(self.data_offset),
                    "header_bytes": int(self.data_offset),
                    "header_bounded": bool(self.data_offset <= 32 * 1024 * 1024),
                    "tensor_bytes": int(tensor_total),
                    "by_qtype": dict(quant_bytes),
                    "ple_q8_0_bytes": int(ple_only["n_bytes"]),
                    "ple_table_bytes_reported": int(ple_only["n_bytes"]),
                    "bounded_max_bytes": 32 * 1024 * 1024,
                    "bounded": bool(self.file_size <= 32 * 1024 * 1024),
                }
                return {
                    "valid": True,
                    "format": "ple_gguf",
                    "errors": [],
                    "warnings": [],
                    "architecture": arch,
                    "is_qwen4exp": False,
                    "total_layers": 0,
                    "layer_count": 0,
                    "block_count": 0,
                    "core_layers": 0,
                    "core_layer_count": 0,
                    "core_layers_present": 0,
                    "mtp_layers": 0,
                    "mtp_layer_count": 0,
                    "mtp_layer_indices": [],
                    "deltanet_layers": 0,
                    "sparse_attention_layers": 0,
                    "expected_deltanet_layers": 0,
                    "expected_sparse_attention_layers": 0,
                    "routed_experts": None,
                    "experts": None,
                    "top_k": None,
                    "block_size": QWEN4_BLOCK_SIZE,
                    "tensor_count": len(self.tensors),
                    "quant_types": quant_counts,
                    "quant_type_bytes": quant_bytes,
                    "expert_packed_tensors": 0,
                    "core_expert_packed_tensors": 0,
                    "expert_iq3_xxs_tensors": 0,
                    "expert_quant_types": {},
                    "core_expert_quant_types": {},
                    "heterogeneous_expert_quant": False,
                    "layer_details": [],
                    "ple": ple_only,
                    "ple_table": ple_only,
                    "mtp": {"tensor_count": 0, "tensors": [], "bytes": 0, "layer_indices": []},
                    "immutable_grids": {
                        "grid_id": "qwen4-ngram-q8_0",
                        "levels": 8,
                        "values": list(_FALLBACK_GSQ_GRID),
                        "immutable": True,
                        "symmetric": True,
                        "normalized": True,
                        "block_bytes": QWEN4_Q8_0_BLOCK_BYTES,
                        "block_weights": QWEN4_Q8_0_BLOCK_WEIGHTS,
                        "expert_tensors": 0,
                        "expert_bytes": 0,
                        "packed_raw_preserved": True,
                        "verified": True,
                        "heterogeneous": False,
                        "expert_quant_types": {},
                        "grids_by_qtype": {
                            "Q8_0": {
                                "block_bytes": QWEN4_Q8_0_BLOCK_BYTES,
                                "block_weights": QWEN4_Q8_0_BLOCK_WEIGHTS,
                            }
                        },
                    },
                    "footprint": footprint,
                }
            errors.append(
                f"general.architecture is {arch!r}, expected 'qwen4' or 'qwen4exp'"
            )
            is_exp = False
        else:
            is_exp = arch == "qwen4exp"

        if is_exp:
            meta_layers = metadata.get("qwen4exp.block_count", metadata.get("qwen4.block_count"))
            if isinstance(meta_layers, bool) or not isinstance(meta_layers, int):
                meta_layers = metadata.get("qwen4.layer_count")
            if isinstance(meta_layers, bool) or not isinstance(meta_layers, int):
                errors.append("qwen4exp.block_count metadata is missing or not an int")
                meta_layers = None
            elif meta_layers <= 0:
                errors.append(f"qwen4exp.block_count must be positive, got {meta_layers}")
                meta_layers = None
            nextn_raw = metadata.get(
                "qwen4exp.nextn_predict_layers",
                metadata.get("qwen4.nextn_predict_layers", 0),
            )
            if isinstance(nextn_raw, bool) or not isinstance(nextn_raw, int):
                nextn_raw = 0
            if nextn_raw < 0:
                errors.append("qwen4exp.nextn_predict_layers must be non-negative")
                nextn_raw = 0
            mtp_layers_expected = int(nextn_raw)
            if meta_layers is not None and mtp_layers_expected > meta_layers:
                errors.append("nextn_predict_layers exceeds block_count")
                mtp_layers_expected = 0
            core_layers_expected = (
                int(meta_layers) - mtp_layers_expected if meta_layers is not None else 0
            )
            meta_experts = metadata.get(
                "qwen4exp.expert_count",
                metadata.get("qwen4exp.routed_experts", metadata.get("qwen4.routed_experts")),
            )
            if isinstance(meta_experts, bool) or not isinstance(meta_experts, int):
                errors.append("qwen4exp.expert_count metadata is missing or not an int")
                meta_experts = None
            elif meta_experts <= 0:
                errors.append(f"qwen4exp.expert_count must be positive, got {meta_experts}")
                meta_experts = None
            top_k_meta = metadata.get(
                "qwen4exp.expert_used_count",
                metadata.get("qwen4.used_count", QWEN4_TOP_K),
            )
            if isinstance(top_k_meta, bool) or not isinstance(top_k_meta, int):
                top_k_meta = QWEN4_TOP_K
            meta_block_size = metadata.get("qwen4exp.block_size", QWEN4_BLOCK_SIZE)
            if meta_block_size != QWEN4_BLOCK_SIZE:
                errors.append(
                    f"qwen4exp.block_size is {meta_block_size!r}, "
                    f"expected {QWEN4_BLOCK_SIZE}"
                )
            ple_table_bytes_meta = metadata.get(
                "qwen4exp.ple_table_bytes", metadata.get("qwen4.ple_table_bytes")
            )
            if ple_table_bytes_meta is not None and (
                isinstance(ple_table_bytes_meta, bool)
                or not isinstance(ple_table_bytes_meta, int)
            ):
                errors.append("qwen4exp.ple_table_bytes is not an int")
                ple_table_bytes_meta = None
            expected_grid_id = metadata.get(
                "qwen4exp.gsq_grid_id",
                metadata.get("qwen4.gsq_grid_id", "qwen4exp-gsq-rco-heterogeneous"),
            )
            grid_immutable_flag = metadata.get("qwen4.gsq_grid_immutable", True)
            if grid_immutable_flag is not True:
                errors.append("qwen4.gsq_grid_immutable must be true")
            grid_values_raw = metadata.get("qwen4.gsq_grid_levels")
            grid_levels_required = False
            require_ple_tensor = False
            recurrent_raw = metadata.get("qwen4exp.attention.recurrent_layers")
            recurrent_flags: Optional[List[bool]] = None
            if isinstance(recurrent_raw, (list, tuple)):
                if meta_layers is not None and len(recurrent_raw) < core_layers_expected:
                    errors.append(
                        "qwen4exp.attention.recurrent_layers shorter than core layers"
                    )
                else:
                    recurrent_flags = [bool(v) for v in recurrent_raw[:core_layers_expected]]
        else:
            meta_layers = metadata.get("qwen4.layer_count", metadata.get("qwen4.block_count"))
            if isinstance(meta_layers, bool) or not isinstance(meta_layers, int):
                errors.append("qwen4.layer_count metadata is missing or not an int")
                meta_layers = None
            elif meta_layers <= 0:
                errors.append(f"qwen4.layer_count must be positive, got {meta_layers}")
                meta_layers = None
            nextn_raw = metadata.get("qwen4.nextn_predict_layers", 0)
            if isinstance(nextn_raw, bool) or not isinstance(nextn_raw, int) or nextn_raw < 0:
                nextn_raw = 0
            mtp_layers_expected = int(nextn_raw)
            core_layers_expected = (
                int(meta_layers) - mtp_layers_expected if meta_layers is not None else 0
            )
            meta_experts = metadata.get("qwen4.routed_experts")
            if isinstance(meta_experts, bool) or not isinstance(meta_experts, int):
                errors.append("qwen4.routed_experts metadata is missing or not an int")
                meta_experts = None
            elif meta_experts <= 0:
                errors.append(f"qwen4.routed_experts must be positive, got {meta_experts}")
                meta_experts = None
            top_k_meta = metadata.get("qwen4.experts_per_tok", QWEN4_TOP_K)
            if isinstance(top_k_meta, bool) or not isinstance(top_k_meta, int):
                top_k_meta = QWEN4_TOP_K
            meta_block_size = metadata.get("qwen4.block_size")
            if meta_block_size != QWEN4_BLOCK_SIZE:
                errors.append(
                    f"qwen4.block_size is {meta_block_size!r}, "
                    f"expected {QWEN4_BLOCK_SIZE}"
                )
            ple_table_bytes_meta = metadata.get("qwen4.ple_table_bytes")
            if isinstance(ple_table_bytes_meta, bool) or not isinstance(
                ple_table_bytes_meta, int
            ):
                errors.append("qwen4.ple_table_bytes metadata is missing or not an int")
                ple_table_bytes_meta = None
            elif ple_table_bytes_meta != 21_760_000_000:
                errors.append(
                    f"qwen4.ple_table_bytes is {ple_table_bytes_meta}, "
                    "expected 21760000000"
                )
            expected_grid_id = Qwen4Config().gsq_grid_id
            grid_id = metadata.get("qwen4.gsq_grid_id")
            if grid_id != expected_grid_id:
                errors.append(
                    f"qwen4.gsq_grid_id is {grid_id!r}, expected {expected_grid_id!r}"
                )
            grid_immutable_flag = metadata.get("qwen4.gsq_grid_immutable", True)
            if grid_immutable_flag is not True:
                errors.append("qwen4.gsq_grid_immutable must be true")
            grid_values_raw = metadata.get("qwen4.gsq_grid_levels", list(_FALLBACK_GSQ_GRID))
            grid_levels_required = True
            require_ple_tensor = True
            recurrent_flags = None

        grid_values: List[float] = []
        grid_error = False
        fallback_grid = tuple(_FALLBACK_GSQ_GRID)
        if grid_values_raw is None:
            grid_values = list(fallback_grid)
        elif not isinstance(grid_values_raw, (list, tuple)) or len(grid_values_raw) != 8:
            if grid_levels_required:
                errors.append("qwen4.gsq_grid_levels must contain exactly 8 levels")
            grid_error = True
            grid_values = list(fallback_grid)
        else:
            try:
                grid_values = [float(v) for v in grid_values_raw]
            except (TypeError, ValueError):
                errors.append("qwen4.gsq_grid_levels must be numeric")
                grid_error = True
                grid_values = list(fallback_grid)
        if not grid_error:
            if not all(math.isfinite(v) for v in grid_values):
                errors.append("qwen4.gsq_grid_levels contains non-finite values")
                grid_error = True
            if any(grid_values[i] >= grid_values[i + 1] for i in range(len(grid_values) - 1)):
                errors.append("qwen4.gsq_grid_levels must be strictly increasing")
                grid_error = True
            if abs(max(abs(v) for v in grid_values) - 1.0) > 1e-4:
                errors.append("qwen4.gsq_grid_levels must be normalized around 1.0")
                grid_error = True
            if any(abs(grid_values[i] + grid_values[-1 - i]) > 1e-5 for i in range(len(grid_values))):
                errors.append("qwen4.gsq_grid_levels must be symmetric")
                grid_error = True

        layer_tensors: Dict[int, Dict[str, TensorInfo]] = defaultdict(dict)
        for name, info in self.tensors.items():
            match = layer_re.match(name)
            if match:
                layer_tensors[int(match.group(1))][match.group(2)] = info

        actual_indices = set(layer_tensors)
        if meta_layers is not None:
            expected_indices = set(range(int(meta_layers)))
            missing_layers = sorted(expected_indices - actual_indices)
            extra_layers = sorted(actual_indices - expected_indices)
            if missing_layers:
                errors.append(f"missing layer tensors for indices {missing_layers[:8]}")
            if extra_layers:
                errors.append(
                    f"unexpected layer indices outside 0..{int(meta_layers) - 1}: {extra_layers[:8]}"
                )
            total_layers = int(meta_layers)
        else:
            total_layers = (max(actual_indices) + 1) if actual_indices else 0

        expected_delta = (
            sum(1 for flag in recurrent_flags if flag)
            if recurrent_flags is not None
            else sum(
                1
                for idx in range(core_layers_expected)
                if (idx % 4) != 3
            )
        )
        expected_sparse = max(0, core_layers_expected - expected_delta)

        delta_layers = 0
        sparse_layers = 0
        core_layers_present = 0
        mtp_layer_indices: List[int] = []
        expert_packed_tensors = 0
        core_expert_packed_tensors = 0
        expert_iq3_xxs_tensors = 0
        expert_qtype_counts: Dict[str, int] = Counter()
        core_expert_qtype_counts: Dict[str, int] = Counter()
        layer_details: List[Dict[str, Any]] = []
        sparse_names = (
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
        )
        expert_names = (
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        )
        shared_names = (
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        )

        for layer_idx in sorted(actual_indices):
            tmap = layer_tensors[layer_idx]
            suffixes = set(tmap)
            is_core = layer_idx < core_layers_expected
            if is_core:
                core_layers_present += 1
            else:
                mtp_layer_indices.append(layer_idx)

            linear_present = any(
                s.startswith("linear_attn.")
                or s.startswith("ssm_")
                or s == "attn_qkv_gate.weight"
                for s in suffixes
            )
            sparse_present = all(name in suffixes for name in sparse_names)

            if not is_core:
                kind = "mtp"
            elif linear_present and not sparse_present:
                kind = "deltanet"
            elif sparse_present and not linear_present:
                kind = "sparse_attention"
            elif not linear_present and not sparse_present:
                kind = "missing"
                errors.append(
                    f"layer {layer_idx} has neither DeltaNet nor sparse attention tensors"
                )
            else:
                kind = "mixed"
                errors.append(
                    f"layer {layer_idx} mixes DeltaNet and sparse attention tensors"
                )

            if is_core:
                if recurrent_flags is not None and layer_idx < len(recurrent_flags):
                    expected_kind = (
                        "deltanet" if recurrent_flags[layer_idx] else "sparse_attention"
                    )
                else:
                    expected_kind = (
                        "sparse_attention" if layer_idx % 4 == 3 else "deltanet"
                    )
            else:
                expected_kind = "mtp"
            if kind in ("deltanet", "sparse_attention", "mtp") and kind != expected_kind:
                errors.append(
                    f"layer {layer_idx} kind {kind!r} does not match expected {expected_kind!r}"
                )
            if kind == "deltanet":
                delta_layers += 1
            elif kind == "sparse_attention":
                sparse_layers += 1
            elif kind == "mtp":
                if not any(
                    s.startswith("nextn.") or s.startswith("mtp.") for s in suffixes
                ):
                    warnings.append(
                        f"MTP layer {layer_idx} has no nextn.*/mtp.* companion tensors"
                    )

            if kind == "sparse_attention":
                for name in sparse_names:
                    if name not in suffixes:
                        errors.append(f"layer {layer_idx} missing {name}")
            elif kind == "deltanet":
                if not any(
                    s.startswith("linear_attn.")
                    or s.startswith("ssm_")
                    or s == "attn_qkv_gate.weight"
                    for s in suffixes
                ):
                    errors.append(f"layer {layer_idx} missing DeltaNet ssm/attn_qkv_gate tensors")

            if "ffn_gate_inp.weight" not in suffixes:
                errors.append(f"layer {layer_idx} missing ffn_gate_inp.weight")
            else:
                if meta_experts is not None and tmap["ffn_gate_inp.weight"].shape:
                    if tmap["ffn_gate_inp.weight"].shape[0] != meta_experts:
                        errors.append(
                            f"layer {layer_idx} router shape "
                            f"{tmap['ffn_gate_inp.weight'].shape} does not match "
                            f"routed_experts={meta_experts}"
                        )

            layer_expert_qtypes = set()
            for name in expert_names:
                if name not in suffixes:
                    errors.append(f"layer {layer_idx} missing {name}")
                    continue
                info = tmap[name]
                layer_expert_qtypes.add(info.qtype)
                if info.qtype not in packed_quant_types:
                    errors.append(
                        f"layer {layer_idx} {name} qtype {info.qtype!r} is not a packed expert quant type"
                    )
                else:
                    _tid, q_block_bytes, q_block_weights = GGML_QTYPE_INFO[info.qtype]
                    if info.n_elements % q_block_weights != 0:
                        errors.append(
                            f"layer {layer_idx} {name} elements {info.n_elements} "
                            f"not divisible by {q_block_weights}"
                        )
                    expected_bytes = (info.n_elements // q_block_weights) * q_block_bytes
                    if info.n_bytes != expected_bytes:
                        errors.append(
                            f"layer {layer_idx} {name} byte size {info.n_bytes}, "
                            f"expected {expected_bytes} for {info.qtype}"
                        )
                if info.shape and meta_experts is not None and info.shape[0] != meta_experts:
                    errors.append(
                        f"layer {layer_idx} {name} expert dimension {info.shape[0]} "
                        f"does not match routed_experts={meta_experts}"
                    )
                expert_packed_tensors += 1
                expert_qtype_counts[info.qtype] += 1
                if is_core:
                    core_expert_packed_tensors += 1
                    core_expert_qtype_counts[info.qtype] += 1
                if info.qtype == "IQ3_XXS":
                    expert_iq3_xxs_tensors += 1

            for name in shared_names:
                if name not in suffixes:
                    errors.append(f"layer {layer_idx} missing {name}")

            layer_details.append(
                {
                    "layer_idx": layer_idx,
                    "kind": kind,
                    "is_core": bool(is_core),
                    "tensor_count": len(tmap),
                    "expert_qtypes": sorted(layer_expert_qtypes),
                    "all_experts_packed": all(
                        q in packed_quant_types for q in layer_expert_qtypes
                    )
                    and len(layer_expert_qtypes) > 0,
                }
            )

        if delta_layers != expected_delta:
            errors.append(
                f"deltanet layer count {delta_layers}, expected {expected_delta}"
            )
        if sparse_layers != expected_sparse:
            errors.append(
                f"sparse attention layer count {sparse_layers}, expected {expected_sparse}"
            )
        if core_layers_expected == QWEN4_TOTAL_LAYERS:
            if delta_layers != QWEN4_DELTANET_LAYERS:
                errors.append(
                    f"deltanet layer count {delta_layers}, expected {QWEN4_DELTANET_LAYERS}"
                )
            if sparse_layers != QWEN4_SPARSE_ATTN_LAYERS:
                errors.append(
                    f"sparse attention layer count {sparse_layers}, expected {QWEN4_SPARSE_ATTN_LAYERS}"
                )
        if mtp_layers_expected > 0 and len(mtp_layer_indices) != mtp_layers_expected:
            errors.append(
                f"MTP layer count {len(mtp_layer_indices)}, expected {mtp_layers_expected}"
            )
        if meta_experts is not None and meta_experts != QWEN4_ROUTED_EXPERTS:
            warnings.append(
                f"routed_experts={meta_experts} differs from standard {QWEN4_ROUTED_EXPERTS}"
            )

        # PLE tensor (external in real model shards; inline in synthetic files).
        ple_tensor_info = self.ple_table_info()
        ple_info_for_tensor = self.tensors.get("ple.ngram.q8_0")
        if ple_tensor_info is not None and ple_info_for_tensor is None:
            ple_tensor_info = ple_tensor_info
        ple_primary = ple_info_for_tensor or (
            self.tensors.get("per_layer_token_embd.weight")
            if ple_tensor_info is not None else None
        )
        if ple_primary is None:
            if require_ple_tensor:
                errors.append("missing PLE tensor 'ple.ngram.q8_0'")
                ple_summary = {
                    "tensor": "ple.ngram.q8_0",
                    "present": False,
                    "qtype": None,
                    "n_elements": 0,
                    "n_bytes": 0,
                }
            else:
                row_dim = metadata.get("qwen4exp.embedding_length_per_layer_input")
                ple_summary = {
                    "tensor": None,
                    "present": False,
                    "external": True,
                    "qtype": "Q8_0",
                    "row_elements": row_dim,
                    "row_stride": (
                        int((row_dim // 32) * 34)
                        if isinstance(row_dim, int) and row_dim % 32 == 0
                        else None
                    ),
                    "n_elements": 0,
                    "n_bytes": 0,
                    "metadata_prefix": "qwen4exp.ple",
                }
        else:
            if ple_primary.qtype != "Q8_0":
                errors.append(
                    f"{ple_primary.name} qtype {ple_primary.qtype!r}, expected 'Q8_0'"
                )
            if ple_primary.n_elements % QWEN4_Q8_0_BLOCK_WEIGHTS != 0:
                errors.append(
                    f"{ple_primary.name} elements {ple_primary.n_elements} not divisible by 32"
                )
            expected_ple_bytes = (
                ple_primary.n_elements // QWEN4_Q8_0_BLOCK_WEIGHTS
            ) * QWEN4_Q8_0_BLOCK_BYTES
            if ple_primary.n_bytes != expected_ple_bytes:
                errors.append(
                    f"{ple_primary.name} byte size {ple_primary.n_bytes}, expected {expected_ple_bytes}"
                )
            ple_summary = {
                "tensor": ple_primary.name,
                "present": True,
                "external": bool(ple_primary.name == "ple.ngram.q8_0"),
                "qtype": ple_primary.qtype,
                "n_elements": ple_primary.n_elements,
                "n_bytes": ple_primary.n_bytes,
            }
            if ple_tensor_info is not None:
                ple_summary.update(
                    {
                        k: ple_tensor_info[k]
                        for k in (
                            "shape",
                            "rows",
                            "row_count",
                            "row_elements",
                            "row_stride",
                            "row_bytes",
                        )
                        if k in ple_tensor_info
                    }
                )

        # MTP / nextn tensors can be top-level mtp.* or inside the trailing block.
        mtp_infos: Dict[str, TensorInfo] = {}
        for name, info in self.tensors.items():
            match = layer_re.match(name)
            if name.startswith("mtp."):
                mtp_infos[name] = info
            elif match and int(match.group(1)) >= core_layers_expected and (
                match.group(2).startswith("nextn.") or match.group(2).startswith("mtp.")
            ):
                mtp_infos[name] = info
        if not mtp_infos:
            errors.append("missing mtp.*/nextn.* draft-head tensors")
        mtp_expected = (
            "mtp.eh_proj.weight",
            "mtp.enorm.weight",
            "mtp.hnorm.weight",
            "mtp.shared_head.weight",
        )
        if not is_exp:
            missing_mtp = [name for name in mtp_expected if name not in mtp_infos]
            if missing_mtp and mtp_infos:
                warnings.append(f"missing optional MTP tensors: {missing_mtp}")
        mtp_bytes = sum(info.n_bytes for info in mtp_infos.values())

        quant_counts, quant_bytes = _quant_summary()
        tensor_total_bytes = sum(info.n_bytes for info in self.tensors.values())

        # Footprint categories (single pass over tensor names).
        footprint_categories = {
            "expert": 0,
            "router": 0,
            "shared_expert": 0,
            "attention": 0,
            "deltanet": 0,
            "hyper_connection": 0,
            "mtp": 0,
            "ple": 0,
            "other": 0,
        }
        for name, info in self.tensors.items():
            match = layer_re.match(name)
            suffix = match.group(2) if match else name
            if match and suffix in expert_names:
                footprint_categories["expert"] += info.n_bytes
            elif suffix == "ffn_gate_inp.weight":
                footprint_categories["router"] += info.n_bytes
            elif "_shexp" in suffix:
                footprint_categories["shared_expert"] += info.n_bytes
            elif suffix in sparse_names:
                footprint_categories["attention"] += info.n_bytes
            elif (
                suffix.startswith("linear_attn.")
                or suffix.startswith("ssm_")
                or suffix == "attn_qkv_gate.weight"
            ):
                footprint_categories["deltanet"] += info.n_bytes
            elif name in mtp_infos:
                footprint_categories["mtp"] += info.n_bytes
            elif suffix.startswith("hc_") or name.startswith("output_hc_"):
                footprint_categories["hyper_connection"] += info.n_bytes
            elif name in ("ple.ngram.q8_0", "per_layer_token_embd.weight"):
                footprint_categories["ple"] += info.n_bytes
            else:
                footprint_categories["other"] += info.n_bytes

        expert_bytes_by_qtype: Dict[str, int] = defaultdict(int)
        for name, info in self.tensors.items():
            match = layer_re.match(name)
            if match and match.group(2) in expert_names:
                expert_bytes_by_qtype[info.qtype] += info.n_bytes
        expert_bytes = sum(expert_bytes_by_qtype.values())
        ple_bytes = footprint_categories["ple"]

        footprint = {
            "file_bytes": int(self.file_size),
            "file_mb": round(self.file_size / (1024.0 * 1024.0), 4),
            "data_offset": int(self.data_offset),
            "header_bytes": int(self.data_offset),
            "header_bounded": bool(self.data_offset <= 32 * 1024 * 1024),
            "tensor_bytes": int(tensor_total_bytes),
            "by_qtype": dict(sorted(quant_bytes.items())),
            "expert_iq3_xxs_bytes": int(expert_bytes),
            "expert_bytes": int(expert_bytes),
            "expert_bytes_by_qtype": dict(sorted(expert_bytes_by_qtype.items())),
            "router_bytes": int(footprint_categories["router"]),
            "shared_expert_bytes": int(footprint_categories["shared_expert"]),
            "attention_bytes": int(footprint_categories["attention"]),
            "deltanet_bytes": int(footprint_categories["deltanet"]),
            "hyper_connection_bytes": int(footprint_categories["hyper_connection"]),
            "ple_q8_0_bytes": int(ple_bytes),
            "mtp_bytes": int(mtp_bytes),
            "other_bytes": int(footprint_categories["other"]),
            "ple_table_bytes_reported": ple_table_bytes_meta,
            "bounded_max_bytes": 32 * 1024 * 1024,
            "bounded": bool(self.file_size <= 32 * 1024 * 1024),
        }

        expert_qtype_dict = dict(sorted(expert_qtype_counts.items()))
        core_expert_qtype_dict = dict(sorted(core_expert_qtype_counts.items()))
        heterogeneous = len(expert_qtype_counts) > 1
        grids_by_qtype = {
            qtype: {
                "block_bytes": GGML_QTYPE_INFO[qtype][1],
                "block_weights": GGML_QTYPE_INFO[qtype][2],
            }
            for qtype in sorted(expert_qtype_counts)
            if qtype in GGML_QTYPE_INFO
        }
        grid_ok = bool(
            grid_immutable_flag is True
            and not (grid_levels_required and grid_error)
            and expert_packed_tensors > 0
            and all(
                qtype in packed_quant_types and qtype not in ("F32", "F16", "BF16")
                for qtype in expert_qtype_counts
            )
        )
        immutable_grids = {
            "grid_id": expected_grid_id,
            "levels": 8,
            "values": grid_values,
            "immutable": bool(grid_ok),
            "symmetric": bool(not grid_error),
            "normalized": bool(not grid_error),
            "block_bytes": (
                QWEN4_IQ3_XXS_BLOCK_BYTES
                if not is_exp
                else (grids_by_qtype.get("IQ3_XXS", {}).get("block_bytes", QWEN4_IQ3_XXS_BLOCK_BYTES))
            ),
            "block_weights": (
                QWEN4_IQ3_XXS_BLOCK_WEIGHTS
                if not is_exp
                else (grids_by_qtype.get("IQ3_XXS", {}).get("block_weights", QWEN4_IQ3_XXS_BLOCK_WEIGHTS))
            ),
            "expert_tensors": int(expert_packed_tensors),
            "core_expert_tensors": int(core_expert_packed_tensors),
            "expert_iq3_xxs_tensors": int(expert_iq3_xxs_tensors),
            "expert_bytes": int(expert_bytes),
            "heterogeneous": bool(heterogeneous),
            "expert_quant_types": expert_qtype_dict,
            "core_expert_quant_types": core_expert_qtype_dict,
            "grids_by_qtype": grids_by_qtype,
            "packed_raw_preserved": bool(
                expert_packed_tensors > 0
                and all(qtype in packed_quant_types for qtype in expert_qtype_counts)
            ),
            "verified": bool(grid_ok and core_expert_packed_tensors > 0),
        }

        return {
            "valid": len(errors) == 0,
            "format": "qwen4exp_model" if is_exp else "qwen4_model",
            "errors": errors,
            "warnings": warnings,
            "architecture": arch,
            "is_qwen4exp": bool(is_exp),
            "total_layers": int(total_layers),
            "layer_count": int(total_layers),
            "block_count": int(total_layers),
            "core_layers": int(core_layers_expected),
            "core_layer_count": int(core_layers_expected),
            "core_layers_present": int(core_layers_present),
            "mtp_layers": int(len(mtp_layer_indices)),
            "mtp_layer_count": int(len(mtp_layer_indices)),
            "mtp_layer_indices": [int(i) for i in sorted(mtp_layer_indices)],
            "deltanet_layers": int(delta_layers),
            "sparse_attention_layers": int(sparse_layers),
            "expected_deltanet_layers": int(expected_delta),
            "expected_sparse_attention_layers": int(expected_sparse),
            "routed_experts": meta_experts,
            "experts": meta_experts,
            "top_k": int(top_k_meta),
            "block_size": meta_block_size,
            "tensor_count": len(self.tensors),
            "quant_types": dict(sorted(quant_counts.items())),
            "quant_type_bytes": dict(sorted(quant_bytes.items())),
            "expert_packed_tensors": int(expert_packed_tensors),
            "core_expert_packed_tensors": int(core_expert_packed_tensors),
            "expert_iq3_xxs_tensors": int(expert_iq3_xxs_tensors),
            "expert_quant_types": expert_qtype_dict,
            "core_expert_quant_types": core_expert_qtype_dict,
            "heterogeneous_expert_quant": bool(heterogeneous),
            "layer_details": layer_details,
            "ple": ple_summary,
            "ple_table": ple_tensor_info,
            "mtp": {
                "tensor_count": len(mtp_infos),
                "tensors": sorted(mtp_infos),
                "bytes": int(mtp_bytes),
                "layer_indices": [int(i) for i in sorted(mtp_layer_indices)],
            },
            "immutable_grids": immutable_grids,
            "footprint": footprint,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        mm = self._mm
        self._mm = None
        if mm is not None:
            with contextlib.suppress(BufferError, ValueError):
                mm.close()
        fh = self._fh
        self._fh = None
        if fh is not None:
            with contextlib.suppress(OSError, ValueError):
                fh.close()

    def _close_unchecked(self) -> None:
        self._closed = False
        self.close()

    def __enter__(self) -> "GGUFReader":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def __del__(self):  # pragma: no cover - defensive finalizer
        try:
            self.close()
        except Exception:
            pass


def _layer_hidden_hint(tmap: Mapping[str, TensorInfo]) -> Optional[int]:
    """Return an inferred hidden dimension from available layer tensors."""

    for name in ("ffn_gate_inp.weight", "ffn_down_shexp.weight", "attn_q.weight"):
        info = tmap.get(name)
        if info is not None and len(info.shape) >= 2:
            if name == "ffn_gate_inp.weight":
                return int(info.shape[1])
            if name == "ffn_down_shexp.weight":
                return int(info.shape[0])
            if name == "attn_q.weight":
                return int(info.shape[1])
    return None


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def _copy_metadata_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (list, tuple)):
        return type(value)(_copy_metadata_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _copy_metadata_value(v) for k, v in value.items()}
    return copy.deepcopy(value)


def _scalar_metadata_type(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        return GGUF_TYPE_BOOL
    if isinstance(value, (int, np.integer)):
        v = int(value)
        if 0 <= v <= 0xFFFFFFFF:
            return GGUF_TYPE_UINT32
        if -(2**31) <= v < 0:
            return GGUF_TYPE_INT32
        if v < 0:
            return GGUF_TYPE_INT64
        if v <= 0xFFFFFFFFFFFFFFFF:
            return GGUF_TYPE_UINT64
        raise OverflowError("metadata integer does not fit in 64 bits")
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isfinite(f) and abs(f) > float(np.finfo(np.float32).max):
            return GGUF_TYPE_FLOAT64
        return GGUF_TYPE_FLOAT32
    if isinstance(value, str):
        return GGUF_TYPE_STRING
    raise TypeError(f"unsupported GGUF metadata scalar type: {type(value).__name__}")


def _pack_scalar_payload(value: Any, type_id: int) -> bytes:
    if type_id == GGUF_TYPE_STRING:
        return _pack_string(str(value))
    fmt = _GGUF_SCALAR_FORMATS[type_id]
    if type_id == GGUF_TYPE_BOOL:
        return struct.pack(fmt, 1 if bool(value) else 0)
    if type_id in (
        GGUF_TYPE_UINT8,
        GGUF_TYPE_INT8,
        GGUF_TYPE_UINT16,
        GGUF_TYPE_INT16,
        GGUF_TYPE_UINT32,
        GGUF_TYPE_INT32,
        GGUF_TYPE_UINT64,
        GGUF_TYPE_INT64,
    ):
        return struct.pack(fmt, int(value))
    return struct.pack(fmt, float(value))


def _is_int_value(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _infer_array_element_type(values: Sequence[Any]) -> int:
    if isinstance(values, np.ndarray):
        dtype = values.dtype
        if dtype == np.bool_:
            return GGUF_TYPE_BOOL
        if dtype == np.uint8:
            return GGUF_TYPE_UINT8
        if dtype == np.int8:
            return GGUF_TYPE_INT8
        if dtype == np.uint16:
            return GGUF_TYPE_UINT16
        if dtype == np.int16:
            return GGUF_TYPE_INT16
        if dtype == np.uint32:
            return GGUF_TYPE_UINT32
        if dtype == np.int32:
            return GGUF_TYPE_INT32
        if dtype == np.uint64:
            return GGUF_TYPE_UINT64
        if dtype == np.int64:
            return GGUF_TYPE_INT64
        if dtype == np.float32:
            return GGUF_TYPE_FLOAT32
        if dtype == np.float64:
            return GGUF_TYPE_FLOAT64
        values = values.tolist()

    seq = list(values)
    if not seq:
        return GGUF_TYPE_UINT8
    if all(isinstance(v, (bool, np.bool_)) for v in seq):
        return GGUF_TYPE_BOOL
    if all(_is_int_value(v) for v in seq):
        ints = [int(v) for v in seq]
        if min(ints) >= 0:
            if max(ints) <= 0xFF:
                return GGUF_TYPE_UINT8
            if max(ints) <= 0xFFFF:
                return GGUF_TYPE_UINT16
            if max(ints) <= 0xFFFFFFFF:
                return GGUF_TYPE_UINT32
            return GGUF_TYPE_UINT64
        if min(ints) >= -(2**7) and max(ints) <= 127:
            return GGUF_TYPE_INT8
        if min(ints) >= -(2**15) and max(ints) <= 32767:
            return GGUF_TYPE_INT16
        if min(ints) >= -(2**31) and max(ints) <= 2**31 - 1:
            return GGUF_TYPE_INT32
        return GGUF_TYPE_INT64
    if all(
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        for v in seq
    ):
        floats = [float(v) for v in seq]
        if any(
            math.isfinite(f) and abs(f) > float(np.finfo(np.float32).max)
            for f in floats
        ):
            return GGUF_TYPE_FLOAT64
        return GGUF_TYPE_FLOAT32
    if all(isinstance(v, str) for v in seq):
        return GGUF_TYPE_STRING
    raise TypeError("GGUF metadata arrays must be flat and homogeneous")


def _encode_metadata_array(values: Any) -> bytes:
    if isinstance(values, (bytes, bytearray)):
        seq = list(values)
        element_type = GGUF_TYPE_UINT8
    else:
        seq = values.tolist() if isinstance(values, np.ndarray) else list(values)
        element_type = _infer_array_element_type(values)
    payload = struct.pack("<IQ", element_type, len(seq))
    if element_type == GGUF_TYPE_STRING:
        for item in seq:
            payload += _pack_string(str(item))
    else:
        for item in seq:
            payload += _pack_scalar_payload(item, element_type)
    return struct.pack("<I", GGUF_TYPE_ARRAY) + payload


def _encode_metadata_value(value: Any) -> bytes:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple, np.ndarray, bytes, bytearray)):
        return _encode_metadata_array(value)
    type_id = _scalar_metadata_type(value)
    return struct.pack("<I", type_id) + _pack_scalar_payload(value, type_id)


def _quantize_q8_0_array(values: Any) -> bytes:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size % 32 != 0:
        raise ValueError("Q8_0 quantization requires n_elements divisible by 32")
    blocks = arr.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    scale_f16 = scale.astype(np.float16)
    scale_used = np.where(
        scale_f16.astype(np.float32) > 0.0,
        scale_f16.astype(np.float32),
        1.0,
    )
    quant = np.rint(blocks / scale_used[:, None]).clip(-127, 127).astype(np.int8)
    raw = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    scale_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(-1, 2)
    raw[:, :2] = scale_bytes
    raw[:, 2:] = quant.view(np.uint8)
    return raw.tobytes()


def _quantize_q4_0_array(values: Any) -> bytes:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size % 32 != 0:
        raise ValueError("Q4_0 quantization requires n_elements divisible by 32")
    blocks = arr.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scale = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
    scale_f16 = scale.astype(np.float16)
    scale_used = np.where(
        scale_f16.astype(np.float32) > 0.0,
        scale_f16.astype(np.float32),
        1.0,
    )
    quant = np.rint(blocks / scale_used[:, None]).clip(-8, 7).astype(np.int32) + 8
    quant = quant.clip(0, 15).astype(np.uint8)
    nibbles = quant[:, :16] | (quant[:, 16:] << 4)
    raw = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    raw[:, :2] = scale_f16.astype("<f2").view(np.uint8).reshape(-1, 2)
    raw[:, 2:] = nibbles
    return raw.tobytes()


class GGUFWriter:
    """Deterministic little-endian GGUF v3 writer."""

    def __init__(self, path: os.PathLike | str, alignment: int = DEFAULT_ALIGNMENT):
        if isinstance(alignment, bool) or not isinstance(alignment, int):
            raise TypeError("alignment must be an integer")
        if alignment <= 0:
            raise ValueError("alignment must be positive")
        self.path = os.fspath(path)
        self.alignment = int(alignment)
        self.metadata: Dict[str, Any] = {}
        self.tensors: List[Dict[str, Any]] = []
        self._tensor_names: set[str] = set()

    def add_metadata(self, key: str, value: Any) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("metadata key must be a non-empty string")
        if key == "general.alignment":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("general.alignment must be an integer")
            if int(value) != self.alignment:
                raise ValueError(
                    f"general.alignment={value} does not match writer alignment "
                    f"{self.alignment}"
                )
        # Validate value encodability eagerly.
        _encode_metadata_value(value)
        self.metadata[key] = _copy_metadata_value(value)

    def add_tensor(
        self,
        name: str,
        array: Any,
        qtype: str = "F32",
    ) -> None:
        arr = np.asarray(array)
        if arr.ndim == 0:
            raise ValueError("tensor array must have at least one dimension")
        if any(int(dim) <= 0 for dim in arr.shape):
            raise ValueError("tensor dimensions must be positive")
        quant = canonical_qtype(qtype)
        shape = tuple(int(dim) for dim in arr.shape)
        n_elements = math.prod(shape)
        if quant == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif quant == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif quant == "F64":
            raw = np.ascontiguousarray(arr, dtype="<f8").tobytes()
        elif quant == "I8":
            raw = np.ascontiguousarray(arr, dtype="i1").tobytes()
        elif quant == "I16":
            raw = np.ascontiguousarray(arr, dtype="<i2").tobytes()
        elif quant == "I32":
            raw = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        elif quant == "I64":
            raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        elif quant == "BF16":
            f32 = np.ascontiguousarray(arr, dtype="<f4")
            bits = f32.view("<u4")
            # Round-to-nearest-even conversion from float32 to bfloat16.
            rounded = bits + 0x7FFF + ((bits >> 16) & 1)
            bf16 = (rounded >> 16).astype("<u2")
            raw = bf16.tobytes()
        elif quant == "Q8_0":
            raw = _quantize_q8_0_array(arr)
        elif quant == "Q4_0":
            raw = _quantize_q4_0_array(arr)
        elif quant == "IQ3_XXS":
            if arr.dtype != np.uint8:
                raise ValueError(
                    "IQ3_XXS tensors must be supplied as packed uint8 bytes via "
                    "add_raw_tensor (or a uint8 array matching the packed size)"
                )
            expected = qtype_n_bytes("IQ3_XXS", n_elements)
            if arr.size != expected:
                raise ValueError(
                    f"packed IQ3_XXS byte count {arr.size} does not match "
                    f"expected {expected} for shape {shape}"
                )
            raw = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        else:
            raise ValueError(
                f"add_tensor cannot quantize to {quant}; use add_raw_tensor"
            )
        self.add_raw_tensor(name, shape, quant, raw)

    def add_raw_tensor(
        self,
        name: str,
        shape: Sequence[int],
        qtype: str,
        raw_bytes: Any,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("tensor name must be a non-empty string")
        if name in self._tensor_names:
            raise ValueError(f"duplicate tensor name {name!r}")
        shape_tuple = tuple(int(dim) for dim in shape)
        if not shape_tuple:
            raise ValueError("tensor shape must have at least one dimension")
        if any(dim <= 0 for dim in shape_tuple):
            raise ValueError("tensor dimensions must be positive")
        quant = canonical_qtype(qtype)
        n_elements = math.prod(shape_tuple)
        expected = qtype_n_bytes(quant, n_elements)
        raw = bytes(raw_bytes)
        if len(raw) != expected:
            raise ValueError(
                f"tensor {name!r} raw length {len(raw)} does not match expected "
                f"{expected} bytes for {quant} shape {shape_tuple}"
            )
        self.tensors.append(
            {
                "name": name,
                "shape": shape_tuple,
                "qtype": quant,
                "ggml_type_id": GGML_TYPE_IDS[quant],
                "n_elements": n_elements,
                "n_bytes": expected,
                "raw": raw,
            }
        )
        self._tensor_names.add(name)

    def _prefix_bytes(self, metadata: Mapping[str, Any], offsets: Sequence[int]) -> bytes:
        parts: List[bytes] = [
            struct.pack(
                "<IIQQ",
                GGUF_MAGIC,
                GGUF_VERSION,
                len(self.tensors),
                len(metadata),
            )
        ]
        for key, value in metadata.items():
            parts.append(_pack_string(key))
            parts.append(_encode_metadata_value(value))
        for spec, offset in zip(self.tensors, offsets):
            parts.append(_pack_string(spec["name"]))
            shape = spec["shape"]
            parts.append(struct.pack("<I", len(shape)))
            for dim in reversed(shape):
                parts.append(struct.pack("<Q", int(dim)))
            parts.append(
                struct.pack(
                    "<IQ",
                    GGML_TYPE_IDS[spec["qtype"]],
                    int(offset),
                )
            )
        return b"".join(parts)

    def write(self) -> Dict[str, Any]:
        metadata: "OrderedDict[str, Any]" = OrderedDict()
        metadata["general.alignment"] = self.alignment
        for key, value in self.metadata.items():
            if key == "general.alignment":
                continue
            metadata[key] = value

        offsets: List[int] = []
        cursor = 0
        for spec in self.tensors:
            cursor = _align_up(cursor, self.alignment)
            offsets.append(cursor)
            cursor += spec["n_bytes"]
        data_length = cursor

        prefix = self._prefix_bytes(metadata, offsets)
        data_offset = _align_up(len(prefix), self.alignment)

        path = Path(self.path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(prefix)
                if data_offset > len(prefix):
                    handle.write(b"\x00" * (data_offset - len(prefix)))
                written = 0
                for index, spec in enumerate(self.tensors):
                    target_offset = offsets[index]
                    if target_offset > written:
                        handle.write(b"\x00" * (target_offset - written))
                        written = target_offset
                    handle.write(spec["raw"])
                    written += spec["n_bytes"]
                if written != data_length:
                    raise RuntimeError("internal GGUF data length mismatch")
            os.replace(tmp_path, path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise

        file_size = data_offset + data_length
        return {
            "path": str(path),
            "file_bytes": int(file_size),
            "alignment": self.alignment,
            "data_offset": int(data_offset),
            "metadata_count": len(metadata),
            "tensor_count": len(self.tensors),
            "tensor_bytes": int(sum(spec["n_bytes"] for spec in self.tensors)),
        }


# ---------------------------------------------------------------------------
# Synthetic Qwen4 GGUF builder
# ---------------------------------------------------------------------------

_FALLBACK_GSQ_GRID = (
    -1.0,
    -0.624508917,
    -0.351312429,
    -0.113894224,
    0.113894224,
    0.351312429,
    0.624508917,
    1.0,
)


def _make_iq3_xxs_raw(n_blocks: int, rng: Any) -> bytes:
    """Build deterministic packed IQ3_XXS bytes: fp16 scale + 96 index bytes."""

    raw = np.empty((int(n_blocks), 98), dtype=np.uint8)
    raw[:, :2] = np.array([0x00, 0x3C], dtype=np.uint8)  # fp16 1.0
    raw[:, 2:] = rng.integers(
        0, 256, size=(int(n_blocks), 96), dtype=np.uint8
    )
    return raw.tobytes()


def _make_q8_0_raw(n_blocks: int, rng: Any) -> bytes:
    """Build deterministic packed Q8_0 bytes: fp16 scale + 32 int8 values."""

    raw = np.empty((int(n_blocks), 34), dtype=np.uint8)
    raw[:, :2] = np.array([0x00, 0x3C], dtype=np.uint8)  # fp16 1.0
    raw[:, 2:] = rng.integers(0, 256, size=(int(n_blocks), 32), dtype=np.uint8)
    return raw.tobytes()


def build_synthetic_qwen4_gguf(
    path: os.PathLike | str,
    layer_count: int = 40,
    experts: int = 256,
    tiny: bool = True,
    seed: int = 0,
) -> Dict[str, Any]:
    """Build a bounded, valid GGUF v3 file with the full Qwen4 anatomy."""

    started = time.perf_counter()
    if isinstance(layer_count, bool) or not isinstance(layer_count, int):
        raise TypeError("layer_count must be an integer")
    if layer_count <= 0:
        raise ValueError("layer_count must be positive")
    if isinstance(experts, bool) or not isinstance(experts, int):
        raise TypeError("experts must be an integer")
    if experts <= 0:
        raise ValueError("experts must be positive")
    from qwen4_diffusion import Qwen4Config

    cfg = Qwen4Config.tiny(num_hidden_layers=layer_count)
    if tiny:
        hidden = cfg.hidden_size
        intermediate = cfg.moe_intermediate_size
        shared_intermediate = cfg.shared_expert_intermediate_size
        n_heads = cfg.num_attention_heads
        n_kv_heads = cfg.num_key_value_heads
        head_dim = cfg.head_dim
        dn_heads = cfg.deltanet_num_heads
        dn_key_dim = cfg.deltanet_key_dim
        dn_value_dim = cfg.deltanet_value_dim
        dn_conv = cfg.deltanet_conv_kernel
        vocab = cfg.vocab_size
    else:
        # Still compact enough to remain a few megabytes while exercising
        # wider hidden/attention/router shapes and multi-block expert tensors.
        hidden = 64
        intermediate = 8
        shared_intermediate = 8
        n_heads = 4
        n_kv_heads = 2
        head_dim = 8
        dn_heads = 4
        dn_key_dim = 8
        dn_value_dim = 8
        dn_conv = 4
        vocab = 256

    if (hidden * intermediate) % 256 != 0:
        raise ValueError("synthetic hidden*intermediate must be divisible by 256")

    expected_sparse = sum(
        1 for idx in range(layer_count) if cfg.layer_kind(idx) == "sparse_attention"
    )
    expected_delta = layer_count - expected_sparse

    rng = np.random.default_rng(int(seed))
    writer = GGUFWriter(path, alignment=32)

    writer.add_metadata("general.architecture", "qwen4")
    writer.add_metadata("general.name", "Qwen4-Hybrid-Diffusion-Synthetic")
    writer.add_metadata("qwen4.layer_count", int(layer_count))
    writer.add_metadata("qwen4.block_size", 16)
    writer.add_metadata("qwen4.routed_experts", int(experts))
    writer.add_metadata("qwen4.ple_table_bytes", 21_760_000_000)
    writer.add_metadata("qwen4.gsq_grid_id", cfg.gsq_grid_id)
    writer.add_metadata("qwen4.experts_per_tok", 8)
    writer.add_metadata("qwen4.hidden_size", int(hidden))
    writer.add_metadata("qwen4.moe_intermediate_size", int(intermediate))
    writer.add_metadata("qwen4.shared_expert_intermediate_size", int(shared_intermediate))
    writer.add_metadata("qwen4.deltanet_layers", int(expected_delta))
    writer.add_metadata("qwen4.sparse_attention_layers", int(expected_sparse))
    writer.add_metadata("qwen4.mtp_draft_tokens", 3)
    writer.add_metadata("qwen4.ple_row_bytes", 4096)
    writer.add_metadata("qwen4.gsq_grid_levels", list(_FALLBACK_GSQ_GRID))
    writer.add_metadata("qwen4.gsq_grid_immutable", True)

    # Global embedding / norm / output tensors (small synthetic dimensions).
    writer.add_tensor(
        "token_embd.weight",
        np.zeros((vocab, hidden), dtype=np.float32),
        "F32",
    )
    writer.add_tensor(
        "output_norm.weight",
        np.ones((hidden,), dtype=np.float32),
        "F32",
    )
    writer.add_tensor(
        "output.weight",
        np.zeros((vocab, hidden), dtype=np.float32),
        "F32",
    )

    # PLE n-gram table, represented as a small valid Q8_0 tensor.
    ple_rows = 64
    ple_row_weights = 1024
    ple_elements = ple_rows * ple_row_weights
    ple_raw = _make_q8_0_raw(ple_elements // 32, rng)
    writer.add_raw_tensor(
        "ple.ngram.q8_0",
        (ple_rows, ple_row_weights),
        "Q8_0",
        ple_raw,
    )

    # MTP draft head.
    writer.add_tensor(
        "mtp.eh_proj.weight",
        np.zeros((hidden, 2 * hidden), dtype=np.float32),
        "F32",
    )
    writer.add_tensor("mtp.enorm.weight", np.ones((hidden,), dtype=np.float32), "F32")
    writer.add_tensor("mtp.hnorm.weight", np.ones((hidden,), dtype=np.float32), "F32")
    writer.add_tensor(
        "mtp.shared_head.weight",
        np.zeros((vocab, hidden), dtype=np.float32),
        "F32",
    )

    qkv_dim = 2 * dn_key_dim * dn_heads + dn_value_dim * dn_heads
    dn_out_dim = dn_value_dim * dn_heads
    sparse_q_dim = n_heads * head_dim
    sparse_kv_dim = n_kv_heads * head_dim
    expert_elements_per_expert = hidden * intermediate
    expert_blocks_per_expert = expert_elements_per_expert // 256

    for layer_idx in range(layer_count):
        kind = cfg.layer_kind(layer_idx)
        prefix = f"blk.{layer_idx}"

        writer.add_tensor(
            f"{prefix}.attn_norm.weight",
            np.ones((hidden,), dtype=np.float32),
            "F32",
        )
        writer.add_tensor(
            f"{prefix}.ffn_norm.weight",
            np.ones((hidden,), dtype=np.float32),
            "F32",
        )

        if kind == "sparse_attention":
            writer.add_tensor(
                f"{prefix}.attn_q.weight",
                np.zeros((sparse_q_dim, hidden), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.attn_k.weight",
                np.zeros((sparse_kv_dim, hidden), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.attn_v.weight",
                np.zeros((sparse_kv_dim, hidden), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.attn_output.weight",
                np.zeros((hidden, sparse_q_dim), dtype=np.float32),
                "F32",
            )
        else:
            writer.add_tensor(
                f"{prefix}.linear_attn.in_proj_qkv.weight",
                np.zeros((qkv_dim, hidden), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.linear_attn.in_proj_gate.weight",
                np.zeros((dn_out_dim, hidden), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.linear_attn.out_proj.weight",
                np.zeros((hidden, dn_out_dim), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.linear_attn.conv1d.weight",
                np.zeros((dn_out_dim, 1, dn_conv), dtype=np.float32),
                "F32",
            )
            writer.add_tensor(
                f"{prefix}.linear_attn.norm.weight",
                np.ones((hidden,), dtype=np.float32),
                "F32",
            )

        writer.add_tensor(
            f"{prefix}.ffn_gate_inp.weight",
            np.zeros((experts, hidden), dtype=np.float32),
            "F32",
        )
        n_expert_blocks = experts * expert_blocks_per_expert
        for proj in ("gate", "up"):
            writer.add_raw_tensor(
                f"{prefix}.ffn_{proj}_exps.weight",
                (experts, intermediate, hidden),
                "IQ3_XXS",
                _make_iq3_xxs_raw(n_expert_blocks, rng),
            )
        writer.add_raw_tensor(
            f"{prefix}.ffn_down_exps.weight",
            (experts, hidden, intermediate),
            "IQ3_XXS",
            _make_iq3_xxs_raw(n_expert_blocks, rng),
        )
        writer.add_tensor(
            f"{prefix}.ffn_gate_shexp.weight",
            np.zeros((shared_intermediate, hidden), dtype=np.float32),
            "F32",
        )
        writer.add_tensor(
            f"{prefix}.ffn_up_shexp.weight",
            np.zeros((shared_intermediate, hidden), dtype=np.float32),
            "F32",
        )
        writer.add_tensor(
            f"{prefix}.ffn_down_shexp.weight",
            np.zeros((hidden, shared_intermediate), dtype=np.float32),
            "F32",
        )

    summary = writer.write()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    quant_counts = Counter(spec["qtype"] for spec in writer.tensors)
    quant_bytes: Dict[str, int] = defaultdict(int)
    for spec in writer.tensors:
        quant_bytes[spec["qtype"]] += spec["n_bytes"]
    summary.update(
        {
            "path": str(path),
            "layer_count": int(layer_count),
            "total_layers": int(layer_count),
            "deltanet_layers": int(expected_delta),
            "sparse_attention_layers": int(expected_sparse),
            "experts": int(experts),
            "routed_experts": int(experts),
            "ple_table_bytes": 21_760_000_000,
            "gsq_grid_id": cfg.gsq_grid_id,
            "gsq_grid_levels": list(_FALLBACK_GSQ_GRID),
            "immutable_grids": {
                "grid_id": cfg.gsq_grid_id,
                "levels": 8,
                "values": list(_FALLBACK_GSQ_GRID),
                "immutable": True,
                "block_bytes": 98,
                "block_weights": 256,
            },
            "metadata": dict(writer.metadata),
            "quant_types": dict(sorted(quant_counts.items())),
            "quant_type_bytes": dict(sorted(quant_bytes.items())),
            "tensor_count": len(writer.tensors),
            "tensor_names": [spec["name"] for spec in writer.tensors],
            "seed": int(seed),
            "tiny": bool(tiny),
            "build_ms": round(elapsed_ms, 3),
        }
    )
    return summary


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GGUF v3 reader/writer smoke test and Qwen4 anatomy audit."
    )
    parser.add_argument("--dry-run", action="store_true", help="build and audit a synthetic GGUF")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--input", "--gguf", dest="input_path", default=None, help="read an existing GGUF file")
    parser.add_argument("--layers", type=int, default=40, help="synthetic layer count")
    parser.add_argument("--experts", type=int, default=256, help="synthetic expert count")
    parser.add_argument("--seed", type=int, default=0, help="synthetic random seed")
    parser.add_argument("--no-tiny", action="store_true", help="use wider synthetic shapes")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    started = time.perf_counter()
    if args.input_path and not args.dry_run:
        try:
            with GGUFReader(args.input_path) as reader:
                anatomy = reader.validate_qwen4_anatomy()
                summary = reader.summary()
        except (OSError, ValueError) as exc:
            if args.json:
                print(json.dumps({"valid": False, "error": str(exc)}, indent=2, sort_keys=True))
            else:
                print(f"error: {exc}", file=sys.stderr)
            return 2
        payload = {
            "mode": "inspect",
            "path": args.input_path,
            "valid": anatomy["valid"],
            "anatomy": anatomy,
            "summary": summary,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if anatomy["valid"] else 1

    if not args.dry_run and not args.input_path:
        if args.json:
            print(json.dumps({"valid": False, "error": "--dry-run or --input is required"}))
        else:
            print("error: --dry-run or --input is required", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="qwen4_gguf_") as tmpdir:
        path = Path(tmpdir) / "synthetic_qwen4.gguf"
        built = build_synthetic_qwen4_gguf(
            path,
            layer_count=args.layers,
            experts=args.experts,
            tiny=not args.no_tiny,
            seed=args.seed,
        )
        with GGUFReader(path) as reader:
            anatomy = reader.validate_qwen4_anatomy()
            summary = reader.summary()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload = {
        "mode": "dry-run",
        "dry_run": True,
        "valid": bool(anatomy["valid"]),
        "build": {
            k: built[k]
            for k in (
                "file_bytes",
                "alignment",
                "data_offset",
                "tensor_count",
                "tensor_bytes",
                "layer_count",
                "deltanet_layers",
                "sparse_attention_layers",
                "experts",
                "quant_types",
            )
        },
        "summary": summary,
        "anatomy": anatomy,
        "elapsed_ms": round(elapsed_ms, 3),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"GGUF dry-run: valid={anatomy['valid']} layers={anatomy['total_layers']} "
            f"delta={anatomy['deltanet_layers']} sparse={anatomy['sparse_attention_layers']} "
            f"experts={anatomy['routed_experts']} bytes={summary['file_size']} "
            f"elapsed_ms={payload['elapsed_ms']}"
        )
    return 0 if anatomy["valid"] or args.dry_run else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
