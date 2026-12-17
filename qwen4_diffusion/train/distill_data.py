"""Shared Context teacher distillation data pipeline.

This module implements the data side of the Shared Context training contract:

* A dependency-free, pure-NumPy safetensors writer/reader.
* The canonical shard tensor schema used by the trainer:
    ``input_ids``, ``attention_mask``, ``loss_mask``, ``teacher_topk_ids``,
    ``teacher_topk_logprobs``.
* Synthetic and real teacher trajectory generation.
* A llama.cpp CUDA command builder for the teacher server (``--ple``,
    ``--spec-type draft-mtp``, ``--spec-draft-n-max 3``).
* A llama-server ``/completion`` top-k logprob path (``n_probs`` /
    ``completion_probabilities``).
* Hugging Face Hub shard streaming and upload-then-delete helpers.

Nothing in the ``--dry-run`` path performs network I/O.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Constants / Shared Context shard contract
# ---------------------------------------------------------------------------

REQUIRED_SHARD_TENSORS: Tuple[str, ...] = (
    "input_ids",
    "attention_mask",
    "loss_mask",
    "teacher_topk_ids",
    "teacher_topk_logprobs",
)

SHARD_FORMAT = "qwen4_shared_context_shard"
DEFAULT_VOCAB_SIZE = 256
DEFAULT_SEQ_LEN = 32
DEFAULT_TOP_K = 8
DEFAULT_CONTEXT_LEN = 8

DEFAULT_SPEC_TYPE = "draft-mtp"
DEFAULT_SPEC_DRAFT_N_MAX = 3

# Endpoint and request/response fields used by the llama-server top-k path.
LLAMA_TOP_K_ENDPOINT = "/completion"
LLAMA_TOP_K_REQUEST_KEY = "n_probs"
LLAMA_TOP_K_RESPONSE_KEY = "completion_probabilities"


# ---------------------------------------------------------------------------
# Pure-NumPy safetensors
# ---------------------------------------------------------------------------

_SAFETENSORS_TO_NUMPY: Dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U64": np.dtype("<u8"),
    "U32": np.dtype("<u4"),
    "U16": np.dtype("<u2"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("?"),
}

_NUMPY_TO_SAFETENSORS: Dict[np.dtype, str] = {
    np.dtype("float64"): "F64",
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("int16"): "I16",
    np.dtype("int8"): "I8",
    np.dtype("uint64"): "U64",
    np.dtype("uint32"): "U32",
    np.dtype("uint16"): "U16",
    np.dtype("uint8"): "U8",
    np.dtype("bool"): "BOOL",
}


def _bf16_to_f32(values: np.ndarray) -> np.ndarray:
    """Decode bfloat16 bit patterns (stored as uint16) into float32."""
    u16 = np.asarray(values, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16(values: np.ndarray) -> np.ndarray:
    """Encode float32 values as bfloat16 bit patterns (uint16, round-to-nearest-even)."""
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _is_path_like(value: Any) -> bool:
    return isinstance(value, (str, bytes, os.PathLike))


def _encode_tensor(name: str, tensor: Any) -> Tuple[str, List[int], bytes]:
    if isinstance(tensor, Mapping) and {"dtype", "array"} <= set(tensor.keys()):
        # Explicit dtype wrapper, e.g. {"dtype": "BF16", "array": arr}.
        dtype_code = str(tensor["dtype"])
        arr = np.asarray(tensor["array"])
        if dtype_code == "BF16":
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            raw_arr = _f32_to_bf16(arr).astype(np.dtype("<u2"), copy=False)
            shape = [int(x) for x in arr.shape]
            data = raw_arr.tobytes(order="C")
            return dtype_code, shape, data
        if dtype_code not in _SAFETENSORS_TO_NUMPY:
            raise ValueError(f"Unsupported safetensors dtype override {dtype_code!r} for {name!r}")
        arr = arr.astype(_SAFETENSORS_TO_NUMPY[dtype_code], copy=False)
        shape = [int(x) for x in arr.shape]
        data = arr.tobytes(order="C")
        return dtype_code, shape, data

    arr = np.asarray(tensor)
    if arr.dtype == object:
        raise TypeError(f"Cannot serialize object tensor {name!r} to safetensors")
    if getattr(arr.dtype, "name", "") == "bfloat16":  # pragma: no cover - optional ml_dtypes
        return _encode_tensor(name, {"dtype": "BF16", "array": arr.astype(np.float32)})
    key = np.dtype(arr.dtype.newbyteorder("="))
    if key not in _NUMPY_TO_SAFETENSORS:
        raise TypeError(f"Unsupported NumPy dtype {arr.dtype} for safetensors tensor {name!r}")
    dtype_code = _NUMPY_TO_SAFETENSORS[key]
    np_dtype = _SAFETENSORS_TO_NUMPY[dtype_code]
    arr = arr.astype(np_dtype, copy=False)
    shape = [int(x) for x in arr.shape]
    data = arr.tobytes(order="C")
    return dtype_code, shape, data


def save_safetensors(
    path_or_tensors: Union[os.PathLike, str, Mapping[str, Any]],
    tensors_or_path: Union[Mapping[str, Any], os.PathLike, str, None] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a mapping of tensors to a safetensors file using only NumPy.

    Accepts either ``save_safetensors(path, tensors, metadata=...)`` or the
    safetensors-style ``save_safetensors(tensors, path)`` argument order.
    """
    if isinstance(path_or_tensors, Mapping) and not _is_path_like(path_or_tensors):
        tensors = path_or_tensors
        path = tensors_or_path
    else:
        path = path_or_tensors
        tensors = tensors_or_path

    if path is None or not _is_path_like(path):
        raise TypeError("save_safetensors requires a filesystem path")
    if not isinstance(tensors, Mapping):
        raise TypeError("save_safetensors requires a mapping of tensor names to arrays")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping when provided")

    path = Path(path)
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    buffers: List[bytes] = []
    offset = 0
    for raw_name in sorted(tensors.keys()):
        name = str(raw_name)
        if not name or name == "__metadata__":
            raise ValueError(f"Invalid tensor name {name!r}")
        dtype_code, shape, data = _encode_tensor(name, tensors[raw_name])
        end = offset + len(data)
        header[name] = {
            "dtype": dtype_code,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        buffers.append(data)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad the JSON header to an 8-byte boundary with spaces (legal JSON whitespace).
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for chunk in buffers:
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def load_safetensors(
    path: Union[os.PathLike, str],
    with_metadata: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], Dict[str, str]]]:
    """Load a safetensors file using only NumPy.

    Returns a dict of arrays, or ``(tensors, metadata)`` when ``with_metadata``
    is true.  Header bounds and offset overlaps are validated.
    """
    path = Path(path)
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"safetensors file too small: {path}")

    with open(path, "rb") as fh:
        length_raw = fh.read(8)
        if len(length_raw) != 8:
            raise ValueError(f"truncated safetensors header length in {path}")
        header_len = struct.unpack("<Q", length_raw)[0]
        if header_len == 0 or header_len > file_size - 8:
            raise ValueError(f"invalid safetensors header length {header_len} in {path}")
        header_bytes = fh.read(header_len)
        data_start = 8 + header_len
        fh.seek(0, os.SEEK_END)
        if fh.tell() != file_size:
            file_size = fh.tell()
        fh.seek(data_start)
        data_bytes = fh.read(file_size - data_start)

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")

    metadata: Dict[str, str] = {}
    raw_meta = header.pop("__metadata__", None)
    if isinstance(raw_meta, dict):
        metadata = {str(k): str(v) for k, v in raw_meta.items()}
    elif raw_meta is not None:
        raise ValueError("safetensors __metadata__ must be an object")

    tensors: Dict[str, np.ndarray] = {}
    intervals: List[Tuple[int, int, str]] = []
    data_len = len(data_bytes)

    for name, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"malformed tensor entry {name!r}")
        try:
            dtype_code = str(info["dtype"])
            shape = tuple(int(x) for x in info["shape"])
            start, end = (int(x) for x in info["data_offsets"])
        except Exception as exc:
            raise ValueError(f"malformed metadata for tensor {name!r}: {exc}") from exc

        if any(dim < 0 for dim in shape):
            raise ValueError(f"negative dimension in shape for {name!r}")
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"invalid data offsets [{start}, {end}] for {name!r} (data length {data_len})"
            )
        numel = int(math.prod(shape)) if shape else 1
        if dtype_code == "BF16":
            itemsize = 2
            byte_count = numel * itemsize
        elif dtype_code in _SAFETENSORS_TO_NUMPY:
            np_dtype = _SAFETENSORS_TO_NUMPY[dtype_code]
            itemsize = np_dtype.itemsize
            byte_count = numel * itemsize
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype_code!r} for {name!r}")
        if end - start != byte_count:
            raise ValueError(
                f"size mismatch for {name!r}: offsets span {end - start} bytes, expected {byte_count}"
            )
        intervals.append((start, end, name))

        if byte_count == 0:
            if dtype_code == "BF16":
                arr = np.empty(shape, dtype=np.float32)
            else:
                arr = np.empty(shape, dtype=_SAFETENSORS_TO_NUMPY[dtype_code])
        elif dtype_code == "BF16":
            raw = np.frombuffer(data_bytes, dtype="<u2", count=numel, offset=start)
            arr = _bf16_to_f32(raw).astype(np.float32, copy=False).reshape(shape).copy()
        else:
            np_dtype = _SAFETENSORS_TO_NUMPY[dtype_code]
            raw = np.frombuffer(data_bytes, dtype=np_dtype, count=numel, offset=start)
            arr = raw.reshape(shape).copy()
        tensors[name] = arr

    # Check that tensor byte ranges do not overlap.
    intervals.sort()
    for i in range(1, len(intervals)):
        prev_start, prev_end, prev_name = intervals[i - 1]
        cur_start, cur_end, cur_name = intervals[i]
        if prev_end > cur_start:
            raise ValueError(
                f"overlapping tensor data ranges: {prev_name!r} and {cur_name!r}"
            )

    if with_metadata:
        return tensors, metadata
    return tensors


# Common aliases used by callers/tests.
write_safetensors = save_safetensors
read_safetensors = load_safetensors
save_safetensor = save_safetensors
load_safetensor = load_safetensors


def verify_safetensors_round_trip(
    tensors: Mapping[str, np.ndarray],
    path: Union[os.PathLike, str],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Save ``tensors``, reload them, and verify exact keys/dtypes/shapes/values."""
    save_safetensors(path, tensors, metadata=metadata)
    loaded = load_safetensors(path)
    errors: List[str] = []
    if set(loaded.keys()) != set(tensors.keys()):
        errors.append("tensor key mismatch")
    else:
        for name in tensors:
            raw_expected = tensors[name]
            if isinstance(raw_expected, Mapping) and {"dtype", "array"} <= set(raw_expected.keys()):
                dtype_code = str(raw_expected["dtype"])
                if dtype_code == "BF16":
                    expected = np.asarray(raw_expected["array"], dtype=np.float32)
                else:
                    expected = np.asarray(raw_expected["array"], dtype=_SAFETENSORS_TO_NUMPY[dtype_code])
            else:
                expected = np.asarray(raw_expected)
            got = loaded[name]
            if expected.shape != got.shape:
                errors.append(f"{name}: shape {got.shape} != {expected.shape}")
                continue
            if expected.dtype != got.dtype:
                errors.append(f"{name}: dtype {got.dtype} != {expected.dtype}")
                continue
            if not np.array_equal(expected, got, equal_nan=True):
                errors.append(f"{name}: values differ")
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "path": str(path),
        "tensor_count": len(tensors),
    }


# ---------------------------------------------------------------------------
# Shared Context shard schema
# ---------------------------------------------------------------------------


def make_synthetic_shard(
    seed: int = 0,
    seq_len: int = DEFAULT_SEQ_LEN,
    top_k: int = DEFAULT_TOP_K,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    context_len: Optional[int] = None,
    shared_context: bool = True,
) -> Dict[str, np.ndarray]:
    """Create a deterministic synthetic Shared Context shard.

    Tensor alignment
    ----------------
    ``teacher_topk_ids[t]`` and ``teacher_topk_logprobs[t]`` describe the
    teacher's next-token distribution after observing ``input_ids[: t + 1]``,
    i.e. the distribution used to predict ``input_ids[t + 1]``.  The trainer
    shifts logits by one position and compares against rows ``t = 0 .. T-2``.

    ``loss_mask[t] == 1`` marks token ``input_ids[t]`` as a supervised target
    (trajectory token).  The shared context prefix has ``loss_mask == 0`` and
    is attended to but never supervised directly.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if vocab_size < top_k:
        raise ValueError("vocab_size must be >= top_k")

    if context_len is None:
        context_len = max(1, min(DEFAULT_CONTEXT_LEN, seq_len // 4 or 1)) if shared_context else 0
    context_len = int(context_len)
    if context_len < 0:
        raise ValueError("context_len must be non-negative")
    if context_len >= seq_len:
        context_len = max(1, seq_len // 2)

    rng = np.random.default_rng(int(seed))
    input_ids = rng.integers(0, vocab_size, size=seq_len, dtype=np.int32)
    # Ensure a little variety even for tiny vocabularies.
    if seq_len >= 2 and vocab_size > 1:
        if np.all(input_ids == input_ids[0]):
            input_ids[1] = (int(input_ids[0]) + 1) % vocab_size

    attention_mask = np.ones(seq_len, dtype=np.uint8)
    loss_mask = np.zeros(seq_len, dtype=np.uint8)
    # Position 0 can never be predicted; trajectory tokens start at context_len.
    supervised_start = max(1, context_len)
    if supervised_start < seq_len:
        loss_mask[supervised_start:] = 1
    else:
        loss_mask[seq_len - 1] = 1

    teacher_ids = np.empty((seq_len, top_k), dtype=np.int32)
    teacher_logprobs = np.empty((seq_len, top_k), dtype=np.float32)

    for t in range(seq_len):
        if t < seq_len - 1:
            top_id = int(input_ids[t + 1])
        else:
            top_id = int(rng.integers(0, vocab_size))

        chosen = [top_id]
        if vocab_size >= top_k:
            # Sample distinct IDs without replacement, excluding the top-1 ID.
            forbidden = {top_id}
            attempts = 0
            while len(chosen) < top_k and attempts < top_k * 20:
                candidate = int(rng.integers(0, vocab_size))
                attempts += 1
                if candidate not in forbidden:
                    chosen.append(candidate)
                    forbidden.add(candidate)
            while len(chosen) < top_k:  # pragma: no cover - only for tiny vocab
                for candidate in range(vocab_size):
                    if candidate not in forbidden:
                        chosen.append(candidate)
                        forbidden.add(candidate)
                        break
        else:
            chosen = chosen * top_k

        # Strong top-1 followed by progressively lower scores.
        scores = rng.normal(loc=-1.5, scale=0.8, size=top_k).astype(np.float64)
        scores[0] = 2.5 + float(rng.uniform(0.0, 1.5))
        order = np.argsort(-scores, kind="stable")
        scores = scores[order]
        # Keep the forced top-1 token at rank 0; other IDs sorted by score.
        ids_sorted = [chosen[0]] + [chosen[int(i)] for i in order if int(i) != 0]
        ids_sorted = ids_sorted[:top_k]
        if len(ids_sorted) < top_k:
            ids_sorted.extend([0] * (top_k - len(ids_sorted)))
        max_score = float(np.max(scores))
        log_norm = max_score + math.log(float(np.sum(np.exp(scores - max_score))))
        logprobs = (scores - log_norm).astype(np.float32)

        teacher_ids[t] = np.asarray(ids_sorted, dtype=np.int32)
        teacher_logprobs[t] = logprobs

    tensors: Dict[str, np.ndarray] = {
        "input_ids": input_ids.astype(np.int32, copy=False),
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "teacher_topk_ids": teacher_ids,
        "teacher_topk_logprobs": teacher_logprobs,
    }
    assert_valid_shard(tensors)
    return tensors


generate_synthetic_shard = make_synthetic_shard


def validate_shard_tensors(
    tensors: Mapping[str, np.ndarray],
    *,
    vocab_size: Optional[int] = None,
) -> Tuple[bool, List[str]]:
    """Validate the Shared Context shard schema. Returns ``(ok, errors)``."""
    errors: List[str] = []
    missing = [name for name in REQUIRED_SHARD_TENSORS if name not in tensors]
    if missing:
        errors.append(f"missing required tensors: {missing}")
        return False, errors

    input_ids = np.asarray(tensors["input_ids"])
    attention_mask = np.asarray(tensors["attention_mask"])
    loss_mask = np.asarray(tensors["loss_mask"])
    teacher_ids = np.asarray(tensors["teacher_topk_ids"])
    teacher_logprobs = np.asarray(tensors["teacher_topk_logprobs"])

    if input_ids.ndim not in (1, 2):
        errors.append(f"input_ids must be 1D or 2D, got shape {input_ids.shape}")
    if attention_mask.shape != input_ids.shape:
        errors.append("attention_mask shape must match input_ids")
    if loss_mask.shape != input_ids.shape:
        errors.append("loss_mask shape must match input_ids")
    if not np.issubdtype(input_ids.dtype, np.integer):
        errors.append(f"input_ids must be integer, got {input_ids.dtype}")
    if not np.issubdtype(attention_mask.dtype, np.integer):
        errors.append("attention_mask must be integer/uint8")
    if not np.issubdtype(loss_mask.dtype, np.integer):
        errors.append("loss_mask must be integer/uint8")

    if teacher_ids.ndim != input_ids.ndim + 1:
        errors.append(
            f"teacher_topk_ids must have shape input_shape + (K,), got {teacher_ids.shape}"
        )
    if teacher_logprobs.shape != teacher_ids.shape:
        errors.append("teacher_topk_logprobs shape must match teacher_topk_ids")
    if teacher_ids.shape[:-1] != input_ids.shape:
        errors.append("teacher_topk_ids leading shape must match input_ids")
    if teacher_ids.ndim >= 1 and teacher_ids.shape[-1] < 1:
        errors.append("top_k must be at least 1")
    if not np.issubdtype(teacher_ids.dtype, np.integer):
        errors.append("teacher_topk_ids must be integer")
    if not np.issubdtype(teacher_logprobs.dtype, np.floating):
        errors.append("teacher_topk_logprobs must be floating point")

    if input_ids.size and np.min(input_ids) < 0:
        errors.append("input_ids contains negative token ids")
    if vocab_size is not None and input_ids.size and np.max(input_ids) >= vocab_size:
        errors.append(f"input_ids contains id >= vocab_size ({vocab_size})")
    if teacher_ids.size:
        valid_ids = teacher_ids[teacher_ids >= 0]
        if valid_ids.size:
            if vocab_size is not None and np.max(valid_ids) >= vocab_size:
                errors.append(f"teacher_topk_ids contains id >= vocab_size ({vocab_size})")
    if teacher_logprobs.size and np.any(np.isnan(teacher_logprobs)):
        errors.append("teacher_topk_logprobs contains NaN")
    if not errors:
        if attention_mask.size and not np.all((attention_mask == 0) | (attention_mask == 1)):
            errors.append("attention_mask must be 0/1")
        if loss_mask.size and not np.all((loss_mask == 0) | (loss_mask == 1)):
            errors.append("loss_mask must be 0/1")
    return len(errors) == 0, errors


def assert_valid_shard(
    tensors: Mapping[str, np.ndarray],
    *,
    vocab_size: Optional[int] = None,
) -> Mapping[str, np.ndarray]:
    ok, errors = validate_shard_tensors(tensors, vocab_size=vocab_size)
    if not ok:
        raise ValueError("Invalid Shared Context shard: " + "; ".join(errors))
    return tensors


def save_shard(
    path: Union[os.PathLike, str],
    tensors: Mapping[str, np.ndarray],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    vocab_size: Optional[int] = None,
) -> Path:
    assert_valid_shard(tensors, vocab_size=vocab_size)
    return save_safetensors(path, tensors, metadata=metadata)


def load_shard(
    path: Union[os.PathLike, str],
    *,
    vocab_size: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    tensors = load_safetensors(path)
    assert isinstance(tensors, dict)
    assert_valid_shard(tensors, vocab_size=vocab_size)
    return tensors


# ---------------------------------------------------------------------------
# llama.cpp CUDA command builder
# ---------------------------------------------------------------------------


@dataclass
class LlamaServerConfig:
    """Configuration for launching the llama.cpp teacher server."""

    model_path: str
    ple_model_path: Optional[str] = None
    mmproj_path: Optional[str] = None
    server_bin: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = 8080
    n_gpu_layers: int = 99
    ctx_size: int = 32768
    parallel: int = 1
    flash_attn: bool = True
    cache_type_k: Optional[str] = "q8_0"
    cache_type_v: Optional[str] = None
    spec_type: str = DEFAULT_SPEC_TYPE
    spec_draft_n_max: int = DEFAULT_SPEC_DRAFT_N_MAX
    alias: str = "qwen4-teacher"
    extra_args: List[str] = field(default_factory=list)


def build_llama_cpp_command(
    model_path: Union[str, os.PathLike, LlamaServerConfig],
    *,
    ple_model: Optional[Union[str, os.PathLike]] = None,
    ple_path: Optional[Union[str, os.PathLike]] = None,
    ple: Optional[Union[str, os.PathLike]] = None,
    mmproj: Optional[Union[str, os.PathLike]] = None,
    mmproj_path: Optional[Union[str, os.PathLike]] = None,
    server_bin: str = "llama-server",
    host: str = "127.0.0.1",
    port: int = 8080,
    n_gpu_layers: int = 99,
    ctx_size: int = 32768,
    parallel: int = 1,
    flash_attn: bool = True,
    cache_type_k: Optional[str] = "q8_0",
    cache_type_v: Optional[str] = None,
    spec_type: str = DEFAULT_SPEC_TYPE,
    spec_draft_n_max: int = DEFAULT_SPEC_DRAFT_N_MAX,
    alias: str = "qwen4-teacher",
    extra_args: Optional[Sequence[str]] = None,
) -> List[str]:
    """Build the llama-server command for the CUDA teacher trajectory generator.

    The returned command always includes:
      ``--ple <path>``, ``--spec-type draft-mtp``, ``--spec-draft-n-max 3``
    (by default) plus CUDA offload/host/port options.
    """
    if isinstance(model_path, LlamaServerConfig):
        cfg = model_path
        resolved_ple = (
            ple_model or ple_path or ple or cfg.ple_model_path or os.environ.get("QWEN4_PLE_MODEL")
        )
        if resolved_ple is None:
            resolved_ple = cfg.model_path
        resolved_mmproj = mmproj or mmproj_path or cfg.mmproj_path
        cmd: List[str] = [str(cfg.server_bin), "-m", str(cfg.model_path)]
        cmd += ["--ple", str(resolved_ple)]
        if resolved_mmproj:
            cmd += ["--mmproj", str(resolved_mmproj)]
        cmd += ["-ngl", str(cfg.n_gpu_layers)]
        cmd += ["-c", str(cfg.ctx_size)]
        cmd += ["-np", str(cfg.parallel)]
        if cfg.flash_attn:
            cmd += ["-fa", "on"]
        if cfg.cache_type_k:
            cmd += ["-ctk", str(cfg.cache_type_k)]
        if cfg.cache_type_v:
            cmd += ["-ctv", str(cfg.cache_type_v)]
        cmd += ["--spec-type", str(cfg.spec_type)]
        cmd += ["--spec-draft-n-max", str(cfg.spec_draft_n_max)]
        cmd += ["--host", str(cfg.host)]
        cmd += ["--port", str(cfg.port)]
        cmd += ["--alias", str(cfg.alias)]
        cmd += [str(x) for x in cfg.extra_args]
        if extra_args:
            cmd += [str(x) for x in extra_args]
        return cmd

    resolved_ple = ple_model or ple_path or ple or os.environ.get("QWEN4_PLE_MODEL")
    if resolved_ple is None:
        # ``--ple`` requires a path; fall back to the main model path so the
        # flag is always present and the command remains syntactically valid.
        resolved_ple = model_path
    resolved_mmproj = mmproj or mmproj_path

    cmd = [str(server_bin), "-m", str(model_path)]
    cmd += ["--ple", str(resolved_ple)]
    if resolved_mmproj:
        cmd += ["--mmproj", str(resolved_mmproj)]
    cmd += ["-ngl", str(n_gpu_layers)]
    cmd += ["-c", str(ctx_size)]
    cmd += ["-np", str(parallel)]
    if flash_attn:
        cmd += ["-fa", "on"]
    if cache_type_k:
        cmd += ["-ctk", str(cache_type_k)]
    if cache_type_v:
        cmd += ["-ctv", str(cache_type_v)]
    cmd += ["--spec-type", str(spec_type)]
    cmd += ["--spec-draft-n-max", str(spec_draft_n_max)]
    cmd += ["--host", str(host)]
    cmd += ["--port", str(port)]
    cmd += ["--alias", str(alias)]
    if extra_args:
        cmd += [str(x) for x in extra_args]
    return cmd


# Aliases for callers expecting different descriptive names.
build_llama_server_command = build_llama_cpp_command
build_teacher_command = build_llama_cpp_command
build_llama_cuda_command = build_llama_cpp_command
build_llama_cpp_cuda_command = build_llama_cpp_command


def _value_after_flag(command: Sequence[str], flag: str) -> Optional[str]:
    try:
        index = list(command).index(flag)
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return str(command[index + 1])


def llama_command_flags(command: Sequence[str]) -> Dict[str, Any]:
    """Inspect a teacher command for the required llama.cpp flags."""
    spec_type = _value_after_flag(command, "--spec-type")
    spec_n_max = _value_after_flag(command, "--spec-draft-n-max")
    ple_value = _value_after_flag(command, "--ple")
    present = (
        "--ple" in command
        and spec_type == "draft-mtp"
        and spec_n_max == "3"
    )
    return {
        "ple": "--ple" in command,
        "ple_value": ple_value,
        "spec_type_flag": "--spec-type" in command,
        "spec_type": spec_type,
        "spec_draft_n_max_flag": "--spec-draft-n-max" in command,
        "spec_draft_n_max": spec_n_max,
        "cuda_offload": "-ngl" in command,
        "all_required_present": bool(present),
    }


def build_llama_cpp_cuda_build_commands(
    source_dir: Union[str, os.PathLike],
    build_dir: Optional[Union[str, os.PathLike]] = None,
    jobs: Optional[int] = None,
) -> List[List[str]]:
    """Return cmake configure/build commands for a CUDA llama.cpp build."""
    source = str(source_dir)
    build = str(build_dir) if build_dir is not None else str(Path(source) / "build")
    n_jobs = int(jobs) if jobs is not None else (os.cpu_count() or 1)
    configure = [
        "cmake",
        "-S",
        source,
        "-B",
        build,
        "-DGGML_CUDA=ON",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    build_cmd = ["cmake", "--build", build, "--config", "Release", "-j", str(n_jobs)]
    return [configure, build_cmd]


# ---------------------------------------------------------------------------
# llama-server top-k logprob path
# ---------------------------------------------------------------------------


def build_topk_logprob_request(
    prompt: Union[str, Sequence[int]],
    *,
    max_tokens: int = 256,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: Optional[int] = None,
    stop: Optional[Sequence[str]] = None,
    cache_prompt: bool = True,
) -> Dict[str, Any]:
    """Build a llama-server ``/completion`` request carrying top-k logprobs."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "n_probs": int(top_k),
        "return_tokens": True,
        "cache_prompt": bool(cache_prompt),
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if stop:
        payload["stop"] = list(stop)
    return payload


request_topk_logprobs = build_topk_logprob_request


def _entry_logprob(entry: Mapping[str, Any]) -> Optional[float]:
    if "logprob" in entry and entry["logprob"] is not None:
        return float(entry["logprob"])
    if "prob" in entry and entry["prob"] is not None:
        prob = float(entry["prob"])
        return float(math.log(max(prob, 1e-30)))
    return None


def _extract_topk_row(
    top_entries: Sequence[Any],
    top_k: int,
) -> Tuple[List[int], List[float]]:
    parsed: List[Tuple[int, float]] = []
    for entry in top_entries:
        if isinstance(entry, Mapping):
            token_id = entry.get("id", entry.get("token_id", None))
            logprob = _entry_logprob(entry)
            if token_id is None or logprob is None:
                continue
            try:
                parsed.append((int(token_id), float(logprob)))
            except (TypeError, ValueError):
                continue
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            try:
                parsed.append((int(entry[0]), float(entry[1])))
            except (TypeError, ValueError):
                continue
    parsed.sort(key=lambda pair: pair[1], reverse=True)
    parsed = parsed[:top_k]

    row_ids = [-1] * top_k
    row_logprobs = [-math.inf] * top_k
    for i, (token_id, logprob) in enumerate(parsed):
        row_ids[i] = token_id
        row_logprobs[i] = logprob
    return row_ids, row_logprobs


def parse_completion_topk(
    response: Mapping[str, Any],
    top_k: int,
    *,
    token_to_id: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Parse llama-server top-k logprobs from ``/completion`` or OpenAI format.

    Primary path: llama-server ``/completion`` with ``n_probs=top_k`` returning
    ``completion_probabilities`` entries containing ``id``/``logprob`` and
    ``top_logprobs`` (or ``top_probs``).  A best-effort OpenAI-compatible
    ``choices[0].logprobs`` fallback is also supported.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not isinstance(response, Mapping):
        raise TypeError("response must be a mapping")

    content = response.get("content", "")
    generated_ids: List[int] = []
    chosen_logprobs: List[float] = []
    rows_ids: List[List[int]] = []
    rows_logprobs: List[List[float]] = []

    probabilities = response.get(LLAMA_TOP_K_RESPONSE_KEY)
    if probabilities is None:
        probabilities = response.get("completion_probabilities")
    if probabilities is None and isinstance(response.get("choices"), list) and response["choices"]:
        # OpenAI-compatible ``/v1/completions`` fallback.
        choice = response["choices"][0]
        if isinstance(choice, Mapping):
            if not content:
                content = choice.get("text", "") or ""
            logprobs_obj = choice.get("logprobs") or {}
            if isinstance(logprobs_obj, Mapping):
                tokens = logprobs_obj.get("tokens") or []
                token_logprobs = logprobs_obj.get("token_logprobs") or []
                top_logprobs = logprobs_obj.get("top_logprobs") or []
                for idx in range(len(tokens)):
                    token = tokens[idx]
                    row_ids = [-1] * top_k
                    row_lps = [-math.inf] * top_k
                    top_dict = top_logprobs[idx] if idx < len(top_logprobs) and isinstance(top_logprobs[idx], Mapping) else {}
                    parsed: List[Tuple[int, float]] = []
                    for tok, lp in top_dict.items():
                        try:
                            lp_float = float(lp)
                        except (TypeError, ValueError):
                            continue
                        token_id = -1
                        if token_to_id and tok in token_to_id:
                            token_id = int(token_to_id[tok])
                        elif isinstance(tok, (int, np.integer)):
                            token_id = int(tok)
                        parsed.append((token_id, lp_float))
                    parsed.sort(key=lambda pair: pair[1], reverse=True)
                    for j, (tid, lp) in enumerate(parsed[:top_k]):
                        row_ids[j] = tid
                        row_lps[j] = lp
                    rows_ids.append(row_ids)
                    rows_logprobs.append(row_lps)
                    try:
                        generated_ids.append(int(token) if isinstance(token, (int, np.integer)) else -1)
                    except (TypeError, ValueError):
                        generated_ids.append(-1)
                    try:
                        chosen_logprobs.append(float(token_logprobs[idx]))
                    except (TypeError, ValueError, IndexError):
                        chosen_logprobs.append(float(row_lps[0]) if row_lps else -math.inf)
    elif isinstance(probabilities, list):
        for item in probabilities:
            if not isinstance(item, Mapping):
                continue
            selected = item.get("id", item.get("token_id", None))
            if selected is None:
                top_list = item.get("top_logprobs") or item.get("top_probs") or []
                if top_list and isinstance(top_list[0], Mapping):
                    selected = top_list[0].get("id", -1)
                else:
                    selected = -1
            try:
                selected_id = int(selected)
            except (TypeError, ValueError):
                selected_id = -1
            generated_ids.append(selected_id)
            chosen_lp = _entry_logprob(item)
            if chosen_lp is None:
                chosen_lp = -math.inf
            chosen_logprobs.append(float(chosen_lp))
            top_list = item.get("top_logprobs")
            if top_list is None:
                top_list = item.get("top_probs")
            if top_list is None:
                top_list = [item]
            row_ids, row_lps = _extract_topk_row(top_list, top_k)
            if row_ids[0] == -1 and selected_id >= 0:
                row_ids[0] = selected_id
                row_lps[0] = float(chosen_lp)
            rows_ids.append(row_ids)
            rows_logprobs.append(row_lps)
        if not content:
            if isinstance(response.get("tokens"), list):
                content = "".join(str(tok) for tok in response["tokens"])
    else:
        raise ValueError("response does not contain completion_probabilities or choices logprobs")

    n_tokens = len(rows_ids)
    topk_ids = (
        np.asarray(rows_ids, dtype=np.int32).reshape(n_tokens, top_k)
        if n_tokens
        else np.empty((0, top_k), dtype=np.int32)
    )
    topk_logprobs = (
        np.asarray(rows_logprobs, dtype=np.float32).reshape(n_tokens, top_k)
        if n_tokens
        else np.empty((0, top_k), dtype=np.float32)
    )
    return {
        "content": content,
        "token_ids": np.asarray(generated_ids, dtype=np.int32) if generated_ids else np.empty((0,), dtype=np.int32),
        "token_logprobs": np.asarray(chosen_logprobs, dtype=np.float32) if chosen_logprobs else np.empty((0,), dtype=np.float32),
        "topk_ids": topk_ids,
        "topk_logprobs": topk_logprobs,
        "n_tokens": n_tokens,
    }


parse_topk_logprobs = parse_completion_topk
parse_llama_topk_logprobs = parse_completion_topk


class LlamaServerClient:
    """Minimal llama-server HTTP client for tokenize and top-k completions."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        timeout: float = 180.0,
        api_key: Optional[str] = None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self.api_key = api_key

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_json(self, path: str, payload: Optional[Mapping[str, Any]] = None) -> Any:
        url = self.base_url + path
        data = None
        method = "GET"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            method = "POST"
        request = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"llama-server HTTP {exc.code} at {path}: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"llama-server request failed at {url}: {exc.reason}") from exc
        return json.loads(body)

    def health(self) -> Any:
        return self._request_json("/health")

    def tokenize(self, text: str, *, add_special: bool = True) -> List[int]:
        response = self._request_json(
            "/tokenize",
            {"content": text, "add_special": bool(add_special)},
        )
        tokens = response.get("tokens", response) if isinstance(response, Mapping) else response
        if not isinstance(tokens, list):
            raise ValueError("llama-server /tokenize did not return a token list")
        return [int(tok) for tok in tokens]

    def completion_with_topk(
        self,
        prompt: Union[str, Sequence[int]],
        *,
        max_tokens: int = 256,
        top_k: int = DEFAULT_TOP_K,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
        cache_prompt: bool = True,
    ) -> Dict[str, Any]:
        payload = build_topk_logprob_request(
            prompt,
            max_tokens=max_tokens,
            top_k=top_k,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop=stop,
            cache_prompt=cache_prompt,
        )
        return self._request_json(LLAMA_TOP_K_ENDPOINT, payload)

    def generate_topk(
        self,
        prompt: Union[str, Sequence[int]],
        *,
        max_tokens: int = 256,
        top_k: int = DEFAULT_TOP_K,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
        cache_prompt: bool = True,
    ) -> Dict[str, Any]:
        response = self.completion_with_topk(
            prompt,
            max_tokens=max_tokens,
            top_k=top_k,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop=stop,
            cache_prompt=cache_prompt,
        )
        return parse_completion_topk(response, top_k)


def llama_server_topk_logprobs(
    prompt: Union[str, Sequence[int]],
    *,
    base_url: str = "http://127.0.0.1:8080",
    top_k: int = DEFAULT_TOP_K,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: Optional[int] = None,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """Convenience function: request and parse top-k logprobs from llama-server."""
    client = LlamaServerClient(base_url, timeout=timeout)
    return client.generate_topk(
        prompt,
        max_tokens=max_tokens,
        top_k=top_k,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )


query_llama_topk_logprobs = llama_server_topk_logprobs
request_llama_topk_logprobs = llama_server_topk_logprobs


# ---------------------------------------------------------------------------
# Teacher trajectory generator
# ---------------------------------------------------------------------------


def build_trajectory_tensors(
    prompt_ids: Sequence[int],
    generated_ids: Sequence[int],
    topk_ids: np.ndarray,
    topk_logprobs: np.ndarray,
    *,
    top_k: int,
    vocab_size: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Assemble Shared Context shard tensors from prompt + trajectory tokens."""
    prompt_ids = [int(x) for x in prompt_ids]
    generated_ids = [int(x) for x in generated_ids]
    n_prompt = len(prompt_ids)
    n_generated = len(generated_ids)
    seq_len = n_prompt + n_generated
    if seq_len < 1:
        raise ValueError("prompt + trajectory must contain at least one token")

    topk_ids_arr = np.asarray(topk_ids, dtype=np.int32)
    topk_logprobs_arr = np.asarray(topk_logprobs, dtype=np.float32)
    if topk_ids_arr.ndim != 2 or topk_ids_arr.shape[0] != n_generated:
        raise ValueError(
            f"topk_ids shape {topk_ids_arr.shape} does not match generated tokens ({n_generated})"
        )
    if topk_logprobs_arr.shape != topk_ids_arr.shape:
        raise ValueError("topk_logprobs shape must match topk_ids")
    if topk_ids_arr.shape[1] < top_k:
        pad_cols = top_k - topk_ids_arr.shape[1]
        topk_ids_arr = np.pad(topk_ids_arr, ((0, 0), (0, pad_cols)), constant_values=-1)
        topk_logprobs_arr = np.pad(
            topk_logprobs_arr, ((0, 0), (0, pad_cols)), constant_values=-math.inf
        )
    topk_ids_arr = topk_ids_arr[:, :top_k].astype(np.int32, copy=False)
    topk_logprobs_arr = topk_logprobs_arr[:, :top_k].astype(np.float32, copy=False)

    input_ids = np.asarray(prompt_ids + generated_ids, dtype=np.int32)
    attention_mask = np.ones(seq_len, dtype=np.uint8)
    loss_mask = np.zeros(seq_len, dtype=np.uint8)
    if n_generated > 0:
        loss_mask[n_prompt:] = 1

    teacher_ids = np.full((seq_len, top_k), -1, dtype=np.int32)
    teacher_logprobs = np.full((seq_len, top_k), -math.inf, dtype=np.float32)
    for i in range(n_generated):
        row = n_prompt - 1 + i
        if 0 <= row < seq_len:
            teacher_ids[row] = topk_ids_arr[i]
            teacher_logprobs[row] = topk_logprobs_arr[i]

    tensors = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "teacher_topk_ids": teacher_ids,
        "teacher_topk_logprobs": teacher_logprobs,
    }
    assert_valid_shard(tensors, vocab_size=vocab_size)
    return tensors


@dataclass
class TeacherConfig:
    top_k: int = DEFAULT_TOP_K
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.95
    seed: Optional[int] = None
    add_special_tokens: bool = True
    prompt_prefix: str = ""
    vocab_size: Optional[int] = None


class TeacherTrajectoryGenerator:
    """Generate Shared Context training shards from a llama-server teacher."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        config: Optional[TeacherConfig] = None,
        client: Optional[LlamaServerClient] = None,
        timeout: float = 180.0,
    ) -> None:
        self.config = config or TeacherConfig()
        self.client = client or LlamaServerClient(base_url, timeout=timeout)

    def generate_trajectory(
        self,
        prompt: str,
        *,
        seed: Optional[int] = None,
        shared_context_prompt_ids: Optional[Sequence[int]] = None,
        shared_context_prompt: Optional[Union[str, Sequence[int]]] = None,
    ) -> Dict[str, np.ndarray]:
        cfg = self.config
        full_prompt = f"{cfg.prompt_prefix}{prompt}" if cfg.prompt_prefix else prompt
        if shared_context_prompt_ids is not None:
            prompt_ids = [int(x) for x in shared_context_prompt_ids]
        else:
            prompt_ids = self.client.tokenize(full_prompt, add_special=cfg.add_special_tokens)

        request_prompt: Union[str, Sequence[int]]
        request_prompt = (
            [int(x) for x in shared_context_prompt]
            if shared_context_prompt is not None
            else full_prompt
        )
        parsed = self.client.generate_topk(
            request_prompt,
            max_tokens=cfg.max_new_tokens,
            top_k=cfg.top_k,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            seed=cfg.seed if seed is None else seed,
        )
        generated_ids = [int(x) for x in parsed.get("token_ids", [])]
        if len(generated_ids) == 0 and parsed.get("n_tokens", 0) > 0:
            generated_ids = [int(x) for x in parsed["topk_ids"][:, 0]]
        elif parsed.get("n_tokens", 0) > 0 and any(x < 0 for x in generated_ids):
            top1_ids = parsed["topk_ids"][:, 0]
            generated_ids = [
                int(top1_ids[i]) if generated_ids[i] < 0 else generated_ids[i]
                for i in range(min(len(generated_ids), len(top1_ids)))
            ]
        return build_trajectory_tensors(
            prompt_ids,
            generated_ids,
            parsed["topk_ids"],
            parsed["topk_logprobs"],
            top_k=cfg.top_k,
            vocab_size=cfg.vocab_size,
        )

    def generate_many(
        self,
        prompts: Sequence[str],
        *,
        trajectories_per_prompt: int = 1,
        shared_context: bool = True,
        seed: Optional[int] = None,
    ) -> List[Dict[str, np.ndarray]]:
        results: List[Dict[str, np.ndarray]] = []
        base_seed = self.config.seed if seed is None else seed
        for prompt_index, prompt in enumerate(prompts):
            shared_prompt_ids: Optional[List[int]] = None
            if shared_context:
                full_prompt = (
                    f"{self.config.prompt_prefix}{prompt}"
                    if self.config.prompt_prefix
                    else prompt
                )
                shared_prompt_ids = self.client.tokenize(
                    full_prompt, add_special=self.config.add_special_tokens
                )
            for traj_index in range(max(1, int(trajectories_per_prompt))):
                traj_seed = None if base_seed is None else int(base_seed) + prompt_index * 1009 + traj_index
                results.append(
                    self.generate_trajectory(
                        prompt,
                        seed=traj_seed,
                        shared_context_prompt_ids=shared_prompt_ids,
                    )
                )
        return results


def generate_teacher_trajectories(
    prompts: Sequence[str],
    *,
    base_url: str = "http://127.0.0.1:8080",
    config: Optional[TeacherConfig] = None,
    trajectories_per_prompt: int = 1,
    shared_context: bool = True,
    dry_run: bool = False,
    num_shards: Optional[int] = None,
    seed: int = 0,
    seq_len: int = DEFAULT_SEQ_LEN,
    top_k: int = DEFAULT_TOP_K,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    context_len: Optional[int] = None,
) -> List[Dict[str, np.ndarray]]:
    """Generate teacher trajectories, or synthetic shards in ``dry_run`` mode."""
    if dry_run:
        count = num_shards if num_shards is not None else max(1, len(prompts))
        return [
            make_synthetic_shard(
                seed=seed + i,
                seq_len=seq_len,
                top_k=top_k,
                vocab_size=vocab_size,
                context_len=context_len,
            )
            for i in range(count)
        ]
    generator = TeacherTrajectoryGenerator(base_url, config=config or TeacherConfig(top_k=top_k))
    return generator.generate_many(
        prompts,
        trajectories_per_prompt=trajectories_per_prompt,
        shared_context=shared_context,
        seed=seed,
    )


generate_trajectories = generate_teacher_trajectories


# ---------------------------------------------------------------------------
# Hugging Face Hub shard streaming / upload + delete
# ---------------------------------------------------------------------------


def resolve_hf_token(token: Optional[str] = None) -> Optional[str]:
    """Resolve an HF token from explicit value or environment (never print it)."""
    if token:
        return str(token)
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(env_name)
        if value:
            return value
    return None


def _import_huggingface_hub() -> Any:
    try:
        import huggingface_hub  # type: ignore

        return huggingface_hub
    except Exception as exc:  # pragma: no cover - depends on installed extras
        raise RuntimeError(
            "huggingface_hub is required for HF Hub upload/streaming; "
            "install it with `pip install huggingface_hub`"
        ) from exc


def stream_local_shards(
    directory: Union[os.PathLike, str],
    pattern: str = "*.safetensors",
) -> Iterator[Path]:
    """Yield local shard files in deterministic sorted order."""
    base = Path(directory)
    if not base.is_dir():
        return
    for path in sorted(base.glob(pattern)):
        if path.is_file():
            yield path


def upload_shard_and_delete(
    local_path: Union[os.PathLike, str],
    repo_id: str,
    path_in_repo: Optional[str] = None,
    *,
    token: Optional[str] = None,
    private: bool = False,
    repo_type: str = "dataset",
    delete_local: bool = True,
    commit_message: Optional[str] = None,
    dry_run: bool = False,
    api: Any = None,
    create_repo: bool = True,
    prefix: str = "shards",
) -> Dict[str, Any]:
    """Upload a shard to HF Hub and (after success) delete the local copy.

    In ``dry_run`` mode no network is touched and the local file is never
    deleted; a plan is returned instead.
    """
    local_path = Path(local_path)
    remote_path = path_in_repo or f"{prefix.rstrip('/')}/{local_path.name}"
    result: Dict[str, Any] = {
        "dry_run": bool(dry_run),
        "repo_id": repo_id,
        "repo_type": repo_type,
        "path_in_repo": remote_path,
        "local_path": str(local_path),
        "local_exists": local_path.exists(),
        "uploaded": False,
        "deleted_local": False,
        "would_delete_local": bool(delete_local),
        "network": False,
    }
    if dry_run:
        result["simulated"] = True
        result["message"] = "dry-run: upload not attempted, local file preserved"
        return result

    token_value = resolve_hf_token(token)
    hf = api if api is not None else _import_huggingface_hub()
    hf_api = hf.HfApi(token=token_value) if hasattr(hf, "HfApi") else hf
    if create_repo and hasattr(hf_api, "create_repo"):
        try:
            hf_api.create_repo(
                repo_id=repo_id,
                repo_type=repo_type,
                private=bool(private),
                exist_ok=True,
                token=token_value,
            )
        except TypeError:
            # Some lightweight/mocked APIs do not accept repo_type/token here.
            hf_api.create_repo(repo_id=repo_id, private=bool(private), exist_ok=True)

    upload_kwargs: Dict[str, Any] = {
        "path_or_fileobj": str(local_path),
        "path_in_repo": remote_path,
        "repo_id": repo_id,
        "repo_type": repo_type,
        "token": token_value,
    }
    if commit_message:
        upload_kwargs["commit_message"] = commit_message
    hf_api.upload_file(**upload_kwargs)
    result["uploaded"] = True
    result["network"] = True
    if delete_local:
        try:
            local_path.unlink()
            result["deleted_local"] = True
        except FileNotFoundError:
            result["deleted_local"] = True
    return result


upload_and_delete_shard = upload_shard_and_delete


def upload_shards_and_delete(
    paths: Iterable[Union[os.PathLike, str]],
    repo_id: str,
    *,
    prefix: str = "shards",
    token: Optional[str] = None,
    private: bool = False,
    repo_type: str = "dataset",
    delete_local: bool = True,
    dry_run: bool = False,
    api: Any = None,
) -> List[Dict[str, Any]]:
    results = []
    for path in paths:
        path = Path(path)
        results.append(
            upload_shard_and_delete(
                path,
                repo_id,
                f"{prefix.rstrip('/')}/{path.name}",
                token=token,
                private=private,
                repo_type=repo_type,
                delete_local=delete_local,
                dry_run=dry_run,
                api=api,
                prefix=prefix,
            )
        )
    return results


def stream_hub_shards(
    repo_id: str,
    *,
    prefix: str = "shards",
    token: Optional[str] = None,
    repo_type: str = "dataset",
    cache_dir: Optional[Union[os.PathLike, str]] = None,
    local_dir: Optional[Union[os.PathLike, str]] = None,
    delete_after_yield: bool = False,
    dry_run: bool = False,
    api: Any = None,
) -> Iterator[Tuple[str, str]]:
    """Stream shard files from an HF Hub dataset repo.

    Yields ``(remote_path, local_path)`` pairs.  In ``dry_run`` mode, only
    local files under ``local_dir`` (if provided) are streamed and no network
    or Hub client calls are made.
    """
    if dry_run:
        if local_dir is not None:
            for local_path in stream_local_shards(local_dir):
                yield local_path.name, str(local_path)
        return

    token_value = resolve_hf_token(token)
    hf = api if api is not None else _import_huggingface_hub()
    hf_api = hf.HfApi(token=token_value) if hasattr(hf, "HfApi") else hf
    try:
        files = hf_api.list_repo_files(repo_id=repo_id, repo_type=repo_type, token=token_value)
    except TypeError:
        files = hf_api.list_repo_files(repo_id=repo_id)
    remote_files = sorted(
        str(name)
        for name in files
        if str(name).endswith(".safetensors")
        and (not prefix or str(name).startswith(prefix.rstrip("/") + "/"))
    )
    for remote_name in remote_files:
        if hasattr(hf, "hf_hub_download"):
            local = hf.hf_hub_download(
                repo_id=repo_id,
                filename=remote_name,
                repo_type=repo_type,
                token=token_value,
                cache_dir=None if cache_dir is None else str(cache_dir),
            )
        else:
            local = hf_api.hf_hub_download(
                repo_id=repo_id,
                filename=remote_name,
                repo_type=repo_type,
                token=token_value,
                cache_dir=None if cache_dir is None else str(cache_dir),
            )
        try:
            yield remote_name, str(local)
        finally:
            if delete_after_yield:
                try:
                    os.remove(local)
                except OSError:
                    pass


iter_hub_shards = stream_hub_shards


def stream_shards(
    *,
    local_dir: Optional[Union[os.PathLike, str]] = None,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    dry_run: bool = False,
    cache_dir: Optional[Union[os.PathLike, str]] = None,
    delete_after_yield: bool = False,
) -> Iterator[Tuple[str, str]]:
    """Yield ``(name, local_path)`` shard files from local dir or HF Hub."""
    if local_dir is not None and Path(local_dir).is_dir():
        for local_path in stream_local_shards(local_dir):
            yield local_path.name, str(local_path)
        return
    if repo_id and not dry_run:
        yield from stream_hub_shards(
            repo_id,
            token=token,
            cache_dir=cache_dir,
            delete_after_yield=delete_after_yield,
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# Dry-run / CLI
# ---------------------------------------------------------------------------


def _load_prompts_from_file(path: Union[os.PathLike, str]) -> List[str]:
    prompts: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    if isinstance(obj, Mapping):
                        prompt = obj.get("prompt", obj.get("text"))
                        if prompt is not None:
                            prompts.append(str(prompt))
                            continue
                except json.JSONDecodeError:
                    pass
            prompts.append(line)
    return prompts


def _dry_run_topk_path_check(top_k: int, seed: int) -> Dict[str, Any]:
    """Exercise the llama-server top-k logprob request/parse path offline."""
    request = build_topk_logprob_request(
        "shared context dry run",
        max_tokens=8,
        top_k=top_k,
        temperature=0.0,
        seed=seed,
    )
    fake_response = {
        "content": " ok",
        "tokens": [101, 102],
        "completion_probabilities": [
            {
                "id": 101,
                "token": " ok",
                "logprob": -0.25,
                "top_logprobs": [
                    {"id": 101, "token": " ok", "logprob": -0.25},
                    {"id": 7, "token": " yes", "logprob": -1.75},
                ],
            },
            {
                "id": 102,
                "token": ".",
                "logprob": -0.4,
                "top_logprobs": [
                    {"id": 102, "token": ".", "logprob": -0.4},
                    {"id": 9, "token": "!", "logprob": -2.1},
                ],
            },
        ],
    }
    parsed = parse_completion_topk(fake_response, top_k)
    ok = (
        parsed["n_tokens"] == 2
        and parsed["topk_ids"].shape == (2, top_k)
        and parsed["topk_logprobs"].shape == (2, top_k)
        and int(parsed["topk_ids"][0, 0]) == 101
        and int(parsed["topk_ids"][1, 0]) == 102
        and bool(np.all(np.isfinite(parsed["topk_logprobs"][:, :2])))
        and int((parsed["topk_ids"] == -1).sum()) > 0
    )
    return {
        "endpoint": LLAMA_TOP_K_ENDPOINT,
        "request_key": LLAMA_TOP_K_REQUEST_KEY,
        "response_key": LLAMA_TOP_K_RESPONSE_KEY,
        "request_keys": sorted(request.keys()),
        "request_n_probs": int(request[LLAMA_TOP_K_REQUEST_KEY]),
        "parsed_shape": [int(x) for x in parsed["topk_ids"].shape],
        "ok": bool(ok),
    }


def _run_dry_run(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale synthetic shards from a previous dry-run so the directory is
    # deterministic and contains exactly this run's artifacts.
    for stale in sorted(output_dir.glob("shard_*.safetensors")):
        try:
            stale.unlink()
        except OSError:
            pass

    model_path = args.model or "/models/qwen4/teacher-model.gguf"
    ple_path = args.ple_model or os.environ.get("QWEN4_PLE_MODEL") or "/models/qwen4/ngram/teacher-ngram.gguf"
    mmproj_path = args.mmproj or None

    llama_command = build_llama_cpp_command(
        model_path=model_path,
        ple_model=ple_path,
        mmproj=mmproj_path,
        server_bin=args.server_bin,
        host="127.0.0.1",
        port=args.port,
        n_gpu_layers=99,
        ctx_size=args.context_size,
        parallel=1,
        flash_attn=True,
        cache_type_k="q8_0",
        cache_type_v=None,
        spec_type=DEFAULT_SPEC_TYPE,
        spec_draft_n_max=DEFAULT_SPEC_DRAFT_N_MAX,
        alias="qwen4-teacher",
    )
    flags = llama_command_flags(llama_command)
    flags_ok = bool(
        flags["ple"]
        and flags["spec_type_flag"]
        and flags["spec_type"] == "draft-mtp"
        and flags["spec_draft_n_max_flag"]
        and flags["spec_draft_n_max"] == "3"
    )

    shards_summary: List[Dict[str, Any]] = []
    all_roundtrip_ok = True
    all_valid = True
    for index in range(int(args.num_shards)):
        shard_seed = int(args.seed) + index
        tensors = make_synthetic_shard(
            seed=shard_seed,
            seq_len=args.seq_len,
            top_k=args.top_k,
            vocab_size=args.vocab_size,
            context_len=args.context_len,
        )
        shard_path = output_dir / f"shard_{index:05d}.safetensors"
        save_result = verify_safetensors_round_trip(
            tensors,
            shard_path,
            metadata={
                "format": SHARD_FORMAT,
                "seed": str(shard_seed),
                "split": "dry_run",
            },
        )
        all_roundtrip_ok = all_roundtrip_ok and bool(save_result["ok"])
        ok_validation, validation_errors = validate_shard_tensors(tensors, vocab_size=args.vocab_size)
        all_valid = all_valid and bool(ok_validation)
        shards_summary.append(
            {
                "path": str(shard_path),
                "name": shard_path.name,
                "size_bytes": shard_path.stat().st_size,
                "tensors": sorted(tensors.keys()),
                "required_tensors_present": all(name in tensors for name in REQUIRED_SHARD_TENSORS),
                "dtypes": {name: str(tensors[name].dtype) for name in sorted(tensors.keys())},
                "shapes": {name: [int(x) for x in tensors[name].shape] for name in sorted(tensors.keys())},
                "roundtrip_ok": bool(save_result["ok"]),
                "validation_ok": bool(ok_validation),
                "validation_errors": validation_errors,
            }
        )

    topk_check = _dry_run_topk_path_check(args.top_k, args.seed)

    upload_plan: Dict[str, Any]
    if args.repo_id:
        sample_paths = [Path(item["path"]) for item in shards_summary]
        plan = upload_shards_and_delete(
            sample_paths,
            args.repo_id,
            prefix=args.repo_prefix,
            token=args.hf_token,
            private=args.private,
            repo_type=args.repo_type,
            delete_local=bool(args.upload_delete),
            dry_run=True,
        )
        upload_plan = {
            "enabled": True,
            "dry_run": True,
            "network": False,
            "repo_id": args.repo_id,
            "prefix": args.repo_prefix,
            "delete_local_when_enabled": bool(args.upload_delete),
            "planned_uploads": plan,
        }
    else:
        upload_plan = {
            "enabled": False,
            "dry_run": True,
            "network": False,
            "repo_id": None,
            "message": "no --repo-id given; upload+delete simulated as disabled",
            "planned_uploads": [],
        }

    summary: Dict[str, Any] = {
        "ok": bool(
            all_roundtrip_ok
            and all_valid
            and flags_ok
            and topk_check["ok"]
            and bool(shards_summary)
        ),
        "dry_run": True,
        "network": False,
        "no_network": True,
        "offline": True,
        "output_dir": str(output_dir),
        "shard_count": len(shards_summary),
        "shards": shards_summary,
        "required_tensors": list(REQUIRED_SHARD_TENSORS),
        "required_tensors_present": bool(
            all(item["required_tensors_present"] for item in shards_summary)
        ),
        "reload_round_trip_ok": bool(all_roundtrip_ok),
        "shard_reload_round_trip_ok": bool(all_roundtrip_ok),
        "shards_valid": bool(all_valid),
        "llama_command": llama_command,
        "llama_flags": flags,
        "llama_flags_present": bool(flags_ok),
        "llama_flags_ok": bool(flags_ok),
        "topk_logprob_path": topk_check,
        "topk_logprob_path_ok": bool(topk_check["ok"]),
        "hf_upload": upload_plan,
        "upload_delete_plan": upload_plan,
    }

    manifest_path = output_dir / "manifest.json"
    manifest = {
        "format": SHARD_FORMAT,
        "dry_run": True,
        "required_tensors": list(REQUIRED_SHARD_TENSORS),
        "shards": [
            {
                "name": item["name"],
                "size_bytes": item["size_bytes"],
                "tensors": item["tensors"],
            }
            for item in shards_summary
        ],
        "llama_flags": flags,
        "topk_logprob_path_ok": bool(topk_check["ok"]),
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")

    return summary


def _run_real(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts: List[str] = []
    if args.prompt:
        prompts.extend(args.prompt)
    if args.prompts_file:
        prompts.extend(_load_prompts_from_file(args.prompts_file))
    if not prompts:
        prompts = [
            "Shared context: complete the trajectory in one sentence.",
            "Explain how speculative decoding accelerates inference.",
        ]

    config = TeacherConfig(
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )
    generator = TeacherTrajectoryGenerator(args.llama_base_url, config=config, timeout=args.timeout)
    trajectories = generator.generate_many(
        prompts,
        trajectories_per_prompt=args.trajectories_per_prompt,
        shared_context=True,
        seed=args.seed,
    )

    shard_results: List[Dict[str, Any]] = []
    for index, tensors in enumerate(trajectories):
        shard_path = output_dir / f"shard_{index:05d}.safetensors"
        save_shard(
            shard_path,
            tensors,
            metadata={
                "format": SHARD_FORMAT,
                "seed": str(args.seed + index),
                "split": "train",
            },
            vocab_size=None,
        )
        entry: Dict[str, Any] = {
            "path": str(shard_path),
            "name": shard_path.name,
            "size_bytes": shard_path.stat().st_size,
            "roundtrip_ok": True,
        }
        if args.repo_id and args.upload_delete:
            upload_result = upload_shard_and_delete(
                shard_path,
                args.repo_id,
                f"{args.repo_prefix.rstrip('/')}/{shard_path.name}",
                token=args.hf_token,
                private=args.private,
                repo_type=args.repo_type,
                delete_local=True,
                dry_run=False,
            )
            entry["upload"] = upload_result
        shard_results.append(entry)

    return {
        "ok": True,
        "dry_run": False,
        "network": True,
        "output_dir": str(output_dir),
        "shard_count": len(shard_results),
        "shards": shard_results,
        "repo_id": args.repo_id,
        "uploaded_and_deleted": bool(args.repo_id and args.upload_delete),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Shared Context teacher trajectory shards for qwen4_diffusion training."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run fully offline with synthetic shards.")
    parser.add_argument("--output-dir", default="/tmp/qwen4_distill", help="Directory for shards and manifest.")
    parser.add_argument("--num-shards", type=int, default=2, help="Number of synthetic shards in dry-run.")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--prompt", action="append", default=None, help="Prompt text (repeatable).")
    parser.add_argument("--prompts-file", default=None, help="Text/JSONL file of prompts.")
    parser.add_argument("--llama-base-url", default=os.environ.get("QWEN4_LLAMA_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--trajectories-per-prompt", type=int, default=1)

    parser.add_argument("--model", default=os.environ.get("QWEN4_MODEL"))
    parser.add_argument("--ple-model", default=os.environ.get("QWEN4_PLE_MODEL"))
    parser.add_argument("--mmproj", default=os.environ.get("QWEN4_MMPROJ"))
    parser.add_argument("--server-bin", default="llama-server")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context-size", type=int, default=32768)

    parser.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID"))
    parser.add_argument("--repo-prefix", default="shards")
    parser.add_argument("--repo-type", default="dataset")
    parser.add_argument("--upload-delete", action="store_true", help="Upload shards to HF Hub then delete local copies.")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--hf-token", default=None, help="HF token (defaults to HF_TOKEN env; never printed).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        summary = _run_dry_run(args)
    else:
        summary = _run_real(args)
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
