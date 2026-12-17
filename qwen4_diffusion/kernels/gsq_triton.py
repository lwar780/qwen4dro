"""GSQ-RCO IQ3_XXS and Q8_0 quantization kernels for qwen4-hybrid-diffusion.

The reference paths are pure NumPy and always succeed without optional
accelerator packages installed.  Optional Triton kernels are imported lazily
only when ``triton_available()`` is true (a CUDA device is present or
``TRITON_INTERPRET=1`` is set), so importing this module never imports
``torch`` or ``triton`` eagerly.

IQ3_XXS GSQ-RCO block layout (98 bytes / 256 weights):
    bytes 0..1   little-endian fp16 scale ``d``
    bytes 2..97  96 bytes of packed 3-bit indices (256 x 3 bits, LSB-first)
    dequantized value ``i`` = ``float(d) * GSQ_IQ3_XXS_GRID[index_i]``

The 8-level grid is the immutable, deterministic, normalized Lloyd-Max grid
for a unit-variance Gaussian; raw packed bytes are treated as immutable input
and are never re-quantized globally.

Q8_0 block layout (34 bytes / 32 weights):
    bytes 0..1   little-endian fp16 scale ``d``
    bytes 2..33  32 signed int8 values ``q``
    dequantized value ``i`` = ``float(d) * q_i``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "IQ3_XXS_BLOCK_SIZE",
    "IQ3_XXS_BLOCK_BYTES",
    "IQ3_XXS_SCALE_BYTES",
    "IQ3_XXS_INDEX_BYTES",
    "IQ3_XXS_BITS",
    "IQ3_XXS_GRID_SIZE",
    "Q8_0_BLOCK_SIZE",
    "Q8_0_BLOCK_BYTES",
    "Q8_0_SCALE_BYTES",
    "Q8_0_QUANT_BYTES",
    "Q8_0_MAX",
    "GSQ_IQ3_XXS_GRID",
    "IQ3_XXS_GRID",
    "GSQ_GRID",
    "IQ3_XXS_GRID_ARRAY",
    "BLOCK_SIZES",
    "BLOCK_BYTES",
    "QUANT_SPECS",
    "canonical_qtype",
    "resolve_n_elements",
    "split_packed_blocks",
    "quantize_iq3_xxs_reference",
    "dequantize_iq3_xxs_reference",
    "quantize_q8_0_reference",
    "dequantize_q8_0_reference",
    "quantize_iq3_xxs",
    "dequantize_iq3_xxs",
    "quantize_q8_0",
    "dequantize_q8_0",
    "pack_iq3_xxs",
    "unpack_iq3_xxs",
    "pack_q8_0",
    "unpack_q8_0",
    "dequantize_reference",
    "triton_installed",
    "triton_interpret_enabled",
    "triton_runtime_info",
    "triton_available",
    "dequantize_iq3_xxs_triton",
    "dequantize_q8_0_triton",
    "dequantize",
    "roundtrip_metrics",
    "roundtrip_tolerances",
    "reference_fixtures",
    "reference_verification",
    "run_dry_run",
    "main",
]

# ---------------------------------------------------------------------------
# Quant block constants
# ---------------------------------------------------------------------------

IQ3_XXS_BLOCK_SIZE = 256
IQ3_XXS_BLOCK_BYTES = 98
IQ3_XXS_SCALE_BYTES = 2
IQ3_XXS_INDEX_BYTES = 96
IQ3_XXS_BITS = 3
IQ3_XXS_GRID_SIZE = 8

Q8_0_BLOCK_SIZE = 32
Q8_0_BLOCK_BYTES = 34
Q8_0_SCALE_BYTES = 2
Q8_0_QUANT_BYTES = 32
Q8_0_MAX = 127

# Immutable normalized 8-level GSQ-RCO grid (Lloyd-Max for N(0, 1), max = 1).
GSQ_IQ3_XXS_GRID: Tuple[float, ...] = (
    -1.0,
    -0.624508917,
    -0.351312429,
    -0.113894224,
    0.113894224,
    0.351312429,
    0.624508917,
    1.0,
)
IQ3_XXS_GRID = GSQ_IQ3_XXS_GRID
GSQ_GRID = GSQ_IQ3_XXS_GRID

IQ3_XXS_GRID_ARRAY = np.asarray(GSQ_IQ3_XXS_GRID, dtype=np.float32)
IQ3_XXS_GRID_ARRAY.setflags(write=False)
_IQ3_XXS_MIDPOINTS = (
    (IQ3_XXS_GRID_ARRAY[:-1] + IQ3_XXS_GRID_ARRAY[1:]) * np.float32(0.5)
).astype(np.float32)
_IQ3_XXS_MIDPOINTS.setflags(write=False)

BLOCK_SIZES: Dict[str, int] = {"iq3_xxs": IQ3_XXS_BLOCK_SIZE, "q8_0": Q8_0_BLOCK_SIZE}
BLOCK_BYTES: Dict[str, int] = {
    "iq3_xxs": IQ3_XXS_BLOCK_BYTES,
    "q8_0": Q8_0_BLOCK_BYTES,
}
QUANT_SPECS: Dict[str, Dict[str, Any]] = {
    "iq3_xxs": {
        "block_weights": IQ3_XXS_BLOCK_SIZE,
        "block_bytes": IQ3_XXS_BLOCK_BYTES,
        "scale_bytes": IQ3_XXS_SCALE_BYTES,
        "payload_bytes": IQ3_XXS_INDEX_BYTES,
        "bits": IQ3_XXS_BITS,
        "grid_size": IQ3_XXS_GRID_SIZE,
        "grid": list(GSQ_IQ3_XXS_GRID),
    },
    "q8_0": {
        "block_weights": Q8_0_BLOCK_SIZE,
        "block_bytes": Q8_0_BLOCK_BYTES,
        "scale_bytes": Q8_0_SCALE_BYTES,
        "payload_bytes": Q8_0_QUANT_BYTES,
        "bits": 8,
        "grid_size": 0,
        "grid": None,
    },
}

_QTYPE_ALIASES = {
    "iq3_xxs": "iq3_xxs",
    "iq3-xxs": "iq3_xxs",
    "iq3xxs": "iq3_xxs",
    "iq3": "iq3_xxs",
    "gsq_iq3_xxs": "iq3_xxs",
    "gsq-iq3-xxs": "iq3_xxs",
    "iq3_xxs_rco": "iq3_xxs",
    "iq3_xxs_gsq_rco": "iq3_xxs",
    "q8_0": "q8_0",
    "q8-0": "q8_0",
    "q80": "q8_0",
    "q8": "q8_0",
}


def canonical_qtype(qtype: Any) -> str:
    """Return the canonical qtype string (``iq3_xxs`` or ``q8_0``)."""
    if isinstance(qtype, str):
        key = qtype.strip().lower()
        if key in _QTYPE_ALIASES:
            return _QTYPE_ALIASES[key]
    raise ValueError(
        f"unsupported quant type {qtype!r}; expected 'iq3_xxs' or 'q8_0'"
    )


# ---------------------------------------------------------------------------
# Shared byte / layout helpers
# ---------------------------------------------------------------------------


def _as_float32_values(values: Any) -> np.ndarray:
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        try:
            values = values.detach().cpu().numpy()
        except Exception:
            pass
    arr = np.asarray(values, dtype=np.float32)
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError("quantization input values must be finite")
    return np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)


def _as_packed_bytes(packed: Any, block_bytes: int) -> np.ndarray:
    if hasattr(packed, "detach") and hasattr(packed, "cpu"):
        try:
            packed = packed.detach().cpu().numpy()
        except Exception:
            pass
    if isinstance(packed, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(packed, dtype=np.uint8)
    elif isinstance(packed, np.ndarray):
        raw = packed
        if raw.dtype == np.int8:
            raw = raw.view(np.uint8)
        elif raw.dtype != np.uint8:
            raw = raw.astype(np.uint8, copy=False)
    else:
        raw = np.asarray(packed, dtype=np.uint8)
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    if raw.size % block_bytes != 0:
        raise ValueError(
            f"packed byte length {raw.size} is not a multiple of {block_bytes}"
        )
    return raw


def resolve_n_elements(n_elements: Optional[int], total: int) -> int:
    """Validate and resolve an optional element-count truncation."""
    if n_elements is None:
        return int(total)
    try:
        n = int(n_elements)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_elements must be an integer, got {n_elements!r}") from exc
    if n < 0 or n > total:
        raise ValueError(f"n_elements={n} is out of range [0, {total}]")
    return n


def _fp16_to_le_bytes(scales: Any) -> np.ndarray:
    arr = np.ascontiguousarray(scales, dtype="<f2").reshape(-1)
    return arr.view(np.uint8).reshape(-1, 2)


def _le_bytes_to_fp16(byte_pairs: np.ndarray, n: int) -> np.ndarray:
    flat = np.ascontiguousarray(byte_pairs, dtype=np.uint8).reshape(-1)
    return flat.view("<f2").reshape(n).astype(np.float16)


def split_packed_blocks(
    packed: Any, qtype: Any
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Split packed bytes into ``(n_blocks, fp16_scales, payload)`` arrays.

    For IQ3_XXS the payload is ``(n_blocks, 96)`` uint8 packed indices.  For
    Q8_0 the payload is ``(n_blocks, 32)`` int8 quantized values.
    """
    canonical = canonical_qtype(qtype)
    if canonical == "iq3_xxs":
        raw = _as_packed_bytes(packed, IQ3_XXS_BLOCK_BYTES)
        n_blocks = raw.size // IQ3_XXS_BLOCK_BYTES
        if n_blocks == 0:
            return (
                0,
                np.zeros(0, dtype=np.float16),
                np.zeros((0, IQ3_XXS_INDEX_BYTES), dtype=np.uint8),
            )
        blocks = raw.reshape(n_blocks, IQ3_XXS_BLOCK_BYTES)
        scales = _le_bytes_to_fp16(blocks[:, :IQ3_XXS_SCALE_BYTES], n_blocks)
        payload = np.ascontiguousarray(blocks[:, IQ3_XXS_SCALE_BYTES:]).reshape(
            n_blocks, IQ3_XXS_INDEX_BYTES
        )
        return n_blocks, scales, payload

    raw = _as_packed_bytes(packed, Q8_0_BLOCK_BYTES)
    n_blocks = raw.size // Q8_0_BLOCK_BYTES
    if n_blocks == 0:
        return (
            0,
            np.zeros(0, dtype=np.float16),
            np.zeros((0, Q8_0_QUANT_BYTES), dtype=np.int8),
        )
    blocks = raw.reshape(n_blocks, Q8_0_BLOCK_BYTES)
    scales = _le_bytes_to_fp16(blocks[:, :Q8_0_SCALE_BYTES], n_blocks)
    payload = np.ascontiguousarray(blocks[:, Q8_0_SCALE_BYTES:]).reshape(
        n_blocks, Q8_0_QUANT_BYTES
    ).view(np.int8)
    return n_blocks, scales, payload


# ---------------------------------------------------------------------------
# Reference IQ3_XXS pack / unpack
# ---------------------------------------------------------------------------


def _pack_iq3_indices(indices: np.ndarray) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.uint8).reshape(-1, 32, 8).astype(np.uint32)
    bits = np.zeros(idx.shape[:2], dtype=np.uint32)
    for k in range(8):
        bits |= idx[..., k] << np.uint32(3 * k)
    packed = np.empty((idx.shape[0], idx.shape[1], 3), dtype=np.uint8)
    packed[..., 0] = (bits & np.uint32(0xFF)).astype(np.uint8)
    packed[..., 1] = ((bits >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    packed[..., 2] = ((bits >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    return packed.reshape(-1)


def _unpack_iq3_indices(payload: np.ndarray, n_blocks: int) -> np.ndarray:
    raw = np.ascontiguousarray(payload, dtype=np.uint8).reshape(-1)
    if raw.size != n_blocks * IQ3_XXS_INDEX_BYTES:
        raise ValueError(
            f"IQ3_XXS payload length {raw.size} does not match {n_blocks} blocks"
        )
    if n_blocks == 0:
        return np.zeros((0, IQ3_XXS_BLOCK_SIZE), dtype=np.uint8)
    groups = raw.reshape(-1, 3).astype(np.uint32)
    bits = (
        groups[:, 0]
        | (groups[:, 1] << np.uint32(8))
        | (groups[:, 2] << np.uint32(16))
    )
    out = np.empty((bits.size, 8), dtype=np.uint8)
    for k in range(8):
        out[:, k] = (
            (bits >> np.uint32(3 * k)) & np.uint32(7)
        ).astype(np.uint8)
    return out.reshape(n_blocks, IQ3_XXS_BLOCK_SIZE)


def quantize_iq3_xxs_reference(values: Any) -> np.ndarray:
    """Deterministically pack values into 98-byte IQ3_XXS GSQ-RCO blocks."""
    flat = _as_float32_values(values)
    if flat.size % IQ3_XXS_BLOCK_SIZE != 0:
        raise ValueError(
            f"IQ3_XXS requires a multiple of {IQ3_XXS_BLOCK_SIZE} values, "
            f"got {flat.size}"
        )
    n_blocks = flat.size // IQ3_XXS_BLOCK_SIZE
    if n_blocks == 0:
        return np.zeros(0, dtype=np.uint8)
    blocks = flat.reshape(n_blocks, IQ3_XXS_BLOCK_SIZE)
    max_abs = np.max(np.abs(blocks), axis=1).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        scales16 = max_abs.astype(np.float16)
    if not np.all(np.isfinite(scales16)):
        raise ValueError("IQ3_XXS fp16 scale overflow; values are too large")
    scales_eff = scales16.astype(np.float32)
    positive = scales_eff > 0.0
    safe_scales = np.where(positive, scales_eff, np.float32(1.0)).astype(np.float32)
    scaled = np.zeros_like(blocks, dtype=np.float32)
    np.divide(blocks, safe_scales[:, None], out=scaled, where=positive[:, None])
    indices = np.searchsorted(
        _IQ3_XXS_MIDPOINTS, scaled.reshape(-1), side="left"
    ).astype(np.uint8).reshape(n_blocks, IQ3_XXS_BLOCK_SIZE)
    indices[~positive, :] = 0
    payload = _pack_iq3_indices(indices).reshape(n_blocks, IQ3_XXS_INDEX_BYTES)
    out = np.empty((n_blocks, IQ3_XXS_BLOCK_BYTES), dtype=np.uint8)
    out[:, :IQ3_XXS_SCALE_BYTES] = _fp16_to_le_bytes(scales16)
    out[:, IQ3_XXS_SCALE_BYTES:] = payload
    return out.reshape(-1)


def dequantize_iq3_xxs_reference(
    packed: Any, n_elements: Optional[int] = None
) -> np.ndarray:
    """Reference NumPy dequantization of 98-byte IQ3_XXS blocks -> float32."""
    raw = _as_packed_bytes(packed, IQ3_XXS_BLOCK_BYTES)
    n_blocks = raw.size // IQ3_XXS_BLOCK_BYTES
    total = n_blocks * IQ3_XXS_BLOCK_SIZE
    n_out = resolve_n_elements(n_elements, total)
    if n_out == 0:
        return np.zeros(0, dtype=np.float32)
    blocks = raw.reshape(n_blocks, IQ3_XXS_BLOCK_BYTES)
    scales = _le_bytes_to_fp16(blocks[:, :IQ3_XXS_SCALE_BYTES], n_blocks).astype(
        np.float32
    )
    indices = _unpack_iq3_indices(blocks[:, IQ3_XXS_SCALE_BYTES:], n_blocks)
    out = (
        scales[:, None] * IQ3_XXS_GRID_ARRAY[indices]
    ).astype(np.float32, copy=False).reshape(-1)
    return np.ascontiguousarray(out[:n_out], dtype=np.float32)


# ---------------------------------------------------------------------------
# Reference Q8_0 pack / unpack
# ---------------------------------------------------------------------------


def quantize_q8_0_reference(values: Any) -> np.ndarray:
    """Deterministically pack values into standard 34-byte Q8_0 blocks."""
    flat = _as_float32_values(values)
    if flat.size % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Q8_0 requires a multiple of {Q8_0_BLOCK_SIZE} values, got {flat.size}"
        )
    n_blocks = flat.size // Q8_0_BLOCK_SIZE
    if n_blocks == 0:
        return np.zeros(0, dtype=np.uint8)
    blocks = flat.reshape(n_blocks, Q8_0_BLOCK_SIZE)
    max_abs = np.max(np.abs(blocks), axis=1).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        scales16 = (max_abs / np.float32(Q8_0_MAX)).astype(np.float16)
    if not np.all(np.isfinite(scales16)):
        raise ValueError("Q8_0 fp16 scale overflow; values are too large")
    scales_eff = scales16.astype(np.float32)
    positive = scales_eff > 0.0
    safe_scales = np.where(positive, scales_eff, np.float32(1.0)).astype(np.float32)
    scaled = np.zeros_like(blocks, dtype=np.float32)
    np.divide(blocks, safe_scales[:, None], out=scaled, where=positive[:, None])
    q = np.clip(np.rint(scaled), -float(Q8_0_MAX), float(Q8_0_MAX))
    q[~positive, :] = 0.0
    q_i8 = q.astype(np.int8)
    out = np.empty((n_blocks, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :Q8_0_SCALE_BYTES] = _fp16_to_le_bytes(scales16)
    out[:, Q8_0_SCALE_BYTES:] = q_i8.view(np.uint8)
    return out.reshape(-1)


def dequantize_q8_0_reference(
    packed: Any, n_elements: Optional[int] = None
) -> np.ndarray:
    """Reference NumPy dequantization of 34-byte Q8_0 blocks -> float32."""
    raw = _as_packed_bytes(packed, Q8_0_BLOCK_BYTES)
    n_blocks = raw.size // Q8_0_BLOCK_BYTES
    total = n_blocks * Q8_0_BLOCK_SIZE
    n_out = resolve_n_elements(n_elements, total)
    if n_out == 0:
        return np.zeros(0, dtype=np.float32)
    blocks = raw.reshape(n_blocks, Q8_0_BLOCK_BYTES)
    scales = _le_bytes_to_fp16(blocks[:, :Q8_0_SCALE_BYTES], n_blocks).astype(
        np.float32
    )
    q = np.ascontiguousarray(blocks[:, Q8_0_SCALE_BYTES:]).reshape(
        n_blocks, Q8_0_QUANT_BYTES
    ).view(np.int8).astype(np.float32)
    out = (scales[:, None] * q).astype(np.float32, copy=False).reshape(-1)
    return np.ascontiguousarray(out[:n_out], dtype=np.float32)


# Convenient aliases used by model / export code.
quantize_iq3_xxs = quantize_iq3_xxs_reference
dequantize_iq3_xxs = dequantize_iq3_xxs_reference
quantize_q8_0 = quantize_q8_0_reference
dequantize_q8_0 = dequantize_q8_0_reference
pack_iq3_xxs = quantize_iq3_xxs_reference
unpack_iq3_xxs = dequantize_iq3_xxs_reference
pack_q8_0 = quantize_q8_0_reference
unpack_q8_0 = dequantize_q8_0_reference


def dequantize_reference(
    packed: Any, qtype: Any, n_elements: Optional[int] = None
) -> np.ndarray:
    canonical = canonical_qtype(qtype)
    if canonical == "iq3_xxs":
        return dequantize_iq3_xxs_reference(packed, n_elements)
    return dequantize_q8_0_reference(packed, n_elements)


# ---------------------------------------------------------------------------
# Lazy Triton availability probing and kernels
# ---------------------------------------------------------------------------


def triton_installed() -> bool:
    """Return True if the ``triton`` package can be imported."""
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def triton_interpret_enabled() -> bool:
    return os.environ.get("TRITON_INTERPRET", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def triton_runtime_info() -> Dict[str, Any]:
    """Probe Triton/Torch availability without raising on missing packages."""
    info: Dict[str, Any] = {
        "installed": False,
        "version": None,
        "torch_available": False,
        "torch_version": None,
        "cuda_available": False,
        "interpret": triton_interpret_enabled(),
        "available": False,
        "engine": None,
        "reason": "",
    }
    try:
        import triton

        info["installed"] = True
        info["version"] = getattr(triton, "__version__", None)
    except Exception as exc:
        info["reason"] = f"triton import failed: {type(exc).__name__}: {exc}"
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = getattr(torch, "__version__", None)
        try:
            info["cuda_available"] = bool(torch.cuda.is_available())
        except Exception:
            info["cuda_available"] = False
    except Exception as exc:
        if not info["reason"]:
            info["reason"] = f"torch import failed: {type(exc).__name__}: {exc}"

    if info["installed"] and info["torch_available"]:
        if info["interpret"]:
            info["available"] = True
            info["engine"] = "triton-interpret"
            info["reason"] = "TRITON_INTERPRET enabled (CPU interpreter)"
        elif info["cuda_available"]:
            info["available"] = True
            info["engine"] = "triton-cuda"
            info["reason"] = "CUDA device available"
        else:
            info["reason"] = "no CUDA device and TRITON_INTERPRET is not enabled"
    elif info["installed"] and not info["torch_available"]:
        if not info["reason"]:
            info["reason"] = "torch is required for the Triton launch wrapper"
    return info


def triton_available() -> bool:
    """Return True when Triton kernels can actually be launched."""
    return bool(triton_runtime_info()["available"])


# ``tl`` is bound lazily by ``_get_triton_kernels`` before the Triton JIT
# decorator is applied.  The kernel sources live at module level so Triton's
# source inspection sees a normal top-level function.
tl: Any = None
_TRITON_CACHE: Dict[str, Any] = {}


def _iq3_xxs_dequant_kernel(scales_ptr, qbytes_ptr, grid_ptr, out_ptr, n_output):
    pid = tl.program_id(0)
    offs = tl.arange(0, 256)
    out_idx = pid * 256 + offs
    mask = out_idx < n_output
    scale = tl.load(scales_ptr + pid).to(tl.float32)
    bit_pos = offs * 3
    byte_idx = bit_pos // 8
    bit_off = bit_pos % 8
    base = qbytes_ptr + pid * 96
    b0 = tl.load(base + byte_idx, mask=mask, other=0).to(tl.int32)
    need_next = (bit_off + 3) > 8
    b1 = tl.load(base + byte_idx + 1, mask=mask & need_next, other=0).to(tl.int32)
    bits = ((b0 >> bit_off) | (b1 << (8 - bit_off))) & 7
    grid_val = tl.load(grid_ptr + bits, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + out_idx, scale * grid_val, mask=mask)


def _q8_0_dequant_kernel(scales_ptr, qbytes_ptr, out_ptr, n_output):
    pid = tl.program_id(0)
    offs = tl.arange(0, 32)
    out_idx = pid * 32 + offs
    mask = out_idx < n_output
    scale = tl.load(scales_ptr + pid).to(tl.float32)
    q = (
        tl.load(qbytes_ptr + pid * 32 + offs, mask=mask, other=0)
        .to(tl.int32)
        .to(tl.float32)
    )
    tl.store(out_ptr + out_idx, scale * q, mask=mask)


def _require_triton() -> Tuple[Any, Any, Any]:
    info = triton_runtime_info()
    if not info["available"]:
        raise RuntimeError(
            f"Triton backend unavailable: {info.get('reason') or 'unknown reason'}"
        )
    try:
        import triton
        import triton.language as tl_module
        import torch
    except Exception as exc:
        raise RuntimeError(f"failed to import Triton/Torch: {exc}") from exc
    return triton, tl_module, torch


def _get_triton_kernels() -> Tuple[Any, Any, Any, Any]:
    cached = _TRITON_CACHE.get("kernels")
    if cached is not None:
        return cached
    triton, tl_module, torch = _require_triton()
    global tl
    tl = tl_module
    jit_iq3 = triton.jit(_iq3_xxs_dequant_kernel)
    jit_q8 = triton.jit(_q8_0_dequant_kernel)
    cached = (triton, torch, jit_iq3, jit_q8)
    _TRITON_CACHE["kernels"] = cached
    return cached


def _triton_device(torch: Any, info: Dict[str, Any], packed: Any) -> Any:
    if info.get("interpret"):
        return torch.device("cpu")
    if hasattr(packed, "device") and bool(getattr(packed, "is_cuda", False)):
        return packed.device
    if info.get("cuda_available"):
        return torch.device("cuda")
    raise RuntimeError(
        f"Triton launch requires CUDA or TRITON_INTERPRET=1: {info.get('reason')}"
    )


def _torch_tensor(array: np.ndarray, device: Any, torch: Any) -> Any:
    contiguous = np.ascontiguousarray(array)
    if not contiguous.flags.writeable:
        contiguous = contiguous.copy()
    return torch.from_numpy(contiguous).to(device=device)


def dequantize_iq3_xxs_triton(
    packed: Any, n_elements: Optional[int] = None
) -> Any:
    """Dequantize IQ3_XXS with the optional Triton kernel -> torch.Tensor."""
    info = triton_runtime_info()
    if not info["available"]:
        raise RuntimeError(
            f"Triton backend unavailable: {info.get('reason') or 'unknown reason'}"
        )
    triton, torch, jit_iq3, _ = _get_triton_kernels()
    n_blocks, scales16, payload = split_packed_blocks(packed, "iq3_xxs")
    total = n_blocks * IQ3_XXS_BLOCK_SIZE
    n_out = resolve_n_elements(n_elements, total)
    device = _triton_device(torch, info, packed)
    if n_out == 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    scales = _torch_tensor(
        scales16.astype(np.float32).reshape(-1), device, torch
    )
    qbytes = _torch_tensor(np.ascontiguousarray(payload, dtype=np.uint8), device, torch)
    grid = _torch_tensor(
        np.array(IQ3_XXS_GRID_ARRAY, dtype=np.float32, copy=True), device, torch
    )
    out = torch.empty(n_out, dtype=torch.float32, device=device)
    grid_dim = ((n_out + IQ3_XXS_BLOCK_SIZE - 1) // IQ3_XXS_BLOCK_SIZE,)
    jit_iq3[grid_dim](scales, qbytes, grid, out, n_out)
    return out


def dequantize_q8_0_triton(
    packed: Any, n_elements: Optional[int] = None
) -> Any:
    """Dequantize Q8_0 with the optional Triton kernel -> torch.Tensor."""
    info = triton_runtime_info()
    if not info["available"]:
        raise RuntimeError(
            f"Triton backend unavailable: {info.get('reason') or 'unknown reason'}"
        )
    triton, torch, _, jit_q8 = _get_triton_kernels()
    n_blocks, scales16, payload = split_packed_blocks(packed, "q8_0")
    total = n_blocks * Q8_0_BLOCK_SIZE
    n_out = resolve_n_elements(n_elements, total)
    device = _triton_device(torch, info, packed)
    if n_out == 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    scales = _torch_tensor(
        scales16.astype(np.float32).reshape(-1), device, torch
    )
    qbytes = _torch_tensor(np.ascontiguousarray(payload, dtype=np.int8), device, torch)
    out = torch.empty(n_out, dtype=torch.float32, device=device)
    grid_dim = ((n_out + Q8_0_BLOCK_SIZE - 1) // Q8_0_BLOCK_SIZE,)
    jit_q8[grid_dim](scales, qbytes, out, n_out)
    return out


def _dequantize_torch_reference(
    packed: Any, qtype: Any, n_elements: Optional[int] = None
) -> Any:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"torch is not installed: {exc}") from exc
    out = dequantize_reference(packed, qtype, n_elements)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


def dequantize(
    packed: Any,
    qtype: Any,
    n_elements: Optional[int] = None,
    backend: str = "numpy",
) -> Any:
    """Dispatch dequantization by backend.

    ``backend`` may be ``"numpy"`` (reference NumPy float32 array),
    ``"torch"`` (Triton kernel when available, otherwise CPU torch fallback),
    ``"triton"`` (require the Triton kernel), or ``"auto"`` (Triton when
    available, otherwise PyTorch when importable, otherwise NumPy).
    """
    canonical = canonical_qtype(qtype)
    key = str(backend).strip().lower().replace("-", "_")
    if key in {"numpy", "np", "cpu"}:
        return dequantize_reference(packed, canonical, n_elements)
    if key == "torch":
        if triton_available():
            if canonical == "iq3_xxs":
                return dequantize_iq3_xxs_triton(packed, n_elements)
            return dequantize_q8_0_triton(packed, n_elements)
        return _dequantize_torch_reference(packed, canonical, n_elements)
    if key == "triton":
        if not triton_available():
            info = triton_runtime_info()
            raise RuntimeError(
                f"Triton backend unavailable: {info.get('reason') or 'unknown reason'}"
            )
        if canonical == "iq3_xxs":
            return dequantize_iq3_xxs_triton(packed, n_elements)
        return dequantize_q8_0_triton(packed, n_elements)
    if key == "auto":
        if triton_available():
            if canonical == "iq3_xxs":
                return dequantize_iq3_xxs_triton(packed, n_elements)
            return dequantize_q8_0_triton(packed, n_elements)
        try:
            import torch  # noqa: F401
        except Exception:
            return dequantize_reference(packed, canonical, n_elements)
        return _dequantize_torch_reference(packed, canonical, n_elements)
    if key in {"mlx", "metal"}:
        raise ValueError(
            f"backend {backend!r} is provided by qwen4_diffusion.kernels.gsq_metal"
        )
    raise ValueError(
        f"unknown backend {backend!r}; expected 'numpy', 'torch', 'triton', or 'auto'"
    )


# ---------------------------------------------------------------------------
# Deterministic reference verification helpers (shared with gsq_metal)
# ---------------------------------------------------------------------------


def roundtrip_metrics(reference: Any, reconstructed: Any) -> Dict[str, Any]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    rec = np.asarray(reconstructed, dtype=np.float64).reshape(-1)
    if ref.shape != rec.shape:
        raise ValueError(
            f"shape mismatch: reference {ref.shape} vs reconstructed {rec.shape}"
        )
    if ref.size == 0:
        return {
            "n_elements": 0,
            "max_abs_error": 0.0,
            "max_ref_abs": 0.0,
            "max_rel_error": 0.0,
            "mse": 0.0,
            "rmse": 0.0,
            "ref_rms": 0.0,
            "rel_rmse": 0.0,
            "snr_db": None,
        }
    err = rec - ref
    max_abs_error = float(np.max(np.abs(err)))
    max_ref_abs = float(np.max(np.abs(ref)))
    max_rel_error = (
        float(max_abs_error / max_ref_abs) if max_ref_abs > 0.0 else 0.0
    )
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(mse))
    ref_rms = float(math.sqrt(float(np.mean(ref * ref))))
    rel_rmse = float(rmse / ref_rms) if ref_rms > 0.0 else 0.0
    snr_db: Optional[float]
    if mse > 0.0 and ref_rms > 0.0:
        snr_db = float(20.0 * math.log10(ref_rms / rmse))
    else:
        snr_db = None
    return {
        "n_elements": int(ref.size),
        "max_abs_error": max_abs_error,
        "max_ref_abs": max_ref_abs,
        "max_rel_error": max_rel_error,
        "mse": mse,
        "rmse": rmse,
        "ref_rms": ref_rms,
        "rel_rmse": rel_rmse,
        "snr_db": snr_db,
    }


def roundtrip_tolerances(qtype: Any) -> Dict[str, float]:
    canonical = canonical_qtype(qtype)
    if canonical == "q8_0":
        return {"max_rel_error": 0.02, "rel_rmse": 0.01}
    return {"max_rel_error": 0.20, "rel_rmse": 0.20}


def _pack_iq3_indices_manual(indices: np.ndarray) -> np.ndarray:
    """Independent reference bit-packer used to validate the vectorized one."""
    out = np.empty(indices.size * 3 // 8, dtype=np.uint8)
    pos = 0
    acc = 0
    nbits = 0
    for value in indices.reshape(-1):
        acc |= (int(value) & 7) << nbits
        nbits += 3
        while nbits >= 8:
            out[pos] = acc & 0xFF
            pos += 1
            acc >>= 8
            nbits -= 8
    if nbits:
        out[pos] = acc & 0xFF
    return out


def reference_fixtures(seed: int = 0) -> Dict[str, Any]:
    """Build deterministic inputs and expected exact-layout blocks."""
    rng = np.random.default_rng(int(seed))

    q8_values = np.concatenate(
        [
            rng.normal(0.0, 1.0, Q8_0_BLOCK_SIZE).astype(np.float32),
            np.zeros(Q8_0_BLOCK_SIZE, dtype=np.float32),
            np.linspace(-2.0, 2.0, Q8_0_BLOCK_SIZE, dtype=np.float32),
            rng.uniform(-0.5, 0.5, Q8_0_BLOCK_SIZE).astype(np.float32),
        ]
    ).astype(np.float32)

    grid_block = np.tile(
        np.asarray(GSQ_IQ3_XXS_GRID, dtype=np.float32), IQ3_XXS_BLOCK_SIZE // 8
    ) * np.float32(2.0)
    iq3_values = np.concatenate(
        [
            rng.normal(0.0, 1.0, IQ3_XXS_BLOCK_SIZE).astype(np.float32),
            rng.normal(0.0, 0.25, IQ3_XXS_BLOCK_SIZE).astype(np.float32),
            np.zeros(IQ3_XXS_BLOCK_SIZE, dtype=np.float32),
            grid_block.astype(np.float32),
            np.linspace(-3.0, 3.0, IQ3_XXS_BLOCK_SIZE, dtype=np.float32),
        ]
    ).astype(np.float32)

    q8_scale = np.float16(0.5)
    q8_q = np.array(
        [Q8_0_MAX, -Q8_0_MAX] + list(range(-30, 0)), dtype=np.int8
    )
    if q8_q.size != Q8_0_BLOCK_SIZE:
        raise RuntimeError("internal Q8_0 fixture size mismatch")
    q8_raw = np.empty(Q8_0_BLOCK_BYTES, dtype=np.uint8)
    q8_raw[:Q8_0_SCALE_BYTES] = _fp16_to_le_bytes([q8_scale])[0]
    q8_raw[Q8_0_SCALE_BYTES:] = q8_q.view(np.uint8)
    q8_expected = (np.float32(q8_scale) * q8_q.astype(np.float32)).astype(
        np.float32
    )

    iq3_scale = np.float16(2.0)
    iq3_pattern = np.tile(np.arange(8, dtype=np.uint8), IQ3_XXS_BLOCK_SIZE // 8)
    iq3_payload = _pack_iq3_indices_manual(iq3_pattern)
    iq3_raw = np.empty(IQ3_XXS_BLOCK_BYTES, dtype=np.uint8)
    iq3_raw[:IQ3_XXS_SCALE_BYTES] = _fp16_to_le_bytes([iq3_scale])[0]
    iq3_raw[IQ3_XXS_SCALE_BYTES:] = iq3_payload
    iq3_expected = (
        np.float32(iq3_scale) * IQ3_XXS_GRID_ARRAY[iq3_pattern]
    ).astype(np.float32)

    return {
        "seed": int(seed),
        "q8_0": {"values": q8_values},
        "iq3_xxs": {"values": iq3_values},
        "q8_0_layout": {
            "raw": q8_raw,
            "expected": q8_expected,
            "values": (np.float32(q8_scale) * q8_q.astype(np.float32)).astype(
                np.float32
            ),
        },
        "iq3_xxs_layout": {
            "raw": iq3_raw,
            "expected": iq3_expected,
            "values": iq3_expected,
        },
    }


def _expect_value_error(fn: Any) -> bool:
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def reference_verification(seed: int = 0) -> Dict[str, Any]:
    """Run deterministic NumPy reference pack/dequant checks and metrics."""
    fixtures = reference_fixtures(seed)
    errors: List[str] = []
    validation: Dict[str, bool] = {}

    def verify_format(canonical: str) -> Dict[str, Any]:
        block_size = BLOCK_SIZES[canonical]
        block_bytes = BLOCK_BYTES[canonical]
        values = fixtures[canonical]["values"]
        if canonical == "iq3_xxs":
            pack = quantize_iq3_xxs_reference
            unpack = dequantize_iq3_xxs_reference
        else:
            pack = quantize_q8_0_reference
            unpack = dequantize_q8_0_reference
        packed = pack(values)
        packed_again = pack(values)
        deterministic = bool(np.array_equal(packed, packed_again))
        raw_before = packed.copy()
        reconstructed = unpack(packed)
        raw_unchanged = bool(np.array_equal(raw_before, packed))
        reconstructed_again = unpack(packed)
        unpack_deterministic = bool(np.array_equal(reconstructed, reconstructed_again))
        metrics = roundtrip_metrics(values, reconstructed)
        tolerance = roundtrip_tolerances(canonical)
        within_tol = bool(
            metrics["max_rel_error"] <= tolerance["max_rel_error"]
            and metrics["rel_rmse"] <= tolerance["rel_rmse"]
        )

        layout = fixtures[f"{canonical}_layout"]
        layout_raw = layout["raw"]
        layout_expected = layout["expected"]
        layout_reconstructed = unpack(layout_raw)
        layout_metrics = roundtrip_metrics(layout_expected, layout_reconstructed)
        layout_pack = pack(layout["values"])
        layout_pack_exact = bool(np.array_equal(layout_pack, layout_raw))
        layout_ok = bool(
            layout_raw.size == block_bytes
            and layout_reconstructed.size == block_size
            and layout_metrics["max_abs_error"] <= 1e-6
            and layout_pack_exact
        )

        total = values.size
        trunc_len = min(total, 37)
        truncated = unpack(packed, n_elements=trunc_len)
        truncated_ok = bool(
            truncated.size == trunc_len
            and np.array_equal(truncated, reconstructed[:trunc_len])
        )
        packed_bytes_ok = bool(
            packed.size == (total // block_size) * block_bytes
            and packed.dtype == np.uint8
            and reconstructed.dtype == np.float32
            and reconstructed.shape == values.shape
        )

        format_ok = bool(
            deterministic
            and raw_unchanged
            and unpack_deterministic
            and within_tol
            and layout_ok
            and truncated_ok
            and packed_bytes_ok
        )
        if not format_ok:
            errors.append(f"{canonical} reference verification failed")
        return {
            "qtype": canonical,
            "ok": format_ok,
            "block_weights": int(block_size),
            "block_bytes": int(block_bytes),
            "scale_bytes": int(QUANT_SPECS[canonical]["scale_bytes"]),
            "payload_bytes": int(QUANT_SPECS[canonical]["payload_bytes"]),
            "n_elements": int(total),
            "n_blocks": int(total // block_size),
            "packed_bytes": int(packed.size),
            "expected_packed_bytes": int((total // block_size) * block_bytes),
            "deterministic": deterministic,
            "unpack_deterministic": unpack_deterministic,
            "raw_bytes_unchanged": raw_unchanged,
            "packed_layout_ok": packed_bytes_ok,
            "truncation_ok": truncated_ok,
            "roundtrip": metrics,
            "tolerance": tolerance,
            "within_tolerance": within_tol,
            "exact_layout": {
                "max_abs_error": layout_metrics["max_abs_error"],
                "ok": layout_ok,
                "pack_reproduces_raw": layout_pack_exact,
            },
        }

    q8_report = verify_format("q8_0")
    iq3_report = verify_format("iq3_xxs")

    validation["qtype_aliases"] = bool(
        canonical_qtype("IQ3_XXS") == "iq3_xxs"
        and canonical_qtype("Q8_0") == "q8_0"
    )
    validation["bad_qtype_rejected"] = _expect_value_error(
        lambda: dequantize(np.zeros(0, dtype=np.uint8), "q4_0")
    )
    validation["bad_backend_rejected"] = _expect_value_error(
        lambda: dequantize(np.zeros(0, dtype=np.uint8), "q8_0", backend="bogus")
    )
    validation["q8_non_multiple_rejected"] = _expect_value_error(
        lambda: quantize_q8_0_reference(np.zeros(31, dtype=np.float32))
    )
    validation["iq3_non_multiple_rejected"] = _expect_value_error(
        lambda: quantize_iq3_xxs_reference(np.zeros(255, dtype=np.float32))
    )
    validation["n_elements_bounds_rejected"] = _expect_value_error(
        lambda: dequantize_q8_0_reference(
            np.zeros(0, dtype=np.uint8), n_elements=1
        )
    )
    validation["empty_roundtrip"] = bool(
        quantize_q8_0_reference(np.zeros(0, np.float32)).size == 0
        and dequantize_q8_0_reference(np.zeros(0, np.uint8)).size == 0
        and quantize_iq3_xxs_reference(np.zeros(0, np.float32)).size == 0
        and dequantize_iq3_xxs_reference(np.zeros(0, np.uint8)).size == 0
    )
    validation_ok = bool(all(validation.values()))
    if not validation_ok:
        errors.append("reference validation checks failed")

    return {
        "ok": bool(q8_report["ok"] and iq3_report["ok"] and validation_ok),
        "q8_0": q8_report,
        "iq3_xxs": iq3_report,
        "validation": validation,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Dry-run verification and CLI
# ---------------------------------------------------------------------------


def _verify_triton_parity(fixtures: Dict[str, Any]) -> Dict[str, Any]:
    parity: Dict[str, Any] = {}
    for canonical in ("q8_0", "iq3_xxs"):
        packed = (
            quantize_q8_0_reference(fixtures["q8_0"]["values"])
            if canonical == "q8_0"
            else quantize_iq3_xxs_reference(fixtures["iq3_xxs"]["values"])
        )
        reference = dequantize_reference(packed, canonical)
        if canonical == "q8_0":
            result = dequantize_q8_0_triton(packed)
        else:
            result = dequantize_iq3_xxs_triton(packed)
        if not hasattr(result, "detach"):
            raise TypeError(f"Triton path returned non-torch object {type(result)!r}")
        dtype_name = str(getattr(result, "dtype", "unknown"))
        got = np.asarray(result.detach().cpu().numpy(), dtype=np.float32)
        metrics = roundtrip_metrics(reference, got)
        within = bool(
            got.shape == reference.shape
            and "float32" in dtype_name
            and metrics["max_abs_error"] <= 1e-5
        )
        trunc_len = min(int(reference.size), 37)
        trunc = (
            dequantize_q8_0_triton(packed, n_elements=trunc_len)
            if canonical == "q8_0"
            else dequantize_iq3_xxs_triton(packed, n_elements=trunc_len)
        )
        trunc_np = np.asarray(trunc.detach().cpu().numpy(), dtype=np.float32)
        trunc_ok = bool(
            trunc_np.shape == (trunc_len,)
            and np.allclose(
                trunc_np, reference[:trunc_len], rtol=1e-5, atol=1e-5
            )
        )
        parity[canonical] = {
            "checked": True,
            "dtype": dtype_name,
            "shape": list(got.shape),
            "max_abs_diff": metrics["max_abs_error"],
            "max_rel_diff": metrics["max_rel_error"],
            "truncation_ok": trunc_ok,
            "ok": bool(within and trunc_ok),
        }
    return parity


def run_dry_run(
    *,
    require_triton: bool = False,
    prefer_triton: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    started = time.perf_counter()
    if require_triton and prefer_triton:
        return {
            "ok": False,
            "module": __name__,
            "dry_run": True,
            "engine": "numpy",
            "requested": "invalid",
            "errors": ["--require-triton and --prefer-triton are mutually exclusive"],
            "elapsed_ms": 0.0,
        }

    reference = reference_verification(seed=seed)
    probe = triton_runtime_info()
    fixtures = reference_fixtures(seed=seed)
    ok = bool(reference["ok"])
    errors: List[str] = list(reference["errors"])
    requested = (
        "require-triton"
        if require_triton
        else ("prefer-triton" if prefer_triton else "auto")
    )
    engine = "numpy"
    triton_report: Dict[str, Any] = {
        "available": probe["available"],
        "probe": probe,
        "checked": False,
        "fallback": None,
    }

    if probe["available"]:
        try:
            parity = _verify_triton_parity(fixtures)
            triton_ok = bool(all(entry["ok"] for entry in parity.values()))
            triton_report["checked"] = True
            triton_report["parity"] = parity
            triton_report["ok"] = triton_ok
            if triton_ok:
                engine = probe.get("engine") or "triton"
            else:
                ok = False
                errors.append("Triton parity check failed")
        except Exception as exc:
            triton_report["checked"] = True
            triton_report["ok"] = False
            triton_report["error"] = f"{type(exc).__name__}: {exc}"
            ok = False
            errors.append(f"Triton execution failed: {type(exc).__name__}: {exc}")
    else:
        triton_report["reason"] = probe.get("reason")
        if require_triton:
            ok = False
            errors.append(
                "--require-triton requested but Triton is unavailable: "
                f"{probe.get('reason')}"
            )
        else:
            triton_report["fallback"] = "numpy"
            triton_report["ok"] = True

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "ok": bool(ok),
        "module": __name__,
        "dry_run": True,
        "engine": engine,
        "requested": requested,
        "numpy_version": np.__version__,
        "triton": probe,
        "triton_parity": triton_report,
        "q8_0": reference["q8_0"],
        "iq3_xxs": reference["iq3_xxs"],
        "validation": reference["validation"],
        "grid": [float(v) for v in GSQ_IQ3_XXS_GRID],
        "constants": {
            "iq3_xxs_block_bytes": IQ3_XXS_BLOCK_BYTES,
            "iq3_xxs_block_weights": IQ3_XXS_BLOCK_SIZE,
            "q8_0_block_bytes": Q8_0_BLOCK_BYTES,
            "q8_0_block_weights": Q8_0_BLOCK_SIZE,
        },
        "elapsed_ms": float(elapsed_ms),
        "errors": errors,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="qwen4-hybrid-diffusion GSQ IQ3_XXS/Q8_0 Triton kernels"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run synthetic reference and optional Triton parity checks",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--require-triton",
        action="store_true",
        help="fail when the Triton backend is unavailable",
    )
    mode.add_argument(
        "--prefer-triton",
        action="store_true",
        help="use Triton when available, otherwise fall back to NumPy",
    )
    parser.add_argument("--seed", type=int, default=0, help="fixture seed")
    args = parser.parse_args(argv)
    try:
        result = run_dry_run(
            require_triton=args.require_triton,
            prefer_triton=args.prefer_triton,
            seed=args.seed,
        )
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        result = {
            "ok": False,
            "module": __name__,
            "dry_run": True,
            "engine": "numpy",
            "requested": (
                "require-triton"
                if args.require_triton
                else ("prefer-triton" if args.prefer_triton else "auto")
            ),
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    result["dry_run"] = True
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
