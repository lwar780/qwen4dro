"""Dual-backend (PyTorch / MLX / NumPy) Gated DeltaNet block.

The block keeps a strictly causal token recurrence with a fixed-size recurrent
state ``h`` plus a depthwise causal-convolution history.  The state size is
independent of the number of tokens processed (O(1) cross-block state), which
lets a 16-token denoising block be committed into the recurrent state without
replaying history.

All optional accelerator backends are imported lazily inside helper functions;
with NumPy alone every public entry point and ``--dry-run`` works.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Configuration: use the package config when Slice 1 is present, otherwise
# expose an identical fallback so this module is usable standalone.
# ---------------------------------------------------------------------------

try:  # pragma: no cover - exercised when the package exists
    from qwen4_diffusion import Qwen4Config  # type: ignore
except Exception:  # pragma: no cover - standalone fallback

    @dataclass(frozen=True)
    class Qwen4Config:  # type: ignore[no-redef]
        vocab_size: int = 151936
        hidden_size: int = 2048
        num_hidden_layers: int = 40
        block_size: int = 16
        num_routed_experts: int = 256
        num_experts_per_tok: int = 8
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
        mtp_draft_tokens: int = 3
        ple_row_bytes: int = 4096
        ple_cache_bytes: int = 512 * 1024 * 1024
        gsq_grid_id: str = "qwen4-iq3xxs-gumbel-v1"

        def layer_kind(self, idx: int) -> str:
            return "sparse_attention" if int(idx) % 4 == 3 else "deltanet"

        @property
        def num_sparse_attention_layers(self) -> int:
            return sum(
                1
                for idx in range(int(self.num_hidden_layers))
                if self.layer_kind(idx) == "sparse_attention"
            )

        @property
        def num_deltanet_layers(self) -> int:
            return int(self.num_hidden_layers) - int(self.num_sparse_attention_layers)

        @classmethod
        def tiny(cls, num_hidden_layers: int = 40) -> "Qwen4Config":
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


# ---------------------------------------------------------------------------
# Lazy backend resolution and backend-neutral array helpers
# ---------------------------------------------------------------------------


def _mlx_importable() -> bool:
    try:
        import mlx.core as mx  # noqa: F401

        return True
    except Exception:
        return False


def _mlx_metal_available() -> bool:
    try:
        import mlx.core as mx
    except Exception:
        return False
    try:
        metal = getattr(mx, "metal", None)
        if metal is not None and hasattr(metal, "is_available"):
            return bool(metal.is_available())
        dev = mx.default_device()
        return getattr(dev, "type", "") == "gpu"
    except Exception:
        return False


def _torch_importable() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def resolve_backend(backend: str = "auto") -> str:
    """Resolve ``auto|torch|mlx|numpy`` to a concrete backend name.

    Auto order follows the repository contract: MLX when importable and Metal
    is available, then PyTorch when importable, else NumPy.
    """

    if not isinstance(backend, str):
        raise ValueError(f"backend must be a string, got {type(backend).__name__}")
    key = backend.strip().lower()
    if key not in {"auto", "torch", "mlx", "numpy"}:
        raise ValueError(f"unknown backend {backend!r}; expected auto|torch|mlx|numpy")
    if key == "auto":
        if _mlx_importable() and _mlx_metal_available():
            return "mlx"
        if _torch_importable():
            return "torch"
        return "numpy"
    if key == "mlx":
        if not _mlx_importable():
            raise RuntimeError("MLX backend requested but mlx is not importable")
        return "mlx"
    if key == "torch":
        if not _torch_importable():
            raise RuntimeError("PyTorch backend requested but torch is not importable")
        return "torch"
    return "numpy"


def resolve_dtype(backend: str, dtype: Any = None) -> Any:
    """Map a dtype specification to the backend's native dtype object."""

    if backend == "numpy":
        if dtype is None:
            return np.float32
        if isinstance(dtype, np.dtype):
            return dtype.type
        if isinstance(dtype, type) and issubclass(dtype, np.generic):
            return dtype
        key = str(dtype).split(".")[-1].lower()
        mapping = {
            "float": np.float32,
            "float32": np.float32,
            "f32": np.float32,
            "float16": np.float32,
            "half": np.float32,
            "bfloat16": np.float32,
            "bf16": np.float32,
            "float64": np.float64,
            "double": np.float64,
            "f64": np.float64,
        }
        if key not in mapping:
            raise ValueError(f"unsupported NumPy dtype {dtype!r}")
        return mapping[key]
    if backend == "torch":
        import torch

        if dtype is None:
            return torch.float32
        if isinstance(dtype, torch.dtype):
            return dtype
        key = str(dtype).split(".")[-1].lower()
        mapping = {
            "float": torch.float32,
            "float32": torch.float32,
            "f32": torch.float32,
            "float16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float64": torch.float64,
            "double": torch.float64,
            "int32": torch.int32,
            "int64": torch.int64,
        }
        if key not in mapping:
            raise ValueError(f"unsupported PyTorch dtype {dtype!r}")
        return mapping[key]
    if backend == "mlx":
        import mlx.core as mx

        if dtype is None:
            return mx.float32
        if isinstance(dtype, (type(mx.float32), type(mx.int32))):
            return dtype
        key = str(dtype).split(".")[-1].lower()
        mapping = {
            "float": mx.float32,
            "float32": mx.float32,
            "f32": mx.float32,
            "float16": mx.float16,
            "half": mx.float16,
            "bfloat16": mx.bfloat16,
            "bf16": mx.bfloat16,
            "int32": mx.int32,
            "int64": mx.int64,
        }
        if key not in mapping:
            raise ValueError(f"unsupported MLX dtype {dtype!r}")
        return mapping[key]
    raise ValueError(f"unknown backend {backend!r}")


def to_numpy(value: Any) -> np.ndarray:
    """Detached conversion of any supported backend array to NumPy."""

    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (np.generic, int, float, bool)):
        return np.asarray(value)
    module = type(value).__module__
    if module.startswith("torch"):
        return value.detach().cpu().numpy()
    if module.startswith("mlx"):
        return np.array(value)
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    try:
        return np.asarray(value)
    except Exception as exc:  # pragma: no cover - defensive
        raise TypeError(f"cannot convert {type(value).__name__} to numpy") from exc


def from_numpy(array: Any, backend: str, dtype: Any = None) -> Any:
    """Create a backend array from a NumPy array / array-like."""

    arr = np.asarray(array)
    dt = resolve_dtype(backend, dtype)
    if backend == "numpy":
        return np.asarray(arr, dtype=dt)
    if backend == "torch":
        import torch

        return torch.tensor(arr, dtype=dt)
    import mlx.core as mx

    return mx.array(arr, dtype=dt)


def is_backend_array(value: Any, backend: str) -> bool:
    module = type(value).__module__
    if backend == "numpy":
        return isinstance(value, np.ndarray)
    if backend == "torch":
        return module.startswith("torch")
    if backend == "mlx":
        return module.startswith("mlx")
    return False


def cast_array(value: Any, backend: str, dtype: Any) -> Any:
    dt = resolve_dtype(backend, dtype)
    if backend == "numpy":
        if value.dtype == dt:
            return value
        return value.astype(dt)
    if backend == "torch":
        if value.dtype == dt:
            return value
        return value.to(dt)
    if value.dtype == dt:
        return value
    return value.astype(dt)


def ensure_backend_array(value: Any, backend: str, dtype: Any = None) -> Any:
    if not is_backend_array(value, backend):
        return from_numpy(to_numpy(value), backend, dtype)
    if dtype is not None:
        return cast_array(value, backend, dtype)
    return value


def shape_of(value: Any) -> Tuple[int, ...]:
    return tuple(int(d) for d in value.shape)


def zeros(backend: str, shape: Sequence[int], dtype: Any = None) -> Any:
    shp = tuple(int(s) for s in shape)
    dt = resolve_dtype(backend, dtype)
    if backend == "numpy":
        return np.zeros(shp, dtype=dt)
    if backend == "torch":
        import torch

        return torch.zeros(shp, dtype=dt)
    import mlx.core as mx

    return mx.zeros(shp, dtype=dt)


def zeros_like(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.zeros_like(value)
    if backend == "torch":
        import torch

        return torch.zeros_like(value)
    import mlx.core as mx

    return mx.zeros_like(value)


def ones(backend: str, shape: Sequence[int], dtype: Any = None) -> Any:
    shp = tuple(int(s) for s in shape)
    dt = resolve_dtype(backend, dtype)
    if backend == "numpy":
        return np.ones(shp, dtype=dt)
    if backend == "torch":
        import torch

        return torch.ones(shp, dtype=dt)
    import mlx.core as mx

    return mx.ones(shp, dtype=dt)


def full(backend: str, shape: Sequence[int], value: Any, dtype: Any = None) -> Any:
    shp = tuple(int(s) for s in shape)
    dt = resolve_dtype(backend, dtype)
    if backend == "numpy":
        return np.full(shp, value, dtype=dt)
    if backend == "torch":
        import torch

        return torch.full(shp, float(value), dtype=dt)
    import mlx.core as mx

    return mx.full(shp, float(value), dtype=dt)


def reshape(value: Any, shape: Sequence[int], backend: str) -> Any:
    shp = tuple(int(s) for s in shape)
    if backend == "numpy":
        return np.reshape(value, shp)
    if backend == "torch":
        return value.reshape(shp)
    import mlx.core as mx

    return mx.reshape(value, shp)


def transpose2(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.swapaxes(value, -1, -2)
    if backend == "torch":
        return value.transpose(-1, -2)
    import mlx.core as mx

    return mx.swapaxes(value, -1, -2)


def permute(value: Any, axes: Sequence[int], backend: str) -> Any:
    axes_t = tuple(int(a) for a in axes)
    if backend == "numpy":
        return np.transpose(value, axes_t)
    if backend == "torch":
        return value.permute(*axes_t)
    import mlx.core as mx

    return mx.transpose(value, axes_t)


def make_trainable(np_value: Any, backend: str, dtype: Any = None) -> Any:
    """Create a trainable value: torch.nn.Parameter for Torch, arrays otherwise."""

    if backend == "torch":
        import torch

        return torch.nn.Parameter(
            torch.tensor(np.asarray(np_value), dtype=resolve_dtype(backend, dtype)),
            requires_grad=True,
        )
    return from_numpy(np_value, backend, dtype)


def assign_trainable(existing: Any, value: Any, backend: str, dtype: Any = None) -> Any:
    """Update a trainable value in place where the backend requires identity.

    Torch Parameters are copied into preserving object identity; MLX tensor
    references are replaced (required for ``mx.value_and_grad``); NumPy values
    are copied with the module dtype.
    """

    if backend == "torch":
        import torch

        param = existing
        arr = np.asarray(to_numpy(value))
        with torch.no_grad():
            param.copy_(torch.as_tensor(arr, dtype=param.dtype, device=param.device))
        return param
    if backend == "mlx":
        import mlx.core as mx

        if isinstance(value, mx.array):
            return value
        return mx.array(np.asarray(to_numpy(value)), dtype=resolve_dtype(backend, dtype))
    return np.asarray(to_numpy(value), dtype=resolve_dtype(backend, dtype)).copy()


def expand_dims(value: Any, axis: int, backend: str) -> Any:
    ndim = len(shape_of(value))
    if axis < 0:
        axis = ndim + 1 + axis
    if backend == "numpy":
        return np.expand_dims(value, axis)
    if backend == "torch":
        import torch

        return torch.unsqueeze(value, axis)
    import mlx.core as mx

    return mx.expand_dims(value, axis)


def squeeze(value: Any, axis: int, backend: str) -> Any:
    if backend == "numpy":
        return np.squeeze(value, axis=axis)
    if backend == "torch":
        return value.squeeze(axis)
    import mlx.core as mx

    return mx.squeeze(value, axis)


def concat(values: Sequence[Any], axis: int, backend: str) -> Any:
    if len(values) == 1:
        return values[0]
    if backend == "numpy":
        return np.concatenate(list(values), axis=axis)
    if backend == "torch":
        import torch

        return torch.cat(list(values), dim=axis)
    import mlx.core as mx

    return mx.concatenate(list(values), axis=axis)


def stack(values: Sequence[Any], axis: int, backend: str) -> Any:
    if backend == "numpy":
        return np.stack(list(values), axis=axis)
    if backend == "torch":
        import torch

        return torch.stack(list(values), dim=axis)
    import mlx.core as mx

    return mx.stack(list(values), axis=axis)


def sum_op(
    value: Any, axis: Any = None, keepdims: bool = False, backend: str = "numpy"
) -> Any:
    if backend == "numpy":
        return np.sum(value, axis=axis, keepdims=keepdims)
    if backend == "torch":
        if axis is None:
            return value.sum()
        return torch_sum(value, axis=axis, keepdims=keepdims)
    import mlx.core as mx

    if axis is None:
        return mx.sum(value)
    return mx.sum(value, axis=axis, keepdims=keepdims)


def torch_sum(value: Any, axis: Any, keepdims: bool) -> Any:
    # Imported lazily; kept separate so torch is never touched in numpy mode.
    if isinstance(axis, (tuple, list)):
        out = value
        dims = tuple(int(a) for a in axis)
        return out.sum(dim=dims, keepdim=keepdims)
    return value.sum(dim=int(axis), keepdim=keepdims)


def mean_op(
    value: Any, axis: Any = None, keepdims: bool = False, backend: str = "numpy"
) -> Any:
    if backend == "numpy":
        return np.mean(value, axis=axis, keepdims=keepdims)
    if backend == "torch":
        if axis is None:
            return value.mean()
        return value.mean(dim=axis, keepdim=keepdims)
    import mlx.core as mx

    if axis is None:
        return mx.mean(value)
    return mx.mean(value, axis=axis, keepdims=keepdims)


def max_op(
    value: Any, axis: Any = None, keepdims: bool = False, backend: str = "numpy"
) -> Any:
    if backend == "numpy":
        return np.max(value, axis=axis, keepdims=keepdims)
    if backend == "torch":
        if axis is None:
            return value.max()
        if isinstance(axis, (tuple, list)):
            return value.amax(dim=tuple(int(a) for a in axis), keepdim=keepdims)
        return value.amax(dim=int(axis), keepdim=keepdims)
    import mlx.core as mx

    if axis is None:
        return mx.max(value)
    return mx.max(value, axis=axis, keepdims=keepdims)


def exp_op(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.exp(value)
    if backend == "torch":
        return value.exp()
    import mlx.core as mx

    return mx.exp(value)


def log_op(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.log(value)
    if backend == "torch":
        return value.log()
    import mlx.core as mx

    return mx.log(value)


def sqrt_op(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.sqrt(value)
    if backend == "torch":
        return value.sqrt()
    import mlx.core as mx

    return mx.sqrt(value)


def abs_op(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.abs(value)
    if backend == "torch":
        return value.abs()
    import mlx.core as mx

    return mx.abs(value)


def tanh_op(value: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.tanh(value)
    if backend == "torch":
        return value.tanh()
    import mlx.core as mx

    return mx.tanh(value)


def sigmoid_op(value: Any, backend: str) -> Any:
    if backend == "numpy":
        clipped = np.clip(value, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    if backend == "torch":
        import torch

        return torch.sigmoid(value)
    import mlx.core as mx

    return mx.sigmoid(value)


def silu_op(value: Any, backend: str) -> Any:
    return value * sigmoid_op(value, backend)


def softmax_op(value: Any, axis: int = -1, backend: str = "numpy") -> Any:
    if backend == "numpy":
        m = np.max(value, axis=axis, keepdims=True)
        ex = np.exp(value - m)
        return ex / np.sum(ex, axis=axis, keepdims=True)
    if backend == "torch":
        import torch

        return torch.softmax(value, dim=axis)
    import mlx.core as mx

    return mx.softmax(value, axis=axis)


def log_softmax_op(value: Any, axis: int = -1, backend: str = "numpy") -> Any:
    if backend == "numpy":
        m = np.max(value, axis=axis, keepdims=True)
        shifted = value - m
        lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
        return shifted - lse
    if backend == "torch":
        import torch

        return torch.log_softmax(value, dim=axis)
    import mlx.core as mx

    return value - mx.logsumexp(value, axis=axis, keepdims=True)


def where_op(cond: Any, a: Any, b: Any, backend: str) -> Any:
    if backend == "numpy":
        return np.where(cond, a, b)
    if backend == "torch":
        import torch

        return torch.where(cond, a, b)
    import mlx.core as mx

    return mx.where(cond, a, b)


def repeat_heads(value: Any, groups: int, backend: str, axis: int = 2) -> Any:
    if groups <= 1:
        return value
    if backend == "numpy":
        return np.repeat(value, groups, axis=axis)
    if backend == "torch":
        import torch

        return torch.repeat_interleave(value, groups, dim=axis)
    import mlx.core as mx

    return mx.repeat(value, groups, axis=axis)


def l2_normalize(
    value: Any, axis: int = -1, backend: str = "numpy", eps: float = 1e-6
) -> Any:
    sq = sum_op(value * value, axis=axis, keepdims=True, backend=backend)
    return value / sqrt_op(sq + eps, backend)


def rms_norm(
    value: Any, weight: Any, backend: str, eps: float = 1e-6
) -> Any:
    var = mean_op(value * value, axis=-1, keepdims=True, backend=backend)
    normed = value / sqrt_op(var + eps, backend)
    return normed * weight


def linear(
    x: Any,
    weight: Any,
    backend: str,
    bias: Any = None,
) -> Any:
    y = x @ transpose2(weight, backend)
    if bias is not None:
        y = y + bias
    return y


def lora_linear(
    x: Any,
    base_weight: Any,
    lora_a: Any,
    lora_b: Any,
    scale: float,
    backend: str,
    bias: Any = None,
) -> Any:
    """Linear with canonical LoRA orientation ``A [rank, in]``, ``B [out, rank]``."""

    y = linear(x, base_weight, backend, bias=bias)
    delta = (x @ transpose2(lora_a, backend)) @ transpose2(lora_b, backend)
    return y + delta * scale


def integer_array(ids: Any, backend: str, device: Any = None) -> Any:
    arr = np.asarray(ids, dtype=np.int64)
    if backend == "numpy":
        return arr
    if backend == "torch":
        import torch

        return torch.as_tensor(arr, dtype=torch.long, device=device)
    import mlx.core as mx

    return mx.array(arr.astype(np.int32))


def take_rows(value: Any, indices_np: Any, backend: str) -> Any:
    idx = np.asarray(indices_np, dtype=np.int64)
    if backend == "numpy":
        return value[idx]
    if backend == "torch":
        import torch

        return value[torch.as_tensor(idx, dtype=torch.long, device=value.device)]
    import mlx.core as mx

    return value[mx.array(idx.astype(np.int32))]


def gather_last_dim(value: Any, indices: Any, backend: str) -> Any:
    """Gather along the last dimension.

    Supports indices shaped like ``value[..., 0]`` (e.g. ``[B, T]`` for
    ``value [B, T, V]``) as well as an extra trailing index axis (e.g.
    ``[B, T, K]`` for teacher top-k gathering) by flattening the shared
    leading dimensions.
    """

    idx_arr = np.asarray(to_numpy(indices), dtype=np.int64)
    value_shape = shape_of(value)
    if len(value_shape) < 1:
        raise ValueError("gather_last_dim requires at least a 1-D value")
    vocab_dim = value_shape[-1]
    prefix = value_shape[:-1]
    if (
        idx_arr.ndim < len(prefix)
        or tuple(int(d) for d in idx_arr.shape[: len(prefix)]) != prefix
    ):
        raise ValueError(
            f"indices shape {idx_arr.shape} incompatible with value shape {value_shape}"
        )
    extra = tuple(int(d) for d in idx_arr.shape[len(prefix) :])
    n_rows = 1
    for dim in prefix:
        n_rows *= int(dim)
    extra_count = 1
    for dim in extra:
        extra_count *= int(dim)
    flat_idx = idx_arr.reshape(n_rows, extra_count)
    if backend == "numpy":
        flat_value = np.reshape(value, (n_rows, vocab_dim))
        rows = np.arange(n_rows, dtype=np.int64)[:, None]
        gathered = flat_value[rows, flat_idx]
        return np.reshape(gathered, prefix + extra)
    if backend == "torch":
        import torch

        flat_value = value.reshape(n_rows, vocab_dim)
        idx_t = torch.as_tensor(
            flat_idx, dtype=torch.long, device=value.device
        )
        gathered = torch.gather(flat_value, 1, idx_t)
        return gathered.reshape(prefix + extra)
    import mlx.core as mx

    flat_value = mx.reshape(value, (n_rows, vocab_dim))
    idx_m = mx.array(flat_idx.astype(np.int32))
    gathered = mx.take_along_axis(flat_value, idx_m, axis=-1)
    return mx.reshape(gathered, prefix + extra)


def clone_array(value: Any) -> Any:
    module = type(value).__module__
    if isinstance(value, np.ndarray):
        return value.copy()
    if module.startswith("torch"):
        return value.clone()
    if module.startswith("mlx"):
        # MLX arrays are immutable; sharing the handle is a safe clone.
        return value
    return value


def array_nbytes(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    module = type(value).__module__
    if module.startswith("torch"):
        return int(value.numel() * value.element_size())
    if module.startswith("mlx"):
        try:
            return int(value.nbytes)
        except Exception:
            size = 4
            try:
                size = int(value.dtype.size)
            except Exception:
                size = 4
            n = 1
            for dim in value.shape:
                n *= int(dim)
            return int(n * size)
    return int(np.asarray(value).nbytes)


def is_finite_array(value: Any) -> bool:
    return bool(np.all(np.isfinite(to_numpy(value))))


def argmax_numpy(value: Any, axis: int = -1) -> np.ndarray:
    return np.argmax(to_numpy(value), axis=axis)


def backend_engine_info(backend: str) -> Dict[str, Any]:
    if backend == "torch":
        import torch

        return {
            "backend": "torch",
            "module_version": getattr(torch, "__version__", "unknown"),
        }
    if backend == "mlx":
        import mlx.core as mx

        version = getattr(mx, "__version__", None)
        return {
            "backend": "mlx",
            "module_version": str(version) if version is not None else "unknown",
            "metal_available": _mlx_metal_available(),
        }
    return {"backend": "numpy", "module_version": np.__version__}


# ---------------------------------------------------------------------------
# Gated DeltaNet state and block
# ---------------------------------------------------------------------------


@dataclass
class DeltaNetState:
    """Fixed-size recurrent state for a Gated DeltaNet layer.

    ``h`` is the delta-rule memory ``[B, heads, key_dim, value_dim]``; ``conv``
    holds the last ``conv_kernel - 1`` normalized inputs.  ``pos`` and
    ``block_count`` describe how many tokens/blocks have been committed.
    """

    h: Any
    conv: Any
    pos: int = 0
    block_count: int = 0

    def clone(self) -> "DeltaNetState":
        return DeltaNetState(
            clone_array(self.h),
            clone_array(self.conv),
            int(self.pos),
            int(self.block_count),
        )

    def nbytes(self) -> int:
        return int(array_nbytes(self.h) + array_nbytes(self.conv))


class GatedDeltaNet:
    """Strictly causal gated delta-rule block with O(1) cross-block state."""

    def __init__(
        self,
        config: Any,
        layer_idx: int,
        backend: str = "auto",
        seed: int = 0,
        dtype: Any = None,
    ) -> None:
        self.config = config
        self.layer_idx = int(layer_idx)
        self.backend = resolve_backend(backend)
        self.dtype = resolve_dtype(self.backend, dtype)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.deltanet_num_heads)
        self.key_dim = int(config.deltanet_key_dim)
        self.value_dim = int(config.deltanet_value_dim)
        self.conv_kernel = max(1, int(config.deltanet_conv_kernel))
        self.block_size = int(getattr(config, "block_size", 16))
        self.q_dim = self.num_heads * self.key_dim
        self.v_dim = self.num_heads * self.value_dim
        self._prefix = f"blk.{self.layer_idx}.attn.deltanet"
        self._frozen: Dict[str, Any] = {}

        if self.hidden_size <= 0 or self.num_heads <= 0:
            raise ValueError("GatedDeltaNet requires positive hidden/head dimensions")
        if self.key_dim <= 0 or self.value_dim <= 0:
            raise ValueError("GatedDeltaNet requires positive key/value dimensions")

        rng = np.random.default_rng(int(seed) + 1009 * self.layer_idx + 17)

        def linear_w(out_dim: int, in_dim: int, scale: float = 1.0) -> Any:
            std = scale * 0.5 / math.sqrt(max(1, in_dim))
            arr = rng.normal(0.0, std, size=(out_dim, in_dim)).astype(np.float32)
            return arr

        norm_weight = np.ones((self.hidden_size,), dtype=np.float32)
        conv_weight = rng.normal(0.0, 0.2, size=(self.conv_kernel, self.hidden_size)).astype(
            np.float32
        )
        conv_bias = np.zeros((self.hidden_size,), dtype=np.float32)
        q_proj = linear_w(self.q_dim, self.hidden_size)
        k_proj = linear_w(self.q_dim, self.hidden_size)
        v_proj = linear_w(self.v_dim, self.hidden_size)
        alpha_proj = linear_w(self.num_heads, self.hidden_size, scale=0.5)
        alpha_bias = np.zeros((self.num_heads,), dtype=np.float32)
        beta_proj = linear_w(self.num_heads, self.hidden_size, scale=0.5)
        beta_bias = np.zeros((self.num_heads,), dtype=np.float32)
        out_gate_proj = linear_w(self.v_dim, self.hidden_size, scale=0.5)
        out_gate_bias = np.ones((self.v_dim,), dtype=np.float32)
        o_norm = np.ones((self.v_dim,), dtype=np.float32)
        o_proj = linear_w(self.hidden_size, self.v_dim)

        weights = {
            "norm.weight": norm_weight,
            "conv.weight": conv_weight,
            "conv.bias": conv_bias,
            "q_proj.weight": q_proj,
            "k_proj.weight": k_proj,
            "v_proj.weight": v_proj,
            "alpha_proj.weight": alpha_proj,
            "alpha_proj.bias": alpha_bias,
            "beta_proj.weight": beta_proj,
            "beta_proj.bias": beta_bias,
            "out_gate_proj.weight": out_gate_proj,
            "out_gate_proj.bias": out_gate_bias,
            "o_norm.weight": o_norm,
            "o_proj.weight": o_proj,
        }
        attr_alias = {
            "q_proj.weight": "q_proj",
            "k_proj.weight": "k_proj",
            "v_proj.weight": "v_proj",
            "alpha_proj.weight": "alpha_proj",
            "beta_proj.weight": "beta_proj",
            "out_gate_proj.weight": "out_gate_proj",
            "o_proj.weight": "o_proj",
        }
        for local_name, np_value in weights.items():
            backend_value = from_numpy(np_value, self.backend, self.dtype)
            self._frozen[f"{self._prefix}.{local_name}"] = backend_value
            attr_name = attr_alias.get(local_name, local_name.replace(".", "_"))
            setattr(self, attr_name, backend_value)

    # -- parameters ---------------------------------------------------------

    def trainable_parameters(self) -> Dict[str, Any]:
        return {}

    def all_parameters(self) -> Dict[str, Any]:
        return dict(self._frozen)

    def get_trainable_state(self) -> Dict[str, Any]:
        return {}

    def set_trainable_state(self, state: Dict[str, Any]) -> "GatedDeltaNet":
        if state:
            unknown = sorted(set(state) - set(self._frozen))
            if unknown:
                raise ValueError(
                    f"DeltaNet layer {self.layer_idx} is frozen; unknown names {unknown}"
                )
        return self

    def trainable_state_numpy(self) -> Dict[str, np.ndarray]:
        return {}

    def load_trainable_state_numpy(self, state: Dict[str, Any]) -> "GatedDeltaNet":
        self.set_trainable_state(state)
        return self

    # -- state --------------------------------------------------------------

    def initial_state(self, x: Any) -> DeltaNetState:
        if not is_backend_array(x, self.backend):
            x = ensure_backend_array(x, self.backend, self.dtype)
        batch = int(shape_of(x)[0])
        h = zeros(
            self.backend,
            (batch, self.num_heads, self.key_dim, self.value_dim),
            self.dtype,
        )
        conv = zeros(
            self.backend,
            (batch, max(0, self.conv_kernel - 1), self.hidden_size),
            self.dtype,
        )
        return DeltaNetState(h=h, conv=conv, pos=0, block_count=0)

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        x: Any,
        state: Optional[DeltaNetState] = None,
        commit: bool = True,
    ) -> Tuple[Any, DeltaNetState]:
        """Process ``x`` ``[B, T, H]`` and return ``(out, new_state)``.

        The token recurrence is strictly causal: token ``t`` depends only on
        tokens ``<= t``.  The returned state is a fresh fixed-size state that
        describes the processed sequence; the input ``state`` is never mutated,
        including when ``commit=False``.
        """

        x = ensure_backend_array(x, self.backend, self.dtype)
        shp = shape_of(x)
        if len(shp) != 3:
            raise ValueError(f"GatedDeltaNet expects x [B,T,H], got shape {shp}")
        batch, seq_len, hidden = shp
        if hidden != self.hidden_size:
            raise ValueError(
                f"hidden size mismatch: expected {self.hidden_size}, got {hidden}"
            )

        if state is None:
            prev_h = zeros(
                self.backend,
                (batch, self.num_heads, self.key_dim, self.value_dim),
                self.dtype,
            )
            prev_conv = zeros(
                self.backend,
                (batch, max(0, self.conv_kernel - 1), self.hidden_size),
                self.dtype,
            )
            pos_in = 0
            block_count_in = 0
        else:
            prev_h = state.h
            prev_conv = state.conv
            pos_in = int(state.pos)
            block_count_in = int(state.block_count)

        # Pre-norm input is frozen RMSNorm; it is tokenwise so it preserves
        # causality and cross-block equivalence.
        xn = rms_norm(x, self.norm_weight, self.backend)

        # Causal depthwise convolution over the normalized inputs.
        if self.conv_kernel > 1:
            seq = concat([prev_conv, xn], axis=1, backend=self.backend)
        else:
            seq = xn
        conv_out = zeros(self.backend, (batch, seq_len, self.hidden_size), self.dtype)
        for lag in range(self.conv_kernel):
            seg = seq[:, lag : lag + seq_len, :]
            weight_lag = self.conv_weight[lag]  # [H]
            conv_out = conv_out + seg * weight_lag
        conv_out = conv_out + self.conv_bias
        if self.conv_kernel > 1:
            new_conv = seq[
                :, seq_len : seq_len + (self.conv_kernel - 1), :
            ]
        else:
            new_conv = zeros(
                self.backend, (batch, 0, self.hidden_size), self.dtype
            )

        q = reshape(
            linear(conv_out, self.q_proj, self.backend),
            (batch, seq_len, self.num_heads, self.key_dim),
            self.backend,
        )
        k = reshape(
            linear(conv_out, self.k_proj, self.backend),
            (batch, seq_len, self.num_heads, self.key_dim),
            self.backend,
        )
        v = reshape(
            linear(conv_out, self.v_proj, self.backend),
            (batch, seq_len, self.num_heads, self.value_dim),
            self.backend,
        )
        alpha_logits = linear(conv_out, self.alpha_proj, self.backend, self.alpha_proj_bias)
        alpha = sigmoid_op(alpha_logits, self.backend)  # [B,T,heads]
        beta_logits = linear(conv_out, self.beta_proj, self.backend, self.beta_proj_bias)
        beta = sigmoid_op(beta_logits, self.backend)  # [B,T,heads]
        gate = silu_op(
            linear(
                conv_out,
                self.out_gate_proj,
                self.backend,
                self.out_gate_proj_bias,
            ),
            self.backend,
        )
        gate = reshape(
            gate,
            (batch, seq_len, self.num_heads, self.value_dim),
            self.backend,
        )
        q = l2_normalize(q, axis=-1, backend=self.backend)
        k = l2_normalize(k, axis=-1, backend=self.backend)

        h_state = prev_h
        outputs: List[Any] = []
        for t in range(seq_len):
            q_t = q[:, t]  # [B, heads, key_dim]
            k_t = k[:, t]  # [B, heads, key_dim]
            v_t = v[:, t]  # [B, heads, value_dim]
            a_t = alpha[:, t]  # [B, heads]
            b_t = beta[:, t]  # [B, heads]
            g_t = gate[:, t]  # [B, heads, value_dim]

            pred = squeeze(
                expand_dims(k_t, -2, self.backend) @ h_state,
                -2,
                self.backend,
            )  # [B, heads, value_dim]
            delta = (v_t - pred) * expand_dims(b_t, -1, self.backend)
            outer = expand_dims(k_t, -1, self.backend) * expand_dims(
                delta, -2, self.backend
            )
            a_scale = reshape(
                a_t, (batch, self.num_heads, 1, 1), self.backend
            )
            h_state = h_state * a_scale + outer
            y_t = squeeze(
                expand_dims(q_t, -2, self.backend) @ h_state,
                -2,
                self.backend,
            )  # [B, heads, value_dim]
            outputs.append(y_t * g_t)

        if seq_len == 0:
            y = zeros(
                self.backend,
                (batch, 0, self.num_heads, self.value_dim),
                self.dtype,
            )
        else:
            y = stack(outputs, axis=1, backend=self.backend)
        y = reshape(
            y, (batch, seq_len, self.num_heads * self.value_dim), self.backend
        )
        y = rms_norm(y, self.o_norm_weight, self.backend)
        out = linear(y, self.o_proj, self.backend)

        pos_new = pos_in + seq_len
        block_count_new = (
            (pos_new + self.block_size - 1) // self.block_size if pos_new else 0
        )
        advanced = DeltaNetState(
            h=h_state,
            conv=new_conv,
            pos=pos_new,
            block_count=max(block_count_in, block_count_new),
        )
        # ``commit`` is accepted for API parity across hybrid layers.  The
        # returned state always describes the processed sequence and the input
        # state is never modified in place.
        _ = commit
        return out, advanced


# ---------------------------------------------------------------------------
# CLI dry-run
# ---------------------------------------------------------------------------


def run_dry_run(
    backend: str = "auto",
    seq_len: int = 16,
    seed: int = 0,
    check_grad: bool = False,
) -> Dict[str, Any]:
    resolved = resolve_backend(backend)
    config = Qwen4Config.tiny(num_hidden_layers=4)
    layer = GatedDeltaNet(config, layer_idx=0, backend=resolved, seed=seed)
    rng = np.random.default_rng(int(seed) + 123)
    x_np = rng.normal(0.0, 0.5, size=(1, int(seq_len), config.hidden_size)).astype(
        np.float32
    )
    x = from_numpy(x_np, resolved, layer.dtype)

    out, state = layer.forward(x, state=None, commit=True)
    out_np = to_numpy(out)
    finite = bool(np.all(np.isfinite(out_np)))

    # Strict causality: perturb the last token; all earlier outputs must match.
    x_pert_np = x_np.copy()
    x_pert_np[:, -1, :] += 0.75
    out_pert, _ = layer.forward(from_numpy(x_pert_np, resolved, layer.dtype))
    out_pert_np = to_numpy(out_pert)
    if seq_len > 1:
        prefix_diff = float(
            np.max(np.abs(out_np[:, :-1, :] - out_pert_np[:, :-1, :]))
        )
    else:
        prefix_diff = 0.0
    last_diff = float(np.max(np.abs(out_np[:, -1, :] - out_pert_np[:, -1, :])))
    causal = prefix_diff <= 1e-6 and last_diff > 0.0

    # Cross-block equivalence: split the sequence at half and carry state.
    split = max(1, int(seq_len) // 2)
    x1 = from_numpy(x_np[:, :split, :], resolved, layer.dtype)
    x2 = from_numpy(x_np[:, split:, :], resolved, layer.dtype)
    out1, s1 = layer.forward(x1, state=None, commit=True)
    out2, s2 = layer.forward(x2, state=s1, commit=True)
    out_split = np.concatenate([to_numpy(out1), to_numpy(out2)], axis=1)
    cross_diff = float(np.max(np.abs(out_np - out_split))) if out_np.size else 0.0
    cross_ok = cross_diff <= 1e-4 and bool(np.all(np.isfinite(out_split)))

    # No in-place mutation of the input state on commit=False.
    before_h = to_numpy(state.h).copy()
    before_conv = to_numpy(state.conv).copy()
    before_pos = int(state.pos)
    _, preview_state = layer.forward(x, state=state, commit=False)
    unchanged = bool(
        np.array_equal(before_h, to_numpy(state.h))
        and np.array_equal(before_conv, to_numpy(state.conv))
        and int(state.pos) == before_pos
    )
    preview_advanced = int(preview_state.pos) == before_pos + int(seq_len)

    # State byte-size independence from history length.
    x_long_np = rng.normal(
        0.0, 0.5, size=(1, int(seq_len) * 2, config.hidden_size)
    ).astype(np.float32)
    _, state_long = layer.forward(
        from_numpy(x_long_np, resolved, layer.dtype), state=None, commit=True
    )
    state_bytes = int(state.nbytes())
    state_bytes_long = int(state_long.nbytes())
    shapes_ok = (
        shape_of(state.h) == shape_of(state_long.h)
        and shape_of(state.conv) == shape_of(state_long.conv)
    )
    state_independent = state_bytes == state_bytes_long and shapes_ok

    sensitivity_ok = True
    sensitivity = None
    if check_grad:
        eps = 1e-3
        x_plus_np = x_np.copy()
        x_plus_np[:, -1, 0] += eps
        x_minus_np = x_np.copy()
        x_minus_np[:, -1, 0] -= eps
        o_plus, _ = layer.forward(from_numpy(x_plus_np, resolved, layer.dtype))
        o_minus, _ = layer.forward(from_numpy(x_minus_np, resolved, layer.dtype))
        deriv = (
            to_numpy(o_plus)[:, -1, :] - to_numpy(o_minus)[:, -1, :]
        ) / (2.0 * eps)
        sensitivity = float(np.max(np.abs(deriv)))
        sensitivity_ok = bool(np.isfinite(sensitivity) and sensitivity > 0.0)

    return {
        "module": "qwen4_diffusion.model.deltanet",
        "mode": "dry-run",
        "backend_requested": backend,
        "backend_resolved": resolved,
        "engine": backend_engine_info(resolved),
        "config": {
            "hidden_size": config.hidden_size,
            "heads": config.deltanet_num_heads,
            "key_dim": config.deltanet_key_dim,
            "value_dim": config.deltanet_value_dim,
            "conv_kernel": config.deltanet_conv_kernel,
        },
        "seq_len": int(seq_len),
        "output_shape": list(shape_of(out)),
        "output_finite": finite,
        "strict_causality": bool(causal),
        "causality_prefix_max_abs_diff": prefix_diff,
        "causality_last_token_max_abs_diff": last_diff,
        "cross_block_equivalence": bool(cross_ok),
        "cross_block_max_abs_diff": cross_diff,
        "non_commit_input_state_unchanged": unchanged,
        "non_commit_preview_state_advanced": bool(preview_advanced),
        "state_shapes": {
            "h": list(shape_of(state.h)),
            "conv": list(shape_of(state.conv)),
        },
        "state_pos": int(state.pos),
        "state_block_count": int(state.block_count),
        "state_bytes": state_bytes,
        "state_bytes_long_history": state_bytes_long,
        "state_bytes_independent_of_history": bool(state_independent),
        "trainable_parameter_tensors": 0,
        "trainable_scalar_count": 0,
        "grad_check_requested": bool(check_grad),
        "sensitivity_check_ok": bool(sensitivity_ok) if check_grad else None,
        "input_output_sensitivity_max_abs": sensitivity,
        "ok": bool(finite and causal and cross_ok and unchanged and state_independent),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gated DeltaNet dual-backend dry-run smoke test"
    )
    parser.add_argument("--dry-run", action="store_true", help="run synthetic smoke test")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "torch", "mlx", "numpy"],
        help="execution backend",
    )
    parser.add_argument("--seq-len", type=int, default=16, help="tokens per call")
    parser.add_argument("--seed", type=int, default=0, help="deterministic seed")
    parser.add_argument(
        "--check-grad",
        action="store_true",
        help="run bounded finite-difference input sensitivity check",
    )
    args = parser.parse_args(argv)
    summary = run_dry_run(
        backend=args.backend,
        seq_len=args.seq_len,
        seed=args.seed,
        check_grad=bool(args.check_grad),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("ok", False) else 1


if __name__ == "__main__":
    sys.exit(main())
