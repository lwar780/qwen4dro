"""Shared Context LoRA distillation trainer for qwen4_diffusion.

Implements:
* Backend auto-selection: torch (CUDA/Triton), MLX (Metal), NumPy reference.
* A tiny differentiable causal LM with LoRA adapters used as the built-in
  reference implementation until ``qwen4_diffusion.model`` / ``kernels`` exist.
* Shifted masked cross-entropy + top-k teacher KL loss and its analytic
  gradient (backend-neutral operations).
* LoRA freeze audit, Adam optimizer, safetensors checkpoint save/load/resume.
* Periodic HF Hub checkpoint upload, RAM watchdog, GitHub repository_dispatch
  payload builder/HTTP sender (dry-run never touches the network).
* A comprehensive ``--dry-run`` that runs two steps, verifies checkpoint
  reload/resume determinism, and builds the dispatch payload offline.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Import the data module robustly both as a package and when executed directly.
try:
    from . import distill_data as dd
except Exception:  # pragma: no cover - fallback for unusual invocation modes
    try:
        from qwen4_diffusion.train import distill_data as dd  # type: ignore
    except Exception:
        _distill_path = Path(__file__).with_name("distill_data.py")
        _spec = importlib.util.spec_from_file_location("qwen4_distill_data", _distill_path)
        if _spec is None or _spec.loader is None:
            raise
        dd = importlib.util.module_from_spec(_spec)  # type: ignore
        _spec.loader.exec_module(dd)  # type: ignore


# Re-export pure-NumPy safetensors helpers for callers that expect them here.
save_safetensors = dd.save_safetensors
load_safetensors = dd.load_safetensors
REQUIRED_SHARD_TENSORS = dd.REQUIRED_SHARD_TENSORS

CHECKPOINT_FORMAT = "qwen4_shared_context_checkpoint"
CHECKPOINT_VERSION = "1"

MODEL_PARAM_NAMES: Tuple[str, ...] = (
    "embed",
    "pos",
    "W1",
    "b1",
    "W2",
    "b2",
    "A1",
    "B1",
    "A2",
    "B2",
)
TRAINABLE_PARAM_NAMES: Tuple[str, ...] = ("A1", "B1", "A2", "B2")
FROZEN_PARAM_NAMES: Tuple[str, ...] = ("embed", "pos", "W1", "b1", "W2", "b2")


# ---------------------------------------------------------------------------
# Backends: NumPy reference, PyTorch CUDA/CPU, MLX Metal
# ---------------------------------------------------------------------------


class BackendError(RuntimeError):
    pass


def _np_dtype(name: str) -> Any:
    return {
        "float32": np.float32,
        "float64": np.float64,
        "int64": np.int64,
        "int32": np.int32,
        "uint8": np.uint8,
        "bool": np.bool_,
    }[name]


class NumpyBackend:
    name = "numpy"
    device = "cpu"

    def from_numpy(self, arr: Any, dtype: str = "float32") -> np.ndarray:
        return np.asarray(arr, dtype=_np_dtype(dtype)).copy()

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.array(x, copy=True)

    def zeros(self, shape: Sequence[int], dtype: str = "float32") -> np.ndarray:
        return np.zeros(tuple(int(s) for s in shape), dtype=_np_dtype(dtype))

    def ones(self, shape: Sequence[int], dtype: str = "float32") -> np.ndarray:
        return np.ones(tuple(int(s) for s in shape), dtype=_np_dtype(dtype))

    def arange(self, n: int, dtype: str = "int64") -> np.ndarray:
        return np.arange(int(n), dtype=_np_dtype(dtype))

    def matmul(self, a: Any, b: Any) -> np.ndarray:
        return a @ b

    def transpose2d(self, a: Any) -> np.ndarray:
        return a.T

    def reshape(self, x: Any, shape: Sequence[int]) -> np.ndarray:
        return x.reshape(tuple(int(s) for s in shape))

    def sum(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.sum(x, axis=axis, keepdims=keepdims)

    def max(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.max(x, axis=axis, keepdims=keepdims)

    def exp(self, x: Any) -> Any:
        return np.exp(x)

    def log(self, x: Any) -> Any:
        return np.log(x)

    def sqrt(self, x: Any) -> Any:
        return np.sqrt(x)

    def relu(self, x: Any) -> Any:
        return np.maximum(x, np.float32(0.0))

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        result = np.where(cond, a, b)
        scalar_float32 = (
            (isinstance(a, np.ndarray) and a.dtype == np.float32)
            or (isinstance(b, np.ndarray) and b.dtype == np.float32)
        )
        if scalar_float32:
            result = np.asarray(result, dtype=np.float32)
        return result

    def mask_float(self, cond: Any) -> np.ndarray:
        return np.where(cond, np.float32(1.0), np.float32(0.0)).astype(np.float32)

    def to_float(self, x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float32)

    def take_rows(self, table: Any, ids: Any) -> Any:
        return table[ids]

    def slice_time(self, x: Any, start: int, end: Optional[int]) -> Any:
        return x[:, start:end, :]

    def item(self, x: Any) -> float:
        return float(np.asarray(x).item())


class TorchBackend:
    name = "torch"

    def __init__(self, device: Optional[str] = None) -> None:
        try:
            import torch  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise BackendError(f"torch backend unavailable: {exc}") from exc
        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(torch.device(device))

    def _dtype(self, dtype: str) -> Any:
        torch = self.torch
        return {
            "float32": torch.float32,
            "float64": torch.float64,
            "int64": torch.int64,
            "int32": torch.int32,
            "uint8": torch.uint8,
            "bool": torch.bool,
        }[dtype]

    def from_numpy(self, arr: Any, dtype: str = "float32") -> Any:
        return self.torch.tensor(
            np.ascontiguousarray(np.asarray(arr)),
            dtype=self._dtype(dtype),
            device=self.torch.device(self.device),
        )

    def to_numpy(self, x: Any) -> np.ndarray:
        return x.detach().cpu().numpy().copy()

    def zeros(self, shape: Sequence[int], dtype: str = "float32") -> Any:
        return self.torch.zeros(
            tuple(int(s) for s in shape), dtype=self._dtype(dtype), device=self.torch.device(self.device)
        )

    def ones(self, shape: Sequence[int], dtype: str = "float32") -> Any:
        return self.torch.ones(
            tuple(int(s) for s in shape), dtype=self._dtype(dtype), device=self.torch.device(self.device)
        )

    def arange(self, n: int, dtype: str = "int64") -> Any:
        return self.torch.arange(
            int(n), dtype=self._dtype(dtype), device=self.torch.device(self.device)
        )

    def matmul(self, a: Any, b: Any) -> Any:
        return self.torch.matmul(a, b)

    def transpose2d(self, a: Any) -> Any:
        return a.transpose(0, 1)

    def reshape(self, x: Any, shape: Sequence[int]) -> Any:
        return self.torch.reshape(x, tuple(int(s) for s in shape))

    def sum(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        if axis is None:
            return self.torch.sum(x)
        return self.torch.sum(x, dim=int(axis), keepdim=bool(keepdims))

    def max(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        if axis is None:
            return self.torch.max(x)
        return self.torch.max(x, dim=int(axis), keepdim=bool(keepdims)).values

    def exp(self, x: Any) -> Any:
        return self.torch.exp(x)

    def log(self, x: Any) -> Any:
        return self.torch.log(x)

    def sqrt(self, x: Any) -> Any:
        return self.torch.sqrt(x)

    def relu(self, x: Any) -> Any:
        return self.torch.relu(x)

    def _as_tensor(self, value: Any, like: Any = None) -> Any:
        torch = self.torch
        if isinstance(value, torch.Tensor):
            return value
        if like is not None:
            return torch.as_tensor(value, dtype=like.dtype, device=like.device)
        if isinstance(value, bool):
            return torch.as_tensor(value, dtype=torch.bool, device=self.device)
        if isinstance(value, int):
            return torch.as_tensor(value, dtype=torch.int64, device=self.device)
        return torch.as_tensor(float(value), dtype=torch.float32, device=self.device)

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        if not isinstance(a, self.torch.Tensor):
            a = self._as_tensor(a, like=b if isinstance(b, self.torch.Tensor) else None)
        if not isinstance(b, self.torch.Tensor):
            b = self._as_tensor(b, like=a)
        return self.torch.where(cond, a, b)

    def mask_float(self, cond: Any) -> Any:
        return cond.to(self.torch.float32)

    def to_float(self, x: Any) -> Any:
        return x.to(self.torch.float32)

    def take_rows(self, table: Any, ids: Any) -> Any:
        return table[ids]

    def slice_time(self, x: Any, start: int, end: Optional[int]) -> Any:
        return x[:, start:end, :]

    def item(self, x: Any) -> float:
        return float(x.detach().cpu().item())


class MlxBackend:
    name = "mlx"

    def __init__(self) -> None:
        try:
            import mlx.core as mx  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise BackendError(f"mlx backend unavailable: {exc}") from exc
        self.mx = mx
        try:
            self.device = str(mx.default_device())
        except Exception:
            self.device = "metal"

    def _dtype(self, dtype: str) -> Any:
        mx = self.mx
        return {
            "float32": mx.float32,
            "float64": mx.float32,  # MLX trains in float32
            "int64": mx.int64,
            "int32": mx.int32,
            "uint8": mx.uint8,
            "bool": mx.bool_,
        }[dtype]

    def from_numpy(self, arr: Any, dtype: str = "float32") -> Any:
        return self.mx.array(np.asarray(arr), dtype=self._dtype(dtype))

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.array(x, copy=True)

    def zeros(self, shape: Sequence[int], dtype: str = "float32") -> Any:
        return self.mx.zeros(tuple(int(s) for s in shape), dtype=self._dtype(dtype))

    def ones(self, shape: Sequence[int], dtype: str = "float32") -> Any:
        return self.mx.ones(tuple(int(s) for s in shape), dtype=self._dtype(dtype))

    def arange(self, n: int, dtype: str = "int64") -> Any:
        return self.mx.arange(int(n), dtype=self._dtype(dtype))

    def matmul(self, a: Any, b: Any) -> Any:
        return self.mx.matmul(a, b)

    def transpose2d(self, a: Any) -> Any:
        return a.T

    def reshape(self, x: Any, shape: Sequence[int]) -> Any:
        return self.mx.reshape(x, tuple(int(s) for s in shape))

    def sum(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return self.mx.sum(x, axis=axis, keepdims=keepdims)

    def max(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return self.mx.max(x, axis=axis, keepdims=keepdims)

    def exp(self, x: Any) -> Any:
        return self.mx.exp(x)

    def log(self, x: Any) -> Any:
        return self.mx.log(x)

    def sqrt(self, x: Any) -> Any:
        return self.mx.sqrt(x)

    def relu(self, x: Any) -> Any:
        return self.mx.maximum(x, self.mx.array(0.0, dtype=self.mx.float32))

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        mx = self.mx
        if not isinstance(a, mx.array):
            ref = b if isinstance(b, mx.array) else None
            dtype = ref.dtype if ref is not None else mx.float32
            a = mx.array(a, dtype=dtype)
        if not isinstance(b, mx.array):
            ref = a if isinstance(a, mx.array) else None
            dtype = ref.dtype if ref is not None else mx.float32
            b = mx.array(b, dtype=dtype)
        return mx.where(cond, a, b)

    def mask_float(self, cond: Any) -> Any:
        return cond.astype(self.mx.float32)

    def to_float(self, x: Any) -> Any:
        return x.astype(self.mx.float32)

    def take_rows(self, table: Any, ids: Any) -> Any:
        return self.mx.take(table, ids, axis=0)

    def slice_time(self, x: Any, start: int, end: Optional[int]) -> Any:
        return x[:, start:end, :]

    def item(self, x: Any) -> float:
        return float(np.array(x).item())


def probe_backends() -> Dict[str, Any]:
    """Probe available backends without importing anything network-related."""
    info: Dict[str, Any] = {
        "numpy": {"available": True, "version": getattr(np, "__version__", "unknown"), "device": "cpu"},
        "torch": {"available": False, "cuda": False, "triton": False, "version": None},
        "mlx": {"available": False, "metal": False, "version": None},
    }
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        triton_available = importlib.util.find_spec("triton") is not None
        info["torch"] = {
            "available": True,
            "cuda": cuda_available,
            "triton": bool(triton_available),
            "version": str(getattr(torch, "__version__", "unknown")),
            "device": "cuda" if cuda_available else "cpu",
        }
    except Exception:
        pass
    try:
        import mlx.core as mx  # type: ignore

        metal = False
        try:
            metal_api = getattr(mx, "metal", None)
            metal = bool(metal_api.is_available()) if metal_api is not None and hasattr(metal_api, "is_available") else False
        except Exception:
            metal = False
        if not metal:
            try:
                metal = "gpu" in str(mx.default_device()).lower()
            except Exception:
                metal = False
        info["mlx"] = {
            "available": True,
            "metal": bool(metal),
            "version": str(getattr(mx, "__version__", "unknown")),
            "device": str(mx.default_device()),
        }
    except Exception:
        pass
    return info


def select_backend(preferred: str = "auto") -> str:
    """Select a training backend.

    Auto order: torch (CUDA/Triton) -> MLX (Metal) -> NumPy reference fallback.
    Explicit names validate availability and return the requested backend.
    """
    pref = (preferred or "auto").strip().lower()
    if pref in {"numpy", "np", "reference"}:
        return "numpy"
    if pref in {"mlx", "metal"}:
        try:
            import mlx.core as mx  # type: ignore  # noqa: F401
        except Exception as exc:
            raise BackendError(f"MLX backend requested but unavailable: {exc}") from exc
        return "mlx"
    if pref in {"torch", "cuda", "triton", "torch-cuda"}:
        try:
            import torch  # type: ignore  # noqa: F401
        except Exception as exc:
            raise BackendError(f"torch backend requested but unavailable: {exc}") from exc
        return "torch"
    if pref != "auto":
        raise BackendError(f"Unknown backend {preferred!r}; choose auto, torch, mlx, or numpy")

    info = probe_backends()
    torch_info = info["torch"]
    mlx_info = info["mlx"]
    if torch_info["available"] and (torch_info["cuda"] or torch_info["triton"]):
        return "torch"
    if mlx_info["available"] and mlx_info["metal"]:
        return "mlx"
    return "numpy"


def create_backend(name: Optional[str] = None, preferred: str = "auto") -> Any:
    resolved = name if name else select_backend(preferred)
    resolved = resolved.lower()
    if resolved in {"auto", "reference", "np"}:
        resolved = select_backend("auto")
    if resolved == "numpy":
        return NumpyBackend()
    if resolved == "torch":
        return TorchBackend()
    if resolved in {"mlx", "metal"}:
        return MlxBackend()
    raise BackendError(f"Unknown backend {resolved!r}")


detect_backend = select_backend
auto_select_backend = select_backend


# ---------------------------------------------------------------------------
# Tiny reference causal LM with LoRA adapters
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    backend: str = "auto"
    steps: int = 2
    batch_size: int = 2
    seq_len: int = dd.DEFAULT_SEQ_LEN
    vocab_size: int = dd.DEFAULT_VOCAB_SIZE
    top_k: int = dd.DEFAULT_TOP_K
    d_model: int = 32
    hidden_size: int = 64
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lr: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    kl_weight: float = 0.5
    seed: int = 42
    checkpoint_dir: str = "/tmp/qwen4_train_dryrun"
    checkpoint_every: int = 1
    data_dir: Optional[str] = None
    repo_id: Optional[str] = None
    repo_prefix: str = "shards"
    hf_upload_repo: Optional[str] = None
    hf_upload_every: int = 1
    hf_repo_type: str = "dataset"
    hf_delete_uploaded: bool = False
    hf_private: bool = False
    github_repo: str = "lwar780/qwen4dro"
    github_event_type: str = "qwen4_adapter_ready"
    ram_limit_mb: Optional[float] = None
    ram_fraction: float = 0.9
    ram_min_free_mb: float = 128.0
    dry_run: bool = False
    allow_synthetic: bool = True
    resume_from: Optional[str] = None
    # Secrets are kept only in memory and excluded from checkpoint metadata.
    hf_token: Optional[str] = field(default=None, repr=False)
    github_token: Optional[str] = field(default=None, repr=False)

    def safe_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        for key in list(raw.keys()):
            if "token" in key.lower():
                raw.pop(key, None)
        return raw


class TinyLoRAModel:
    """Small differentiable causal LM with LoRA on both linear layers.

    Base weights (``embed``, ``pos``, ``W1``, ``b1``, ``W2``, ``b2``) are
    frozen; only ``A1``, ``B1``, ``A2``, ``B2`` are trainable.
    """

    trainable_names: Tuple[str, ...] = TRAINABLE_PARAM_NAMES
    frozen_names: Tuple[str, ...] = FROZEN_PARAM_NAMES

    def __init__(self, config: TrainConfig, backend: Any) -> None:
        self.config = config
        self.backend = backend
        self.lora_scale = float(config.lora_alpha) / float(config.lora_rank)
        self.params: Dict[str, Any] = {}
        self.requires_grad: Dict[str, bool] = {}
        self._init_params()
        for name in MODEL_PARAM_NAMES:
            self.requires_grad[name] = name in self.trainable_names

    def _init_params(self) -> None:
        rng = np.random.default_rng(int(self.config.seed))
        cfg = self.config
        d_model = int(cfg.d_model)
        hidden = int(cfg.hidden_size)
        vocab = int(cfg.vocab_size)
        seq_len = max(1, int(cfg.seq_len))
        rank = int(cfg.lora_rank)
        if rank < 1:
            raise ValueError("lora_rank must be at least 1")

        embed = rng.normal(0.0, 0.02, size=(vocab, d_model)).astype(np.float32)
        pos = rng.normal(0.0, 0.02, size=(seq_len, d_model)).astype(np.float32)
        W1 = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, hidden)).astype(np.float32)
        b1 = np.zeros((hidden,), dtype=np.float32)
        W2 = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(hidden, vocab)).astype(np.float32)
        b2 = np.zeros((vocab,), dtype=np.float32)
        A1 = rng.normal(0.0, 0.02, size=(d_model, rank)).astype(np.float32)
        B1 = np.zeros((rank, hidden), dtype=np.float32)
        A2 = rng.normal(0.0, 0.02, size=(hidden, rank)).astype(np.float32)
        B2 = np.zeros((rank, vocab), dtype=np.float32)

        numpy_params = {
            "embed": embed,
            "pos": pos,
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2,
            "A1": A1,
            "B1": B1,
            "A2": A2,
            "B2": B2,
        }
        for name, value in numpy_params.items():
            self.params[name] = self.backend.from_numpy(value, "float32")

    def forward(self, input_ids: Any) -> Tuple[Any, Dict[str, Any]]:
        backend = self.backend
        params = self.params
        batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        x = backend.take_rows(params["embed"], input_ids)
        x = x + params["pos"][:seq_len]
        W1_eff = params["W1"] + self.lora_scale * backend.matmul(params["A1"], params["B1"])
        pre = backend.matmul(x, W1_eff) + params["b1"]
        act = backend.relu(pre)
        W2_eff = params["W2"] + self.lora_scale * backend.matmul(params["A2"], params["B2"])
        logits = backend.matmul(act, W2_eff) + params["b2"]
        cache = {
            "x": x,
            "pre": pre,
            "act": act,
            "W1_eff": W1_eff,
            "W2_eff": W2_eff,
            "batch_size": batch_size,
            "seq_len": seq_len,
        }
        return logits, cache

    def backward(self, dlogits: Any, cache: Mapping[str, Any]) -> Dict[str, Any]:
        backend = self.backend
        params = self.params
        batch_size = int(cache["batch_size"])
        seq_len = int(cache["seq_len"])
        # The shifted loss uses logits at positions 0..T-2 only.
        pred_len = seq_len - 1
        n_tokens = batch_size * pred_len
        vocab = int(dlogits.shape[-1])
        hidden = int(params["W1"].shape[1])
        d_model = int(params["W1"].shape[0])

        dlogits_2d = backend.reshape(dlogits, (n_tokens, vocab))
        act_2d = backend.reshape(cache["act"][:, :pred_len, :], (n_tokens, hidden))
        x_2d = backend.reshape(cache["x"][:, :pred_len, :], (n_tokens, d_model))
        pre_2d = backend.reshape(cache["pre"][:, :pred_len, :], (n_tokens, hidden))

        dW2_eff = backend.matmul(backend.transpose2d(act_2d), dlogits_2d)
        A2 = params["A2"]
        B2 = params["B2"]
        dA2 = self.lora_scale * backend.matmul(dW2_eff, backend.transpose2d(B2))
        dB2 = self.lora_scale * backend.matmul(backend.transpose2d(A2), dW2_eff)

        dact_2d = backend.matmul(dlogits_2d, backend.transpose2d(cache["W2_eff"]))
        relu_mask = backend.mask_float(pre_2d > 0.0)
        dpre_2d = dact_2d * relu_mask
        dW1_eff = backend.matmul(backend.transpose2d(x_2d), dpre_2d)
        A1 = params["A1"]
        B1 = params["B1"]
        dA1 = self.lora_scale * backend.matmul(dW1_eff, backend.transpose2d(B1))
        dB1 = self.lora_scale * backend.matmul(backend.transpose2d(A1), dW1_eff)
        return {"A1": dA1, "B1": dB1, "A2": dA2, "B2": dB2}

    def state_dict_numpy(self) -> Dict[str, np.ndarray]:
        return {name: self.backend.to_numpy(self.params[name]) for name in MODEL_PARAM_NAMES}

    def load_state_dict_numpy(self, state: Mapping[str, np.ndarray]) -> None:
        for name in MODEL_PARAM_NAMES:
            if name not in state:
                raise ValueError(f"missing model parameter {name!r}")
            arr = np.asarray(state[name], dtype=np.float32)
            expected_shape = tuple(int(s) for s in self.params[name].shape)
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f"shape mismatch for {name}: checkpoint {tuple(arr.shape)} != model {expected_shape}"
                )
            self.params[name] = self.backend.from_numpy(arr, "float32")

    def parameters(self) -> Dict[str, Any]:
        return dict(self.params)


# ---------------------------------------------------------------------------
# Shifted masked CE + top-k teacher KL
# ---------------------------------------------------------------------------


def compute_shifted_loss_backend(
    backend: Any,
    logits: Any,
    input_ids: Any,
    attention_mask: Any,
    loss_mask: Any,
    teacher_topk_ids: Any,
    teacher_topk_logprobs: Any,
    *,
    kl_weight: float = 0.5,
) -> Dict[str, Any]:
    """Backend-neutral shifted masked CE + top-k teacher KL.

    ``logits`` has shape ``[B, T, V]``.  Position ``t`` predicts token
    ``input_ids[:, t + 1]``; teacher row ``t`` is the teacher distribution for
    that next token.  Both CE and KL are masked by ``loss_mask[:, 1:]`` and
    attention masks, averaged over valid supervised tokens.
    """
    if len(logits.shape) != 3:
        raise ValueError(f"logits must have shape [B, T, V], got {tuple(logits.shape)}")
    batch_size, seq_len, vocab = (int(x) for x in logits.shape)
    if seq_len < 2:
        raise ValueError("sequence length must be at least 2 for shifted loss")
    top_k = int(teacher_topk_ids.shape[-1])

    # Predict positions 0..T-2 against targets 1..T-1 and teacher rows 0..T-2.
    pred_logits = backend.slice_time(logits, 0, seq_len - 1)
    targets = input_ids[:, 1:]
    attn_prev = backend.to_float(attention_mask[:, :-1])
    attn_tgt = backend.to_float(attention_mask[:, 1:])
    lmask = backend.to_float(loss_mask[:, 1:])
    mask = attn_prev * attn_tgt * lmask
    teacher_ids = backend.slice_time(teacher_topk_ids, 0, seq_len - 1)
    teacher_logp = backend.slice_time(teacher_topk_logprobs, 0, seq_len - 1)

    n_pos = batch_size * (seq_len - 1)
    logits_2d = backend.reshape(pred_logits, (n_pos, vocab))
    targets_flat = backend.reshape(targets, (n_pos,))
    mask_flat = backend.reshape(mask, (n_pos,))
    tids_flat = backend.reshape(teacher_ids, (n_pos, top_k))
    tlogp_flat = backend.reshape(teacher_logp, (n_pos, top_k))

    token_count_float = float(backend.item(backend.sum(mask_flat)))
    denom = float(max(token_count_float, 1.0))

    # Numerically stable student log-softmax / softmax.
    logits_max = backend.max(logits_2d, axis=-1, keepdims=True)
    shifted = logits_2d - logits_max
    exp_shifted = backend.exp(shifted)
    sum_exp = backend.sum(exp_shifted, axis=-1, keepdims=True)
    log_probs = shifted - backend.log(sum_exp)
    probs = exp_shifted / sum_exp

    arange_v = backend.arange(vocab, dtype="int64")[None, :]

    # Target token log-probability and one-hot vector.
    onehot_target = backend.mask_float(arange_v == targets_flat[:, None])
    target_logp = backend.sum(log_probs * onehot_target, axis=-1)
    ce_positions = -target_logp

    # Teacher top-k validity and renormalized distribution over valid top-k.
    valid_id = backend.mask_float(tids_flat >= 0)
    valid_logp = backend.mask_float(tlogp_flat > -1e30)
    valid = valid_id * valid_logp
    has_teacher = backend.mask_float(backend.sum(valid, axis=-1) > 0.0)
    safe_tlogp = backend.where(valid > 0.5, tlogp_flat, -1e9)
    tmax = backend.max(safe_tlogp, axis=-1, keepdims=True)
    texp = backend.exp(safe_tlogp - tmax) * valid
    tsum = backend.sum(texp, axis=-1, keepdims=True)
    tprob = texp / (tsum + 1e-12)
    tlog_renorm = backend.log(tprob + 1e-12)

    teacher_kl = backend.sum(probs * 0.0, axis=-1)  # zeros shaped [N]
    teacher_dense = backend.zeros((n_pos, vocab), dtype="float32")
    for k in range(top_k):
        id_k = tids_flat[:, k]
        eq = backend.mask_float(arange_v == id_k[:, None])
        student_log_q_k = backend.sum(log_probs * eq, axis=-1)
        p_k = tprob[:, k]
        valid_k = valid[:, k]
        kl_k = p_k * (tlog_renorm[:, k] - student_log_q_k) * valid_k
        teacher_kl = teacher_kl + kl_k
        teacher_dense = teacher_dense + eq * (p_k * valid_k)[:, None]
    kl_positions = teacher_kl * has_teacher

    ce_loss = backend.sum(ce_positions * mask_flat) / denom
    kl_loss = backend.sum(kl_positions * mask_flat) / denom
    total_loss = ce_loss + float(kl_weight) * kl_loss

    # Analytic gradient wrt pred_logits:
    #   dCE/dz = q - onehot(target)
    #   dKL/dz = q - sum_k p_k onehot(t_k)   (when teacher present)
    scale = mask_flat / denom
    coeff = 1.0 + float(kl_weight) * has_teacher
    dlogits_2d = (
        probs * (coeff * scale)[:, None]
        - onehot_target * scale[:, None]
        - teacher_dense * (float(kl_weight) * scale * has_teacher)[:, None]
    )
    dlogits = backend.reshape(dlogits_2d, (batch_size, seq_len - 1, vocab))

    return {
        "loss": total_loss,
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "dlogits": dlogits,
        "tokens": int(round(token_count_float)),
        "mask": mask,
    }


def shifted_masked_ce_and_kl(
    logits: np.ndarray,
    input_ids: np.ndarray,
    loss_mask: np.ndarray,
    teacher_topk_ids: np.ndarray,
    teacher_topk_logprobs: np.ndarray,
    *,
    attention_mask: Optional[np.ndarray] = None,
    kl_weight: float = 0.5,
    return_grad: bool = False,
) -> Dict[str, Any]:
    """Pure-NumPy public helper for the shifted masked CE + teacher KL contract."""
    logits_arr = np.asarray(logits, dtype=np.float32)
    input_ids_arr = np.asarray(input_ids, dtype=np.int64)
    loss_mask_arr = np.asarray(loss_mask, dtype=np.float32)
    if attention_mask is None:
        attention_mask_arr = np.ones_like(loss_mask_arr, dtype=np.float32)
    else:
        attention_mask_arr = np.asarray(attention_mask, dtype=np.float32)
    teacher_ids_arr = np.asarray(teacher_topk_ids, dtype=np.int64)
    teacher_logp_arr = np.asarray(teacher_topk_logprobs, dtype=np.float32)
    if logits_arr.ndim == 2:  # convenience: unbatched [T, V]
        logits_arr = logits_arr[None, ...]
        input_ids_arr = input_ids_arr[None, ...]
        loss_mask_arr = loss_mask_arr[None, ...]
        attention_mask_arr = attention_mask_arr[None, ...]
        teacher_ids_arr = teacher_ids_arr[None, ...]
        teacher_logp_arr = teacher_logp_arr[None, ...]

    backend = NumpyBackend()
    out = compute_shifted_loss_backend(
        backend,
        backend.from_numpy(logits_arr, "float32"),
        backend.from_numpy(input_ids_arr, "int64"),
        backend.from_numpy(attention_mask_arr, "float32"),
        backend.from_numpy(loss_mask_arr, "float32"),
        backend.from_numpy(teacher_ids_arr, "int64"),
        backend.from_numpy(teacher_logp_arr, "float32"),
        kl_weight=kl_weight,
    )
    result: Dict[str, Any] = {
        "loss": float(backend.item(out["loss"])),
        "ce_loss": float(backend.item(out["ce_loss"])),
        "kl_loss": float(backend.item(out["kl_loss"])),
        "teacher_kl": float(backend.item(out["kl_loss"])),
        "tokens": int(out["tokens"]),
    }
    if return_grad:
        result["dlogits"] = backend.to_numpy(out["dlogits"])
    return result


compute_distillation_loss = shifted_masked_ce_and_kl


# ---------------------------------------------------------------------------
# LoRA freeze audit
# ---------------------------------------------------------------------------


def _is_lora_parameter_name(name: str) -> bool:
    if "lora" in name.lower():
        return True
    if name in TRAINABLE_PARAM_NAMES:
        return True
    parts = re.split(r"[.\-_/]", name)
    return any(part in {"A1", "B1", "A2", "B2", "lora_A", "lora_B"} for part in parts)


_HYBRID_LORA_NAME_RE = re.compile(
    r"^blk\.(\d+)\.(?:attn\.(?:q|k|v|o)|moe\.(?:router|shared\.(?:gate|up|down)))\.lora_[AB]$"
)


def _load_qwen4_hybrid_model_class() -> Optional[Any]:
    """Import Qwen4HybridModel lazily; return None only if import fails."""
    try:
        from qwen4_diffusion.model.qwen4_hybrid import Qwen4HybridModel  # type: ignore

        return Qwen4HybridModel
    except Exception:
        return None


def _build_qwen4_hybrid_config(config: "TrainConfig") -> Any:
    try:
        from qwen4_diffusion import Qwen4Config  # type: ignore

        model_config = Qwen4Config.tiny()
        if int(getattr(model_config, "vocab_size", 0)) != int(config.vocab_size):
            import dataclasses

            model_config = dataclasses.replace(model_config, vocab_size=int(config.vocab_size))
        return model_config
    except Exception:
        return None


def _audit_qwen4_hybrid_model(model: Any) -> Dict[str, Any]:
    names = [str(n) for n in list(getattr(model, "trainable_names", []) or [])]
    try:
        state_np = model.trainable_state_numpy()
    except Exception:
        state_np = {}
    state_names = [str(n) for n in state_np.keys()]
    scalar_count = sum(int(np.asarray(v).size) for v in state_np.values())
    try:
        validation = dict(model.validate_trainable_names()) if hasattr(model, "validate_trainable_names") else {}
    except Exception as exc:
        validation = {"valid": False, "error": str(exc)}

    invalid_names = [n for n in names if not _HYBRID_LORA_NAME_RE.match(n)]
    forbidden_builtin = sorted(
        {
            n
            for n in names
            if n in {"A1", "A2", "B1", "B2", "W1", "W2", "embed", "pos"}
            or n in TRAINABLE_PARAM_NAMES
            or n in FROZEN_PARAM_NAMES
        }
    )
    all_blk_prefixed = all(n.startswith("blk.") for n in names)
    violations: List[str] = []
    if not validation.get("valid", False):
        violations.append("model.validate_trainable_names() did not validate")
    if invalid_names:
        violations.append("trainable names do not match allowed blk.* LoRA pattern")
    if forbidden_builtin:
        violations.append("built-in/reference parameter names present in hybrid trainable set")
    if set(names) != set(state_names):
        violations.append("trainable_names and trainable_state_numpy keys differ")
    if not all_blk_prefixed:
        violations.append("non-blk trainable name present")

    torch_param_check: Dict[str, Any] = {"applicable": False}
    if str(getattr(model, "backend", "")) == "torch":
        try:
            import torch  # type: ignore

            params = model.trainable_parameters()
            all_params = all(
                isinstance(param, torch.nn.Parameter) and bool(param.requires_grad)
                for param in params.values()
            )
            torch_param_check = {
                "applicable": True,
                "all_trainable_are_parameters": bool(all_params),
                "trainable_tensor_count": len(params),
            }
            if not all_params:
                violations.append("not all hybrid torch trainables are requires_grad nn.Parameters")
        except Exception as exc:
            torch_param_check = {"applicable": True, "error": str(exc)}
            violations.append("torch parameter audit failed")

    ok = bool(
        validation.get("valid", False)
        and not invalid_names
        and not forbidden_builtin
        and set(names) == set(state_names)
        and names
        and all_blk_prefixed
        and not violations
    )
    return {
        "ok": ok,
        "lora_only_trainable": ok,
        "model_kind": "qwen4_hybrid",
        "trainable_names": sorted(names),
        "trainable_count": len(names),
        "trainable_tensor_count": len(names),
        "trainable_scalar_count": int(scalar_count),
        "frozen_names": [],
        "forbidden_names": forbidden_builtin,
        "invalid_names": invalid_names,
        "all_blk_prefixed": bool(all_blk_prefixed),
        "matches_regex": bool(not invalid_names),
        "exact_match": bool(validation.get("exact_match", False)),
        "matches_expected": bool(validation.get("valid", False)),
        "validation": validation,
        "torch_parameter_check": torch_param_check,
        "violations": violations,
    }


def audit_lora_freeze(
    model_or_params: Any,
    *,
    trainable_names: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Audit that only LoRA A/B adapters are trainable and base weights frozen."""
    if (
        hasattr(model_or_params, "trainable_names")
        and hasattr(model_or_params, "trainable_state_numpy")
        and hasattr(model_or_params, "validate_trainable_names")
    ):
        return _audit_qwen4_hybrid_model(model_or_params)
    requires_grad: Dict[str, bool] = {}
    params: Mapping[str, Any]

    if hasattr(model_or_params, "named_parameters") and callable(getattr(model_or_params, "named_parameters")):
        named = list(model_or_params.named_parameters())
        params = {str(name): tensor for name, tensor in named}
        for name, tensor in named:
            requires_grad[str(name)] = bool(getattr(tensor, "requires_grad", False))
    elif hasattr(model_or_params, "params"):
        params = model_or_params.params
        explicit_trainable = getattr(model_or_params, "trainable_names", None)
        trainable_set_model = set(explicit_trainable) if explicit_trainable is not None else set(TRAINABLE_PARAM_NAMES)
        for name in params:
            if hasattr(model_or_params, "requires_grad") and isinstance(model_or_params.requires_grad, Mapping):
                requires_grad[str(name)] = bool(model_or_params.requires_grad.get(name, name in trainable_set_model))
            else:
                requires_grad[str(name)] = name in trainable_set_model
    elif isinstance(model_or_params, Mapping):
        params = model_or_params
        if trainable_names is not None:
            trainable_set = set(trainable_names)
        else:
            trainable_set = {str(name) for name in params if _is_lora_parameter_name(str(name))}
        for name in params:
            requires_grad[str(name)] = str(name) in trainable_set
    else:
        raise TypeError("audit_lora_freeze expects a model, parameter mapping, or torch module")

    all_names = [str(name) for name in params.keys()]
    if trainable_names is not None:
        trainable_set = {str(name) for name in trainable_names}
    else:
        trainable_set = {name for name in all_names if requires_grad.get(name, False)}

    violations: List[str] = []
    for name in sorted(trainable_set):
        if name not in all_names:
            violations.append(f"trainable name {name!r} missing from parameters")
        elif not _is_lora_parameter_name(name):
            violations.append(f"non-LoRA parameter {name!r} is trainable")
        elif not requires_grad.get(name, False):
            violations.append(f"LoRA parameter {name!r} is not marked trainable")
    for name in sorted(all_names):
        is_trainable = requires_grad.get(name, False) or name in trainable_set
        if not is_trainable and _is_lora_parameter_name(name):
            violations.append(f"LoRA parameter {name!r} is frozen")
        if is_trainable and name not in trainable_set:
            violations.append(f"parameter {name!r} trainable but not in trainable_names")

    trainable_list = sorted(name for name in all_names if requires_grad.get(name, False) or name in trainable_set)
    frozen_list = sorted(name for name in all_names if name not in set(trainable_list))
    lora_only_trainable = bool(trainable_list) and all(
        _is_lora_parameter_name(name) for name in trainable_list
    ) and not any(_is_lora_parameter_name(name) for name in frozen_list)

    return {
        "ok": len(violations) == 0 and lora_only_trainable,
        "lora_only_trainable": bool(lora_only_trainable),
        "trainable_names": trainable_list,
        "frozen_names": frozen_list,
        "trainable_count": len(trainable_list),
        "frozen_count": len(frozen_list),
        "violations": violations,
        "requires_grad": {name: bool(requires_grad.get(name, False)) for name in sorted(all_names)},
    }


verify_lora_freeze = audit_lora_freeze


# ---------------------------------------------------------------------------
# Adam optimizer
# ---------------------------------------------------------------------------


class AdamOptimizer:
    def __init__(self, backend: Any, params: Mapping[str, Any], trainable_names: Sequence[str]) -> None:
        self.backend = backend
        self.trainable_names = tuple(str(n) for n in trainable_names)
        self.m: Dict[str, Any] = {}
        self.v: Dict[str, Any] = {}
        self.t = 0
        for name in self.trainable_names:
            shape = tuple(int(s) for s in params[name].shape)
            self.m[name] = backend.zeros(shape, dtype="float32")
            self.v[name] = backend.zeros(shape, dtype="float32")

    def step(
        self,
        params: Mapping[str, Any],
        grads: Mapping[str, Any],
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float = 0.0,
    ) -> Dict[str, Any]:
        self.t += 1
        t = self.t
        backend = self.backend
        new_params: Dict[str, Any] = dict(params)
        bias_correction1 = 1.0 - float(beta1) ** t
        bias_correction2 = 1.0 - float(beta2) ** t
        for name in self.trainable_names:
            if name not in grads:
                raise KeyError(f"missing gradient for trainable parameter {name!r}")
            grad = grads[name]
            if weight_decay:
                grad = grad + float(weight_decay) * params[name]
            new_m = float(beta1) * self.m[name] + (1.0 - float(beta1)) * grad
            new_v = float(beta2) * self.v[name] + (1.0 - float(beta2)) * (grad * grad)
            m_hat = new_m / bias_correction1
            v_hat = new_v / bias_correction2
            update = float(lr) * m_hat / (backend.sqrt(v_hat) + float(eps))
            new_params[name] = params[name] - update
            self.m[name] = new_m
            self.v[name] = new_v
        return new_params

    def state_dict_numpy(self) -> Dict[str, np.ndarray]:
        state: Dict[str, np.ndarray] = {"adam_t": np.asarray([self.t], dtype=np.int64)}
        for name in self.trainable_names:
            state[f"adam_m_{name}"] = self.backend.to_numpy(self.m[name])
            state[f"adam_v_{name}"] = self.backend.to_numpy(self.v[name])
        return state


# ---------------------------------------------------------------------------
# RAM watchdog
# ---------------------------------------------------------------------------


class RAMLimitExceeded(RuntimeError):
    pass


def get_rss_bytes() -> int:
    """Return process resident/max RSS in bytes using available OS APIs."""
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as fh:
                fields = fh.read().split()
            resident_pages = int(fields[1])
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            return resident_pages * page_size
        except Exception:
            pass
    try:
        import resource

        usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return usage
        return usage * 1024
    except Exception:
        return 0


def get_total_memory_bytes() -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL
            )
            return int(out.strip())
        except Exception:
            pass
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        return pages * page_size
    except Exception:
        return 0


class RAMWatchdog:
    """Watches process RSS and raises before memory limits are exceeded."""

    def __init__(
        self,
        limit_mb: Optional[float] = None,
        *,
        fraction: float = 0.9,
        min_free_mb: float = 128.0,
        total_memory_bytes: Optional[int] = None,
    ) -> None:
        total = int(total_memory_bytes) if total_memory_bytes is not None else get_total_memory_bytes()
        self.total_bytes = max(0, int(total))
        if limit_mb is not None:
            self.limit_bytes: Optional[int] = int(float(limit_mb) * 1024 * 1024)
        elif self.total_bytes > 0:
            self.limit_bytes = int(self.total_bytes * float(fraction))
        else:
            self.limit_bytes = None
        self.min_free_bytes = int(float(min_free_mb) * 1024 * 1024) if min_free_mb else 0
        self.peak_bytes = 0
        self.checks = 0

    def current_rss_bytes(self) -> int:
        rss = int(get_rss_bytes())
        if rss > self.peak_bytes:
            self.peak_bytes = rss
        return rss

    def status(self, step: Optional[int] = None) -> Dict[str, Any]:
        rss = self.current_rss_bytes()
        total = self.total_bytes or get_total_memory_bytes()
        limit = self.limit_bytes
        free = max(total - rss, 0) if total > 0 else None
        over_limit = limit is not None and rss > limit
        low_free = bool(total > 0 and self.min_free_bytes > 0 and free is not None and free < self.min_free_bytes)
        ok = (not over_limit) and (not low_free)
        status: Dict[str, Any] = {
            "ok": bool(ok),
            "rss_bytes": rss,
            "rss_mb": round(rss / (1024.0 * 1024.0), 3),
            "peak_mb": round(self.peak_bytes / (1024.0 * 1024.0), 3),
            "total_mb": round(total / (1024.0 * 1024.0), 3) if total else None,
            "limit_mb": round(limit / (1024.0 * 1024.0), 3) if limit is not None else None,
            "free_mb": round(free / (1024.0 * 1024.0), 3) if free is not None else None,
            "over_limit": bool(over_limit),
            "low_free_memory": bool(low_free),
            "checks": self.checks,
        }
        if step is not None:
            status["step"] = int(step)
        return status

    def check(self, step: Optional[int] = None) -> Dict[str, Any]:
        self.checks += 1
        status = self.status(step)
        if not status["ok"]:
            raise RAMLimitExceeded(
                f"RAM watchdog triggered at step {step}: rss={status['rss_mb']}MB "
                f"limit={status['limit_mb']}MB free={status['free_mb']}MB"
            )
        return status


# ---------------------------------------------------------------------------
# GitHub repository_dispatch (offline payload builder + HTTP sender)
# ---------------------------------------------------------------------------


def resolve_github_token(token: Optional[str] = None) -> Optional[str]:
    if token:
        return str(token)
    for env_name in ("GITHUB_PAT", "QWEN4_DISPATCH_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(env_name)
        if value:
            return value
    return None


def build_repository_dispatch_payload(
    event_type: str = "qwen4_adapter_ready",
    client_payload: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if not event_type or not isinstance(event_type, str):
        raise ValueError("event_type must be a non-empty string")
    if client_payload is not None and not isinstance(client_payload, Mapping):
        raise ValueError("client_payload must be a mapping")
    return {
        "event_type": str(event_type),
        "client_payload": dict(client_payload or {}),
    }


build_dispatch_payload = build_repository_dispatch_payload


def default_adapter_dispatch_payload() -> Dict[str, Any]:
    """Default adapter metadata fields from the qwen4_adapter_ready contract."""
    return {
        "adapter_repo": os.environ.get("QWEN4_ADAPTER_REPO", "lwar780/qwen4dro-adapter"),
        "adapter_revision": os.environ.get("QWEN4_ADAPTER_REVISION", "main"),
        "base_model": os.environ.get("QWEN4_BASE_MODEL", "Qwen/Qwen4-Image"),
        "version": os.environ.get("QWEN4_VERSION", "v0.1.0"),
        "quant": os.environ.get("QWEN4_QUANT", "int4"),
        "benchmark_steps": os.environ.get("QWEN4_BENCHMARK_STEPS", "4"),
    }


def _validate_repo_name(repo: str) -> str:
    repo = str(repo).strip()
    if repo.count("/") != 1 or any(not part for part in repo.split("/")):
        raise ValueError(f"Invalid GitHub repository {repo!r}; expected 'owner/name'")
    return repo


def _dispatch_url(repo: str, api_url: str = "https://api.github.com") -> str:
    return f"{api_url.rstrip('/')}/repos/{_validate_repo_name(repo)}/dispatches"


def build_repository_dispatch_request(
    repo: str,
    payload: Mapping[str, Any],
    *,
    token: Optional[str] = None,
    api_url: str = "https://api.github.com",
    dry_run: bool = False,
) -> Dict[str, Any]:
    token_value = resolve_github_token(token)
    headers: Dict[str, str] = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "qwen4_diffusion-trainer",
    }
    if dry_run:
        if token_value:
            headers["Authorization"] = "Bearer ***"
    elif token_value:
        headers["Authorization"] = f"Bearer {token_value}"
    return {
        "url": _dispatch_url(repo, api_url),
        "method": "POST",
        "headers": headers,
        "json": dict(payload),
    }


def send_repository_dispatch(
    repo: str,
    event_type: str = "qwen4_adapter_ready",
    client_payload: Optional[Mapping[str, Any]] = None,
    *,
    payload: Optional[Mapping[str, Any]] = None,
    token: Optional[str] = None,
    dry_run: bool = False,
    timeout: float = 30.0,
    api_url: str = "https://api.github.com",
) -> Dict[str, Any]:
    """Build/send a GitHub ``repository_dispatch`` event.

    In ``dry_run`` mode the payload and HTTP request are built completely
    offline; no token is required, no network call is made, and any token is
    masked in the returned headers.
    """
    if payload is None:
        payload = build_repository_dispatch_payload(event_type, client_payload)
    else:
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be a mapping")
        payload = dict(payload)
        if "event_type" not in payload:
            payload = build_repository_dispatch_payload(event_type, payload)

    request_info = build_repository_dispatch_request(
        repo, payload, token=token, api_url=api_url, dry_run=bool(dry_run)
    )
    result: Dict[str, Any] = {
        "sent": False,
        "dry_run": bool(dry_run),
        "network": False,
        "status": None,
        "repository": str(repo),
        "event_type": payload.get("event_type"),
        "url": request_info["url"],
        "method": request_info["method"],
        "headers": request_info["headers"],
        "payload": payload,
    }
    if dry_run:
        result["message"] = "dry-run: repository_dispatch payload built offline, no HTTP request sent"
        return result

    token_value = resolve_github_token(token)
    if not token_value:
        result["error"] = "GITHUB_PAT/GH_TOKEN is required to send repository_dispatch"
        return result

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        request_info["url"],
        data=data,
        headers=request_info["headers"],
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            status = int(getattr(response, "status", response.getcode()))
            body = response.read().decode("utf-8", errors="replace")
        result["status"] = status
        result["network"] = True
        result["sent"] = status in (200, 201, 204)
        if body.strip():
            result["response"] = body[:500]
    except urllib.error.HTTPError as exc:
        result["status"] = int(exc.code)
        result["network"] = True
        result["error"] = f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        result["network"] = True
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


dispatch_repository = send_repository_dispatch
send_github_dispatch = send_repository_dispatch
repository_dispatch = send_repository_dispatch


# ---------------------------------------------------------------------------
# Checkpoint helpers / periodic HF upload
# ---------------------------------------------------------------------------


def checkpoint_filename(step: int) -> str:
    return f"checkpoint_step_{int(step):06d}.safetensors"


def find_latest_checkpoint(checkpoint_dir: Union[str, os.PathLike]) -> Optional[Path]:
    directory = Path(checkpoint_dir)
    if not directory.is_dir():
        return None
    candidates = sorted(directory.glob("checkpoint_step_*.safetensors"))
    if not candidates:
        return None

    def _step_of(path: Path) -> Tuple[int, str]:
        match = re.search(r"checkpoint_step_(\d+)\.safetensors$", path.name)
        return (int(match.group(1)) if match else -1, path.name)

    return max(candidates, key=_step_of)


def maybe_upload_checkpoint(
    checkpoint_path: Union[str, os.PathLike],
    config: TrainConfig,
    step: int,
    *,
    dry_run: Optional[bool] = None,
    api: Any = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Periodically upload a training checkpoint to HF Hub (upload + optional delete)."""
    dry = bool(config.dry_run) if dry_run is None else bool(dry_run)
    repo = config.hf_upload_repo
    interval = max(1, int(config.hf_upload_every))
    enabled = bool(repo) and (int(step) % interval == 0)
    base: Dict[str, Any] = {
        "enabled": bool(repo),
        "attempted": False,
        "uploaded": False,
        "deleted_local": False,
        "dry_run": dry,
        "network": False,
        "step": int(step),
        "repo_id": repo,
        "interval": interval,
        "checkpoint": str(checkpoint_path),
    }
    if not enabled:
        base["message"] = (
            "hf_upload_repo not configured"
            if not repo
            else f"step {step} is not a multiple of upload interval {interval}"
        )
        return base
    remote_path = f"checkpoints/{Path(checkpoint_path).name}"
    token_value = token if token is not None else config.hf_token
    upload_result = dd.upload_shard_and_delete(
        checkpoint_path,
        str(repo),
        remote_path,
        token=token_value,
        private=bool(config.hf_private),
        repo_type=config.hf_repo_type,
        delete_local=bool(config.hf_delete_uploaded),
        dry_run=dry,
        api=api,
        prefix="checkpoints",
    )
    merged = dict(base)
    merged.update(upload_result)
    merged["enabled"] = True
    merged["attempted"] = True
    merged["interval"] = interval
    merged["step"] = int(step)
    merged["checkpoint"] = str(checkpoint_path)
    return merged


# ---------------------------------------------------------------------------
# Dataset loading / collation
# ---------------------------------------------------------------------------


def extract_examples_from_tensors(tensors: Mapping[str, np.ndarray]) -> List[Dict[str, np.ndarray]]:
    """Split a shard's 1D or 2D tensors into per-example crops."""
    input_ids = np.asarray(tensors["input_ids"])
    attention_mask = np.asarray(tensors["attention_mask"])
    loss_mask = np.asarray(tensors["loss_mask"])
    teacher_ids = np.asarray(tensors["teacher_topk_ids"])
    teacher_logp = np.asarray(tensors["teacher_topk_logprobs"])

    examples: List[Dict[str, np.ndarray]] = []
    if input_ids.ndim == 1:
        examples.append(
            {
                "input_ids": input_ids.astype(np.int64, copy=False),
                "attention_mask": attention_mask.astype(np.int64, copy=False),
                "loss_mask": loss_mask.astype(np.int64, copy=False),
                "teacher_topk_ids": teacher_ids.astype(np.int64, copy=False),
                "teacher_topk_logprobs": teacher_logp.astype(np.float32, copy=False),
            }
        )
    elif input_ids.ndim == 2:
        for row in range(input_ids.shape[0]):
            examples.append(
                {
                    "input_ids": input_ids[row].astype(np.int64, copy=False),
                    "attention_mask": attention_mask[row].astype(np.int64, copy=False),
                    "loss_mask": loss_mask[row].astype(np.int64, copy=False),
                    "teacher_topk_ids": teacher_ids[row].astype(np.int64, copy=False),
                    "teacher_topk_logprobs": teacher_logp[row].astype(np.float32, copy=False),
                }
            )
    else:
        raise ValueError(f"unsupported shard input_ids shape {input_ids.shape}")
    return examples


def collate_examples(
    examples: Sequence[Mapping[str, np.ndarray]],
    *,
    seq_len: int,
    pad_token_id: int = 0,
) -> Dict[str, np.ndarray]:
    if not examples:
        raise ValueError("cannot collate an empty batch")
    lengths = [len(ex["input_ids"]) for ex in examples]
    max_len = max(lengths)
    target_len = min(max_len, int(seq_len))
    if target_len < 2:
        raise ValueError("collated sequence length must be at least 2")
    top_k = int(np.asarray(examples[0]["teacher_topk_ids"]).shape[-1])
    for ex in examples:
        if int(np.asarray(ex["teacher_topk_ids"]).shape[-1]) != top_k:
            raise ValueError("all examples in a batch must share the same top_k")

    batch_size = len(examples)
    input_ids = np.full((batch_size, target_len), int(pad_token_id), dtype=np.int64)
    attention_mask = np.zeros((batch_size, target_len), dtype=np.int64)
    loss_mask = np.zeros((batch_size, target_len), dtype=np.int64)
    teacher_ids = np.full((batch_size, target_len, top_k), -1, dtype=np.int64)
    teacher_logp = np.full(
        (batch_size, target_len, top_k), -math.inf, dtype=np.float32
    )
    for i, ex in enumerate(examples):
        length = min(int(len(ex["input_ids"])), target_len)
        input_ids[i, :length] = np.asarray(ex["input_ids"][:length], dtype=np.int64)
        attention_mask[i, :length] = np.asarray(ex["attention_mask"][:length], dtype=np.int64)
        loss_mask[i, :length] = np.asarray(ex["loss_mask"][:length], dtype=np.int64)
        teacher_ids[i, :length] = np.asarray(ex["teacher_topk_ids"][:length], dtype=np.int64)
        teacher_logp[i, :length] = np.asarray(
            ex["teacher_topk_logprobs"][:length], dtype=np.float32
        )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "teacher_topk_ids": teacher_ids,
        "teacher_topk_logprobs": teacher_logp,
    }


def stream_hub_examples(
    repo_id: str,
    *,
    prefix: str = "shards",
    token: Optional[str] = None,
    repo_type: str = "dataset",
    cache_dir: Optional[Union[str, os.PathLike]] = None,
    delete_after_yield: bool = False,
    dry_run: bool = False,
) -> Iterator[Dict[str, np.ndarray]]:
    """Stream examples from HF Hub shards without materializing the dataset."""
    for _remote_name, local_path in dd.stream_hub_shards(
        repo_id,
        prefix=prefix,
        token=token,
        repo_type=repo_type,
        cache_dir=cache_dir,
        delete_after_yield=delete_after_yield,
        dry_run=dry_run,
    ):
        tensors = dd.load_shard(local_path)
        for example in extract_examples_from_tensors(tensors):
            yield example


class ShardDataset:
    def __init__(self, examples: Sequence[Mapping[str, np.ndarray]], seq_len: int) -> None:
        if not examples:
            raise ValueError("dataset has no examples")
        self.examples: List[Dict[str, np.ndarray]] = [dict(ex) for ex in examples]
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return len(self.examples)

    @classmethod
    def from_directory(
        cls,
        directory: Union[str, os.PathLike],
        *,
        seq_len: int,
        pattern: str = "*.safetensors",
    ) -> "ShardDataset":
        examples: List[Dict[str, np.ndarray]] = []
        for path in dd.stream_local_shards(directory, pattern=pattern):
            tensors = dd.load_shard(path)
            examples.extend(extract_examples_from_tensors(tensors))
        if not examples:
            raise ValueError(f"no valid shards found in {directory}")
        return cls(examples, seq_len=seq_len)

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        seq_len: int,
        prefix: str = "shards",
        token: Optional[str] = None,
        repo_type: str = "dataset",
        dry_run: bool = False,
    ) -> "ShardDataset":
        examples = list(
            stream_hub_examples(
                repo_id,
                prefix=prefix,
                token=token,
                repo_type=repo_type,
                dry_run=dry_run,
            )
        )
        if not examples:
            raise ValueError(f"no valid shards streamed from HF repo {repo_id}")
        return cls(examples, seq_len=seq_len)

    @classmethod
    def synthetic(
        cls,
        *,
        num_shards: int,
        seq_len: int,
        vocab_size: int,
        top_k: int,
        seed: int = 0,
        context_len: Optional[int] = None,
        seq_len_field: Optional[int] = None,
    ) -> "ShardDataset":
        examples: List[Dict[str, np.ndarray]] = []
        for i in range(int(num_shards)):
            tensors = dd.make_synthetic_shard(
                seed=int(seed) + i,
                seq_len=int(seq_len),
                top_k=int(top_k),
                vocab_size=int(vocab_size),
                context_len=context_len,
            )
            examples.extend(extract_examples_from_tensors(tensors))
        return cls(examples, seq_len=seq_len_field or seq_len)

    def get_batch(self, step_index: int, batch_size: int) -> Dict[str, np.ndarray]:
        n = len(self.examples)
        start = int(step_index) * int(batch_size)
        indices = [(start + i) % n for i in range(int(batch_size))]
        return collate_examples([self.examples[i] for i in indices], seq_len=self.seq_len)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def _params_allclose(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], atol: float = 1e-6, rtol: float = 1e-5) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    for name in a:
        arr_a = np.asarray(a[name], dtype=np.float64)
        arr_b = np.asarray(b[name], dtype=np.float64)
        if arr_a.shape != arr_b.shape:
            return False
        if not np.allclose(arr_a, arr_b, atol=atol, rtol=rtol):
            return False
    return True


class Trainer:
    def __init__(
        self,
        config: TrainConfig,
        *,
        backend: Any = None,
        backend_name: Optional[str] = None,
    ) -> None:
        self.config = config
        self.backend_requested = config.backend
        self.backend_name = backend_name or (
            backend.name if backend is not None else select_backend(config.backend)
        )
        self.backend = backend or create_backend(self.backend_name)
        self.model_kind = "builtin_reference_tiny_lm"
        self.optimizer: Any = None
        self._torch_optimizer: Any = None
        self._torch_param_names: List[str] = []
        self._torch_module: Any = None
        self._mlx_module: Any = None
        self._mlx_m: Dict[str, Any] = {}
        self._mlx_v: Dict[str, Any] = {}
        self._mlx_opt_step = 0
        self._numpy_opt_step = 0
        self.step = 0
        self.history: List[Dict[str, Any]] = []

        hybrid_cls = _load_qwen4_hybrid_model_class()
        if hybrid_cls is not None:
            self.model_kind = "qwen4_hybrid"
            model_config = _build_qwen4_hybrid_config(config)
            try:
                self.model = hybrid_cls(
                    model_config,
                    backend=self.backend_name,
                    seed=int(config.seed),
                )
            except Exception as exc:
                raise RuntimeError(f"failed to instantiate Qwen4HybridModel: {exc}") from exc
            self._setup_hybrid_optimizer()
            self.lora_audit = audit_lora_freeze(self.model)
        else:
            self.model = TinyLoRAModel(config, self.backend)
            self.optimizer = AdamOptimizer(
                self.backend, self.model.params, self.model.trainable_names
            )
            self.lora_audit = audit_lora_freeze(self.model)

        self.ram_watchdog = RAMWatchdog(
            limit_mb=config.ram_limit_mb,
            fraction=config.ram_fraction,
            min_free_mb=config.ram_min_free_mb,
        )
        if not self.lora_audit["ok"]:
            raise RuntimeError(f"LoRA freeze audit failed: {self.lora_audit['violations']}")

    # -- backend/model bootstrap -------------------------------------------

    def _setup_hybrid_optimizer(self) -> None:
        names = list(self.model.trainable_names)
        if self.backend_name == "torch":
            import torch  # type: ignore

            self._torch_module = torch
            params = self.model.trainable_parameters()
            self._torch_param_names = list(params.keys())
            self._torch_optimizer = torch.optim.AdamW(
                [params[name] for name in self._torch_param_names],
                lr=float(self.config.lr),
                betas=(float(self.config.beta1), float(self.config.beta2)),
                eps=float(self.config.eps),
                weight_decay=float(self.config.weight_decay),
            )
        elif self.backend_name == "mlx":
            import mlx.core as mx  # type: ignore

            self._mlx_module = mx
            state = self.model.get_trainable_state()
            self._mlx_m = {name: mx.zeros_like(state[name]) for name in names}
            self._mlx_v = {name: mx.zeros_like(state[name]) for name in names}
            self._mlx_opt_step = 0
        else:
            self._numpy_opt_step = 0

    def model_state_numpy(self) -> Dict[str, np.ndarray]:
        if self.model_kind == "qwen4_hybrid":
            return {
                str(name): np.asarray(value)
                for name, value in self.model.trainable_state_numpy().items()
            }
        return self.model.state_dict_numpy()

    trainable_state_numpy = model_state_numpy

    def load_model_state_numpy(self, state: Mapping[str, np.ndarray]) -> None:
        if self.model_kind == "qwen4_hybrid":
            self.model.load_trainable_state_numpy(
                {str(name): np.asarray(value) for name, value in state.items()}
            )
        else:
            self.model.load_state_dict_numpy(state)

    # -- batching -----------------------------------------------------------

    def next_batch(self, dataset: ShardDataset) -> Dict[str, np.ndarray]:
        return dataset.get_batch(self.step, batch_size=self.config.batch_size)

    @staticmethod
    def _prepare_hybrid_loss_inputs(
        batch: Mapping[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        input_ids = np.asarray(batch["input_ids"], dtype=np.int64)
        attention_mask = np.asarray(batch["attention_mask"], dtype=np.float32)
        loss_mask = np.asarray(batch["loss_mask"], dtype=np.float32)
        effective_mask = loss_mask * attention_mask
        teacher_ids = np.asarray(batch["teacher_topk_ids"], dtype=np.int64)
        teacher_logprobs = np.asarray(batch["teacher_topk_logprobs"], dtype=np.float32)
        if effective_mask.ndim == 2 and effective_mask.shape[1] >= 2:
            token_count = int(np.sum(effective_mask[:, 1:] > 0.5))
        else:
            token_count = int(np.sum(effective_mask > 0.5))
        return input_ids, effective_mask, teacher_ids, teacher_logprobs, token_count

    def _scalar_from_backend_value(self, value: Any) -> float:
        if hasattr(value, "detach"):
            return float(value.detach().cpu().item())
        if self.backend_name == "mlx":
            return float(np.array(value).item())
        if hasattr(value, "item"):
            try:
                return float(value.item())
            except Exception:
                pass
        return float(np.asarray(value).item())

    # -- hybrid model steps ------------------------------------------------

    def _hybrid_step_torch(self, batch: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        input_ids, loss_mask, teacher_ids, teacher_logprobs, token_count = (
            self._prepare_hybrid_loss_inputs(batch)
        )
        self._torch_optimizer.zero_grad(set_to_none=True)
        out = self.model.loss(
            input_ids,
            targets=None,
            loss_mask=loss_mask,
            teacher_topk_ids=teacher_ids,
            teacher_topk_logprobs=teacher_logprobs,
            shift=True,
            kl_weight=float(self.config.kl_weight),
        )
        total = out["total"]
        if not hasattr(total, "backward") or not bool(getattr(total, "requires_grad", False)):
            raise RuntimeError("Qwen4HybridModel torch loss does not require grad")
        total.backward()
        self._torch_optimizer.step()
        return {
            "loss": self._scalar_from_backend_value(total),
            "ce_loss": self._scalar_from_backend_value(out["ce"]),
            "kl_loss": self._scalar_from_backend_value(out["kl"]),
            "tokens": token_count,
        }

    def _hybrid_step_mlx(self, batch: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        mx = self._mlx_module
        input_ids, loss_mask, teacher_ids, teacher_logprobs, token_count = (
            self._prepare_hybrid_loss_inputs(batch)
        )
        kl_weight = float(self.config.kl_weight)

        # Pre-update forward for ce/kl metrics (and to confirm finite values).
        pre_out = self.model.loss(
            input_ids,
            targets=None,
            loss_mask=loss_mask,
            teacher_topk_ids=teacher_ids,
            teacher_topk_logprobs=teacher_logprobs,
            shift=True,
            kl_weight=kl_weight,
        )
        pre_ce = pre_out["ce"]
        pre_kl = pre_out["kl"]
        mx.eval(pre_ce, pre_kl)

        state = self.model.get_trainable_state()
        names = list(self.model.trainable_names)

        def loss_fn(state_dict: Dict[str, Any]) -> Any:
            self.model.set_trainable_state(state_dict)
            return self.model.loss(
                input_ids,
                targets=None,
                loss_mask=loss_mask,
                teacher_topk_ids=teacher_ids,
                teacher_topk_logprobs=teacher_logprobs,
                shift=True,
                kl_weight=kl_weight,
            )["total"]

        value, grads = mx.value_and_grad(loss_fn)(state)
        mx.eval(value)

        new_step = int(self._mlx_opt_step) + 1
        beta1 = float(self.config.beta1)
        beta2 = float(self.config.beta2)
        lr = float(self.config.lr)
        eps = float(self.config.eps)
        weight_decay = float(self.config.weight_decay)
        bias_correction1 = 1.0 - beta1 ** new_step
        bias_correction2 = 1.0 - beta2 ** new_step

        new_state: Dict[str, Any] = {}
        for name in names:
            param = state[name]
            grad = grads[name]
            m_new = beta1 * self._mlx_m[name] + (1.0 - beta1) * grad
            v_new = beta2 * self._mlx_v[name] + (1.0 - beta2) * (grad * grad)
            m_hat = m_new / bias_correction1
            v_hat = v_new / bias_correction2
            param_new = param * (1.0 - lr * weight_decay) - lr * m_hat / (
                mx.sqrt(v_hat) + eps
            )
            new_state[name] = param_new
            self._mlx_m[name] = m_new
            self._mlx_v[name] = v_new
        self._mlx_opt_step = new_step
        mx.eval(new_state, self._mlx_m, self._mlx_v)
        self.model.set_trainable_state(new_state)
        return {
            "loss": self._scalar_from_backend_value(value),
            "ce_loss": self._scalar_from_backend_value(pre_ce),
            "kl_loss": self._scalar_from_backend_value(pre_kl),
            "tokens": token_count,
        }

    def _numpy_hybrid_loss_total(
        self,
        state: Mapping[str, np.ndarray],
        input_ids: np.ndarray,
        loss_mask: np.ndarray,
        teacher_ids: np.ndarray,
        teacher_logprobs: np.ndarray,
    ) -> Tuple[float, float, float]:
        self.model.load_trainable_state_numpy(
            {str(name): np.asarray(value, dtype=np.float32) for name, value in state.items()}
        )
        out = self.model.loss(
            input_ids,
            targets=None,
            loss_mask=loss_mask,
            teacher_topk_ids=teacher_ids,
            teacher_topk_logprobs=teacher_logprobs,
            shift=True,
            kl_weight=float(self.config.kl_weight),
        )
        return (
            float(np.asarray(out["total"]).item()),
            float(np.asarray(out["ce"]).item()),
            float(np.asarray(out["kl"]).item()),
        )

    def _hybrid_step_numpy(self, batch: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        # NumPy has no autograd in Qwen4HybridModel: use a bounded, deterministic
        # SPSA/directional finite-difference update with line search.
        input_ids, loss_mask, teacher_ids, teacher_logprobs, token_count = (
            self._prepare_hybrid_loss_inputs(batch)
        )
        state = {
            str(name): np.array(value, dtype=np.float32, copy=True)
            for name, value in self.model.trainable_state_numpy().items()
        }
        names = list(state.keys())
        loss_value, ce_value, kl_value = self._numpy_hybrid_loss_total(
            state, input_ids, loss_mask, teacher_ids, teacher_logprobs
        )
        rng = np.random.default_rng(
            int(self.config.seed) + 7919 * (int(self.step) + 1)
        )
        direction = {
            name: rng.choice(
                np.asarray([-1.0, 1.0], dtype=np.float32), size=state[name].shape
            ).astype(np.float32)
            for name in names
        }
        eps = 1e-2
        plus_state = {
            name: state[name] + eps * direction[name] for name in names
        }
        minus_state = {
            name: state[name] - eps * direction[name] for name in names
        }
        loss_plus, _, _ = self._numpy_hybrid_loss_total(
            plus_state, input_ids, loss_mask, teacher_ids, teacher_logprobs
        )
        loss_minus, _, _ = self._numpy_hybrid_loss_total(
            minus_state, input_ids, loss_mask, teacher_ids, teacher_logprobs
        )
        directional_derivative = (loss_plus - loss_minus) / (2.0 * eps)
        accepted_state: Optional[Dict[str, np.ndarray]] = None
        if math.isfinite(directional_derivative):
            for scale in (1.0, 0.25, 0.05, 0.01, 0.001):
                step_lr = float(self.config.lr) * scale
                candidate = {
                    name: state[name] - step_lr * directional_derivative * direction[name]
                    for name in names
                }
                candidate_loss, _, _ = self._numpy_hybrid_loss_total(
                    candidate, input_ids, loss_mask, teacher_ids, teacher_logprobs
                )
                if math.isfinite(candidate_loss) and candidate_loss < loss_value:
                    accepted_state = candidate
                    break
        if accepted_state is None:
            # Guarantee a finite deterministic update if no line-search step improved.
            step_lr = float(self.config.lr) * 1e-3
            candidate = {
                name: state[name]
                - step_lr
                * (directional_derivative if math.isfinite(directional_derivative) else 0.0)
                * direction[name]
                for name in names
            }
            candidate_loss, _, _ = self._numpy_hybrid_loss_total(
                candidate, input_ids, loss_mask, teacher_ids, teacher_logprobs
            )
            if math.isfinite(candidate_loss):
                accepted_state = candidate
        if accepted_state is not None:
            self.model.load_trainable_state_numpy(accepted_state)
        else:
            self.model.load_trainable_state_numpy(state)
        self._numpy_opt_step = int(self.step) + 1
        return {
            "loss": loss_value,
            "ce_loss": ce_value,
            "kl_loss": kl_value,
            "tokens": token_count,
        }

    # -- fallback reference model step ------------------------------------

    def _fallback_train_step(self, batch: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        backend = self.backend
        input_ids = backend.from_numpy(batch["input_ids"], "int64")
        attention_mask = backend.from_numpy(batch["attention_mask"], "int64")
        loss_mask = backend.from_numpy(batch["loss_mask"], "int64")
        teacher_ids = backend.from_numpy(batch["teacher_topk_ids"], "int64")
        teacher_logp = backend.from_numpy(batch["teacher_topk_logprobs"], "float32")

        logits, cache = self.model.forward(input_ids)
        loss_out = compute_shifted_loss_backend(
            backend,
            logits,
            input_ids,
            attention_mask,
            loss_mask,
            teacher_ids,
            teacher_logp,
            kl_weight=self.config.kl_weight,
        )
        grads = self.model.backward(loss_out["dlogits"], cache)
        new_params = self.optimizer.step(
            self.model.params,
            grads,
            lr=self.config.lr,
            beta1=self.config.beta1,
            beta2=self.config.beta2,
            eps=self.config.eps,
            weight_decay=self.config.weight_decay,
        )
        self.model.params = new_params
        loss_value = float(backend.item(loss_out["loss"]))
        ce_value = float(backend.item(loss_out["ce_loss"]))
        kl_value = float(backend.item(loss_out["kl_loss"]))
        if not (math.isfinite(loss_value) and math.isfinite(ce_value) and math.isfinite(kl_value)):
            raise FloatingPointError(
                f"non-finite loss at step {self.step + 1}: "
                f"loss={loss_value} ce={ce_value} kl={kl_value}"
            )
        return {
            "loss": loss_value,
            "ce_loss": ce_value,
            "kl_loss": kl_value,
            "tokens": int(loss_out["tokens"]),
        }

    def train_step(self, batch: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        if self.model_kind == "qwen4_hybrid":
            if self.backend_name == "torch":
                values = self._hybrid_step_torch(batch)
            elif self.backend_name == "mlx":
                values = self._hybrid_step_mlx(batch)
            else:
                values = self._hybrid_step_numpy(batch)
        else:
            values = self._fallback_train_step(batch)

        self.step += 1
        loss_value = float(values["loss"])
        ce_value = float(values["ce_loss"])
        kl_value = float(values["kl_loss"])
        if not (
            math.isfinite(loss_value)
            and math.isfinite(ce_value)
            and math.isfinite(kl_value)
        ):
            raise FloatingPointError(
                f"non-finite loss at step {self.step}: "
                f"loss={loss_value} ce={ce_value} kl={kl_value}"
            )
        metrics: Dict[str, Any] = {
            "step": int(self.step),
            "loss": loss_value,
            "ce_loss": ce_value,
            "kl_loss": kl_value,
            "teacher_kl": kl_value,
            "tokens": int(values.get("tokens", 0)),
        }
        self.history.append(metrics)
        return metrics

    # -- checkpoints -------------------------------------------------------

    def save_checkpoint(self, path: Optional[Union[str, os.PathLike]] = None) -> Path:
        if path is None:
            path = Path(self.config.checkpoint_dir) / checkpoint_filename(self.step)
        else:
            path = Path(path)
            if path.suffix == "":
                path = path / checkpoint_filename(self.step)

        tensors: Dict[str, np.ndarray] = {}
        optimizer_t = int(self.step)
        trainable_tensor_count = 0
        trainable_scalar_count = 0

        if self.model_kind == "qwen4_hybrid":
            state_np = self.model.trainable_state_numpy()
            for name, value in state_np.items():
                arr = np.asarray(value)
                tensors[str(name)] = arr
                trainable_tensor_count += 1
                trainable_scalar_count += int(arr.size)
            names = [str(n) for n in self.model.trainable_names]
            if self.backend_name == "torch" and self._torch_optimizer is not None:
                state_map = self._torch_optimizer.state_dict().get("state", {}) or {}
                steps_seen: List[int] = []
                for idx, name in enumerate(self._torch_param_names):
                    entry = state_map.get(idx)
                    if not isinstance(entry, Mapping):
                        continue
                    if "exp_avg" in entry:
                        tensors[f"opt_m.{name}"] = (
                            entry["exp_avg"].detach().cpu().numpy().astype(np.float32)
                        )
                    if "exp_avg_sq" in entry:
                        tensors[f"opt_v.{name}"] = (
                            entry["exp_avg_sq"].detach().cpu().numpy().astype(np.float32)
                        )
                    if "step" in entry:
                        try:
                            steps_seen.append(
                                int(round(float(entry["step"].detach().cpu().item())))
                            )
                        except Exception:
                            pass
                optimizer_t = max(steps_seen) if steps_seen else int(self.step)
            elif self.backend_name == "mlx":
                mx = self._mlx_module
                if mx is not None:
                    try:
                        mx.eval(self._mlx_m, self._mlx_v)
                    except Exception:
                        pass
                for name in names:
                    if name in self._mlx_m:
                        tensors[f"opt_m.{name}"] = np.array(
                            self._mlx_m[name], dtype=np.float32, copy=True
                        )
                    if name in self._mlx_v:
                        tensors[f"opt_v.{name}"] = np.array(
                            self._mlx_v[name], dtype=np.float32, copy=True
                        )
                optimizer_t = int(self._mlx_opt_step)
            else:
                optimizer_t = int(self.step)
        else:
            for name in MODEL_PARAM_NAMES:
                tensors[f"model.{name}"] = self.backend.to_numpy(self.model.params[name])
            for name in TRAINABLE_PARAM_NAMES:
                tensors[f"adam_m_{name}"] = self.backend.to_numpy(self.optimizer.m[name])
                tensors[f"adam_v_{name}"] = self.backend.to_numpy(self.optimizer.v[name])
            optimizer_t = int(self.optimizer.t)
            trainable_tensor_count = len(self.model.trainable_names)
            trainable_scalar_count = sum(
                int(np.asarray(tensors[f"model.{name}"]).size)
                for name in TRAINABLE_PARAM_NAMES
            )

        tensors["step"] = np.asarray([int(self.step)], dtype=np.int64)
        tensors["adam_t"] = np.asarray([int(optimizer_t)], dtype=np.int64)
        audit_meta = {
            key: value
            for key, value in self.lora_audit.items()
            if key not in {"trainable_names"}
        }
        metadata = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "step": str(int(self.step)),
            "backend": str(self.backend_name),
            "model_kind": str(self.model_kind),
            "integration_using": str(self.model_kind),
            "trainable_tensor_count": str(int(trainable_tensor_count)),
            "trainable_scalar_count": str(int(trainable_scalar_count)),
            "config": json.dumps(self.config.safe_dict(), sort_keys=True),
            "history": json.dumps(self.history),
            "lora_audit": json.dumps(audit_meta, sort_keys=True),
        }
        dd.save_safetensors(path, tensors, metadata=metadata)
        return path

    def load_checkpoint(self, path: Union[str, os.PathLike]) -> Dict[str, Any]:
        path = Path(path)
        loaded = dd.load_safetensors(path, with_metadata=True)
        if not isinstance(loaded, tuple):
            tensors, metadata = loaded, {}
        else:
            tensors, metadata = loaded
        metadata = {str(k): str(v) for k, v in metadata.items()}
        if metadata.get("format") not in (None, CHECKPOINT_FORMAT):
            raise ValueError(f"unsupported checkpoint format {metadata.get('format')!r}")
        saved_kind = metadata.get("model_kind")
        if saved_kind and saved_kind != self.model_kind:
            raise ValueError(
                f"checkpoint model_kind {saved_kind!r} does not match trainer model_kind {self.model_kind!r}"
            )

        if "config" in metadata:
            try:
                saved_config = json.loads(metadata["config"])
            except json.JSONDecodeError:
                saved_config = {}
            if isinstance(saved_config, Mapping):
                for key in ("vocab_size", "d_model", "hidden_size", "lora_rank", "seq_len"):
                    if key in saved_config and int(saved_config[key]) != int(getattr(self.config, key)):
                        raise ValueError(
                            f"checkpoint config mismatch for {key}: "
                            f"{saved_config[key]} != {getattr(self.config, key)}"
                        )

        optimizer_restored = False
        trainable_tensor_count = 0
        trainable_scalar_count = 0
        optimizer_t = 0

        if self.model_kind == "qwen4_hybrid":
            current_np = self.model.trainable_state_numpy()
            names = [str(n) for n in self.model.trainable_names]
            state: Dict[str, np.ndarray] = {}
            for name in names:
                if name not in tensors:
                    raise ValueError(f"checkpoint missing trainable tensor {name!r}")
                arr = np.asarray(tensors[name], dtype=np.float32)
                expected_shape = tuple(int(s) for s in np.asarray(current_np[name]).shape)
                if tuple(arr.shape) != expected_shape:
                    raise ValueError(
                        f"checkpoint shape mismatch for {name!r}: "
                        f"{tuple(arr.shape)} != {expected_shape}"
                    )
                state[name] = arr
                trainable_tensor_count += 1
                trainable_scalar_count += int(arr.size)
            self.model.load_trainable_state_numpy(state)

            saved_step = int(np.asarray(tensors["step"]).reshape(-1)[0]) if "step" in tensors else int(metadata.get("step", "0") or 0)
            saved_opt_t = int(np.asarray(tensors["adam_t"]).reshape(-1)[0]) if "adam_t" in tensors else saved_step
            if self.backend_name == "torch" and self._torch_optimizer is not None:
                has_opt = all(
                    f"opt_m.{n}" in tensors and f"opt_v.{n}" in tensors
                    for n in self._torch_param_names
                )
                if has_opt:
                    import torch  # type: ignore

                    state_dict = self._torch_optimizer.state_dict()
                    params = self.model.trainable_parameters()
                    restored_state: Dict[int, Dict[str, Any]] = {}
                    for idx, name in enumerate(self._torch_param_names):
                        param = params[name]
                        m_arr = np.asarray(tensors[f"opt_m.{name}"], dtype=np.float32)
                        v_arr = np.asarray(tensors[f"opt_v.{name}"], dtype=np.float32)
                        restored_state[idx] = {
                            "step": torch.tensor(
                                float(saved_opt_t), dtype=torch.float32, device=param.device
                            ),
                            "exp_avg": torch.tensor(
                                m_arr, dtype=param.dtype, device=param.device
                            ),
                            "exp_avg_sq": torch.tensor(
                                v_arr, dtype=param.dtype, device=param.device
                            ),
                        }
                    state_dict["state"] = restored_state
                    self._torch_optimizer.load_state_dict(state_dict)
                    optimizer_t = saved_opt_t
                    optimizer_restored = True
                else:
                    optimizer_t = saved_step
                    optimizer_restored = False
            elif self.backend_name == "mlx":
                has_opt = all(
                    f"opt_m.{n}" in tensors and f"opt_v.{n}" in tensors for n in names
                )
                if has_opt:
                    mx = self._mlx_module
                    self._mlx_m = {
                        n: mx.array(np.asarray(tensors[f"opt_m.{n}"], dtype=np.float32))
                        for n in names
                    }
                    self._mlx_v = {
                        n: mx.array(np.asarray(tensors[f"opt_v.{n}"], dtype=np.float32))
                        for n in names
                    }
                    self._mlx_opt_step = saved_opt_t
                    if mx is not None:
                        try:
                            mx.eval(self._mlx_m, self._mlx_v)
                        except Exception:
                            pass
                    optimizer_t = saved_opt_t
                    optimizer_restored = True
                else:
                    optimizer_t = saved_step
                    optimizer_restored = False
            else:
                self._numpy_opt_step = saved_opt_t if "adam_t" in tensors else saved_step
                optimizer_t = int(self._numpy_opt_step)
                optimizer_restored = True
        else:
            for name in MODEL_PARAM_NAMES:
                key = f"model.{name}"
                if key not in tensors:
                    raise ValueError(f"checkpoint missing model tensor {key!r}")
                arr = np.asarray(tensors[key], dtype=np.float32)
                expected_shape = tuple(int(s) for s in self.model.params[name].shape)
                if tuple(arr.shape) != expected_shape:
                    raise ValueError(
                        f"checkpoint shape mismatch for {name}: "
                        f"{tuple(arr.shape)} != {expected_shape}"
                    )
                self.model.params[name] = self.backend.from_numpy(arr, "float32")
            for name in TRAINABLE_PARAM_NAMES:
                m_key = f"adam_m_{name}"
                v_key = f"adam_v_{name}"
                if m_key not in tensors or v_key not in tensors:
                    raise ValueError(f"checkpoint missing optimizer state for {name!r}")
                expected_shape = tuple(int(s) for s in self.optimizer.m[name].shape)
                m_arr = np.asarray(tensors[m_key], dtype=np.float32)
                v_arr = np.asarray(tensors[v_key], dtype=np.float32)
                if tuple(m_arr.shape) != expected_shape or tuple(v_arr.shape) != expected_shape:
                    raise ValueError(f"checkpoint optimizer shape mismatch for {name!r}")
                self.optimizer.m[name] = self.backend.from_numpy(m_arr, "float32")
                self.optimizer.v[name] = self.backend.from_numpy(v_arr, "float32")
            if "adam_t" in tensors:
                optimizer_t = int(np.asarray(tensors["adam_t"]).reshape(-1)[0])
            else:
                optimizer_t = int(metadata.get("step", int(self.step)) or int(self.step))
            self.optimizer.t = optimizer_t
            optimizer_restored = True
            trainable_tensor_count = len(TRAINABLE_PARAM_NAMES)
            trainable_scalar_count = sum(
                int(np.asarray(tensors[f"model.{name}"]).size)
                for name in TRAINABLE_PARAM_NAMES
            )

        if self.model_kind == "qwen4_hybrid":
            if "step" in tensors:
                step_value = int(np.asarray(tensors["step"]).reshape(-1)[0])
            elif "step" in metadata:
                step_value = int(metadata["step"])
            else:
                step_value = int(self.step)
            self.step = step_value
        else:
            if "step" in tensors:
                step_value = int(np.asarray(tensors["step"]).reshape(-1)[0])
            elif "step" in metadata:
                step_value = int(metadata["step"])
            else:
                step_value = int(self.step)
            self.step = step_value
            if "adam_t" not in tensors:
                self.optimizer.t = step_value

        if "history" in metadata:
            try:
                history = json.loads(metadata["history"])
                if isinstance(history, list):
                    self.history = history
            except json.JSONDecodeError:
                pass
        return {
            "resumed": True,
            "step": int(self.step),
            "path": str(path),
            "metadata": metadata,
            "model_kind": self.model_kind,
            "optimizer_t": int(optimizer_t),
            "tensor_count": len(tensors),
            "model_params_restored": True,
            "optimizer_restored": bool(optimizer_restored),
            "trainable_tensor_count": int(trainable_tensor_count),
            "trainable_scalar_count": int(trainable_scalar_count),
        }

    def resume_from(self, path_or_auto: Union[str, os.PathLike]) -> Dict[str, Any]:
        if str(path_or_auto) == "auto":
            latest = find_latest_checkpoint(self.config.checkpoint_dir)
            if latest is None:
                return {"resumed": False, "step": int(self.step), "path": None, "reason": "no checkpoint found"}
            path_or_auto = latest
        return self.load_checkpoint(path_or_auto)

    def train(
        self,
        num_steps: int,
        dataset: ShardDataset,
        *,
        save_checkpoints: bool = True,
        upload_checkpoints: bool = True,
    ) -> Dict[str, Any]:
        start_step = self.step
        metrics_list: List[Dict[str, Any]] = []
        checkpoint_paths: List[str] = []
        uploads: List[Dict[str, Any]] = []
        for _ in range(int(num_steps)):
            self.ram_watchdog.check(self.step)
            batch = dataset.get_batch(self.step, batch_size=self.config.batch_size)
            metrics = self.train_step(batch)
            metrics_list.append(metrics)
            if save_checkpoints and self.config.checkpoint_every > 0 and (
                self.step % int(self.config.checkpoint_every) == 0
            ):
                ckpt_path = self.save_checkpoint()
                checkpoint_paths.append(str(ckpt_path))
                if upload_checkpoints:
                    uploads.append(
                        maybe_upload_checkpoint(
                            ckpt_path,
                            self.config,
                            self.step,
                            dry_run=bool(self.config.dry_run),
                            token=self.config.hf_token,
                        )
                    )
        if save_checkpoints and (
            not checkpoint_paths
            or checkpoint_paths[-1]
            != str(Path(self.config.checkpoint_dir) / checkpoint_filename(self.step))
        ):
            final_path = self.save_checkpoint()
            checkpoint_paths.append(str(final_path))
        return {
            "start_step": int(start_step),
            "end_step": int(self.step),
            "steps_completed": len(metrics_list),
            "metrics": metrics_list,
            "losses": [m["loss"] for m in metrics_list],
            "checkpoints": checkpoint_paths,
            "uploads": uploads,
            "final_checkpoint": checkpoint_paths[-1] if checkpoint_paths else None,
        }


# Module-level wrappers for convenience.
def save_checkpoint(trainer: Trainer, path: Optional[Union[str, os.PathLike]] = None) -> Path:
    return trainer.save_checkpoint(path)


def load_checkpoint(trainer: Trainer, path: Union[str, os.PathLike]) -> Dict[str, Any]:
    return trainer.load_checkpoint(path)


def load_checkpoint_file(path: Union[str, os.PathLike]) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    result = dd.load_safetensors(path, with_metadata=True)
    if isinstance(result, tuple):
        return result
    return result, {}


def save_checkpoint_file(
    path: Union[str, os.PathLike],
    tensors: Mapping[str, np.ndarray],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    return dd.save_safetensors(path, tensors, metadata=metadata)


# ---------------------------------------------------------------------------
# Optional external model/kernels detection
# ---------------------------------------------------------------------------


def detect_optional_integration() -> Dict[str, Any]:
    package_dir = Path(__file__).resolve().parents[1]
    model_dir = package_dir / "model"
    kernels_dir = package_dir / "kernels"
    model_files = sorted(p.name for p in model_dir.glob("*.py")) if model_dir.is_dir() else []
    kernel_files = (
        sorted(
            str(p.relative_to(kernels_dir))
            for p in kernels_dir.glob("**/*")
            if p.is_file() and p.suffix in {".py", ".cu", ".cpp", ".h", ".metal", ".c"}
        )
        if kernels_dir.is_dir()
        else []
    )
    hybrid_cls = _load_qwen4_hybrid_model_class()
    hybrid_importable = hybrid_cls is not None
    using = "qwen4_hybrid" if hybrid_importable else "builtin_reference_tiny_lm"
    deferred: List[str] = []
    if not hybrid_importable:
        deferred.append("qwen4_diffusion.model.qwen4_hybrid")
    if not kernel_files:
        deferred.append("qwen4_diffusion.kernels")
    return {
        "using": using,
        "hybrid_model_importable": bool(hybrid_importable),
        "external_model_present": bool(model_files) or bool(hybrid_importable),
        "kernels_present": bool(kernel_files),
        "model_files": model_files,
        "kernel_files": kernel_files,
        "deferred": deferred,
        "note": (
            "Qwen4HybridModel is importable and used by trainer."
            if hybrid_importable
            else "Qwen4HybridModel import failed; built-in reference tiny LM fallback in use."
        ),
    }

# ---------------------------------------------------------------------------
# Comprehensive dry-run
# ---------------------------------------------------------------------------


def _ensure_synthetic_data_dir(
    data_dir: Path,
    *,
    num_shards: int,
    seq_len: int,
    top_k: int,
    vocab_size: int,
    seed: int,
    context_len: Optional[int] = None,
) -> Dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    for stale in sorted(data_dir.glob("shard_*.safetensors")):
        try:
            stale.unlink()
        except OSError:
            pass
    roundtrip_ok = True
    shard_paths: List[str] = []
    for i in range(int(num_shards)):
        tensors = dd.make_synthetic_shard(
            seed=int(seed) + i,
            seq_len=int(seq_len),
            top_k=int(top_k),
            vocab_size=int(vocab_size),
            context_len=context_len,
        )
        path = data_dir / f"shard_{i:05d}.safetensors"
        check = dd.verify_safetensors_round_trip(
            tensors,
            path,
            metadata={"format": dd.SHARD_FORMAT, "seed": str(int(seed) + i), "split": "trainer_dry_run"},
        )
        roundtrip_ok = roundtrip_ok and bool(check["ok"])
        shard_paths.append(str(path))
    return {"dir": str(data_dir), "count": len(shard_paths), "paths": shard_paths, "roundtrip_ok": roundtrip_ok}


def run_dry_run(config: TrainConfig, *, output_dir: Optional[Union[str, os.PathLike]] = None) -> Dict[str, Any]:
    """Run two training steps, verify checkpoint resume, build dispatch offline."""
    out_dir = Path(output_dir) if output_dir is not None else Path(config.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    backend_name = select_backend(config.backend)
    backend = create_backend(backend_name)
    backend_probe = probe_backends()

    # Prepare synthetic shards through the safetensors round-trip path.
    if config.data_dir:
        data_dir = Path(config.data_dir)
        dataset_meta = {
            "dir": str(data_dir),
            "count": len(list(dd.stream_local_shards(data_dir))),
            "roundtrip_ok": True,
            "source": "existing",
        }
    else:
        data_dir = out_dir / "synthetic_shards"
        required_examples = max(4, int(config.batch_size) * (int(config.steps) + 1))
        dataset_meta = _ensure_synthetic_data_dir(
            data_dir,
            num_shards=required_examples,
            seq_len=config.seq_len,
            top_k=config.top_k,
            vocab_size=config.vocab_size,
            seed=config.seed,
        )
        dataset_meta["source"] = "synthetic_dry_run"

    dataset = ShardDataset.from_directory(data_dir, seq_len=config.seq_len)

    trainer = Trainer(config, backend=create_backend(backend_name), backend_name=backend_name)
    integration = detect_optional_integration()
    integration["using"] = trainer.model_kind
    if trainer.model_kind == "qwen4_hybrid":
        integration["hybrid_model_importable"] = True
        integration["deferred"] = [
            item for item in integration.get("deferred", [])
            if item != "qwen4_diffusion.model.qwen4_hybrid"
        ]
        integration["note"] = "Qwen4HybridModel is importable and used by trainer."
    else:
        integration["note"] = "Qwen4HybridModel import failed; built-in reference tiny LM fallback in use."

    initial_state = trainer.model_state_numpy()
    trainable_tensor_count = len(initial_state)
    trainable_scalar_count = sum(
        int(np.asarray(value).size) for value in initial_state.values()
    )

    losses: List[float] = []
    ce_losses: List[float] = []
    kl_losses: List[float] = []
    metrics_list: List[Dict[str, Any]] = []
    checkpoint_paths: List[str] = []
    checkpoint_by_step: Dict[int, Path] = {}
    state_by_step: Dict[int, Dict[str, np.ndarray]] = {}
    upload_attempts: List[Dict[str, Any]] = []

    steps = int(config.steps)
    for _ in range(steps):
        trainer.ram_watchdog.check(trainer.step)
        metrics = trainer.train_step(trainer.next_batch(dataset))
        metrics_list.append(metrics)
        losses.append(float(metrics["loss"]))
        ce_losses.append(float(metrics["ce_loss"]))
        kl_losses.append(float(metrics["kl_loss"]))
        step_now = int(trainer.step)
        should_save = (step_now == 1) or (
            int(config.checkpoint_every) > 0
            and step_now % int(config.checkpoint_every) == 0
        )
        if should_save:
            ckpt = trainer.save_checkpoint()
            ckpt_str = str(ckpt)
            if ckpt_str not in checkpoint_paths:
                checkpoint_paths.append(ckpt_str)
            checkpoint_by_step[step_now] = ckpt
            if step_now == 1:
                state_by_step[1] = {
                    str(name): np.array(value, copy=True)
                    for name, value in trainer.model_state_numpy().items()
                }
            upload_attempts.append(
                maybe_upload_checkpoint(
                    ckpt,
                    config,
                    step_now,
                    dry_run=True,
                    token=config.hf_token,
                )
            )

    final_checkpoint = trainer.save_checkpoint()
    final_checkpoint_str = str(final_checkpoint)
    if final_checkpoint_str not in checkpoint_paths:
        checkpoint_paths.append(final_checkpoint_str)
    if trainer.step not in checkpoint_by_step:
        upload_attempts.append(
            maybe_upload_checkpoint(
                final_checkpoint,
                config,
                trainer.step,
                dry_run=True,
                token=config.hf_token,
            )
        )

    final_state = {
        str(name): np.array(value, copy=True)
        for name, value in trainer.model_state_numpy().items()
    }

    if len(losses) >= 2:
        losses_updated = any(
            abs(losses[i + 1] - losses[i]) > 0.0 for i in range(len(losses) - 1)
        )
        losses_decreasing = all(
            losses[i + 1] <= losses[i] + 1e-6 for i in range(len(losses) - 1)
        )
    else:
        losses_updated = bool(losses)
        losses_decreasing = bool(losses)

    # Resume from the step-1 checkpoint and verify the continuation reproduces
    # the uninterrupted step-2 result (loss + trainable state).
    resume_source = (
        checkpoint_by_step.get(1)
        if steps >= 2 and 1 in checkpoint_by_step
        else final_checkpoint
    )
    expected_source_state = (
        state_by_step.get(1)
        if steps >= 2 and 1 in state_by_step
        else final_state
    )
    resumed = Trainer(config, backend=create_backend(backend_name), backend_name=backend_name)
    load_info = resumed.load_checkpoint(resume_source)
    loaded_source_state = resumed.model_state_numpy()
    source_state_ok = _params_allclose(
        expected_source_state, loaded_source_state, atol=0.0, rtol=0.0
    )
    source_step_ok = int(load_info.get("step", -1)) == (1 if steps >= 2 else steps)
    optimizer_restored = bool(load_info.get("optimizer_restored", False))

    resumed_metrics: List[Dict[str, Any]] = []
    resumed_loss = float(losses[-1]) if losses else float("nan")
    loss_matches = True
    params_ok = True
    resumed_step = int(resumed.step)
    if steps >= 2:
        resumed_dataset = ShardDataset.from_directory(data_dir, seq_len=config.seq_len)
        resumed.ram_watchdog.check(resumed.step)
        resumed_metrics = [resumed.train_step(resumed.next_batch(resumed_dataset))]
        resumed_loss = float(resumed_metrics[0]["loss"])
        main_target_loss = float(metrics_list[steps - 1]["loss"]) if metrics_list else float("nan")
        loss_matches = bool(
            np.isclose(resumed_loss, main_target_loss, rtol=1e-4, atol=1e-5)
        )
        resumed_state = resumed.model_state_numpy()
        params_ok = _params_allclose(resumed_state, final_state, atol=1e-5, rtol=1e-4)
        resumed_step = int(resumed.step)

    # Reload the final checkpoint into the same fresh trainer to verify the
    # final trainable state persisted by load_trainable_state_numpy().
    final_load = resumed.load_checkpoint(final_checkpoint)
    final_loaded_state = resumed.model_state_numpy()
    final_reload_ok = bool(
        int(final_load.get("step", -1)) == steps
        and _params_allclose(final_state, final_loaded_state, atol=0.0, rtol=0.0)
    )
    checkpoint_reload_ok = bool(
        source_state_ok and source_step_ok and optimizer_restored and final_reload_ok
    )
    if steps >= 2:
        resume_ok = bool(
            checkpoint_reload_ok
            and resumed_step == steps
            and loss_matches
            and params_ok
        )
    else:
        resume_ok = bool(checkpoint_reload_ok)

    all_losses = losses + ce_losses + kl_losses + [resumed_loss]
    finite_losses = bool(all(math.isfinite(x) for x in all_losses))
    resumed_lora_audit = audit_lora_freeze(resumed.model)
    lora_audit_ok = bool(trainer.lora_audit["ok"] and resumed_lora_audit["ok"])
    ram_status = trainer.ram_watchdog.status(trainer.step)

    dispatch_payload = build_repository_dispatch_payload(
        event_type=config.github_event_type,
        client_payload={
            **default_adapter_dispatch_payload(),
            "status": "dry_run",
            "schema": "qwen4_shared_context_v1",
            "repo": config.github_repo,
            "backend": backend_name,
            "device": str(backend.device),
            "model_kind": trainer.model_kind,
            "trainable_tensor_count": int(trainable_tensor_count),
            "trainable_scalar_count": int(trainable_scalar_count),
            "steps_requested": int(config.steps),
            "steps_completed": int(trainer.step),
            "losses": [float(x) for x in losses],
            "ce_losses": [float(x) for x in ce_losses],
            "kl_losses": [float(x) for x in kl_losses],
            "resume_ok": bool(resume_ok),
            "checkpoint": str(final_checkpoint),
            "dry_run": True,
        },
    )
    dispatch_result = send_repository_dispatch(
        config.github_repo,
        payload=dispatch_payload,
        token=config.github_token,
        dry_run=True,
    )
    dispatch_ok = bool(
        dispatch_result.get("dry_run") is True
        and dispatch_result.get("sent") is False
        and dispatch_result.get("network") is False
        and dispatch_result.get("payload") == dispatch_payload
    )

    upload_network = any(bool(item.get("network", False)) for item in upload_attempts)
    upload_sent = any(bool(item.get("uploaded", False)) for item in upload_attempts)
    periodic_upload_summary = {
        "interval": int(config.hf_upload_every),
        "repo_id": config.hf_upload_repo,
        "attempts": upload_attempts,
        "network": bool(upload_network),
        "uploaded": bool(upload_sent),
        "dry_run": True,
    }

    trainable_parameters_summary = {
        "tensor_count": int(trainable_tensor_count),
        "scalar_count": int(trainable_scalar_count),
        "names_count": len(trainer.lora_audit.get("trainable_names", [])),
        "names_sample": list(trainer.lora_audit.get("trainable_names", []))[:4],
    }

    summary: Dict[str, Any] = {
        "ok": bool(
            finite_losses
            and resume_ok
            and lora_audit_ok
            and dispatch_ok
            and losses_decreasing
            and len(losses) == steps
            and int(trainer.step) == steps
            and bool(dataset_meta["roundtrip_ok"])
            and not upload_network
        ),
        "dry_run": True,
        "offline": True,
        "network": False,
        "no_network": True,
        "network_calls": 0,
        "backend": backend_name,
        "backend_requested": config.backend,
        "device": str(backend.device),
        "backend_probe": backend_probe,
        "model_kind": trainer.model_kind,
        "integration": integration,
        "integration_using": trainer.model_kind,
        "steps": int(config.steps),
        "steps_requested": int(config.steps),
        "steps_completed": int(trainer.step),
        "losses": [float(x) for x in losses],
        "ce_losses": [float(x) for x in ce_losses],
        "kl_losses": [float(x) for x in kl_losses],
        "finite_losses": bool(finite_losses),
        "losses_finite": bool(finite_losses),
        "losses_updated": bool(losses_updated),
        "losses_decreasing": bool(losses_decreasing),
        "resume_ok": bool(resume_ok),
        "checkpoint_reload_ok": bool(checkpoint_reload_ok),
        "optimizer_restored": bool(optimizer_restored),
        "resume_losses": [float(resumed_loss)],
        "resume_metrics": resumed_metrics,
        "resumed_step": int(resumed_step),
        "checkpoint_step": int(final_load.get("step", steps)),
        "resume_source_step": int(load_info.get("step", 0)),
        "checkpoint": str(final_checkpoint),
        "checkpoint_paths": checkpoint_paths,
        "baseline_losses": [float(x) for x in losses],
        "resume_checks": {
            "checkpoint_reload_ok": bool(checkpoint_reload_ok),
            "source_state_ok": bool(source_state_ok),
            "final_reload_ok": bool(final_reload_ok),
            "optimizer_state_restored": bool(optimizer_restored),
            "loss_matches_baseline": bool(loss_matches),
            "params_match_baseline": bool(params_ok),
            "steps_match_baseline": bool(resumed_step == steps),
        },
        "lora_audit": trainer.lora_audit,
        "lora_audit_ok": bool(lora_audit_ok),
        "trainable_parameters": trainable_parameters_summary,
        "trainable_params": trainable_parameters_summary,
        "trainable_tensor_count": int(trainable_tensor_count),
        "trainable_scalar_count": int(trainable_scalar_count),
        "dataset": dataset_meta,
        "periodic_hf_upload": periodic_upload_summary,
        "hf_upload": periodic_upload_summary,
        "ram_watchdog": ram_status,
        "ram": ram_status,
        "dispatch_payload": dispatch_payload,
        "dispatch": dispatch_result,
        "dispatch_payload_built": bool(dispatch_ok),
        "dispatch_offline_ok": bool(dispatch_ok),
        "dispatch_sent": bool(dispatch_result.get("sent", False)),
        "deferred_integration": integration["deferred"],
        "note": integration["note"],
    }
    return summary

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable Shared Context LoRA distillation trainer (qwen4_diffusion)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run offline verification without network.")
    parser.add_argument("--steps", type=int, default=2, help="Training steps.")
    parser.add_argument("--output-dir", default=None, help="Output directory (defaults to checkpoint dir or /tmp/qwen4_train_dryrun).")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--resume-from", nargs="?", const="auto", default=None, help="Checkpoint path or 'auto'.")
    parser.add_argument("--resume", nargs="?", const="auto", default=None, help="Alias for --resume-from.")
    parser.add_argument("--backend", default="auto", help="auto, torch, mlx, or numpy.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID"))
    parser.add_argument("--repo-prefix", default="shards")
    parser.add_argument("--allow-synthetic", action="store_true", default=False)

    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=dd.DEFAULT_SEQ_LEN)
    parser.add_argument("--vocab-size", type=int, default=dd.DEFAULT_VOCAB_SIZE)
    parser.add_argument("--top-k", type=int, default=dd.DEFAULT_TOP_K)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=1)

    parser.add_argument("--hf-upload-repo", "--hf-repo", dest="hf_upload_repo", default=os.environ.get("HF_REPO_ID"))
    parser.add_argument("--hf-upload-every", type=int, default=1)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--hf-delete-uploaded", action="store_true")
    parser.add_argument("--hf-private", action="store_true")
    parser.add_argument("--hf-repo-type", default="dataset")

    parser.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", "lwar780/qwen4dro"))
    parser.add_argument("--github-event-type", default="qwen4_adapter_ready")
    parser.add_argument("--github-token", default=None)
    parser.add_argument("--no-dispatch", action="store_true")

    parser.add_argument("--ram-limit-mb", type=float, default=None)
    parser.add_argument("--ram-fraction", type=float, default=0.9)
    parser.add_argument("--ram-min-free-mb", type=float, default=128.0)
    return parser


def _config_from_args(args: argparse.Namespace) -> TrainConfig:
    output_dir = args.output_dir or args.checkpoint_dir or "/tmp/qwen4_train_dryrun"
    checkpoint_dir = args.checkpoint_dir or output_dir
    return TrainConfig(
        backend=args.backend,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        vocab_size=int(args.vocab_size),
        top_k=int(args.top_k),
        d_model=int(args.d_model),
        hidden_size=int(args.hidden_size),
        lora_rank=int(args.lora_rank),
        lora_alpha=float(args.lora_alpha),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        kl_weight=float(args.kl_weight),
        seed=int(args.seed),
        checkpoint_dir=str(checkpoint_dir),
        checkpoint_every=int(args.checkpoint_every),
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        repo_prefix=args.repo_prefix,
        hf_upload_repo=args.hf_upload_repo,
        hf_upload_every=int(args.hf_upload_every),
        hf_repo_type=args.hf_repo_type,
        hf_delete_uploaded=bool(args.hf_delete_uploaded),
        hf_private=bool(args.hf_private),
        github_repo=args.github_repo,
        github_event_type=args.github_event_type,
        ram_limit_mb=args.ram_limit_mb,
        ram_fraction=float(args.ram_fraction),
        ram_min_free_mb=float(args.ram_min_free_mb),
        dry_run=bool(args.dry_run),
        allow_synthetic=bool(args.allow_synthetic) or args.repo_id is None,
        resume_from=args.resume_from or args.resume,
        hf_token=args.hf_token,
        github_token=args.github_token,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = _config_from_args(args)

    if args.dry_run:
        summary = run_dry_run(config, output_dir=args.output_dir)
        print(json.dumps(summary, indent=2))
        return 0 if summary.get("ok") else 1

    backend_name = select_backend(config.backend)
    dataset: ShardDataset
    if config.data_dir:
        dataset = ShardDataset.from_directory(config.data_dir, seq_len=config.seq_len)
    elif config.repo_id:
        dataset = ShardDataset.from_hub(
            config.repo_id,
            seq_len=config.seq_len,
            prefix=config.repo_prefix,
            token=config.hf_token,
            repo_type="dataset",
            dry_run=False,
        )
    else:
        dataset = ShardDataset.synthetic(
            num_shards=max(4, config.batch_size * (config.steps + 1)),
            seq_len=config.seq_len,
            vocab_size=config.vocab_size,
            top_k=config.top_k,
            seed=config.seed,
            seq_len_field=config.seq_len,
        )

    trainer = Trainer(config, backend_name=backend_name)
    resume_info: Optional[Dict[str, Any]] = None
    if config.resume_from:
        resume_info = trainer.resume_from(config.resume_from)
    train_result = trainer.train(int(config.steps), dataset)

    integration = detect_optional_integration()
    integration["using"] = trainer.model_kind
    if trainer.model_kind == "qwen4_hybrid":
        integration["hybrid_model_importable"] = True
        integration["deferred"] = [
            item for item in integration.get("deferred", [])
            if item != "qwen4_diffusion.model.qwen4_hybrid"
        ]
        integration["note"] = "Qwen4HybridModel is importable and used by trainer."
    else:
        integration["note"] = "Qwen4HybridModel import failed; built-in reference tiny LM fallback in use."
    final_trainable_state = trainer.model_state_numpy()
    trainable_tensor_count = len(final_trainable_state)
    trainable_scalar_count = sum(
        int(np.asarray(value).size) for value in final_trainable_state.values()
    )
    dispatch_result: Optional[Dict[str, Any]] = None
    dispatch_payload: Optional[Dict[str, Any]] = None
    if not args.no_dispatch:
        dispatch_payload = build_repository_dispatch_payload(
            event_type=config.github_event_type,
            client_payload={
                **default_adapter_dispatch_payload(),
                "status": "completed",
                "schema": "qwen4_shared_context_v1",
                "repo": config.github_repo,
                "backend": trainer.backend_name,
                "steps_started": int(train_result["start_step"]),
                "steps_completed": int(train_result["steps_completed"]),
                "end_step": int(train_result["end_step"]),
                "losses": train_result["losses"],
                "final_checkpoint": train_result["final_checkpoint"],
                "resume": resume_info,
                "dry_run": False,
            },
        )
        dispatch_result = send_repository_dispatch(
            config.github_repo,
            payload=dispatch_payload,
            token=config.github_token,
            dry_run=False,
        )

    summary = {
        "ok": True,
        "dry_run": False,
        "network": bool((dispatch_result or {}).get("network", False)),
        "backend": trainer.backend_name,
        "device": str(trainer.backend.device),
        "model_kind": trainer.model_kind,
        "integration_using": trainer.model_kind,
        "trainable_parameters": {
            "tensor_count": int(trainable_tensor_count),
            "scalar_count": int(trainable_scalar_count),
        },
        "trainable_tensor_count": int(trainable_tensor_count),
        "trainable_scalar_count": int(trainable_scalar_count),
        "steps_completed": train_result["steps_completed"],
        "end_step": train_result["end_step"],
        "losses": train_result["losses"],
        "metrics": train_result["metrics"],
        "checkpoints": train_result["checkpoints"],
        "final_checkpoint": train_result["final_checkpoint"],
        "uploads": train_result["uploads"],
        "resume": resume_info,
        "lora_audit": trainer.lora_audit,
        "ram_watchdog": trainer.ram_watchdog.status(trainer.step),
        "integration": integration,
        "deferred_integration": integration["deferred"],
        "dispatch_payload": dispatch_payload,
        "dispatch": dispatch_result,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
