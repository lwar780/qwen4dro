"""Shared architecture constants, configuration, and backend helpers for Qwen4.

This module is the dependency-light foundation of the ``qwen4_diffusion``
package.  It intentionally imports only the Python standard library so every
other subpackage can import it with NumPy alone (or even before NumPy is
installed).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Tuple

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------
QWEN4_TOTAL_LAYERS = 40
QWEN4_DELTANET_LAYERS = 30
QWEN4_SPARSE_ATTN_LAYERS = 10
QWEN4_BLOCK_SIZE = 16
QWEN4_ROUTED_EXPERTS = 256
QWEN4_TOP_K = 8
QWEN4_SHARED_EXPERTS_PER_LAYER = 1
QWEN4_MTP_DRAFT_TOKENS = 3
QWEN4_PLE_PAGE_BYTES = 4096
QWEN4_PLE_CACHE_BYTES = 512 * 1024 * 1024

# Quantization block geometry (bytes per block and weights per block).
QWEN4_IQ3_XXS_BLOCK_BYTES = 98
QWEN4_IQ3_XXS_BLOCK_WEIGHTS = 256
QWEN4_Q8_0_BLOCK_BYTES = 34
QWEN4_Q8_0_BLOCK_WEIGHTS = 32
QWEN4_Q4_0_BLOCK_BYTES = 18
QWEN4_Q4_0_BLOCK_WEIGHTS = 32
QWEN4_IQ4_XS_BLOCK_BYTES = 136
QWEN4_IQ4_XS_BLOCK_WEIGHTS = 256
QWEN4_IQ2_S_BLOCK_BYTES = 82
QWEN4_IQ2_S_BLOCK_WEIGHTS = 256

BACKENDS: Tuple[str, ...] = ("auto", "torch", "mlx", "numpy")

_DEFAULT_GSQ_GRID_ID = "qwen4-iq3xxs-gumbel-v1"


@dataclass(frozen=True)
class Qwen4Config:
    """Immutable configuration for the Qwen4 hybrid architecture."""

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
    gsq_grid_id: str = _DEFAULT_GSQ_GRID_ID

    def layer_kind(self, idx: int) -> str:
        """Return ``"sparse_attention"`` for every fourth layer, else DeltaNet."""

        return "sparse_attention" if int(idx) % 4 == 3 else "deltanet"

    @property
    def num_sparse_attention_layers(self) -> int:
        return sum(
            1
            for idx in range(self.num_hidden_layers)
            if self.layer_kind(idx) == "sparse_attention"
        )

    @property
    def num_deltanet_layers(self) -> int:
        return self.num_hidden_layers - self.num_sparse_attention_layers

    @classmethod
    def tiny(cls, num_hidden_layers: int = 40) -> "Qwen4Config":
        """Return a compact configuration suitable for CPU dry-runs and tests."""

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
            gsq_grid_id=_DEFAULT_GSQ_GRID_ID,
        )


def _module_importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _mlx_metal_available() -> bool:
    """Return True only when MLX imports and reports an available Metal device."""

    try:
        import mlx.core as mx  # imported lazily: optional dependency
    except Exception:
        return False
    try:
        metal = getattr(mx, "metal", None)
        if metal is not None and hasattr(metal, "is_available"):
            try:
                return bool(metal.is_available())
            except Exception:
                return False
    except Exception:
        return False
    return False


def resolve_backend(backend: str = "auto") -> str:
    """Resolve a backend selector to ``"mlx"``, ``"torch"`` or ``"numpy"``.

    ``"auto"`` selects MLX when it imports and Metal is available, otherwise
    PyTorch when importable, otherwise NumPy.  Explicit selections are
    validated but never silently rewritten.
    """

    if not isinstance(backend, str):
        raise TypeError("backend must be a string")
    name = backend.strip().lower()
    if name not in BACKENDS:
        raise ValueError(
            f"unknown backend {backend!r}; expected one of {', '.join(BACKENDS)}"
        )
    if name != "auto":
        return name
    if _mlx_metal_available():
        return "mlx"
    if _module_importable("torch"):
        return "torch"
    return "numpy"


def available_backends() -> dict:
    """Report availability of optional backends without importing heavy modules."""

    return {
        "numpy": True,
        "torch": _module_importable("torch"),
        "mlx": _mlx_metal_available(),
    }


__all__ = [
    "__version__",
    "QWEN4_TOTAL_LAYERS",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_SPARSE_ATTN_LAYERS",
    "QWEN4_BLOCK_SIZE",
    "QWEN4_ROUTED_EXPERTS",
    "QWEN4_TOP_K",
    "QWEN4_SHARED_EXPERTS_PER_LAYER",
    "QWEN4_MTP_DRAFT_TOKENS",
    "QWEN4_PLE_PAGE_BYTES",
    "QWEN4_PLE_CACHE_BYTES",
    "QWEN4_IQ3_XXS_BLOCK_BYTES",
    "QWEN4_IQ3_XXS_BLOCK_WEIGHTS",
    "QWEN4_Q8_0_BLOCK_BYTES",
    "QWEN4_Q8_0_BLOCK_WEIGHTS",
    "QWEN4_Q4_0_BLOCK_BYTES",
    "QWEN4_Q4_0_BLOCK_WEIGHTS",
    "QWEN4_IQ4_XS_BLOCK_BYTES",
    "QWEN4_IQ4_XS_BLOCK_WEIGHTS",
    "QWEN4_IQ2_S_BLOCK_BYTES",
    "QWEN4_IQ2_S_BLOCK_WEIGHTS",
    "BACKENDS",
    "Qwen4Config",
    "resolve_backend",
    "available_backends",
]
