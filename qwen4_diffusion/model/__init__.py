"""Qwen4 hybrid model layers and forward passes (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "DeltaNetState": ".deltanet",
    "GatedDeltaNet": ".deltanet",
    "SparseAttnState": ".sparse_attn",
    "SparseAttention": ".sparse_attn",
    "MoEBlock": ".moe_router",
    "HybridForwardOutput": ".qwen4_hybrid",
    "Qwen4HybridModel": ".qwen4_hybrid",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in ("deltanet", "sparse_attn", "moe_router", "qwen4_hybrid"):
        return importlib.import_module(f".{name}", __name__)
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
