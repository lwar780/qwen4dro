"""Inference utilities for Qwen4 speculative block diffusion (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "DenoiseTelemetry": ".speculative_diffusion",
    "SpeculativeBlockDenoiser": ".speculative_diffusion",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name == "speculative_diffusion":
        return importlib.import_module(f".{name}", __name__)
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
