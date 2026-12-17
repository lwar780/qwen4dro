"""Quantization and dequantization kernels for Qwen4 (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "quantize_iq3_xxs_reference": ".gsq_triton",
    "dequantize_iq3_xxs_reference": ".gsq_triton",
    "quantize_q8_0_reference": ".gsq_triton",
    "dequantize_q8_0_reference": ".gsq_triton",
    "dequantize_reference": ".gsq_triton",
    "triton_available": ".gsq_triton",
    "GSQ_IQ3_XXS_GRID": ".gsq_triton",
    "IQ3_XXS_GRID": ".gsq_triton",
    "GSQ_GRID": ".gsq_triton",
    "quantize_iq3_xxs": ".gsq_triton",
    "dequantize_iq3_xxs": ".gsq_triton",
    "quantize_q8_0": ".gsq_triton",
    "dequantize_q8_0": ".gsq_triton",
    "metal_available": ".gsq_metal",
    "mlx_available": ".gsq_metal",
    "dequantize": ".gsq_triton",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in ("gsq_triton", "gsq_metal"):
        return importlib.import_module(f".{name}", __name__)
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
