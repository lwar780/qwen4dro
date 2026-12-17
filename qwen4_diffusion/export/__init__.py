"""Mobile export and selective manifest tooling for Qwen4 (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "quantize_q4_0": ".mobile_pack",
    "dequantize_q4_0": ".mobile_pack",
    "write_lora_gguf": ".mobile_pack",
    "verify_lora_gguf": ".mobile_pack",
    "generate_selective_manifest": ".mobile_pack",
    "write_manifest_json": ".mobile_pack",
    "validate_abi": ".mobile_pack",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name == "mobile_pack":
        return importlib.import_module(f".{name}", __name__)
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
