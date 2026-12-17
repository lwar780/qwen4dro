"""Training and distillation data helpers for Qwen4 (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "save_safetensors": ".distill_data",
    "load_safetensors": ".distill_data",
    "build_llama_cpp_command": ".distill_data",
    "build_llama_command": ".distill_data",
    "Trainer": ".trainer",
    "TrainConfig": ".trainer",
    "TinyLoRAModel": ".trainer",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in ("distill_data", "trainer"):
        return importlib.import_module(f".{name}", __name__)
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
