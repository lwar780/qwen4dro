"""Apple Metal (MLX) IQ3_XXS and Q8_0 dequantization kernels.

This module reuses the reference block constants, packing layout, and NumPy
reference helpers from :mod:`qwen4_diffusion.kernels.gsq_triton`.  MLX is
imported lazily so the module imports and its ``--dry-run`` CPU reference path
works in numpy-only environments.

``mx.fast.metal_kernel`` kernels are JIT-compiled on first use when MLX and
Metal are available.  The public ``dequantize`` dispatch supports ``"numpy"``
(CPU reference float32 array), ``"mlx"`` (Metal kernel result as ``mx.array``)
and ``"auto"`` (Metal when available, otherwise NumPy).
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .gsq_triton import (
        GSQ_IQ3_XXS_GRID,
        IQ3_XXS_BLOCK_BYTES,
        IQ3_XXS_BLOCK_SIZE,
        IQ3_XXS_GRID,
        IQ3_XXS_INDEX_BYTES,
        IQ3_XXS_SCALE_BYTES,
        Q8_0_BLOCK_BYTES,
        Q8_0_BLOCK_SIZE,
        Q8_0_QUANT_BYTES,
        Q8_0_SCALE_BYTES,
        canonical_qtype,
        dequantize_iq3_xxs_reference,
        dequantize_q8_0_reference,
        dequantize_reference,
        quantize_iq3_xxs_reference,
        quantize_q8_0_reference,
        reference_fixtures,
        reference_verification,
        resolve_n_elements,
        roundtrip_metrics,
        split_packed_blocks,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from qwen4_diffusion.kernels.gsq_triton import (
        GSQ_IQ3_XXS_GRID,
        IQ3_XXS_BLOCK_BYTES,
        IQ3_XXS_BLOCK_SIZE,
        IQ3_XXS_GRID,
        IQ3_XXS_INDEX_BYTES,
        IQ3_XXS_SCALE_BYTES,
        Q8_0_BLOCK_BYTES,
        Q8_0_BLOCK_SIZE,
        Q8_0_QUANT_BYTES,
        Q8_0_SCALE_BYTES,
        canonical_qtype,
        dequantize_iq3_xxs_reference,
        dequantize_q8_0_reference,
        dequantize_reference,
        quantize_iq3_xxs_reference,
        quantize_q8_0_reference,
        reference_fixtures,
        reference_verification,
        resolve_n_elements,
        roundtrip_metrics,
        split_packed_blocks,
    )

__all__ = [
    "IQ3_XXS_BLOCK_SIZE",
    "IQ3_XXS_BLOCK_BYTES",
    "IQ3_XXS_SCALE_BYTES",
    "IQ3_XXS_INDEX_BYTES",
    "Q8_0_BLOCK_SIZE",
    "Q8_0_BLOCK_BYTES",
    "Q8_0_SCALE_BYTES",
    "Q8_0_QUANT_BYTES",
    "GSQ_IQ3_XXS_GRID",
    "IQ3_XXS_GRID",
    "canonical_qtype",
    "quantize_iq3_xxs_reference",
    "dequantize_iq3_xxs_reference",
    "quantize_q8_0_reference",
    "dequantize_q8_0_reference",
    "mlx_available",
    "metal_available",
    "metal_runtime_info",
    "dequantize_iq3_xxs_mlx",
    "dequantize_q8_0_mlx",
    "dequantize",
    "run_dry_run",
    "main",
]


# ---------------------------------------------------------------------------
# Lazy MLX / Metal availability probes
# ---------------------------------------------------------------------------


def mlx_available() -> bool:
    """Return True if ``mlx.core`` imports successfully."""
    try:
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


def _metal_device_probe(mx: Any) -> Tuple[bool, str]:
    try:
        metal = getattr(mx, "metal", None)
        if metal is not None and hasattr(metal, "is_available"):
            return bool(metal.is_available()), ""
        if hasattr(mx, "default_device") and hasattr(mx, "gpu"):
            try:
                return bool(mx.default_device() == mx.gpu), ""
            except Exception as exc:
                return False, f"MLX device probe failed: {type(exc).__name__}: {exc}"
        return False, "MLX build does not expose a Metal availability probe"
    except Exception as exc:
        return False, f"MLX Metal probe failed: {type(exc).__name__}: {exc}"


def _metal_kernel_api_present(mx: Any) -> bool:
    return bool(hasattr(mx, "fast") and hasattr(mx.fast, "metal_kernel"))


def metal_available() -> bool:
    """Return True when the MLX Metal custom-kernel backend can be used."""
    try:
        import mlx.core as mx
    except Exception:
        return False
    device_ok, _ = _metal_device_probe(mx)
    return bool(device_ok and _metal_kernel_api_present(mx))


def metal_runtime_info() -> Dict[str, Any]:
    """Probe MLX/Metal availability without raising on missing packages."""
    info: Dict[str, Any] = {
        "mlx_installed": False,
        "mlx_version": None,
        "metal_device_available": False,
        "metal_kernel_api": False,
        "available": False,
        "engine": None,
        "device": None,
        "reason": "",
    }
    try:
        import mlx.core as mx
    except Exception as exc:
        info["reason"] = f"mlx import failed: {type(exc).__name__}: {exc}"
        return info
    info["mlx_installed"] = True
    version = getattr(mx, "__version__", None)
    if version is None:
        try:
            from importlib.metadata import version as _pkg_version

            version = _pkg_version("mlx")
        except Exception:
            version = None
    info["mlx_version"] = version
    device_ok, device_reason = _metal_device_probe(mx)
    info["metal_device_available"] = bool(device_ok)
    info["metal_kernel_api"] = _metal_kernel_api_present(mx)
    try:
        if hasattr(mx, "default_device"):
            info["device"] = str(mx.default_device())
    except Exception:
        info["device"] = None
    if not device_ok:
        info["reason"] = device_reason or "Metal device is unavailable"
    elif not info["metal_kernel_api"]:
        info["reason"] = "mx.fast.metal_kernel is not available in this MLX build"
    else:
        info["available"] = True
        info["engine"] = "mlx-metal"
        info["reason"] = "MLX Metal custom kernel backend available"
    return info


# ---------------------------------------------------------------------------
# MLX Metal kernel sources and wrappers
# ---------------------------------------------------------------------------


def _metal_float_literal(value: float) -> str:
    text = format(float(np.float32(value)), ".9g")
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text + "f"


def _iq3_xxs_metal_source() -> str:
    grid_cases = "\n".join(
        f"        case {index}u: g = {_metal_float_literal(value)}; break;"
        for index, value in enumerate(GSQ_IQ3_XXS_GRID)
    )
    return f"""
    uint i = thread_position_in_grid.x;
    if (i >= N_OUT) return;
    uint block = i / {IQ3_XXS_BLOCK_SIZE}u;
    uint j = i % {IQ3_XXS_BLOCK_SIZE}u;
    uint bit_pos = j * 3u;
    uint byte_idx = bit_pos >> 3;
    uint bit_off = bit_pos & 7u;
    uint base = block * {IQ3_XXS_INDEX_BYTES}u;
    uint b0 = uint(qbytes[base + byte_idx]);
    uint b1 = (bit_off + 3u > 8u) ? uint(qbytes[base + byte_idx + 1u]) : 0u;
    uint idx = ((b0 >> bit_off) | (b1 << (8u - bit_off))) & 7u;
    float g = 0.0f;
    switch (idx) {{
{grid_cases}
        default: g = 1.0f; break;
    }}
    out[i] = float(scales[block]) * g;
"""


def _q8_0_metal_source() -> str:
    return f"""
    uint i = thread_position_in_grid.x;
    if (i >= N_OUT) return;
    uint block = i / {Q8_0_BLOCK_SIZE}u;
    out[i] = float(scales[block]) * float(qbytes[i]);
"""


@functools.lru_cache(maxsize=None)
def _iq3_xxs_kernel() -> Any:
    import mlx.core as mx

    if not _metal_kernel_api_present(mx):
        raise RuntimeError("mx.fast.metal_kernel is not available in this MLX build")
    return mx.fast.metal_kernel(
        name="qwen4_gsq_iq3_xxs_dequant",
        input_names=["scales", "qbytes"],
        output_names=["out"],
        source=_iq3_xxs_metal_source(),
    )


@functools.lru_cache(maxsize=None)
def _q8_0_kernel() -> Any:
    import mlx.core as mx

    if not _metal_kernel_api_present(mx):
        raise RuntimeError("mx.fast.metal_kernel is not available in this MLX build")
    return mx.fast.metal_kernel(
        name="qwen4_gsq_q8_0_dequant",
        input_names=["scales", "qbytes"],
        output_names=["out"],
        source=_q8_0_metal_source(),
    )


def _mlx_dequantize(
    packed: Any, qtype: Any, n_elements: Optional[int] = None
) -> Any:
    info = metal_runtime_info()
    if not info["available"]:
        raise RuntimeError(
            f"MLX Metal backend unavailable: {info.get('reason') or 'unknown reason'}"
        )
    import mlx.core as mx

    canonical = canonical_qtype(qtype)
    n_blocks, scales16, payload = split_packed_blocks(packed, canonical)
    block_size = (
        IQ3_XXS_BLOCK_SIZE if canonical == "iq3_xxs" else Q8_0_BLOCK_SIZE
    )
    total = n_blocks * block_size
    n_out = resolve_n_elements(n_elements, total)
    if n_out == 0:
        return mx.zeros((0,), dtype=mx.float32)

    scales_mx = mx.array(np.ascontiguousarray(scales16), dtype=mx.float16)
    if canonical == "iq3_xxs":
        qbytes_mx = mx.array(
            np.ascontiguousarray(payload, dtype=np.uint8), dtype=mx.uint8
        )
        kernel = _iq3_xxs_kernel()
    else:
        qbytes_mx = mx.array(
            np.ascontiguousarray(payload, dtype=np.int8), dtype=mx.int8
        )
        kernel = _q8_0_kernel()
    threadgroup = (min(256, max(1, int(n_out))), 1, 1)
    outputs = kernel(
        inputs=[scales_mx, qbytes_mx],
        template=[("N_OUT", int(n_out))],
        grid=(int(n_out), 1, 1),
        threadgroup=threadgroup,
        output_shapes=[(int(n_out),)],
        output_dtypes=[mx.float32],
    )
    return outputs[0]


def dequantize_iq3_xxs_mlx(
    packed: Any, n_elements: Optional[int] = None
) -> Any:
    """Dequantize IQ3_XXS with ``mx.fast.metal_kernel`` -> ``mx.array``."""
    return _mlx_dequantize(packed, "iq3_xxs", n_elements)


def dequantize_q8_0_mlx(
    packed: Any, n_elements: Optional[int] = None
) -> Any:
    """Dequantize Q8_0 with ``mx.fast.metal_kernel`` -> ``mx.array``."""
    return _mlx_dequantize(packed, "q8_0", n_elements)


def dequantize(
    packed: Any,
    qtype: Any,
    n_elements: Optional[int] = None,
    backend: str = "numpy",
) -> Any:
    """Dispatch dequantization to the ``mlx`` Metal kernel or ``numpy`` reference.

    ``backend="auto"`` selects the MLX Metal path when available and otherwise
    falls back to the NumPy CPU reference.  An explicit ``"mlx"`` request
    raises ``RuntimeError`` when Metal is unavailable instead of silently
    returning a different type.
    """
    canonical = canonical_qtype(qtype)
    key = str(backend).strip().lower().replace("-", "_")
    if key in {"numpy", "np", "cpu"}:
        return dequantize_reference(packed, canonical, n_elements)
    if key in {"mlx", "metal"}:
        if not metal_available():
            info = metal_runtime_info()
            raise RuntimeError(
                f"MLX Metal backend unavailable: {info.get('reason') or 'unknown reason'}"
            )
        return _mlx_dequantize(packed, canonical, n_elements)
    if key == "auto":
        if metal_available():
            return _mlx_dequantize(packed, canonical, n_elements)
        return dequantize_reference(packed, canonical, n_elements)
    if key in {"torch", "triton"}:
        raise ValueError(
            f"backend {backend!r} is provided by qwen4_diffusion.kernels.gsq_triton"
        )
    raise ValueError(
        f"unknown backend {backend!r}; expected 'numpy', 'mlx', or 'auto'"
    )


# ---------------------------------------------------------------------------
# Dry-run verification and CLI
# ---------------------------------------------------------------------------


def _verify_metal_parity(fixtures: Dict[str, Any]) -> Dict[str, Any]:
    import mlx.core as mx

    parity: Dict[str, Any] = {}
    for canonical in ("q8_0", "iq3_xxs"):
        if canonical == "q8_0":
            packed = quantize_q8_0_reference(fixtures["q8_0"]["values"])
            reference = dequantize_reference(packed, canonical)
            mlx_out = dequantize_q8_0_mlx(packed)
        else:
            packed = quantize_iq3_xxs_reference(fixtures["iq3_xxs"]["values"])
            reference = dequantize_reference(packed, canonical)
            mlx_out = dequantize_iq3_xxs_mlx(packed)
        dtype_name = str(getattr(mlx_out, "dtype", "unknown"))
        shape = tuple(int(d) for d in getattr(mlx_out, "shape", ()))
        got = np.asarray(np.array(mlx_out), dtype=np.float32)
        metrics = roundtrip_metrics(reference, got)
        within = bool(
            got.shape == reference.shape
            and shape == reference.shape
            and dtype_name.endswith("float32")
            and metrics["max_abs_error"] <= 1e-5
        )

        trunc_len = min(int(reference.size), 37)
        if canonical == "q8_0":
            trunc_mx = dequantize_q8_0_mlx(packed, n_elements=trunc_len)
            dispatch_mx = dequantize(packed, canonical, backend="mlx")
            auto_mx = dequantize(packed, canonical, backend="auto")
        else:
            trunc_mx = dequantize_iq3_xxs_mlx(packed, n_elements=trunc_len)
            dispatch_mx = dequantize(packed, canonical, backend="mlx")
            auto_mx = dequantize(packed, canonical, backend="auto")
        trunc_np = np.asarray(np.array(trunc_mx), dtype=np.float32)
        dispatch_np = np.asarray(np.array(dispatch_mx), dtype=np.float32)
        auto_np = np.asarray(np.array(auto_mx), dtype=np.float32)
        numpy_backend = dequantize(packed, canonical, backend="numpy")
        trunc_ok = bool(
            trunc_np.shape == (trunc_len,)
            and np.allclose(
                trunc_np, reference[:trunc_len], rtol=1e-5, atol=1e-5
            )
        )
        dispatch_ok = bool(
            np.allclose(dispatch_np, reference, rtol=1e-5, atol=1e-5)
            and np.allclose(auto_np, reference, rtol=1e-5, atol=1e-5)
            and isinstance(auto_mx, mx.array)
            and isinstance(numpy_backend, np.ndarray)
            and np.array_equal(numpy_backend, reference)
        )
        parity[canonical] = {
            "checked": True,
            "dtype": dtype_name,
            "shape": list(shape),
            "max_abs_diff": metrics["max_abs_error"],
            "max_rel_diff": metrics["max_rel_error"],
            "truncation_ok": trunc_ok,
            "backend_dispatch_ok": dispatch_ok,
            "ok": bool(within and trunc_ok and dispatch_ok),
        }
    return parity


def run_dry_run(
    *,
    require_metal: bool = False,
    prefer_metal: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    started = time.perf_counter()
    if require_metal and prefer_metal:
        return {
            "ok": False,
            "module": __name__,
            "dry_run": True,
            "engine": "numpy-cpu",
            "requested": "invalid",
            "errors": ["--require-metal and --prefer-metal are mutually exclusive"],
            "elapsed_ms": 0.0,
        }

    reference = reference_verification(seed=seed)
    probe = metal_runtime_info()
    fixtures = reference_fixtures(seed=seed)
    ok = bool(reference["ok"])
    errors: List[str] = list(reference["errors"])
    requested = (
        "require-metal"
        if require_metal
        else ("prefer-metal" if prefer_metal else "auto")
    )
    engine = "numpy-cpu"
    metal_report: Dict[str, Any] = {
        "available": probe["available"],
        "probe": probe,
        "checked": False,
        "fallback": None,
        "parity": None,
    }
    parity: Optional[Dict[str, Any]] = None

    if probe["available"]:
        try:
            parity = _verify_metal_parity(fixtures)
            metal_ok = bool(all(entry["ok"] for entry in parity.values()))
            metal_report["checked"] = True
            metal_report["parity"] = parity
            metal_report["ok"] = metal_ok
            if metal_ok:
                engine = "mlx-metal"
            else:
                ok = False
                errors.append("MLX Metal parity check failed")
        except Exception as exc:
            metal_report["checked"] = True
            metal_report["ok"] = False
            metal_report["error"] = f"{type(exc).__name__}: {exc}"
            ok = False
            errors.append(f"MLX Metal execution failed: {type(exc).__name__}: {exc}")
    else:
        metal_report["reason"] = probe.get("reason")
        if require_metal:
            ok = False
            errors.append(
                "--require-metal requested but MLX Metal is unavailable: "
                f"{probe.get('reason')}"
            )
        else:
            metal_report["fallback"] = "numpy-cpu"
            metal_report["ok"] = True

    q8_report = dict(reference["q8_0"])
    iq3_report = dict(reference["iq3_xxs"])
    for canonical, fmt_report in (("q8_0", q8_report), ("iq3_xxs", iq3_report)):
        if parity is not None and canonical in parity:
            fmt_report["metal_parity"] = dict(parity[canonical])
            fmt_report["ok"] = bool(
                fmt_report["ok"] and parity[canonical]["ok"]
            )
        else:
            fmt_report["metal_parity"] = {
                "checked": False,
                "available": probe["available"],
                "reason": metal_report.get("reason") or probe.get("reason"),
            }

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "ok": bool(ok),
        "module": __name__,
        "dry_run": True,
        "engine": engine,
        "requested": requested,
        "numpy_version": np.__version__,
        "metal": probe,
        "metal_parity": metal_report,
        "q8_0": q8_report,
        "iq3_xxs": iq3_report,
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
        description="qwen4-hybrid-diffusion GSQ IQ3_XXS/Q8_0 Metal kernels"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run synthetic CPU reference and optional MLX Metal parity checks",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--require-metal",
        action="store_true",
        help="fail when the MLX Metal backend is unavailable",
    )
    mode.add_argument(
        "--prefer-metal",
        action="store_true",
        help="use Metal when available, otherwise fall back to the NumPy reference",
    )
    parser.add_argument("--seed", type=int, default=0, help="fixture seed")
    args = parser.parse_args(argv)
    try:
        result = run_dry_run(
            require_metal=args.require_metal,
            prefer_metal=args.prefer_metal,
            seed=args.seed,
        )
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        result = {
            "ok": False,
            "module": __name__,
            "dry_run": True,
            "engine": "numpy-cpu",
            "requested": (
                "require-metal"
                if args.require_metal
                else ("prefer-metal" if args.prefer_metal else "auto")
            ),
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    result["dry_run"] = True
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
