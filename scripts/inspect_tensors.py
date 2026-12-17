#!/usr/bin/env python3
"""Audit Qwen4 GGUF anatomy, quant types, immutable grids, and footprint.

Run with ``--dry-run --json`` to build a bounded synthetic 40-layer Qwen4
GGUF, inspect it through ``GGUFReader``, and emit machine-readable metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Ensure the repository root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qwen4_diffusion import (  # noqa: E402
    QWEN4_BLOCK_SIZE,
    QWEN4_DELTANET_LAYERS,
    QWEN4_IQ2_S_BLOCK_BYTES,
    QWEN4_IQ2_S_BLOCK_WEIGHTS,
    QWEN4_IQ3_XXS_BLOCK_BYTES,
    QWEN4_IQ3_XXS_BLOCK_WEIGHTS,
    QWEN4_IQ4_XS_BLOCK_BYTES,
    QWEN4_IQ4_XS_BLOCK_WEIGHTS,
    QWEN4_Q4_0_BLOCK_BYTES,
    QWEN4_Q4_0_BLOCK_WEIGHTS,
    QWEN4_Q8_0_BLOCK_BYTES,
    QWEN4_Q8_0_BLOCK_WEIGHTS,
    QWEN4_ROUTED_EXPERTS,
    QWEN4_SPARSE_ATTN_LAYERS,
    QWEN4_TOTAL_LAYERS,
    QWEN4_TOP_K,
    Qwen4Config,
    __version__,
)
from qwen4_diffusion.io.gguf_reader import (  # noqa: E402
    GGUFReader,
    build_synthetic_qwen4_gguf,
)

_FALLBACK_GRID = (
    -1.0,
    -0.624508917,
    -0.351312429,
    -0.113894224,
    0.113894224,
    0.351312429,
    0.624508917,
    1.0,
)

_GRID_ATTRS = (
    "GSQ_IQ3_XXS_GRID",
    "IQ3_XXS_GRID",
    "GSQ_GRID",
    "IQ3_XXS_GRID_ARRAY",
    "GSQ_IQ3_XXS_GRID_ARRAY",
    "GRID_LEVELS",
)
_KERNEL_MODULES = (
    "qwen4_diffusion.kernels.gsq_triton",
    "qwen4_diffusion.kernels.gsq_metal",
)


def _grid_sha256(values: Sequence[float]) -> str:
    packed = struct.pack("<" + "f" * len(values), *[float(v) for v in values])
    return hashlib.sha256(packed).hexdigest()


def _audit_kernel_grids() -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for module_name in _KERNEL_MODULES:
        entry: Dict[str, Any] = {
            "module": module_name,
            "available": False,
            "attribute": None,
            "values": None,
            "length": 0,
            "immutable": None,
            "writeable": None,
            "sha256": None,
            "error": None,
        }
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # optional module may be absent while developing
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            report[module_name] = entry
            continue
        entry["available"] = True
        found = False
        for attr in _GRID_ATTRS:
            if not hasattr(module, attr):
                continue
            obj = getattr(module, attr)
            try:
                values = [float(v) for v in obj]
            except Exception:
                continue
            if len(values) != 8:
                continue
            writeable: Optional[bool] = None
            flags = getattr(obj, "flags", None)
            if flags is not None and hasattr(flags, "writeable"):
                writeable = bool(flags.writeable)
            immutable = bool(
                isinstance(obj, tuple)
                or (writeable is False)
            )
            entry.update(
                {
                    "attribute": attr,
                    "values": values,
                    "length": len(values),
                    "immutable": immutable,
                    "writeable": writeable,
                    "sha256": _grid_sha256(values),
                }
            )
            found = True
            break
        if not found:
            entry["error"] = "no 8-level grid attribute found"
        report[module_name] = entry
    return report


def _grid_audit(
    anatomy: Dict[str, Any], kernel_grids: Dict[str, Any]
) -> Dict[str, Any]:
    anatomy_grids = anatomy.get("immutable_grids", {})
    metadata_values = [float(v) for v in anatomy_grids.get("values", _FALLBACK_GRID)]
    kernel_entries = [
        entry
        for entry in kernel_grids.values()
        if entry.get("available") and entry.get("values")
    ]
    mismatches: List[str] = []
    for entry in kernel_entries:
        values = entry["values"]
        if len(values) != len(metadata_values) or any(
            abs(a - b) > 1e-5 for a, b in zip(values, metadata_values)
        ):
            mismatches.append(entry["module"])
    if kernel_entries:
        primary = kernel_entries[0]
        source = primary["module"]
        values = primary["values"]
        immutable = bool(
            anatomy_grids.get("immutable")
            and all(entry.get("immutable") for entry in kernel_entries)
            and not mismatches
        )
        verified = bool(
            anatomy_grids.get("verified")
            and immutable
            and not mismatches
        )
    else:
        source = "metadata+spec-fallback"
        values = metadata_values
        immutable = bool(anatomy_grids.get("immutable"))
        verified = bool(anatomy_grids.get("verified"))
    return {
        "grid_id": anatomy_grids.get("grid_id"),
        "levels": len(values),
        "values": values,
        "immutable": immutable,
        "symmetric": bool(anatomy_grids.get("symmetric")),
        "normalized": bool(anatomy_grids.get("normalized")),
        "block_bytes": int(anatomy_grids.get("block_bytes", QWEN4_IQ3_XXS_BLOCK_BYTES)),
        "block_weights": int(anatomy_grids.get("block_weights", QWEN4_IQ3_XXS_BLOCK_WEIGHTS)),
        "expert_tensors": int(anatomy_grids.get("expert_tensors", 0)),
        "core_expert_tensors": int(anatomy_grids.get("core_expert_tensors", anatomy_grids.get("expert_tensors", 0))),
        "expert_iq3_xxs_tensors": int(anatomy_grids.get("expert_iq3_xxs_tensors", 0)),
        "expert_bytes": int(anatomy_grids.get("expert_bytes", 0)),
        "heterogeneous": bool(anatomy_grids.get("heterogeneous")),
        "expert_quant_types": dict(anatomy_grids.get("expert_quant_types", {})),
        "core_expert_quant_types": dict(anatomy_grids.get("core_expert_quant_types", {})),
        "grids_by_qtype": dict(anatomy_grids.get("grids_by_qtype", {})),
        "packed_raw_preserved": bool(anatomy_grids.get("packed_raw_preserved")),
        "verified": verified,
        "source": source,
        "sha256": _grid_sha256(values),
        "metadata_sha256": _grid_sha256(metadata_values),
        "kernel_grids": kernel_grids,
        "kernel_mismatches": mismatches,
    }


def _quant_audit(reader: GGUFReader, anatomy: Dict[str, Any]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    byte_counts: Dict[str, int] = {}
    for info in reader.tensors.values():
        counts[info.qtype] = counts.get(info.qtype, 0) + 1
        byte_counts[info.qtype] = byte_counts.get(info.qtype, 0) + info.n_bytes
    counts = dict(sorted(counts.items()))
    byte_counts = dict(sorted(byte_counts.items()))
    return {
        "counts": counts,
        "bytes": byte_counts,
        "total_tensors": int(len(reader.tensors)),
        "total_bytes": int(sum(byte_counts.values())),
        "by_type": {
            name: {"tensors": counts[name], "bytes": byte_counts[name]}
            for name in counts
        },
        "expert_iq3_xxs_tensors": int(anatomy.get("expert_iq3_xxs_tensors", 0)),
        "expert_packed_tensors": int(anatomy.get("expert_packed_tensors", 0)),
        "core_expert_packed_tensors": int(anatomy.get("core_expert_packed_tensors", 0)),
        "expert_quant_types": dict(anatomy.get("expert_quant_types", {})),
        "core_expert_quant_types": dict(anatomy.get("core_expert_quant_types", {})),
        "heterogeneous_expert_quant": bool(anatomy.get("heterogeneous_expert_quant")),
        "block_geometry": {
            "IQ3_XXS": {
                "block_bytes": QWEN4_IQ3_XXS_BLOCK_BYTES,
                "block_weights": QWEN4_IQ3_XXS_BLOCK_WEIGHTS,
            },
            "Q8_0": {
                "block_bytes": QWEN4_Q8_0_BLOCK_BYTES,
                "block_weights": QWEN4_Q8_0_BLOCK_WEIGHTS,
            },
            "Q4_0": {
                "block_bytes": QWEN4_Q4_0_BLOCK_BYTES,
                "block_weights": QWEN4_Q4_0_BLOCK_WEIGHTS,
            },
            "IQ4_XS": {
                "block_bytes": QWEN4_IQ4_XS_BLOCK_BYTES,
                "block_weights": QWEN4_IQ4_XS_BLOCK_WEIGHTS,
            },
            "IQ2_S": {
                "block_bytes": QWEN4_IQ2_S_BLOCK_BYTES,
                "block_weights": QWEN4_IQ2_S_BLOCK_WEIGHTS,
            },
        },
    }


def _footprint_audit(
    reader: GGUFReader, anatomy: Dict[str, Any], quant_audit: Dict[str, Any]
) -> Dict[str, Any]:
    base = dict(anatomy.get("footprint", {}))
    tensor_bytes = int(quant_audit["total_bytes"])
    file_bytes = int(reader.file_size)
    bounded_limit = int(base.get("bounded_max_bytes", 32 * 1024 * 1024))
    header_bytes = int(base.get("header_bytes", reader.data_offset))
    header_bounded = bool(base.get("header_bounded", header_bytes <= bounded_limit))
    ple_table_bytes = base.get("ple_table_bytes_reported")
    base.update(
        {
            "file_bytes": file_bytes,
            "file_mb": round(file_bytes / (1024.0 * 1024.0), 4),
            "file_size": file_bytes,
            "tensor_bytes": tensor_bytes,
            "tensor_mb": round(tensor_bytes / (1024.0 * 1024.0), 4),
            "tensor_bytes_by_qtype": dict(quant_audit["bytes"]),
            "quant_type_counts": dict(quant_audit["counts"]),
            "bounded_max_bytes": bounded_limit,
            "bounded": bool(file_bytes <= bounded_limit),
            "file_bounded": bool(file_bytes <= bounded_limit),
            "header_bytes": header_bytes,
            "header_bounded": header_bounded,
            "synthetic_ple_q8_0_bytes": int(base.get("ple_q8_0_bytes", 0)),
            "ple_table_bytes": ple_table_bytes,
        }
    )
    return base


def inspect_reader(reader: GGUFReader, *, elapsed_ms: float, mode: str) -> Dict[str, Any]:
    anatomy = reader.validate_qwen4_anatomy()
    summary = reader.summary()
    kernel_grids = _audit_kernel_grids()
    immutable_grids = _grid_audit(anatomy, kernel_grids)
    quant_audit = _quant_audit(reader, anatomy)
    footprint = _footprint_audit(reader, anatomy, quant_audit)
    runtime_ok = bool(elapsed_ms <= 5000.0)
    header_bounded = bool(footprint.get("header_bounded", True))

    if anatomy.get("format") == "lora_gguf":
        valid = bool(
            anatomy.get("valid")
            and runtime_ok
            and header_bounded
            and int(anatomy.get("tensor_count", 0)) > 0
        )
        return {
            "schema": "qwen4.inspect_tensors.v1",
            "package_version": __version__,
            "mode": mode,
            "dry_run": bool(mode == "dry-run"),
            "path": reader.path,
            "valid": valid,
            "anatomy_valid": bool(anatomy.get("valid")),
            "format": "lora_gguf",
            "architecture": anatomy.get("architecture"),
            "adapter_type": anatomy.get("adapter_type"),
            "is_qwen4exp": bool(anatomy.get("is_qwen4exp")),
            "total_layers": 0,
            "core_layers": 0,
            "mtp_layers": 0,
            "deltanet_layers": 0,
            "sparse_attention_layers": 0,
            "routed_experts": None,
            "experts": None,
            "top_k": None,
            "layer_counts": {
                "total": 0,
                "total_layers": 0,
                "core_layers": 0,
                "mtp_layers": 0,
                "deltanet": 0,
                "sparse_attention": 0,
                "valid": True,
            },
            "layers": {
                "total": 0,
                "total_layers": 0,
                "core_layers": 0,
                "mtp_layers": 0,
                "deltanet": 0,
                "sparse_attention": 0,
            },
            "quant_types": quant_audit["counts"],
            "quant_type_bytes": quant_audit["bytes"],
            "quant_audit": quant_audit,
            "immutable_grids": immutable_grids,
            "footprint": footprint,
            "runtime": {
                "elapsed_ms": round(float(elapsed_ms), 3),
                "bounded_runtime": runtime_ok,
                "bounded_runtime_ms": 5000.0,
            },
            "elapsed_ms": round(float(elapsed_ms), 3),
            "bounded": bool(runtime_ok and header_bounded),
            "file_bounded": bool(footprint.get("bounded")),
            "bounded_runtime": runtime_ok,
            "summary": summary,
            "anatomy": anatomy,
            "grids": immutable_grids,
        }

    if anatomy.get("format") == "ple_gguf":
        ple = dict(anatomy.get("ple", {}))
        ple_present = bool(ple.get("present"))
        valid = bool(
            anatomy.get("valid")
            and ple_present
            and ple.get("qtype") == "Q8_0"
            and int(ple.get("row_stride", 0) or 0) > 0
            and int(ple.get("rows", 0) or 0) > 0
            and runtime_ok
            and header_bounded
        )
        return {
            "schema": "qwen4.inspect_tensors.v1",
            "package_version": __version__,
            "mode": mode,
            "dry_run": bool(mode == "dry-run"),
            "path": reader.path,
            "valid": valid,
            "anatomy_valid": bool(anatomy.get("valid")),
            "format": "ple_gguf",
            "architecture": anatomy.get("architecture"),
            "is_qwen4exp": False,
            "total_layers": 0,
            "core_layers": 0,
            "mtp_layers": 0,
            "deltanet_layers": 0,
            "sparse_attention_layers": 0,
            "routed_experts": None,
            "experts": None,
            "top_k": None,
            "layer_counts": {
                "total": 0,
                "total_layers": 0,
                "core_layers": 0,
                "mtp_layers": 0,
                "deltanet": 0,
                "sparse_attention": 0,
                "valid": True,
            },
            "layers": {
                "total": 0,
                "total_layers": 0,
                "core_layers": 0,
                "mtp_layers": 0,
                "deltanet": 0,
                "sparse_attention": 0,
            },
            "ple": ple,
            "ple_table": ple,
            "ple_tensor": ple.get("tensor"),
            "ple_qtype": ple.get("qtype"),
            "ple_rows": int(ple.get("rows", 0) or 0),
            "ple_row_count": int(ple.get("row_count", ple.get("rows", 0)) or 0),
            "ple_row_elements": int(ple.get("row_elements", 0) or 0),
            "ple_row_stride": int(ple.get("row_stride", 0) or 0),
            "ple_row_bytes": int(ple.get("row_bytes", ple.get("row_stride", 0)) or 0),
            "ple_tensor_n_bytes": int(ple.get("n_bytes", 0) or 0),
            "ple_absolute_offset": int(ple.get("absolute_offset", 0) or 0),
            "quant_types": quant_audit["counts"],
            "quant_type_bytes": quant_audit["bytes"],
            "quant_audit": quant_audit,
            "immutable_grids": immutable_grids,
            "footprint": footprint,
            "runtime": {
                "elapsed_ms": round(float(elapsed_ms), 3),
                "bounded_runtime": runtime_ok,
                "bounded_runtime_ms": 5000.0,
            },
            "elapsed_ms": round(float(elapsed_ms), 3),
            "bounded": bool(runtime_ok and header_bounded),
            "file_bounded": bool(footprint.get("bounded")),
            "bounded_runtime": runtime_ok,
            "summary": summary,
            "anatomy": anatomy,
            "grids": immutable_grids,
        }

    total_layers = int(anatomy.get("total_layers", 0))
    core_layers = int(anatomy.get("core_layers", total_layers))
    mtp_layers = int(anatomy.get("mtp_layers", 0))
    mtp_layer_indices = list(anatomy.get("mtp_layer_indices", []))
    deltanet_layers = int(anatomy.get("deltanet_layers", 0))
    sparse_layers = int(anatomy.get("sparse_attention_layers", 0))
    experts = anatomy.get("routed_experts")
    top_k = int(anatomy.get("top_k", QWEN4_TOP_K) or QWEN4_TOP_K)
    expected_delta = int(
        anatomy.get(
            "expected_deltanet_layers",
            sum(1 for idx in range(core_layers) if (idx % 4) != 3),
        )
    )
    expected_sparse = int(
        anatomy.get(
            "expected_sparse_attention_layers",
            core_layers - expected_delta,
        )
    )
    layer_ok = bool(
        deltanet_layers == expected_delta
        and sparse_layers == expected_sparse
        and (
            core_layers != QWEN4_TOTAL_LAYERS
            or (
                deltanet_layers == QWEN4_DELTANET_LAYERS
                and sparse_layers == QWEN4_SPARSE_ATTN_LAYERS
            )
        )
    )
    core_expert_tensors = int(
        anatomy.get(
            "core_expert_packed_tensors",
            anatomy.get("expert_iq3_xxs_tensors", 0),
        )
    )
    experts_ok = bool(
        isinstance(experts, int)
        and experts > 0
        and core_expert_tensors >= 3 * core_layers
        and (core_layers != QWEN4_TOTAL_LAYERS or experts == QWEN4_ROUTED_EXPERTS)
    )
    valid = bool(
        anatomy.get("valid")
        and layer_ok
        and experts_ok
        and immutable_grids.get("immutable")
        and immutable_grids.get("verified")
        and not immutable_grids.get("kernel_mismatches")
        and runtime_ok
        and header_bounded
    )

    layer_counts = {
        "total": total_layers,
        "total_layers": total_layers,
        "core_layers": core_layers,
        "core_layer_count": core_layers,
        "mtp_layers": mtp_layers,
        "mtp_layer_count": mtp_layers,
        "mtp_layer_indices": mtp_layer_indices,
        "deltanet": deltanet_layers,
        "deltanet_layers": deltanet_layers,
        "sparse_attention": sparse_layers,
        "sparse_attention_layers": sparse_layers,
        "sparse_attn": sparse_layers,
        "expected_total": core_layers,
        "expected_core_layers": core_layers,
        "expected_deltanet": expected_delta,
        "expected_sparse_attention": expected_sparse,
        "valid": layer_ok,
    }

    return {
        "schema": "qwen4.inspect_tensors.v1",
        "package_version": __version__,
        "mode": mode,
        "dry_run": bool(mode == "dry-run"),
        "path": reader.path,
        "valid": valid,
        "anatomy_valid": bool(anatomy.get("valid")),
        "format": anatomy.get("format", "qwen4_model"),
        "architecture": anatomy.get("architecture"),
        "is_qwen4exp": bool(anatomy.get("is_qwen4exp")),
        "total_layers": total_layers,
        "core_layers": core_layers,
        "core_layer_count": core_layers,
        "mtp_layers": mtp_layers,
        "mtp_layer_count": mtp_layers,
        "mtp_layer_indices": mtp_layer_indices,
        "deltanet_layers": deltanet_layers,
        "sparse_attention_layers": sparse_layers,
        "routed_experts": experts,
        "experts": experts,
        "top_k": top_k,
        "block_size": anatomy.get("block_size", QWEN4_BLOCK_SIZE),
        "heterogeneous_expert_quant": bool(
            anatomy.get("heterogeneous_expert_quant")
        ),
        "expert_quant_types": dict(anatomy.get("expert_quant_types", {})),
        "core_expert_quant_types": dict(anatomy.get("core_expert_quant_types", {})),
        "expert_packed_tensors": int(anatomy.get("expert_packed_tensors", 0)),
        "core_expert_packed_tensors": core_expert_tensors,
        "layer_counts": layer_counts,
        "layers": layer_counts,
        "quant_types": quant_audit["counts"],
        "quant_type_bytes": quant_audit["bytes"],
        "quant_audit": quant_audit,
        "immutable_grids": immutable_grids,
        "footprint": footprint,
        "runtime": {
            "elapsed_ms": round(float(elapsed_ms), 3),
            "bounded_runtime": runtime_ok,
            "bounded_runtime_ms": 5000.0,
        },
        "elapsed_ms": round(float(elapsed_ms), 3),
        "bounded": bool(runtime_ok and header_bounded),
        "file_bounded": bool(footprint.get("bounded")),
        "bounded_runtime": runtime_ok,
        "summary": summary,
        "anatomy": anatomy,
        "grids": immutable_grids,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect Qwen4 GGUF tensors, anatomy, grid immutability, and footprint."
    )
    parser.add_argument("--dry-run", action="store_true", help="build and audit a bounded synthetic GGUF")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--input", "--gguf", dest="input_path", default=None, help="inspect an existing GGUF file")
    parser.add_argument("--layers", type=int, default=QWEN4_TOTAL_LAYERS, help="synthetic layer count")
    parser.add_argument("--experts", type=int, default=QWEN4_ROUTED_EXPERTS, help="synthetic routed expert count")
    parser.add_argument("--seed", type=int, default=0, help="synthetic random seed")
    parser.add_argument("--no-tiny", action="store_true", help="use wider synthetic tensor shapes")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    started = time.perf_counter()
    if args.input_path and not args.dry_run:
        try:
            with GGUFReader(args.input_path) as reader:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                payload = inspect_reader(reader, elapsed_ms=elapsed_ms, mode="inspect")
        except (OSError, ValueError) as exc:
            if args.json:
                print(
                    json.dumps(
                        {"schema": "qwen4.inspect_tensors.v1", "valid": False, "error": str(exc)},
                        indent=2,
                        sort_keys=True,
                    )
                )
            else:
                print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"inspect: valid={payload['valid']} layers={payload['total_layers']} "
                f"delta={payload['deltanet_layers']} sparse={payload['sparse_attention_layers']} "
                f"experts={payload['routed_experts']} file_bytes={payload['footprint']['file_bytes']}"
            )
        return 0 if payload["valid"] else 1

    if not args.dry_run and not args.input_path:
        if args.json:
            print(
                json.dumps(
                    {
                        "schema": "qwen4.inspect_tensors.v1",
                        "valid": False,
                        "error": "--dry-run or --input is required",
                    }
                )
            )
        else:
            print("error: --dry-run or --input is required", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="qwen4_inspect_") as tmpdir:
        path = Path(tmpdir) / "synthetic_qwen4.gguf"
        build_synthetic_qwen4_gguf(
            path,
            layer_count=args.layers,
            experts=args.experts,
            tiny=not args.no_tiny,
            seed=args.seed,
        )
        with GGUFReader(path) as reader:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            payload = inspect_reader(reader, elapsed_ms=elapsed_ms, mode="dry-run")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"dry-run: valid={payload['valid']} layers={payload['total_layers']} "
            f"delta={payload['deltanet_layers']} sparse={payload['sparse_attention_layers']} "
            f"experts={payload['routed_experts']} file_bytes={payload['footprint']['file_bytes']} "
            f"elapsed_ms={payload['elapsed_ms']} bounded={payload['bounded']}"
        )
    # --dry-run smoke tests always exit 0 with metrics.
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
