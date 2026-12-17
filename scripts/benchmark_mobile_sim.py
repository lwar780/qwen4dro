#!/usr/bin/env python3
"""Xiaomi 15 mobile performance simulator for Qwen4 Hybrid Block-Diffusion.

Models the per-token bandwidth, VTCM tile fit, UFS streaming pressure,
speculative block-diffusion speedup, and 12 GB RAM footprint of the compressed
Qwen4 mobile package on a Xiaomi 15 (Snapdragon 8 Elite / Hexagon v79).

Outputs Markdown tables + JSON, writes/append to ``--summary-file`` and/or
``$GITHUB_STEP_SUMMARY``, and works with either a mobile manifest produced by
``qwen4_diffusion.export.mobile_pack`` or built-in reference defaults.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# sys.path bootstrap so `python scripts/benchmark_mobile_sim.py` can import
# sibling package modules when invoked directly from the repo.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Hardware constants (Xiaomi 15 / Snapdragon 8 Elite / Hexagon v79)
# ---------------------------------------------------------------------------

XIAOMI15: Dict[str, Any] = {
    "device": "Xiaomi 15",
    "soc": "Snapdragon 8 Elite",
    "npu": "Hexagon v79",
    "ram_bytes": 12 * 1024 * 1024 * 1024,
    "ram_gb": 12.0,
    "lpddr5x_bandwidth_gbps": 68.3,
    "lpddr5x_bandwidth_bytes_per_s": 68.3e9,
    "vtcm_bytes": 8 * 1024 * 1024,
    "vtcm_mb": 8.0,
    "ufs4_bandwidth_gbps": 4.2,
    "ufs4_bandwidth_bytes_per_s": 4.2e9,
    "ufs_alignment": 4096,
    "page_bytes": 4096,
    "cacheline_bytes": 64,
    "block_size": 16,
}

DEFAULT_QUANTIZATION: Dict[str, Dict[str, int]] = {
    "Q4_0": {"block_bytes": 18, "block_weights": 32},
    "Q8_0": {"block_bytes": 34, "block_weights": 32},
    "IQ3_XXS": {"block_bytes": 98, "block_weights": 256},
    "IQ4_XS": {"block_bytes": 136, "block_weights": 256},
    "IQ2_S": {"block_bytes": 82, "block_weights": 256},
}

# Reference defaults mirror the full Qwen4Config remote-memory shape.
DEFAULT_PARAMS: Dict[str, Any] = {
    "num_hidden_layers": 40,
    "deltanet_layers": 30,
    "sparse_attention_layers": 10,
    "hidden_size": 2048,
    "block_size": 16,
    "num_routed_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "deltanet_num_heads": 16,
    "deltanet_key_dim": 128,
    "deltanet_value_dim": 128,
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_bytes": 82 * 1024 * 1024,
    "ple_table_bytes": 21_760_000_000,
    "ple_row_bytes": 4096,
    "ple_cache_bytes": 512 * 1024 * 1024,
    "quantization": dict(DEFAULT_QUANTIZATION),
}


# ---------------------------------------------------------------------------
# Manifest parsing
# ---------------------------------------------------------------------------


def _int_value(value: Any, default: int) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _float_value(value: Any, default: float) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _merge_quantization(manifest: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    merged = {key: dict(value) for key, value in DEFAULT_QUANTIZATION.items()}
    raw = manifest.get("quant_block_sizes")
    if isinstance(raw, dict):
        for name, info in raw.items():
            if not isinstance(info, dict):
                continue
            key = str(name).upper()
            target = merged.setdefault(key, {"block_bytes": 0, "block_weights": 0})
            if "block_bytes" in info:
                target["block_bytes"] = _int_value(info["block_bytes"], target["block_bytes"])
            if "block_weights" in info:
                target["block_weights"] = _int_value(
                    info["block_weights"], target["block_weights"]
                )
    return merged


def _extract_params(
    manifest: Optional[Dict[str, Any]]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    params: Dict[str, Any] = {
        key: value for key, value in DEFAULT_PARAMS.items()
    }
    params["quantization"] = dict(DEFAULT_QUANTIZATION)
    provenance: Dict[str, Any] = {
        "source": "reference_defaults",
        "manifest_fields": [],
    }
    if not isinstance(manifest, dict):
        return params, provenance

    provenance["source"] = "manifest"
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    routed = (
        manifest.get("routed_experts")
        if isinstance(manifest.get("routed_experts"), dict)
        else {}
    )
    ple = manifest.get("ple") if isinstance(manifest.get("ple"), dict) else {}
    lora = manifest.get("lora") if isinstance(manifest.get("lora"), dict) else {}

    def pick_int(keys: Sequence[str], default: int, *extra_sources: Dict[str, Any]) -> int:
        for source in (config, manifest) + extra_sources:
            if not isinstance(source, dict):
                continue
            for key in keys:
                if key not in source or source[key] is None:
                    continue
                try:
                    return int(source[key])
                except (TypeError, ValueError):
                    continue
        return int(default)

    def pick_float(keys: Sequence[str], default: float, *extra_sources: Dict[str, Any]) -> float:
        for source in (config, manifest) + extra_sources:
            if not isinstance(source, dict):
                continue
            for key in keys:
                if key not in source or source[key] is None:
                    continue
                try:
                    return float(source[key])
                except (TypeError, ValueError):
                    continue
        return float(default)

    layers_list = manifest.get("layers") if isinstance(manifest.get("layers"), list) else []
    layer_count_default = len(layers_list) if layers_list else DEFAULT_PARAMS["num_hidden_layers"]
    params["num_hidden_layers"] = pick_int(
        ["num_hidden_layers", "total_layers", "layer_count"],
        layer_count_default,
        routed,
    )
    params["num_routed_experts"] = pick_int(
        ["num_routed_experts", "experts_per_layer", "routed_experts", "n_experts"],
        DEFAULT_PARAMS["num_routed_experts"],
        routed,
    )
    params["num_experts_per_tok"] = pick_int(
        ["num_experts_per_tok", "top_k"],
        DEFAULT_PARAMS["num_experts_per_tok"],
        routed,
    )
    params["hidden_size"] = pick_int(
        ["hidden_size", "n_embd"], DEFAULT_PARAMS["hidden_size"]
    )
    params["block_size"] = pick_int(
        ["block_size", "block_tokens"], DEFAULT_PARAMS["block_size"]
    )
    params["moe_intermediate_size"] = pick_int(
        ["moe_intermediate_size"], DEFAULT_PARAMS["moe_intermediate_size"]
    )
    params["shared_expert_intermediate_size"] = pick_int(
        ["shared_expert_intermediate_size"],
        DEFAULT_PARAMS["shared_expert_intermediate_size"],
    )
    params["num_attention_heads"] = pick_int(
        ["num_attention_heads"], DEFAULT_PARAMS["num_attention_heads"]
    )
    params["num_key_value_heads"] = pick_int(
        ["num_key_value_heads"], DEFAULT_PARAMS["num_key_value_heads"]
    )
    params["head_dim"] = pick_int(["head_dim"], DEFAULT_PARAMS["head_dim"])
    params["deltanet_num_heads"] = pick_int(
        ["deltanet_num_heads"], DEFAULT_PARAMS["deltanet_num_heads"]
    )
    params["deltanet_key_dim"] = pick_int(
        ["deltanet_key_dim"], DEFAULT_PARAMS["deltanet_key_dim"]
    )
    params["deltanet_value_dim"] = pick_int(
        ["deltanet_value_dim"], DEFAULT_PARAMS["deltanet_value_dim"]
    )
    params["lora_rank"] = pick_int(["lora_rank"], DEFAULT_PARAMS["lora_rank"])
    params["lora_alpha"] = pick_int(["lora_alpha"], DEFAULT_PARAMS["lora_alpha"])

    sparse_count = 0
    deltanet_count = 0
    if layers_list:
        for entry in layers_list:
            if isinstance(entry, dict):
                kind = str(entry.get("kind", "")).lower()
                if kind == "sparse_attention":
                    sparse_count += 1
                elif kind == "deltanet":
                    deltanet_count += 1
    if sparse_count and deltanet_count:
        params["sparse_attention_layers"] = sparse_count
        params["deltanet_layers"] = deltanet_count
    else:
        params["sparse_attention_layers"] = pick_int(
            ["num_sparse_attention_layers", "sparse_attn_layers", "sparse_attention_layers"],
            DEFAULT_PARAMS["sparse_attention_layers"],
        )
        params["deltanet_layers"] = pick_int(
            ["num_deltanet_layers", "deltanet_layers"],
            max(0, params["num_hidden_layers"] - params["sparse_attention_layers"]),
        )

    params["lora_bytes"] = pick_int(
        [
            "q4_0_lora_file_bytes",
            "lora_bytes",
            "q4_0_lora_tensor_bytes",
            "quantized_lora_bytes",
        ],
        DEFAULT_PARAMS["lora_bytes"],
        lora,
    )
    params["lora_file_bytes"] = pick_int(
        ["q4_0_lora_file_bytes", "lora_bytes", "file_bytes"],
        params["lora_bytes"],
        lora,
    )
    params["lora_tensor_bytes"] = pick_int(
        ["q4_0_lora_tensor_bytes", "quantized_lora_bytes", "tensor_bytes"],
        params["lora_bytes"],
        lora,
    )
    params["ple_table_bytes"] = pick_int(
        ["ple_table_bytes", "table_bytes"], DEFAULT_PARAMS["ple_table_bytes"], ple
    )
    params["ple_row_bytes"] = pick_int(
        ["ple_row_bytes", "row_bytes"], DEFAULT_PARAMS["ple_row_bytes"], ple
    )
    params["ple_cache_bytes"] = pick_int(
        ["ple_cache_bytes", "cache_bytes"],
        DEFAULT_PARAMS["ple_cache_bytes"],
        ple,
    )
    params["quantization"] = _merge_quantization(manifest)
    provenance["manifest_fields"] = sorted(
        str(key)
        for key in (
            "version",
            "layers",
            "routed_experts",
            "iq4_xs_tensor_count",
            "iq2_s_tensor_count",
            "ple_table_bytes",
            "lora_bytes",
        )
        if key in manifest
    )
    return params, provenance


def _manifest_audit(
    manifest: Optional[Dict[str, Any]], params: Dict[str, Any]
) -> Dict[str, Any]:
    if not isinstance(manifest, dict):
        return {"manifest_present": False, "checks": {}}
    layers = int(params["num_hidden_layers"])
    experts = int(params["num_routed_experts"])
    sparse_layers = int(params["sparse_attention_layers"])
    deltanet_layers = int(params["deltanet_layers"])
    checks: Dict[str, Any] = {}
    expected_iq2 = layers * experts * 3
    if "iq2_s_tensor_count" in manifest:
        actual = _int_value(manifest.get("iq2_s_tensor_count"), -1)
        checks["iq2_s_tensor_count"] = {
            "actual": actual,
            "expected": expected_iq2,
            "ok": actual == expected_iq2,
        }
    expected_iq4 = deltanet_layers * 4 + sparse_layers * 8
    if "iq4_xs_tensor_count" in manifest:
        actual = _int_value(manifest.get("iq4_xs_tensor_count"), -1)
        checks["iq4_xs_tensor_count"] = {
            "actual": actual,
            "expected": expected_iq4,
            "ok": actual == expected_iq4,
        }
    if isinstance(manifest.get("layers"), list):
        checks["layers"] = {
            "actual": len(manifest["layers"]),
            "expected": layers,
            "ok": len(manifest["layers"]) == layers,
        }
    manifest_sha_ok = None
    if "sha256" in manifest:
        payload = {key: value for key, value in manifest.items() if key != "sha256"}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        import hashlib

        manifest_sha_ok = hashlib.sha256(canonical).hexdigest() == manifest.get("sha256")
    checks["sha256_valid"] = manifest_sha_ok
    return {
        "manifest_present": True,
        "checks": checks,
        "all_ok": all(
            bool(item.get("ok"))
            for item in checks.values()
            if isinstance(item, dict)
        ),
    }


# ---------------------------------------------------------------------------
# Simulation model
# ---------------------------------------------------------------------------


def _quant_entry(
    quantization: Dict[str, Dict[str, int]], name: str
) -> Tuple[int, int]:
    entry = quantization.get(name.upper(), DEFAULT_QUANTIZATION[name.upper()])
    block_bytes = max(1, _int_value(entry.get("block_bytes"), 1))
    block_weights = max(1, _int_value(entry.get("block_weights"), 1))
    return block_bytes, block_weights


def _blocks_for(weights: int, block_weights: int) -> int:
    return max(1, int(math.ceil(max(0, int(weights)) / float(block_weights))))


def simulate(
    params: Dict[str, Any],
    *,
    acceptance: float = 0.72,
    efficiency: float = 0.6,
    passes: int = 2,
    ple_rows_per_token: float = 1.0,
    context_tokens: int = 4096,
    power_budget_w: float = 8.0,
    thermal_time_constant_s: float = 45.0,
    thermal_resistance_c_per_w: float = 3.0,
    ambient_c: float = 25.0,
    max_skin_c: float = 45.0,
    throttle_floor: float = 0.35,
    duty_cycle: float = 1.0,
    adaptive_passes: bool = False,
) -> Dict[str, Any]:
    if not (0.0 <= acceptance <= 1.0):
        raise ValueError(f"acceptance must be in [0, 1]; got {acceptance}")
    if not (0.0 < efficiency <= 1.0):
        raise ValueError(f"efficiency must be in (0, 1]; got {efficiency}")
    if int(passes) < 1:
        raise ValueError(f"passes must be >= 1; got {passes}")
    if not math.isfinite(float(power_budget_w)) or float(power_budget_w) <= 0.0:
        raise ValueError(f"power_budget_w must be finite and > 0; got {power_budget_w}")
    if not math.isfinite(float(thermal_time_constant_s)) or float(thermal_time_constant_s) <= 0.0:
        raise ValueError(
            f"thermal_time_constant_s must be finite and > 0; got {thermal_time_constant_s}"
        )
    if not math.isfinite(float(thermal_resistance_c_per_w)) or float(thermal_resistance_c_per_w) <= 0.0:
        raise ValueError(
            f"thermal_resistance_c_per_w must be finite and > 0; got {thermal_resistance_c_per_w}"
        )
    if not math.isfinite(float(ambient_c)) or not math.isfinite(float(max_skin_c)):
        raise ValueError("ambient_c and max_skin_c must be finite")
    if float(max_skin_c) <= float(ambient_c):
        raise ValueError(
            f"max_skin_c ({max_skin_c}) must be greater than ambient_c ({ambient_c})"
        )
    if not math.isfinite(float(throttle_floor)) or not (0.0 < float(throttle_floor) <= 1.0):
        raise ValueError(f"throttle_floor must be in (0, 1]; got {throttle_floor}")
    if not math.isfinite(float(duty_cycle)) or not (0.0 < float(duty_cycle) <= 1.0):
        raise ValueError(f"duty_cycle must be in (0, 1]; got {duty_cycle}")

    quantization = params.get("quantization", DEFAULT_QUANTIZATION)
    iq2_bytes, iq2_weights = _quant_entry(quantization, "IQ2_S")
    iq4_bytes, iq4_weights = _quant_entry(quantization, "IQ4_XS")

    layers = int(params["num_hidden_layers"])
    hidden = int(params["hidden_size"])
    experts = int(params["num_routed_experts"])
    top_k = int(params["num_experts_per_tok"])
    moe_inter = int(params["moe_intermediate_size"])
    shared_inter = int(params["shared_expert_intermediate_size"])
    heads = int(params["num_attention_heads"])
    kv_heads = int(params["num_key_value_heads"])
    head_dim = int(params["head_dim"])
    sparse_layers = int(params["sparse_attention_layers"])
    deltanet_layers = int(params["deltanet_layers"])
    dn_heads = int(params["deltanet_num_heads"])
    dn_key_dim = int(params["deltanet_key_dim"])
    dn_value_dim = int(params["deltanet_value_dim"])
    block_size = max(1, int(params["block_size"]))
    lora_bytes = int(params.get("lora_file_bytes", params.get("lora_bytes", 0)))
    ple_row_bytes = int(params["ple_row_bytes"])
    ple_table_bytes = int(params["ple_table_bytes"])
    ple_cache_bytes = int(params["ple_cache_bytes"])

    # --- Routed experts (active top-k, IQ2_S) -----------------------------
    expert_weights_per_matrix = moe_inter * hidden
    expert_blocks_per_matrix = _blocks_for(expert_weights_per_matrix, iq2_weights)
    routed_bytes = (
        layers * top_k * 3 * expert_blocks_per_matrix * iq2_bytes
    )

    # --- Shared experts (always active, IQ4_XS) ---------------------------
    shared_blocks_per_matrix = _blocks_for(shared_inter * hidden, iq4_weights)
    shared_bytes = layers * 3 * shared_blocks_per_matrix * iq4_bytes

    # --- Sparse attention dense estimate (IQ4_XS) -------------------------
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim
    attention_weights_per_layer = (
        hidden * q_out + 2 * hidden * kv_out + q_out * hidden
    )
    attention_blocks_per_layer = _blocks_for(attention_weights_per_layer, iq4_weights)
    attention_bytes = sparse_layers * attention_blocks_per_layer * iq4_bytes

    # --- DeltaNet dense estimate (IQ4_XS) ---------------------------------
    dn_out = dn_heads * dn_key_dim
    dn_val = dn_heads * dn_value_dim
    deltanet_weights_per_layer = hidden * (3 * dn_out + dn_val)
    deltanet_blocks_per_layer = _blocks_for(deltanet_weights_per_layer, iq4_weights)
    deltanet_bytes = deltanet_layers * deltanet_blocks_per_layer * iq4_bytes

    # --- Router dense estimate (IQ4_XS) -----------------------------------
    router_weights_per_layer = hidden * experts
    router_blocks_per_layer = _blocks_for(router_weights_per_layer, iq4_weights)
    router_bytes = layers * router_blocks_per_layer * iq4_bytes

    # --- LoRA Q4_0 adapter bytes + PLE page rows --------------------------
    lora_bytes_per_token = int(lora_bytes)
    ple_bytes = int(round(float(ple_rows_per_token) * float(ple_row_bytes)))
    total_bytes = (
        routed_bytes
        + shared_bytes
        + attention_bytes
        + deltanet_bytes
        + router_bytes
        + lora_bytes_per_token
        + ple_bytes
    )

    # --- VTCM tile fit -----------------------------------------------------
    single_expert_tile = 3 * expert_blocks_per_matrix * iq2_bytes
    vtcm_tile_bytes = top_k * single_expert_tile
    vtcm_capacity = int(XIAOMI15["vtcm_bytes"])
    vtcm_tiling_factor = max(1, int(math.ceil(vtcm_tile_bytes / float(vtcm_capacity))))
    vtcm_fit = bool(vtcm_tile_bytes <= vtcm_capacity)
    vtcm_utilization = float(vtcm_tile_bytes) / float(vtcm_capacity)

    # --- LPDDR5X dense bandwidth throughput -------------------------------
    lpddr_bw = float(XIAOMI15["lpddr5x_bandwidth_bytes_per_s"])
    dense_theoretical_tps = lpddr_bw / max(1.0, float(total_bytes))
    effective_dense_tps = dense_theoretical_tps * float(efficiency)

    # --- UFS 4.0 PLE streaming --------------------------------------------
    ufs_bw = float(XIAOMI15["ufs4_bandwidth_bytes_per_s"])
    ple_stream_time_s = float(ple_table_bytes) / ufs_bw
    ple_stream_time_per_token_s = float(ple_bytes) / ufs_bw
    ufs_bound_tps = ufs_bw / max(1.0, float(ple_bytes))

    # --- Speculative block-diffusion speedup ------------------------------
    effective_tokens_per_block = 1.0 + (block_size - 1) * float(acceptance)
    speculative_speedup = effective_tokens_per_block / float(max(1, int(passes)))
    final_theoretical_tps = dense_theoretical_tps * speculative_speedup
    final_mobile_tps = effective_dense_tps * speculative_speedup
    ufs_constrained = bool(final_mobile_tps > ufs_bound_tps)
    if ufs_constrained:
        final_mobile_tps = ufs_bound_tps
    ple_required_bw = float(ple_bytes) * float(final_mobile_tps)
    ple_required_bw_gbps = ple_required_bw / 1e9
    ple_ufs_utilization = ple_required_bw / ufs_bw

    # --- 12 GB RAM footprint ----------------------------------------------
    experts_ram = layers * experts * 3 * expert_blocks_per_matrix * iq2_bytes
    shared_ram = layers * 3 * shared_blocks_per_matrix * iq4_bytes
    attention_ram = sparse_layers * attention_blocks_per_layer * iq4_bytes
    deltanet_ram = deltanet_layers * deltanet_blocks_per_layer * iq4_bytes
    router_ram = layers * router_blocks_per_layer * iq4_bytes
    kv_cache_bytes = sparse_layers * 2 * kv_out * 2 * max(0, int(context_tokens))
    deltanet_state_bytes = deltanet_layers * 2 * dn_out * 4
    ram_total = (
        experts_ram
        + shared_ram
        + attention_ram
        + deltanet_ram
        + router_ram
        + lora_bytes_per_token
        + ple_cache_bytes
        + kv_cache_bytes
        + deltanet_state_bytes
    )
    ram_budget = int(XIAOMI15["ram_bytes"])
    ram_fit = bool(ram_total <= ram_budget)
    ram_utilization = float(ram_total) / float(ram_budget)

    breakdown = {
        "routed_experts": int(routed_bytes),
        "shared_experts": int(shared_bytes),
        "attention": int(attention_bytes),
        "deltanet": int(deltanet_bytes),
        "router": int(router_bytes),
        "lora": int(lora_bytes_per_token),
        "ple": int(ple_bytes),
    }
    ram_footprint = {
        "experts_bytes": int(experts_ram),
        "shared_experts_bytes": int(shared_ram),
        "attention_bytes": int(attention_ram),
        "deltanet_bytes": int(deltanet_ram),
        "router_bytes": int(router_ram),
        "lora_bytes": int(lora_bytes_per_token),
        "ple_cache_bytes": int(ple_cache_bytes),
        "kv_cache_bytes": int(kv_cache_bytes),
        "deltanet_state_bytes": int(deltanet_state_bytes),
        "total_bytes": int(ram_total),
        "budget_bytes": int(ram_budget),
        "utilization": float(ram_utilization),
        "fit": bool(ram_fit),
    }

    # --- Thermal throttling model (exponential RC package/skin) ------------
    power_budget_w = float(power_budget_w)
    thermal_time_constant_s = float(thermal_time_constant_s)
    thermal_resistance_c_per_w = float(thermal_resistance_c_per_w)
    ambient_c = float(ambient_c)
    max_skin_c = float(max_skin_c)
    throttle_floor = float(throttle_floor)
    duty_cycle = float(duty_cycle)
    adaptive_passes_enabled = bool(adaptive_passes)

    burst_tokens_per_s = float(final_mobile_tps)
    average_active_power_w = power_budget_w * duty_cycle
    thermal_delta_c = max_skin_c - ambient_c
    thermal_sustainable_power_w = max(
        0.0, thermal_delta_c / thermal_resistance_c_per_w
    )
    burst_equilibrium_skin_c = (
        ambient_c + average_active_power_w * thermal_resistance_c_per_w
    )
    burst_equilibrium_rise_c = average_active_power_w * thermal_resistance_c_per_w
    throttle_occurs = bool(burst_equilibrium_rise_c > thermal_delta_c)
    if throttle_occurs and burst_equilibrium_rise_c > 0.0:
        fraction = min(
            max(thermal_delta_c / burst_equilibrium_rise_c, 0.0),
            1.0 - 1e-12,
        )
        time_to_throttle_s: Optional[float] = float(
            -thermal_time_constant_s * math.log(1.0 - fraction)
        )
        time_to_throttle_display = f"{time_to_throttle_s:.2f} s"
    else:
        time_to_throttle_s = None
        time_to_throttle_display = "never (equilibrium <= max skin)"
    if average_active_power_w > 0.0:
        raw_throttle_factor = min(
            1.0, thermal_sustainable_power_w / average_active_power_w
        )
    else:
        raw_throttle_factor = 1.0
    throttle_factor = min(
        1.0, max(throttle_floor, raw_throttle_factor)
    )
    steady_state_power_w = average_active_power_w * throttle_factor
    steady_state_skin_c = (
        ambient_c + steady_state_power_w * thermal_resistance_c_per_w
    )
    sustained_tokens_per_s = burst_tokens_per_s * duty_cycle * throttle_factor
    burst_energy_per_token_mj = (
        (power_budget_w / burst_tokens_per_s * 1000.0)
        if burst_tokens_per_s > 0.0
        else 0.0
    )
    sustained_energy_per_token_mj = (
        (steady_state_power_w / sustained_tokens_per_s * 1000.0)
        if sustained_tokens_per_s > 0.0
        else 0.0
    )
    thermal_limit_respected = bool(steady_state_skin_c <= max_skin_c + 1e-6)
    temp_margin_c = float(max_skin_c - steady_state_skin_c)

    vtcm_bottleneck = bool((not vtcm_fit) or vtcm_tiling_factor > 1)
    thermal_bottleneck = bool(
        throttle_occurs and (raw_throttle_factor < 1.0 or not thermal_limit_respected)
    )
    if thermal_bottleneck:
        dominant_bottleneck = "thermal"
    elif vtcm_bottleneck:
        dominant_bottleneck = "vtcm_tiling"
    elif ufs_constrained:
        dominant_bottleneck = "ufs_ple_streaming"
    else:
        dominant_bottleneck = "lpddr_bandwidth"
    bottleneck = {
        "vtcm_tile_fit": bool(vtcm_fit),
        "vtcm_tiling_factor": int(vtcm_tiling_factor),
        "vtcm_utilization": float(vtcm_utilization),
        "vtcm_headroom_bytes": int(vtcm_capacity - vtcm_tile_bytes),
        "vtcm_bottleneck": bool(vtcm_bottleneck),
        "vtcm_remains_bottleneck": bool(vtcm_bottleneck and not thermal_bottleneck),
        "bandwidth_bottleneck": bool(
            dominant_bottleneck == "lpddr_bandwidth"
        ),
        "thermal_bottleneck": bool(thermal_bottleneck),
        "ufs_bottleneck": bool(ufs_constrained),
        "dominant_bottleneck": dominant_bottleneck,
        "thermal_vs_vtcm": (
            "thermal" if thermal_bottleneck
            else ("vtcm" if vtcm_bottleneck else "bandwidth")
        ),
        "note": (
            "8 MiB VTCM tile "
            + ("fits" if vtcm_fit else "does not fit")
            + f" (utilization {vtcm_utilization * 100.0:.2f}%, tiling factor "
            + f"{vtcm_tiling_factor}); dominant limiter is {dominant_bottleneck}."
        ),
    }

    # --- Smart-engineering mitigation model --------------------------------
    thermal_tight = bool(
        throttle_occurs
        or (
            thermal_sustainable_power_w > 0.0
            and average_active_power_w / thermal_sustainable_power_w > 0.85
        )
        or not thermal_limit_respected
    )
    acceptance_high = bool(float(acceptance) >= 0.6)
    recommended_adaptive_passes = (
        1
        if int(passes) > 1 and (thermal_tight or acceptance_high)
        else int(passes)
    )
    applied_adaptive_passes = (
        1
        if adaptive_passes_enabled and recommended_adaptive_passes < int(passes)
        else int(passes)
    )
    adaptive_recommended = bool(recommended_adaptive_passes < int(passes))
    adaptive_gain = (
        float(passes) / float(recommended_adaptive_passes)
        if adaptive_recommended
        else 1.0
    )
    adaptive_flag_gain = (
        float(passes) / float(applied_adaptive_passes)
        if adaptive_passes_enabled and applied_adaptive_passes < int(passes)
        else 1.0
    )

    mit_adaptive = {
        "name": "adaptive_denoise_passes",
        "description": (
            "Use 1 denoise pass when thermal/budget pressure is high or draft "
            f"acceptance >= 0.6 (baseline={passes}, recommended="
            f"{recommended_adaptive_passes}, applied={applied_adaptive_passes})."
        ),
        "recommended": bool(adaptive_recommended),
        "flag_enabled": bool(adaptive_passes_enabled),
        "enabled": bool(adaptive_recommended),
        "estimated_gain_factor": float(adaptive_gain),
        "flag_gain_factor": float(adaptive_flag_gain),
        "estimated_recovered_tokens_per_s": float(
            sustained_tokens_per_s * adaptive_gain
        ),
        "estimated_recovered_energy_per_token_mj": float(
            sustained_energy_per_token_mj / adaptive_gain
            if adaptive_gain > 0.0
            else sustained_energy_per_token_mj
        ),
        "details": {
            "baseline_passes": int(passes),
            "recommended_passes": int(recommended_adaptive_passes),
            "applied_passes": int(applied_adaptive_passes),
            "thermal_tight": bool(thermal_tight),
            "acceptance_high": bool(acceptance_high),
        },
    }

    routed_share = float(routed_bytes) / max(1.0, float(total_bytes))
    hot_set_hit_rate = 0.35
    expert_reduction = min(0.90, hot_set_hit_rate * routed_share)
    expert_gain = 1.0 / max(1e-9, 1.0 - expert_reduction)
    mit_expert_cache = {
        "name": "expert_hot_set_caching_lru",
        "description": (
            "Pin a routed-expert hot set in LPDDR/VTCM with LRU replacement; "
            f"estimated {hot_set_hit_rate * 100.0:.0f}% hit rate saves "
            f"{expert_reduction * 100.0:.2f}% of per-token expert traffic."
        ),
        "recommended": bool(routed_share > 0.0 and expert_gain > 1.0),
        "flag_enabled": False,
        "enabled": bool(routed_share > 0.0 and expert_gain > 1.0),
        "estimated_gain_factor": float(expert_gain),
        "flag_gain_factor": 1.0,
        "estimated_recovered_tokens_per_s": float(
            sustained_tokens_per_s * expert_gain
        ),
        "estimated_recovered_energy_per_token_mj": float(
            sustained_energy_per_token_mj / expert_gain
        ),
        "details": {
            "hot_set_hit_rate": float(hot_set_hit_rate),
            "routed_bytes_share": float(routed_share),
            "traffic_reduction_fraction": float(expert_reduction),
        },
    }

    ple_share = float(ple_bytes) / max(1.0, float(total_bytes))
    ple_cache_hit_rate = 0.70
    ple_prefetch_overlap = 0.80
    ple_effective_reduction = 0.02 if ple_cache_bytes > 0 else 0.0
    ple_gain = 1.0 / max(1e-9, 1.0 - ple_effective_reduction)
    mit_ple_cache = {
        "name": "ple_page_cache_retention_and_ufs_prefetch",
        "description": (
            "Retain hot PLE n-gram pages and overlap UFS O_DIRECT prefetch; "
            f"{ple_cache_hit_rate * 100.0:.0f}% page-cache hit retention and "
            f"{ple_prefetch_overlap * 100.0:.0f}% prefetch overlap hide "
            f"{ple_effective_reduction * 100.0:.1f}% effective stall cost."
        ),
        "recommended": bool(ple_bytes > 0 and ple_gain > 1.0),
        "flag_enabled": False,
        "enabled": bool(ple_bytes > 0 and ple_gain > 1.0),
        "estimated_gain_factor": float(ple_gain),
        "flag_gain_factor": 1.0,
        "estimated_recovered_tokens_per_s": float(
            sustained_tokens_per_s * ple_gain
        ),
        "estimated_recovered_energy_per_token_mj": float(
            sustained_energy_per_token_mj / ple_gain
        ),
        "details": {
            "ple_bytes_share": float(ple_share),
            "page_cache_hit_rate": float(ple_cache_hit_rate),
            "prefetch_overlap": float(ple_prefetch_overlap),
            "ufs_bandwidth_reduction_fraction": float(
                ple_cache_hit_rate * ple_share
            ),
            "effective_stall_reduction_fraction": float(ple_effective_reduction),
            "ple_cache_bytes": int(ple_cache_bytes),
        },
    }

    vtcm_double_buffer_reduction = (
        0.08 if (vtcm_tiling_factor > 1 or not vtcm_fit) else 0.05
    )
    vtcm_gain = 1.0 / max(1e-9, 1.0 - vtcm_double_buffer_reduction)
    mit_vtcm = {
        "name": "vtcm_double_buffer_tiling",
        "description": (
            "Double-buffer IQ2_S expert tiles in 8 MiB VTCM to overlap DMA "
            f"with Hexagon compute ({vtcm_tiling_factor}x tiling, "
            f"{vtcm_utilization * 100.0:.2f}% utilization)."
        ),
        "recommended": bool(vtcm_fit or vtcm_tiling_factor >= 1),
        "flag_enabled": False,
        "enabled": bool(vtcm_fit or vtcm_tiling_factor >= 1),
        "estimated_gain_factor": float(vtcm_gain),
        "flag_gain_factor": 1.0,
        "estimated_recovered_tokens_per_s": float(
            sustained_tokens_per_s * vtcm_gain
        ),
        "estimated_recovered_energy_per_token_mj": float(
            sustained_energy_per_token_mj / vtcm_gain
        ),
        "details": {
            "vtcm_tile_bytes": int(vtcm_tile_bytes),
            "vtcm_capacity_bytes": int(vtcm_capacity),
            "vtcm_fit": bool(vtcm_fit),
            "tiling_factor": int(vtcm_tiling_factor),
            "utilization": float(vtcm_utilization),
            "overlap_reduction_fraction": float(vtcm_double_buffer_reduction),
        },
    }

    if throttle_occurs and power_budget_w > 0.0:
        recommended_duty_cycle = min(
            1.0, max(0.01, thermal_sustainable_power_w / power_budget_w)
        )
    else:
        recommended_duty_cycle = 1.0
    recommended_duty_cycle = min(recommended_duty_cycle, duty_cycle)
    paced_average_power = power_budget_w * recommended_duty_cycle
    paced_raw_factor = (
        min(1.0, thermal_sustainable_power_w / paced_average_power)
        if paced_average_power > 0.0
        else 1.0
    )
    paced_throttle_factor = min(
        1.0, max(throttle_floor, paced_raw_factor)
    )
    paced_tokens_per_s = (
        burst_tokens_per_s * recommended_duty_cycle * paced_throttle_factor
    )
    pacing_gain = (
        paced_tokens_per_s / sustained_tokens_per_s
        if sustained_tokens_per_s > 0.0
        else 1.0
    )
    mit_duty_pacing = {
        "name": "duty_cycling_token_budget_pacing",
        "description": (
            "Pace active token windows with duty cycle "
            f"{recommended_duty_cycle:.3f} (input {duty_cycle:.3f}) to keep "
            "average power under the thermal budget and preserve burst clocks."
        ),
        "recommended": bool(throttle_occurs or duty_cycle < 1.0),
        "flag_enabled": bool(duty_cycle < 1.0),
        "enabled": bool(throttle_occurs or duty_cycle < 1.0),
        "estimated_gain_factor": float(max(1.0, pacing_gain)),
        "flag_gain_factor": float(max(1.0, pacing_gain)) if duty_cycle < 1.0 else 1.0,
        "estimated_recovered_tokens_per_s": float(paced_tokens_per_s),
        "estimated_recovered_energy_per_token_mj": float(
            steady_state_power_w / max(1e-9, paced_tokens_per_s) * 1000.0
        ),
        "details": {
            "input_duty_cycle": float(duty_cycle),
            "recommended_duty_cycle": float(recommended_duty_cycle),
            "paced_tokens_per_s": float(paced_tokens_per_s),
            "peak_burst_tokens_per_s": float(burst_tokens_per_s),
            "pacing_gain_ratio": float(pacing_gain),
        },
    }

    dvfs_power_reduction = 0.15
    dvfs_throughput_cost = 0.06
    if thermal_bottleneck:
        dvfs_gain = (1.0 - dvfs_throughput_cost) / (1.0 - dvfs_power_reduction)
    else:
        dvfs_gain = 1.0 - dvfs_throughput_cost
    mit_dvfs = {
        "name": "dvfs_and_quality_scaling",
        "description": (
            f"DVFS/quality scaling reduces SoC power {dvfs_power_reduction * 100.0:.0f}% "
            f"for {dvfs_throughput_cost * 100.0:.0f}% quality/frequency cost, "
            "recovering throughput only when thermally limited."
        ),
        "recommended": bool(thermal_bottleneck and dvfs_gain > 1.0),
        "flag_enabled": False,
        "enabled": bool(thermal_bottleneck and dvfs_gain > 1.0),
        "estimated_gain_factor": float(max(0.0, dvfs_gain)),
        "flag_gain_factor": 1.0,
        "estimated_recovered_tokens_per_s": float(
            sustained_tokens_per_s * max(0.0, dvfs_gain)
        ),
        "estimated_recovered_energy_per_token_mj": float(
            sustained_energy_per_token_mj / dvfs_gain
            if dvfs_gain > 0.0
            else sustained_energy_per_token_mj
        ),
        "details": {
            "power_reduction_fraction": float(dvfs_power_reduction),
            "throughput_cost_fraction": float(dvfs_throughput_cost),
            "thermal_limited": bool(thermal_bottleneck),
        },
    }

    offload_power_reduction = 0.04
    offload_throughput_cost = 0.01
    if thermal_bottleneck:
        offload_gain = (1.0 - offload_throughput_cost) / (1.0 - offload_power_reduction)
    else:
        offload_gain = 1.0 - offload_throughput_cost
    mit_offload = {
        "name": "offload_non_critical_work",
        "description": (
            "Move PLE prefetch, telemetry, and scheduler work to Hexagon DSP/"
            f"low-power cores: {offload_power_reduction * 100.0:.0f}% SoC power "
            f"reduction for {offload_throughput_cost * 100.0:.0f}% throughput cost."
        ),
        "recommended": bool(thermal_bottleneck and offload_gain > 1.0),
        "flag_enabled": False,
        "enabled": bool(thermal_bottleneck and offload_gain > 1.0),
        "estimated_gain_factor": float(max(0.0, offload_gain)),
        "flag_gain_factor": 1.0,
        "estimated_recovered_tokens_per_s": float(
            sustained_tokens_per_s * max(0.0, offload_gain)
        ),
        "estimated_recovered_energy_per_token_mj": float(
            sustained_energy_per_token_mj / offload_gain
            if offload_gain > 0.0
            else sustained_energy_per_token_mj
        ),
        "details": {
            "power_reduction_fraction": float(offload_power_reduction),
            "throughput_cost_fraction": float(offload_throughput_cost),
            "thermal_limited": bool(thermal_bottleneck),
        },
    }

    mitigations = [
        mit_adaptive,
        mit_expert_cache,
        mit_ple_cache,
        mit_vtcm,
        mit_duty_pacing,
        mit_dvfs,
        mit_offload,
    ]
    recommended_gain_factor = 1.0
    flag_gain_factor = 1.0
    for mit in mitigations:
        if mit["recommended"] and mit["estimated_gain_factor"] > 1.0:
            recommended_gain_factor *= float(mit["estimated_gain_factor"])
        if mit["flag_enabled"] and mit["flag_gain_factor"] > 1.0:
            flag_gain_factor *= float(mit["flag_gain_factor"])
    estimated_mitigated_sustained_tokens_per_s = (
        sustained_tokens_per_s * recommended_gain_factor
    )
    estimated_flag_sustained_tokens_per_s = (
        sustained_tokens_per_s * flag_gain_factor
    )
    estimated_mitigated_energy_per_token_mj = (
        steady_state_power_w / estimated_mitigated_sustained_tokens_per_s * 1000.0
        if estimated_mitigated_sustained_tokens_per_s > 0.0
        else 0.0
    )
    estimated_mitigated_skin_c = steady_state_skin_c
    recommended_actions = [
        mit["name"] for mit in mitigations if mit["recommended"]
    ]
    policy_summary = (
        "Use adaptive 1-pass denoising when thermal/budget tight, expert hot-set "
        "LRU caching, PLE page-cache retention + UFS prefetch, VTCM double-buffer "
        "tiling, duty-cycle token-budget pacing, DVFS/quality scaling, and offload "
        "of non-critical work. Estimated mitigated sustained throughput: "
        f"{estimated_mitigated_sustained_tokens_per_s:.1f} tok/s at "
        f"{estimated_mitigated_skin_c:.1f} C skin ({recommended_gain_factor:.2f}x "
        "recovery over throttled baseline)."
    )
    recommended_policy = {
        "summary": policy_summary,
        "actions": recommended_actions,
        "adaptive_passes": int(recommended_adaptive_passes),
        "adaptive_passes_enabled": bool(adaptive_passes_enabled),
        "duty_cycle": float(recommended_duty_cycle),
        "expert_hot_set_hit_rate": float(hot_set_hit_rate),
        "ple_page_cache_hit_rate": float(ple_cache_hit_rate),
        "combined_gain_factor": float(recommended_gain_factor),
        "estimated_mitigated_sustained_tokens_per_s": float(
            estimated_mitigated_sustained_tokens_per_s
        ),
        "estimated_mitigated_energy_per_token_mj": float(
            estimated_mitigated_energy_per_token_mj
        ),
        "estimated_mitigated_skin_c": float(estimated_mitigated_skin_c),
        "flag_gain_factor": float(flag_gain_factor),
        "estimated_flag_sustained_tokens_per_s": float(
            estimated_flag_sustained_tokens_per_s
        ),
    }
    mitigation_summary = {
        "recommendations": mitigations,
        "recommended_actions": recommended_actions,
        "combined_gain_factor": float(recommended_gain_factor),
        "estimated_mitigated_sustained_tokens_per_s": float(
            estimated_mitigated_sustained_tokens_per_s
        ),
        "estimated_mitigated_energy_per_token_mj": float(
            estimated_mitigated_energy_per_token_mj
        ),
        "flag_gain_factor": float(flag_gain_factor),
        "estimated_flag_sustained_tokens_per_s": float(
            estimated_flag_sustained_tokens_per_s
        ),
        "recommended_policy": recommended_policy,
        "bottleneck": bottleneck,
    }
    thermal = {
        "parameters": {
            "power_budget_w": float(power_budget_w),
            "average_active_power_w": float(average_active_power_w),
            "thermal_time_constant_s": float(thermal_time_constant_s),
            "thermal_resistance_c_per_w": float(thermal_resistance_c_per_w),
            "ambient_c": float(ambient_c),
            "max_skin_c": float(max_skin_c),
            "throttle_floor": float(throttle_floor),
            "duty_cycle": float(duty_cycle),
            "adaptive_passes": bool(adaptive_passes_enabled),
        },
        "burst_tokens_per_s": float(burst_tokens_per_s),
        "initial_average_tokens_per_s": float(
            burst_tokens_per_s * duty_cycle
        ),
        "throttle_occurs": bool(throttle_occurs),
        "time_to_throttle_s": time_to_throttle_s,
        "throttle_time_s": time_to_throttle_s,
        "time_to_throttle_display": time_to_throttle_display,
        "burst_equilibrium_skin_c": float(burst_equilibrium_skin_c),
        "thermal_sustainable_power_w": float(thermal_sustainable_power_w),
        "raw_throttle_factor": float(raw_throttle_factor),
        "throttle_factor": float(throttle_factor),
        "steady_state_power_w": float(steady_state_power_w),
        "steady_state_skin_c": float(steady_state_skin_c),
        "steady_state_temperature_c": float(steady_state_skin_c),
        "package_skin_temp_c": float(steady_state_skin_c),
        "temp_margin_c": float(temp_margin_c),
        "thermal_limit_respected": bool(thermal_limit_respected),
        "sustained_tokens_per_s": float(sustained_tokens_per_s),
        "throttled_tokens_per_s": float(sustained_tokens_per_s),
        "steady_tokens_per_s": float(sustained_tokens_per_s),
        "burst_tok_s": float(burst_tokens_per_s),
        "sustained_tok_s": float(sustained_tokens_per_s),
        "throttled_tok_s": float(sustained_tokens_per_s),
        "burst_energy_per_token_mj": float(burst_energy_per_token_mj),
        "sustained_energy_per_token_mj": float(sustained_energy_per_token_mj),
        "energy_per_token_mj": float(sustained_energy_per_token_mj),
        "energy_per_token_j": float(sustained_energy_per_token_mj / 1000.0),
        "bottleneck": bottleneck,
        "mitigations": mitigations,
        "recommended_policy": recommended_policy,
        "mitigation_summary": mitigation_summary,
        "estimated_mitigated_sustained_tokens_per_s": float(
            estimated_mitigated_sustained_tokens_per_s
        ),
        "estimated_mitigated_tokens_per_s": float(
            estimated_mitigated_sustained_tokens_per_s
        ),
        "adaptive_passes_enabled": bool(adaptive_passes_enabled),
    }

    model_summary = {
        "num_hidden_layers": layers,
        "deltanet_layers": deltanet_layers,
        "sparse_attention_layers": sparse_layers,
        "hidden_size": hidden,
        "block_size": block_size,
        "num_routed_experts": experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "deltanet_num_heads": dn_heads,
        "deltanet_key_dim": dn_key_dim,
        "deltanet_value_dim": dn_value_dim,
        "lora_rank": int(params.get("lora_rank", 32)),
        "expert_weights_per_matrix": int(expert_weights_per_matrix),
        "expert_blocks_per_projection": int(expert_blocks_per_matrix),
        "active_expert_instances_per_token": int(layers * top_k),
        "vendor": "Xiaomi 15 / Snapdragon 8 Elite / Hexagon v79",
    }

    return {
        "device": XIAOMI15["device"],
        "soc": XIAOMI15["soc"],
        "npu": XIAOMI15["npu"],
        "constants": dict(XIAOMI15),
        "quantization": quantization,
        "model": model_summary,
        "inputs": {
            "acceptance": float(acceptance),
            "efficiency": float(efficiency),
            "passes": int(passes),
            "ple_rows_per_token": float(ple_rows_per_token),
            "context_tokens": int(context_tokens),
            "block_size": int(block_size),
            "power_budget_w": float(power_budget_w),
            "thermal_time_constant_s": float(thermal_time_constant_s),
            "thermal_resistance_c_per_w": float(thermal_resistance_c_per_w),
            "ambient_c": float(ambient_c),
            "max_skin_c": float(max_skin_c),
            "throttle_floor": float(throttle_floor),
            "duty_cycle": float(duty_cycle),
            "adaptive_passes": bool(adaptive_passes_enabled),
        },
        "breakdown_bytes_per_token": breakdown,
        "routed_expert_bytes_per_token": int(routed_bytes),
        "shared_expert_bytes_per_token": int(shared_bytes),
        "attention_bytes_per_token": int(attention_bytes),
        "deltanet_bytes_per_token": int(deltanet_bytes),
        "router_bytes_per_token": int(router_bytes),
        "lora_bytes_per_token": int(lora_bytes_per_token),
        "ple_bytes_per_token": int(ple_bytes),
        "total_bytes_per_token": int(total_bytes),
        "bytes_per_token": int(total_bytes),
        "vtcm_single_expert_tile_bytes": int(single_expert_tile),
        "vtcm_tile_bytes": int(vtcm_tile_bytes),
        "vtcm_capacity_bytes": int(vtcm_capacity),
        "vtcm_bytes": int(vtcm_capacity),
        "vtcm_fit": bool(vtcm_fit),
        "vtcm_utilization": float(vtcm_utilization),
        "vtcm_tiling_factor": int(vtcm_tiling_factor),
        "lpddr5x_bandwidth_bytes_per_s": float(lpddr_bw),
        "lpddr5x_bandwidth_gbps": float(XIAOMI15["lpddr5x_bandwidth_gbps"]),
        "lpddr_dense_throughput_tokens_per_s": float(dense_theoretical_tps),
        "dense_throughput_tokens_per_s": float(dense_theoretical_tps),
        "efficiency": float(efficiency),
        "effective_dense_tokens_per_s": float(effective_dense_tps),
        "ufs4_bandwidth_bytes_per_s": float(ufs_bw),
        "ufs4_bandwidth_gbps": float(XIAOMI15["ufs4_bandwidth_gbps"]),
        "ufs_stream_time_s": float(ple_stream_time_s),
        "ple_table_stream_time_s": float(ple_stream_time_s),
        "ufs_stream_time_per_token_s": float(ple_stream_time_per_token_s),
        "ple_required_bandwidth_bytes_per_s": float(ple_required_bw),
        "ple_required_bandwidth_gbps": float(ple_required_bw_gbps),
        "ple_ufs_utilization": float(ple_ufs_utilization),
        "ufs_bound_tokens_per_s": float(ufs_bound_tps),
        "ufs_constrained": bool(ufs_constrained),
        "effective_tokens_per_block": float(effective_tokens_per_block),
        "speculative_speedup": float(speculative_speedup),
        "final_theoretical_tokens_per_s": float(final_theoretical_tps),
        "final_mobile_tokens_per_s": float(final_mobile_tps),
        "mobile_tokens_per_s": float(final_mobile_tps),
        "tokens_per_second": float(final_mobile_tps),
        "ram_footprint": ram_footprint,
        "ram_footprint_bytes": int(ram_total),
        "ram_budget_bytes": int(ram_budget),
        "ram_fit": bool(ram_fit),
        "ram_utilization": float(ram_utilization),
        "thermal": thermal,
        "burst_tokens_per_s": float(burst_tokens_per_s),
        "sustained_tokens_per_s": float(sustained_tokens_per_s),
        "throttled_tokens_per_s": float(sustained_tokens_per_s),
        "throttle_time_s": time_to_throttle_s,
        "time_to_throttle_s": time_to_throttle_s,
        "throttle_factor": float(throttle_factor),
        "throttle_occurs": bool(throttle_occurs),
        "energy_per_token_mj": float(sustained_energy_per_token_mj),
        "burst_energy_per_token_mj": float(burst_energy_per_token_mj),
        "sustained_energy_per_token_mj": float(sustained_energy_per_token_mj),
        "steady_state_skin_c": float(steady_state_skin_c),
        "burst_equilibrium_skin_c": float(burst_equilibrium_skin_c),
        "thermal_bottleneck": bool(thermal_bottleneck),
        "bottleneck": bottleneck,
        "mitigations": mitigations,
        "mitigation": mitigation_summary,
        "mitigation_recommendations": mitigations,
        "recommended_policy": recommended_policy,
        "estimated_mitigated_sustained_tokens_per_s": float(
            estimated_mitigated_sustained_tokens_per_s
        ),
        "estimated_mitigated_tokens_per_s": float(
            estimated_mitigated_sustained_tokens_per_s
        ),
        "estimated_mitigated_energy_per_token_mj": float(
            estimated_mitigated_energy_per_token_mj
        ),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _fmt_bytes(num: float) -> str:
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(value) < 1024.0 or unit == "GiB":
            if unit == "B":
                return f"{value:.0f} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} GiB"


def _fmt_num(value: float, digits: int = 2) -> str:
    return f"{float(value):,.{digits}f}"


def render_markdown(results: Dict[str, Any]) -> str:
    constants = results["constants"]
    model = results["model"]
    inputs = results["inputs"]
    breakdown = results["breakdown_bytes_per_token"]
    ram = results["ram_footprint"]
    manifest_label = results.get("manifest_path") or "reference defaults (synthetic)"
    lines: List[str] = [
        "# Qwen4 Mobile Simulation — Xiaomi 15 (Snapdragon 8 Elite / Hexagon v79)",
        "",
        f"- Mode: `{'dry-run' if results.get('dry_run') else 'live'}`",
        f"- Manifest: `{manifest_label}`",
        f"- Note: {results.get('manifest_note', '')}",
        f"- Inputs: acceptance={inputs['acceptance']:.3f}, efficiency={inputs['efficiency']:.3f}, "
        f"passes={inputs['passes']}, block_size={inputs['block_size']}, "
        f"PLE rows/token={inputs['ple_rows_per_token']:.1f}",
        "",
        "## Hardware constants",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
        f"| Device | {strings_safe(constants.get('device'))} |",
        f"| SoC / NPU | {strings_safe(constants.get('soc'))} / {strings_safe(constants.get('npu'))} |",
        f"| RAM | {_fmt_num(constants.get('ram_gb', 12.0), 1)} GB |",
        f"| LPDDR5X bandwidth | {_fmt_num(constants.get('lpddr5x_bandwidth_gbps', 68.3), 1)} GB/s |",
        f"| VTCM | {_fmt_num(constants.get('vtcm_mb', 8.0), 1)} MB |",
        f"| UFS 4.0 bandwidth | {_fmt_num(constants.get('ufs4_bandwidth_gbps', 4.2), 1)} GB/s |",
        f"| UFS alignment / page | {constants.get('ufs_alignment', 4096)} B |",
        "",
        "## Per-token memory traffic",
        "",
        "| Component | Bytes/token | MiB/token |",
        "| --- | ---: | ---: |",
    ]
    component_labels = [
        ("routed_experts", "Routed experts (top-k, IQ2_S)"),
        ("shared_experts", "Shared experts (IQ4_XS)"),
        ("attention", "Sparse attention (IQ4_XS)"),
        ("deltanet", "DeltaNet layers (IQ4_XS)"),
        ("router", "MoE routers (IQ4_XS)"),
        ("lora", "Q4_0 LoRA adapter"),
        ("ple", "PLE n-gram rows"),
    ]
    for key, label in component_labels:
        value = breakdown[key]
        lines.append(
            f"| {label} | {_fmt_num(value, 0)} | {_fmt_num(value / (1024.0 * 1024.0), 3)} |"
        )
    total_bytes = results["total_bytes_per_token"]
    lines.extend(
        [
            f"| **Total** | **{_fmt_num(total_bytes, 0)}** | **{_fmt_num(total_bytes / (1024.0 * 1024.0), 3)}** |",
            "",
            "## Throughput, VTCM, UFS, speculative speedup & RAM",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Active expert instances/token | {model['active_expert_instances_per_token']} |",
            f"| Expert matrix blocks/projection | {model['expert_blocks_per_projection']} |",
            f"| VTCM tile bytes (top-k layer) | {_fmt_num(results['vtcm_tile_bytes'], 0)} B ({_fmt_bytes(results['vtcm_tile_bytes'])}) |",
            f"| VTCM capacity | {_fmt_num(results['vtcm_capacity_bytes'], 0)} B ({_fmt_bytes(results['vtcm_capacity_bytes'])}) |",
            f"| VTCM fit | {'yes' if results['vtcm_fit'] else 'no'} |",
            f"| VTCM utilization | {results['vtcm_utilization'] * 100.0:.2f}% |",
            f"| VTCM tiling factor | {results['vtcm_tiling_factor']} |",
            f"| LPDDR dense throughput | {_fmt_num(results['lpddr_dense_throughput_tokens_per_s'], 2)} tok/s |",
            f"| Effective dense tok/s (eff={inputs['efficiency']:.2f}) | {_fmt_num(results['effective_dense_tokens_per_s'], 2)} tok/s |",
            f"| Effective tokens/block (accept={inputs['acceptance']:.2f}) | {_fmt_num(results['effective_tokens_per_block'], 3)} |",
            f"| Speculative block speedup | {_fmt_num(results['speculative_speedup'], 3)}x |",
            f"| Final mobile throughput | {_fmt_num(results['final_mobile_tokens_per_s'], 2)} tok/s |",
            f"| PLE table UFS stream time | {_fmt_num(results['ufs_stream_time_s'], 3)} s |",
            f"| PLE UFS required bandwidth | {_fmt_num(results['ple_required_bandwidth_gbps'], 4)} GB/s ({results['ple_ufs_utilization'] * 100.0:.2f}% of UFS) |",
            f"| UFS-bound throughput | {_fmt_num(results['ufs_bound_tokens_per_s'], 2)} tok/s |",
            f"| RAM footprint | {_fmt_bytes(results['ram_footprint_bytes'])} ({_fmt_num(results['ram_footprint_bytes'] / (1024.0 * 1024.0 * 1024.0), 2)} GiB) |",
            f"| RAM budget | {_fmt_bytes(results['ram_budget_bytes'])} |",
            f"| RAM utilization | {results['ram_utilization'] * 100.0:.2f}% |",
            f"| RAM fit | {'yes' if results['ram_fit'] else 'no'} |",
            "",
        ]
    )
    thermal = results.get("thermal", {})
    if thermal:
        t_params = thermal.get("parameters", {})
        t_bottleneck = thermal.get("bottleneck", {})
        time_display = thermal.get("time_to_throttle_display")
        if time_display is None:
            value = thermal.get("time_to_throttle_s")
            time_display = (
                f"{float(value):.2f} s"
                if value is not None
                else "never (equilibrium <= max skin)"
            )
        lines.extend(
            [
                "## Thermal throttling & mitigation",
                "",
                "| Thermal metric | Value |",
                "| --- | ---: |",
                f"| Power budget | {_fmt_num(t_params.get('power_budget_w', 0.0), 2)} W |",
                f"| Average active power (duty {_fmt_num(t_params.get('duty_cycle', 1.0), 3)}) | {_fmt_num(t_params.get('average_active_power_w', 0.0), 2)} W |",
                f"| Thermal sustainable power | {_fmt_num(thermal.get('thermal_sustainable_power_w', 0.0), 2)} W |",
                f"| Thermal time constant | {_fmt_num(t_params.get('thermal_time_constant_s', 0.0), 1)} s |",
                f"| Thermal resistance | {_fmt_num(t_params.get('thermal_resistance_c_per_w', 0.0), 2)} C/W |",
                f"| Ambient / max skin temperature | {_fmt_num(t_params.get('ambient_c', 0.0), 1)} / {_fmt_num(t_params.get('max_skin_c', 0.0), 1)} C |",
                f"| Unthrottled equilibrium skin temp | {_fmt_num(thermal.get('burst_equilibrium_skin_c', 0.0), 1)} C |",
                f"| Throttle occurs | {'yes' if thermal.get('throttle_occurs') else 'no'} |",
                f"| Time to throttle | {time_display} |",
                f"| Throttle factor | {_fmt_num(thermal.get('throttle_factor', 1.0), 3)} |",
                f"| Burst throughput | {_fmt_num(thermal.get('burst_tokens_per_s', 0.0), 2)} tok/s |",
                f"| Sustained / throttled throughput | {_fmt_num(thermal.get('sustained_tokens_per_s', 0.0), 2)} tok/s |",
                f"| Steady-state skin temp | {_fmt_num(thermal.get('steady_state_skin_c', 0.0), 1)} C |",
                f"| Temperature margin | {_fmt_num(thermal.get('temp_margin_c', 0.0), 1)} C |",
                f"| Thermal limit respected | {'yes' if thermal.get('thermal_limit_respected') else 'no'} |",
                f"| Burst energy per token | {_fmt_num(thermal.get('burst_energy_per_token_mj', 0.0), 3)} mJ/token |",
                f"| Sustained energy per token | {_fmt_num(thermal.get('energy_per_token_mj', 0.0), 3)} mJ/token |",
                f"| VTCM fit / tiling / utilization | {'yes' if t_bottleneck.get('vtcm_tile_fit') else 'no'} / {t_bottleneck.get('vtcm_tiling_factor', 1)} / {_fmt_num(t_bottleneck.get('vtcm_utilization', 0.0) * 100.0, 2)}% |",
                f"| VTCM headroom | {_fmt_bytes(t_bottleneck.get('vtcm_headroom_bytes', 0))} |",
                f"| Dominant bottleneck | {t_bottleneck.get('dominant_bottleneck', 'unknown')} |",
                f"| VTCM remains bottleneck | {'yes' if t_bottleneck.get('vtcm_remains_bottleneck') else 'no'} |",
                f"| Thermal bottleneck | {'yes' if t_bottleneck.get('thermal_bottleneck') else 'no'} |",
                f"| Estimated mitigated sustained throughput | {_fmt_num(results.get('estimated_mitigated_sustained_tokens_per_s', 0.0), 2)} tok/s |",
                f"| Estimated mitigated energy per token | {_fmt_num(results.get('estimated_mitigated_energy_per_token_mj', 0.0), 3)} mJ/token |",
                f"| Combined mitigation gain | {_fmt_num(thermal.get('recommended_policy', {}).get('combined_gain_factor', 1.0), 3)}x |",
                "",
            ]
        )
        mitigations = results.get("mitigations", [])
        if mitigations:
            lines.extend(
                [
                    "### Mitigation recommendations",
                    "",
                    "| Mitigation | Recommended | Gain | Recovered sustained tok/s | Notes |",
                    "| --- | --- | ---: | ---: | --- |",
                ]
            )
            for mit in mitigations:
                lines.append(
                    "| {name} | {rec} | {gain:.3f}x | {tps} | {desc} |".format(
                        name=mit.get("name", ""),
                        rec="yes" if mit.get("recommended") else "no",
                        gain=float(mit.get("estimated_gain_factor", 1.0)),
                        tps=_fmt_num(
                            mit.get("estimated_recovered_tokens_per_s", 0.0), 2
                        ),
                        desc=str(mit.get("description", "")).replace("|", "/"),
                    )
                )
            lines.append("")
        policy = results.get("recommended_policy", {})
        if policy:
            lines.extend(
                [
                    "**Recommended policy:** " + str(policy.get("summary", "")),
                    "",
                    "Recommended duty cycle: "
                    f"{_fmt_num(policy.get('duty_cycle', 1.0), 3)}; "
                    f"adaptive passes: {policy.get('adaptive_passes', 1)} "
                    f"(enabled={bool(policy.get('adaptive_passes_enabled'))}); "
                    f"flag-enabled gain: {_fmt_num(policy.get('flag_gain_factor', 1.0), 3)}x; "
                    f"flag-enabled sustained throughput: "
                    f"{_fmt_num(policy.get('estimated_flag_sustained_tokens_per_s', 0.0), 2)} tok/s",
                    "",
                ]
            )
    audit = results.get("manifest_audit", {})
    if audit.get("manifest_present"):
        lines.extend(["## Manifest audit", "", "| Check | Result |", "| --- | --- |"])
        for key, value in audit.get("checks", {}).items():
            if isinstance(value, dict):
                status = "ok" if value.get("ok") else "FAIL"
                lines.append(
                    f"| {key} | {status} (actual={value.get('actual')}, expected={value.get('expected')}) |"
                )
            elif value is not None:
                lines.append(f"| {key} | {value} |")
        lines.append("")
    lines.extend(
        [
            "## Notes",
            "",
            "- Bandwidth model is memory-movement oriented: per-token bytes are derived from "
            "packed GGUF block formats (IQ2_S routed experts, IQ4_XS shared/attention/DeltaNet/router, "
            "Q4_0 LoRA, Q8_0 PLE streamed rows).",
            "- Speculative throughput uses effective_tokens_per_block = 1 + (block_size - 1) * acceptance "
            "divided by the denoising passes per block.",
            "- PLE table is external (ngram-Q8_0.gguf); UFS streaming time covers a full table pass at "
            "4.2 GB/s and required bandwidth scales with final mobile token rate.",
        ]
    )
    return "\n".join(lines) + "\n"


def strings_safe(value: Any) -> str:
    return "" if value is None else str(value)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulate Qwen4 mobile throughput on Xiaomi 15 (Snapdragon 8 Elite)"
    )
    parser.add_argument("--manifest", type=str, default=None, help="Mobile manifest JSON path")
    parser.add_argument("--json-out", type=str, default=None, help="Write JSON results to this path")
    parser.add_argument(
        "--summary-file", type=str, default=None, help="Write Markdown summary to this path"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run synthetic/reference simulation (always exits 0 with metrics)",
    )
    parser.add_argument(
        "--acceptance",
        type=float,
        default=0.72,
        help="Speculative draft acceptance rate in [0, 1] (default: 0.72)",
    )
    parser.add_argument(
        "--efficiency",
        type=float,
        default=0.6,
        help="Achievable LPDDR bandwidth efficiency in (0, 1] (default: 0.6)",
    )
    parser.add_argument("--passes", type=int, default=2, help="Denoising passes per block")
    parser.add_argument(
        "--ple-rows-per-token",
        type=float,
        default=1.0,
        help="PLE n-gram rows streamed per token (default: 1.0)",
    )
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=4096,
        help="Context length used to size KV cache in RAM footprint (default: 4096)",
    )
    parser.add_argument(
        "--power-budget-w",
        type=float,
        default=8.0,
        help="Peak/burst mobile SoC power budget in watts (default: 8.0)",
    )
    parser.add_argument(
        "--thermal-time-constant-s",
        type=float,
        default=45.0,
        help="Exponential thermal time constant in seconds (default: 45.0)",
    )
    parser.add_argument(
        "--thermal-resistance-c-per-w",
        type=float,
        default=3.0,
        help="Package-to-skin thermal resistance in C/W (default: 3.0)",
    )
    parser.add_argument(
        "--ambient-c",
        type=float,
        default=25.0,
        help="Ambient temperature in Celsius (default: 25.0)",
    )
    parser.add_argument(
        "--max-skin-c",
        type=float,
        default=45.0,
        help="Maximum skin temperature in Celsius (default: 45.0)",
    )
    parser.add_argument(
        "--throttle-floor",
        type=float,
        default=0.35,
        help="Minimum throttle factor in (0, 1] (default: 0.35)",
    )
    parser.add_argument(
        "--duty-cycle",
        type=float,
        default=1.0,
        help="Active duty cycle in (0, 1] for token-budget pacing (default: 1.0)",
    )
    parser.add_argument(
        "--adaptive-passes",
        action="store_true",
        help="Enable adaptive denoise passes (1 pass when thermal/budget tight or acceptance high)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    manifest: Optional[Dict[str, Any]] = None
    manifest_path: Optional[str] = args.manifest
    manifest_note = ""
    if args.manifest:
        path = Path(args.manifest)
        try:
            if not path.exists():
                raise FileNotFoundError(str(path))
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("manifest root must be a JSON object")
            manifest = loaded
            manifest_note = f"loaded manifest from {path}"
        except Exception as exc:
            message = f"manifest load failed ({type(exc).__name__}: {exc})"
            if not args.dry_run:
                print(
                    json.dumps(
                        {"ok": False, "error": message, "manifest": str(path)},
                        indent=2,
                    )
                )
                return 1
            manifest = None
            manifest_note = message + "; using reference defaults"
    else:
        manifest_note = "no manifest; using reference defaults"

    acceptance = float(args.acceptance)
    efficiency = float(args.efficiency)
    passes = int(args.passes)
    ple_rows_per_token = float(args.ple_rows_per_token)
    context_tokens = int(args.context_tokens)
    adjustments: List[str] = []
    if not (0.0 <= acceptance <= 1.0):
        if args.dry_run:
            adjusted = min(max(acceptance, 0.0), 1.0)
            adjustments.append(f"acceptance {acceptance} -> {adjusted}")
            acceptance = adjusted
        else:
            print(
                json.dumps(
                    {"ok": False, "error": f"acceptance must be in [0,1]; got {acceptance}"},
                    indent=2,
                )
            )
            return 1
    if not (0.0 < efficiency <= 1.0):
        if args.dry_run:
            adjusted = min(max(efficiency, 1e-6), 1.0)
            adjustments.append(f"efficiency {efficiency} -> {adjusted}")
            efficiency = adjusted
        else:
            print(
                json.dumps(
                    {"ok": False, "error": f"efficiency must be in (0,1]; got {efficiency}"},
                    indent=2,
                )
            )
            return 1
    if passes < 1:
        if args.dry_run:
            adjustments.append(f"passes {passes} -> 1")
            passes = 1
        else:
            print(json.dumps({"ok": False, "error": f"passes must be >= 1; got {passes}"}, indent=2))
            return 1
    if ple_rows_per_token < 0:
        if args.dry_run:
            adjustments.append(f"ple_rows_per_token {ple_rows_per_token} -> 0")
            ple_rows_per_token = 0.0
        else:
            print(json.dumps({"ok": False, "error": "ple_rows_per_token must be >= 0"}, indent=2))
            return 1
    if context_tokens < 0:
        if args.dry_run:
            adjustments.append(f"context_tokens {context_tokens} -> 0")
            context_tokens = 0
        else:
            print(json.dumps({"ok": False, "error": "context_tokens must be >= 0"}, indent=2))
            return 1

    power_budget_w = float(args.power_budget_w)
    thermal_time_constant_s = float(args.thermal_time_constant_s)
    thermal_resistance_c_per_w = float(args.thermal_resistance_c_per_w)
    ambient_c = float(args.ambient_c)
    max_skin_c = float(args.max_skin_c)
    throttle_floor = float(args.throttle_floor)
    duty_cycle = float(args.duty_cycle)
    adaptive_passes = bool(args.adaptive_passes)

    if not math.isfinite(power_budget_w) or power_budget_w <= 0.0:
        if args.dry_run:
            adjustments.append(f"power_budget_w {power_budget_w} -> 8.0")
            power_budget_w = 8.0
        else:
            print(
                json.dumps(
                    {"ok": False, "error": f"power-budget-w must be > 0; got {power_budget_w}"},
                    indent=2,
                )
            )
            return 1
    if not math.isfinite(thermal_time_constant_s) or thermal_time_constant_s <= 0.0:
        if args.dry_run:
            adjustments.append(
                f"thermal_time_constant_s {thermal_time_constant_s} -> 45.0"
            )
            thermal_time_constant_s = 45.0
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "thermal-time-constant-s must be > 0; "
                        f"got {thermal_time_constant_s}",
                    },
                    indent=2,
                )
            )
            return 1
    if not math.isfinite(thermal_resistance_c_per_w) or thermal_resistance_c_per_w <= 0.0:
        if args.dry_run:
            adjustments.append(
                f"thermal_resistance_c_per_w {thermal_resistance_c_per_w} -> 3.0"
            )
            thermal_resistance_c_per_w = 3.0
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "thermal-resistance-c-per-w must be > 0; "
                        f"got {thermal_resistance_c_per_w}",
                    },
                    indent=2,
                )
            )
            return 1
    if not math.isfinite(ambient_c) or not (-40.0 <= ambient_c <= 80.0):
        if args.dry_run:
            adjustments.append(f"ambient_c {ambient_c} -> 25.0")
            ambient_c = 25.0
        else:
            print(
                json.dumps(
                    {"ok": False, "error": f"ambient-c out of range [-40, 80]; got {ambient_c}"},
                    indent=2,
                )
            )
            return 1
    if not math.isfinite(max_skin_c) or not (-30.0 <= max_skin_c <= 120.0):
        if args.dry_run:
            adjustments.append(f"max_skin_c {max_skin_c} -> 45.0")
            max_skin_c = 45.0
        else:
            print(
                json.dumps(
                    {"ok": False, "error": f"max-skin-c out of range [-30, 120]; got {max_skin_c}"},
                    indent=2,
                )
            )
            return 1
    if max_skin_c <= ambient_c:
        if args.dry_run:
            adjusted = ambient_c + 20.0
            adjustments.append(f"max_skin_c {max_skin_c} -> {adjusted}")
            max_skin_c = adjusted
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"max-skin-c ({max_skin_c}) must exceed ambient-c ({ambient_c})",
                    },
                    indent=2,
                )
            )
            return 1
    if not math.isfinite(throttle_floor) or not (0.0 < throttle_floor <= 1.0):
        if args.dry_run:
            adjusted = (
                min(max(throttle_floor, 0.05), 1.0)
                if math.isfinite(throttle_floor)
                else 0.35
            )
            adjustments.append(f"throttle_floor {throttle_floor} -> {adjusted}")
            throttle_floor = adjusted
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"throttle-floor must be in (0,1]; got {throttle_floor}",
                    },
                    indent=2,
                )
            )
            return 1
    if not math.isfinite(duty_cycle) or not (0.0 < duty_cycle <= 1.0):
        if args.dry_run:
            adjusted = (
                min(max(duty_cycle, 0.01), 1.0)
                if math.isfinite(duty_cycle)
                else 1.0
            )
            adjustments.append(f"duty_cycle {duty_cycle} -> {adjusted}")
            duty_cycle = adjusted
        else:
            print(
                json.dumps(
                    {"ok": False, "error": f"duty-cycle must be in (0,1]; got {duty_cycle}"},
                    indent=2,
                )
            )
            return 1

    params, provenance = _extract_params(manifest)
    results = simulate(
        params,
        acceptance=acceptance,
        efficiency=efficiency,
        passes=passes,
        ple_rows_per_token=ple_rows_per_token,
        context_tokens=context_tokens,
        power_budget_w=power_budget_w,
        thermal_time_constant_s=thermal_time_constant_s,
        thermal_resistance_c_per_w=thermal_resistance_c_per_w,
        ambient_c=ambient_c,
        max_skin_c=max_skin_c,
        throttle_floor=throttle_floor,
        duty_cycle=duty_cycle,
        adaptive_passes=adaptive_passes,
    )
    results.update(
        {
            "ok": True,
            "dry_run": bool(args.dry_run),
            "manifest_used": manifest is not None,
            "manifest_path": manifest_path if manifest is not None else None,
            "manifest_note": manifest_note,
            "provenance": provenance,
            "adjustments": adjustments,
            "manifest_audit": _manifest_audit(manifest, params),
        }
    )

    markdown = render_markdown(results)
    wrote: List[str] = []
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        wrote.append(str(json_path))
    if args.summary_file:
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(markdown, encoding="utf-8")
        wrote.append(str(summary_path))
    github_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if github_summary:
        summary_target = Path(github_summary)
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        already_written = False
        if args.summary_file:
            try:
                already_written = Path(args.summary_file).resolve() == summary_target.resolve()
            except Exception:
                already_written = False
        if not already_written:
            with summary_target.open("a", encoding="utf-8") as handle:
                handle.write(markdown)
            wrote.append(str(summary_target))
    results["outputs_written"] = wrote

    print(markdown)
    print("--- JSON ---")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
