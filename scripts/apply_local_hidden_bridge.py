#!/usr/bin/env python3
"""Apply the trained multi-layer Qwen4 hidden-state bridge bundle to anchor files."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch

from train_local_hidden_bridge import ResidualBridge, load_anchor_layers, sample_rms


def evaluate_layer(model: ResidualBridge, clean: torch.Tensor, loops: int, noise: float) -> dict:
    gen = torch.Generator().manual_seed(1234)
    noisy = clean + noise * sample_rms(clean) * torch.randn(clean.shape, generator=gen)
    with torch.no_grad():
        out = model.refine(noisy, loops)
        mse_in = torch.mean((noisy - clean) ** 2).item()
        mse_out = torch.mean((out - clean) ** 2).item()
        cos_in = torch.mean(torch.nn.functional.cosine_similarity(noisy, clean, dim=-1)).item()
        cos_out = torch.mean(torch.nn.functional.cosine_similarity(out, clean, dim=-1)).item()
    return {"loops": loops, "mse_in": mse_in, "mse_out": mse_out,
            "relative_mse_reduction": 1.0 - mse_out / mse_in if mse_in else 0.0,
            "cos_in": cos_in, "cos_out": cos_out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="~/models/qwen4/bridge/qwen4_multilayer_hidden_bridge.pt")
    ap.add_argument("--anchors", default="/tmp/qwen4_anchors_multi.bin")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    bundle = torch.load(Path(args.bundle).expanduser(), map_location="cpu", weights_only=False)
    anchors = load_anchor_layers(args.anchors)
    results = {}
    for lid_s, state in bundle["bridges"].items():
        lid = int(lid_s)
        if lid not in anchors:
            continue
        cfg = bundle.get("metrics", {}).get(lid_s, {})
        arch = state.get("arch", bundle.get("config", {}).get("arch", "diagonal"))
        scale = bundle.get("config", {}).get("residual_scale", 1.0)
        dim = state["weight"].numel() if "weight" in state else state["linear.weight"].shape[0]
        model = ResidualBridge(dim, residual_scale=scale, use_bias=("bias" in state and state["bias"] is not None), arch=arch)
        model.load_state_dict(state)
        model.eval()
        loops = int(cfg.get("best_loops", 1))
        noise = float(bundle.get("config", {}).get("noise", 0.5))
        results[lid_s] = evaluate_layer(model, anchors[lid], loops, noise)
    print(json.dumps(results, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
