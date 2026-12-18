#!/usr/bin/env python3
"""Train small residual hidden-state loop/denoising bridges from local Qwen4 anchors.

Anchor format produced by the local llama-embedding hook:
  int32 layer_id, int32 token_id, int32 token_pos, int32 n_embd, then n_embd float32 values.
"""
from __future__ import annotations

import argparse
import json
import random
import struct
from pathlib import Path

import torch
import torch.nn as nn


def load_anchor_layers(path: str, only_layer: int | None = None) -> dict[int, torch.Tensor]:
    raw = Path(path).read_bytes()
    pos = 0
    by_layer: dict[int, list[torch.Tensor]] = {}
    while pos + 16 <= len(raw):
        lid, tid, tpos, nemb = struct.unpack_from("<iiii", raw, pos)
        pos += 16
        if pos + nemb * 4 > len(raw):
            break
        if only_layer is None or lid == only_layer:
            by_layer.setdefault(lid, []).append(
                torch.tensor(struct.unpack_from(f"<{nemb}f", raw, pos), dtype=torch.float32)
            )
        pos += nemb * 4
    out = {lid: torch.stack(rows) for lid, rows in by_layer.items() if rows}
    if not out:
        raise SystemExit(f"no anchors found in {path} (layer={only_layer})")
    return out


def load_anchors(path: str, layer: int | None = None) -> torch.Tensor:
    layers = load_anchor_layers(path, layer)
    if layer is not None:
        return layers[layer]
    return next(iter(layers.values()))


class ResidualBridge(nn.Module):
    def __init__(self, dim: int, hidden: int = 64, residual_scale: float = 1.0,
                 use_bias: bool = True, arch: str = "diagonal"):
        super().__init__()
        self.scale = residual_scale
        self.arch = arch
        if arch == "linear":
            self.linear = nn.Linear(dim, dim)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
        else:
            self.weight = nn.Parameter(torch.zeros(dim))
            self.bias = nn.Parameter(torch.zeros(dim)) if use_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "linear":
            return x + self.scale * self.linear(x)
        out = x + self.scale * self.weight * x
        if self.bias is not None:
            out = out + self.scale * self.bias
        return out

    def refine(self, x: torch.Tensor, loops: int) -> torch.Tensor:
        for _ in range(loops):
            x = self.forward(x)
        return x


def sample_rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True)).clamp_min(1e-6)


def evaluate(model: nn.Module, clean: torch.Tensor, std: float, noise: float, loops: int, seed: int = 1234) -> dict:
    gen = torch.Generator().manual_seed(seed)
    noisy = clean + noise * sample_rms(clean) * torch.randn(clean.shape, generator=gen)
    with torch.no_grad():
        pred = model.refine(noisy, loops)
        mse_in = torch.mean((noisy - clean) ** 2).item()
        mse_out = torch.mean((pred - clean) ** 2).item()
        cos = torch.mean(torch.nn.functional.cosine_similarity(noisy, clean, dim=-1)).item()
        cos_out = torch.mean(torch.nn.functional.cosine_similarity(pred, clean, dim=-1)).item()
    return {
        "loops": loops,
        "mse_in": mse_in,
        "mse_out": mse_out,
        "relative_mse_reduction": 1.0 - mse_out / mse_in if mse_in else 0.0,
        "cos_in": cos,
        "cos_out": cos_out,
    }


def train_layer(x: torch.Tensor, args, layer: int) -> tuple[ResidualBridge, dict, dict[int, dict]]:
    n, dim = x.shape
    if args.dry_run:
        x = x[: min(n, 16)]
    n = x.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + layer))
    x = x[perm]
    split = max(1, int(n * 0.8)) if n > 1 else 1
    train_x, val_x = x[:split], x[split:]
    if len(val_x) == 0:
        val_x = train_x
    sample_rms_mean = sample_rms(train_x).mean().item()
    model = ResidualBridge(dim, args.hidden, residual_scale=args.residual_scale,
                           use_bias=args.bias, arch=args.arch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(args.seed + layer + 1)
    model.train()
    for _ in range(args.epochs):
        noisy = train_x + args.noise * sample_rms(train_x) * torch.randn(train_x.shape, generator=gen)
        pred = model(noisy)
        loss = torch.mean((pred - train_x) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    loops = {str(t): evaluate(model, val_x, sample_rms_mean, args.noise, t) for t in (1, 2, 4)}
    best_t = max(loops, key=lambda k: loops[k]["relative_mse_reduction"])
    metrics = {
        "layer": layer,
        "n_samples": n,
        "train_samples": len(train_x),
        "val_samples": len(val_x),
        "dim": dim,
        "noise": args.noise,
        "std": sample_rms_mean,
        "best_loops": int(best_t),
        "best_relative_mse_reduction": loops[best_t]["relative_mse_reduction"],
        "loops": loops,
    }
    return model, metrics, loops


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", default="/tmp/qwen4_anchors_multi.bin")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--all-layers", action="store_true")
    ap.add_argument("--out-dir", default="/tmp/qwen4_bridge")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--residual-scale", type=float, default=1.0)
    ap.add_argument("--arch", choices=["diagonal", "linear"], default="diagonal")
    ap.add_argument("--bias", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    all_layers = load_anchor_layers(args.anchors, None if args.all_layers or args.layer is None else args.layer)
    if args.all_layers or args.layer is None:
        layers = sorted(all_layers)
    else:
        layers = [args.layer]

    bridges = {}
    all_metrics = {}
    for layer in layers:
        if layer not in all_layers:
            raise SystemExit(f"layer {layer} not present in anchors; available={sorted(all_layers)}")
        model, metrics, _ = train_layer(all_layers[layer], args, layer)
        bridges[str(layer)] = model.state_dict()
        all_metrics[str(layer)] = metrics
        print(f"layer {layer}: best_loops={metrics['best_loops']} rel_mse={metrics['best_relative_mse_reduction']:.4f} "
              f"val={metrics['val_samples']} dim={metrics['dim']}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / ("qwen4_multilayer_hidden_bridge.pt" if len(layers) > 1 else "qwen4_hidden_loop_bridge.pt")
    torch.save({"bridges": bridges, "metrics": all_metrics, "config": vars(args)}, ckpt)
    (out / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    print(f"saved {ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
