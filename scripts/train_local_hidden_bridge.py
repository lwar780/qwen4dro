#!/usr/bin/env python3
"""Train a small residual hidden-state loop/denoising bridge from local Qwen4 anchors.

Anchor format produced by the local llama-embedding hook:
  int32 layer_id, int32 token_id, int32 token_pos, int32 n_embd, then n_embd float32 values.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
from pathlib import Path

import torch
import torch.nn as nn


def load_anchors(path: str, layer: int | None = None) -> torch.Tensor:
    raw = Path(path).read_bytes()
    pos = 0
    rows = []
    while pos + 16 <= len(raw):
        lid, tid, tpos, nemb = struct.unpack_from("<iiii", raw, pos)
        pos += 16
        if pos + nemb * 4 > len(raw):
            break
        if layer is None or lid == layer:
            rows.append(torch.tensor(struct.unpack_from(f"<{nemb}f", raw, pos), dtype=torch.float32))
        pos += nemb * 4
    if not rows:
        raise SystemExit(f"no anchors found for layer {layer} in {path}")
    return torch.stack(rows)


class ResidualBridge(nn.Module):
    def __init__(self, dim: int, hidden: int, residual_scale: float = 1.0):
        super().__init__()
        self.scale = residual_scale
        self.linear = nn.Linear(dim, dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.linear(x)

    def refine(self, x: torch.Tensor, loops: int) -> torch.Tensor:
        for _ in range(loops):
            x = self.forward(x)
        return x


def evaluate(model: nn.Module, clean: torch.Tensor, std: float, noise: float, loops: int, seed: int = 1234) -> dict:
    gen = torch.Generator().manual_seed(seed)
    noisy = clean + noise * std * torch.randn(clean.shape, generator=gen)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", default="/tmp/qwen4_anchors_multi.bin")
    ap.add_argument("--layer", type=int, default=28)
    ap.add_argument("--out-dir", default="/tmp/qwen4_bridge")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    x = load_anchors(args.anchors, args.layer)
    n, dim = x.shape
    if args.dry_run:
        n = min(n, 16)
        x = x[:n]
    else:
        n = x.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))
    x = x[perm]
    split = max(1, int(n * 0.8)) if n > 1 else 1
    train_x, val_x = x[:split], x[split:]
    if len(val_x) == 0:
        val_x = train_x
    std = train_x.std().clamp_min(1e-6).item()

    model = ResidualBridge(dim, args.hidden, residual_scale=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(args.seed + 1)
    model.train()
    for epoch in range(args.epochs):
        noisy = train_x + args.noise * std * torch.randn(train_x.shape, generator=gen)
        pred = model(noisy)
        loss = torch.mean((pred - train_x) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    metrics = {
        "n_samples": n,
        "train_samples": len(train_x),
        "val_samples": len(val_x),
        "layer": args.layer,
        "dim": dim,
        "hidden": args.hidden,
        "noise": args.noise,
        "std": std,
        "final_train_mse": torch.mean((model(train_x) - train_x) ** 2).item(),
        "loops": {str(t): evaluate(model, val_x, std, args.noise, t) for t in (1, 2, 4)},
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "qwen4_hidden_loop_bridge.pt"
    torch.save({"state_dict": model.state_dict(), "config": vars(args), "metrics": metrics}, ckpt)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"saved {ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
