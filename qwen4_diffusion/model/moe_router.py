"""Dual-backend 256+1 fine-grained MoE dispatcher.

Routed experts stay frozen in packed IQ3_XXS GSQ-RCO bytes (98 bytes per 256
weights) for gate/up/down projections.  Forward selects top-k experts per
token, groups active tokens per selected expert, and dequantizes only the
selected experts' packed projections on the fly via the kernel layer when
available (Triton/torch, Metal/MLX, or NumPy reference fallback).  The routed
experts are never globally expanded to bf16 or re-quantized.

Trainable parameters are restricted to the router LoRA A/B and the shared
expert gate/up/down LoRA A/B.  The shared expert itself is SwiGLU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # package import when available
    from .deltanet import (
        Qwen4Config,
        array_nbytes,
        assign_trainable,
        backend_engine_info,
        ensure_backend_array,
        expand_dims,
        from_numpy,
        integer_array,
        is_backend_array,
        linear,
        lora_linear,
        make_trainable,
        reshape,
        resolve_backend,
        resolve_dtype,
        rms_norm,
        shape_of,
        silu_op,
        softmax_op,
        sum_op,
        take_rows,
        to_numpy,
        transpose2,
        zeros,
    )
except Exception:  # pragma: no cover - direct execution fallback
    from qwen4_diffusion.model.deltanet import (  # type: ignore
        Qwen4Config,
        array_nbytes,
        assign_trainable,
        backend_engine_info,
        ensure_backend_array,
        expand_dims,
        from_numpy,
        integer_array,
        is_backend_array,
        linear,
        lora_linear,
        make_trainable,
        reshape,
        resolve_backend,
        resolve_dtype,
        rms_norm,
        shape_of,
        silu_op,
        softmax_op,
        sum_op,
        take_rows,
        to_numpy,
        transpose2,
        zeros,
    )


IQ3_XXS_BLOCK_BYTES = 98
IQ3_XXS_BLOCK_WEIGHTS = 256
IQ3_XXS_GRID = np.asarray(
    (
        -1.0,
        -0.624508917,
        -0.351312429,
        -0.113894224,
        0.113894224,
        0.351312429,
        0.624508917,
        1.0,
    ),
    dtype=np.float32,
)

ALLOWED_MOE_LORA_RE = re.compile(
    r"^blk\.(\d+)\.moe\.(router|shared\.(?:gate|up|down))\.lora_(A|B)$"
)

# Cache only the resolved kernel callable (or None when unavailable).
_KERNEL_DEQUANT_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# IQ3_XXS reference pack / dequantize fallback (same layout as kernels)
# ---------------------------------------------------------------------------


def quantize_iq3_xxs_fallback(values: Any) -> np.ndarray:
    """Deterministically pack multiple-of-256 float values into 98-byte blocks."""

    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    if flat.size % IQ3_XXS_BLOCK_WEIGHTS != 0:
        raise ValueError(
            f"IQ3_XXS requires a multiple of {IQ3_XXS_BLOCK_WEIGHTS} values, "
            f"got {flat.size}"
        )
    n_blocks = flat.size // IQ3_XXS_BLOCK_WEIGHTS
    if n_blocks == 0:
        return np.zeros((0,), dtype=np.uint8)
    blocks = flat.reshape(n_blocks, IQ3_XXS_BLOCK_WEIGHTS)
    max_grid = float(np.max(np.abs(IQ3_XXS_GRID)))
    scales = np.max(np.abs(blocks), axis=1) / max_grid
    safe_scales = np.where(scales > 0.0, scales, 1.0).astype(np.float32)
    normalized = blocks / safe_scales[:, None]
    # Nearest grid level per weight.
    indices = np.empty_like(blocks, dtype=np.uint8)
    for start in range(0, n_blocks, 64):
        stop = min(n_blocks, start + 64)
        chunk = normalized[start:stop]
        distances = np.abs(chunk[..., None] - IQ3_XXS_GRID[None, None, :])
        indices[start:stop] = np.argmin(distances, axis=-1).astype(np.uint8)
    grouped = indices.reshape(n_blocks, 32, 8).astype(np.uint32)
    bits = np.zeros((n_blocks, 32), dtype=np.uint32)
    for k in range(8):
        bits |= grouped[..., k] << np.uint32(3 * k)
    payload = np.empty((n_blocks, 32, 3), dtype=np.uint8)
    payload[..., 0] = (bits & np.uint32(0xFF)).astype(np.uint8)
    payload[..., 1] = ((bits >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    payload[..., 2] = ((bits >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    payload = payload.reshape(n_blocks, 96)
    scale_bytes = np.ascontiguousarray(scales.astype("<f2")).view(np.uint8).reshape(
        n_blocks, 2
    )
    packed = np.concatenate([scale_bytes, payload], axis=1).reshape(-1)
    return np.ascontiguousarray(packed, dtype=np.uint8)


def dequantize_iq3_xxs_fallback(packed: Any, n_elements: Optional[int] = None) -> np.ndarray:
    """Vectorized NumPy reference dequantizer for 98-byte IQ3_XXS blocks."""

    if isinstance(packed, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(packed, dtype=np.uint8)
    else:
        raw = np.ascontiguousarray(np.asarray(packed, dtype=np.uint8).reshape(-1))
    if raw.size % IQ3_XXS_BLOCK_BYTES != 0:
        raise ValueError(
            f"packed byte length {raw.size} is not a multiple of {IQ3_XXS_BLOCK_BYTES}"
        )
    n_blocks = raw.size // IQ3_XXS_BLOCK_BYTES
    total = n_blocks * IQ3_XXS_BLOCK_WEIGHTS
    n_out = total if n_elements is None else int(n_elements)
    if n_out < 0 or n_out > total:
        raise ValueError(f"n_elements {n_out} out of range for {total} weights")
    if n_out == 0:
        return np.zeros((0,), dtype=np.float32)
    blocks = raw.reshape(n_blocks, IQ3_XXS_BLOCK_BYTES)
    scales = (
        np.ascontiguousarray(blocks[:, :2])
        .view("<f2")
        .reshape(-1)
        .astype(np.float32)
    )
    payload = blocks[:, 2:]
    groups = payload.reshape(n_blocks, 32, 3).astype(np.uint32)
    bits = (
        groups[..., 0]
        | (groups[..., 1] << np.uint32(8))
        | (groups[..., 2] << np.uint32(16))
    )
    indices = np.empty((n_blocks, 32, 8), dtype=np.uint8)
    for k in range(8):
        indices[..., k] = ((bits >> np.uint32(3 * k)) & np.uint32(7)).astype(
            np.uint8
        )
    values = scales[:, None] * IQ3_XXS_GRID[indices.reshape(n_blocks, 256)]
    return np.ascontiguousarray(values.reshape(-1)[:n_out], dtype=np.float32)


def _resolve_kernel_dequantize(backend: str) -> Any:
    if backend in _KERNEL_DEQUANT_CACHE:
        return _KERNEL_DEQUANT_CACHE[backend]
    fn = None
    candidates: List[Tuple[str, str]] = []
    if backend == "mlx":
        candidates = [
            ("qwen4_diffusion.kernels.gsq_metal", "mlx"),
            ("qwen4_diffusion.kernels.gsq_triton", "mlx"),
        ]
    elif backend == "torch":
        candidates = [("qwen4_diffusion.kernels.gsq_triton", "torch")]
    else:
        candidates = [
            ("qwen4_diffusion.kernels.gsq_triton", "numpy"),
            ("qwen4_diffusion.kernels.gsq_metal", "numpy"),
        ]
    for module_name, mode in candidates:
        try:
            module = __import__(module_name, fromlist=["dequantize"])
            candidate = getattr(module, "dequantize", None)
            if candidate is not None:
                fn = (candidate, mode)
                break
        except Exception:
            continue
    _KERNEL_DEQUANT_CACHE[backend] = fn
    return fn


def _dequantize_iq3(
    packed_row: Any, n_elements: int, backend: str, dtype: Any
) -> Any:
    """Dequantize one expert projection row, preferring the kernel layer."""

    packed_np = np.asarray(packed_row, dtype=np.uint8).reshape(-1)
    resolved = _resolve_kernel_dequantize(backend)
    if resolved is not None:
        kernel_fn, mode = resolved
        try:
            result = kernel_fn(
                packed_np,
                "IQ3_XXS",
                n_elements=int(n_elements),
                backend=mode,
            )
            if result is not None:
                return ensure_backend_array(result, backend, dtype)
        except Exception:
            # Fall through to the built-in reference implementation; the
            # packed bytes are input-only and remain untouched.
            result = None
    result_np = dequantize_iq3_xxs_fallback(packed_np, n_elements=int(n_elements))
    return from_numpy(result_np, backend, dtype)


def _packed_experts_for_shape(
    rng: np.random.Generator, num_experts: int, out_dim: int, in_dim: int
) -> np.ndarray:
    """Create deterministic valid packed IQ3_XXS bytes [E, n_blocks * 98]."""

    n_elements = int(out_dim) * int(in_dim)
    n_blocks = max(1, (n_elements + IQ3_XXS_BLOCK_WEIGHTS - 1) // IQ3_XXS_BLOCK_WEIGHTS)
    # Random valid 3-bit grid indices -> valid packed blocks (no global float
    # materialization of experts is kept anywhere).
    indices = rng.integers(
        0, 8, size=(num_experts, n_blocks, 32, 8), dtype=np.uint8
    )
    bits = np.zeros((num_experts, n_blocks, 32), dtype=np.uint32)
    for k in range(8):
        bits |= indices[..., k].astype(np.uint32) << np.uint32(3 * k)
    payload = np.empty((num_experts, n_blocks, 32, 3), dtype=np.uint8)
    payload[..., 0] = (bits & np.uint32(0xFF)).astype(np.uint8)
    payload[..., 1] = ((bits >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    payload[..., 2] = ((bits >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    payload = payload.reshape(num_experts, n_blocks, 96)
    scales = rng.uniform(0.004, 0.02, size=(num_experts, n_blocks)).astype(np.float16)
    scale_bytes = (
        np.ascontiguousarray(scales.astype("<f2"))
        .view(np.uint8)
        .reshape(num_experts, n_blocks, 2)
    )
    blocks = np.empty((num_experts, n_blocks, IQ3_XXS_BLOCK_BYTES), dtype=np.uint8)
    blocks[..., :2] = scale_bytes
    blocks[..., 2:] = payload
    packed = blocks.reshape(num_experts, n_blocks * IQ3_XXS_BLOCK_BYTES)
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    packed.setflags(write=False)
    return packed


class MoEBlock:
    """Sparse top-k routed MoE with frozen IQ3_XXS experts and LoRA adapters."""

    def __init__(
        self,
        config: Any,
        layer_idx: int,
        backend: str = "auto",
        seed: int = 0,
        dtype: Any = None,
    ) -> None:
        self.config = config
        self.layer_idx = int(layer_idx)
        self.backend = resolve_backend(backend)
        self.dtype = resolve_dtype(self.backend, dtype)
        self.hidden_size = int(config.hidden_size)
        self.intermediate_size = int(config.moe_intermediate_size)
        self.shared_intermediate_size = int(config.shared_expert_intermediate_size)
        self.num_experts = int(config.num_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        if self.num_experts <= 0:
            raise ValueError("MoE requires at least one routed expert")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError("num_experts_per_tok must be in [1, num_routed_experts]")
        self.lora_rank = max(1, int(getattr(config, "lora_rank", 32)))
        lora_alpha = float(getattr(config, "lora_alpha", 2 * self.lora_rank))
        self.lora_scale = lora_alpha / float(self.lora_rank)
        self._prefix = f"blk.{self.layer_idx}.moe"
        self._frozen: Dict[str, Any] = {}
        self._trainable: Dict[str, Any] = {}
        self._trainable_order: List[str] = []

        rng = np.random.default_rng(int(seed) + 3001 * self.layer_idx + 41)

        # Valid packed IQ3_XXS experts; kept as immutable NumPy byte matrices.
        self.packed_gate = _packed_experts_for_shape(
            rng, self.num_experts, self.intermediate_size, self.hidden_size
        )
        self.packed_up = _packed_experts_for_shape(
            rng, self.num_experts, self.intermediate_size, self.hidden_size
        )
        self.packed_down = _packed_experts_for_shape(
            rng, self.num_experts, self.hidden_size, self.intermediate_size
        )
        self.packed_experts = {
            "gate": self.packed_gate,
            "up": self.packed_up,
            "down": self.packed_down,
        }
        # Convenience alias used by some diagnostics.
        self.expert_packed = self.packed_experts
        self.routed_expert_shapes = {
            "gate": (self.intermediate_size, self.hidden_size),
            "up": (self.intermediate_size, self.hidden_size),
            "down": (self.hidden_size, self.intermediate_size),
        }
        self.expert_blocks = {
            key: int(array.shape[1] // IQ3_XXS_BLOCK_BYTES)
            for key, array in self.packed_experts.items()
        }
        self.packed_bytes_total = int(
            sum(int(array.nbytes) for array in self.packed_experts.values())
        )
        self.packed_bytes_per_expert = int(
            sum(int(self.expert_blocks[k]) * IQ3_XXS_BLOCK_BYTES for k in self.expert_blocks)
        )

        def base_w(out_dim: int, in_dim: int) -> np.ndarray:
            std = 0.5 / math.sqrt(max(1, in_dim))
            return rng.normal(0.0, std, size=(out_dim, in_dim)).astype(np.float32)

        frozen_np = {
            "norm.weight": np.ones((self.hidden_size,), dtype=np.float32),
            "router.weight": base_w(self.num_experts, self.hidden_size),
            "shared.gate.weight": base_w(
                self.shared_intermediate_size, self.hidden_size
            ),
            "shared.up.weight": base_w(
                self.shared_intermediate_size, self.hidden_size
            ),
            "shared.down.weight": base_w(
                self.hidden_size, self.shared_intermediate_size
            ),
        }
        for local_name, value in frozen_np.items():
            tensor = from_numpy(value, self.backend, self.dtype)
            full_name = f"{self._prefix}.{local_name}"
            self._frozen[full_name] = tensor
            setattr(self, local_name.replace(".", "_"), tensor)

        lora_specs = [
            ("router", self.hidden_size, self.num_experts),
            ("shared.gate", self.hidden_size, self.shared_intermediate_size),
            ("shared.up", self.hidden_size, self.shared_intermediate_size),
            ("shared.down", self.shared_intermediate_size, self.hidden_size),
        ]
        for name, in_dim, out_dim in lora_specs:
            # Canonical adapter orientation: A [rank, in], B [out, rank].
            a = rng.normal(0.0, 0.02, size=(self.lora_rank, in_dim)).astype(np.float32)
            b = rng.normal(0.0, 0.02, size=(out_dim, self.lora_rank)).astype(np.float32)
            name_a = f"{self._prefix}.{name}.lora_A"
            name_b = f"{self._prefix}.{name}.lora_B"
            self._trainable[name_a] = make_trainable(a, self.backend, self.dtype)
            self._trainable[name_b] = make_trainable(b, self.backend, self.dtype)
            self._trainable_order.extend([name_a, name_b])

    # -- parameter API ------------------------------------------------------

    @property
    def trainable_names(self) -> List[str]:
        return list(self._trainable_order)

    def trainable_parameters(self) -> Dict[str, Any]:
        return {name: self._trainable[name] for name in self._trainable_order}

    def all_parameters(self) -> Dict[str, Any]:
        out = dict(self._frozen)
        for key, array in self.packed_experts.items():
            out[f"{self._prefix}.experts.{key}.packed"] = array
        out.update(self.trainable_parameters())
        return out

    def get_trainable_state(self) -> Dict[str, Any]:
        return self.trainable_parameters()

    def _resolve_name(self, name: str) -> str:
        if name in self._trainable:
            return name
        candidate = f"{self._prefix}.{name}"
        if candidate in self._trainable:
            return candidate
        raise ValueError(f"unknown trainable parameter {name!r} for {self._prefix}")

    def set_trainable_value(self, name: str, value: Any) -> "MoEBlock":
        full = self._resolve_name(name)
        self._trainable[full] = assign_trainable(
            self._trainable[full], value, self.backend, self.dtype
        )
        return self

    def get_trainable_value(self, name: str) -> Any:
        return self._trainable[self._resolve_name(name)]

    def set_trainable_state(self, state: Dict[str, Any]) -> "MoEBlock":
        for name, value in dict(state).items():
            self.set_trainable_value(name, value)
        return self

    def zero_grad(self) -> None:
        if self.backend == "torch":
            for param in self._trainable.values():
                if getattr(param, "grad", None) is not None:
                    param.grad = None

    def trainable_state_numpy(self) -> Dict[str, np.ndarray]:
        return {
            name: np.array(to_numpy(self._trainable[name]), copy=True)
            for name in self._trainable_order
        }

    def load_trainable_state_numpy(self, state: Dict[str, Any]) -> "MoEBlock":
        self.set_trainable_state(state)
        return self

    def _lora(self, name: str) -> Tuple[Any, Any]:
        a = self._trainable[f"{self._prefix}.{name}.lora_A"]
        b = self._trainable[f"{self._prefix}.{name}.lora_B"]
        return a, b

    # -- forward ------------------------------------------------------------

    def forward(self, x: Any) -> Tuple[Any, Dict[str, Any]]:
        """Run the MoE FFN on ``x`` ``[B, T, H]``.

        Returns ``(out, aux)`` where ``out`` is the combined routed + shared
        SwiGLU expert output and ``aux`` contains top-k router weights/indices
        plus packed-byte dequantization counters.
        """

        x = ensure_backend_array(x, self.backend, self.dtype)
        shp = shape_of(x)
        if len(shp) != 3:
            raise ValueError(f"MoEBlock expects x [B,T,H], got {shp}")
        batch, seq_len, hidden = shp
        if hidden != self.hidden_size:
            raise ValueError(
                f"hidden size mismatch: expected {self.hidden_size}, got {hidden}"
            )
        num_tokens = batch * seq_len
        x_flat = reshape(x, (num_tokens, self.hidden_size), self.backend)
        xn = rms_norm(x_flat, self.norm_weight, self.backend)

        # Router base + LoRA.
        router_a, router_b = self._lora("router")
        base_logits = linear(xn, self.router_weight, self.backend)
        router_delta = (
            xn @ transpose2(router_a, self.backend)
        ) @ transpose2(router_b, self.backend)
        router_logits = base_logits + router_delta * self.lora_scale

        logits_np = np.asarray(to_numpy(router_logits), dtype=np.float64)
        topk_idx_np = np.argsort(-logits_np, axis=1, kind="stable")[
            :, : self.top_k
        ].astype(np.int64)  # [N, K]
        # Build a constant one-hot selector to gather selected logits in a
        # backend-neutral differentiable way.
        mask_np = np.zeros((num_tokens, self.num_experts, self.top_k), dtype=np.float32)
        row_ids = np.arange(num_tokens)[:, None]
        col_ids = np.arange(self.top_k)[None, :]
        mask_np[row_ids, topk_idx_np, col_ids] = 1.0
        mask = from_numpy(mask_np, self.backend, self.dtype)
        selected_logits = sum_op(
            expand_dims(router_logits, -1, self.backend) * mask,
            axis=1,
            keepdims=False,
            backend=self.backend,
        )  # [N, K]
        topk_weights = softmax_op(selected_logits, axis=-1, backend=self.backend)

        out_flat = zeros(
            self.backend, (num_tokens, self.hidden_size), self.dtype
        )
        experts_dequantized = 0
        dequantize_calls = 0
        packed_bytes_dequantized = 0
        active_pairs = 0
        active_experts: List[int] = []
        unique_experts = np.unique(topk_idx_np)
        for expert_id in unique_experts.tolist():
            pairs = np.argwhere(topk_idx_np == int(expert_id))  # [m, 2] (row, k)
            if pairs.size == 0:
                continue
            rows = pairs[:, 0].astype(np.int64)
            slots = pairs[:, 1].astype(np.int64)
            m = int(rows.size)
            active_experts.append(int(expert_id))
            active_pairs += m

            x_sub = take_rows(xn, rows, self.backend)
            w_rows = take_rows(topk_weights, rows, self.backend)  # [m, K]
            one_hot_np = np.zeros((m, self.top_k), dtype=np.float32)
            one_hot_np[np.arange(m), slots] = 1.0
            one_hot = from_numpy(one_hot_np, self.backend, self.dtype)
            w_sub = sum_op(
                w_rows * one_hot, axis=-1, keepdims=True, backend=self.backend
            )  # [m, 1]

            dequantized: Dict[str, Any] = {}
            for proj in ("gate", "up", "down"):
                packed_row = self.packed_experts[proj][int(expert_id)]
                out_dim, in_dim = self.routed_expert_shapes[proj]
                flat_weight = _dequantize_iq3(
                    packed_row,
                    out_dim * in_dim,
                    self.backend,
                    self.dtype,
                )
                weight = reshape(
                    flat_weight, (out_dim, in_dim), self.backend
                )
                dequantized[proj] = weight
                dequantize_calls += 1
                packed_bytes_dequantized += int(
                    self.expert_blocks[proj] * IQ3_XXS_BLOCK_BYTES
                )
            experts_dequantized += 1

            gate = x_sub @ transpose2(dequantized["gate"], self.backend)
            up = x_sub @ transpose2(dequantized["up"], self.backend)
            act = silu_op(gate, self.backend) * up
            expert_out = act @ transpose2(dequantized["down"], self.backend)
            weighted = expert_out * w_sub  # [m, H]

            # Scatter back to [N, H] without in-place writes (MLX-safe).
            selector_np = np.zeros((num_tokens, m), dtype=np.float32)
            selector_np[rows, np.arange(m)] = 1.0
            selector = from_numpy(selector_np, self.backend, self.dtype)
            out_flat = out_flat + selector @ weighted

        # Shared expert: frozen SwiGLU base + trainable gate/up/down LoRA.
        sg_a, sg_b = self._lora("shared.gate")
        su_a, su_b = self._lora("shared.up")
        sd_a, sd_b = self._lora("shared.down")
        shared_gate = lora_linear(
            xn, self.shared_gate_weight, sg_a, sg_b, self.lora_scale, self.backend
        )
        shared_up = lora_linear(
            xn, self.shared_up_weight, su_a, su_b, self.lora_scale, self.backend
        )
        shared_act = silu_op(shared_gate, self.backend) * shared_up
        shared_out = lora_linear(
            shared_act,
            self.shared_down_weight,
            sd_a,
            sd_b,
            self.lora_scale,
            self.backend,
        )
        out_flat = out_flat + shared_out
        out = reshape(out_flat, (batch, seq_len, self.hidden_size), self.backend)

        aux: Dict[str, Any] = {
            "router_weights": reshape(
                topk_weights, (batch, seq_len, self.top_k), self.backend
            ),
            "topk_indices": reshape(
                integer_array(topk_idx_np, self.backend),
                (batch, seq_len, self.top_k),
                self.backend,
            ),
            "topk_indices_numpy": topk_idx_np.reshape(
                batch, seq_len, self.top_k
            ),
            "active_experts": active_experts,
            "experts_dequantized": int(experts_dequantized),
            "dequantize_calls": int(dequantize_calls),
            "packed_bytes_dequantized": int(packed_bytes_dequantized),
            "total_packed_bytes": int(self.packed_bytes_total),
            "packed_fraction_dequantized": float(
                packed_bytes_dequantized / max(1, self.packed_bytes_total)
            ),
            "active_token_expert_pairs": int(active_pairs),
            "num_tokens": int(num_tokens),
            "top_k": int(self.top_k),
            "num_routed_experts": int(self.num_experts),
            "shared_expert_used": True,
            "packed_experts_untouched": True,
        }
        return out, aux


# ---------------------------------------------------------------------------
# CLI dry-run
# ---------------------------------------------------------------------------


def _scalar_count(values: Dict[str, Any]) -> int:
    total = 0
    for value in values.values():
        n = 1
        for dim in shape_of(value):
            n *= int(dim)
        total += n
    return total


def run_dry_run(
    backend: str = "auto",
    seq_len: int = 8,
    seed: int = 0,
    check_grad: bool = False,
) -> Dict[str, Any]:
    resolved = resolve_backend(backend)
    config = Qwen4Config.tiny(num_hidden_layers=4)
    layer = MoEBlock(config, layer_idx=3, backend=resolved, seed=seed)
    hidden = config.hidden_size
    rng = np.random.default_rng(int(seed) + 777)
    x_np = rng.normal(0.0, 0.5, size=(1, int(seq_len), hidden)).astype(np.float32)
    x = from_numpy(x_np, resolved, layer.dtype)

    # Packed expert layout / immutability checks.
    packed_shapes = {
        key: list(shape_of(array)) for key, array in layer.packed_experts.items()
    }
    packed_bytes_expected = sum(
        int(layer.num_experts * layer.expert_blocks[key] * IQ3_XXS_BLOCK_BYTES)
        for key in ("gate", "up", "down")
    )
    hashes_before = {
        key: hashlib.sha256(array.tobytes()).hexdigest()
        for key, array in layer.packed_experts.items()
    }

    out, aux = layer.forward(x)
    out_np = to_numpy(out)
    finite = bool(np.all(np.isfinite(out_np)))
    hashes_after = {
        key: hashlib.sha256(array.tobytes()).hexdigest()
        for key, array in layer.packed_experts.items()
    }
    packed_untouched = hashes_before == hashes_after
    packed_shapes_ok = all(
        packed_shapes[key][0] == config.num_routed_experts
        and packed_shapes[key][1] % IQ3_XXS_BLOCK_BYTES == 0
        and packed_shapes[key][1] == layer.expert_blocks[key] * IQ3_XXS_BLOCK_BYTES
        for key in ("gate", "up", "down")
    )
    packed_bytes_ok = int(layer.packed_bytes_total) == int(packed_bytes_expected)
    active_only = bool(
        aux["experts_dequantized"] <= min(layer.num_experts, int(seq_len) * layer.top_k)
        and aux["dequantize_calls"] == 3 * aux["experts_dequantized"]
        and aux["packed_bytes_dequantized"] <= layer.packed_bytes_total
        and aux["packed_bytes_dequantized"]
        == aux["experts_dequantized"] * layer.packed_bytes_per_expert
        and not hasattr(layer, "expert_weights")
    )

    # Quick local reference pack/unpack roundtrip check.
    sample = rng.normal(0.0, 0.05, size=(IQ3_XXS_BLOCK_WEIGHTS,)).astype(np.float32)
    roundtrip = dequantize_iq3_xxs_fallback(
        quantize_iq3_xxs_fallback(sample), IQ3_XXS_BLOCK_WEIGHTS
    )
    roundtrip_err = float(np.max(np.abs(sample - roundtrip)))

    trainable = layer.trainable_parameters()
    names = list(trainable.keys())
    regex_ok = all(bool(ALLOWED_MOE_LORA_RE.match(name)) for name in names)
    scalar_count = _scalar_count(trainable)

    grad_check_ok = True
    grad_details: Dict[str, Any] = {
        "requested": bool(check_grad),
        "trainable_tensor_count": len(names),
        "trainable_scalar_count": scalar_count,
    }
    if check_grad:
        if resolved == "torch":
            import torch

            layer.zero_grad()
            scalar = (out * out).sum()
            scalar.backward()
            nonfinite: List[str] = []
            nonzero = 0
            max_abs = 0.0
            all_params = True
            for name, param in trainable.items():
                if not isinstance(param, torch.nn.Parameter) or not param.requires_grad:
                    all_params = False
                if param.grad is None:
                    nonfinite.append(name)
                    continue
                g = param.grad.detach().cpu().numpy()
                if not np.all(np.isfinite(g)):
                    nonfinite.append(name)
                if float(np.max(np.abs(g))) > 0.0:
                    nonzero += 1
                max_abs = max(max_abs, float(np.max(np.abs(g))))
            grad_details.update(
                {
                    "mode": "torch_backward",
                    "all_parameters_are_torch_parameters": bool(all_params),
                    "nonfinite_or_none": nonfinite,
                    "nonzero_grad_tensors": nonzero,
                    "max_abs_grad": max_abs,
                }
            )
            grad_check_ok = bool(
                all_params and not nonfinite and nonzero > 0 and np.isfinite(max_abs)
            )
        elif resolved == "mlx":
            import mlx.core as mx

            orig_state = layer.get_trainable_state()

            def loss_fn(state_dict: Dict[str, Any]) -> Any:
                layer.set_trainable_state(state_dict)
                o, _ = layer.forward(x)
                return mx.sum(o * o)

            value, grads = mx.value_and_grad(loss_fn)(orig_state)
            layer.set_trainable_state(orig_state)
            nonfinite_mlx: List[str] = []
            nonzero_mlx = 0
            max_abs_mlx = 0.0
            for name in names:
                g = to_numpy(grads[name])
                if not np.all(np.isfinite(g)):
                    nonfinite_mlx.append(name)
                if float(np.max(np.abs(g))) > 0.0:
                    nonzero_mlx += 1
                max_abs_mlx = max(max_abs_mlx, float(np.max(np.abs(g))))
            grad_details.update(
                {
                    "mode": "mlx_value_and_grad",
                    "loss_scalar": float(to_numpy(value)),
                    "nonfinite": nonfinite_mlx,
                    "nonzero_grad_tensors": nonzero_mlx,
                    "max_abs_grad": max_abs_mlx,
                }
            )
            grad_check_ok = bool(
                not nonfinite_mlx and nonzero_mlx > 0 and np.isfinite(max_abs_mlx)
            )
        else:
            eps = 1.0e-3
            base_state = layer.trainable_state_numpy()
            probe_names = [names[0], names[-1]]
            probes = []
            for probe_name in probe_names:
                arr = base_state[probe_name].copy()
                flat = arr.reshape(-1)
                if flat.size == 0:
                    continue
                index = int(flat.size // 2)
                orig_val = float(flat[index])
                plus = {k: v.copy() for k, v in base_state.items()}
                minus = {k: v.copy() for k, v in base_state.items()}
                plus[probe_name].reshape(-1)[index] = orig_val + eps
                minus[probe_name].reshape(-1)[index] = orig_val - eps
                layer.load_trainable_state_numpy(plus)
                o_plus, _ = layer.forward(x)
                s_plus = float(np.sum(to_numpy(o_plus) ** 2))
                layer.load_trainable_state_numpy(minus)
                o_minus, _ = layer.forward(x)
                s_minus = float(np.sum(to_numpy(o_minus) ** 2))
                deriv = (s_plus - s_minus) / (2.0 * eps)
                probes.append(
                    {
                        "name": probe_name,
                        "index": index,
                        "derivative": float(deriv),
                        "finite": bool(np.isfinite(deriv)),
                        "nonzero": bool(abs(deriv) > 0.0),
                    }
                )
            layer.load_trainable_state_numpy(base_state)
            grad_details.update(
                {
                    "mode": "numpy_finite_difference",
                    "probes": probes,
                }
            )
            grad_check_ok = bool(
                probes
                and all(p["finite"] for p in probes)
                and any(p["nonzero"] for p in probes)
            )

    # Convert aux tensors to JSON-friendly representations.
    aux_indices = to_numpy(aux["topk_indices"])
    return {
        "module": "qwen4_diffusion.model.moe_router",
        "mode": "dry-run",
        "backend_requested": backend,
        "backend_resolved": resolved,
        "engine": backend_engine_info(resolved),
        "config": {
            "hidden_size": config.hidden_size,
            "num_routed_experts": config.num_routed_experts,
            "top_k": config.num_experts_per_tok,
            "moe_intermediate_size": config.moe_intermediate_size,
            "shared_expert_intermediate_size": config.shared_expert_intermediate_size,
            "lora_rank": layer.lora_rank,
        },
        "seq_len": int(seq_len),
        "output_shape": list(shape_of(out)),
        "output_finite": finite,
        "routed_experts": {
            "count": int(layer.num_experts),
            "packed_shapes": packed_shapes,
            "blocks_per_projection": dict(layer.expert_blocks),
            "packed_bytes_total": int(layer.packed_bytes_total),
            "packed_bytes_per_expert": int(layer.packed_bytes_per_expert),
            "packed_shapes_ok": bool(packed_shapes_ok),
            "packed_bytes_ok": bool(packed_bytes_ok),
            "packed_bytes_untouched": bool(packed_untouched),
            "never_expanded_globally": bool(not hasattr(layer, "expert_weights")),
        },
        "routing": {
            "experts_dequantized": int(aux["experts_dequantized"]),
            "dequantize_calls": int(aux["dequantize_calls"]),
            "packed_bytes_dequantized": int(aux["packed_bytes_dequantized"]),
            "packed_fraction_dequantized": float(aux["packed_fraction_dequantized"]),
            "active_token_expert_pairs": int(aux["active_token_expert_pairs"]),
            "active_experts": list(aux["active_experts"]),
            "topk_indices_first_row": aux_indices[0, 0, :].tolist(),
            "active_only_dequantization": active_only,
        },
        "shared_expert": {
            "intermediate_size": config.shared_expert_intermediate_size,
            "used": bool(aux["shared_expert_used"]),
            "lora_scale": float(layer.lora_scale),
        },
        "iq3_reference_roundtrip_max_abs_error": roundtrip_err,
        "trainable_tensor_count": len(names),
        "trainable_scalar_count": scalar_count,
        "trainable_names": names,
        "trainable_names_match_lora_regex": bool(regex_ok),
        "grad_check_requested": bool(check_grad),
        "grad_check": bool(grad_check_ok),
        "grad_details": grad_details,
        "ok": bool(
            finite
            and packed_shapes_ok
            and packed_bytes_ok
            and packed_untouched
            and active_only
            and regex_ok
            and (grad_check_ok if check_grad else True)
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MoE IQ3_XXS router dry-run")
    parser.add_argument("--dry-run", action="store_true", help="run synthetic smoke test")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "torch", "mlx", "numpy"],
        help="execution backend",
    )
    parser.add_argument("--seq-len", type=int, default=8, help="tokens per call")
    parser.add_argument("--seed", type=int, default=0, help="deterministic seed")
    parser.add_argument(
        "--check-grad",
        action="store_true",
        help="check LoRA gradients / finite-difference sensitivity",
    )
    args = parser.parse_args(argv)
    summary = run_dry_run(
        backend=args.backend,
        seq_len=args.seq_len,
        seed=args.seed,
        check_grad=bool(args.check_grad),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("ok", False) else 1


if __name__ == "__main__":
    sys.exit(main())
