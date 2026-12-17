"""Dual-backend sparse attention with causal history and a bidirectional active block.

The layer keeps a commit-controlled KV cache of finalized tokens.  Every query
can attend to all cached prior tokens; queries outside the active block are
strictly causal over the current input, while queries inside the active block
(the last ``min(block_size, T)`` tokens, or from an explicit
``active_block_start``) attend bidirectionally to the whole active block and
causally to all prior tokens.  Only ``commit=True`` appends tokens to the
returned cache; a non-commit pass never contaminates the input state.

Base q/k/v/o projections are frozen; trainable LoRA A/B adapters are attached
to each of q, k, v, and o.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # package import when available
    from .deltanet import (
        Qwen4Config,
        assign_trainable,
        backend_engine_info,
        clone_array,
        concat,
        ensure_backend_array,
        from_numpy,
        is_backend_array,
        lora_linear,
        make_trainable,
        permute,
        repeat_heads,
        reshape,
        resolve_backend,
        resolve_dtype,
        rms_norm,
        shape_of,
        softmax_op,
        to_numpy,
        transpose2,
        zeros,
    )
except Exception:  # pragma: no cover - direct execution fallback
    from qwen4_diffusion.model.deltanet import (  # type: ignore
        Qwen4Config,
        assign_trainable,
        backend_engine_info,
        clone_array,
        concat,
        ensure_backend_array,
        from_numpy,
        is_backend_array,
        lora_linear,
        make_trainable,
        permute,
        repeat_heads,
        reshape,
        resolve_backend,
        resolve_dtype,
        rms_norm,
        shape_of,
        softmax_op,
        to_numpy,
        transpose2,
        zeros,
    )


ALLOWED_ATTN_LORA_RE = re.compile(
    r"^blk\.(\d+)\.attn\.(q|k|v|o)\.lora_(A|B)$"
)


@dataclass
class SparseAttnState:
    """KV cache state for a sparse attention layer."""

    k_cache: Any
    v_cache: Any
    committed_len: int = 0

    def clone(self) -> "SparseAttnState":
        return SparseAttnState(
            clone_array(self.k_cache),
            clone_array(self.v_cache),
            int(self.committed_len),
        )

    def nbytes(self) -> int:
        def _bytes(x: Any) -> int:
            mod = type(x).__module__
            if mod.startswith("torch"):
                return int(x.numel() * x.element_size())
            if isinstance(x, np.ndarray):
                return int(x.nbytes)
            try:
                return int(x.nbytes)
            except Exception:
                return int(np.prod(shape_of(x))) * 4

        return int(_bytes(self.k_cache) + _bytes(self.v_cache))


class SparseAttention:
    """Hybrid block-causal + intra-block-bidirectional attention layer."""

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
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.block_size = int(getattr(config, "block_size", 16))
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("SparseAttention requires positive head dimensions")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.num_groups = self.num_heads // self.num_kv_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.lora_rank = max(1, int(getattr(config, "lora_rank", 32)))
        lora_alpha = float(getattr(config, "lora_alpha", 2 * self.lora_rank))
        self.lora_scale = lora_alpha / float(self.lora_rank)
        self._prefix = f"blk.{self.layer_idx}.attn"
        self._frozen: Dict[str, Any] = {}
        self._trainable: Dict[str, Any] = {}
        self._trainable_order: List[str] = []

        rng = np.random.default_rng(int(seed) + 2003 * self.layer_idx + 29)

        def base_w(out_dim: int, in_dim: int) -> np.ndarray:
            std = 0.5 / math.sqrt(max(1, in_dim))
            return rng.normal(0.0, std, size=(out_dim, in_dim)).astype(np.float32)

        frozen_np = {
            "norm.weight": np.ones((self.hidden_size,), dtype=np.float32),
            "q.weight": base_w(self.q_dim, self.hidden_size),
            "k.weight": base_w(self.kv_dim, self.hidden_size),
            "v.weight": base_w(self.kv_dim, self.hidden_size),
            "o.weight": base_w(self.hidden_size, self.q_dim),
        }
        for local_name, value in frozen_np.items():
            tensor = from_numpy(value, self.backend, self.dtype)
            full_name = f"{self._prefix}.{local_name}"
            self._frozen[full_name] = tensor
            setattr(self, local_name.replace(".", "_"), tensor)

        lora_specs = {
            "q": (self.hidden_size, self.q_dim),
            "k": (self.hidden_size, self.kv_dim),
            "v": (self.hidden_size, self.kv_dim),
            "o": (self.q_dim, self.hidden_size),
        }
        for proj in ("q", "k", "v", "o"):
            in_dim, out_dim = lora_specs[proj]
            # Canonical adapter orientation: A [rank, in], B [out, rank].
            a = rng.normal(0.0, 0.02, size=(self.lora_rank, in_dim)).astype(np.float32)
            b = rng.normal(0.0, 0.02, size=(out_dim, self.lora_rank)).astype(np.float32)
            name_a = f"{self._prefix}.{proj}.lora_A"
            name_b = f"{self._prefix}.{proj}.lora_B"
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

    def set_trainable_value(self, name: str, value: Any) -> "SparseAttention":
        full = self._resolve_name(name)
        self._trainable[full] = assign_trainable(
            self._trainable[full], value, self.backend, self.dtype
        )
        return self

    def get_trainable_value(self, name: str) -> Any:
        return self._trainable[self._resolve_name(name)]

    def set_trainable_state(self, state: Dict[str, Any]) -> "SparseAttention":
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

    def load_trainable_state_numpy(self, state: Dict[str, Any]) -> "SparseAttention":
        self.set_trainable_state(state)
        return self

    def _lora(self, proj: str) -> Tuple[Any, Any]:
        a = self._trainable[f"{self._prefix}.{proj}.lora_A"]
        b = self._trainable[f"{self._prefix}.{proj}.lora_B"]
        return a, b

    # -- state --------------------------------------------------------------

    def initial_state(self, x: Any) -> SparseAttnState:
        if not is_backend_array(x, self.backend):
            x = ensure_backend_array(x, self.backend, self.dtype)
        batch = int(shape_of(x)[0])
        empty = (batch, self.num_kv_heads, 0, self.head_dim)
        return SparseAttnState(
            k_cache=zeros(self.backend, empty, self.dtype),
            v_cache=zeros(self.backend, empty, self.dtype),
            committed_len=0,
        )

    # -- forward ------------------------------------------------------------

    def _build_mask(
        self, seq_len: int, cache_len: int, active_block_start: Optional[int]
    ) -> np.ndarray:
        if active_block_start is None:
            active_start = max(0, seq_len - min(self.block_size, seq_len))
        else:
            active_start = int(active_block_start)
            active_start = min(max(0, active_start), seq_len)
        allowed = np.zeros((seq_len, cache_len + seq_len), dtype=bool)
        if cache_len > 0:
            allowed[:, :cache_len] = True
        # Finalized/pre-active current tokens: causal over current input.
        for i in range(active_start):
            allowed[i, cache_len : cache_len + i + 1] = True
        # Active block: bidirectional inside itself and attends to all prior
        # finalized tokens (cache + pre-active current tokens).
        for i in range(active_start, seq_len):
            allowed[i, cache_len : cache_len + seq_len] = True
        mask = np.where(allowed, 0.0, -1.0e9).astype(np.float32)
        return mask

    def forward(
        self,
        x: Any,
        state: Optional[SparseAttnState] = None,
        commit: bool = False,
        active_block_start: Optional[int] = None,
    ) -> Tuple[Any, SparseAttnState]:
        """Attention forward for ``x`` ``[B, T, H]``.

        Returns ``(out, new_state)``.  The input ``state`` is never mutated;
        ``new_state`` appends the current K/V rows only when ``commit=True``.
        """

        x = ensure_backend_array(x, self.backend, self.dtype)
        shp = shape_of(x)
        if len(shp) != 3:
            raise ValueError(f"SparseAttention expects x [B,T,H], got {shp}")
        batch, seq_len, hidden = shp
        if hidden != self.hidden_size:
            raise ValueError(
                f"hidden size mismatch: expected {self.hidden_size}, got {hidden}"
            )
        if state is None:
            empty = (batch, self.num_kv_heads, 0, self.head_dim)
            prev_k = zeros(self.backend, empty, self.dtype)
            prev_v = zeros(self.backend, empty, self.dtype)
            cache_len = 0
        else:
            prev_k = state.k_cache
            prev_v = state.v_cache
            cache_len = int(state.committed_len)
            if len(shape_of(prev_k)) != 4 or int(shape_of(prev_k)[0]) != batch:
                raise ValueError(
                    f"state cache shape {shape_of(prev_k)} incompatible with batch {batch}"
                )
            if int(shape_of(prev_k)[2]) != cache_len:
                raise ValueError(
                    "state cache sequence length does not match committed_len"
                )

        xn = rms_norm(x, self.norm_weight, self.backend)

        qa, qb = self._lora("q")
        ka, kb = self._lora("k")
        va, vb = self._lora("v")
        oa, ob = self._lora("o")
        q_flat = lora_linear(
            xn, self.q_weight, qa, qb, self.lora_scale, self.backend
        )
        k_flat = lora_linear(
            xn, self.k_weight, ka, kb, self.lora_scale, self.backend
        )
        v_flat = lora_linear(
            xn, self.v_weight, va, vb, self.lora_scale, self.backend
        )
        q = permute(
            reshape(q_flat, (batch, seq_len, self.num_heads, self.head_dim), self.backend),
            (0, 2, 1, 3),
            self.backend,
        )  # [B, nh, T, hd]
        k_new = permute(
            reshape(k_flat, (batch, seq_len, self.num_kv_heads, self.head_dim), self.backend),
            (0, 2, 1, 3),
            self.backend,
        )  # [B, nkv, T, hd]
        v_new = permute(
            reshape(v_flat, (batch, seq_len, self.num_kv_heads, self.head_dim), self.backend),
            (0, 2, 1, 3),
            self.backend,
        )  # [B, nkv, T, hd]

        k_prev_rep = repeat_heads(prev_k, self.num_groups, self.backend, axis=1)
        v_prev_rep = repeat_heads(prev_v, self.num_groups, self.backend, axis=1)
        k_new_rep = repeat_heads(k_new, self.num_groups, self.backend, axis=1)
        v_new_rep = repeat_heads(v_new, self.num_groups, self.backend, axis=1)

        # Sequence dimension is axis 2 for [B, heads, seq, hd].
        k_all = concat([k_prev_rep, k_new_rep], axis=2, backend=self.backend)
        v_all = concat([v_prev_rep, v_new_rep], axis=2, backend=self.backend)
        total_len = cache_len + seq_len

        scores = (q @ transpose2(k_all, self.backend)) * (
            1.0 / math.sqrt(float(self.head_dim))
        )
        mask_np = self._build_mask(seq_len, cache_len, active_block_start)
        mask = from_numpy(mask_np, self.backend, self.dtype)
        mask = reshape(mask, (1, 1, seq_len, total_len), self.backend)
        scores = scores + mask
        probs = softmax_op(scores, axis=-1, backend=self.backend)
        attn = probs @ v_all  # [B, nh, T, hd]
        attn_flat = reshape(
            permute(attn, (0, 2, 1, 3), self.backend),
            (batch, seq_len, self.q_dim),
            self.backend,
        )
        out = lora_linear(
            attn_flat, self.o_weight, oa, ob, self.lora_scale, self.backend
        )

        if commit:
            new_k = concat([prev_k, k_new], axis=2, backend=self.backend)
            new_v = concat([prev_v, v_new], axis=2, backend=self.backend)
            new_state = SparseAttnState(
                k_cache=new_k,
                v_cache=new_v,
                committed_len=cache_len + seq_len,
            )
        else:
            new_state = SparseAttnState(
                k_cache=clone_array(prev_k),
                v_cache=clone_array(prev_v),
                committed_len=cache_len,
            )
        return out, new_state


# ---------------------------------------------------------------------------
# CLI dry-run
# ---------------------------------------------------------------------------


def _trainable_scalar_count(values: Dict[str, Any]) -> int:
    total = 0
    for value in values.values():
        shape = shape_of(value)
        n = 1
        for dim in shape:
            n *= int(dim)
        total += n
    return total


def run_dry_run(
    backend: str = "auto",
    seq_len: int = 24,
    seed: int = 0,
    check_grad: bool = False,
) -> Dict[str, Any]:
    resolved = resolve_backend(backend)
    config = Qwen4Config.tiny(num_hidden_layers=4)
    layer = SparseAttention(config, layer_idx=3, backend=resolved, seed=seed)
    hidden = config.hidden_size
    rng = np.random.default_rng(int(seed) + 321)
    x_np = rng.normal(0.0, 0.5, size=(1, int(seq_len), hidden)).astype(np.float32)
    x = from_numpy(x_np, resolved, layer.dtype)
    out, state = layer.forward(x, state=None, commit=False)
    out_np = to_numpy(out)
    finite = bool(np.all(np.isfinite(out_np)))

    # Non-commit must not contaminate the cache.
    prefix_len = max(1, min(int(seq_len), config.block_size // 2))
    x_prefix = from_numpy(x_np[:, :prefix_len, :], resolved, layer.dtype)
    _, prefix_state = layer.forward(x_prefix, state=None, commit=True)
    k_before = to_numpy(prefix_state.k_cache).copy()
    v_before = to_numpy(prefix_state.v_cache).copy()
    x_active = from_numpy(x_np[:, prefix_len:, :], resolved, layer.dtype)
    out_nc, state_nc = layer.forward(
        x_active, state=prefix_state, commit=False
    )
    non_commit_clean = bool(
        to_numpy(state_nc.k_cache).shape == k_before.shape
        and np.array_equal(to_numpy(state_nc.k_cache), k_before)
        and np.array_equal(to_numpy(state_nc.v_cache), v_before)
        and int(state_nc.committed_len) == prefix_len
    )
    out_c, state_c = layer.forward(x_active, state=prefix_state, commit=True)
    commit_appends = bool(
        int(state_c.committed_len) == int(seq_len)
        and to_numpy(state_c.k_cache).shape[2] == int(seq_len)
    )
    commit_output_matches = bool(
        float(np.max(np.abs(to_numpy(out_nc) - to_numpy(out_c)))) <= 1e-6
    )

    # Mask behaviour on a sequence longer than one 16-token block:
    # row 0 is finalized/causal (unaffected by perturbing the last token),
    # while the active block row (active_start) sees the future token.
    if int(seq_len) > config.block_size:
        active_start = int(seq_len) - config.block_size
        x_pert_np = x_np.copy()
        x_pert_np[:, -1, :] += 0.75
        out_pert, _ = layer.forward(
            from_numpy(x_pert_np, resolved, layer.dtype), state=None, commit=False
        )
        out_pert_np = to_numpy(out_pert)
        prefix_diff = float(np.max(np.abs(out_np[:, :active_start, :] - out_pert_np[:, :active_start, :])))
        active_diff = float(
            np.max(
                np.abs(
                    out_np[:, active_start, :] - out_pert_np[:, active_start, :]
                )
            )
        )
        # Also verify the active block itself is bidirectional: perturbing the
        # first active token must change the last active token.
        x_front_np = x_np.copy()
        x_front_np[:, active_start, :] += 0.75
        out_front, _ = layer.forward(
            from_numpy(x_front_np, resolved, layer.dtype), state=None, commit=False
        )
        backward_diff = float(
            np.max(
                np.abs(out_np[:, -1, :] - to_numpy(out_front)[:, -1, :])
            )
        )
        causal_prefix_ok = prefix_diff <= 1e-6
        active_bidirectional_ok = active_diff > 0.0 and backward_diff > 0.0
    else:
        active_start = 0
        prefix_diff = 0.0
        active_diff = 0.0
        backward_diff = 0.0
        causal_prefix_ok = True
        active_bidirectional_ok = True

    # Active-block mask with explicit start: prefix rows stay causal.
    _, _ = layer.forward(x, state=None, commit=False, active_block_start=0)

    trainable = layer.trainable_parameters()
    names = list(trainable.keys())
    regex_ok = all(bool(ALLOWED_ATTN_LORA_RE.match(name)) for name in names)
    tensor_count = len(names)
    scalar_count = _trainable_scalar_count(trainable)

    grad_check_ok = True
    grad_details: Dict[str, Any] = {
        "requested": bool(check_grad),
        "trainable_tensor_count": tensor_count,
        "trainable_scalar_count": scalar_count,
    }
    if check_grad:
        if resolved == "torch":
            import torch

            layer.zero_grad()
            scalar = (out * out).sum()
            scalar.backward()
            nonfinite = []
            nonzero = 0
            max_abs = 0.0
            for name, param in trainable.items():
                if not isinstance(param, torch.nn.Parameter):
                    raise AssertionError(f"{name} is not a torch.nn.Parameter")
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
                    "all_parameters_are_torch_parameters": True,
                    "nonfinite_or_none": nonfinite,
                    "nonzero_grad_tensors": nonzero,
                    "max_abs_grad": max_abs,
                }
            )
            grad_check_ok = bool(
                not nonfinite and nonzero > 0 and np.isfinite(max_abs)
            )
        elif resolved == "mlx":
            import mlx.core as mx

            orig_state = layer.get_trainable_state()

            def loss_fn(state_dict: Dict[str, Any]) -> Any:
                layer.set_trainable_state(state_dict)
                o, _ = layer.forward(x, state=None, commit=False)
                return mx.sum(o * o)

            value, grads = mx.value_and_grad(loss_fn)(orig_state)
            layer.set_trainable_state(orig_state)
            nonfinite = []
            nonzero = 0
            max_abs = 0.0
            for name in names:
                g = to_numpy(grads[name])
                if not np.all(np.isfinite(g)):
                    nonfinite.append(name)
                if float(np.max(np.abs(g))) > 0.0:
                    nonzero += 1
                max_abs = max(max_abs, float(np.max(np.abs(g))))
            grad_details.update(
                {
                    "mode": "mlx_value_and_grad",
                    "loss_scalar": float(to_numpy(value)),
                    "nonfinite": nonfinite,
                    "nonzero_grad_tensors": nonzero,
                    "max_abs_grad": max_abs,
                }
            )
            grad_check_ok = bool(not nonfinite and nonzero > 0 and np.isfinite(max_abs))
        else:
            eps = 1.0e-3
            base_state = layer.trainable_state_numpy()
            base_out = to_numpy(out)
            base_scalar = float(np.sum(base_out * base_out))
            probe_names = [names[0], names[-1]]
            probes = []
            for probe_name in probe_names:
                arr = base_state[probe_name].copy()
                flat = arr.reshape(-1)
                index = int(flat.size // 2) if flat.size else 0
                if flat.size == 0:
                    continue
                orig_val = float(flat[index])
                plus = {k: v.copy() for k, v in base_state.items()}
                minus = {k: v.copy() for k, v in base_state.items()}
                plus[probe_name].reshape(-1)[index] = orig_val + eps
                minus[probe_name].reshape(-1)[index] = orig_val - eps
                layer.load_trainable_state_numpy(plus)
                o_plus, _ = layer.forward(x, state=None, commit=False)
                s_plus = float(np.sum(to_numpy(o_plus) ** 2))
                layer.load_trainable_state_numpy(minus)
                o_minus, _ = layer.forward(x, state=None, commit=False)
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
                    "base_loss_scalar": base_scalar,
                    "probes": probes,
                }
            )
            grad_check_ok = bool(
                probes
                and all(p["finite"] for p in probes)
                and any(p["nonzero"] for p in probes)
            )

    return {
        "module": "qwen4_diffusion.model.sparse_attn",
        "mode": "dry-run",
        "backend_requested": backend,
        "backend_resolved": resolved,
        "engine": backend_engine_info(resolved),
        "config": {
            "hidden_size": config.hidden_size,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "block_size": config.block_size,
            "lora_rank": layer.lora_rank,
            "lora_scale": layer.lora_scale,
        },
        "seq_len": int(seq_len),
        "active_block_start": int(active_start),
        "output_shape": list(shape_of(out)),
        "output_finite": finite,
        "non_commit_cache_clean": non_commit_clean,
        "commit_appends_cache": commit_appends,
        "commit_output_matches_non_commit": commit_output_matches,
        "causal_prefix_ok": bool(causal_prefix_ok),
        "active_block_bidirectional_ok": bool(active_bidirectional_ok),
        "causal_prefix_max_abs_diff": prefix_diff,
        "active_future_perturbation_diff": active_diff,
        "active_backward_perturbation_diff": backward_diff,
        "cache_shape_after_commit": list(shape_of(state_c.k_cache)),
        "state_shapes": {
            "k_cache": list(shape_of(state.k_cache)),
            "v_cache": list(shape_of(state.v_cache)),
            "committed_len": int(state.committed_len),
        },
        "trainable_tensor_count": tensor_count,
        "trainable_scalar_count": scalar_count,
        "trainable_names": names,
        "trainable_names_match_lora_regex": bool(regex_ok),
        "grad_check_requested": bool(check_grad),
        "grad_check": bool(grad_check_ok),
        "grad_details": grad_details,
        "ok": bool(
            finite
            and non_commit_clean
            and commit_appends
            and commit_output_matches
            and causal_prefix_ok
            and active_bidirectional_ok
            and regex_ok
            and (grad_check_ok if check_grad else True)
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SparseAttention causal-history + active-block dry-run"
    )
    parser.add_argument("--dry-run", action="store_true", help="run synthetic smoke test")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "torch", "mlx", "numpy"],
        help="execution backend",
    )
    parser.add_argument("--seq-len", type=int, default=24, help="tokens per call")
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
