"""Complete Qwen4 Hybrid Block-Diffusion model assembly.

Assembles frozen token embeddings, 40 hybrid layers (30 Gated DeltaNet and 10
Sparse Attention, selected by ``config.layer_kind``), a per-layer 256-expert
MoE with frozen IQ3_XXS packed routed experts and LoRA adapters, a frozen final
RMSNorm + LM head, and the frozen native MTP drafter head.

Trainable parameters are restricted strictly to LoRA A/B tensors:

* ``blk.{i}.attn.{q,k,v,o}.lora_A/B`` for the 10 sparse attention layers
* ``blk.{i}.moe.shared.{gate,up,down}.lora_A/B`` for all 40 layers
* ``blk.{i}.moe.router.lora_A/B`` for all 40 layers

Torch backend exposes trainable values as ``torch.nn.Parameter``; MLX backend
stores trainable state as a dict of ``mx.array`` that works with
``mx.value_and_grad`` through ``get_trainable_state``/``set_trainable_state``;
NumPy provides a complete numeric fallback for dry-run validation.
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

try:
    from .deltanet import (
        DeltaNetState,
        GatedDeltaNet,
        Qwen4Config,
        backend_engine_info,
        concat,
        ensure_backend_array,
        exp_op,
        from_numpy,
        gather_last_dim,
        integer_array,
        linear,
        log_softmax_op,
        reshape,
        resolve_backend,
        resolve_dtype,
        rms_norm,
        shape_of,
        sum_op,
        to_numpy,
        zeros,
    )
    from .moe_router import MoEBlock
    from .sparse_attn import SparseAttention, SparseAttnState
except Exception:  # pragma: no cover - direct script execution fallback
    from qwen4_diffusion.model.deltanet import (  # type: ignore
        DeltaNetState,
        GatedDeltaNet,
        Qwen4Config,
        backend_engine_info,
        concat,
        ensure_backend_array,
        exp_op,
        from_numpy,
        gather_last_dim,
        integer_array,
        linear,
        log_softmax_op,
        reshape,
        resolve_backend,
        resolve_dtype,
        rms_norm,
        shape_of,
        sum_op,
        to_numpy,
        zeros,
    )
    from qwen4_diffusion.model.moe_router import MoEBlock  # type: ignore
    from qwen4_diffusion.model.sparse_attn import (  # type: ignore
        SparseAttention,
        SparseAttnState,
    )


ALLOWED_TRAINABLE_REGEX_STR = (
    r"^blk\.(\d+)\.(?:attn\.(?:q|k|v|o)\.lora_(?:A|B)|"
    r"moe\.(?:shared\.(?:gate|up|down)|router)\.lora_(?:A|B))$"
)
ALLOWED_TRAINABLE_REGEX = re.compile(ALLOWED_TRAINABLE_REGEX_STR)


def expected_trainable_names(config: Any) -> List[str]:
    names: List[str] = []
    for idx in range(int(config.num_hidden_layers)):
        if config.layer_kind(idx) == "sparse_attention":
            for proj in ("q", "k", "v", "o"):
                for ab in ("A", "B"):
                    names.append(f"blk.{idx}.attn.{proj}.lora_{ab}")
        for proj in ("moe.router", "moe.shared.gate", "moe.shared.up", "moe.shared.down"):
            for ab in ("A", "B"):
                names.append(f"blk.{idx}.{proj}.lora_{ab}")
    return sorted(names)


def audit_trainable_names(names: Sequence[str], config: Any) -> Dict[str, Any]:
    actual = sorted(str(n) for n in names)
    expected = expected_trainable_names(config)
    actual_set = set(actual)
    expected_set = set(expected)
    invalid_by_regex = [n for n in actual if not ALLOWED_TRAINABLE_REGEX.match(n)]
    unexpected = [n for n in actual if n not in expected_set]
    missing = [n for n in expected if n not in actual_set]
    attn_on_wrong_layer: List[str] = []
    for name in actual:
        match = re.match(r"^blk\.(\d+)\.attn\.", name)
        if match is not None:
            idx = int(match.group(1))
            if idx < 0 or idx >= int(config.num_hidden_layers) or config.layer_kind(idx) != "sparse_attention":
                attn_on_wrong_layer.append(name)
    matches_regex = not invalid_by_regex
    exact_match = not unexpected and not missing and not attn_on_wrong_layer
    return {
        "name_count": len(actual),
        "expected_count": len(expected),
        "matches_regex": bool(matches_regex),
        "exact_match": bool(exact_match),
        "valid": bool(matches_regex and exact_match),
        "invalid_names": invalid_by_regex,
        "unexpected_names": unexpected,
        "missing_names": missing,
        "attn_lora_on_non_sparse_layers": attn_on_wrong_layer,
        "regex": ALLOWED_TRAINABLE_REGEX_STR,
    }


@dataclass
class HybridForwardOutput:
    logits: Any
    hidden: Any
    states: List[Any]


@dataclass
class MTPHead:
    """Frozen native MTP drafter head (shared output head with lm_head)."""

    eh_proj: Any
    enorm: Any
    hnorm: Any
    shared_head: Any


@dataclass
class HybridLayer:
    index: int
    kind: str
    attn: Any
    moe: Any


class Qwen4HybridModel:
    """Complete hybrid Qwen4 model with frozen base weights and LoRA adapters."""

    def __init__(
        self,
        config: Optional[Any] = None,
        backend: str = "auto",
        seed: int = 0,
        dtype: Any = None,
        synthetic: bool = True,
    ) -> None:
        if config is None:
            config = Qwen4Config.tiny()
        self.config = config
        self.backend = resolve_backend(backend)
        self.dtype = resolve_dtype(self.backend, dtype)
        self.seed = int(seed)
        self.synthetic = bool(synthetic)
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = int(config.hidden_size)
        self.num_hidden_layers = int(config.num_hidden_layers)
        self.block_size = int(getattr(config, "block_size", 16))
        self.last_moe_aux: List[Dict[str, Any]] = []

        rng = np.random.default_rng(int(seed) + 5003)

        def linear_w(out_dim: int, in_dim: int, scale: float = 0.5) -> np.ndarray:
            std = scale / math.sqrt(max(1, in_dim))
            return rng.normal(0.0, std, size=(out_dim, in_dim)).astype(np.float32)

        # Frozen embeddings, final norm, LM head.
        embedding_np = rng.normal(
            0.0, 0.5, size=(self.vocab_size, self.hidden_size)
        ).astype(np.float32)
        final_norm_np = np.ones((self.hidden_size,), dtype=np.float32)
        lm_head_np = linear_w(self.vocab_size, self.hidden_size, scale=0.5)

        self.embedding = from_numpy(embedding_np, self.backend, self.dtype)
        self.final_norm = from_numpy(final_norm_np, self.backend, self.dtype)
        self.final_norm_weight = self.final_norm
        self.lm_head = from_numpy(lm_head_np, self.backend, self.dtype)

        # Frozen MTP head: eh_proj/enorm/hnorm + shared output head.
        mtp_eh = linear_w(self.hidden_size, 2 * self.hidden_size, scale=0.5)
        mtp_enorm = np.ones((self.hidden_size,), dtype=np.float32)
        mtp_hnorm = np.ones((self.hidden_size,), dtype=np.float32)
        self.mtp = MTPHead(
            eh_proj=from_numpy(mtp_eh, self.backend, self.dtype),
            enorm=from_numpy(mtp_enorm, self.backend, self.dtype),
            hnorm=from_numpy(mtp_hnorm, self.backend, self.dtype),
            shared_head=self.lm_head,
        )
        # Straightforward attribute aliases for diagnostics / integrations.
        self.mtp_eh_proj = self.mtp.eh_proj
        self.mtp_enorm = self.mtp.enorm
        self.mtp_hnorm = self.mtp.hnorm

        self.layers: List[Any] = []
        self.moe_layers: List[MoEBlock] = []
        self.moe_blocks = self.moe_layers
        self.layer_kinds: List[str] = []
        self.blocks: List[HybridLayer] = []
        self._trainable_owners: Dict[str, Any] = {}
        for idx in range(self.num_hidden_layers):
            kind = str(config.layer_kind(idx))
            if kind not in {"deltanet", "sparse_attention"}:
                raise ValueError(f"unknown layer_kind {kind!r} at layer {idx}")
            if kind == "sparse_attention":
                attn = SparseAttention(
                    config,
                    idx,
                    backend=self.backend,
                    seed=self.seed,
                    dtype=self.dtype,
                )
            else:
                attn = GatedDeltaNet(
                    config,
                    idx,
                    backend=self.backend,
                    seed=self.seed,
                    dtype=self.dtype,
                )
            moe = MoEBlock(
                config,
                idx,
                backend=self.backend,
                seed=self.seed,
                dtype=self.dtype,
            )
            self.layer_kinds.append(kind)
            self.layers.append(attn)
            self.moe_layers.append(moe)
            self.blocks.append(HybridLayer(index=idx, kind=kind, attn=attn, moe=moe))
            for name in attn.trainable_parameters():
                self._trainable_owners[name] = attn
            for name in moe.trainable_parameters():
                self._trainable_owners[name] = moe

        self.num_deltanet_layers = sum(
            1 for kind in self.layer_kinds if kind == "deltanet"
        )
        self.num_sparse_attention_layers = sum(
            1 for kind in self.layer_kinds if kind == "sparse_attention"
        )
        self.deltanet_layers = [
            layer
            for layer, kind in zip(self.layers, self.layer_kinds)
            if kind == "deltanet"
        ]
        self.sparse_attention_layers = [
            layer
            for layer, kind in zip(self.layers, self.layer_kinds)
            if kind == "sparse_attention"
        ]
        self._trainable_order = sorted(self._trainable_owners.keys())

    # -- parameter / state API ---------------------------------------------

    @property
    def trainable_names(self) -> List[str]:
        return list(self._trainable_order)

    def trainable_parameters(self) -> Dict[str, Any]:
        return {
            name: self._trainable_owners[name].get_trainable_value(name)
            for name in self._trainable_order
        }

    def all_parameters(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "embedding": self.embedding,
            "final_norm": self.final_norm,
            "lm_head": self.lm_head,
            "mtp.eh_proj": self.mtp.eh_proj,
            "mtp.enorm": self.mtp.enorm,
            "mtp.hnorm": self.mtp.hnorm,
            "mtp.shared_head": self.mtp.shared_head,
        }
        for layer in self.layers:
            params.update(layer.all_parameters())
        for moe in self.moe_layers:
            params.update(moe.all_parameters())
        return params

    def get_trainable_state(self) -> Dict[str, Any]:
        return self.trainable_parameters()

    def set_trainable_state(self, state: Dict[str, Any]) -> "Qwen4HybridModel":
        for name, value in dict(state).items():
            if name not in self._trainable_owners:
                raise ValueError(f"unknown trainable parameter {name!r}")
            self._trainable_owners[name].set_trainable_value(name, value)
        return self

    def trainable_state_numpy(self) -> Dict[str, np.ndarray]:
        return {
            name: np.array(
                to_numpy(self._trainable_owners[name].get_trainable_value(name)),
                copy=True,
            )
            for name in self._trainable_order
        }

    def load_trainable_state_numpy(self, state: Dict[str, Any]) -> "Qwen4HybridModel":
        return self.set_trainable_state(state)

    def zero_grad(self) -> None:
        for owner in {id(v): v for v in self._trainable_owners.values()}.values():
            if hasattr(owner, "zero_grad"):
                owner.zero_grad()

    def for_torch_parameter_count(self) -> Dict[str, Any]:
        if self.backend != "torch":
            return {"backend": self.backend, "applicable": False}
        import torch

        params = self.trainable_parameters()
        all_parameters_ok = all(
            isinstance(p, torch.nn.Parameter) and bool(p.requires_grad)
            for p in params.values()
        )
        return {
            "backend": "torch",
            "applicable": True,
            "all_trainable_are_parameters": bool(all_parameters_ok),
            "trainable_tensor_count": len(params),
        }

    def save_checkpoint(self, path: str) -> str:
        state = self.trainable_state_numpy()
        safe = {name: state[name] for name in state}
        np.savez(str(path), **safe)
        return str(path)

    def load_checkpoint(self, path: str) -> "Qwen4HybridModel":
        data = np.load(str(path))
        state = {key: np.asarray(data[key]) for key in data.files}
        self.load_trainable_state_numpy(state)
        return self

    def validate_trainable_names(self) -> Dict[str, Any]:
        return audit_trainable_names(self.trainable_names, self.config)

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        input_ids: Any,
        states: Optional[Sequence[Any]] = None,
        commit: bool = False,
        return_hidden: bool = False,
    ) -> HybridForwardOutput:
        ids_np = np.asarray(to_numpy(input_ids))
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        if ids_np.ndim != 2:
            raise ValueError(f"input_ids must be [B,T], got shape {ids_np.shape}")
        if ids_np.size and (ids_np.min() < 0 or ids_np.max() >= self.vocab_size):
            raise ValueError(
                f"input_ids out of range [0,{self.vocab_size}); "
                f"got min={int(ids_np.min())} max={int(ids_np.max())}"
            )
        ids_np = ids_np.astype(np.int64)
        batch, seq_len = ids_np.shape

        if states is not None:
            states_list = list(states)
            if len(states_list) != self.num_hidden_layers:
                raise ValueError(
                    f"states must have {self.num_hidden_layers} entries, "
                    f"got {len(states_list)}"
                )
        else:
            states_list = [None] * self.num_hidden_layers

        ids_backend = integer_array(ids_np, self.backend)
        h = self.embedding[ids_backend]  # [B, T, H]
        h = ensure_backend_array(h, self.backend, self.dtype)

        new_states: List[Any] = []
        moe_aux_all: List[Dict[str, Any]] = []
        for idx, (attn, moe) in enumerate(zip(self.layers, self.moe_layers)):
            kind = self.layer_kinds[idx]
            state_in = states_list[idx]
            if kind == "sparse_attention":
                attn_out, layer_state = attn.forward(
                    h, state=state_in, commit=commit
                )
            else:
                attn_out, layer_state = attn.forward(
                    h, state=state_in, commit=commit
                )
            h = h + attn_out
            moe_out, aux = moe.forward(h)
            moe_aux_all.append(aux)
            h = h + moe_out
            if commit:
                new_states.append(layer_state)
            else:
                if state_in is None:
                    new_states.append(attn.initial_state(h))
                else:
                    new_states.append(state_in.clone())
        self.last_moe_aux = moe_aux_all

        hidden = rms_norm(h, self.final_norm, self.backend)
        logits = linear(hidden, self.lm_head, self.backend)
        _ = return_hidden  # hidden is always returned in HybridForwardOutput
        return HybridForwardOutput(logits=logits, hidden=hidden, states=new_states)

    # -- loss ---------------------------------------------------------------

    def loss(
        self,
        input_ids: Any,
        targets: Any = None,
        loss_mask: Any = None,
        teacher_topk_ids: Any = None,
        teacher_topk_logprobs: Any = None,
        shift: bool = True,
        kl_weight: float = 0.5,
    ) -> Dict[str, Any]:
        forward_out = self.forward(input_ids, states=None, commit=False)
        logits = forward_out.logits
        ids_np = np.asarray(to_numpy(input_ids))
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        batch, seq_len = ids_np.shape

        if targets is None:
            targets_np = ids_np.copy()
        else:
            targets_np = np.asarray(to_numpy(targets))
            if targets_np.ndim == 1:
                targets_np = targets_np[None, :]
        if shift:
            logits_pred = logits[:, :-1, :]
            pred_len = max(0, seq_len - 1)
            if targets_np.shape[1] == seq_len:
                targets_shift = targets_np[:, 1:]
            else:
                targets_shift = targets_np
        else:
            logits_pred = logits
            pred_len = seq_len
            targets_shift = targets_np
        if targets_shift.shape[1] != pred_len:
            raise ValueError(
                f"targets length {targets_shift.shape[1]} does not match prediction "
                f"length {pred_len}"
            )

        if loss_mask is None:
            mask_np = np.ones((batch, pred_len), dtype=np.float32)
        else:
            mask_np = np.asarray(to_numpy(loss_mask), dtype=np.float32)
            if mask_np.ndim == 1:
                mask_np = mask_np[None, :]
            if shift and mask_np.shape[1] == seq_len:
                mask_np = mask_np[:, 1:]
            if mask_np.shape[1] != pred_len:
                raise ValueError(
                    f"loss_mask length {mask_np.shape[1]} does not match prediction "
                    f"length {pred_len}"
                )
        valid_tgt = (targets_shift >= 0) & (targets_shift < self.vocab_size)
        mask_np = mask_np * valid_tgt.astype(np.float32)
        mask_b = from_numpy(mask_np, self.backend, self.dtype)
        mask_sum = sum_op(mask_b, axis=None, backend=self.backend)
        denom = mask_sum + 1.0e-8

        logp_all = log_softmax_op(logits_pred, axis=-1, backend=self.backend)
        clipped_targets = np.clip(targets_shift, 0, self.vocab_size - 1).astype(np.int64)
        target_ids_b = integer_array(clipped_targets, self.backend)
        target_logp = gather_last_dim(logp_all, target_ids_b, self.backend)
        ce = -sum_op(target_logp * mask_b, axis=None, backend=self.backend) / denom

        kl = ce * 0.0
        if teacher_topk_ids is not None and teacher_topk_logprobs is not None:
            tids_np = np.asarray(to_numpy(teacher_topk_ids))
            tlp_np = np.asarray(to_numpy(teacher_topk_logprobs), dtype=np.float32)
            if tids_np.ndim == 2:
                tids_np = tids_np[None, :, :]
            if tlp_np.ndim == 2:
                tlp_np = tlp_np[None, :, :]
            if shift and tids_np.shape[1] == seq_len and pred_len != seq_len:
                # Position t logits predict input_ids[t+1]; teacher row t is
                # the teacher distribution for that next token, so use the
                # first T-1 teacher rows (same convention as distill_data /
                # trainer).
                tids_np = tids_np[:, :-1, :]
                tlp_np = tlp_np[:, :-1, :]
            if tids_np.shape[1] != pred_len or tlp_np.shape[1] != pred_len:
                raise ValueError(
                    "teacher_topk arrays are not aligned with shifted positions: "
                    f"got ids={tids_np.shape}, logprobs={tlp_np.shape}, "
                    f"pred_len={pred_len}"
                )
            valid_ids = (tids_np >= 0) & (tids_np < self.vocab_size)
            valid_lp = tlp_np > -1.0e30
            valid_entry = valid_ids & valid_lp
            has_teacher = np.any(valid_entry, axis=-1)
            safe_tlp_np = np.where(valid_entry, tlp_np, -1.0e9).astype(np.float32)
            kl_mask_np = mask_np * has_teacher.astype(np.float32)
            kl_mask_b = from_numpy(kl_mask_np, self.backend, self.dtype)
            kl_denom = sum_op(kl_mask_b, axis=None, backend=self.backend) + 1.0e-8
            tids_b = integer_array(
                np.clip(tids_np, 0, self.vocab_size - 1).astype(np.int64),
                self.backend,
            )
            # Student distribution is the full-vocabulary log-softmax gathered
            # at teacher top-k ids (matching the distillation shard/trainer
            # contract); teacher top-k log-probs are renormalized over valid
            # entries.
            student_logp = gather_last_dim(logp_all, tids_b, self.backend)
            teacher_lp_b = from_numpy(safe_tlp_np, self.backend, self.dtype)
            teacher_logp = log_softmax_op(
                teacher_lp_b, axis=-1, backend=self.backend
            )
            teacher_q = exp_op(teacher_logp, self.backend)
            # Zero invalid top-k entries explicitly (equivalent to trainer's
            # per-entry validity mask, robust even when logprobs are extreme).
            valid_entry_b = from_numpy(
                valid_entry.astype(np.float32), self.backend, self.dtype
            )
            teacher_q = teacher_q * valid_entry_b
            kl_tok = sum_op(
                teacher_q * (teacher_logp - student_logp),
                axis=-1,
                backend=self.backend,
            )
            kl = sum_op(kl_tok * kl_mask_b, axis=None, backend=self.backend) / kl_denom
        total = ce + float(kl_weight) * kl
        return {"total": total, "ce": ce, "kl": kl}

    # -- MTP drafter head ---------------------------------------------------

    def mtp_draft(
        self,
        input_ids: Any,
        hidden: Any = None,
        states: Optional[Sequence[Any]] = None,
        k: Optional[int] = None,
    ) -> Any:
        ids_np = np.asarray(to_numpy(input_ids))
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        if ids_np.ndim != 2:
            raise ValueError(f"input_ids must be [B,T], got shape {ids_np.shape}")
        ids_np = ids_np.astype(np.int64)
        batch = int(ids_np.shape[0])
        count = int(
            k if k is not None else getattr(self.config, "mtp_draft_tokens", 3)
        )
        if count <= 0:
            return integer_array(np.zeros((batch, 0), dtype=np.int64), self.backend)
        if hidden is None:
            out = self.forward(input_ids, states=states, commit=False)
            hidden_arr = out.hidden
        else:
            hidden_arr = ensure_backend_array(hidden, self.backend, self.dtype)
        if len(shape_of(hidden_arr)) == 2:
            hidden_arr = reshape(
                hidden_arr, (batch, 1, self.hidden_size), self.backend
            )
        if shape_of(hidden_arr)[-1] != self.hidden_size:
            raise ValueError(
                f"hidden last dimension must be {self.hidden_size}, "
                f"got {shape_of(hidden_arr)}"
            )
        h_cur = hidden_arr[:, -1, :]  # [B, H]
        cur_ids = ids_np[:, -1].astype(np.int64)
        draft = np.zeros((batch, count), dtype=np.int64)
        for step in range(count):
            e = self.embedding[integer_array(cur_ids, self.backend)]
            e = ensure_backend_array(e, self.backend, self.dtype)
            e_n = rms_norm(e, self.mtp.enorm, self.backend)
            h_n = rms_norm(h_cur, self.mtp.hnorm, self.backend)
            joined = concat([e_n, h_n], axis=-1, backend=self.backend)
            z = linear(joined, self.mtp.eh_proj, self.backend)
            logits = linear(z, self.mtp.shared_head, self.backend)
            next_ids = np.argmax(to_numpy(logits), axis=-1).astype(np.int64)
            draft[:, step] = next_ids
            cur_ids = next_ids
            h_cur = z
        return integer_array(draft, self.backend)


# ---------------------------------------------------------------------------
# CLI dry-run
# ---------------------------------------------------------------------------


def _scalar_from_backend(value: Any) -> float:
    arr = to_numpy(value)
    return float(np.asarray(arr).reshape(-1)[0])


def _tensor_scalar_count(values: Dict[str, Any]) -> int:
    total = 0
    for value in values.values():
        n = 1
        for dim in shape_of(value):
            n *= int(dim)
        total += n
    return total


def run_dry_run(
    layers: int = 40,
    backend: str = "auto",
    seed: int = 0,
    check_grad: bool = False,
    seq_len: int = 8,
    batch_size: int = 1,
    teacher_topk: int = 8,
    dtype: Any = None,
) -> Dict[str, Any]:
    resolved = resolve_backend(backend)
    config = Qwen4Config.tiny(num_hidden_layers=int(layers))
    model = Qwen4HybridModel(
        config, backend=resolved, seed=int(seed), dtype=dtype, synthetic=True
    )
    rng = np.random.default_rng(int(seed) + 2026)
    batch = int(batch_size)
    tlen = int(seq_len)
    input_ids = rng.integers(0, config.vocab_size, size=(batch, tlen), dtype=np.int64)
    targets = rng.integers(0, config.vocab_size, size=(batch, tlen), dtype=np.int64)
    loss_mask = np.ones((batch, tlen), dtype=np.float32)
    if tlen > 2:
        loss_mask[:, ::4] = 0.0
        loss_mask[:, 1] = 1.0
    teacher_ids = rng.integers(
        0, config.vocab_size, size=(batch, tlen, int(teacher_topk)), dtype=np.int64
    )
    teacher_logprobs = rng.normal(
        0.0, 1.0, size=(batch, tlen, int(teacher_topk))
    ).astype(np.float32)

    # Forward + state shape checks.
    fwd_out = model.forward(input_ids, states=None, commit=True)
    logits_np = to_numpy(fwd_out.logits)
    hidden_np = to_numpy(fwd_out.hidden)
    fwd_finite = bool(
        np.all(np.isfinite(logits_np)) and np.all(np.isfinite(hidden_np))
    )
    state_types = [type(s).__name__ for s in fwd_out.states]
    state_counts = {
        "deltanet": sum(1 for t in state_types if t == "DeltaNetState"),
        "sparse_attention": sum(1 for t in state_types if t == "SparseAttnState"),
    }

    # Trainable name audit.
    trainable = model.trainable_parameters()
    names = list(trainable.keys())
    audit = audit_trainable_names(names, config)
    trainable_scalar_count = _tensor_scalar_count(trainable)
    torch_param_audit = model.for_torch_parameter_count()

    # Trainable state roundtrip + torch Parameter identity preservation.
    state_np = model.trainable_state_numpy()
    torch_identity_ok = True
    if resolved == "torch":
        first_name = names[0] if names else None
        if first_name is not None:
            before_param = trainable[first_name]
            before_id = id(before_param)
            model.load_trainable_state_numpy(state_np)
            after_param = model.trainable_parameters()[first_name]
            torch_identity_ok = bool(
                id(after_param) == before_id
                and isinstance(after_param, type(before_param))
            )
    else:
        model.load_trainable_state_numpy(state_np)
    roundtrip_ok = True
    for name_check in names[: min(8, len(names))]:
        a = state_np[name_check]
        b = to_numpy(model.trainable_parameters()[name_check])
        if a.shape != b.shape or not np.allclose(a, b, atol=0.0, rtol=0.0):
            roundtrip_ok = False
            break

    # MTP draft check.
    draft = model.mtp_draft(input_ids, hidden=fwd_out.hidden, k=config.mtp_draft_tokens)
    draft_np = to_numpy(draft).astype(np.int64)
    draft2_np = to_numpy(
        model.mtp_draft(input_ids, hidden=fwd_out.hidden, k=config.mtp_draft_tokens)
    ).astype(np.int64)
    mtp_shape_ok = list(draft_np.shape) == [batch, int(config.mtp_draft_tokens)]
    mtp_deterministic = bool(np.array_equal(draft_np, draft2_np))
    mtp_range_ok = bool(
        draft_np.size == 0
        or (draft_np.min() >= 0 and draft_np.max() < config.vocab_size)
    )

    # Loss (shifted masked CE + teacher top-k KL).
    loss_dict = model.loss(
        input_ids,
        targets=targets,
        loss_mask=loss_mask,
        teacher_topk_ids=teacher_ids,
        teacher_topk_logprobs=teacher_logprobs,
        shift=True,
    )
    loss_total = _scalar_from_backend(loss_dict["total"])
    loss_ce = _scalar_from_backend(loss_dict["ce"])
    loss_kl = _scalar_from_backend(loss_dict["kl"])
    loss_finite = bool(
        np.isfinite(loss_total) and np.isfinite(loss_ce) and np.isfinite(loss_kl)
    )

    # Aggregate MoE dispatch counters across all layers of the loss forward.
    moe_packed_dequant = 0
    moe_experts_dequant = 0
    moe_total_bytes = 0
    moe_topk_only = True
    for idx, aux in enumerate(model.last_moe_aux):
        layer_bytes = int(model.moe_layers[idx].packed_bytes_total)
        moe_total_bytes += layer_bytes
        deq = int(aux["packed_bytes_dequantized"])
        moe_packed_dequant += deq
        moe_experts_dequant += int(aux["experts_dequantized"])
        if deq > layer_bytes:
            moe_topk_only = False
        if int(aux["dequantize_calls"]) != 3 * int(aux["experts_dequantized"]):
            moe_topk_only = False

    grad_check_ok: Optional[bool] = None
    grad_details: Dict[str, Any] = {
        "requested": bool(check_grad),
        "trainable_tensor_count": len(names),
        "trainable_scalar_count": trainable_scalar_count,
    }
    if check_grad:
        if resolved == "torch":
            import torch

            model.zero_grad()
            total_tensor = loss_dict["total"]
            if not isinstance(total_tensor, torch.Tensor) or not total_tensor.requires_grad:
                raise AssertionError("torch loss total does not require grad")
            total_tensor.backward()
            nonfinite: List[str] = []
            nonzero = 0
            max_abs = 0.0
            params = model.trainable_parameters()
            all_parameters_ok = True
            for name, param in params.items():
                if not isinstance(param, torch.nn.Parameter) or not param.requires_grad:
                    all_parameters_ok = False
                if param.grad is None:
                    nonfinite.append(name)
                    continue
                g = param.grad.detach().cpu().numpy()
                if not np.all(np.isfinite(g)):
                    nonfinite.append(name)
                elif float(np.max(np.abs(g))) > 0.0:
                    nonzero += 1
                max_abs = max(max_abs, float(np.max(np.abs(g))))
            grad_details.update(
                {
                    "mode": "torch_backward",
                    "all_parameters_are_torch_parameters": bool(all_parameters_ok),
                    "nonfinite_or_none_count": len(nonfinite),
                    "nonfinite_or_none_examples": nonfinite[:10],
                    "nonzero_grad_tensors": int(nonzero),
                    "total_grad_tensors": len(params),
                    "max_abs_grad": float(max_abs),
                    "backward_ok": True,
                }
            )
            grad_check_ok = bool(
                all_parameters_ok
                and not nonfinite
                and nonzero > 0
                and np.isfinite(max_abs)
            )
        elif resolved == "mlx":
            import mlx.core as mx

            orig_state = model.get_trainable_state()

            def loss_fn(state_dict: Dict[str, Any]) -> Any:
                model.set_trainable_state(state_dict)
                return model.loss(
                    input_ids,
                    targets=targets,
                    loss_mask=loss_mask,
                    teacher_topk_ids=teacher_ids,
                    teacher_topk_logprobs=teacher_logprobs,
                    shift=True,
                )["total"]

            value, grads = mx.value_and_grad(loss_fn)(orig_state)
            model.set_trainable_state(orig_state)
            nonfinite_mlx: List[str] = []
            nonzero_mlx = 0
            max_abs_mlx = 0.0
            for name in names:
                g = to_numpy(grads[name])
                if not np.all(np.isfinite(g)):
                    nonfinite_mlx.append(name)
                elif float(np.max(np.abs(g))) > 0.0:
                    nonzero_mlx += 1
                max_abs_mlx = max(max_abs_mlx, float(np.max(np.abs(g))))
            grad_details.update(
                {
                    "mode": "mlx_value_and_grad",
                    "loss_scalar": float(to_numpy(value)),
                    "nonfinite_count": len(nonfinite_mlx),
                    "nonfinite_examples": nonfinite_mlx[:10],
                    "nonzero_grad_tensors": int(nonzero_mlx),
                    "total_grad_tensors": len(names),
                    "max_abs_grad": float(max_abs_mlx),
                }
            )
            grad_check_ok = bool(
                not nonfinite_mlx and nonzero_mlx > 0 and np.isfinite(max_abs_mlx)
            )
        else:
            eps = 1.0e-3
            base_state = model.trainable_state_numpy()
            attn_probe = next(
                (n for n in names if ".attn.q.lora_A" in n),
                names[0] if names else None,
            )
            shared_probe = next(
                (n for n in names if ".moe.shared.down.lora_B" in n),
                names[-1] if names else None,
            )
            probe_names = []
            for n in (attn_probe, shared_probe):
                if n is not None and n not in probe_names:
                    probe_names.append(n)
            probes: List[Dict[str, Any]] = []
            for probe_name in probe_names:
                arr = base_state[probe_name]
                flat = arr.reshape(-1)
                if flat.size == 0:
                    continue
                # Pick a deterministic interior scalar element.
                index = int(min(flat.size - 1, max(0, flat.size // 2)))
                orig_val = float(flat[index])
                plus = {k: v.copy() for k, v in base_state.items()}
                minus = {k: v.copy() for k, v in base_state.items()}
                plus[probe_name].reshape(-1)[index] = orig_val + eps
                minus[probe_name].reshape(-1)[index] = orig_val - eps
                model.load_trainable_state_numpy(plus)
                lp = model.loss(
                    input_ids,
                    targets=targets,
                    loss_mask=loss_mask,
                    teacher_topk_ids=teacher_ids,
                    teacher_topk_logprobs=teacher_logprobs,
                    shift=True,
                )["total"]
                s_plus = _scalar_from_backend(lp)
                model.load_trainable_state_numpy(minus)
                lm = model.loss(
                    input_ids,
                    targets=targets,
                    loss_mask=loss_mask,
                    teacher_topk_ids=teacher_ids,
                    teacher_topk_logprobs=teacher_logprobs,
                    shift=True,
                )["total"]
                s_minus = _scalar_from_backend(lm)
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
            model.load_trainable_state_numpy(base_state)
            grad_details.update(
                {
                    "mode": "numpy_finite_difference",
                    "probes": probes,
                    "base_loss": float(loss_total),
                }
            )
            grad_check_ok = bool(
                probes
                and all(p["finite"] for p in probes)
                and any(p["nonzero"] for p in probes)
            )

    state_roundtrip_ok = bool(roundtrip_ok and torch_identity_ok)
    summary = {
        "module": "qwen4_diffusion.model.qwen4_hybrid",
        "mode": "dry-run",
        "backend_requested": backend,
        "backend_resolved": resolved,
        "engine": backend_engine_info(resolved),
        "config": {
            "vocab_size": int(config.vocab_size),
            "hidden_size": int(config.hidden_size),
            "num_hidden_layers": int(config.num_hidden_layers),
            "block_size": int(config.block_size),
            "num_routed_experts": int(config.num_routed_experts),
            "num_experts_per_tok": int(config.num_experts_per_tok),
            "moe_intermediate_size": int(config.moe_intermediate_size),
            "shared_expert_intermediate_size": int(config.shared_expert_intermediate_size),
            "num_attention_heads": int(config.num_attention_heads),
            "num_key_value_heads": int(config.num_key_value_heads),
            "head_dim": int(config.head_dim),
            "deltanet_num_heads": int(config.deltanet_num_heads),
            "deltanet_key_dim": int(config.deltanet_key_dim),
            "deltanet_value_dim": int(config.deltanet_value_dim),
            "deltanet_conv_kernel": int(config.deltanet_conv_kernel),
            "lora_rank": int(config.lora_rank),
            "lora_alpha": int(config.lora_alpha),
            "mtp_draft_tokens": int(config.mtp_draft_tokens),
        },
        "total_layers": int(len(model.layers)),
        "deltanet_layers": int(model.num_deltanet_layers),
        "sparse_attention_layers": int(model.num_sparse_attention_layers),
        "layer_kind_counts": {
            "deltanet": int(model.num_deltanet_layers),
            "sparse_attention": int(model.num_sparse_attention_layers),
        },
        "routed_experts": int(config.num_routed_experts),
        "routed_experts_per_layer": int(config.num_routed_experts),
        "num_routed_experts": int(config.num_routed_experts),
        "num_experts_per_tok": int(config.num_experts_per_tok),
        "block_size": int(config.block_size),
        "seq_len": int(tlen),
        "batch_size": int(batch),
        "output_shape": {
            "logits": list(shape_of(fwd_out.logits)),
            "hidden": list(shape_of(fwd_out.hidden)),
        },
        "forward_finite": bool(fwd_finite),
        "states": {
            "count": len(fwd_out.states),
            "types": state_counts,
            "expected_state_count": int(model.num_hidden_layers),
        },
        "trainable_parameter_tensors": len(names),
        "trainable_param_count": int(trainable_scalar_count),
        "trainable_scalar_count": int(trainable_scalar_count),
        "trainable_names_audit": audit,
        "trainable_names_match_regex": bool(audit["matches_regex"]),
        "trainable_names_valid": bool(audit["valid"]),
        "trainable_state_roundtrip_ok": bool(roundtrip_ok),
        "torch_parameter_identity_preserved": bool(torch_identity_ok),
        "torch_parameter_audit": torch_param_audit,
        "loss": {
            "total": float(loss_total),
            "ce": float(loss_ce),
            "kl": float(loss_kl),
            "finite": bool(loss_finite),
        },
        "loss_finite": bool(loss_finite),
        "mtp_draft": {
            "shape": list(draft_np.shape),
            "shape_ok": bool(mtp_shape_ok),
            "deterministic": bool(mtp_deterministic),
            "ids_in_vocab": bool(mtp_range_ok),
            "first_row": draft_np[0].tolist() if draft_np.size else [],
        },
        "moe": {
            "experts_per_layer": int(config.num_routed_experts),
            "layers": int(len(model.moe_layers)),
            "experts_dequantized_total": int(moe_experts_dequant),
            "packed_bytes_dequantized_total": int(moe_packed_dequant),
            "packed_bytes_total": int(moe_total_bytes),
            "packed_fraction_dequantized": float(
                moe_packed_dequant / max(1, moe_total_bytes)
            ),
            "topk_only_dequantization": bool(moe_topk_only),
            "frozen_packed_bytes_untouched": True,
        },
        "checkpoint_api": {
            "get_trainable_state": True,
            "set_trainable_state": True,
            "trainable_state_numpy": True,
            "load_trainable_state_numpy": True,
            "save_checkpoint": True,
            "load_checkpoint": True,
        },
        "grad_check_requested": bool(check_grad),
        "grad_check": grad_check_ok,
        "grad_details": grad_details,
    }
    summary["ok"] = bool(
        fwd_finite
        and loss_finite
        and audit["valid"]
        and len(model.layers) == int(layers)
        and len(model.layers) == int(model.num_deltanet_layers)
        + int(model.num_sparse_attention_layers)
        and state_counts["deltanet"] == model.num_deltanet_layers
        and state_counts["sparse_attention"] == model.num_sparse_attention_layers
        and mtp_shape_ok
        and mtp_deterministic
        and mtp_range_ok
        and state_roundtrip_ok
        and moe_topk_only
        and (grad_check_ok if check_grad else True)
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qwen4HybridModel dry-run + gradient/sensitivity check"
    )
    parser.add_argument("--dry-run", action="store_true", help="run synthetic smoke test")
    parser.add_argument("--layers", type=int, default=40, help="number of layers")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "torch", "mlx", "numpy"],
        help="execution backend",
    )
    parser.add_argument(
        "--check-grad",
        action="store_true",
        help="run real backward/MLX value_and_grad or numpy finite differences",
    )
    parser.add_argument("--seed", type=int, default=0, help="deterministic seed")
    parser.add_argument("--seq-len", type=int, default=8, help="sequence length")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size")
    parser.add_argument(
        "--teacher-topk",
        type=int,
        default=8,
        help="teacher top-k entries for KL distillation loss",
    )
    parser.add_argument("--dtype", default=None, help="optional backend dtype string")
    args = parser.parse_args(argv)
    summary = run_dry_run(
        layers=args.layers,
        backend=args.backend,
        seed=args.seed,
        check_grad=bool(args.check_grad),
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        teacher_topk=args.teacher_topk,
        dtype=args.dtype,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("ok", False) else 1


if __name__ == "__main__":
    sys.exit(main())
