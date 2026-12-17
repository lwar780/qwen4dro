"""Speculative block-diffusion inference for Qwen4 Hybrid models.

Implements the two-pass MTP+PLE seeded 16-token block denoiser:

* Seed a block of ``QWEN4_BLOCK_SIZE`` (16) slots from the frozen MTP head
  (k=3 draft tokens) plus optional PLE n-gram streamer hints.
* Run 1-2 non-committing parallel denoising passes over the block while
  annealing a confidence threshold (0.85 -> 0.55), verifying draft tokens
  against argmax logits and unmasking confident slots.
* Force-fill any remaining MASK slots on the final pass and commit the block
  once via ``model.forward(..., commit=True)`` so DeltaNet recurrent state and
  Sparse Attention KV caches advance only for committed tokens.
* Emit acceptance / throughput telemetry suitable for mobile simulations.

The module imports and runs its ``--dry-run`` smoke test with numpy alone.  A
lightweight deterministic synthetic model/streamer is used only when the
full model modules are not yet importable (for example while sibling slices
are being built in parallel).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # Shared constants owned by Slice 1; fall back to the documented values.
    from qwen4_diffusion import (  # type: ignore
        QWEN4_BLOCK_SIZE,
        QWEN4_MTP_DRAFT_TOKENS,
        QWEN4_ROUTED_EXPERTS,
        QWEN4_TOTAL_LAYERS,
        QWEN4_TOP_K,
        __version__,
    )
except Exception:  # pragma: no cover - exercised while package is incomplete
    QWEN4_BLOCK_SIZE = 16
    QWEN4_MTP_DRAFT_TOKENS = 3
    QWEN4_ROUTED_EXPERTS = 256
    QWEN4_TOTAL_LAYERS = 40
    QWEN4_TOP_K = 8
    __version__ = "0.1.0"


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


@dataclass
class DenoiseTelemetry:
    """Aggregate metrics for speculative block denoising."""

    blocks: int = 0
    tokens_generated: int = 0
    draft_tokens: int = 0
    draft_accepted: int = 0
    acceptance_rate: float = 0.0
    passes: int = 0
    total_forward_calls: int = 0
    wall_ms: float = 0.0
    tokens_per_second: float = 0.0
    per_block: List[Dict[str, Any]] = field(default_factory=list)
    backend: str = "numpy"
    mask_remaining: int = 0
    state_commits: int = 0
    commit_only_ok: bool = True

    def update_rates(self) -> None:
        self.acceptance_rate = (
            float(self.draft_accepted) / float(self.draft_tokens)
            if self.draft_tokens > 0
            else 0.0
        )
        seconds = self.wall_ms / 1000.0
        self.tokens_per_second = (
            float(self.tokens_generated) / seconds if seconds > 0.0 else 0.0
        )

    def to_dict(self) -> Dict[str, Any]:
        self.update_rates()
        return {
            "blocks": int(self.blocks),
            "tokens_generated": int(self.tokens_generated),
            "draft_tokens": int(self.draft_tokens),
            "draft_accepted": int(self.draft_accepted),
            "acceptance_rate": float(self.acceptance_rate),
            "acceptance": float(self.acceptance_rate),
            "passes": int(self.passes),
            "total_forward_calls": int(self.total_forward_calls),
            "wall_ms": float(self.wall_ms),
            "tokens_per_second": float(self.tokens_per_second),
            "throughput": float(self.tokens_per_second),
            "per_block": list(self.per_block),
            "backend": self.backend,
            "mask_remaining": int(self.mask_remaining),
            "state_commits": int(self.state_commits),
            "commit_only_ok": bool(self.commit_only_ok),
        }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _to_numpy(value: Any) -> np.ndarray:
    """Convert numpy / torch / mlx tensors to a numpy array without hard deps."""

    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and callable(value.detach):
        detached = value.detach()
        if hasattr(detached, "cpu") and callable(detached.cpu):
            detached = detached.cpu()
        if hasattr(detached, "numpy") and callable(detached.numpy):
            return np.asarray(detached.numpy())
    if hasattr(value, "tolist") and callable(value.tolist):
        return np.asarray(value.tolist())
    return np.asarray(value)


def _extract_output_parts(output: Any) -> Tuple[Any, Any]:
    """Return ``(logits, states)`` from a HybridForwardOutput-like object."""

    if hasattr(output, "logits"):
        logits = output.logits
        states = getattr(output, "states", None)
        return logits, states
    if isinstance(output, tuple):
        if len(output) >= 3:
            return output[0], output[2]
        if len(output) == 2:
            return output[0], output[1]
        return output[0], None
    if isinstance(output, dict):
        return output.get("logits"), output.get("states")
    raise TypeError(f"Unsupported forward output type: {type(output)!r}")


def _state_fingerprint(states: Any) -> str:
    """Deterministic digest of nested state containers for commit checks."""

    hasher = hashlib.sha256()

    def visit(obj: Any) -> None:
        if obj is None:
            hasher.update(b"none")
            return
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            hasher.update(str(arr.shape).encode("ascii"))
            hasher.update(str(arr.dtype).encode("ascii"))
            hasher.update(arr.tobytes())
            return
        if hasattr(obj, "__dataclass_fields__"):
            hasher.update(type(obj).__name__.encode("ascii"))
            for f in dataclasses.fields(obj):
                visit(getattr(obj, f.name))
            return
        if isinstance(obj, dict):
            hasher.update(b"dict")
            for key in sorted(obj.keys(), key=lambda x: repr(x)):
                hasher.update(repr(key).encode("utf-8"))
                visit(obj[key])
            return
        if isinstance(obj, (list, tuple)):
            hasher.update(b"seq")
            for item in obj:
                visit(item)
            return
        if hasattr(obj, "tolist") and callable(obj.tolist):
            visit(_to_numpy(obj))
            return
        hasher.update(repr(obj).encode("utf-8"))

    visit(states)
    return hasher.hexdigest()


def _first_array_shape(obj: Any) -> Optional[List[int]]:
    if isinstance(obj, np.ndarray):
        return [int(dim) for dim in obj.shape]
    if hasattr(obj, "shape"):
        try:
            return [int(dim) for dim in obj.shape]
        except Exception:
            return None
    if hasattr(obj, "__dataclass_fields__"):
        for f in dataclasses.fields(obj):
            found = _first_array_shape(getattr(obj, f.name))
            if found is not None:
                return found
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = _first_array_shape(item)
            if found is not None:
                return found
    return None


def _state_shape_entry(state: Any) -> Any:
    if isinstance(state, np.ndarray):
        return [int(dim) for dim in state.shape]
    if hasattr(state, "__dataclass_fields__"):
        parts: Dict[str, Any] = {}
        for f in dataclasses.fields(state):
            shape = _first_array_shape(getattr(state, f.name))
            if shape is not None:
                parts[f.name] = shape
        return parts if parts else type(state).__name__
    if isinstance(state, (list, tuple)):
        shapes = [_first_array_shape(item) for item in state]
        return shapes if any(shape is not None for shape in shapes) else type(state).__name__
    shape = _first_array_shape(state)
    return shape if shape is not None else type(state).__name__


def _state_shapes(states: Any) -> List[Any]:
    if states is None:
        return []
    if isinstance(states, (list, tuple)):
        return [_state_shape_entry(state) for state in states]
    return [_state_shape_entry(states)]


def _resolve_backend(model: Any) -> str:
    backend = getattr(model, "backend", None)
    if isinstance(backend, str) and backend:
        return backend
    module_name = type(model).__module__
    if "mlx" in module_name:
        return "mlx"
    if "torch" in module_name:
        return "torch"
    return "numpy"


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    row_max = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - row_max
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _argmax_without_mask(probs: np.ndarray, mask_token_id: int) -> np.ndarray:
    masked = np.array(probs, dtype=np.float64, copy=True)
    if 0 <= mask_token_id < masked.shape[-1]:
        masked[..., mask_token_id] = -np.inf
    return np.argmax(masked, axis=-1).astype(np.int64)


# ---------------------------------------------------------------------------
# Speculative block denoiser
# ---------------------------------------------------------------------------


class SpeculativeBlockDenoiser:
    """MTP+PLE seeded block denoiser with annealed confidence unmasking."""

    def __init__(
        self,
        model: Any,
        config: Any,
        ple_streamer: Any = None,
        mask_token_id: Optional[int] = None,
        *,
        passes: int = 2,
        confidence_threshold: float = 0.85,
        anneal_floor: float = 0.55,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.config = config
        self.ple_streamer = ple_streamer
        vocab_size = int(getattr(config, "vocab_size", 151936))
        if mask_token_id is None:
            candidate = getattr(config, "mask_token_id", None)
            mask_token_id = int(candidate) if candidate is not None else vocab_size - 1
        self.mask_token_id = int(mask_token_id)
        self.block_size = int(getattr(config, "block_size", QWEN4_BLOCK_SIZE))
        self.mtp_draft_tokens = int(
            getattr(config, "mtp_draft_tokens", QWEN4_MTP_DRAFT_TOKENS)
        )
        self.passes = max(1, int(passes))
        self.confidence_threshold = float(confidence_threshold)
        self.anneal_floor = float(anneal_floor)
        self.seed = int(seed)
        self.vocab_size = vocab_size
        self.telemetry = DenoiseTelemetry(backend=_resolve_backend(model))
        self.states: Any = None
        self.committed_ids: List[int] = []
        self.block_index = 0
        self.state_shapes: List[Any] = []
        self.prefix_ids: List[int] = []

    # -- context / state management ----------------------------------------

    def reset(self, prefix_ids: Optional[Sequence[int]] = None) -> None:
        self.telemetry = DenoiseTelemetry(backend=_resolve_backend(self.model))
        self.states = None
        self.committed_ids = []
        self.block_index = 0
        self.state_shapes = []
        self.prefix_ids = []
        if prefix_ids is not None:
            self.warm_prefix(prefix_ids)

    def warm_prefix(self, prefix_ids: Sequence[int]) -> Any:
        ids = [int(tok) for tok in prefix_ids]
        if not ids:
            self.committed_ids = []
            return self.states
        prefix_arr = np.asarray(ids, dtype=np.int64)
        logits, states = self._forward(prefix_arr, commit=True)
        _ = logits
        self.states = states
        self.committed_ids = ids
        self.prefix_ids = ids
        self.telemetry.total_forward_calls += 1
        self.state_shapes = _state_shapes(self.states)
        return self.states

    def _forward(self, tokens: np.ndarray, *, commit: bool) -> Tuple[np.ndarray, Any]:
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        try:
            output = self.model.forward(arr, states=self.states, commit=commit)
        except TypeError:
            output = self.model.forward(arr, states=self.states)
        logits, states = _extract_output_parts(output)
        logits_np = _to_numpy(logits)
        return logits_np, states

    def _mtp_draft(self, context_ids: Sequence[int]) -> List[int]:
        if self.mtp_draft_tokens <= 0:
            return []
        context_arr = np.asarray([int(tok) for tok in context_ids], dtype=np.int64)
        if context_arr.size == 0:
            context_arr = np.asarray([0], dtype=np.int64)
        batch = context_arr[None, :]
        try:
            draft = self.model.mtp_draft(
                batch, hidden=None, states=self.states, k=self.mtp_draft_tokens
            )
        except TypeError:
            draft = self.model.mtp_draft(batch, k=self.mtp_draft_tokens)
        draft_np = _to_numpy(draft).reshape(-1)
        return [int(tok) for tok in draft_np[: self.mtp_draft_tokens]]

    def _ple_hints(self, context_ids: Sequence[int]) -> List[Tuple[int, float]]:
        if self.ple_streamer is None:
            return []
        count = max(1, min(self.block_size, self.mtp_draft_tokens))
        try:
            hints = self.ple_streamer.suggest(
                [int(tok) for tok in context_ids], count=count, min_confidence=0.0
            )
        except TypeError:
            hints = self.ple_streamer.suggest([int(tok) for tok in context_ids], count)
        parsed: List[Tuple[int, float]] = []
        for item in hints or []:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                token = int(item[0])
                confidence = float(item[1])
            else:
                token = int(item)
                confidence = 0.0
            if 0 <= token < self.vocab_size and token != self.mask_token_id:
                parsed.append((token, confidence))
        parsed.sort(key=lambda pair: (-pair[1], pair[0]))
        return parsed

    def _seed_block(
        self, context_ids: Sequence[int]
    ) -> Tuple[List[int], Dict[int, int], List[int], List[Tuple[int, float]]]:
        tokens = [self.mask_token_id] * self.block_size
        draft_positions: Dict[int, int] = {}
        mtp_tokens = self._mtp_draft(context_ids)
        mtp_used: List[int] = []
        for slot, token in enumerate(mtp_tokens[: self.block_size]):
            if 0 <= token < self.vocab_size and token != self.mask_token_id:
                tokens[slot] = token
                draft_positions[slot] = token
                mtp_used.append(token)
        hints = self._ple_hints(context_ids)
        cursor = min(len(mtp_used), self.block_size)
        for token, _confidence in hints:
            while cursor < self.block_size and tokens[cursor] != self.mask_token_id:
                cursor += 1
            if cursor >= self.block_size:
                break
            tokens[cursor] = token
            draft_positions[cursor] = token
            cursor += 1
        return tokens, draft_positions, mtp_used, hints

    # -- denoising ----------------------------------------------------------

    def _threshold_for_pass(self, pass_index: int) -> float:
        if self.passes <= 1:
            return float(self.anneal_floor)
        fraction = float(pass_index) / float(self.passes - 1)
        return float(
            self.confidence_threshold
            + (self.anneal_floor - self.confidence_threshold) * fraction
        )

    def denoise_block(
        self, context_ids: Optional[Sequence[int]] = None
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        if context_ids is None:
            context = list(self.committed_ids)
        else:
            context = [int(tok) for tok in context_ids]
        if self.states is None and self.committed_ids:
            self.warm_prefix(list(self.committed_ids))

        seed_tokens, draft_positions, mtp_used, hints = self._seed_block(context)
        active = np.asarray(seed_tokens, dtype=np.int64)
        draft_count = len(draft_positions)
        draft_accepted = 0
        draft_rejected = 0
        verified_positions: set = set()
        forward_calls_block = 0
        passes_used = 0
        threshold_trace: List[float] = []
        unmasked_per_pass: List[int] = []
        confidence_trace: List[List[float]] = []
        pre_fingerprint = _state_fingerprint(self.states)

        predictions = np.zeros(self.block_size, dtype=np.int64)
        for pass_index in range(self.passes):
            logits, _ = self._forward(active, commit=False)
            forward_calls_block += 1
            passes_used += 1
            block_logits = logits[0] if logits.ndim == 3 else logits
            probs = _softmax_rows(block_logits)
            confidence = np.max(probs, axis=-1)
            predictions = _argmax_without_mask(probs, self.mask_token_id)
            threshold = self._threshold_for_pass(pass_index)
            threshold_trace.append(round(float(threshold), 6))
            confidence_trace.append([round(float(c), 6) for c in confidence])

            # Verify seeded draft tokens (MTP + PLE hints) against argmax.
            for position, draft_token in draft_positions.items():
                if position in verified_positions:
                    continue
                verified_positions.add(position)
                if int(predictions[position]) == int(draft_token):
                    draft_accepted += 1
                else:
                    draft_rejected += 1
                    active[position] = self.mask_token_id

            is_final = pass_index == self.passes - 1
            unmasked_now = 0
            for position in range(self.block_size):
                if int(active[position]) == self.mask_token_id:
                    if is_final or float(confidence[position]) >= threshold:
                        active[position] = int(predictions[position])
                        unmasked_now += 1
            unmasked_per_pass.append(unmasked_now)

        # Final safety net: never allow MASK to leave the denoiser.
        if np.any(active == self.mask_token_id):
            for position in range(self.block_size):
                if int(active[position]) == self.mask_token_id:
                    active[position] = int(predictions[position])
                    if int(active[position]) == self.mask_token_id:
                        active[position] = int((int(predictions[position]) + 1) % max(1, self.vocab_size - 1))

        post_noncommit_fingerprint = _state_fingerprint(self.states)
        commit_only_ok = pre_fingerprint == post_noncommit_fingerprint

        # Commit the finalized block exactly once; state advances only here.
        _, committed_states = self._forward(active, commit=True)
        forward_calls_block += 1
        self.states = committed_states
        self.telemetry.state_commits += 1
        self.telemetry.commit_only_ok = bool(
            self.telemetry.commit_only_ok and commit_only_ok
        )
        block_tokens = [int(tok) for tok in active]
        self.committed_ids.extend(block_tokens)
        self.block_index += 1
        self.state_shapes = _state_shapes(self.states)

        mask_remaining = sum(
            1 for tok in block_tokens if tok == self.mask_token_id
        )
        block_acceptance = (
            float(draft_accepted) / float(draft_count) if draft_count > 0 else 0.0
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        block_record = {
            "block_index": self.block_index - 1,
            "tokens": block_tokens,
            "block_size": self.block_size,
            "mtp_draft_tokens": len(mtp_used),
            "ple_hint_tokens": len(hints),
            "draft_tokens": int(draft_count),
            "draft_accepted": int(draft_accepted),
            "draft_rejected": int(draft_rejected),
            "acceptance_rate": float(block_acceptance),
            "passes": int(passes_used),
            "forward_calls": int(forward_calls_block),
            "threshold_trace": threshold_trace,
            "confidence_trace": confidence_trace,
            "unmasked_per_pass": [int(value) for value in unmasked_per_pass],
            "mask_remaining": int(mask_remaining),
            "wall_ms": float(elapsed_ms),
            "tokens_per_second": (
                float(self.block_size) / (elapsed_ms / 1000.0)
                if elapsed_ms > 0.0
                else 0.0
            ),
            "commit_only_ok": bool(commit_only_ok),
        }

        self.telemetry.blocks += 1
        self.telemetry.tokens_generated += self.block_size
        self.telemetry.draft_tokens += int(draft_count)
        self.telemetry.draft_accepted += int(draft_accepted)
        self.telemetry.passes += int(passes_used)
        self.telemetry.total_forward_calls += int(forward_calls_block)
        self.telemetry.wall_ms += elapsed_ms
        self.telemetry.mask_remaining += int(mask_remaining)
        self.telemetry.per_block.append(block_record)
        self.telemetry.update_rates()
        return block_record

    def generate(
        self, prefix_ids: Sequence[int], num_blocks: int
    ) -> Dict[str, Any]:
        """Warm the prefix, denoise ``num_blocks`` blocks, and return a summary."""

        self.reset()
        self.warm_prefix(prefix_ids)
        generated_blocks: List[Dict[str, Any]] = []
        for _ in range(max(0, int(num_blocks))):
            generated_blocks.append(self.denoise_block())
        self.telemetry.update_rates()
        generated_tokens: List[int] = []
        for record in generated_blocks:
            generated_tokens.extend(record["tokens"])
        mask_remaining = sum(
            1 for token in self.committed_ids if int(token) == self.mask_token_id
        )
        return {
            "prefix_ids": [int(tok) for tok in prefix_ids],
            "committed_ids": [int(tok) for tok in self.committed_ids],
            "generated_tokens": [int(tok) for tok in generated_tokens],
            "blocks": generated_blocks,
            "block_size": self.block_size,
            "mask_token_id": self.mask_token_id,
            "mask_remaining": int(mask_remaining),
            "telemetry": self.telemetry.to_dict(),
            "state_shapes": list(self.state_shapes),
        }


# ---------------------------------------------------------------------------
# Numpy-only synthetic fallback runtime (used while sibling slices land)
# ---------------------------------------------------------------------------


@dataclass
class _FallbackConfig:
    vocab_size: int = 256
    hidden_size: int = 32
    num_hidden_layers: int = 4
    block_size: int = QWEN4_BLOCK_SIZE
    num_routed_experts: int = QWEN4_ROUTED_EXPERTS
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 8
    shared_expert_intermediate_size: int = 8
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 8
    deltanet_num_heads: int = 4
    deltanet_key_dim: int = 8
    deltanet_value_dim: int = 8
    deltanet_conv_kernel: int = 4
    lora_rank: int = 32
    lora_alpha: int = 64
    mtp_draft_tokens: int = QWEN4_MTP_DRAFT_TOKENS
    ple_row_bytes: int = 4096
    ple_cache_bytes: int = 1 << 20
    gsq_grid_id: str = "qwen4-iq3xxs-gumbel-v1"

    def layer_kind(self, idx: int) -> str:
        return "sparse_attention" if idx % 4 == 3 else "deltanet"

    @property
    def num_sparse_attention_layers(self) -> int:
        return sum(1 for idx in range(self.num_hidden_layers) if self.layer_kind(idx) == "sparse_attention")

    @property
    def num_deltanet_layers(self) -> int:
        return self.num_hidden_layers - self.num_sparse_attention_layers

    @classmethod
    def tiny(cls, num_hidden_layers: int = 4) -> "_FallbackConfig":
        return cls(num_hidden_layers=int(num_hidden_layers))


@dataclass
class _HybridForwardOutput:
    logits: np.ndarray
    hidden: np.ndarray
    states: List[np.ndarray]


class _SyntheticQwen4Model:
    """Deterministic numpy-only stand-in implementing the Hybrid model API."""

    def __init__(self, config: Any, seed: int = 0) -> None:
        self.config = config
        self.seed = int(seed)
        self.backend = "numpy"
        self.vocab_size = int(getattr(config, "vocab_size", 256))
        self.num_layers = int(getattr(config, "num_hidden_layers", 4))
        self.hidden_size = int(getattr(config, "hidden_size", 32))
        self.mask_token_id = self.vocab_size - 1

    def _base_seed(self, states: Any) -> int:
        digest = 1469598103934665603
        if states is not None:
            seq = states if isinstance(states, (list, tuple)) else [states]
            for index, state in enumerate(seq):
                arr = _to_numpy(state).astype(np.float64).reshape(-1)
                if arr.size:
                    total = float(np.sum(arr))
                    digest = (
                        digest * 131
                        + int(abs(total) * 1_000_000.0)
                        + arr.size
                        + index * 7919
                    ) & 0x7FFFFFFF
        return int((digest ^ (self.seed * 2654435761)) & 0x7FFFFFFF)

    def _predict(self, base: int, position: int) -> int:
        limit = max(1, self.vocab_size - 1)
        mixed = (
            base * 1103515245
            + (position + 1) * 7919
            + self.seed * 104729
            + 12345
        )
        token = int(mixed % limit)
        if token == self.mask_token_id:
            token = (token + 1) % limit
        return token

    def _fresh_states(self, states: Any) -> List[np.ndarray]:
        if states is None:
            return [
                np.zeros(self.hidden_size, dtype=np.float32)
                for _ in range(self.num_layers)
            ]
        seq = list(states) if isinstance(states, (list, tuple)) else [states]
        result: List[np.ndarray] = []
        for item in seq:
            arr = _to_numpy(item).astype(np.float32, copy=True)
            result.append(arr)
        while len(result) < self.num_layers:
            result.append(np.zeros(self.hidden_size, dtype=np.float32))
        return result[: self.num_layers]

    def forward(
        self,
        input_ids: Any,
        states: Any = None,
        commit: bool = False,
        return_hidden: bool = False,
    ) -> _HybridForwardOutput:
        arr = np.asarray(input_ids, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch, seq_len = arr.shape
        vocab = self.vocab_size
        logits = np.zeros((batch, seq_len, vocab), dtype=np.float32)
        base = self._base_seed(states)
        for b in range(batch):
            for t in range(seq_len):
                pred = self._predict(base, t)
                confidence = max(0.52, 0.97 - 0.03 * (t % 16))
                if vocab > 1:
                    peak = math.log(
                        confidence * float(vocab - 1) / max(1e-6, 1.0 - confidence)
                    )
                else:
                    peak = 0.0
                logits[b, t, :] = 0.0
                logits[b, t, pred] = float(peak)
        hidden = np.zeros((batch, seq_len, self.hidden_size), dtype=np.float32)
        new_states = self._fresh_states(states)
        if commit:
            token_mix = float(np.sum(arr.astype(np.float64)))
            for index, state in enumerate(new_states):
                update = ((self.seed + index * 17 + int(token_mix)) % 97) * 0.01
                new_states[index] = np.tanh(0.5 * state + update).astype(np.float32)
        if return_hidden:
            return _HybridForwardOutput(logits, hidden, new_states)
        return _HybridForwardOutput(logits, hidden, new_states)

    def mtp_draft(
        self,
        input_ids: Any,
        hidden: Any = None,
        states: Any = None,
        k: Optional[int] = None,
    ) -> np.ndarray:
        _ = input_ids
        _ = hidden
        count = int(k if k is not None else getattr(self.config, "mtp_draft_tokens", 3))
        base = self._base_seed(states)
        tokens = [self._predict(base, position) for position in range(count)]
        return np.asarray([tokens], dtype=np.int64)


class _SyntheticPleStreamer:
    """Deterministic stand-in for PleMmapStreamer.suggest()."""

    def __init__(self, vocab_size: int, seed: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.seed = int(seed)
        self.calls = 0

    def suggest(
        self,
        context_ids: Sequence[int],
        count: int = 3,
        min_confidence: float = 0.0,
    ) -> List[Tuple[int, float]]:
        self.calls += 1
        digest = (self.seed * 2654435761 + 1469598103934665603) & 0x7FFFFFFF
        for token in context_ids:
            digest = (digest * 1103515245 + int(token) + 12345) & 0x7FFFFFFF
        limit = max(1, self.vocab_size - 1)
        results: List[Tuple[int, float]] = []
        for index in range(int(count)):
            confidence = max(0.0, 0.9 - 0.15 * index)
            if confidence < min_confidence:
                continue
            token = int((digest + (index + 1) * 7919) % limit)
            if token == self.vocab_size - 1:
                token = (token + 1) % limit
            results.append((token, float(confidence)))
        return results

    def stats(self) -> Dict[str, Any]:
        return {"calls": self.calls, "engine": "synthetic"}

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Dry-run runtime construction
# ---------------------------------------------------------------------------


@dataclass
class _Runtime:
    config: Any
    model: Any
    ple_streamer: Any
    model_source: str
    ple_source: str
    ple_info: Dict[str, Any]
    cleanup: List[Any] = field(default_factory=list)


def _construct_runtime(
    layers: int, seed: int, backend: str, workspace: Path
) -> _Runtime:
    config_cls = None
    model_cls = None
    import_note = ""
    try:
        from qwen4_diffusion import Qwen4Config as config_cls  # type: ignore
    except Exception as exc:
        config_cls = None
        import_note = f"{type(exc).__name__}: {exc}"
    try:
        from qwen4_diffusion.model.qwen4_hybrid import (  # type: ignore
            Qwen4HybridModel as model_cls,
        )
    except Exception as exc:
        model_cls = None
        if not import_note:
            import_note = f"{type(exc).__name__}: {exc}"

    cleanup: List[Any] = []
    if config_cls is not None and model_cls is not None:
        try:
            config = config_cls.tiny(num_hidden_layers=int(layers))
            selected_backend = backend if backend != "auto" else "numpy"
            model = model_cls(
                config, backend=selected_backend, seed=int(seed), synthetic=True
            )
            model_source = f"qwen4_diffusion.model.qwen4_hybrid:{selected_backend}"
        except Exception as exc:
            import_note = f"{type(exc).__name__}: {exc}"
            config = _FallbackConfig.tiny(int(layers))
            model = _SyntheticQwen4Model(config, seed=int(seed))
            model_source = "internal_synthetic_fallback"
    else:
        config = _FallbackConfig.tiny(int(layers))
        model = _SyntheticQwen4Model(config, seed=int(seed))
        model_source = "internal_synthetic_fallback"

    ple_streamer = None
    ple_source = "disabled"
    ple_info: Dict[str, Any] = {}
    try:
        from qwen4_diffusion.io.ple_mmap import (  # type: ignore
            PleMmapStreamer,
            build_synthetic_ple_table,
        )

        row_bytes = int(getattr(config, "ple_row_bytes", 4096))
        path = workspace / "ple_dry_run.gguf"
        ple_info = build_synthetic_ple_table(
            str(path),
            rows=16,
            row_bytes=row_bytes,
            vocab_size=int(getattr(config, "vocab_size", 256)),
            seed=int(seed),
        )
        ple_streamer = PleMmapStreamer(
            str(path),
            row_bytes=row_bytes,
            cache_bytes=int(getattr(config, "ple_cache_bytes", 1 << 20)),
            hot_rows=8,
        )
        ple_source = "qwen4_diffusion.io.ple_mmap"
        cleanup.append(ple_streamer)
    except Exception as exc:
        ple_streamer = _SyntheticPleStreamer(
            vocab_size=int(getattr(config, "vocab_size", 256)), seed=int(seed)
        )
        ple_source = "internal_synthetic_fallback"
        ple_info = {
            "fallback": True,
            "reason": f"{type(exc).__name__}: {exc}",
            "rows": 16,
        }

    if import_note and model_source == "internal_synthetic_fallback":
        ple_info = dict(ple_info)
        ple_info["model_import_note"] = import_note[:240]

    return _Runtime(
        config=config,
        model=model,
        ple_streamer=ple_streamer,
        model_source=model_source,
        ple_source=ple_source,
        ple_info=ple_info,
        cleanup=cleanup,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qwen4 Hybrid speculative block-diffusion denoiser"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Run deterministic synthetic smoke test"
    )
    parser.add_argument(
        "--layers", type=int, default=4, help="Tiny model layer count (default: 4)"
    )
    parser.add_argument(
        "--blocks", type=int, default=3, help="Number of 16-token blocks to denoise"
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed")
    parser.add_argument(
        "--passes", type=int, default=2, help="Denoising passes per block (1-2)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="numpy",
        choices=["auto", "numpy", "torch", "mlx"],
        help="Backend hint for the model",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.85,
        help="Initial annealed confidence threshold",
    )
    parser.add_argument(
        "--anneal-floor",
        type=float,
        default=0.55,
        help="Final annealed confidence threshold",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.layers < 1:
        parser.error("--layers must be >= 1")
    if args.blocks < 1:
        parser.error("--blocks must be >= 1")
    if args.passes < 1:
        parser.error("--passes must be >= 1")

    with tempfile.TemporaryDirectory(prefix="qwen4_specdiff_") as tmp:
        workspace = Path(tmp)
        runtime = _construct_runtime(
            layers=args.layers,
            seed=args.seed,
            backend=args.backend,
            workspace=workspace,
        )
        try:
            denoiser = SpeculativeBlockDenoiser(
                runtime.model,
                runtime.config,
                ple_streamer=runtime.ple_streamer,
                passes=args.passes,
                confidence_threshold=args.confidence_threshold,
                anneal_floor=args.anneal_floor,
                seed=args.seed,
            )
            vocab_size = int(getattr(runtime.config, "vocab_size", 256))
            prefix = [min(1, vocab_size - 2), min(2, vocab_size - 2), min(3, vocab_size - 2)]
            prefix = [max(0, tok) for tok in prefix]
            result = denoiser.generate(prefix, args.blocks)
            telemetry = denoiser.telemetry.to_dict()
            committed = result["committed_ids"]
            generated = result["generated_tokens"]
            mask_id = denoiser.mask_token_id
            blocks_mask = sum(
                1
                for block in result["blocks"]
                for token in block["tokens"]
                if int(token) == mask_id
            )
            committed_mask = sum(1 for token in committed if int(token) == mask_id)
            generated_mask = sum(1 for token in generated if int(token) == mask_id)
            mask_remaining = max(blocks_mask, committed_mask, generated_mask)
            no_mask_ok = mask_remaining == 0
            state_shapes = result["state_shapes"]
            expected_layers = int(getattr(runtime.config, "num_hidden_layers", args.layers))
            state_shapes_ok = (
                len(state_shapes) == expected_layers
                and all(shape not in (None, [], {}) for shape in state_shapes)
            )
            per_block_summary = [
                {
                    "block_index": block["block_index"],
                    "tokens": block["tokens"],
                    "draft_tokens": block["draft_tokens"],
                    "draft_accepted": block["draft_accepted"],
                    "acceptance_rate": block["acceptance_rate"],
                    "passes": block["passes"],
                    "forward_calls": block["forward_calls"],
                    "threshold_trace": block["threshold_trace"],
                    "unmasked_per_pass": block["unmasked_per_pass"],
                    "mask_remaining": block["mask_remaining"],
                    "tokens_per_second": block["tokens_per_second"],
                }
                for block in result["blocks"]
            ]
            telemetry["per_block"] = per_block_summary
            summary = {
                "mode": "dry-run" if args.dry_run else "run",
                "dry_run": bool(args.dry_run),
                "version": __version__,
                "backend": telemetry["backend"],
                "engine": "numpy",
                "model_source": runtime.model_source,
                "ple_source": runtime.ple_source,
                "ple_info": runtime.ple_info,
                "layers": expected_layers,
                "blocks_generated": len(result["blocks"]),
                "block_size": denoiser.block_size,
                "mask_token_id": mask_id,
                "prefix_ids": result["prefix_ids"],
                "committed_ids": committed,
                "generated_tokens": generated,
                "mask_remaining": int(mask_remaining),
                "no_mask_ok": bool(no_mask_ok),
                "state_shapes": state_shapes,
                "state_shapes_ok": bool(state_shapes_ok),
                "state_commits": int(telemetry["state_commits"]),
                "commit_only_ok": bool(telemetry["commit_only_ok"]),
                "acceptance": float(telemetry["acceptance_rate"]),
                "acceptance_rate": float(telemetry["acceptance_rate"]),
                "throughput": float(telemetry["tokens_per_second"]),
                "tokens_per_second": float(telemetry["tokens_per_second"]),
                "passes": int(telemetry["passes"]),
                "total_forward_calls": int(telemetry["total_forward_calls"]),
                "wall_ms": float(telemetry["wall_ms"]),
                "telemetry": telemetry,
            }
            print(json.dumps(summary, indent=2, sort_keys=False))
            if not no_mask_ok or not state_shapes_ok:
                return 1
        finally:
            for resource in runtime.cleanup:
                try:
                    resource.close()
                except Exception as exc:
                    _ = exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
