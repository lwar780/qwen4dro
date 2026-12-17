"""Zero-copy mmap streamer for Qwen4 per-layer embedding (PLE) tables.

Each table row is ``row_bytes`` long and begins with a 16-byte header packed
as ``<IIfI`` (magic, token_hint, confidence, flags), followed by payload
bytes.  Rows are accessed through a read-only memory map, prefetched and
evicted with page-aligned ``madvise`` calls (with a ctypes fallback), and
cached in a bounded LRU hot set.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import mmap
import numbers
import os
import struct
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "PLE_ROW_MAGIC",
    "PLE_HEADER_BYTES",
    "PLE_DEFAULT_ROW_BYTES",
    "PleRow",
    "PleMmapStreamer",
    "build_synthetic_ple_table",
    "ngram_hash",
]

PLE_ROW_MAGIC = 0x504C4534
PLE_HEADER_BYTES = 16
PLE_HEADER_STRUCT = struct.Struct("<IIfI")
PLE_DEFAULT_ROW_BYTES = 4096
PLE_DEFAULT_CACHE_BYTES = 512 * 1024 * 1024
PLE_DEFAULT_HOT_ROWS = 256

_U64_MASK = (1 << 64) - 1
_FNV_OFFSET_BASIS = 14695981039346656037
_FNV_PRIME = 1099511628211


@dataclass(frozen=True)
class PleRow:
    """One decoded PLE table row backed by the mmap payload bytes."""

    token_hint: int
    confidence: float
    payload: memoryview
    row_index: int


def _coerce_context_ids(context_ids: Any) -> List[int]:
    if context_ids is None:
        return []
    if isinstance(context_ids, (numbers.Integral,)) and not isinstance(
        context_ids, bool
    ):
        return [int(context_ids)]
    if hasattr(context_ids, "detach") and hasattr(context_ids, "cpu"):
        with contextlib.suppress(Exception):
            context_ids = context_ids.detach().cpu().tolist()
    elif hasattr(context_ids, "tolist"):
        with contextlib.suppress(Exception):
            context_ids = context_ids.tolist()
    if isinstance(context_ids, (numbers.Integral,)) and not isinstance(
        context_ids, bool
    ):
        return [int(context_ids)]
    try:
        items = list(context_ids)
    except TypeError:
        return [int(context_ids)]
    ids: List[int] = []
    for item in items:
        if isinstance(item, (list, tuple)):
            for sub in item:
                ids.append(int(sub))
        else:
            ids.append(int(item))
    return ids


def ngram_hash(context_ids: Any) -> int:
    """Return a deterministic 64-bit FNV-1a hash of a token n-gram."""

    ids = _coerce_context_ids(context_ids)
    h = _FNV_OFFSET_BASIS
    h ^= len(ids) & 0xFFFFFFFF
    h = (h * _FNV_PRIME) & _U64_MASK
    for token in ids:
        value = int(token) & 0xFFFFFFFF
        for shift in (0, 8, 16, 24):
            h ^= (value >> shift) & 0xFF
            h = (h * _FNV_PRIME) & _U64_MASK
    # SplitMix64 finalizer for stable avalanche across similar n-grams.
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & _U64_MASK
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & _U64_MASK
    h ^= h >> 33
    return h


def _page_size() -> int:
    for getter in (
        lambda: os.sysconf("SC_PAGE_SIZE"),
        lambda: mmap.PAGESIZE,
        lambda: mmap.ALLOCATIONGRANULARITY,
    ):
        try:
            value = int(getter())
            if value > 0:
                return value
        except (AttributeError, OSError, ValueError):
            continue
    return 4096


class PleMmapStreamer:
    """Mmap-backed PLE row reader with bounded hot-row LRU and madvise."""

    def __init__(
        self,
        path: os.PathLike | str,
        row_bytes: int = PLE_DEFAULT_ROW_BYTES,
        cache_bytes: int = PLE_DEFAULT_CACHE_BYTES,
        hot_rows: int = PLE_DEFAULT_HOT_ROWS,
    ):
        if isinstance(row_bytes, bool) or not isinstance(row_bytes, int):
            raise TypeError("row_bytes must be an integer")
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int):
            raise TypeError("cache_bytes must be an integer")
        if cache_bytes < 0:
            raise ValueError("cache_bytes must be non-negative")
        if isinstance(hot_rows, bool) or not isinstance(hot_rows, int):
            raise TypeError("hot_rows must be an integer")
        if hot_rows < 0:
            raise ValueError("hot_rows must be non-negative")

        self.path = os.fspath(path)
        self.cache_bytes = int(cache_bytes)
        self.hot_rows = int(hot_rows)
        self.page_size = _page_size()

        self._fh = None
        self._mm: Optional[mmap.mmap] = None
        self._closed = False
        self._cache: "OrderedDict[int, PleRow]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._lookups = 0
        self._suggest_calls = 0
        self._evictions = 0
        self._evict_calls = 0
        self._prefetch_calls = 0
        self._prefetch_success = 0
        self._evict_success = 0
        self._invalid_rows = 0
        self._advise_ops = 0
        self._advise_backend = "none"
        self._ctypes_address: Optional[int] = None

        self.mode = "synthetic_header"
        self.row_bytes = int(row_bytes)
        self.row_stride = int(row_bytes)
        self.payload_bytes = max(0, int(row_bytes) - PLE_HEADER_BYTES)
        self.header_bytes = PLE_HEADER_BYTES
        self.row_count = 0
        self.quant_type: Optional[str] = None
        self.tensor_name: Optional[str] = None
        self.tensor_n_bytes: Optional[int] = None
        self.tensor_offset: Optional[int] = None
        self.tensor_abs_offset: Optional[int] = None
        self.row_elements: Optional[int] = None
        self.data_offset = 0
        self.gguf_alignment: Optional[int] = None
        self._row_offset_base = 0
        self._tensor_info: Optional[Dict[str, Any]] = None

        try:
            self._fh = open(self.path, "rb")
            self.file_size = os.fstat(self._fh.fileno()).st_size
            if self.file_size <= 0:
                raise ValueError(f"PLE table is empty: {self.path}")
            magic = self._fh.read(4)
            self._fh.seek(0)
            if magic == b"GGUF":
                self.mode = "gguf_q8_0"
                from .gguf_reader import GGUFReader

                reader = GGUFReader(self.path)
                try:
                    info = reader.ple_table_info()
                    if info is None:
                        raise ValueError(
                            "GGUF file does not contain a supported Q8_0 PLE tensor"
                        )
                    rows = int(info["rows"])
                    row_elements = int(info["row_elements"])
                    stride = int(info["row_stride"])
                    if rows <= 0 or row_elements <= 0 or stride <= 0:
                        raise ValueError("GGUF PLE tensor has invalid dimensions")
                    if int(info["n_bytes"]) != rows * stride:
                        raise ValueError(
                            "GGUF PLE tensor byte size does not match row stride"
                        )
                    absolute = int(info["absolute_offset"])
                    if absolute < 0 or absolute + int(info["n_bytes"]) > self.file_size:
                        raise ValueError("GGUF PLE tensor data exceeds file bounds")
                    self.row_count = rows
                    self.row_stride = stride
                    self.row_bytes = stride
                    self.payload_bytes = stride
                    self.header_bytes = 0
                    self.row_elements = row_elements
                    self.quant_type = str(info["qtype"])
                    self.tensor_name = str(info["tensor"])
                    self.tensor_n_bytes = int(info["n_bytes"])
                    self.tensor_offset = int(info["offset"])
                    self.tensor_abs_offset = absolute
                    self.data_offset = int(info["data_offset"])
                    self.gguf_alignment = int(reader.alignment)
                    self._row_offset_base = absolute
                    self._tensor_info = dict(info)
                finally:
                    reader.close()
            else:
                if int(row_bytes) < PLE_HEADER_BYTES:
                    raise ValueError(
                        f"row_bytes must be at least {PLE_HEADER_BYTES}, got {row_bytes}"
                    )
                if self.file_size % int(row_bytes) != 0:
                    raise ValueError(
                        f"PLE table size {self.file_size} is not a multiple of "
                        f"row_bytes {row_bytes}"
                    )
                self.mode = "synthetic_header"
                self.row_count = self.file_size // int(row_bytes)
                self.row_stride = int(row_bytes)
                self.row_bytes = int(row_bytes)
                self.payload_bytes = int(row_bytes) - PLE_HEADER_BYTES
                self.header_bytes = PLE_HEADER_BYTES
                self._row_offset_base = 0
            self._builtin_madvise = hasattr(mmap.mmap, "madvise")
            access = mmap.ACCESS_READ
            if not self._builtin_madvise:
                with contextlib.suppress(Exception):
                    self._mm = mmap.mmap(
                        self._fh.fileno(), 0, access=mmap.ACCESS_COPY
                    )
                if self._mm is None:
                    self._mm = mmap.mmap(
                        self._fh.fileno(), 0, access=access
                    )
            else:
                self._mm = mmap.mmap(self._fh.fileno(), 0, access=access)
            if self._builtin_madvise:
                self._advise_backend = "mmap.madvise"
            elif self._get_ctypes_address() is not None:
                self._advise_backend = "ctypes"
            self._init_ctypes_fallback()
        except Exception:
            self._close_unchecked()
            raise

        if self.hot_rows <= 0 or self.cache_bytes <= 0:
            capacity = 0
        else:
            capacity = min(self.hot_rows, self.cache_bytes // max(1, self.row_bytes))
        self._cache_capacity_rows = max(0, min(int(capacity), self.row_count))

    # -- madvise / ctypes helpers ---------------------------------------
    def _get_ctypes_address(self) -> Optional[int]:
        if self._ctypes_address is not None:
            return self._ctypes_address
        if self._mm is None:
            return None
        try:
            import ctypes  # standard library, imported lazily

            buf = ctypes.c_char.from_buffer(self._mm)
            self._ctypes_address = int(ctypes.addressof(buf))
            self._ctypes_char_buf = buf
            return self._ctypes_address
        except Exception:
            return None

    def _init_ctypes_fallback(self) -> None:
        if self._advise_backend != "ctypes":
            return
        try:
            import ctypes  # standard library, imported lazily

            self._libc = ctypes.CDLL(None, use_errno=True)
            if not hasattr(self._libc, "madvise"):
                self._advise_backend = "none"
                return
            self._ctypes = ctypes
            self._ctypes_address = self._get_ctypes_address()
        except Exception:
            self._advise_backend = "none"

    def _advice_value(self, name: str) -> int:
        fallback = {"MADV_WILLNEED": 3, "MADV_DONTNEED": 4}.get(name, 0)
        return int(getattr(mmap, name, fallback))

    def _advise(self, name: str, start: int, length: int) -> bool:
        """Apply ``madvise`` to a page-aligned, file-clamped range."""

        if self._mm is None or self._closed:
            return False
        if length <= 0 or self.file_size <= 0:
            return False
        page = self.page_size
        aligned_start = (int(start) // page) * page
        aligned_end = ((int(start) + int(length) + page - 1) // page) * page
        if aligned_start >= self.file_size:
            return False
        if aligned_end > self.file_size:
            aligned_end = self.file_size
        aligned_length = aligned_end - aligned_start
        if aligned_length <= 0:
            return False
        advice = self._advice_value(name)
        self._advise_ops += 1

        if hasattr(self._mm, "madvise"):
            try:
                self._mm.madvise(advice, aligned_start, aligned_length)
                self._advise_backend = "mmap.madvise"
                return True
            except (AttributeError, OSError, ValueError):
                pass

        if self._advise_backend in ("ctypes", "none") or not self._builtin_madvise:
            try:
                import ctypes  # standard library

                libc = getattr(self, "_libc", None)
                if libc is None:
                    libc = ctypes.CDLL(None, use_errno=True)
                    self._libc = libc
                address = self._get_ctypes_address()
                if address is None or not hasattr(libc, "madvise"):
                    self._advise_backend = "none"
                    return False
                rc = libc.madvise(
                    ctypes.c_void_p(address + aligned_start),
                    ctypes.c_size_t(aligned_length),
                    ctypes.c_int(advice),
                )
                if rc == 0:
                    self._advise_backend = "ctypes"
                    return True
            except Exception:
                pass
        return False

    def _row_offset(self, row_index: int) -> int:
        return self._row_offset_base + int(row_index) * self.row_stride

    def _prefetch_row(self, row_index: int) -> None:
        self._prefetch_calls += 1
        if self._advise(
            "MADV_WILLNEED", self._row_offset(row_index), self.row_stride
        ):
            self._prefetch_success += 1

    def _evict_row_pages(self, row_index: int) -> None:
        self._evict_calls += 1
        if self._advise(
            "MADV_DONTNEED", self._row_offset(row_index), self.row_stride
        ):
            self._evict_success += 1

    # -- row access ------------------------------------------------------
    def _ensure_open(self) -> None:
        if self._closed or self._mm is None:
            raise ValueError("PleMmapStreamer is closed")

    def _read_row(self, row_index: int) -> Optional[PleRow]:
        self._ensure_open()
        if row_index < 0 or row_index >= self.row_count:
            return None
        offset = self._row_offset(row_index)
        if self.mode == "gguf_q8_0":
            payload_start = offset
            payload_end = offset + self.row_stride
            payload = memoryview(self._mm)[payload_start:payload_end].toreadonly()
            return PleRow(
                token_hint=0,
                confidence=0.0,
                payload=payload,
                row_index=int(row_index),
            )
        try:
            magic, token_hint, confidence, _flags = PLE_HEADER_STRUCT.unpack_from(
                self._mm, offset
            )
        except struct.error:
            self._invalid_rows += 1
            return None
        if magic != PLE_ROW_MAGIC:
            self._invalid_rows += 1
            return None
        payload_start = offset + PLE_HEADER_BYTES
        payload_end = offset + self.row_bytes
        payload = memoryview(self._mm)[payload_start:payload_end].toreadonly()
        return PleRow(
            token_hint=int(token_hint),
            confidence=float(confidence),
            payload=payload,
            row_index=int(row_index),
        )

    def read_row(self, row_index: int) -> Optional[PleRow]:
        """Read a specific row through the hot LRU cache."""

        self._ensure_open()
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise TypeError("row_index must be an integer")
        if row_index < 0 or row_index >= self.row_count:
            return None
        return self._get_row(int(row_index), count_lookup=True)

    def _enforce_cache_cap(self) -> None:
        while self._cache:
            over_rows = len(self._cache) > self._cache_capacity_rows
            over_bytes = (
                len(self._cache) * self.row_bytes > self.cache_bytes
            )
            if not over_rows and not over_bytes:
                break
            old_index, _old_row = self._cache.popitem(last=False)
            self._evictions += 1
            self._evict_row_pages(old_index)

    def _get_row(self, row_index: int, *, count_lookup: bool) -> Optional[PleRow]:
        self._ensure_open()
        if count_lookup:
            self._lookups += 1
        cached = self._cache.get(row_index)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(row_index)
            return cached
        self._misses += 1
        self._prefetch_row(row_index)
        row = self._read_row(row_index)
        if row is None:
            return None
        if self._cache_capacity_rows > 0 and self.cache_bytes > 0:
            self._cache[row_index] = row
            self._cache.move_to_end(row_index)
            self._enforce_cache_cap()
        return row

    def lookup(self, context_ids: Any) -> Optional[PleRow]:
        """Hash ``context_ids`` and return the matching PLE row, or None."""

        self._ensure_open()
        ids = _coerce_context_ids(context_ids)
        if not ids or self.row_count <= 0:
            return None
        row_index = ngram_hash(ids) % self.row_count
        return self._get_row(row_index, count_lookup=True)

    def suggest(
        self,
        context_ids: Any,
        count: int = 3,
        min_confidence: float = 0.0,
    ) -> List[Tuple[int, float]]:
        """Return up to ``count`` deterministic high-confidence token hints."""

        self._ensure_open()
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an integer")
        if count <= 0:
            return []
        ids = _coerce_context_ids(context_ids)
        if not ids or self.row_count <= 0:
            return []
        if self.mode != "synthetic_header":
            self._suggest_calls += 1
            return []
        self._suggest_calls += 1
        threshold = float(min_confidence)
        base = ngram_hash(ids) % self.row_count
        probes = min(self.row_count, max(count * 2, count + 2, 4))
        candidates: Dict[int, float] = {}
        for offset in range(probes):
            row_index = (base + offset) % self.row_count
            row = self._get_row(row_index, count_lookup=False)
            if row is None:
                continue
            confidence = float(row.confidence)
            if not math.isfinite(confidence) or confidence < threshold:
                continue
            token = int(row.token_hint)
            previous = candidates.get(token)
            if previous is None or confidence > previous:
                candidates[token] = confidence
        ordered = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
        return [(int(token), float(conf)) for token, conf in ordered[:count]]

    def evict_all(self) -> None:
        """Drop the hot LRU cache and release page residency via DONTNEED."""

        self._ensure_open()
        indices = list(self._cache.keys())
        self._cache.clear()
        for row_index in indices:
            self._evictions += 1
            self._evict_row_pages(row_index)
        self._evict_calls += 1
        self._advise("MADV_DONTNEED", 0, self.file_size)

    def stats(self) -> Dict[str, Any]:
        cached = len(self._cache)
        lookups = self._hits + self._misses
        return {
            "path": self.path,
            "mode": self.mode,
            "rows": int(self.row_count),
            "row_count": int(self.row_count),
            "row_bytes": int(self.row_bytes),
            "row_stride": int(self.row_stride),
            "payload_bytes": int(self.payload_bytes),
            "header_bytes": int(self.header_bytes),
            "row_elements": self.row_elements,
            "quant_type": self.quant_type,
            "tensor_name": self.tensor_name,
            "tensor_n_bytes": self.tensor_n_bytes,
            "tensor_offset": self.tensor_offset,
            "tensor_abs_offset": self.tensor_abs_offset,
            "data_offset": int(self.data_offset),
            "gguf_alignment": self.gguf_alignment,
            "file_bytes": int(self.file_size),
            "file_size": int(self.file_size),
            "page_size": int(self.page_size),
            "hot_rows": int(self.hot_rows),
            "cache_bytes_cap": int(self.cache_bytes),
            "cache_bytes_limit": int(self.cache_bytes),
            "cache_capacity_rows": int(self._cache_capacity_rows),
            "cache_rows": int(cached),
            "cached_rows": int(cached),
            "cache_entries": int(cached),
            "cache_bytes_used": int(cached * self.row_bytes),
            "cache_bytes": int(cached * self.row_bytes),
            "hits": int(self._hits),
            "misses": int(self._misses),
            "lookups": int(lookups),
            "hit_rate": float(self._hits / lookups) if lookups else 0.0,
            "evictions": int(self._evictions),
            "evict_calls": int(self._evict_calls),
            "evict_success": int(self._evict_success),
            "prefetch_calls": int(self._prefetch_calls),
            "prefetch_success": int(self._prefetch_success),
            "invalid_rows": int(self._invalid_rows),
            "suggest_calls": int(self._suggest_calls),
            "advise_ops": int(self._advise_ops),
            "madvise_backend": self._advise_backend,
            "madvise_available": bool(self._advise_backend != "none"),
            "closed": bool(self._closed),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        mm = self._mm
        self._mm = None
        if mm is not None:
            with contextlib.suppress(BufferError, ValueError):
                mm.close()
        fh = self._fh
        self._fh = None
        if fh is not None:
            with contextlib.suppress(OSError, ValueError):
                fh.close()

    def _close_unchecked(self) -> None:
        self._closed = False
        self.close()

    def __enter__(self) -> "PleMmapStreamer":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def __del__(self):  # pragma: no cover - defensive finalizer
        try:
            self.close()
        except Exception:
            pass


def build_synthetic_ple_table(
    path: os.PathLike | str,
    rows: int = 256,
    row_bytes: int = PLE_DEFAULT_ROW_BYTES,
    vocab_size: int = 256,
    seed: int = 0,
) -> Dict[str, Any]:
    """Write a deterministic synthetic PLE table and return its metadata."""

    import numpy as np  # lazy optional-ish import (NumPy is the core extra)

    started = time.perf_counter()
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError("rows must be an integer")
    if rows <= 0:
        raise ValueError("rows must be positive")
    if isinstance(row_bytes, bool) or not isinstance(row_bytes, int):
        raise TypeError("row_bytes must be an integer")
    if row_bytes < PLE_HEADER_BYTES:
        raise ValueError(
            f"row_bytes must be at least {PLE_HEADER_BYTES}, got {row_bytes}"
        )
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("vocab_size must be an integer")
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    payload_bytes = row_bytes - PLE_HEADER_BYTES
    rng = np.random.default_rng(int(seed))
    target = Path(os.fspath(path))
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        for _row in range(rows):
            token_hint = int(rng.integers(0, vocab_size))
            confidence = float(round(float(rng.uniform(0.0, 1.0)), 6))
            flags = int(rng.integers(0, 4))
            header = PLE_HEADER_STRUCT.pack(
                PLE_ROW_MAGIC, token_hint, confidence, flags
            )
            payload = rng.integers(
                0, 256, size=payload_bytes, dtype=np.uint8
            ).tobytes()
            handle.write(header)
            handle.write(payload)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "path": str(target),
        "rows": int(rows),
        "row_count": int(rows),
        "row_bytes": int(row_bytes),
        "header_bytes": PLE_HEADER_BYTES,
        "payload_bytes": int(payload_bytes),
        "vocab_size": int(vocab_size),
        "file_bytes": int(rows * row_bytes),
        "file_size": int(rows * row_bytes),
        "page_size": int(_page_size()),
        "magic": int(PLE_ROW_MAGIC),
        "seed": int(seed),
        "build_ms": round(elapsed_ms, 3),
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PLE mmap streamer smoke test and synthetic table builder."
    )
    parser.add_argument("--dry-run", action="store_true", help="build and stream a synthetic table")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--input", dest="input_path", default=None, help="inspect an existing PLE table")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--row-bytes", type=int, default=PLE_DEFAULT_ROW_BYTES)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--cache-bytes", type=int, default=1 << 20)
    parser.add_argument("--hot-rows", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    started = time.perf_counter()
    if args.input_path and not args.dry_run:
        try:
            with PleMmapStreamer(
                args.input_path,
                row_bytes=args.row_bytes,
                cache_bytes=args.cache_bytes,
                hot_rows=args.hot_rows,
            ) as streamer:
                rows = []
                for context in ([1, 2, 3], [4, 5, 6], [7, 8, 9]):
                    row = streamer.lookup(context)
                    rows.append(
                        None
                        if row is None
                        else {
                            "token_hint": row.token_hint,
                            "confidence": row.confidence,
                            "row_index": row.row_index,
                            "payload_bytes": len(row.payload),
                        }
                    )
                suggestions = streamer.suggest([1, 2, 3], count=3)
                stats = streamer.stats()
        except (OSError, ValueError) as exc:
            if args.json:
                print(json.dumps({"valid": False, "error": str(exc)}))
            else:
                print(f"error: {exc}", file=sys.stderr)
            return 2
        payload = {
            "mode": "inspect",
            "dry_run": False,
            "valid": True,
            "path": args.input_path,
            "lookups": rows,
            "suggestions": suggestions,
            "stats": stats,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if not args.dry_run and not args.input_path:
        if args.json:
            print(json.dumps({"valid": False, "error": "--dry-run or --input is required"}))
        else:
            print("error: --dry-run or --input is required", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="qwen4_ple_") as tmpdir:
        path = Path(tmpdir) / "synthetic_ple.bin"
        meta = build_synthetic_ple_table(
            path,
            rows=args.rows,
            row_bytes=args.row_bytes,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
        with PleMmapStreamer(
            path,
            row_bytes=args.row_bytes,
            cache_bytes=args.cache_bytes,
            hot_rows=args.hot_rows,
        ) as streamer:
            contexts = ([1, 2, 3], [4, 5, 6], [7, 8, 9])
            rows = []
            for context in contexts:
                row = streamer.lookup(context)
                rows.append(
                    None
                    if row is None
                    else {
                        "token_hint": row.token_hint,
                        "confidence": round(row.confidence, 6),
                        "row_index": row.row_index,
                        "payload_bytes": len(row.payload),
                        "zero_copy": isinstance(row.payload, memoryview),
                    }
                )
            suggestions = streamer.suggest([1, 2, 3], count=3)
            repeat = streamer.lookup([1, 2, 3])
            repeat_same = (
                repeat is not None and rows[0] is not None
                and repeat.row_index == rows[0]["row_index"]
            )
            streamer.evict_all()
            stats = streamer.stats()
        valid = bool(
            all(row is not None for row in rows)
            and all(row["payload_bytes"] == args.row_bytes - PLE_HEADER_BYTES for row in rows)
            and repeat_same
        )
    payload = {
        "mode": "dry-run",
        "dry_run": True,
        "valid": valid,
        "table": meta,
        "lookups": rows,
        "repeat_same_row": repeat_same,
        "suggestions": suggestions,
        "stats": stats,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"PLE dry-run: valid={valid} rows={meta['rows']} row_bytes={meta['row_bytes']} "
            f"file_bytes={meta['file_bytes']} hits={stats['hits']} "
            f"evictions={stats['evictions']} elapsed_ms={payload['elapsed_ms']}"
        )
    return 0 if valid else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
