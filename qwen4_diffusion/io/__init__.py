"""IO primitives for Qwen4: GGUF v3 containers and PLE mmap streaming."""

from .gguf_reader import (
    DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGML_QTYPE_INFO,
    GGML_TYPE_IDS,
    GGUFReader,
    GGUFWriter,
    TensorInfo,
    build_synthetic_qwen4_gguf,
    canonical_qtype,
    qtype_n_bytes,
)
from .ple_mmap import (
    PLE_DEFAULT_CACHE_BYTES,
    PLE_DEFAULT_HOT_ROWS,
    PLE_DEFAULT_ROW_BYTES,
    PLE_HEADER_BYTES,
    PLE_ROW_MAGIC,
    PleMmapStreamer,
    PleRow,
    build_synthetic_ple_table,
    ngram_hash,
)

__all__ = [
    "DEFAULT_ALIGNMENT",
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "GGML_QTYPE_INFO",
    "GGML_TYPE_IDS",
    "TensorInfo",
    "GGUFReader",
    "GGUFWriter",
    "build_synthetic_qwen4_gguf",
    "canonical_qtype",
    "qtype_n_bytes",
    "PLE_ROW_MAGIC",
    "PLE_HEADER_BYTES",
    "PLE_DEFAULT_ROW_BYTES",
    "PLE_DEFAULT_CACHE_BYTES",
    "PLE_DEFAULT_HOT_ROWS",
    "PleRow",
    "PleMmapStreamer",
    "build_synthetic_ple_table",
    "ngram_hash",
]
