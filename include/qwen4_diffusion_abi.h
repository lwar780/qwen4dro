/*
 * qwen4_diffusion_abi.h
 *
 * Zero-dependency C99 ABI contract for Qwen4 hybrid-diffusion artifacts.
 * All multi-byte fields use the host endianness of the on-disk GGUF/mobile
 * containers (little-endian in practice); structs use natural alignment and
 * are never packed.
 */
#ifndef QWEN4_DIFFUSION_ABI_H
#define QWEN4_DIFFUSION_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Constants                                                                 */
/* ------------------------------------------------------------------------- */
#define QWEN4_ABI_VERSION                    0x04000000u
#define QWEN4_ABI_MAGIC                      0x34574E51u

#define QWEN4_ABI_PAGE_ALIGNMENT             4096u
#define QWEN4_ABI_PAGE_SIZE                  4096u
#define QWEN4_ABI_UFS_ALIGNMENT              4096u
#define QWEN4_ABI_CACHELINE_BYTES            64u
#define QWEN4_ABI_CACHELINE_SIZE             64u

#define QWEN4_ABI_VTCM_BYTES                 (8u * 1024u * 1024u)
#define QWEN4_ABI_VTCM_MAX_TILE_BYTES        (8u * 1024u * 1024u)

#define QWEN4_ABI_BLOCK_TOKENS               16u
#define QWEN4_ABI_BLOCK_SIZE                 16u
#define QWEN4_ABI_MTP_DRAFT_TOKENS           3u
#define QWEN4_ABI_MTP_TOKENS                 3u

#define QWEN4_ABI_TOTAL_LAYERS               40u
#define QWEN4_ABI_DELTANET_LAYERS            30u
#define QWEN4_ABI_SPARSE_ATTN_LAYERS         10u
#define QWEN4_ABI_ROUTED_EXPERTS             256u
#define QWEN4_ABI_TOP_K                      8u

#define QWEN4_ABI_IQ3_XXS_BLOCK_BYTES        98u
#define QWEN4_ABI_IQ3_XXS_BLOCK_WEIGHTS      256u
#define QWEN4_ABI_Q8_0_BLOCK_BYTES           34u
#define QWEN4_ABI_Q8_0_BLOCK_WEIGHTS         32u
#define QWEN4_ABI_Q4_0_BLOCK_BYTES           18u
#define QWEN4_ABI_Q4_0_BLOCK_WEIGHTS         32u
#define QWEN4_ABI_IQ4_XS_BLOCK_BYTES         136u
#define QWEN4_ABI_IQ4_XS_BLOCK_WEIGHTS       256u
#define QWEN4_ABI_IQ2_S_BLOCK_BYTES          82u
#define QWEN4_ABI_IQ2_S_BLOCK_WEIGHTS        256u

/* Struct size constants used by runtime validation and external probes. */
#define QWEN4_ABI_TENSOR_DESC_SIZE           64u
#define QWEN4_ABI_LAYER_DESC_SIZE            128u
#define QWEN4_ABI_VTCM_TILE_SIZE             64u
#define QWEN4_ABI_UFS_EXTENT_SIZE            64u
#define QWEN4_ABI_BLOCK_PLAN_SIZE            64u
#define QWEN4_ABI_MOBILE_MANIFEST_SIZE       128u

/* Short aliases matching the Python constants. */
#define QWEN4_TOTAL_LAYERS                   QWEN4_ABI_TOTAL_LAYERS
#define QWEN4_DELTANET_LAYERS                QWEN4_ABI_DELTANET_LAYERS
#define QWEN4_SPARSE_ATTN_LAYERS             QWEN4_ABI_SPARSE_ATTN_LAYERS
#define QWEN4_BLOCK_SIZE                     QWEN4_ABI_BLOCK_TOKENS
#define QWEN4_ROUTED_EXPERTS                 QWEN4_ABI_ROUTED_EXPERTS
#define QWEN4_TOP_K                          QWEN4_ABI_TOP_K
#define QWEN4_MTP_DRAFT_TOKENS               QWEN4_ABI_MTP_DRAFT_TOKENS
#define QWEN4_PLE_PAGE_BYTES                 QWEN4_ABI_PAGE_ALIGNMENT
#define QWEN4_IQ3_XXS_BLOCK_BYTES            QWEN4_ABI_IQ3_XXS_BLOCK_BYTES
#define QWEN4_IQ3_XXS_BLOCK_WEIGHTS          QWEN4_ABI_IQ3_XXS_BLOCK_WEIGHTS
#define QWEN4_Q8_0_BLOCK_BYTES               QWEN4_ABI_Q8_0_BLOCK_BYTES
#define QWEN4_Q8_0_BLOCK_WEIGHTS             QWEN4_ABI_Q8_0_BLOCK_WEIGHTS
#define QWEN4_Q4_0_BLOCK_BYTES               QWEN4_ABI_Q4_0_BLOCK_BYTES
#define QWEN4_Q4_0_BLOCK_WEIGHTS             QWEN4_ABI_Q4_0_BLOCK_WEIGHTS
#define QWEN4_IQ4_XS_BLOCK_BYTES             QWEN4_ABI_IQ4_XS_BLOCK_BYTES
#define QWEN4_IQ4_XS_BLOCK_WEIGHTS           QWEN4_ABI_IQ4_XS_BLOCK_WEIGHTS
#define QWEN4_IQ2_S_BLOCK_BYTES              QWEN4_ABI_IQ2_S_BLOCK_BYTES
#define QWEN4_IQ2_S_BLOCK_WEIGHTS            QWEN4_ABI_IQ2_S_BLOCK_WEIGHTS

/* ------------------------------------------------------------------------- */
/* 64-byte alignment helpers                                                 */
/* ------------------------------------------------------------------------- */
#if defined(_MSC_VER)
#  define QWEN4_ALIGN64_BEGIN               __declspec(align(64))
#  define QWEN4_ALIGN64_END
#  define QWEN4_ALIGN64_ATTR                __declspec(align(64))
#  define QWEN4_ALIGN64(x)                  __declspec(align(64)) x
#  define QWEN4_ALIGNOF64                   64u
#elif defined(__GNUC__) || defined(__clang__)
#  define QWEN4_ALIGN64_BEGIN
#  define QWEN4_ALIGN64_END                 __attribute__((aligned(64)))
#  define QWEN4_ALIGN64_ATTR                __attribute__((aligned(64)))
#  define QWEN4_ALIGN64(x)                  x __attribute__((aligned(64)))
#  define QWEN4_ALIGNOF64                   64u
#else
#  define QWEN4_ALIGN64_BEGIN
#  define QWEN4_ALIGN64_END
#  define QWEN4_ALIGN64_ATTR
#  define QWEN4_ALIGN64(x)                  x
#  define QWEN4_ALIGNOF64                   64u
#endif

/* ------------------------------------------------------------------------- */
/* C99 static assertion (typedef char, never _Static_assert)                 */
/* ------------------------------------------------------------------------- */
#define QWEN4_PP_CONCAT_INNER(a, b)         a##b
#define QWEN4_PP_CONCAT(a, b)               QWEN4_PP_CONCAT_INNER(a, b)
#define QWEN4_STATIC_ASSERT(cond, name) \
    typedef char QWEN4_PP_CONCAT(qwen4_static_assert_, name)[(cond) ? 1 : -1]
#define QWEN4_ABI_STATIC_ASSERT(cond, name) QWEN4_STATIC_ASSERT(cond, name)

/* ------------------------------------------------------------------------- */
/* Structs                                                                   */
/* ------------------------------------------------------------------------- */
typedef struct qwen4_tensor_desc_t {
    uint64_t offset_bytes;      /* @0  */
    uint64_t n_bytes;           /* @8  */
    uint32_t rows;              /* @16 */
    uint32_t cols;              /* @20 */
    uint32_t qtype;             /* @24 */
    uint32_t flags;             /* @28 */
    uint64_t reserved[3];       /* @32..@55 */
    uint32_t crc32c;            /* @56 */
    uint32_t pad;               /* @60 */
} qwen4_tensor_desc_t;

typedef struct qwen4_layer_desc_t {
    uint32_t layer_idx;         /* @0   */
    uint32_t kind;              /* @4   */
    uint32_t block_size;        /* @8   */
    uint32_t n_experts;         /* @12  */
    uint32_t top_k;             /* @16  */
    uint32_t active_expert_bytes; /* @20 */
    uint64_t router_tensor;     /* @24  */
    uint64_t shared_gate;       /* @32  */
    uint64_t shared_up;         /* @40  */
    uint64_t shared_down;       /* @48  */
    uint64_t expert_gate;       /* @56  */
    uint64_t expert_up;         /* @64  */
    uint64_t expert_down;       /* @72  */
    uint64_t kv_cache_bytes;    /* @80  */
    uint64_t state_bytes;       /* @88  */
    uint64_t lora_offset;       /* @96  */
    uint64_t lora_bytes;        /* @104 */
    uint64_t reserved[2];       /* @112..@127 */
} qwen4_layer_desc_t;

typedef struct qwen4_vtcm_tile_t {
    uint64_t expert_id;         /* @0  */
    uint64_t src_offset;        /* @8  */
    uint32_t src_bytes;         /* @16 */
    uint32_t dst_offset;        /* @20 */
    uint32_t tile_rows;         /* @24 */
    uint32_t tile_cols;         /* @28 */
    uint32_t qtype;             /* @32 */
    uint32_t flags;             /* @36 */
    uint64_t lora_offset;       /* @40 */
    uint32_t reserved[4];       /* @48..@63 */
} qwen4_vtcm_tile_t;

typedef struct qwen4_ufs_extent_t {
    uint64_t file_offset;       /* @0  */
    uint64_t length_bytes;      /* @8  */
    uint64_t memory_offset;     /* @16 */
    uint32_t token_row;         /* @24 */
    uint32_t flags;             /* @28 */
    uint64_t ngram_hash;        /* @32 */
    uint64_t reserved[3];       /* @40..@63 */
} qwen4_ufs_extent_t;

typedef struct qwen4_block_plan_t {
    uint32_t magic;             /* @0  */
    uint32_t abi_version;       /* @4  */
    uint32_t block_tokens;      /* @8  */
    uint32_t mtp_seed_tokens;   /* @12 */
    uint32_t denoise_passes;    /* @16 */
    uint32_t mask_token_id;     /* @20 */
    float confidence_threshold; /* @24 */
    float anneal_floor;         /* @28 */
    uint64_t prefix_len;        /* @32 */
    uint64_t ple_extent_offset; /* @40 */
    uint64_t tensor_table_offset; /* @48 */
    uint64_t checksum;          /* @56 */
} qwen4_block_plan_t;

typedef struct qwen4_mobile_manifest_t {
    uint32_t magic;             /* @0  */
    uint32_t abi_version;       /* @4  */
    uint32_t total_layers;      /* @8  */
    uint32_t deltanet_layers;   /* @12 */
    uint32_t sparse_attn_layers; /* @16 */
    uint32_t routed_experts;    /* @20 */
    uint32_t top_k;             /* @24 */
    uint32_t quantized_lora_bytes; /* @28 */
    uint64_t base_gguf_bytes;   /* @32 */
    uint64_t ple_table_bytes;   /* @40 */
    uint64_t iq4_xs_tensor_count; /* @48 */
    uint64_t iq2_s_tensor_count; /* @56 */
    uint64_t vtcm_max_tile_bytes; /* @64 */
    uint64_t ufs_alignment;     /* @72 */
    uint32_t flags;             /* @80 */
    uint32_t crc32c;            /* @84 */
    uint64_t reserved[5];       /* @88..@127 */
} qwen4_mobile_manifest_t;

/* ------------------------------------------------------------------------- */
/* Compile-time layout checks                                                */
/* ------------------------------------------------------------------------- */
QWEN4_STATIC_ASSERT(sizeof(qwen4_tensor_desc_t) == 64, tensor_desc_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, offset_bytes) == 0, tensor_offset_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, n_bytes) == 8, tensor_n_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, rows) == 16, tensor_rows);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, cols) == 20, tensor_cols);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, qtype) == 24, tensor_qtype);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, flags) == 28, tensor_flags);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, reserved) == 32, tensor_reserved);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, crc32c) == 56, tensor_crc32c);
QWEN4_STATIC_ASSERT(offsetof(qwen4_tensor_desc_t, pad) == 60, tensor_pad);

QWEN4_STATIC_ASSERT(sizeof(qwen4_layer_desc_t) == 128, layer_desc_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, layer_idx) == 0, layer_idx);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, kind) == 4, layer_kind);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, block_size) == 8, layer_block_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, n_experts) == 12, layer_n_experts);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, top_k) == 16, layer_top_k);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, active_expert_bytes) == 20, layer_active_expert_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, router_tensor) == 24, layer_router_tensor);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, shared_gate) == 32, layer_shared_gate);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, shared_up) == 40, layer_shared_up);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, shared_down) == 48, layer_shared_down);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, expert_gate) == 56, layer_expert_gate);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, expert_up) == 64, layer_expert_up);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, expert_down) == 72, layer_expert_down);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, kv_cache_bytes) == 80, layer_kv_cache_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, state_bytes) == 88, layer_state_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, lora_offset) == 96, layer_lora_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, lora_bytes) == 104, layer_lora_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_layer_desc_t, reserved) == 112, layer_reserved);

QWEN4_STATIC_ASSERT(sizeof(qwen4_vtcm_tile_t) == 64, vtcm_tile_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, expert_id) == 0, vtcm_expert_id);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, src_offset) == 8, vtcm_src_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, src_bytes) == 16, vtcm_src_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, dst_offset) == 20, vtcm_dst_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, tile_rows) == 24, vtcm_tile_rows);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, tile_cols) == 28, vtcm_tile_cols);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, qtype) == 32, vtcm_qtype);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, flags) == 36, vtcm_flags);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, lora_offset) == 40, vtcm_lora_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_vtcm_tile_t, reserved) == 48, vtcm_reserved);

QWEN4_STATIC_ASSERT(sizeof(qwen4_ufs_extent_t) == 64, ufs_extent_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, file_offset) == 0, ufs_file_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, length_bytes) == 8, ufs_length_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, memory_offset) == 16, ufs_memory_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, token_row) == 24, ufs_token_row);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, flags) == 28, ufs_flags);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, ngram_hash) == 32, ufs_ngram_hash);
QWEN4_STATIC_ASSERT(offsetof(qwen4_ufs_extent_t, reserved) == 40, ufs_reserved);

QWEN4_STATIC_ASSERT(sizeof(qwen4_block_plan_t) == 64, block_plan_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, magic) == 0, plan_magic);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, abi_version) == 4, plan_abi_version);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, block_tokens) == 8, plan_block_tokens);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, mtp_seed_tokens) == 12, plan_mtp_seed_tokens);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, denoise_passes) == 16, plan_denoise_passes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, mask_token_id) == 20, plan_mask_token_id);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, confidence_threshold) == 24, plan_confidence_threshold);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, anneal_floor) == 28, plan_anneal_floor);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, prefix_len) == 32, plan_prefix_len);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, ple_extent_offset) == 40, plan_ple_extent_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, tensor_table_offset) == 48, plan_tensor_table_offset);
QWEN4_STATIC_ASSERT(offsetof(qwen4_block_plan_t, checksum) == 56, plan_checksum);

QWEN4_STATIC_ASSERT(sizeof(qwen4_mobile_manifest_t) == 128, mobile_manifest_size);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, magic) == 0, manifest_magic);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, abi_version) == 4, manifest_abi_version);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, total_layers) == 8, manifest_total_layers);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, deltanet_layers) == 12, manifest_deltanet_layers);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, sparse_attn_layers) == 16, manifest_sparse_attn_layers);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, routed_experts) == 20, manifest_routed_experts);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, top_k) == 24, manifest_top_k);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, quantized_lora_bytes) == 28, manifest_quantized_lora_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, base_gguf_bytes) == 32, manifest_base_gguf_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, ple_table_bytes) == 40, manifest_ple_table_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, iq4_xs_tensor_count) == 48, manifest_iq4_xs_tensor_count);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, iq2_s_tensor_count) == 56, manifest_iq2_s_tensor_count);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, vtcm_max_tile_bytes) == 64, manifest_vtcm_max_tile_bytes);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, ufs_alignment) == 72, manifest_ufs_alignment);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, flags) == 80, manifest_flags);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, crc32c) == 84, manifest_crc32c);
QWEN4_STATIC_ASSERT(offsetof(qwen4_mobile_manifest_t, reserved) == 88, manifest_reserved);

/* ------------------------------------------------------------------------- */
/* Runtime validation helpers                                                */
/* ------------------------------------------------------------------------- */

static inline int qwen4_abi_vtcm_tile_valid(const qwen4_vtcm_tile_t *tile,
                                            uint32_t vtcm_bytes) {
    uint64_t dst_begin;
    uint64_t dst_end;
    if (tile == NULL) {
        return 0;
    }
    if (vtcm_bytes == 0u) {
        return 0;
    }
    if (tile->tile_rows == 0u || tile->tile_cols == 0u) {
        return 0;
    }
    dst_begin = (uint64_t)tile->dst_offset;
    dst_end = dst_begin + (uint64_t)tile->src_bytes;
    if (dst_begin > (uint64_t)vtcm_bytes) {
        return 0;
    }
    if (dst_end < dst_begin) {
        return 0; /* overflow */
    }
    if (dst_end > (uint64_t)vtcm_bytes) {
        return 0;
    }
    return 1;
}

static inline int qwen4_abi_ufs_extent_valid(const qwen4_ufs_extent_t *extent,
                                             uint64_t file_size) {
    uint64_t file_end;
    if (extent == NULL) {
        return 0;
    }
    if ((extent->file_offset % (uint64_t)QWEN4_ABI_UFS_ALIGNMENT) != 0u) {
        return 0;
    }
    if (extent->file_offset > file_size) {
        return 0;
    }
    if (extent->length_bytes > file_size - extent->file_offset) {
        return 0;
    }
    file_end = extent->file_offset + extent->length_bytes;
    if (file_end < extent->file_offset) {
        return 0; /* overflow */
    }
    if ((extent->length_bytes % (uint64_t)QWEN4_ABI_UFS_ALIGNMENT) != 0u) {
        return 0;
    }
    return 1;
}

static inline int qwen4_abi_block_plan_valid(const qwen4_block_plan_t *plan) {
    if (plan == NULL) {
        return 0;
    }
    if (plan->magic != QWEN4_ABI_MAGIC) {
        return 0;
    }
    if (plan->abi_version != QWEN4_ABI_VERSION) {
        return 0;
    }
    if (plan->block_tokens != QWEN4_ABI_BLOCK_TOKENS) {
        return 0;
    }
    if (plan->mtp_seed_tokens > QWEN4_ABI_MTP_DRAFT_TOKENS) {
        return 0;
    }
    if (plan->denoise_passes == 0u) {
        return 0;
    }
    if (!(plan->confidence_threshold >= 0.0f &&
          plan->confidence_threshold <= 1.0f)) {
        return 0;
    }
    if (!(plan->anneal_floor >= 0.0f &&
          plan->anneal_floor <= plan->confidence_threshold)) {
        return 0;
    }
    return 1;
}

static inline int qwen4_abi_mobile_manifest_valid(
    const qwen4_mobile_manifest_t *manifest) {
    if (manifest == NULL) {
        return 0;
    }
    if (manifest->magic != QWEN4_ABI_MAGIC ||
        manifest->abi_version != QWEN4_ABI_VERSION) {
        return 0;
    }
    if (manifest->total_layers != QWEN4_ABI_TOTAL_LAYERS ||
        manifest->deltanet_layers != QWEN4_ABI_DELTANET_LAYERS ||
        manifest->sparse_attn_layers != QWEN4_ABI_SPARSE_ATTN_LAYERS) {
        return 0;
    }
    if (manifest->routed_experts != QWEN4_ABI_ROUTED_EXPERTS ||
        manifest->top_k != QWEN4_ABI_TOP_K) {
        return 0;
    }
    if (manifest->ufs_alignment != QWEN4_ABI_UFS_ALIGNMENT) {
        return 0;
    }
    if (manifest->vtcm_max_tile_bytes > (uint64_t)QWEN4_ABI_VTCM_BYTES) {
        return 0;
    }
    if ((manifest->vtcm_max_tile_bytes % (uint64_t)QWEN4_ABI_CACHELINE_BYTES) != 0u) {
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Runtime layout/bounds check                                               */
/* ------------------------------------------------------------------------- */
static inline int qwen4_abi_runtime_check(void) {
    qwen4_vtcm_tile_t tile;
    qwen4_vtcm_tile_t bad_tile;
    qwen4_ufs_extent_t extent;
    qwen4_ufs_extent_t bad_extent;
    qwen4_block_plan_t plan;
    qwen4_mobile_manifest_t manifest;

    /* Sizes */
    if (sizeof(qwen4_tensor_desc_t) != QWEN4_ABI_TENSOR_DESC_SIZE) return 1;
    if (sizeof(qwen4_layer_desc_t) != QWEN4_ABI_LAYER_DESC_SIZE) return 2;
    if (sizeof(qwen4_vtcm_tile_t) != QWEN4_ABI_VTCM_TILE_SIZE) return 3;
    if (sizeof(qwen4_ufs_extent_t) != QWEN4_ABI_UFS_EXTENT_SIZE) return 4;
    if (sizeof(qwen4_block_plan_t) != QWEN4_ABI_BLOCK_PLAN_SIZE) return 5;
    if (sizeof(qwen4_mobile_manifest_t) != QWEN4_ABI_MOBILE_MANIFEST_SIZE) return 6;

    /* Offsets */
    if (offsetof(qwen4_tensor_desc_t, crc32c) != 56u) return 7;
    if (offsetof(qwen4_tensor_desc_t, pad) != 60u) return 8;
    if (offsetof(qwen4_layer_desc_t, lora_bytes) != 104u) return 9;
    if (offsetof(qwen4_layer_desc_t, reserved) != 112u) return 10;
    if (offsetof(qwen4_vtcm_tile_t, reserved) != 48u) return 11;
    if (offsetof(qwen4_ufs_extent_t, ngram_hash) != 32u) return 12;
    if (offsetof(qwen4_block_plan_t, checksum) != 56u) return 13;
    if (offsetof(qwen4_mobile_manifest_t, reserved) != 88u) return 14;

    /* Constants and alignment relationships */
    if (QWEN4_ABI_VERSION != 0x04000000u) return 15;
    if (QWEN4_ABI_MAGIC != 0x34574E51u) return 16;
    if (QWEN4_ABI_PAGE_ALIGNMENT != 4096u) return 17;
    if (QWEN4_ABI_UFS_ALIGNMENT != 4096u) return 18;
    if (QWEN4_ABI_CACHELINE_BYTES != 64u) return 19;
    if ((QWEN4_ABI_PAGE_ALIGNMENT % QWEN4_ABI_CACHELINE_BYTES) != 0u) return 20;
    if ((QWEN4_ABI_UFS_ALIGNMENT % QWEN4_ABI_PAGE_ALIGNMENT) != 0u) return 21;
    if ((QWEN4_ABI_VTCM_BYTES % QWEN4_ABI_CACHELINE_BYTES) != 0u) return 22;
    if (QWEN4_ABI_VTCM_MAX_TILE_BYTES > QWEN4_ABI_VTCM_BYTES) return 23;
    if (QWEN4_ABI_VTCM_BYTES != (8u * 1024u * 1024u)) return 24;
    if (QWEN4_ABI_BLOCK_TOKENS != 16u) return 25;
    if (QWEN4_ABI_MTP_DRAFT_TOKENS != 3u) return 26;
    if (QWEN4_ABI_TOTAL_LAYERS != 40u) return 27;
    if (QWEN4_ABI_DELTANET_LAYERS != 30u) return 28;
    if (QWEN4_ABI_SPARSE_ATTN_LAYERS != 10u) return 29;
    if (QWEN4_ABI_ROUTED_EXPERTS != 256u) return 30;
    if (QWEN4_ABI_TOP_K != 8u) return 31;
    if (QWEN4_ABI_DELTANET_LAYERS + QWEN4_ABI_SPARSE_ATTN_LAYERS != QWEN4_ABI_TOTAL_LAYERS) return 32;
    if (QWEN4_ABI_TOP_K > QWEN4_ABI_ROUTED_EXPERTS) return 33;
    if (QWEN4_ABI_IQ3_XXS_BLOCK_BYTES != 98u) return 34;
    if (QWEN4_ABI_IQ3_XXS_BLOCK_WEIGHTS != 256u) return 35;
    if (QWEN4_ABI_Q8_0_BLOCK_BYTES != 34u) return 36;
    if (QWEN4_ABI_Q8_0_BLOCK_WEIGHTS != 32u) return 37;
    if (QWEN4_ABI_Q4_0_BLOCK_BYTES != 18u) return 38;
    if (QWEN4_ABI_Q4_0_BLOCK_WEIGHTS != 32u) return 39;
    if (QWEN4_ABI_IQ4_XS_BLOCK_BYTES != 136u) return 40;
    if (QWEN4_ABI_IQ4_XS_BLOCK_WEIGHTS != 256u) return 41;
    if (QWEN4_ABI_IQ2_S_BLOCK_BYTES != 82u) return 42;
    if (QWEN4_ABI_IQ2_S_BLOCK_WEIGHTS != 256u) return 43;

    /* VTCM tile bounds check (valid sample passes, overflowing sample fails) */
    tile.expert_id = 0u;
    tile.src_offset = 0u;
    tile.src_bytes = QWEN4_ABI_IQ3_XXS_BLOCK_BYTES;
    tile.dst_offset = 0u;
    tile.tile_rows = 1u;
    tile.tile_cols = QWEN4_ABI_IQ3_XXS_BLOCK_WEIGHTS;
    tile.qtype = QWEN4_ABI_IQ3_XXS_BLOCK_BYTES;
    tile.flags = 0u;
    tile.lora_offset = 0u;
    tile.reserved[0] = 0u;
    tile.reserved[1] = 0u;
    tile.reserved[2] = 0u;
    tile.reserved[3] = 0u;
    if (!qwen4_abi_vtcm_tile_valid(&tile, QWEN4_ABI_VTCM_BYTES)) return 44;

    bad_tile = tile;
    bad_tile.dst_offset = QWEN4_ABI_VTCM_BYTES;
    bad_tile.src_bytes = 1u;
    if (qwen4_abi_vtcm_tile_valid(&bad_tile, QWEN4_ABI_VTCM_BYTES)) return 45;

    /* UFS extent alignment/bounds check */
    extent.file_offset = 0u;
    extent.length_bytes = QWEN4_ABI_UFS_ALIGNMENT;
    extent.memory_offset = 0u;
    extent.token_row = 0u;
    extent.flags = 0u;
    extent.ngram_hash = 0u;
    extent.reserved[0] = 0u;
    extent.reserved[1] = 0u;
    extent.reserved[2] = 0u;
    if (!qwen4_abi_ufs_extent_valid(&extent, 2u * (uint64_t)QWEN4_ABI_UFS_ALIGNMENT)) return 46;

    bad_extent = extent;
    bad_extent.file_offset = QWEN4_ABI_UFS_ALIGNMENT;
    bad_extent.length_bytes = QWEN4_ABI_UFS_ALIGNMENT;
    if (qwen4_abi_ufs_extent_valid(&bad_extent, (uint64_t)QWEN4_ABI_UFS_ALIGNMENT)) return 47;

    /* Block plan / mobile manifest validation */
    plan.magic = QWEN4_ABI_MAGIC;
    plan.abi_version = QWEN4_ABI_VERSION;
    plan.block_tokens = QWEN4_ABI_BLOCK_TOKENS;
    plan.mtp_seed_tokens = QWEN4_ABI_MTP_DRAFT_TOKENS;
    plan.denoise_passes = 2u;
    plan.mask_token_id = 0u;
    plan.confidence_threshold = 0.85f;
    plan.anneal_floor = 0.55f;
    plan.prefix_len = 0u;
    plan.ple_extent_offset = 0u;
    plan.tensor_table_offset = 0u;
    plan.checksum = 0u;
    if (!qwen4_abi_block_plan_valid(&plan)) return 48;

    manifest.magic = QWEN4_ABI_MAGIC;
    manifest.abi_version = QWEN4_ABI_VERSION;
    manifest.total_layers = QWEN4_ABI_TOTAL_LAYERS;
    manifest.deltanet_layers = QWEN4_ABI_DELTANET_LAYERS;
    manifest.sparse_attn_layers = QWEN4_ABI_SPARSE_ATTN_LAYERS;
    manifest.routed_experts = QWEN4_ABI_ROUTED_EXPERTS;
    manifest.top_k = QWEN4_ABI_TOP_K;
    manifest.quantized_lora_bytes = 0u;
    manifest.base_gguf_bytes = 0u;
    manifest.ple_table_bytes = 21760000000ull;
    manifest.iq4_xs_tensor_count = 0u;
    manifest.iq2_s_tensor_count = 0u;
    manifest.vtcm_max_tile_bytes = QWEN4_ABI_VTCM_MAX_TILE_BYTES;
    manifest.ufs_alignment = QWEN4_ABI_UFS_ALIGNMENT;
    manifest.flags = 0u;
    manifest.crc32c = 0u;
    manifest.reserved[0] = 0u;
    manifest.reserved[1] = 0u;
    manifest.reserved[2] = 0u;
    manifest.reserved[3] = 0u;
    manifest.reserved[4] = 0u;
    if (!qwen4_abi_mobile_manifest_valid(&manifest)) return 49;

    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_DIFFUSION_ABI_H */
