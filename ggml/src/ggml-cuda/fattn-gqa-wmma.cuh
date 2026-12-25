#pragma once

#include "common-context.cuh"

// Attention over several queries on the fp16 WMMA of RDNA3 for 4, 8 or 16 query heads per K/V head
// (GGML_CUDA_FATTN_GQA_WMMA, default off): head size 128, f32 Q, f16 K and V, a mask and no other bias, n_kv a multiple
// of 64. GGML_CUDA_FATTN_GQA_WMMA=<n>: taken from n queries (1 means 16).
// Returns false when the op is not that shape and the generic kernels must handle it.
bool ggml_cuda_flash_attn_ext_gqa_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Attention over few queries (decode and the verify batches of speculative decoding; GGML_CUDA_FATTN_GQA_SMALL, default
// off) for any number of query heads per K/V head, on the same tile loop: head size 128, f32 Q, f16 K and V, a mask and
// no other bias, n_kv a multiple of 64, one or several sequences with a K/V stream each. Every K/V row is read once per
// K/V head. =1: 1 to 16 queries; =2: prompt batches as well (query tiles of 256 / ratio queries). See FORK.md for
// GGML_CUDA_FATTN_GQA_SMALL_MAX_Q, _MIN_KV, _PROMPT_MIN_KV and _SPLITS.
// Returns false when the op is not that shape and the generic kernels must handle it.
bool ggml_cuda_flash_attn_ext_gqa_small(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Measurement only (GGML_CUDA_FATTN_REF=1): the attention op without fp16 rounding of Q, S or P, sums in double, for
// f32 Q, f16 K and V and a mask. The reference for comparing the logits of the kernels on the same K/V cache.
bool ggml_cuda_flash_attn_ext_ref(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
