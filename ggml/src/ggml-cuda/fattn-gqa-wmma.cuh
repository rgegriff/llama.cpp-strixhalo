#pragma once

#include "common-context.cuh"

// Attention over several queries on the fp16 WMMA of RDNA3 for 4, 8 or 16 query heads per K/V head
// (GGML_CUDA_FATTN_GQA_WMMA, default off): head size 128, f32 Q, f16 K and V, a mask and no other bias, n_kv a multiple
// of 64. GGML_CUDA_FATTN_GQA_WMMA=<n>: taken from n queries (1 means 16).
// Returns false when the op is not that shape and the generic kernels must handle it.
bool ggml_cuda_flash_attn_ext_gqa_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
