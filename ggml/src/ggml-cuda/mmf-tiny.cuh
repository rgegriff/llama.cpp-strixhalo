#pragma once

// f32 matmuls with at most 4 values per row and at most 4 rows (GGML_CUDA_F32_TINY, default off):
//   dst[n][m] = sum_k src0[m][k] * src1[n][k], 2-D contiguous f32 operands, any number of src1 columns.
// These are the stream mixes of static hyper-connections (NemoChonk: 3 residual streams, a read is 1 x 3, a mix
// 3 x 3, a write 3 x 1, over n_embd * n_tokens columns). Without the switch they go to the matrix-vector kernel
// (one row) or to BLAS. One thread per column, the sum in k order with fused multiply-adds: not bit-identical to
// either of those.

#include "common-context.cuh"

// returns false when the call is not taken
bool ggml_cuda_mul_mat_f32_tiny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
