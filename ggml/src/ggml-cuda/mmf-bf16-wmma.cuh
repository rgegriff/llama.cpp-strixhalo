#pragma once

// Few rows of a long K on RDNA3.5 WMMA for prompt batches (GGML_CUDA_BF16_WMMA, default off):
//   dst[n][m] = sum_k src0[m][k] * src1[n][k], 2-D contiguous operands, 64..272 rows of at least 1024 values,
//   64..4096 src1 columns of f32 (the hyper-connection down projections: 260 rows of 8192).
// 1: bf16 weights, which BLAS widens to f32 on every call before sgemm.
// 2: also q8_0 weights, which MMQ runs on its fallback tiles when the row count is not a multiple of 128. The int8
//    values are exact in bf16; the sum of each 32-block is scaled by the block's scale in f32.
// One workgroup takes all rows, so each activation is read once per K split. The activations are rounded to bf16
// while they are staged (MMQ quantizes them to 8 bits) and the products are accumulated in f32. K is split over
// about one workgroup per CU and the partial sums are added in split order.

#include "common-context.cuh"

// returns false when the call is not taken
bool ggml_cuda_mul_mat_bf16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
