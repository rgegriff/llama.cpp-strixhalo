#pragma once

// Dense Q8_0 MUL_MAT for prompt batches on RDNA3.5 through the fp16 WMMA (GGML_CUDA_Q8_F16_WMMA, default off):
//   dst[n][m] = sum_k src0[m][k] * src1[n][k], 2-D operands, rows % 128 == 0, K % 32 == 0, f32 src1 with enough columns.
// The activations are rounded to fp16 once per call (MMQ quantizes them to 8 bits per 32-block); the weights are
// staged as fp16 with the scale of their q8_0 block applied (int8 x fp16 scale, rounded to fp16), so the WMMAs
// accumulate in f32 over the whole K with nothing between them. Not bit-identical to MMQ.
// GGML_CUDA_Q8_F16_WMMA=<n>: taken from n src1 columns (1 means the default minimum).

#include "common-context.cuh"

// returns false when the call is not taken
bool ggml_cuda_mul_mat_q8_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// The matmul of the node mm written to dst with an epilogue in the store (GGML_CUDA_Q8_F16_WMMA_FUSE=0 turns these off):
//   epi 1: dst = product + aux (the residual add that follows the matmul),
//   epi 2: dst = silu(aux) * product (SwiGLU, aux is the output of the gate matmul).
// aux has the layout of dst and may be dst. dry_run: only tell whether the call would be taken.
bool ggml_cuda_mul_mat_q8_f16_wmma_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * mm, ggml_tensor * dst, const ggml_tensor * aux, int epi, bool dry_run);

// MUL_MAT_ID with Q8_0 experts for prompt batches through the same kernel (GGML_CUDA_Q8_F16_WMMA_ID, default off):
// the (token, slot) columns are sorted by expert and every expert runs its columns in tiles of up to 128.
// Taken when K is at least the row count and the experts get 40 columns each on average; GGML_CUDA_Q8_F16_WMMA_ID=<n>
// sets that average (1 means the default). Returns false when the call is not taken.
bool ggml_cuda_mul_mat_id_q8_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst);
