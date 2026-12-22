#include "mmf-tiny.cuh"

#include <cstdlib>

// x: f32 [M][K], y: f32 [n][K], dst: f32 [n][M]
template <int K, int M>
static __global__ void mul_mat_f32_tiny(const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        v[k] = y[i*K + k];
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = x[m*K] * v[0];
#pragma unroll
        for (int k = 1; k < K; ++k) {
            s = fmaf(x[m*K + k], v[k], s);
        }
        dst[i*M + m] = s;
    }
}

bool ggml_cuda_mul_mat_f32_tiny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_F32_TINY");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!enabled || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(dst, 0) != NULL) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K < 1 || K > 4 || M < 1 || M > 4 || N < 1 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[0] != K ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[0] != M || dst->ne[1] != N || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) || (N + 255) / 256 > INT32_MAX) {
        return false;
    }

    using kernel_t = void (*)(const float *, const float *, float *, int64_t);
#define TINY_ROW(K) { mul_mat_f32_tiny<K, 1>, mul_mat_f32_tiny<K, 2>, mul_mat_f32_tiny<K, 3>, mul_mat_f32_tiny<K, 4> }
    static const kernel_t kernels[4][4] = { TINY_ROW(1), TINY_ROW(2), TINY_ROW(3), TINY_ROW(4) };
#undef TINY_ROW
    kernels[K - 1][M - 1]<<<dim3((unsigned) ((N + 255) / 256), 1, 1), 256, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, N);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
