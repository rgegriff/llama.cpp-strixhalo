#include "common-arch.cuh"
#include "mmf-bf16-wmma.cuh"

#include <algorithm>
#include <cstdlib>

namespace bf16_wmma {

constexpr int MAX_WAVES = 17;                  // 16 rows per wave: up to 272 rows in one workgroup
constexpr int BN        = 128;                 // columns per workgroup
constexpr int BK        = 32;                  // K per chunk
constexpr int TT        = BN / 16;             // 16-column WMMA tiles
constexpr int STRIDE    = BK*2 + 16;           // bytes per staged row or column: BK bf16 + 16 pad (a row's q8_0 scale)
constexpr int NY_LOADS  = BN * (BK/4);         // 4-float loads per chunk for the column tile
constexpr int MIN_WAVES = 4;                   // at least 128 threads, so that a thread has at most NY column loads
constexpr int NY        = NY_LOADS / (32*MIN_WAVES);
constexpr int LDS_MAX   = (16*MAX_WAVES + BN) * STRIDE;

static_assert(LDS_MAX <= 32768, "two workgroups per CU");

#if defined(GGML_USE_HIP)

typedef __attribute__((ext_vector_type(16))) short bf16x16;
typedef __attribute__((ext_vector_type(8)))  float floatx8;

// A = 16 columns x K (activations), B = K x 16 rows (weights): D lane l holds row l%16 for the columns 2e + l/16.
static __device__ __forceinline__ floatx8 wmma_bf16(const bf16x16 a, const bf16x16 b, const floatx8 c) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    NO_DEVICE_CODE;
    return c;
#endif
}

static __device__ __forceinline__ bf16x16 ld_frag(const char * p) {
    union {
        uint4   u[2];
        bf16x16 h;
    } r;
    r.u[0] = ((const uint4 *) p)[0];
    r.u[1] = ((const uint4 *) p)[1];
    return r.h;
}

// round to nearest even, as ggml_compute_fp32_to_bf16 for finite values
static __device__ __forceinline__ uint32_t f32_to_bf16(const float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
}

// 16 bytes at any address
struct __attribute__((packed)) uint4_unaligned {
    uint4 v;
};

// 8 int8 -> 8 bf16: the values of q8_0 are exact in bf16
static __device__ __forceinline__ uint4 i8x8_to_bf16(const uint32_t lo, const uint32_t hi) {
    const auto cvt2 = [](const uint32_t q, const int i) -> uint32_t {
        const uint32_t a = __float_as_uint((float) (int8_t) (q >> (8*i)))       >> 16;
        const uint32_t b = __float_as_uint((float) (int8_t) (q >> (8*(i + 1)))) & 0xFFFF0000u;
        return a | b;
    };
    return uint4{cvt2(lo, 0), cvt2(lo, 2), cvt2(hi, 0), cvt2(hi, 2)};
}

// A: [M][K] weights, bf16 (lda bytes per row) or, with Q8, q8_0; B: f32 [N][K] (ldb); C: f32 [N][M] (ldc); K a
// multiple of BK. One workgroup takes all M rows (16 per wave) and BN columns, so every activation is read from
// memory once per split. The rows of the last wave past M are read from the last row and not written.
// Split K: block z takes chunks_per_split chunks and writes its partial sums to its own plane of C.
// Q8: the int8 values are staged as bf16 and the sum of each 32-block is scaled by the block's scale in f32.
template <bool Q8>
static __global__ void mul_mat_bf16_wmma(
        const char * __restrict__ A, const int64_t lda, const float * __restrict__ B, const int64_t ldb,
        float * __restrict__ C, const int64_t ldc, const int M, const int N, const int chunks, const int chunks_per_split,
        const int64_t stride_split_dst) {
    extern __shared__ __align__(16) char lds[];

    const int nthreads = blockDim.x;
    const int nrows    = nthreads / 2;     // staged rows, a multiple of 16
    char * wl = lds;
    char * yl = lds + nrows * STRIDE;

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lane = tid % 32;
    const int r    = lane % 16;
    const int hl   = lane / 16;

    const int col0 = blockIdx.x * BN;
    const int ntok = min(BN, N - col0);
    const int ntt  = (ntok + 15) / 16;

    // two threads stage one row of weights: thread tid loads the half tid % 2 of row tid / 2
    const int    srow  = tid / 2;
    const int    shalf = tid % 2;
    const char * arow  = A + (int64_t) min(srow, M - 1) * lda;

    const int c_begin = blockIdx.y * chunks_per_split;
    const int c_end   = min(chunks, c_begin + chunks_per_split);
    C += blockIdx.y * stride_split_dst;

    // the next chunk, loaded while the current one is computed
    // the column tile is staged 4 floats per load: load idx is column idx / (BK/4), floats 4*(idx % (BK/4))
    uint4 wreg[BK*2/32];
    uint2 yreg[NY];
    float dreg = 0.0f;

    auto load_chunk = [&](const int c) {
        if constexpr (Q8) {
            // block_q8_0: the f16 scale, then 32 int8
            const char * blk = arow + c * (int64_t) sizeof(block_q8_0);
            const uint4  q   = ((const uint4_unaligned *) (blk + sizeof(ggml_half) + shalf * (BK/2)))->v;
            wreg[0] = i8x8_to_bf16(q.x, q.y);
            wreg[1] = i8x8_to_bf16(q.z, q.w);
            dreg    = __half2float(__ushort_as_half(*(const unsigned short *) blk));
        } else {
            const uint4 * src = (const uint4 *) (arow + c * BK*2 + shalf * BK);
#pragma unroll
            for (int i = 0; i < BK*2/32; ++i) {
                wreg[i] = src[i];
            }
        }
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int idx = i*nthreads + tid;
            const int col = idx / (BK/4);
            const int k4  = idx % (BK/4);
            if (idx < NY_LOADS && col < ntok) {
                const float4 v = *(const float4 *) (B + (int64_t) (col0 + col) * ldb + c * BK + k4*4);
                yreg[i] = uint2{f32_to_bf16(v.x) | (f32_to_bf16(v.y) << 16), f32_to_bf16(v.z) | (f32_to_bf16(v.w) << 16)};
            }
        }
    };
    auto store_chunk = [&]() {
        uint4 * w = (uint4 *) (wl + srow * STRIDE + shalf * BK);
#pragma unroll
        for (int i = 0; i < BK*2/32; ++i) {
            w[i] = wreg[i];
        }
        if constexpr (Q8) {
            if (shalf == 0) {
                *(float *) (wl + srow * STRIDE + BK*2) = dreg;
            }
        }
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int idx = i*nthreads + tid;
            const int col = idx / (BK/4);
            const int k4  = idx % (BK/4);
            if (idx < NY_LOADS && col < ntok) {
                *(uint2 *) (yl + col * STRIDE + k4*8) = yreg[i];
            }
        }
    };

    floatx8 acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        acc[t] = floatx8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    load_chunk(c_begin);
    for (int c = c_begin; c < c_end; ++c) {
        store_chunk();
        __syncthreads();
        if (c + 1 < c_end) {
            load_chunk(c + 1);
        }
        static_assert(BK == 32, "one q8_0 block, two WMMA steps per chunk");
        const char *  wrow = wl + (wid*16 + r) * STRIDE;
        const bf16x16 wf0  = ld_frag(wrow);
        const bf16x16 wf1  = ld_frag(wrow + 32);
        if constexpr (Q8) {
            const float   d    = *(const float *) (wrow + BK*2);
            const floatx8 zero = floatx8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < ntt) {
                    const char * ycol = yl + (t*16 + r) * STRIDE;
                    floatx8 blk = wmma_bf16(ld_frag(ycol), wf0, zero);
                    blk         = wmma_bf16(ld_frag(ycol + 32), wf1, blk);
                    acc[t] += blk * d;
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < ntt) {
                    const char * ycol = yl + (t*16 + r) * STRIDE;
                    acc[t] = wmma_bf16(ld_frag(ycol), wf0, acc[t]);
                    acc[t] = wmma_bf16(ld_frag(ycol + 32), wf1, acc[t]);
                }
            }
        }
        __syncthreads();
    }

    // D fragment: the lane holds row r of its wave for the columns 2e + hl of each 16-column tile
    const int row = wid*16 + r;
    if (row >= M) {
        return;
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = t*16 + 2*e + hl;
            if (j < ntok) {
                C[(int64_t) (col0 + j) * ldc + row] = acc[t][e];
            }
        }
    }
}

// dst[n][m] = the sum of the split planes in split order, so the result does not depend on the schedule
static __global__ void split_k_reduce(
        const float * __restrict__ part, const int splits, const int64_t plane, float * __restrict__ dst,
        const int nrows, const int64_t ncols, const int64_t stride_col_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * ncols) {
        return;
    }
    float sum = 0.0f;
    for (int z = 0; z < splits; ++z) {
        sum += part[z*plane + i];
    }
    dst[(i / nrows)*stride_col_dst + i % nrows] = sum;
}

#endif // defined(GGML_USE_HIP)

} // namespace bf16_wmma

bool ggml_cuda_mul_mat_bf16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    using namespace bf16_wmma;
    // 1: bf16 weights, 2: also q8_0 weights
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_BF16_WMMA");
        return e != nullptr ? atoi(e) : 0;
    }();
    const bool q8 = src0->type == GGML_TYPE_Q8_0;
    if (mode == 0 || (q8 && mode < 2) || (!q8 && src0->type != GGML_TYPE_BF16)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) || !amd_wmma_available(cc)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_prec_get_acc(dst) == GGML_PREC_F32 ||
        ggml_prec_get_src(dst, 1) == GGML_PREC_F32 || ggml_get_src_scale(dst, 0) != NULL) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src1->ne[0] != K ||
        dst->ne[0] != M || dst->ne[1] != N || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    // few rows of a long K: the shapes where the activations are most of the memory traffic
    if (N < 64 || N > 4096 || M < 16*MIN_WAVES || M > 16*MAX_WAVES || K < 1024 || K % BK != 0 ||
        src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != 4 || dst->nb[0] != 4 || src1->nb[1] % 16 != 0 ||
        dst->nb[1] % 4 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    // bf16 rows are loaded 16 bytes at a time, the scale of a q8_0 block 2 bytes at a time
    if (q8 ? (src0->nb[1] % 2 != 0 || (uintptr_t) src0->data % 2 != 0) : (src0->nb[1] % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    const int    nwaves    = (int) ((M + 15) / 16);
    const int    nthreads  = 32*nwaves;
    const size_t lds_bytes = (size_t) (16*nwaves + BN) * STRIDE;
    const int    gn        = (int) ((N + BN - 1) / BN);
    const int    nchunks   = (int) (K / BK);

    // about one workgroup per CU, at least 8 chunks per split
    const int n_cu = ggml_cuda_info().devices[ctx.device].nsm;
    int splits = std::max(1, std::min({(n_cu + gn - 1) / gn, nchunks / 8, 16}));
    const int cps = (nchunks + splits - 1) / splits;
    splits = (nchunks + cps - 1) / cps;

    const int64_t lda = src0->nb[1];
    const int64_t ldb = src1->nb[1]/4;
    const int64_t ldc = dst->nb[1]/4;

    const auto kernel = q8 ? mul_mat_bf16_wmma<true> : mul_mat_bf16_wmma<false>;
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_bf16_wmma<true>, LDS_MAX);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_bf16_wmma<false>, LDS_MAX);
    if (splits == 1) {
        kernel<<<dim3(gn, 1, 1), nthreads, lds_bytes, stream>>>(
            (const char *) src0->data, lda, (const float *) src1->data, ldb, (float *) dst->data, ldc,
            (int) M, (int) N, nchunks, cps, 0);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) splits*M*N);
    kernel<<<dim3(gn, splits, 1), nthreads, lds_bytes, stream>>>(
        (const char *) src0->data, lda, (const float *) src1->data, ldb, part.get(), M,
        (int) M, (int) N, nchunks, cps, M*N);
    CUDA_CHECK(cudaGetLastError());

    const int64_t n_el = M*N;
    split_k_reduce<<<(unsigned) ((n_el + 255)/256), 256, 0, stream>>>(part.get(), splits, n_el, (float *) dst->data, (int) M, N, ldc);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}
