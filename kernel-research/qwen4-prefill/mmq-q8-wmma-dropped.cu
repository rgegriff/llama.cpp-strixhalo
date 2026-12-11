#include "mmq-q8-wmma.cuh"
#include "mmq.cuh"

#include <algorithm>
#include <cstdlib>

namespace q8_wmma {

constexpr int BM       = 128;                              // rows per workgroup
constexpr int BN       = GGML_CUDA_MMQ_Q8_WMMA_J;          // columns per workgroup
constexpr int BK       = 128;                              // K per chunk == QK8_1_MMQ (one block_q8_1_mmq per column per chunk)
constexpr int NTHREADS = GGML_CUDA_MMQ_Q8_WMMA_NTHREADS;
constexpr int RPW      = 32;                               // rows per wave
constexpr int RT       = RPW / 16;                         // 16-row WMMA tiles per wave
constexpr int TT       = BN / 16;                          // 16-column WMMA tiles
constexpr int W_STRIDE = 144;                              // bytes per staged row: 4 blocks x 32 qs + 16 pad
constexpr int W_CHUNK  = BK/32 * 34;                       // 136 bytes of q8_0 per row per chunk
constexpr int Y_STRIDE = 144;                              // sizeof(block_q8_1_mmq)
constexpr int LDS_W    = BM * W_STRIDE;
constexpr int LDS_D    = BM * 8;                           // 4 fp16 scales per row
constexpr int LDS_Y    = BN * Y_STRIDE;
constexpr int LDS_BYTES = LDS_W + LDS_D + LDS_Y;
constexpr int NY       = (LDS_Y/16 + NTHREADS - 1) / NTHREADS; // 16-byte loads per thread for the column tile

constexpr int PLAN_THREADS = 256;
constexpr int MAX_EXPERTS  = 1024;

static_assert(NTHREADS == BM, "the weight staging maps one thread to one row");
static_assert(BN % 16 == 0 && BN <= 128, "bad BN");
static_assert(sizeof(block_q8_1_mmq) == Y_STRIDE && QK8_1_MMQ == BK, "Q8_1_MMQ layout");
static_assert(LDS_BYTES <= 32768, "two workgroups per CU");

#if defined(GGML_USE_HIP)

typedef __attribute__((ext_vector_type(4))) int i32x4;
typedef __attribute__((ext_vector_type(8))) int i32x8;

// A = 16 columns x K (activations), B = K x 16 rows (weights): D lane l holds row l%16 for the columns 2e + l/16.
static __device__ __forceinline__ i32x8 wmma_iu8(const i32x4 a, const i32x4 b, const i32x8 c) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    GGML_UNUSED_VARS(a, b);
    NO_DEVICE_CODE;
    return c;
#endif
}

// x: Q8_0 [n_expert][nrows_x][ncols_x]; y: block_q8_1_mmq [ncols_x/128][ncols_y] (k-block major).
// IDS: the columns are compact rows sorted by expert, tile_spec[blockIdx.y] = {expert, col_low, col_high} and
// ids_dst[compact] is the dst row. Else column tile blockIdx.y starts at column blockIdx.y*BN and dst is dense.
// The rows of the last row tile past nrows_x are read from the last row and not written.
template <bool IDS>
static __global__ __launch_bounds__(NTHREADS, 2) void mul_mat_q8_0_wmma(
        const char * __restrict__ x, const char * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int64_t stride_expert_x, const int ncols_y,
        const int stride_col_dst, const int chunks_per_split, const int64_t stride_split_dst) {
    extern __shared__ __align__(16) char lds[];
    char * wqs = lds;
    char * wd  = lds + LDS_W;
    char * yl  = wd + LDS_D;
    // the dst rows of the tile's columns live in the pad bytes of the first BN staged rows, which are never written again
    auto ids_s = [&](const int j) -> int & { return *(int *) (wqs + j*W_STRIDE + 128); };

    int     expert = 0;
    int     col0   = blockIdx.y*BN;
    int     ntok   = min(BN, ncols_y - col0);
    if constexpr (IDS) {
        const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
        expert = ts.expert;
        col0   = ts.col_low;
        ntok   = ts.col_high - ts.col_low;
    }
    if (ntok <= 0) {
        return;
    }
    const int ntt = (ntok + 15) / 16;

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lane = tid % 32;
    const int r    = lane % 16;
    const int hl   = lane / 16;

    if constexpr (IDS) {
        if (tid < BN) {
            ids_s(tid) = ids_dst[col0 + tid]; // padded allocation: reads past col_high are in bounds
        }
    }

    const int row0 = blockIdx.x * BM;
    const char * xrow = x + (int64_t) expert * stride_expert_x + (int64_t) min(row0 + tid, nrows_x - 1) * stride_row_x;
    const char * ycol = y + (int64_t) col0 * Y_STRIDE;
    const int64_t ystride_chunk = (int64_t) ncols_y * Y_STRIDE;
    // split K: block z takes chunks_per_split chunks and writes its partial sums to its own plane of dst
    const int c_begin = blockIdx.z * chunks_per_split;
    const int c_end   = min(ncols_x / BK, c_begin + chunks_per_split);
    const int ny      = ntok * (Y_STRIDE/16);
    dst += blockIdx.z * stride_split_dst;

    // the next chunk, loaded while the current one is computed
    uint32_t wreg[34];
    i32x4    yreg[NY];

    auto load_chunk = [&](const int c) {
        const uint2 * src = (const uint2 *) (xrow + c * W_CHUNK);
#pragma unroll
        for (int i = 0; i < 17; ++i) {
            const uint2 v = src[i];
            wreg[2*i]     = v.x;
            wreg[2*i + 1] = v.y;
        }
        const i32x4 * ysrc = (const i32x4 *) (ycol + c * ystride_chunk);
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int idx = i*NTHREADS + tid;
            if (idx < ny) {
                yreg[i] = ysrc[idx];
            }
        }
    };
    auto store_chunk = [&]() {
        const uint32_t * w = wreg;
        i32x4 * q = (i32x4 *) (wqs + tid * W_STRIDE);
        // block 0: d at byte 0, qs at 2; block 1: d at 34, qs at 36 (dword 9); block 2: d at 68, qs at 70; block 3: d at 102, qs at 104 (dword 26)
#define Q8_WMMA_AB(i) (int) __builtin_amdgcn_alignbit(w[(i) + 1], w[(i)], 16)
        q[0] = i32x4{Q8_WMMA_AB(0),  Q8_WMMA_AB(1),  Q8_WMMA_AB(2),  Q8_WMMA_AB(3)};
        q[1] = i32x4{Q8_WMMA_AB(4),  Q8_WMMA_AB(5),  Q8_WMMA_AB(6),  Q8_WMMA_AB(7)};
        q[2] = i32x4{(int) w[9],  (int) w[10], (int) w[11], (int) w[12]};
        q[3] = i32x4{(int) w[13], (int) w[14], (int) w[15], (int) w[16]};
        q[4] = i32x4{Q8_WMMA_AB(17), Q8_WMMA_AB(18), Q8_WMMA_AB(19), Q8_WMMA_AB(20)};
        q[5] = i32x4{Q8_WMMA_AB(21), Q8_WMMA_AB(22), Q8_WMMA_AB(23), Q8_WMMA_AB(24)};
        q[6] = i32x4{(int) w[26], (int) w[27], (int) w[28], (int) w[29]};
        q[7] = i32x4{(int) w[30], (int) w[31], (int) w[32], (int) w[33]};
#undef Q8_WMMA_AB
        *(uint2 *) (wd + tid * 8) = uint2{(w[0] & 0xffffu) | (w[8] & 0xffff0000u), (w[17] & 0xffffu) | (w[25] & 0xffff0000u)};
        i32x4 * yq = (i32x4 *) yl;
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int idx = i*NTHREADS + tid;
            if (idx < ny) {
                yq[idx] = yreg[i];
            }
        }
    };

    float sum[RT][TT][8];
#pragma unroll
    for (int a = 0; a < RT; ++a) {
#pragma unroll
        for (int b = 0; b < TT; ++b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sum[a][b][e] = 0.0f;
            }
        }
    }
    const i32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};

    load_chunk(c_begin);
    for (int c = c_begin; c < c_end; ++c) {
        store_chunk();
        __syncthreads();
        if (c + 1 < c_end) {
            load_chunk(c + 1);
        }
#pragma unroll
        for (int b = 0; b < BK/32; ++b) {
            i32x4 wlo[RT], whi[RT];
            float dw[RT];
#pragma unroll
            for (int a = 0; a < RT; ++a) {
                const int row = wid*RPW + a*16 + r;
                wlo[a] = *(const i32x4 *) (wqs + row*W_STRIDE + b*32);
                whi[a] = *(const i32x4 *) (wqs + row*W_STRIDE + b*32 + 16);
                dw[a]  = __half2float(__ushort_as_half(*(const unsigned short *) (wd + row*8 + b*2)));
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= ntt) {
                    break;
                }
                const char * yt = yl + (t*16 + r)*Y_STRIDE + 16 + b*32;
                const i32x4 ylo = *(const i32x4 *) yt;
                const i32x4 yhi = *(const i32x4 *) (yt + 16);
                float dy[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dy[e] = *(const float *) (yl + (t*16 + 2*e + hl)*Y_STRIDE + b*4);
                }
#pragma unroll
                for (int a = 0; a < RT; ++a) {
                    i32x8 acc = wmma_iu8(ylo, wlo[a], zero);
                    acc       = wmma_iu8(yhi, whi[a], acc);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sum[a][t][e] += (float) acc[e] * (dw[a] * dy[e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // D fragment: the lane holds row r for the columns 2e + hl of each 16-column tile
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= ntt) {
            break;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = t*16 + 2*e + hl;
            if (j < ntok) {
                const int64_t col  = IDS ? ids_s(j) : col0 + j;
                float *       drow = dst + col * stride_col_dst + row0 + wid*RPW + r;
#pragma unroll
                for (int a = 0; a < RT; ++a) {
                    if (row0 + wid*RPW + r + a*16 < nrows_x) {
                        drow[a*16] = sum[a][t][e];
                    }
                }
            }
        }
    }
}

// Expert-aligned column tiles: ceil(n_e/BN) tiles per expert in expert order, each starting at the expert's first
// compact column, so the tiles of one expert are neighbours in launch order. The compact order (ids_dst from
// mm_ids_helper) is the same prefix-sum order, skipped slots first, so only tile_spec is replaced. Empty tiles have
// col_low == col_high.
static __global__ __launch_bounds__(PLAN_THREADS) void plan_tiles(
        const int32_t * __restrict__ ids, const int n_tokens, const int n_expert_used, const int si1, const int n_experts,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int ntj) {
    __shared__ int count[MAX_EXPERTS];
    __shared__ int start[MAX_EXPERTS];
    __shared__ int tbase[MAX_EXPERTS + 1];
    __shared__ int n_skipped;
    for (int e = threadIdx.x; e < n_experts; e += PLAN_THREADS) {
        count[e] = 0;
    }
    if (threadIdx.x == 0) {
        n_skipped = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_tokens*n_expert_used; i += PLAN_THREADS) {
        const int e = ids[(i / n_expert_used) * si1 + i % n_expert_used];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&count[e], 1);
        } else if (e < 0) { // skipped slots get no tile, mm_ids_helper compacts them in front of the first expert
            atomicAdd(&n_skipped, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { // serial scan: n_experts is small
        int s = n_skipped;
        int t = 0;
        for (int e = 0; e < n_experts; ++e) {
            start[e] = s;
            tbase[e] = t;
            s += count[e];
            t += (count[e] + BN - 1) / BN;
        }
        tbase[n_experts] = t;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_experts; e += PLAN_THREADS) {
        for (int i = 0; i < (count[e] + BN - 1) / BN; ++i) {
            tile_spec[tbase[e] + i] = {e, start[e] + i*BN, min(start[e] + (i + 1)*BN, start[e] + count[e]), 0};
        }
    }
    for (int t = tbase[n_experts] + threadIdx.x; t < ntj; t += PLAN_THREADS) {
        tile_spec[t] = {0, 0, 0, 0};
    }
}

// dst[n][m] = the sum of the split planes in split order
static __global__ void split_k_reduce(
        const float * __restrict__ part, const int splits, const int64_t plane, float * __restrict__ dst,
        const int nrows, const int64_t ncols, const int64_t stride_col_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * ncols) {
        return;
    }
    const int64_t n = i / nrows;
    const int64_t m = i % nrows;
    float sum = 0.0f;
    for (int z = 0; z < splits; ++z) {
        sum += part[z*plane + i];
    }
    dst[n*stride_col_dst + m] = sum;
}

#endif // defined(GGML_USE_HIP)

// the kernel loads the q8_0 rows 8 bytes at a time
static bool rows_aligned(const void * src0_data, const int64_t nb01, const int64_t nb02) {
    return (uintptr_t) src0_data % 8 == 0 && nb01 % 8 == 0 && nb02 % 8 == 0;
}

} // namespace q8_wmma

bool ggml_cuda_mmq_q8_wmma_id_applies(ggml_type type, int cc, int64_t ne00, int64_t ne01, int64_t ne02, int64_t nb01, int64_t nb02,
        const void * src0_data, ggml_prec prec_src1, bool has_fusion) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_MMID_Q8_WMMA");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled && !has_fusion && type == GGML_TYPE_Q8_0 && prec_src1 == GGML_PREC_Q8 &&
        GGML_CUDA_CC_IS_RDNA3_5(cc) && amd_wmma_available(cc) &&
        ne00 > 0 && ne00 % q8_wmma::BK == 0 && ne01 >= q8_wmma::BM && ne02 <= q8_wmma::MAX_EXPERTS &&
        (ne01 + q8_wmma::BM - 1)/q8_wmma::BM <= 65535 && q8_wmma::rows_aligned(src0_data, nb01, nb02);
}

void ggml_cuda_mmq_q8_wmma_id(
        const char * x, const char * y_q8, const int32_t * ids_dst, const int32_t * ids, int si1,
        ggml_cuda_mm_id_tile_spec * tile_spec, float * dst,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t n_tokens, int64_t n_expert_used,
        int64_t nb01, int64_t nb02, int64_t s1, int ntj, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    using namespace q8_wmma;
    GGML_ASSERT(ne00 % BK == 0 && ne02 <= MAX_EXPERTS);
    GGML_ASSERT(ntj >= (n_tokens*n_expert_used + BN - 1) / BN + ne02); // enough tile_spec entries for the expert-aligned plan
    GGML_ASSERT(ntj <= 65535);

    plan_tiles<<<1, PLAN_THREADS, 0, stream>>>(ids, (int) n_tokens, (int) n_expert_used, si1, (int) ne02, tile_spec, ntj);
    CUDA_CHECK(cudaGetLastError());

    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q8_0_wmma<true>, LDS_BYTES);
    const dim3 grid((ne01 + BM - 1) / BM, ntj, 1);
    mul_mat_q8_0_wmma<true><<<grid, NTHREADS, LDS_BYTES, stream>>>(
        x, y_q8, ids_dst, tile_spec, dst, (int) ne00, (int) ne01, (int) nb01, nb02, (int) (n_tokens*n_expert_used), (int) s1,
        (int) (ne00 / BK), 0);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(x, y_q8, ids_dst, ids, si1, tile_spec, dst, ne00, ne01, ne02, n_tokens, n_expert_used, nb01, nb02, s1, ntj, stream);
    GGML_ABORT("ggml_cuda_mmq_q8_wmma_id is HIP-only");
#endif
}

bool ggml_cuda_mmq_q8_wmma_dense_applies(ggml_type type, int cc, int64_t ne00, int64_t ne01, int64_t ne11, int64_t nb01,
        const void * src0_data, ggml_prec prec_src1, bool has_fusion) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_INKLING_Q8_DENSE");
        return e != nullptr && atoi(e) != 0;
    }();
    // the row counts that are multiples of 128 are taken by ggml_cuda_mmq_inkling_q8_dense
    return enabled && !has_fusion && type == GGML_TYPE_Q8_0 && prec_src1 == GGML_PREC_Q8 &&
        GGML_CUDA_CC_IS_RDNA3_5(cc) && amd_wmma_available(cc) &&
        ne00 > 0 && ne00 % q8_wmma::BK == 0 && ne01 > q8_wmma::BM && ne01 % q8_wmma::BM != 0 && ne11 >= 64 &&
        (ne01 + q8_wmma::BM - 1)/q8_wmma::BM <= 65535 && (ne11 + q8_wmma::BN - 1)/q8_wmma::BN <= 65535 &&
        q8_wmma::rows_aligned(src0_data, nb01, 0);
}

int ggml_cuda_split_k_count(const int64_t n_tiles, const int64_t n_chunks, const int min_chunks, const int n_cu) {
    // enough workgroups to keep the loads of every CU busy, a split of at least min_chunks chunks
    const int64_t want = (6*n_cu + n_tiles - 1) / n_tiles;
    return (int) std::max<int64_t>(1, std::min<int64_t>({want, n_chunks / min_chunks, 32}));
}

void ggml_cuda_split_k_reduce(ggml_backend_cuda_context & ctx, const float * part, int splits, float * dst, int64_t nrows, int64_t ncols,
        int64_t stride_col_dst) {
#if defined(GGML_USE_HIP)
    const int64_t n_el = nrows * ncols;
    q8_wmma::split_k_reduce<<<(unsigned) ((n_el + 255)/256), 256, 0, ctx.stream()>>>(part, splits, n_el, dst, (int) nrows, ncols, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, part, splits, dst, nrows, ncols, stride_col_dst);
    GGML_ABORT("ggml_cuda_split_k_reduce is HIP-only");
#endif
}

void ggml_cuda_mmq_q8_wmma_dense(ggml_backend_cuda_context & ctx, const char * x, const char * y_q8, float * dst, int64_t ne00, int64_t ne01,
        int64_t ne11, int64_t nb01, int64_t s1) {
#if defined(GGML_USE_HIP)
    using namespace q8_wmma;
    cudaStream_t stream = ctx.stream();
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q8_0_wmma<false>, LDS_BYTES);
    const int64_t gm      = (ne01 + BM - 1) / BM;
    const int64_t gn      = (ne11 + BN - 1) / BN;
    const int64_t nchunks = ne00 / BK;
    int splits = ggml_cuda_split_k_count(gm*gn, nchunks, 4, ggml_cuda_info().devices[ctx.device].nsm);
    const int cps = (int) ((nchunks + splits - 1) / splits);
    splits = (int) ((nchunks + cps - 1) / cps);
    if (splits == 1) {
        mul_mat_q8_0_wmma<false><<<dim3(gm, gn, 1), NTHREADS, LDS_BYTES, stream>>>(
            x, y_q8, nullptr, nullptr, dst, (int) ne00, (int) ne01, (int) nb01, 0, (int) ne11, (int) s1, cps, 0);
    } else {
        // the partial sums of each split, added in split order so that the result does not depend on the schedule
        ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) splits*ne01*ne11);
        mul_mat_q8_0_wmma<false><<<dim3(gm, gn, splits), NTHREADS, LDS_BYTES, stream>>>(
            x, y_q8, nullptr, nullptr, part.get(), (int) ne00, (int) ne01, (int) nb01, 0, (int) ne11, (int) ne01, cps, ne01*ne11);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_split_k_reduce(ctx, part.get(), splits, dst, ne01, ne11, s1);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, x, y_q8, dst, ne00, ne01, ne11, nb01, s1);
    GGML_ABORT("ggml_cuda_mmq_q8_wmma_dense is HIP-only");
#endif
}
