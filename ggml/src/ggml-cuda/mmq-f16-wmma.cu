#include "common-arch.cuh"
#include "common-reduce.cuh"
#include "mmid.cuh"
#include "mmq-f16-wmma.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdlib>

namespace q8_f16_wmma {

constexpr int BK     = 32;                  // K per chunk: one q8_0 block per row
constexpr int STRIDE = BK*2 + 16;           // bytes per staged row or column: BK fp16 + 16 pad (conflict-free b128 reads)
constexpr int MIN_COLS_DEFAULT = 48;         // MMQ is faster below (10752 x 3072: 32 columns 0.28 ms against 0.31 ms)
constexpr int MIN_COLS_ID_DEFAULT = 40;      // MUL_MAT_ID: columns per expert on average (160 experts, 16 used: 400 tokens)

#if defined(GGML_USE_HIP)

typedef __attribute__((ext_vector_type(16))) _Float16 halfx16;
typedef __attribute__((ext_vector_type(8)))  float    floatx8;
typedef __attribute__((ext_vector_type(4)))  uint32_t u32x4;

// A = 16 columns x K (activations), B = K x 16 rows (weights): D lane l holds row l%16 for the columns 2e + l/16.
static __device__ __forceinline__ floatx8 wmma_f16(const halfx16 a, const halfx16 b, const floatx8 c) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    NO_DEVICE_CODE;
    return c;
#endif
}

static __device__ __forceinline__ halfx16 ld_frag(const char * p) {
    union {
        u32x4   u[2];
        halfx16 h;
    } r;
    r.u[0] = ((const u32x4 *) p)[0];
    r.u[1] = ((const u32x4 *) p)[1];
    return r.h;
}

// 16 bytes at any address
struct __attribute__((packed)) u32x4_unaligned {
    u32x4 v;
};

static __device__ __forceinline__ uint32_t f16_bits(const float f) {
    union {
        _Float16       h;
        unsigned short u;
    } r;
    r.h = (_Float16) f;
    return r.u;
}

// 4 int8 times the block scale -> 4 fp16 (the product is exact in f32 and rounded once)
static __device__ __forceinline__ uint2 i8x4_to_f16(const uint32_t q, const float d) {
    const uint32_t h0 = f16_bits((float) (int8_t) (q      ) * d);
    const uint32_t h1 = f16_bits((float) (int8_t) (q >>  8) * d);
    const uint32_t h2 = f16_bits((float) (int8_t) (q >> 16) * d);
    const uint32_t h3 = f16_bits((float) (int8_t) (q >> 24) * d);
    return uint2{h0 | (h1 << 16), h2 | (h3 << 16)};
}

// src1 f32 [N][K] -> fp16 [N padded to BN][K], one workgroup per column. Each column is scaled by a power of two that
// puts its largest magnitude in [2^14, 2^15), so no finite activation overflows fp16 and the small ones keep their
// bits; inv_scale[col] undoes it on the sums. The padding columns are zero.
static __global__ void f32_to_f16_cols(
        const float * __restrict__ src, const int64_t ld_src, uint2 * __restrict__ dst, float * __restrict__ inv_scale,
        const int K4, const int N) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    uint2 * d = dst + (int64_t) col * K4;
    if (col >= N) {
        for (int i = tid; i < K4; i += nt) {
            d[i] = uint2{0u, 0u};
        }
        if (tid == 0) {
            inv_scale[col] = 1.0f;
        }
        return;
    }
    const float4 * s = (const float4 *) (src + (int64_t) col * ld_src);
    float m = 0.0f;
    for (int i = tid; i < K4; i += nt) {
        const float4 v = s[i];
        m = fmaxf(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))), m);
    }
    __shared__ float red[32];
    m = warp_reduce_max<32>(m);
    if (tid % 32 == 0) {
        red[tid / 32] = m;
    }
    __syncthreads();
    m = tid < nt / 32 ? red[tid] : 0.0f;
    m = warp_reduce_max<32>(m);   // the first wave holds the maximum of the column
    __syncthreads();
    if (tid < 32) {
        red[0] = m;
    }
    __syncthreads();
    m = red[0];
    // 2^(14 - floor(log2(m))) for a normal finite m, else 1
    const int e = (int) ((__float_as_uint(m) >> 23) & 0xff) - 127;
    const int p = e > -127 && e < 128 ? 14 - e : 0;
    const float sc  = __uint_as_float((uint32_t) (p + 127) << 23);
    for (int i = tid; i < K4; i += nt) {
        float4 v = s[i];
        v.x = fminf(fmaxf(v.x * sc, -65504.0f), 65504.0f);
        v.y = fminf(fmaxf(v.y * sc, -65504.0f), 65504.0f);
        v.z = fminf(fmaxf(v.z * sc, -65504.0f), 65504.0f);
        v.w = fminf(fmaxf(v.w * sc, -65504.0f), 65504.0f);
        d[i] = uint2{f16_bits(v.x) | (f16_bits(v.y) << 16), f16_bits(v.z) | (f16_bits(v.w) << 16)};
    }
    if (tid == 0) {
        inv_scale[col] = __uint_as_float((uint32_t) (127 - p) << 23);
    }
}

// x: q8_0 [M][K] (stride_row_x bytes per row); y: fp16 [gn*BN][K] with inv_scale[gn*BN]; dst: f32 [N][M]
// (stride_col_dst floats per column). EPI: what is stored, with aux laid out like dst (it may be dst itself: every
// element is read by the thread that writes it): 0 the product, 1 product + aux (a residual), 2 silu(aux) * product
// (SwiGLU with aux the gate).
// One workgroup of NW waves: BM = NW*RT*16 rows x BN = TT*16 columns over the whole K, blockIdx.x = column tile,
// blockIdx.y = row tile. Chunk c + 1 is loaded into registers while chunk c is computed; the weights are converted
// when they are stored. RT*TT accumulators of 8 registers: 2 x 8 leaves room for the staging registers below the
// 256 VGPR limit (a kernel that spills runs 3x slower).
template <int NW, int RT, int TT, int EPI>
static __global__ __launch_bounds__(32*NW, 2) void mul_mat_q8_0_f16(
        const char * __restrict__ x, const char * __restrict__ y, const float * __restrict__ inv_scale,
        float * dst, const float * aux, const int nchunks, const int stride_row_x, const int N, const int stride_col_dst) {
    constexpr int NT  = 32*NW;
    constexpr int BM  = NW*RT*16;
    constexpr int BN  = TT*16;
    constexpr int NWL = (BM + NT - 1) / NT;                 // weight rows staged per thread
    constexpr int NY  = (BN * (BK*2/16) + NT - 1) / NT;     // 16-byte loads of the column tile per thread and chunk
    constexpr bool w_all = NWL*NT == BM;                    // else only the first BM threads stage a row
    constexpr bool y_all = NY*NT == BN * (BK*2/16);         // else the last loads of a thread are past the tile

    extern __shared__ __align__(16) char lds[];
    char * wl = lds;
    char * yl = lds + BM * STRIDE;

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lane = tid % 32;
    const int r    = lane % 16;
    const int hl   = lane / 16;

    const int col0 = blockIdx.x * BN;
    const int row0 = blockIdx.y * BM;
    const int ntok = min(BN, N - col0);

    // the loads of thread tid: weight rows tid + i*NT, 16 bytes tid % 4 of the columns tid / 4 + i*NT/4
    static_assert(BK*2/16 == 4 && NT % 4 == 0, "column tile loads");
    static_assert((NY - 1)*NT < 4*BN, "no thread without a column tile load in its last slot");
    const int64_t y_stride = (int64_t) nchunks * (BK*2);
    const int64_t y_step   = (int64_t) (NT/4) * y_stride;
    const int64_t x_step   = (int64_t) NT * stride_row_x;
    const char *  xp       = x + (int64_t) (row0 + tid) * stride_row_x;
    const char *  yp       = y + (int64_t) (col0 + tid/4) * y_stride + (tid % 4) * 16;

    u32x4    wreg0[NWL], wreg1[NWL];
    uint32_t dreg[NWL];
    u32x4    yreg[NY];

    auto load_chunk = [&]() {
#pragma unroll
        for (int i = 0; i < NWL; ++i) {
            if (w_all || tid < BM) {
                // block_q8_0: the f16 scale, then 32 int8
                const char * blk = xp + i * x_step;
                dreg[i]  = *(const unsigned short *) blk;
                wreg0[i] = ((const u32x4_unaligned *) (blk + 2))->v;
                wreg1[i] = ((const u32x4_unaligned *) (blk + 18))->v;
            }
        }
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            if (y_all || i*NT + tid < 4*BN) {
                yreg[i] = *(const u32x4 *) (yp + i * y_step);
            }
        }
        xp += sizeof(block_q8_0);
        yp += BK*2;
    };
    auto store_chunk = [&]() {
#pragma unroll
        for (int i = 0; i < NWL; ++i) {
            if (w_all || tid < BM) {
                const float d = __half2float(__ushort_as_half((unsigned short) dreg[i]));
                uint2 * w = (uint2 *) (wl + (i*NT + tid) * STRIDE);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w[j]     = i8x4_to_f16(wreg0[i][j], d);
                    w[4 + j] = i8x4_to_f16(wreg1[i][j], d);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int idx = i*NT + tid;
            if (y_all || i*NT + tid < 4*BN) {
                *(u32x4 *) (yl + (idx / 4) * STRIDE + (idx % 4) * 16) = yreg[i];
            }
        }
    };

    floatx8 acc[RT][TT];
#pragma unroll
    for (int a = 0; a < RT; ++a) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            acc[a][t] = floatx8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    load_chunk();
    for (int c = 0; c < nchunks; ++c) {
        store_chunk();
        __syncthreads();
        if (c + 1 < nchunks) {
            load_chunk();
        }
#pragma unroll
        for (int s = 0; s < BK/16; ++s) {
            halfx16 wf[RT];
#pragma unroll
            for (int a = 0; a < RT; ++a) {
                wf[a] = ld_frag(wl + (wid*RT*16 + a*16 + r) * STRIDE + s*32);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                // the padding columns of the last tile are zero in y
                const halfx16 yf = ld_frag(yl + (t*16 + r) * STRIDE + s*32);
#pragma unroll
                for (int a = 0; a < RT; ++a) {
                    acc[a][t] = wmma_f16(yf, wf[a], acc[a][t]);
                }
            }
        }
        __syncthreads();
    }

    // D fragment: the lane holds row r of each of its row tiles for the columns 2e + hl of each 16-column tile
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = t*16 + 2*e + hl;
            if (j < ntok) {
                const float   sc   = inv_scale[col0 + j];
                const int64_t off  = (int64_t) (col0 + j) * stride_col_dst + row0 + wid*RT*16 + r;
                float *       dcol = dst + off;
#pragma unroll
                for (int a = 0; a < RT; ++a) {
                    float v = acc[a][t][e] * sc;
                    if constexpr (EPI == 1) {
                        v += aux[off + a*16];
                    } else if constexpr (EPI == 2) {
                        v = ggml_cuda_op_silu_single(aux[off + a*16]) * v;
                    }
                    dcol[a*16] = v;
                }
            }
        }
    }
}

// The same conversion for short columns (the K of an expert's down projection): one wave per column, a workgroup of
// blockDim.x / 32 columns, so that a call with many columns does not launch a workgroup for each.
static __global__ void f32_to_f16_cols_wave(
        const float * __restrict__ src, const int64_t ld_src, uint2 * __restrict__ dst, float * __restrict__ inv_scale,
        const int K4, const int N) {
    const int col  = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (col >= N) {
        return;
    }
    const float4 * s = (const float4 *) (src + (int64_t) col * ld_src);
    uint2 *        d = dst + (int64_t) col * K4;
    float m = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 v = s[i];
        m = fmaxf(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))), m);
    }
    m = warp_reduce_max<32>(m);
    const int e = (int) ((__float_as_uint(m) >> 23) & 0xff) - 127;
    const int p = e > -127 && e < 128 ? 14 - e : 0;
    const float sc  = __uint_as_float((uint32_t) (p + 127) << 23);
    for (int i = lane; i < K4; i += 32) {
        float4 v = s[i];
        v.x = fminf(fmaxf(v.x * sc, -65504.0f), 65504.0f);
        v.y = fminf(fmaxf(v.y * sc, -65504.0f), 65504.0f);
        v.z = fminf(fmaxf(v.z * sc, -65504.0f), 65504.0f);
        v.w = fminf(fmaxf(v.w * sc, -65504.0f), 65504.0f);
        d[i] = uint2{f16_bits(v.x) | (f16_bits(v.y) << 16), f16_bits(v.z) | (f16_bits(v.w) << 16)};
    }
    if (lane == 0) {
        inv_scale[col] = __uint_as_float((uint32_t) (127 - p) << 23);
    }
}

// MUL_MAT_ID: column tiles of one expert. The ids helper sorts the (token, slot) columns by expert; an expert with n
// columns gets ceil(n / 128) tiles of the same width, tt x 16 columns each (the last one may hold fewer).
struct id_tile {
    int32_t expert; // -1: no tile
    int32_t col0;   // first compact column
    int32_t ncols;  // 1..tt*16
    int32_t tt;     // 16-column WMMA tiles, 1..8
};

constexpr int ID_BN       = 128;   // columns per tile
constexpr int ID_MAX_SPEC = 1024;  // expert ranges per call (experts + 1)

// spec[0..n_spec): one column range per expert (ggml_cuda_launch_mm_ids_helper with a tile width of all columns),
// tiles[0..n_tiles): the ranges cut into column tiles, then empty tiles. One workgroup.
static __global__ void mul_mat_id_tiles(
        const ggml_cuda_mm_id_tile_spec * __restrict__ spec, const int n_spec, id_tile * __restrict__ tiles, const int n_tiles) {
    __shared__ int first[ID_MAX_SPEC + 1];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    for (int i = tid; i < n_spec; i += nt) {
        const int n = spec[i].expert >= 0 ? max(spec[i].col_high - spec[i].col_low, 0) : 0;
        first[i] = (n + ID_BN - 1) / ID_BN;
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int i = 0; i < n_spec; ++i) {
            const int c = first[i];
            first[i] = sum;
            sum += c;
        }
        first[n_spec] = sum;
    }
    __syncthreads();
    for (int i = tid; i < n_spec; i += nt) {
        const int n  = spec[i].expert >= 0 ? max(spec[i].col_high - spec[i].col_low, 0) : 0;
        const int gn = (n + ID_BN - 1) / ID_BN;
        if (gn == 0) {
            continue;
        }
        const int tt = (n + 16*gn - 1) / (16*gn);
        for (int z = 0; z < gn; ++z) {
            const int t = first[i] + z;
            if (t < n_tiles) {
                tiles[t] = id_tile{spec[i].expert, spec[i].col_low + z*tt*16, min(tt*16, n - z*tt*16), tt};
            }
        }
    }
    for (int t = first[n_spec] + tid; t < n_tiles; t += nt) {
        tiles[t] = id_tile{-1, 0, 0, 0};
    }
}

// x: q8_0 [E][M][K] (stride_row_x bytes per row, stride_expert_x per expert); y: fp16 [source column][K] with
// inv_scale[source column]; tiles: see above; ids_src1 / ids_dst: source and dst column of a compact column;
// dst: f32 [dst column][M] (stride_col_dst floats per column).
// The kernel of the dense product with the columns of a tile read through ids_src1 and a tile width known at run time:
// BM = NW*RT*16 rows x up to 128 columns per workgroup, blockIdx.x = tile, blockIdx.y = row tile.
template <int NW, int RT>
static __global__ __launch_bounds__(32*NW, 2) void mul_mat_id_q8_0_f16(
        const char * __restrict__ x, const char * __restrict__ y, const float * __restrict__ inv_scale,
        const id_tile * __restrict__ tiles, const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        float * __restrict__ dst, const int nchunks, const int stride_row_x, const int64_t stride_expert_x, const int stride_col_dst) {
    constexpr int TT  = ID_BN / 16;
    constexpr int NT  = 32*NW;
    constexpr int BM  = NW*RT*16;
    constexpr int BN  = ID_BN;
    constexpr int NWL = (BM + NT - 1) / NT;
    constexpr int NY  = (BN * (BK*2/16) + NT - 1) / NT;
    static_assert(NWL*NT == BM && NY*NT == BN * (BK*2/16), "whole tiles per thread");

    const id_tile tile = tiles[blockIdx.x];
    if (tile.expert < 0) {
        return;
    }

    extern __shared__ __align__(16) char lds[];
    char * wl = lds;
    char * yl = lds + BM * STRIDE;

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lane = tid % 32;
    const int r    = lane % 16;
    const int hl   = lane / 16;

    const int tt   = tile.tt;
    const int ntok = tile.ncols;
    const int col0 = tile.col0;
    const int row0 = blockIdx.y * BM;

    // the loads of thread tid: weight rows tid + i*NT, 16 bytes tid % 4 of the tile columns tid / 4 + i*NT/4
    // (the columns past the tile repeat its last one: their sums are not stored)
    const int64_t y_stride = (int64_t) nchunks * (BK*2);
    const int64_t x_step   = (int64_t) NT * stride_row_x;
    const char *  xp       = x + (int64_t) tile.expert * stride_expert_x + (int64_t) (row0 + tid) * stride_row_x;
    const char *  yp[NY];
#pragma unroll
    for (int i = 0; i < NY; ++i) {
        const int j = min(tid/4 + i*(NT/4), ntok - 1);
        yp[i] = y + (int64_t) ids_src1[col0 + j] * y_stride + (tid % 4) * 16;
    }

    u32x4    wreg0[NWL], wreg1[NWL];
    uint32_t dreg[NWL];
    u32x4    yreg[NY];

    auto load_chunk = [&](const int c) {
#pragma unroll
        for (int i = 0; i < NWL; ++i) {
            const char * blk = xp + i * x_step;
            dreg[i]  = *(const unsigned short *) blk;
            wreg0[i] = ((const u32x4_unaligned *) (blk + 2))->v;
            wreg1[i] = ((const u32x4_unaligned *) (blk + 18))->v;
        }
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            if (i*(NT/4) < tt*16) {
                yreg[i] = *(const u32x4 *) (yp[i] + (int64_t) c * (BK*2));
            }
        }
        xp += sizeof(block_q8_0);
    };
    auto store_chunk = [&]() {
#pragma unroll
        for (int i = 0; i < NWL; ++i) {
            const float d = __half2float(__ushort_as_half((unsigned short) dreg[i]));
            uint2 * w = (uint2 *) (wl + (i*NT + tid) * STRIDE);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w[j]     = i8x4_to_f16(wreg0[i][j], d);
                w[4 + j] = i8x4_to_f16(wreg1[i][j], d);
            }
        }
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int idx = i*NT + tid;
            if (i*(NT/4) < tt*16) {
                *(u32x4 *) (yl + (idx / 4) * STRIDE + (idx % 4) * 16) = yreg[i];
            }
        }
    };

    floatx8 acc[RT][TT];
#pragma unroll
    for (int a = 0; a < RT; ++a) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            acc[a][t] = floatx8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    load_chunk(0);
    for (int c = 0; c < nchunks; ++c) {
        store_chunk();
        __syncthreads();
        if (c + 1 < nchunks) {
            load_chunk(c + 1);
        }
#pragma unroll
        for (int s = 0; s < BK/16; ++s) {
            halfx16 wf[RT];
#pragma unroll
            for (int a = 0; a < RT; ++a) {
                wf[a] = ld_frag(wl + (wid*RT*16 + a*16 + r) * STRIDE + s*32);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < tt) {
                    const halfx16 yf = ld_frag(yl + (t*16 + r) * STRIDE + s*32);
#pragma unroll
                    for (int a = 0; a < RT; ++a) {
                        acc[a][t] = wmma_f16(yf, wf[a], acc[a][t]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = t*16 + 2*e + hl;
            if (j < ntok) {
                const float   sc   = inv_scale[ids_src1[col0 + j]];
                float *       dcol = dst + (int64_t) ids_dst[col0 + j] * stride_col_dst + row0 + wid*RT*16 + r;
#pragma unroll
                for (int a = 0; a < RT; ++a) {
                    dcol[a*16] = acc[a][t][e] * sc;
                }
            }
        }
    }
}

// reference for measurements (GGML_CUDA_Q8_F16_WMMA_REF=1): the same product with f32 activations and f32 sums
static __global__ void mul_mat_q8_0_ref(
        const char * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nblk, const int64_t stride_row_x, const int64_t ld_y, const int M, const int64_t stride_col_dst) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (row >= M) {
        return;
    }
    const block_q8_0 * xr = (const block_q8_0 *) (x + row * stride_row_x);
    const float *      yc = y + col * ld_y;
    float sum = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        float sb = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sb += (float) xr[b].qs[i] * yc[b*32 + i];
        }
        sum += sb * __half2float(__ushort_as_half(*(const unsigned short *) &xr[b].d));
    }
    dst[col * stride_col_dst + row] = sum;
}

#endif // defined(GGML_USE_HIP)

} // namespace q8_f16_wmma

bool ggml_cuda_mul_mat_q8_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    return ggml_cuda_mul_mat_q8_f16_wmma_fused(ctx, src0, src1, dst, dst, nullptr, 0, false);
}

bool ggml_cuda_mul_mat_q8_f16_wmma_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * mm, ggml_tensor * dst, const ggml_tensor * aux, const int epi, const bool dry_run) {
#if defined(GGML_USE_HIP)
    using namespace q8_f16_wmma;
    // 0: off; 1: on with the default minimum of src1 columns; n > 1: on from n columns
    static const int min_cols = [] {
        const char * e = getenv("GGML_CUDA_Q8_F16_WMMA");
        const int    v = e != nullptr ? atoi(e) : 0;
        return v == 1 ? MIN_COLS_DEFAULT : v;
    }();
    if (min_cols <= 0 || src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) || !amd_wmma_available(cc)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_prec_get_acc(mm) == GGML_PREC_F32 ||
        ggml_prec_get_src(mm, 1) == GGML_PREC_F32 || ggml_get_src_scale(mm, 0) != NULL) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src1->ne[0] != K ||
        dst->ne[0] != M || dst->ne[1] != N || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if ((epi != 0) != (aux != nullptr)) {
        return false;
    }
    if (aux != nullptr && (aux->type != GGML_TYPE_F32 || !ggml_are_same_shape(aux, dst) || aux->nb[0] != dst->nb[0] ||
                           aux->nb[1] != dst->nb[1] || (uintptr_t) aux->data % 4 != 0)) {
        return false;
    }
    static const bool no_fusion = [] { const char * e = getenv("GGML_CUDA_Q8_F16_WMMA_FUSE"); return e != nullptr && atoi(e) == 0; }();
    if (epi != 0 && no_fusion) {
        return false;
    }
    // column tiles of at most 128 columns, all of the same width (16 x 1..8): one launch, and the columns past N are
    // the fewest. A second launch for a narrower last tile was measured and is slower than the padding.
    const int64_t gn = (N + 127) / 128;
    const int TT = (int) ((N + 16*gn - 1) / (16*gn));
    const int BN = TT*16;
    // 8 waves (256 rows) per workgroup when the rows allow it: fewer reads of the activations per row
    const int NW = M % 256 == 0 ? 8 : 4;
    const int BM = NW*32;
    const int NT = 32*NW;
    if (N < min_cols || M % BM != 0 || M <= 0 || K % BK != 0 || K < 256 || M / BM > 65535 || gn > 65535 ||
        K / BK > INT32_MAX / (BK*2) || src0->nb[1] > INT32_MAX || dst->nb[1] / 4 > INT32_MAX ||
        src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] % 2 != 0 || (uintptr_t) src0->data % 2 != 0 ||
        src1->nb[0] != 4 || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 || dst->nb[0] != 4 || dst->nb[1] % 4 != 0) {
        return false;
    }

    if (dry_run) {
        return true;
    }

    cudaStream_t stream = ctx.stream();

    static const bool ref = [] { const char * e = getenv("GGML_CUDA_Q8_F16_WMMA_REF"); return e != nullptr && atoi(e) != 0; }();
    if (ref && epi == 0) {
        mul_mat_q8_0_ref<<<dim3((unsigned) ((M + 255) / 256), (unsigned) N, 1), 256, 0, stream>>>(
            (const char *) src0->data, (const float *) src1->data, (float *) dst->data, (int) (K / 32), (int64_t) src0->nb[1],
            (int64_t) (src1->nb[1] / 4), (int) M, (int64_t) (dst->nb[1] / 4));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // converting the activations once for the matmuls that share them (q/k/v, gate/up) was measured: no gain
    const int64_t n_pad = gn * BN;
    ggml_cuda_pool_alloc<char> y_f16_pool(ctx.pool(), (size_t) (n_pad * K * 2 + n_pad * sizeof(float)));
    const char *  y_f16     = y_f16_pool.get();
    const float * inv_scale = (const float *) (y_f16 + n_pad * K * 2);
    f32_to_f16_cols<<<dim3((unsigned) n_pad, 1, 1), 256, 0, stream>>>(
        (const float *) src1->data, (int64_t) (src1->nb[1] / 4), (uint2 *) y_f16, (float *) inv_scale, (int) (K / 4), (int) N);
    CUDA_CHECK(cudaGetLastError());

    using kernel_t = void (*)(const char *, const char *, const float *, float *, const float *, int, int, int, int);
#define Q8F16_ROW(NW, EPI) \
    { mul_mat_q8_0_f16<NW, 2, 1, EPI>, mul_mat_q8_0_f16<NW, 2, 2, EPI>, mul_mat_q8_0_f16<NW, 2, 3, EPI>, mul_mat_q8_0_f16<NW, 2, 4, EPI>, \
      mul_mat_q8_0_f16<NW, 2, 5, EPI>, mul_mat_q8_0_f16<NW, 2, 6, EPI>, mul_mat_q8_0_f16<NW, 2, 7, EPI>, mul_mat_q8_0_f16<NW, 2, 8, EPI> }
    static const kernel_t kernels[3][2][8] = {
        { Q8F16_ROW(4, 0), Q8F16_ROW(8, 0) },
        { Q8F16_ROW(4, 1), Q8F16_ROW(8, 1) },
        { Q8F16_ROW(4, 2), Q8F16_ROW(8, 2) },
    };
#undef Q8F16_ROW
    kernels[epi][NW == 8][TT - 1]<<<dim3((unsigned) gn, (unsigned) (M / BM), 1), NT, (size_t) (BM + BN) * STRIDE, stream>>>(
        (const char *) src0->data, y_f16, inv_scale, (float *) dst->data, aux ? (const float *) aux->data : nullptr,
        (int) (K / BK), (int) src0->nb[1], (int) N, (int) (dst->nb[1] / 4));
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, mm, dst, aux, epi, dry_run);
    return false;
#endif
}

bool ggml_cuda_mul_mat_id_q8_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    using namespace q8_f16_wmma;
    // 0: off; 1: on with the default minimum of columns per expert; n > 1: on from n columns per expert on average.
    // Every workgroup reads and converts the weights of its expert whatever the columns, so with few columns per
    // expert MMQ is faster (160 experts of 512 x 2048, 16 used: equal at 320 tokens, 32 columns per expert).
    static const int min_cols = [] {
        const char * e = getenv("GGML_CUDA_Q8_F16_WMMA_ID");
        const int    v = e != nullptr ? atoi(e) : 0;
        return v == 1 ? MIN_COLS_ID_DEFAULT : v;
    }();
    if (min_cols <= 0 || src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) || !amd_wmma_available(cc)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        ggml_prec_get_acc(dst) == GGML_PREC_F32 || ggml_prec_get_src(dst, 1) == GGML_PREC_F32 || ggml_get_src_scale(dst, 0) != NULL) {
        return false;
    }
    const int64_t K      = src0->ne[0];
    const int64_t M      = src0->ne[1];
    const int64_t E      = src0->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = src1->ne[2];
    const int64_t n_ch   = src1->ne[1];   // 1: the slots of a token share its activations
    const int64_t n_cols = n_tok * n_used;
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || src1->ne[0] != K || (n_ch != 1 && n_ch != n_used) || ids->ne[1] != n_tok ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1) {
        return false;
    }
    const int NW = M % 256 == 0 ? 8 : 4;
    const int BM = NW*32;
    const int NT = 32*NW;
    const int64_t n_tiles = n_cols / ID_BN + E + 1;
    // a short K with many rows (an expert's down projection) is left to MMQ: its workgroups run few chunks for the
    // rows they store, and it measured slower (2048 x 512 at 512 tokens: 2.6 ms against 2.3 ms)
    static const bool any_k = [] { const char * e = getenv("GGML_CUDA_Q8_F16_WMMA_ID_ANY_K"); return e != nullptr && atoi(e) != 0; }();
    if (K < M && !any_k) {
        return false;
    }
    if (n_cols < min_cols * E || n_used < 1 || M % BM != 0 || M <= 0 || K % BK != 0 || K < 256 || M / BM > 65535 ||
        E + 1 > ID_MAX_SPEC || n_tiles > 65535 || n_cols > INT32_MAX / 2 || n_tok >= (1 << 22) || n_used >= (1 << 10) ||
        K / BK > INT32_MAX / (BK*2) || src0->nb[1] > INT32_MAX || dst->nb[1] / 4 > INT32_MAX ||
        src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] % 2 != 0 || src0->nb[2] % 2 != 0 || (uintptr_t) src0->data % 2 != 0 ||
        src1->nb[0] != 4 || src1->nb[1] % 16 != 0 || src1->nb[2] != src1->nb[1] * (size_t) n_ch || (uintptr_t) src1->data % 16 != 0 ||
        dst->nb[0] != 4 || dst->nb[1] % 4 != 0 || dst->nb[2] != dst->nb[1] * (size_t) n_used ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    // the columns sorted by expert: ids_src1 / ids_dst give the source and the dst column of a compact column, tile_spec
    // one range per expert (a tile width of all columns leaves one seam tile and the tiles of the experts)
    const int n_spec = (int) E + 1;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_cols);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_cols);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), n_spec);
    ggml_cuda_pool_alloc<id_tile> tiles(ctx.pool(), n_tiles);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        (int) E, (int) n_tok, (int) n_used, (int) n_ch, (int) n_cols, (int) (ids->nb[1] / sizeof(int32_t)), (int) n_ch,
        /*write_inverse =*/ false, dst->data, (int) M, (int64_t) (dst->nb[1] / 4), (int64_t) (dst->nb[2] / 4), dst->type, stream);
    CUDA_CHECK(cudaGetLastError());
    mul_mat_id_tiles<<<1, 256, 0, stream>>>(tile_spec.get(), n_spec, tiles.get(), (int) n_tiles);
    CUDA_CHECK(cudaGetLastError());

    const int64_t n_src = n_tok * n_ch;
    ggml_cuda_pool_alloc<char> y_f16_pool(ctx.pool(), (size_t) (n_src * K * 2 + n_src * sizeof(float)));
    const char *  y_f16     = y_f16_pool.get();
    const float * inv_scale = (const float *) (y_f16 + n_src * K * 2);
    if (K <= 1024) {
        f32_to_f16_cols_wave<<<dim3((unsigned) ((n_src + 7) / 8), 1, 1), 256, 0, stream>>>(
            (const float *) src1->data, (int64_t) (src1->nb[1] / 4), (uint2 *) y_f16, (float *) inv_scale, (int) (K / 4), (int) n_src);
    } else {
        f32_to_f16_cols<<<dim3((unsigned) n_src, 1, 1), 256, 0, stream>>>(
            (const float *) src1->data, (int64_t) (src1->nb[1] / 4), (uint2 *) y_f16, (float *) inv_scale, (int) (K / 4), (int) n_src);
    }
    CUDA_CHECK(cudaGetLastError());

    const dim3   grid((unsigned) n_tiles, (unsigned) (M / BM), 1);
    const size_t lds = (size_t) (BM + ID_BN) * STRIDE;
    if (NW == 8) {
        mul_mat_id_q8_0_f16<8, 2><<<grid, NT, lds, stream>>>(
            (const char *) src0->data, y_f16, inv_scale, tiles.get(), ids_src1.get(), ids_dst.get(), (float *) dst->data,
            (int) (K / BK), (int) src0->nb[1], (int64_t) src0->nb[2], (int) (dst->nb[1] / 4));
    } else {
        mul_mat_id_q8_0_f16<4, 2><<<grid, NT, lds, stream>>>(
            (const char *) src0->data, y_f16, inv_scale, tiles.get(), ids_src1.get(), ids_dst.get(), (float *) dst->data,
            (int) (K / BK), (int) src0->nb[1], (int64_t) src0->nb[2], (int) (dst->nb[1] / 4));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    return false;
#endif
}
