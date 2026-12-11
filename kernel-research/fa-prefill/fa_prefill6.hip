// Round 6 copy of fa_prefill4.hip with three timing switches for fp_attn4 (kern 1). They change only where the K/V tiles are
// read from; the host data is not rearranged, so with any of them the results are wrong and only `bench` is meaningful
// (the backend port is checked bit for bit by tests/test-flash-attn-indexed-bias):
//   -DFP6_HM=1    K and V addressed head-major, [head][pos][128]
//   -DFP6_VT=1    (with FP6_HM) V read as 64-key tiles already transposed into the kernel's LDS order
//   -DFP6_GRID=1  KV head as the fastest grid dimension
//   ./build6.sh (SUFFIX/DEFS as build4.sh). See kernel-research/prefill/NOTES.md, round 6.
//
// Prototype v4: the kernel as ported (ggml-cuda/fattn-inkling-prefill.cu, fp_attn, kern 0) next to the round-4 rewrite of
// its tile loop (fp_attn4 / fp_flags4, kern 1; ported as fp_attn2 / fp_flags2 behind GGML_CUDA_FATTN_INKLING_PREFILL_V2),
// with fa_prefill3.hip's host harness: double-precision CPU reference, causal mask + relative-position indices.
// 128-query tiles only. See kernel-research/prefill/NOTES.md, round 4.
//
//   ./fa_prefill4 <n_kv> <n_q> [check|bench|both|cmp] [kern=0] [splits=2] [maskmode=causal|random]
//     check: against the reference (n_kv <= 8192); cmp: kern 1 against kern 0, bit for bit; bench: ms per call
//     FA_NOBAND=1 uses the long-KV variant (no band path) at any n_kv
//   ./build4.sh  (SUFFIX=<name> DEFS="-DFA_ABL_...=1" for the timing ablations below; prints VGPRs, scratch, LDS)
//   ./isa4.sh <name> <kernel-regex>  dumps one kernel's ISA into logs/
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// ablations for timing experiments only (results are wrong)
#ifndef FA_ABL_NOWMMA
#define FA_ABL_NOWMMA 0
#endif
#ifndef FA_ABL_NOLDS
#define FA_ABL_NOLDS 0
#endif
#ifndef FA_ABL_NOGLOBAL
#define FA_ABL_NOGLOBAL 0
#endif
#ifndef FA_ABL_NOBARRIER
#define FA_ABL_NOBARRIER 0
#endif
#ifndef FA_ABL_NOSOFT
#define FA_ABL_NOSOFT 0
#endif
#ifndef FA_ABL_FAKEGLOBAL   // registers filled with nonzero halves instead of the K/V loads
#define FA_ABL_FAKEGLOBAL 0
#endif
#ifndef FA_ABL_KWRAP        // K/V tiles are read modulo this many tiles (cache-resident data)
#define FA_ABL_KWRAP 0
#endif
#ifndef FA_ABL_NOROWLD      // no per-tile mask/index row loads (valid for the far tiles of the causal problem only)
#define FA_ABL_NOROWLD 0
#endif
#ifndef FA_ABL_NOS
#define FA_ABL_NOS 0
#endif
#ifndef FA_ABL_NOO
#define FA_ABL_NOO 0
#endif

#ifndef FP6_HM      // round 6 (timing first): K/V addressed head-major, [head][pos][128]
#define FP6_HM 0
#endif
#ifndef FP6_VT      // round 6: the V tile is read as its LDS image (128 rows x 8 chunks of 8 keys), implies FP6_HM addressing
#define FP6_VT 0
#endif
#ifndef FP6_GRID    // round 6: 1 = KV head is the fastest grid dimension (workgroups running together read different heads)
#define FP6_GRID 0
#endif
#ifndef FP_PKREG   // 1: keep the prefetched K tile in registers (as scalars the compiler cannot move into LDS)
#define FP_PKREG 0
#endif
#if FP_PKREG
#define FP_PKSET(dst, v) do { const uint4 x_ = (v); dst[0] = x_.x; dst[1] = x_.y; dst[2] = x_.z; dst[3] = x_.w; } while (0)
#define FP_PKGET(src) make_uint4(src[0], src[1], src[2], src[3])
#else
#define FP_PKSET(dst, v) dst = (v)
#define FP_PKGET(src) (src)
#endif

// ---- kernels as ported ----------------------------------------------------------------------------------------------
constexpr int FP_D = 128, FP_HKV = 8, FP_G = 3, FP_HQ = FP_HKV*FP_G, FP_WAVE = 32;
constexpr int FP_KT = 64, FP_NSUB = FP_KT/16, FP_LA = 2, FP_STEPS = 2, FP_SPLITS = 2;
constexpr int FP_K_LD16 = FP_D*2/16 + 1, FP_V_LD16 = FP_KT*2/16 + 1;     // padded LDS rows (uint4 units)
constexpr int FP_LDS_K = FP_KT*FP_K_LD16, FP_LDS_V = FP_D*FP_V_LD16;
static_assert((FP_LDS_K + FP_LDS_V)*16 <= 65536, "LDS");

typedef __attribute__((ext_vector_type(16))) _Float16 fp_halfx16;
typedef __attribute__((ext_vector_type(8)))  float    fp_floatx8;

static __device__ __forceinline__ fp_halfx16 fp_ld_frag(const uint4 * row, int chunk) {
    union { uint4 u[2]; fp_halfx16 h; } r;
    r.u[0] = row[chunk]; r.u[1] = row[chunk + 1]; return r.h;
}
static __device__ __forceinline__ int fp_vswz(int row) { return (row/8) % 8; }
static __device__ __forceinline__ fp_halfx16 fp_ld_frag_s(const uint4 * row, int chunk, int swz) {
    union { uint4 u[2]; fp_halfx16 h; } r;
    r.u[0] = row[chunk ^ swz]; r.u[1] = row[(chunk + 1) ^ swz]; return r.h;
}
static __device__ __forceinline__ fp_floatx8 fp_wmma(const fp_halfx16 & a, const fp_halfx16 & b, const fp_floatx8 & c) {
#if FA_ABL_NOWMMA      // ablation (timing only): keep the dependency chain, drop the matrix op
    fp_floatx8 r = c; r[0] += (float) a[0]*(float) b[0]; return r;
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);   // lane l holds D[2e + l/16][l%16]
#endif
}
static __device__ __forceinline__ void fp_sched_pipeline() {
    __builtin_amdgcn_sched_group_barrier(0x100, 2*FP_LA, 0);
#pragma unroll
    for (int i = 0; i < FP_D/16 - FP_LA; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
    }
    __builtin_amdgcn_sched_group_barrier(0x008, FP_LA, 0);
}
static __device__ __forceinline__ float fp_bias(half mk, int bin, const float * tbl, int n_bins) {   // fattn_indexed_bias::add
    return (uint32_t) bin < (uint32_t) n_bins ? __half2float(__float2half(__half2float(mk) + tbl[bin])) : __half2float(mk);
}
static __device__ __forceinline__ uint32_t fp_xchg16(uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false); }
static __device__ __forceinline__ float    fp_xchg16(float v)    { return __uint_as_float(fp_xchg16(__float_as_uint(v))); }
static __device__ __forceinline__ uint32_t fp_pack_half2(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half(a)) | ((uint32_t) __half_as_ushort(__float2half(b)) << 16);
}

// q8_0 cache (any position/head strides) -> f16 [pos][head][128]. One thread per 8 consecutive values, so a wave writes
// 512 contiguous bytes (a block per thread with 64 B each was 4x slower: kernel-research/fa-prefill/fa_prefill2.hip, conv_*).
static __global__ void fp_q8_0_to_f16(const char * __restrict__ x, int64_t nb1, int64_t nb2, int n_kv, half * __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;   // index over [pos][head][16 groups of 8]
    if (i >= (int64_t) n_kv*FP_HKV*16) return;
    const int j = i % 16, h = (i/16) % FP_HKV; const int64_t pos = i/(16*FP_HKV);
    const char * blk = x + pos*nb1 + h*nb2 + (j/4)*34;
    const float d = __half2float(*(const half *) blk);
    const uint32_t lo = *(const uint32_t *) (blk + 2 + (j%4)*8);      // 2-byte aligned: unaligned dword loads are full speed on RDNA
    const uint32_t hi = *(const uint32_t *) (blk + 2 + (j%4)*8 + 4);
    union { half2 h2[4]; uint4 u; } o;
    o.h2[0] = __floats2half2_rn(d*(float) (int8_t) (lo),       d*(float) (int8_t) (lo >> 8));
    o.h2[1] = __floats2half2_rn(d*(float) (int8_t) (lo >> 16), d*(float) (int8_t) (lo >> 24));
    o.h2[2] = __floats2half2_rn(d*(float) (int8_t) (hi),       d*(float) (int8_t) (hi >> 8));
    o.h2[3] = __floats2half2_rn(d*(float) (int8_t) (hi >> 16), d*(float) (int8_t) (hi >> 24));
    ((uint4 *) y)[i] = o.u;
}

// the 8 values dc*8..dc*8+7 of one q8_0 row of 128 (4 blocks of 34 B), converted exactly as fp_q8_0_to_f16 does
static __device__ __forceinline__ uint4 fp_q8_ld8(const char * __restrict__ row, int dc) {
    const char * blk = row + (dc/4)*34;
    const float d = __half2float(*(const half *) blk);
    const uint32_t lo = *(const uint32_t *) (blk + 2 + (dc%4)*8);
    const uint32_t hi = *(const uint32_t *) (blk + 2 + (dc%4)*8 + 4);
    union { half2 h2[4]; uint4 u; } o;
    o.h2[0] = __floats2half2_rn(d*(float) (int8_t) (lo),       d*(float) (int8_t) (lo >> 8));
    o.h2[1] = __floats2half2_rn(d*(float) (int8_t) (lo >> 16), d*(float) (int8_t) (lo >> 24));
    o.h2[2] = __floats2half2_rn(d*(float) (int8_t) (hi),       d*(float) (int8_t) (hi >> 8));
    o.h2[3] = __floats2half2_rn(d*(float) (int8_t) (hi >> 16), d*(float) (int8_t) (hi >> 24));
    return o.u;
}

// flags[kt][qt]: 0 gather, 1 per-row constant, 2 constant and all rows -inf, 3 indices affine in k (bin0 - dk) and mask
// constant along each row: the relative-position band (fa_prefill3.hip, kern 78af45cd)
static __global__ void fp_flags(const half * __restrict__ mask, int64_t mask_stride, const int32_t * __restrict__ idx, int n_kv,
        uint8_t * __restrict__ flags) {
    const int kt = blockIdx.x, qt = blockIdx.y, t = threadIdx.x;
    const int r = t/16, q = qt*16 + r, k = kt*FP_KT + (t % 16)*4;
    const int4  bi = *(const int4 *)  (idx  + (int64_t) q*n_kv + k);
    const uint2 mu = *(const uint2 *) (mask + (int64_t) q*mask_stride + k);
    const int   ref_i = idx[(int64_t) q*n_kv + kt*FP_KT];
    const float ref_m = __half2float(mask[(int64_t) q*mask_stride + kt*FP_KT]);
    bool uni = bi.x == ref_i && bi.y == ref_i && bi.z == ref_i && bi.w == ref_i;
    uni = uni && __half2float(__ushort_as_half(mu.x & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.x >> 16)) == ref_m
              && __half2float(__ushort_as_half(mu.y & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.y >> 16)) == ref_m;
    const int dk = k - kt*FP_KT;
    bool aff = bi.x == ref_i - dk && bi.y == ref_i - (dk + 1) && bi.z == ref_i - (dk + 2) && bi.w == ref_i - (dk + 3);
    aff = aff && __half2float(__ushort_as_half(mu.x & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.x >> 16)) == ref_m
              && __half2float(__ushort_as_half(mu.y & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.y >> 16)) == ref_m;
    const bool all_uni = __syncthreads_and(uni);
    const bool all_inf = __syncthreads_and(ref_m == -INFINITY);
    const bool all_aff = __syncthreads_and(aff);
    if (t == 0) flags[(int64_t) kt*gridDim.y + qt] = all_uni ? (all_inf ? 2 : 1) : (all_aff ? 3 : 0);
}

// BAND: the batched, branch-free bias path for flag 0/3 tiles (fa_prefill3.hip). It costs ~3% at n_kv 65536 (more live
// registers on the hot flag-1 path), so it is only compiled into the variant used for short n_kv. Without it, flag 3 tiles
// take the per-element gather, which is exact for any tile.
// Q8: K and V point at the q8_0 cache (kv_pos_stride and kv_head_stride in bytes) and are converted while loading
template <int QT, bool BAND, bool Q8>
__launch_bounds__(QT/16*FP_G*FP_WAVE)
static __global__ void fp_attn(
        const float * __restrict__ Q, int64_t q_stride_q, int64_t q_stride_h,
        const half * __restrict__ K, const half * __restrict__ V, int64_t kv_pos_stride, int64_t kv_head_stride,
        const half * __restrict__ mask, int64_t mask_stride, const int32_t * __restrict__ idx, const float * __restrict__ table, int n_bins,
        const uint8_t * __restrict__ flags, int n_q, int n_kv, int kt_per_split, float scale,
        float * __restrict__ part_O, float2 * __restrict__ part_ml) {
    constexpr int NW = QT/16*FP_G, NT = NW*FP_WAVE;
    constexpr int NVT = FP_KT/4*16;
    constexpr bool ROLES = NT >= 768;
    constexpr int KT0 = ROLES ? NVT : 0, NKT = NT - KT0;
    constexpr int NKLD = (FP_KT*16 + NKT - 1)/NKT;
    constexpr int NVLD = (NVT + NT - 1)/NT;
    constexpr int SUBS = FP_NSUB/FP_STEPS;
    constexpr int LA = QT >= 128 ? FP_LA : 1;
    __shared__ uint4 lds[FP_LDS_K + FP_LDS_V];

    const int tid = threadIdx.x, lane = tid % FP_WAVE, w = tid / FP_WAVE, l16 = lane % 16, hh = lane / 16;
    const int hk = blockIdx.z, split = blockIdx.y, qbase = blockIdx.x*QT;
    const int g = w % FP_G, hq = hk*FP_G + g, q0 = qbase + (w/FP_G)*16, q = q0 + l16;
    const int n_kt = n_kv/FP_KT;
    const int kt_begin = split*kt_per_split, kt_end = min(kt_begin + kt_per_split, n_kt);
    const float   * tbl  = table + (int64_t) q*FP_HQ*n_bins + hq*n_bins;
    const half    * mrow = mask + (int64_t) q*mask_stride;
    const int32_t * irow = idx  + (int64_t) q*n_kv;
    const half * Kh = K + hk*FP_D, * Vh = V + hk*FP_D;
    const char * Kb = (const char *) K + hk*kv_head_stride, * Vb = (const char *) V + hk*kv_head_stride;

    fp_halfx16 Qb[FP_D/16];
    {
        const float4 * qp = (const float4 *) (Q + (int64_t) q*q_stride_q + (int64_t) hq*q_stride_h);
#pragma unroll
        for (int dt = 0; dt < FP_D/16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 x = qp[dt*4 + c];
                Qb[dt][4*c + 0] = (_Float16) (x.x*scale); Qb[dt][4*c + 1] = (_Float16) (x.y*scale);
                Qb[dt][4*c + 2] = (_Float16) (x.z*scale); Qb[dt][4*c + 3] = (_Float16) (x.w*scale);
            }
        }
    }
    fp_floatx8 O[FP_D/16];
#pragma unroll
    for (int dt = 0; dt < FP_D/16; ++dt) O[dt] = (fp_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -1e30f, l = 0.0f;

    const int n_qt = n_q/16;
    typedef typename std::conditional<QT == 32, uint16_t, typename std::conditional<QT == 64, uint32_t, uint64_t>::type>::type flagword_t;
    constexpr flagword_t ALL2 = (flagword_t) 0x0202020202020202ull;
    auto flagword = [&](int kt) { return *(const flagword_t *) (flags + (int64_t) kt*n_qt + qbase/16); };
    flagword_t fw = 0;
    auto next_tile = [&](int kt, flagword_t wd) {
        for (; kt < kt_end; ++kt) {
            if (wd != ALL2) break;
            if (kt + 1 < kt_end) wd = flagword(kt + 1);
        }
        fw = wd;
        return kt;
    };
    auto uni = [](int c, int limit) { return __builtin_amdgcn_readfirstlane(c) < limit; };
    #if FP_PKREG
    uint32_t pk[NKLD][4] = {};
#else
    uint4 pk[NKLD] = {};
#endif
    uint32_t pv[NVLD][4][4] = {};
    half mk_nx = __float2half(0.0f); int bin_nx = -1;
    flagword_t fw_nx = ALL2;
    auto prefetch = [&](int kt) {
        if (kt + 1 < kt_end) fw_nx = flagword(kt + 1);
        int kbase = kt*FP_KT;
        if (FA_ABL_NOROWLD) { mk_nx = __float2half(0.0f); bin_nx = n_bins - 1; } else { mk_nx = mrow[kbase]; bin_nx = irow[kbase]; }
        if (FA_ABL_NOGLOBAL) return;
        if (FA_ABL_FAKEGLOBAL) {
            const uint32_t f = 0x3c003800u ^ ((uint32_t) (tid*7 + kt) & 0x03ff03ffu) ^ ((tid & 1) << 15);   // halves around +-1
#pragma unroll
            for (int i = 0; i < NKLD; ++i) FP_PKSET(pk[i], make_uint4(f, f + i, f ^ 0x80000000u, f + 3));
#pragma unroll
            for (int t = 0; t < NVLD; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) { pv[t][i][0] = f + i; pv[t][i][1] = f ^ 0x8000u; pv[t][i][2] = f + 2*i; pv[t][i][3] = f ^ 0x80000000u; }
            return;
        }
        if (FA_ABL_KWRAP) kbase = (kt % FA_ABL_KWRAP)*FP_KT;
#pragma unroll
        for (int i = 0; i < NKLD; ++i) {
            const int c = tid - KT0 + i*NKT, key = c/16, dc = c % 16;
            if (uni(c, FP_KT*16) && (!ROLES || __builtin_amdgcn_readfirstlane(tid) >= KT0))
                FP_PKSET(pk[i], Q8 ? fp_q8_ld8(Kb + (int64_t) (kbase + key)*kv_pos_stride, dc)
                           : *(const uint4 *) (Kh + (int64_t) (kbase + key)*kv_pos_stride + dc*8));
        }
#pragma unroll
        for (int t = 0; t < NVLD; ++t) {
            const int c = tid + t*NT, dc = c % 16, kg = c/16;
            if (uni(c, FP_KT/4*16)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 x = Q8 ? fp_q8_ld8(Vb + (int64_t) (kbase + kg*4 + i)*kv_pos_stride, dc)
                                       : *(const uint4 *) (Vh + (int64_t) (kbase + kg*4 + i)*kv_pos_stride + dc*8);
                    pv[t][i][0] = x.x; pv[t][i][1] = x.y; pv[t][i][2] = x.z; pv[t][i][3] = x.w;
                }
            }
        }
    };
    auto store_lds = [&]() {
        uint4 * Ks = lds;
#pragma unroll
        for (int i = 0; i < NKLD; ++i) {
            const int c = tid - KT0 + i*NKT, key = c/16, dc = c % 16;
            if (uni(c, FP_KT*16) && (!ROLES || __builtin_amdgcn_readfirstlane(tid) >= KT0)) Ks[key*FP_K_LD16 + dc] = FP_PKGET(pk[i]);
        }
        uint2 * dstv = (uint2 *) (Ks + FP_LDS_K);
#pragma unroll
        for (int t = 0; t < NVLD; ++t) {
            const int c = tid + t*NT, dc = c % 16, kg = c/16;
            if (uni(c, FP_KT/4*16)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t sel = (j & 1) ? 0x07060302u : 0x05040100u;
                    const uint32_t a = __builtin_amdgcn_perm(pv[t][1][j/2], pv[t][0][j/2], sel);
                    const uint32_t b = __builtin_amdgcn_perm(pv[t][3][j/2], pv[t][2][j/2], sel);
                    const int row = dc*8 + j, chunk = (kg/2) ^ fp_vswz(row);
                    dstv[row*(FP_V_LD16*2) + chunk*2 + (kg & 1)] = make_uint2(a, b);
                }
            }
        }
    };

    int kt = next_tile(kt_begin, kt_begin < kt_end ? flagword(kt_begin) : ALL2);
    if (kt < kt_end) prefetch(kt);
    half mk_cur = __float2half(0.0f); int bin_cur = -1; float brow = fp_bias(mk_cur, bin_cur, tbl, n_bins);
    while (kt < kt_end) {
        const int flag = (int) ((fw >> (8*(w/FP_G))) & 0xff);
        const int kbase = kt*FP_KT;
        store_lds();
        const half mk = mk_nx; const int bin = bin_nx;
        if (!FA_ABL_NOBARRIER) __syncthreads();
        const uint4 * Ks = lds, * Vt = lds + FP_LDS_K;
        const int kt_nx = next_tile(kt + 1, fw_nx);
        if (kt_nx < kt_end) prefetch(kt_nx);
        if (flag == 1 && (bin != bin_cur || __half_as_ushort(mk) != __half_as_ushort(mk_cur))) {
            bin_cur = bin; mk_cur = mk; brow = fp_bias(mk, bin, tbl, n_bins);
        }
        if (flag != 2) {
#pragma unroll 1
            for (int step = 0; step < FP_STEPS; ++step) {
                uint32_t bbh[SUBS][4];
                if (BAND && (flag == 0 || flag == 3)) {
                    // issued before the S WMMAs so their latency overlaps the matmul; packed halves (the bias is a half)
                    float bb[SUBS][8]; int bv[SUBS][8]; float mv[SUBS][8];
                    if (flag == 3) {
#pragma unroll
                        for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                            for (int e = 0; e < 8; ++e) { bv[ss][e] = bin - ((step*SUBS + ss)*16 + 2*e + hh); mv[ss][e] = __half2float(mk); }
                    } else {
#pragma unroll
                        for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int k = kbase + (step*SUBS + ss)*16 + 2*e + hh;
                                bv[ss][e] = irow[k]; mv[ss][e] = __half2float(mrow[k]);
                            }
                    }
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const bool valid = (uint32_t) bv[ss][e] < (uint32_t) n_bins;
                            const float tv = tbl[valid ? bv[ss][e] : 0];
                            bb[ss][e] = valid ? __half2float(__float2half(mv[ss][e] + tv)) : mv[ss][e];
                        }
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e2 = 0; e2 < 4; ++e2) bbh[ss][e2] = fp_pack_half2(bb[ss][2*e2], bb[ss][2*e2 + 1]);
                }
                fp_floatx8 s[SUBS];
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss) {
                    const int sub = step*SUBS + ss;
                    const uint4 * kp = Ks + (sub*16 + l16)*FP_K_LD16;
                    fp_halfx16 kf[LA];
#pragma unroll
                    for (int i = 0; i < LA; ++i) kf[i] = FA_ABL_NOLDS ? Qb[i] : fp_ld_frag(kp, 2*i);
                    fp_floatx8 c = (fp_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int dt = 0; dt < FP_D/16; ++dt) {
                        const fp_halfx16 a = kf[dt % LA];
                        if (dt + LA < FP_D/16) kf[dt % LA] = FA_ABL_NOLDS ? Qb[dt + LA] : fp_ld_frag(kp, 2*(dt + LA));
                        if (!FA_ABL_NOS) c = fp_wmma(a, Qb[dt], c);
                    }
                    fp_sched_pipeline();
                    s[ss] = c;
                }
                if (flag == 1) {
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[ss][e] += brow;
                } else if (BAND) {
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[ss][e] += __half2float(__ushort_as_half((unsigned short) (bbh[ss][e/2] >> (16*(e & 1)))));
                } else {
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int k = kbase + (step*SUBS + ss)*16 + 2*e + hh;
                            s[ss][e] += fp_bias(mrow[k], irow[k], tbl, n_bins);
                        }
                }
                float mt = s[0][0];
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) mt = fmaxf(mt, s[ss][e]);
                mt = fmaxf(mt, fp_xchg16(mt));
                const float m_old = m, mn = fmaxf(m, mt), alpha = __expf(m - mn);
                m = mn;
                float ps = 0.0f;
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { const float p = FA_ABL_NOSOFT ? s[ss][e] - mn : __expf(s[ss][e] - mn); s[ss][e] = p; ps += p; }
                l = l*alpha + ps;
                if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
#pragma unroll
                    for (int dt = 0; dt < FP_D/16; ++dt) O[dt] *= alpha;
                }
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss) {
                    const int sub = step*SUBS + ss;
                    uint32_t x[4], y[4];
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) x[e2] = fp_pack_half2(s[ss][2*e2], s[ss][2*e2 + 1]);
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) y[e2] = fp_xchg16(x[e2]);
                    union { uint32_t u[8]; fp_halfx16 h; } r;
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                        const uint32_t a = hh ? y[e2] : x[e2], b = hh ? x[e2] : y[e2];
                        r.u[2*e2]     = (a & 0xffffu) | (b << 16);
                        r.u[2*e2 + 1] = (a >> 16) | (b & 0xffff0000u);
                    }
                    const fp_halfx16 Pb = r.h;
                    const uint4 * vp = Vt + l16*FP_V_LD16;
                    fp_halfx16 vf[LA];
#pragma unroll
                    for (int i = 0; i < LA; ++i) vf[i] = FA_ABL_NOLDS ? Qb[i] : fp_ld_frag_s(vp + i*16*FP_V_LD16, 2*sub, fp_vswz(i*16 + l16));
#pragma unroll
                    for (int dt = 0; dt < FP_D/16; ++dt) {
                        const fp_halfx16 a = vf[dt % LA];
                        if (dt + LA < FP_D/16) vf[dt % LA] = FA_ABL_NOLDS ? Qb[dt + LA] : fp_ld_frag_s(vp + (dt + LA)*16*FP_V_LD16, 2*sub, fp_vswz((dt + LA)*16 + l16));
                        if (!FA_ABL_NOO) O[dt] = fp_wmma(a, Pb, O[dt]);
                    }
                    fp_sched_pipeline();
                }
            }
        }
        if (!FA_ABL_NOBARRIER) __syncthreads();
        kt = kt_nx;
    }

    l += fp_xchg16(l);
    float * op = part_O + (((int64_t) split*FP_HQ + hq)*n_q + q)*FP_D;
#pragma unroll
    for (int dt = 0; dt < FP_D/16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) op[dt*16 + 2*e + hh] = O[dt][e];
    if (hh == 0) part_ml[((int64_t) split*FP_HQ + hq)*n_q + q] = make_float2(m, l);
}


#ifndef FP4_PERM
#define FP4_PERM 1
#endif
// ---- round 4 --------------------------------------------------------------------------------------------------------
// flags as fp_flags, plus bit 2 on class-1 tiles whose 16 (mask, index) row values equal those of key tile kt - 1
// (compared at the first key of each tile, mask by bits): the kernel then keeps its per-row bias without reading either row
static __global__ void fp_flags4(const half * __restrict__ mask, int64_t mask_stride, const int32_t * __restrict__ idx, int n_kv,
        uint8_t * __restrict__ flags) {
    const int kt = blockIdx.x, qt = blockIdx.y, t = threadIdx.x;
    const int r = t/16, q = qt*16 + r, k = kt*FP_KT + (t % 16)*4;
    const int4  bi = *(const int4 *)  (idx  + (int64_t) q*n_kv + k);
    const uint2 mu = *(const uint2 *) (mask + (int64_t) q*mask_stride + k);
    const int   ref_i = idx[(int64_t) q*n_kv + kt*FP_KT];
    const half  ref_h = mask[(int64_t) q*mask_stride + kt*FP_KT];
    const float ref_m = __half2float(ref_h);
    bool uni = bi.x == ref_i && bi.y == ref_i && bi.z == ref_i && bi.w == ref_i;
    uni = uni && __half2float(__ushort_as_half(mu.x & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.x >> 16)) == ref_m
              && __half2float(__ushort_as_half(mu.y & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.y >> 16)) == ref_m;
    const int dk = k - kt*FP_KT;
    bool aff = bi.x == ref_i - dk && bi.y == ref_i - (dk + 1) && bi.z == ref_i - (dk + 2) && bi.w == ref_i - (dk + 3);
    aff = aff && __half2float(__ushort_as_half(mu.x & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.x >> 16)) == ref_m
              && __half2float(__ushort_as_half(mu.y & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.y >> 16)) == ref_m;
    bool same = kt > 0;
    if (same && t % 16 == 0) {
        same = idx[(int64_t) q*n_kv + (kt - 1)*FP_KT] == ref_i &&
               __half_as_ushort(mask[(int64_t) q*mask_stride + (kt - 1)*FP_KT]) == __half_as_ushort(ref_h);
    }
    const bool all_uni  = __syncthreads_and(uni);
    const bool all_inf  = __syncthreads_and(ref_m == -INFINITY);
    const bool all_aff  = __syncthreads_and(aff);
    const bool all_same = __syncthreads_and(same);
    if (t == 0) flags[(int64_t) kt*gridDim.y + qt] = all_uni ? (all_inf ? 2 : (all_same ? 5 : 1)) : (all_aff ? 3 : 0);
}

// experiment: fp_flags4 without workgroup barriers. One wave per (key tile, 16 queries): lane = (row, half of the 64 keys),
// 8 int4 + 4 uint4 loads per lane, wave-level reductions. Same output as fp_flags4.
static __global__ void fp_flags4w(const half * __restrict__ mask, int64_t mask_stride, const int32_t * __restrict__ idx, int n_kv,
        int n_kt, uint8_t * __restrict__ flags) {
    const int qt = blockIdx.y, w = threadIdx.x/32, lane = threadIdx.x % 32, kt = blockIdx.x*8 + w;
    if (__builtin_amdgcn_readfirstlane(kt) >= n_kt) return;
    const int r = lane/2, q = qt*16 + r, k0 = kt*FP_KT, k = k0 + (lane % 2)*32;
    const int32_t * ip = idx + (int64_t) q*n_kv;
    const half * mp = mask + (int64_t) q*mask_stride;
    const int ref_i = ip[k0];
    const uint32_t ref_b = __half_as_ushort(mp[k0]);
    const float ref_m = __half2float(mp[k0]);
    bool uni = true, aff = true, mok = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int4 bi = *(const int4 *) (ip + k + 4*i);
        const int dk = k - k0 + 4*i;
        uni = uni && bi.x == ref_i && bi.y == ref_i && bi.z == ref_i && bi.w == ref_i;
        aff = aff && bi.x == ref_i - dk && bi.y == ref_i - (dk + 1) && bi.z == ref_i - (dk + 2) && bi.w == ref_i - (dk + 3);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 mu = *(const uint4 *) (mp + k + 8*i);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t u = c == 0 ? mu.x : c == 1 ? mu.y : c == 2 ? mu.z : mu.w;
            mok = mok && __half2float(__ushort_as_half(u & 0xffff)) == ref_m && __half2float(__ushort_as_half(u >> 16)) == ref_m;
        }
    }
    bool same = __builtin_amdgcn_readfirstlane(kt) > 0;
    if (same) same = ip[k0 - FP_KT] == ref_i && (uint32_t) __half_as_ushort(mp[k0 - FP_KT]) == ref_b;
    const bool all_uni  = __builtin_amdgcn_ballot_w32(!(uni && mok)) == 0;
    const bool all_aff  = __builtin_amdgcn_ballot_w32(!(aff && mok)) == 0;
    const bool all_inf  = __builtin_amdgcn_ballot_w32(!(ref_m == -INFINITY)) == 0;
    const bool all_same = __builtin_amdgcn_ballot_w32(!same) == 0;
    if (lane == 0) flags[(int64_t) kt*gridDim.y + qt] = all_uni ? (all_inf ? 2 : (all_same ? 5 : 1)) : (all_aff ? 3 : 0);
}

// fp_attn with the tile loop reordered around its memory traffic (same arithmetic in the same order: bit-identical results).
//   * per tile: S for all 64 keys, softmax (2 steps of 32 keys), barrier, O for all 64 keys, barrier. The K tile is free
//     after the first barrier and V after the second, so the next K tile is loaded during the S WMMAs and stored (in place)
//     after barrier 1, the next V tile is loaded during the O WMMAs and stored after barrier 2. In fp_attn both prefetches
//     are held across the whole tile; the register allocator has no room for them, so the K one lands in LDS
//     (load, wait, ds_store in line: +24.5 KB of LDS and a memory round trip in front of the WMMAs).
//   * the (mask, index) row values of a class-1 tile are read only when the flags do not say they repeat (fp_flags4):
//     two gathers of 16 cache lines per wave and tile in fp_attn, none on the far tiles here.
template <int QT, bool BAND>
__launch_bounds__(QT/16*FP_G*FP_WAVE)
static __global__ void fp_attn4(
        const float * __restrict__ Q, int64_t q_stride_q, int64_t q_stride_h,
        const half * __restrict__ K, const half * __restrict__ V,
        const half * __restrict__ mask, int64_t mask_stride, const int32_t * __restrict__ idx, const float * __restrict__ table, int n_bins,
        const uint8_t * __restrict__ flags, int n_q, int n_kv, int kt_per_split, float scale,
        float * __restrict__ part_O, float2 * __restrict__ part_ml) {
    constexpr int NW = QT/16*FP_G, NT = NW*FP_WAVE;
    constexpr int NVT = FP_KT/4*16;
    constexpr bool ROLES = NT >= 768;
    constexpr int KT0 = ROLES ? NVT : 0, NKT = NT - KT0;
    constexpr int NKLD = (FP_KT*16 + NKT - 1)/NKT;
    constexpr int NVLD = (NVT + NT - 1)/NT;
    constexpr int SUBS = FP_NSUB/FP_STEPS;
    constexpr int LA = QT >= 128 ? FP_LA : 1;
    __shared__ uint4 lds[FP_LDS_K + FP_LDS_V];

    const int tid = threadIdx.x, lane = tid % FP_WAVE, w = tid / FP_WAVE, l16 = lane % 16, hh = lane / 16;
    const int hk = FP6_GRID ? blockIdx.x : blockIdx.z, split = blockIdx.y, qbase = (FP6_GRID ? blockIdx.z : blockIdx.x)*QT;
    const int g = w % FP_G, hq = hk*FP_G + g, q0 = qbase + (w/FP_G)*16, q = q0 + l16;
    const int n_kt = n_kv/FP_KT;
    const int kt_begin = split*kt_per_split, kt_end = min(kt_begin + kt_per_split, n_kt);
    const float   * tbl  = table + (int64_t) q*FP_HQ*n_bins + hq*n_bins;
    const half    * mrow = mask + (int64_t) q*mask_stride;
    const int32_t * irow = idx  + (int64_t) q*n_kv;
    constexpr int KVS = FP6_HM ? FP_D : FP_HKV*FP_D;        // K and V are f16 [pos][head][128], or [head][pos][128] (FP6_HM)
    const half * Kh = K + (FP6_HM ? (int64_t) hk*n_kv*FP_D : (int64_t) hk*FP_D), * Vh = V + (FP6_HM ? (int64_t) hk*n_kv*FP_D : (int64_t) hk*FP_D);

    fp_halfx16 Qb[FP_D/16];
    {
        const float4 * qp = (const float4 *) (Q + (int64_t) q*q_stride_q + (int64_t) hq*q_stride_h);
#pragma unroll
        for (int dt = 0; dt < FP_D/16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 x = qp[dt*4 + c];
                Qb[dt][4*c + 0] = (_Float16) (x.x*scale); Qb[dt][4*c + 1] = (_Float16) (x.y*scale);
                Qb[dt][4*c + 2] = (_Float16) (x.z*scale); Qb[dt][4*c + 3] = (_Float16) (x.w*scale);
            }
        }
    }
    fp_floatx8 O[FP_D/16];
#pragma unroll
    for (int dt = 0; dt < FP_D/16; ++dt) O[dt] = (fp_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -1e30f, l = 0.0f;

    const int n_qt = n_q/16;
    typedef typename std::conditional<QT == 32, uint16_t, typename std::conditional<QT == 64, uint32_t, uint64_t>::type>::type flagword_t;
    constexpr flagword_t ALL2 = (flagword_t) 0x0202020202020202ull;
    auto flagword = [&](int kt) { return *(const flagword_t *) (flags + (int64_t) kt*n_qt + qbase/16); };
    flagword_t fw = 0;
    auto next_tile = [&](int kt, flagword_t wd) {
        for (; kt < kt_end; ++kt) {
            if (wd != ALL2) break;
            if (kt + 1 < kt_end) wd = flagword(kt + 1);
        }
        fw = wd;
        return kt;
    };
    auto uni = [](int c, int limit) { return __builtin_amdgcn_readfirstlane(c) < limit; };
    // the staging registers are locals of one phase (the K ones of the S WMMAs, the V ones of the O WMMAs): loads and
    // stores are unconditional so that nothing is carried around the tile loop
    constexpr int NVLD2 = (FP_KT*16 + NT - 1)/NT;   // FP6_VT: the V tile is 1024 uint4 in LDS order
    typedef uint32_t pk_t[NKLD][4];
#if FP6_VT
    typedef uint32_t pv_t[NVLD2][4];
#else
    typedef uint32_t pv_t[NVLD][4][4];
#endif
    // thread c0 (K role) holds chunk dc of keys key0 + i*NKT/16; thread tid (V role) chunk dc of the 4 keys of group kg
    static_assert(NKT % 16 == 0 && NT % 16 == 0, "tile roles");
    const int c0 = tid - KT0, kkey0 = c0/16, kdc = c0 % 16, vdc = tid % 16, vkg0 = tid/16;
    const int klds0 = kkey0*FP_K_LD16 + kdc;
    const bool k_role = !ROLES || __builtin_amdgcn_readfirstlane(tid) >= KT0;
    auto load_k = [&](int kt, pk_t & pk) {
        if (FA_ABL_KWRAP) kt %= FA_ABL_KWRAP;
        if (FA_ABL_NOGLOBAL) return;
        const uint4 * kp = (const uint4 *) (Kh + (int64_t) kt*(FP_KT*KVS) + kkey0*KVS + kdc*8);
#pragma unroll
        for (int i = 0; i < NKLD; ++i) {
            if (k_role && uni(c0 + i*NKT, FP_KT*16)) {
                const uint4 x = kp[i*(NKT/16)*(KVS/8)];
                pk[i][0] = x.x; pk[i][1] = x.y; pk[i][2] = x.z; pk[i][3] = x.w;
            }
        }
    };
    auto load_v = [&](int kt, pv_t & pv) {
        if (FA_ABL_KWRAP) kt %= FA_ABL_KWRAP;
        if (FA_ABL_NOGLOBAL) return;
#if FP6_VT
        const uint4 * vp = (const uint4 *) (Vh + (int64_t) kt*(FP_KT*FP_D)) + tid;
#pragma unroll
        for (int t = 0; t < NVLD2; ++t) {
            if (uni(tid + t*NT, FP_KT*16)) {
                const uint4 x = vp[t*NT];
                pv[t][0] = x.x; pv[t][1] = x.y; pv[t][2] = x.z; pv[t][3] = x.w;
            }
        }
#else
        const uint4 * vp = (const uint4 *) (Vh + (int64_t) kt*(FP_KT*KVS) + vkg0*4*KVS + vdc*8);
#pragma unroll
        for (int t = 0; t < NVLD; ++t) {
            if (uni(tid + t*NT, NVT)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 x = vp[(t*(NT/16)*4 + i)*(KVS/8)];
                    pv[t][i][0] = x.x; pv[t][i][1] = x.y; pv[t][i][2] = x.z; pv[t][i][3] = x.w;
                }
            }
        }
#endif
    };
    auto store_k = [&](const pk_t & pk) {
#pragma unroll
        for (int i = 0; i < NKLD; ++i) {
            if (k_role && uni(c0 + i*NKT, FP_KT*16))
                lds[klds0 + i*(NKT/16)*FP_K_LD16] = make_uint4(pk[i][0], pk[i][1], pk[i][2], pk[i][3]);
        }
    };
    auto store_v = [&](const pv_t & pv) {
#if FP6_VT
#pragma unroll
        for (int t = 0; t < NVLD2; ++t) {
            const int e = tid + t*NT, row = e/8, c = e % 8;
            if (uni(e, FP_KT*16)) lds[FP_LDS_K + row*FP_V_LD16 + (c ^ fp_vswz(row))] = make_uint4(pv[t][0], pv[t][1], pv[t][2], pv[t][3]);
        }
#else
        uint2 * dstv = (uint2 *) (lds + FP_LDS_K);
#pragma unroll
        for (int t = 0; t < NVLD; ++t) {
            const int kg = vkg0 + t*(NT/16);
            if (uni(tid + t*NT, NVT)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t sel = (j & 1) ? 0x07060302u : 0x05040100u;
                    const uint32_t a = __builtin_amdgcn_perm(pv[t][1][j/2], pv[t][0][j/2], sel);
                    const uint32_t b = __builtin_amdgcn_perm(pv[t][3][j/2], pv[t][2][j/2], sel);
                    const int row = vdc*8 + j, chunk = (kg/2) ^ fp_vswz(row);
                    dstv[row*(FP_V_LD16*2) + chunk*2 + (kg & 1)] = make_uint2(a, b);
                }
            }
        }
#endif
    };

    int kt = next_tile(kt_begin, kt_begin < kt_end ? flagword(kt_begin) : ALL2);
    flagword_t fw_nx = ALL2;
    if (kt < kt_end) {
        if (kt + 1 < kt_end) fw_nx = flagword(kt + 1);
        pk_t pk; pv_t pv;
        load_k(kt, pk); load_v(kt, pv); store_k(pk); store_v(pv);
    }
    __syncthreads();
    half mk_cur = __float2half(0.0f); int bin_cur = -1; float brow = fp_bias(mk_cur, bin_cur, tbl, n_bins);
    int have = -2;      // key tile whose row values (mk_cur, bin_cur) hold
    const uint4 * Ks = lds, * Vt = lds + FP_LDS_K;
    // V^T fragment (rows dt*16 + l16, keys sub*16..+15): fp_ld_frag_s(row, 2*sub, fp_vswz(dt*16 + l16)) with the swizzle
    // (2*dt + l16/8) % 8 split into its lane bit and a constant, so that all 32 fragments of a tile share two address registers
    const uint4 * vp0 = Vt + l16*FP_V_LD16 + (l16 >> 3), * vp1 = Vt + l16*FP_V_LD16 + ((l16 >> 3) ^ 1);
    const uint32_t sel_lo = hh ? 0x01000504u : 0x05040100u, sel_hi = hh ? 0x03020706u : 0x07060302u;
    auto ld_v = [&](int dt, int sub) {
        const int o = dt*16*FP_V_LD16 + 2*(sub ^ (dt % 4));
        union { uint4 u[2]; fp_halfx16 h; } r; r.u[0] = vp0[o]; r.u[1] = vp1[o]; return r.h;
    };
    while (kt < kt_end) {
        const int flagx = (int) ((fw >> (8*(w/FP_G))) & 0xff), flag = flagx & 3;
        const int kbase = kt*FP_KT;
        const int kt_nx = next_tile(kt + 1, fw_nx);
        if (kt_nx + 1 < kt_end) fw_nx = flagword(kt_nx + 1);
        const int kt_ld = min(kt_nx, kt_end - 1);       // after the last tile: a load and a store nobody reads
        pk_t pk = {}; load_k(kt_ld, pk);
        if (flag == 1 || (BAND && flag == 3)) {
            if (!((flagx & 4) && have == kt - 1)) {
                const half mk = mrow[kbase]; const int bin = irow[kbase];
                if (bin != bin_cur || __half_as_ushort(mk) != __half_as_ushort(mk_cur)) {
                    bin_cur = bin; mk_cur = mk; brow = fp_bias(mk, bin, tbl, n_bins);
                }
            }
            have = kt;
        }
        uint32_t ph[FP_NSUB][4];        // P as packed halves
        float alpha[FP_STEPS]; bool resc[FP_STEPS];
        if (flag != 2) {
#pragma unroll
            for (int step = 0; step < FP_STEPS; ++step) {
                uint32_t bbh[SUBS][4];
                if (BAND && (flag == 0 || flag == 3)) {
                    float bb[SUBS][8]; int bv[SUBS][8]; float mv[SUBS][8];
                    if (flag == 3) {
#pragma unroll
                        for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                            for (int e = 0; e < 8; ++e) { bv[ss][e] = bin_cur - ((step*SUBS + ss)*16 + 2*e + hh); mv[ss][e] = __half2float(mk_cur); }
                    } else {
#pragma unroll
                        for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int k = kbase + (step*SUBS + ss)*16 + 2*e + hh;
                                bv[ss][e] = irow[k]; mv[ss][e] = __half2float(mrow[k]);
                            }
                    }
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const bool valid = (uint32_t) bv[ss][e] < (uint32_t) n_bins;
                            const float tv = tbl[valid ? bv[ss][e] : 0];
                            bb[ss][e] = valid ? __half2float(__float2half(mv[ss][e] + tv)) : mv[ss][e];
                        }
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e2 = 0; e2 < 4; ++e2) bbh[ss][e2] = fp_pack_half2(bb[ss][2*e2], bb[ss][2*e2 + 1]);
                }
                fp_floatx8 s[SUBS];
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss) {
                    const int sub = step*SUBS + ss;
                    const uint4 * kp = Ks + (sub*16 + l16)*FP_K_LD16;
                    fp_halfx16 kf[LA];
#pragma unroll
                    for (int i = 0; i < LA; ++i) kf[i] = FA_ABL_NOLDS ? Qb[i] : fp_ld_frag(kp, 2*i);
                    fp_floatx8 c = (fp_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int dt = 0; dt < FP_D/16; ++dt) {
                        const fp_halfx16 a = kf[dt % LA];
                        if (dt + LA < FP_D/16) kf[dt % LA] = FA_ABL_NOLDS ? Qb[dt + LA] : fp_ld_frag(kp, 2*(dt + LA));
                        c = fp_wmma(a, Qb[dt], c);
                    }
                    fp_sched_pipeline();
                    s[ss] = c;
                }
                if (flag == 1) {
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[ss][e] += brow;
                } else if (BAND) {
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[ss][e] += __half2float(__ushort_as_half((unsigned short) (bbh[ss][e/2] >> (16*(e & 1)))));
                } else {
#pragma unroll
                    for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int k = kbase + (step*SUBS + ss)*16 + 2*e + hh;
                            s[ss][e] += fp_bias(mrow[k], irow[k], tbl, n_bins);
                        }
                }
                float mt = s[0][0];
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) mt = fmaxf(mt, s[ss][e]);
                mt = fmaxf(mt, fp_xchg16(mt));
                const float m_old = m, mn = fmaxf(m, mt);
                alpha[step] = __expf(m - mn);
                m = mn;
                float ps = 0.0f;
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { const float p = FA_ABL_NOSOFT ? s[ss][e] - mn : __expf(s[ss][e] - mn); s[ss][e] = p; ps += p; }
                l = l*alpha[step] + ps;
                resc[step] = __builtin_amdgcn_ballot_w32(mn != m_old) != 0;
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss)
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) ph[step*SUBS + ss][e2] = fp_pack_half2(s[ss][2*e2], s[ss][2*e2 + 1]);
            }
        }
        if (!FA_ABL_NOBARRIER) __syncthreads();        // every wave is done with the K tile
        store_k(pk);
        pv_t pv = {}; load_v(kt_ld, pv);
        if (flag != 2) {
#pragma unroll
            for (int step = 0; step < FP_STEPS; ++step) {
                if (resc[step]) {
#pragma unroll
                    for (int dt = 0; dt < FP_D/16; ++dt) O[dt] *= alpha[step];
                }
#pragma unroll
                for (int ss = 0; ss < SUBS; ++ss) {
                    const int sub = step*SUBS + ss;
                    // P^T fragment: lane (hh, q) needs the halves of keys 0..15 in order; it holds keys 4*e2 + hh and
                    // 4*e2 + 2 + hh in ph[e2], its partner lane the other two: one byte permute per dword
                    union { uint32_t u[8]; fp_halfx16 h; } r;
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                        const uint32_t x = ph[sub][e2], y = fp_xchg16(x);
#if FP4_PERM
                        r.u[2*e2]     = __builtin_amdgcn_perm(y, x, sel_lo);
                        r.u[2*e2 + 1] = __builtin_amdgcn_perm(y, x, sel_hi);
#else
                        const uint32_t a = hh ? y : x, b = hh ? x : y;
                        r.u[2*e2]     = (a & 0xffffu) | (b << 16);
                        r.u[2*e2 + 1] = (a >> 16) | (b & 0xffff0000u);
#endif
                    }
                    const fp_halfx16 Pb = r.h;
                    fp_halfx16 vf[LA];
#pragma unroll
                    for (int i = 0; i < LA; ++i) vf[i] = FA_ABL_NOLDS ? Qb[i] : ld_v(i, sub);
#pragma unroll
                    for (int dt = 0; dt < FP_D/16; ++dt) {
                        const fp_halfx16 a = vf[dt % LA];
                        if (dt + LA < FP_D/16) vf[dt % LA] = FA_ABL_NOLDS ? Qb[dt + LA] : ld_v(dt + LA, sub);
                        O[dt] = fp_wmma(a, Pb, O[dt]);
                    }
                    fp_sched_pipeline();
                }
            }
        }
        if (!FA_ABL_NOBARRIER) __syncthreads();        // every wave is done with the V tile
        store_v(pv);
        kt = kt_nx;
    }

    l += fp_xchg16(l);
    float * op = part_O + (((int64_t) split*FP_HQ + hq)*n_q + q)*FP_D;
#pragma unroll
    for (int dt = 0; dt < FP_D/16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) op[dt*16 + 2*e + hh] = O[dt][e];
    if (hh == 0) part_ml[((int64_t) split*FP_HQ + hq)*n_q + q] = make_float2(m, l);
}

// combine the KV splits, add the sink, normalize; grid (n_q, HQ), block D; dst [n_q][HQ][D]
static __global__ void fp_combine(const float * __restrict__ part_O, const float2 * __restrict__ part_ml, const float * __restrict__ sinks,
        int splits, int n_q, float * __restrict__ out) {
    const int q = blockIdx.x, hq = blockIdx.y, d = threadIdx.x;
    float M = sinks ? sinks[hq] : -1e30f;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part_ml[((int64_t) s*FP_HQ + hq)*n_q + q].x);
    float L = sinks ? __expf(sinks[hq] - M) : 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float2 ml = part_ml[((int64_t) s*FP_HQ + hq)*n_q + q];
        const float wgt = __expf(ml.x - M);
        L += ml.y*wgt; acc += part_O[(((int64_t) s*FP_HQ + hq)*n_q + q)*FP_D + d]*wgt;
    }
    out[((int64_t) q*FP_HQ + hq)*FP_D + d] = acc/L;
}

constexpr int D = FP_D, HKV = FP_HKV, G = FP_G, HQ = FP_HQ, KT = FP_KT;

// ---- host -----------------------------------------------------------------------------------------------------------
struct Problem {
    int n_kv, n_q, n_bins, extent;
    float scale;
    std::vector<float> Q, table, sinks;
    std::vector<__half> K, V, mask;
    std::vector<int32_t> idx;
    int64_t kv_pos_stride;
};

static Problem make_problem(int n_kv, int n_q, const std::string & maskmode, bool invalid_bins, bool nonzero_sinks) {
    Problem P; P.n_kv = n_kv; P.n_q = n_q; P.extent = 1024; P.n_bins = P.extent + 1; P.scale = 1.0f/sqrtf((float) D);
    P.kv_pos_stride = (int64_t) HKV*D;
    std::mt19937 rng(1234); std::normal_distribution<float> nd(0.0f, 1.0f); std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    P.K.resize((size_t) n_kv*P.kv_pos_stride); P.V.resize(P.K.size());
    for (size_t i = 0; i < P.K.size(); ++i) { P.K[i] = __float2half(nd(rng)); P.V[i] = __float2half(nd(rng)); }
    P.Q.resize((size_t) n_q*HQ*D); for (auto & x : P.Q) x = nd(rng);
    P.table.resize((size_t) n_q*HQ*P.n_bins); for (auto & x : P.table) x = 0.5f*nd(rng);
    P.sinks.assign(HQ, 0.0f); if (nonzero_sinks) for (auto & x : P.sinks) x = nd(rng);
    P.mask.resize((size_t) n_q*n_kv); P.idx.resize((size_t) n_q*n_kv);
    for (int i = 0; i < n_q; ++i) {
        const int64_t qpos = n_kv - n_q + i;
        for (int k = 0; k < n_kv; ++k) {
            const int64_t dist = qpos - k;
            bool masked = maskmode == "causal" ? k > qpos : (ud(rng) < 0.3f);
            P.mask[(size_t) i*n_kv + k] = __float2half(masked ? -INFINITY : 0.0f);
            // llama_kv_cache::set_input_relative_pos: distance in [0, extent) -> distance, else extent (a valid bin)
            int bin = dist >= 0 && dist < P.extent ? (int) dist : P.extent;
            if (invalid_bins && dist >= 0 && dist < P.extent && (i*7 + k) % 23 == 0) bin = ((i + k) & 1) ? -1 : P.n_bins + 5;
            P.idx[(size_t) i*n_kv + k] = bin;
        }
    }
    return P;
}

// double-precision reference of the op as defined above
static void reference(const Problem & P, std::vector<double> & ref) {
    ref.assign((size_t) P.n_q*HQ*D, 0.0);
    auto work = [&](int hq) {
        const int hk = hq/G;
        std::vector<double> s(P.n_kv), kf(P.n_kv*D);
        for (int k = 0; k < P.n_kv; ++k) for (int d = 0; d < D; ++d) kf[(size_t) k*D + d] = __half2float(P.K[(size_t) k*P.kv_pos_stride + hk*D + d]);
        for (int q = 0; q < P.n_q; ++q) {
            const float * qv = P.Q.data() + ((size_t) q*HQ + hq)*D;
            double M = P.sinks[hq];
            for (int k = 0; k < P.n_kv; ++k) {
                double dot = 0; for (int d = 0; d < D; ++d) dot += (double) qv[d]*kf[(size_t) k*D + d];
                const __half mk = P.mask[(size_t) q*P.n_kv + k]; const int bin = P.idx[(size_t) q*P.n_kv + k];
                const float b = (uint32_t) bin < (uint32_t) P.n_bins
                    ? __half2float(__float2half(__half2float(mk) + P.table[((size_t) q*HQ + hq)*P.n_bins + bin])) : __half2float(mk);
                s[k] = P.scale*dot + (double) b; M = std::max(M, s[k]);
            }
            double L = std::exp(P.sinks[hq] - M); std::vector<double> o(D, 0.0);
            for (int k = 0; k < P.n_kv; ++k) {
                if (s[k] == -INFINITY) continue;
                const double p = std::exp(s[k] - M); L += p;
                const __half * vr = P.V.data() + (size_t) k*P.kv_pos_stride + hk*D;
                for (int d = 0; d < D; ++d) o[d] += p*__half2float(vr[d]);
            }
            for (int d = 0; d < D; ++d) ref[((size_t) q*HQ + hq)*D + d] = o[d]/L;
        }
    };
    std::vector<std::thread> th; for (int hq = 0; hq < HQ; ++hq) th.emplace_back(work, hq); for (auto & t : th) t.join();
}

struct Dev {
    float *Q, *table, *sinks, *part_O, *out; __half *K, *V, *mask; int32_t *idx; uint8_t *flags; float2 *part_ml;
    int max_splits;
};

static Dev upload(const Problem & P, int max_splits) {
    Dev d; d.max_splits = max_splits;
    CHECK(hipMalloc(&d.Q, P.Q.size()*4)); CHECK(hipMalloc(&d.table, P.table.size()*4)); CHECK(hipMalloc(&d.sinks, HQ*4));
    CHECK(hipMalloc(&d.K, P.K.size()*2)); CHECK(hipMalloc(&d.V, P.V.size()*2)); CHECK(hipMalloc(&d.mask, P.mask.size()*2));
    CHECK(hipMalloc(&d.idx, P.idx.size()*4)); CHECK(hipMalloc(&d.flags, (size_t) (P.n_q/16)*(P.n_kv/KT)));
    CHECK(hipMalloc(&d.part_O, (size_t) max_splits*HQ*P.n_q*D*4)); CHECK(hipMalloc(&d.part_ml, (size_t) max_splits*HQ*P.n_q*8));
    CHECK(hipMalloc(&d.out, (size_t) P.n_q*HQ*D*4));
    CHECK(hipMemcpy(d.Q, P.Q.data(), P.Q.size()*4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(d.table, P.table.data(), P.table.size()*4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.sinks, P.sinks.data(), HQ*4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.K, P.K.data(), P.K.size()*2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(d.V, P.V.data(), P.V.size()*2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.mask, P.mask.data(), P.mask.size()*2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(d.idx, P.idx.data(), P.idx.size()*4, hipMemcpyHostToDevice));
    return d;
}
static void release(Dev & d) {
    hipFree(d.Q); hipFree(d.table); hipFree(d.sinks); hipFree(d.K); hipFree(d.V); hipFree(d.mask); hipFree(d.idx); hipFree(d.flags);
    hipFree(d.part_O); hipFree(d.part_ml); hipFree(d.out);
}

static int g_kern = 0;   // 0: fp_attn as ported; >0: round-4 variants
static void launch_qt(int qt, const Problem & P, const Dev & d, int splits, bool with_flags) {
    const int n_kt = P.n_kv/KT, kps = (n_kt + splits - 1)/splits;
    if (with_flags && g_kern == 0) fp_flags<<<dim3(n_kt, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, d.flags);
    const bool band = P.n_kv <= 16384 && !getenv("FA_NOBAND");
    if (qt != 128) { printf("unsupported qt %d\n", qt); exit(1); }
    if (g_kern == 0) {
        if (band) fp_attn<128, true, false><<<dim3(P.n_q/qt, splits, HKV), qt/16*G*FP_WAVE>>>(d.Q, HQ*D, D, d.K, d.V, P.kv_pos_stride, 0, d.mask, P.n_kv, d.idx,
                d.table, P.n_bins, d.flags, P.n_q, P.n_kv, kps, P.scale, d.part_O, d.part_ml);
        else      fp_attn<128, false, false><<<dim3(P.n_q/qt, splits, HKV), qt/16*G*FP_WAVE>>>(d.Q, HQ*D, D, d.K, d.V, P.kv_pos_stride, 0, d.mask, P.n_kv, d.idx,
                d.table, P.n_bins, d.flags, P.n_q, P.n_kv, kps, P.scale, d.part_O, d.part_ml);
    }
    if (g_kern == 1) {
        static const bool flagsw = getenv("FA_FLAGSW") != nullptr;
        if (with_flags && flagsw) fp_flags4w<<<dim3((n_kt + 7)/8, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, n_kt, d.flags);
        else if (with_flags) fp_flags4<<<dim3(n_kt, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, d.flags);
        if (band) fp_attn4<128, true><<<(FP6_GRID ? dim3(HKV, splits, P.n_q/qt) : dim3(P.n_q/qt, splits, HKV)), qt/16*G*FP_WAVE>>>(d.Q, HQ*D, D, d.K, d.V, d.mask, P.n_kv, d.idx,
                d.table, P.n_bins, d.flags, P.n_q, P.n_kv, kps, P.scale, d.part_O, d.part_ml);
        else      fp_attn4<128, false><<<(FP6_GRID ? dim3(HKV, splits, P.n_q/qt) : dim3(P.n_q/qt, splits, HKV)), qt/16*G*FP_WAVE>>>(d.Q, HQ*D, D, d.K, d.V, d.mask, P.n_kv, d.idx,
                d.table, P.n_bins, d.flags, P.n_q, P.n_kv, kps, P.scale, d.part_O, d.part_ml);
    }
    fp_combine<<<dim3(P.n_q, HQ), D>>>(d.part_O, d.part_ml, d.sinks, splits, P.n_q, d.out);
}

static void check(const Problem & P, const Dev & d, int qt, int splits, const std::vector<double> & ref, const char * label) {
    launch_qt(qt, P, d, splits, true); CHECK(hipDeviceSynchronize());
    std::vector<float> out((size_t) P.n_q*HQ*D); CHECK(hipMemcpy(out.data(), d.out, out.size()*4, hipMemcpyDeviceToHost));
    double max_abs = 0, max_ref = 0, max_rel = 0, sum_sq = 0, sum_ref_sq = 0; size_t worst = 0; int nan = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) { ++nan; continue; }
        const double e = std::fabs(out[i] - ref[i]); max_ref = std::max(max_ref, std::fabs(ref[i]));
        if (e > max_abs) { max_abs = e; worst = i; }
        sum_sq += e*e; sum_ref_sq += ref[i]*ref[i];
        if (std::fabs(ref[i]) > 1e-2) max_rel = std::max(max_rel, e/std::fabs(ref[i]));
    }
    // error over the bias-heavy rows: the last 16 queries (near-diagonal tiles with the gather path)
    double near_abs = 0;
    for (size_t i = (size_t) (P.n_q - 16)*HQ*D; i < out.size(); ++i) if (std::isfinite(out[i])) near_abs = std::max(near_abs, std::fabs(out[i] - ref[i]));
    printf("  [%s] qt %d splits %d: max|err| %.3g (max|ref| %.3g, rel-to-max %.2e), rms rel %.2e, max rel (|ref|>1e-2) %.2e, "
           "last-16-queries max|err| %.3g, non-finite %d, worst at q %zu h %zu d %zu\n",
           label, qt, splits, max_abs, max_ref, max_abs/max_ref, std::sqrt(sum_sq/sum_ref_sq), max_rel, near_abs, nan,
           worst/(HQ*D), (worst/D) % HQ, worst % D);
}

static void bench(const Problem & P, const Dev & d, int qt, int splits) {
    hipEvent_t a, b; CHECK(hipEventCreate(&a)); CHECK(hipEventCreate(&b));
    auto time_it = [&](auto fn, int reps) { for (int w = 0; w < 2; ++w) fn(); CHECK(hipDeviceSynchronize());
        CHECK(hipEventRecord(a)); for (int r = 0; r < reps; ++r) fn(); CHECK(hipEventRecord(b)); CHECK(hipEventSynchronize(b));
        float ms; CHECK(hipEventElapsedTime(&ms, a, b)); return ms/reps; };
    const int reps = P.n_kv >= 65536 ? 10 : (P.n_kv <= 4096 ? 100 : 20);
    const float ms_all   = time_it([&] { launch_qt(qt, P, d, splits, true); }, reps);
    const float ms_main  = time_it([&] { launch_qt(qt, P, d, splits, false); }, reps);
    const int n_kt = P.n_kv/KT;
    const float ms_flags = time_it([&] { if (g_kern == 0) fp_flags<<<dim3(n_kt, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, d.flags);
                                         else if (getenv("FA_FLAGSW")) fp_flags4w<<<dim3((n_kt + 7)/8, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, n_kt, d.flags);
                                         else fp_flags4<<<dim3(n_kt, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, d.flags); }, reps);
    const double flops = 4.0*HQ*P.n_q*(double) P.n_kv*D;
    const double kv_bytes = 2.0*P.n_kv*P.kv_pos_stride*2;
    printf("  qt %3d splits %d: total %8.3f ms (flags %.3f, attn+combine %.3f) | attn+combine %.2f TFLOPS, unique K/V %.1f GB/s; "
           "with flags %.2f TFLOPS\n", qt, splits, ms_all, ms_flags, ms_main, flops/(ms_main*1e-3)/1e12, kv_bytes/(ms_main*1e-3)/1e9,
           flops/(ms_all*1e-3)/1e12);
}

int main(int argc, char ** argv) {
    const int n_kv = argc > 1 ? atoi(argv[1]) : 4096;
    const int n_q  = argc > 2 ? atoi(argv[2]) : 512;
    const std::string mode = argc > 3 ? argv[3] : "both";
    g_kern = argc > 4 ? atoi(argv[4]) : 0;
    const int splits = argc > 5 ? atoi(argv[5]) : 2;
    const std::string maskmode = argc > 6 ? argv[6] : "causal";
    const int qt = 128;
    if (n_kv % KT != 0 || n_q % qt != 0) { printf("need n_kv %% %d == 0 and n_q %% %d == 0\n", KT, qt); return 1; }
    const bool do_check = mode == "check" || mode == "both", do_bench = mode == "bench" || mode == "both";
    if (do_check && n_kv > 8192) { printf("check only up to n_kv 8192 (CPU reference)\n"); return 1; }
    printf("fa_prefill4: kern %d, n_kv %d, n_q %d, mask %s\n", g_kern, n_kv, n_q, maskmode.c_str());
    const int max_splits = 8;
    if (do_check) {
        for (int variant = 0; variant < 2; ++variant) {
            Problem P = make_problem(n_kv, n_q, maskmode, variant == 1, variant == 1);
            std::vector<double> ref; reference(P, ref);
            Dev d = upload(P, max_splits);
            const char * label = variant == 0 ? "clean bins, zero sinks" : "invalid bins + nonzero sinks";
            for (int sp : {1, 2, 3}) check(P, d, qt, sp, ref, label);
            release(d);
        }
    }
    if (mode == "cmp") {      // bitwise comparison of kernel g_kern against fp_attn (kern 0)
        for (int variant = 0; variant < 2; ++variant) {
            Problem P = make_problem(n_kv, n_q, maskmode, variant == 1, variant == 1);
            Dev d = upload(P, max_splits);
            const int kern = g_kern;
            std::vector<float> o0((size_t) P.n_q*HQ*D), o1(o0.size());
            for (int sp : {1, 2, 3}) {
                g_kern = 0;    launch_qt(qt, P, d, sp, true); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(o0.data(), d.out, o0.size()*4, hipMemcpyDeviceToHost));
                g_kern = kern; launch_qt(qt, P, d, sp, true); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(o1.data(), d.out, o1.size()*4, hipMemcpyDeviceToHost));
                size_t ndiff = 0; double maxd = 0;
                for (size_t i = 0; i < o0.size(); ++i) if (memcmp(&o0[i], &o1[i], 4) != 0) { ++ndiff; maxd = std::max(maxd, (double) std::fabs(o0[i] - o1[i])); }
                printf("  [cmp variant %d] splits %d: %zu of %zu values differ from kern 0 (max |diff| %.3g)\n", variant, sp, ndiff, o0.size(), maxd);
            }
            {   // the two flag scans must agree byte for byte
                const int n_kt = P.n_kv/KT; const size_t nf = (size_t) n_kt*(P.n_q/16);
                std::vector<uint8_t> f0(nf), f1(nf);
                fp_flags4<<<dim3(n_kt, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, d.flags);
                CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(f0.data(), d.flags, nf, hipMemcpyDeviceToHost));
                CHECK(hipMemset(d.flags, 0xee, nf));
                fp_flags4w<<<dim3((n_kt + 7)/8, P.n_q/16), 256>>>(d.mask, P.n_kv, d.idx, P.n_kv, n_kt, d.flags);
                CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(f1.data(), d.flags, nf, hipMemcpyDeviceToHost));
                size_t nd = 0, hist[8] = {0}; for (size_t i = 0; i < nf; ++i) { nd += f0[i] != f1[i]; hist[f0[i] & 7]++; }
                printf("  [cmp variant %d] flags: %zu of %zu differ between fp_flags4 and fp_flags4w; classes 0/1/2/3/5: %zu/%zu/%zu/%zu/%zu\n",
                       variant, nd, nf, hist[0], hist[1], hist[2], hist[3], hist[5]);
            }
            release(d);
        }
    }
    if (do_bench) {
        Problem P = make_problem(n_kv, n_q, maskmode, false, false);
        Dev d = upload(P, max_splits);
        bench(P, d, qt, splits);
        release(d);
    }
    return 0;
}
