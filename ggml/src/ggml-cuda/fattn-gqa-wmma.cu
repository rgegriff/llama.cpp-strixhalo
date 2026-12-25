#include "common-arch.cuh"
#include "common-context.cuh"
#include "fattn-gqa-wmma.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>

// Attention over several queries (prompt batches, verify batches) for models with many query heads per K/V head (GQA
// ratio 4, 8 or 16), head size 128, an f16 K/V cache and no bias other than the mask, on the fp16 WMMA of RDNA3 (wave32).
// GGML_CUDA_FATTN_GQA_WMMA=1 turns it on (default off), GGML_CUDA_FATTN_GQA_WMMA_SPLITS=<n> forces the K/V split count.
// Flash-attention-2 with one workgroup of 16 waves per (256 / ratio queries, K/V head, K/V split) and one wave per
// (16 queries, query head): a pass over the keys of a K/V head serves 256 query rows, where the generic WMMA kernel
// serves 64 (8 queries x 8 heads). The tile loop is that of the Inkling 2 prefill kernel (fattn-inkling-prefill.cu,
// fp_attn2): per 64-key tile S for all keys, the online softmax in 2 steps of 32 keys, O for all keys; the next K tile
// is loaded during the S WMMAs and the next V tile during the O WMMAs. S and O accumulate in f32; Q, K, V and P are fp16.
// The mask is read per (16-query, 64-key) tile from a flag: per element, one value per query, nothing (all zero), or
// the tile is skipped (all -inf).

#if defined(GGML_USE_HIP)

namespace {

constexpr int GQ_D = 128, GQ_WAVE = 32, GQ_NW = 16, GQ_NT = GQ_NW*GQ_WAVE;
constexpr int GQ_KT = 64, GQ_NSUB = GQ_KT/16, GQ_LA = 2, GQ_STEPS = 2, GQ_SUBS = GQ_NSUB/GQ_STEPS;
constexpr int GQ_K_LD16 = GQ_D*2/16 + 1, GQ_V_LD16 = GQ_KT*2/16 + 1;     // padded LDS rows (uint4 units)
constexpr int GQ_LDS_K = GQ_KT*GQ_K_LD16, GQ_LDS_V = GQ_D*GQ_V_LD16;
constexpr int GQ_NVT = GQ_KT/4*16;                                        // threads that load the V tile
static_assert((GQ_LDS_K + GQ_LDS_V)*16 <= 65536, "LDS");
static_assert(GQ_KT*16 == 2*GQ_NT && GQ_NVT <= GQ_NT, "tile loads per thread");

typedef __attribute__((ext_vector_type(16))) _Float16 gq_halfx16;
typedef __attribute__((ext_vector_type(8)))  float    gq_floatx8;

static __device__ __forceinline__ gq_halfx16 gq_ld_frag(const uint4 * row, int chunk) {
    union { uint4 u[2]; gq_halfx16 h; } r; r.u[0] = row[chunk]; r.u[1] = row[chunk + 1]; return r.h;
}
static __device__ __forceinline__ int gq_vswz(int row) { return (row/8) % 8; }
static __device__ __forceinline__ gq_floatx8 gq_wmma(const gq_halfx16 & a, const gq_halfx16 & b, const gq_floatx8 & c) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);   // lane l holds D[2e + l/16][l%16]
#else
    GGML_UNUSED_VARS(a, b);
    NO_DEVICE_CODE;
    return c;
#endif
}
static __device__ __forceinline__ void gq_sched_pipeline() {
    __builtin_amdgcn_sched_group_barrier(0x100, 2*GQ_LA, 0);
#pragma unroll
    for (int i = 0; i < GQ_D/16 - GQ_LA; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
    }
    __builtin_amdgcn_sched_group_barrier(0x008, GQ_LA, 0);
}
static __device__ __forceinline__ uint32_t gq_xchg16(uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false); }
static __device__ __forceinline__ float    gq_xchg16(float v)    { return __uint_as_float(gq_xchg16(__float_as_uint(v))); }
static __device__ __forceinline__ uint32_t gq_pack_half2(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half(a)) | ((uint32_t) __half_as_ushort(__float2half(b)) << 16);
}

// flags[kt*n_qg + qt] for key tile kt and the 16 queries of group qt (the queries past n_q repeat the last one): 2 every
// mask value is -inf, 3 every value is zero, 1 every query has one value for the tile, 0 otherwise.
// grid (n_kt, n_qg = ceil(n_q / 16)), 256 threads.
static __global__ void gq_flags(const half * __restrict__ mask, int64_t mask_stride, int n_q, uint8_t * __restrict__ flags) {
    const int kt = blockIdx.x, qt = blockIdx.y, t = threadIdx.x;
    const int q = min(qt*16 + t/16, n_q - 1), k = kt*GQ_KT + (t % 16)*4;
    const uint2 mu    = *(const uint2 *) (mask + (int64_t) q*mask_stride + k);
    const float ref_m = __half2float(mask[(int64_t) q*mask_stride + kt*GQ_KT]);
    const bool  uni   = __half2float(__ushort_as_half(mu.x & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.x >> 16)) == ref_m &&
                        __half2float(__ushort_as_half(mu.y & 0xffff)) == ref_m && __half2float(__ushort_as_half(mu.y >> 16)) == ref_m;
    const bool all_uni  = __syncthreads_and(uni);
    const bool all_inf  = __syncthreads_and(ref_m == -INFINITY);
    const bool all_zero = __syncthreads_and(ref_m == 0.0f);
    if (t == 0) {
        flags[(int64_t) kt*gridDim.y + qt] = all_uni ? (all_inf ? 2 : (all_zero ? 3 : 1)) : 0;
    }
}

// Q: f32 [n_q][HQ][128] by strides (floats); K, V: f16, key k of head h at + k*kv_stride_k + h*kv_stride_h bytes;
// mask: f16 [n_q][n_kv] (mask_stride halves per query); part_O [split][HQ][n_q][128], part_ml [split][HQ][n_q] (max, sum).
// G query heads per K/V head, QT = 256/G queries per workgroup; grid (n_q/QT, splits, K/V heads).
template <int G>
__launch_bounds__(GQ_NT)
static __global__ void gq_attn(
        const float * __restrict__ Q, int64_t q_stride_q, int64_t q_stride_h,
        const char * __restrict__ K, const char * __restrict__ V, int64_t kv_stride_k, int64_t kv_stride_h,
        const half * __restrict__ mask, int64_t mask_stride, const uint8_t * __restrict__ flags,
        int n_q, int n_kv, int n_hq, int kt_per_split, float scale,
        float * __restrict__ part_O, float2 * __restrict__ part_ml) {
    constexpr int QT = 256/G, NQG = QT/16;
    static_assert(NQG*G == GQ_NW, "one wave per (16 queries, query head)");
    __shared__ uint4 lds[GQ_LDS_K + GQ_LDS_V];

    const int tid = threadIdx.x, lane = tid % GQ_WAVE, w = tid / GQ_WAVE, l16 = lane % 16, hh = lane / 16;
    const int hk = blockIdx.z, split = blockIdx.y, qbase = blockIdx.x*QT;
    // the queries past n_q (a last tile that is not full) repeat the last one and store nothing
    const int g = w % G, qg = w / G, hq = hk*G + g, q_out = qbase + qg*16 + l16, q = min(q_out, n_q - 1);
    const int n_qg = (n_q + 15)/16, fg = min(qbase/16 + qg, n_qg - 1);
    const int n_kt = n_kv/GQ_KT;
    const int kt_begin = split*kt_per_split, kt_end = min(kt_begin + kt_per_split, n_kt);
    const half * mrow = mask + (int64_t) q*mask_stride;
    const char * Kh = K + (int64_t) hk*kv_stride_h, * Vh = V + (int64_t) hk*kv_stride_h;

    gq_halfx16 Qb[GQ_D/16];
    {
        const float4 * qp = (const float4 *) (Q + (int64_t) q*q_stride_q + (int64_t) hq*q_stride_h);
#pragma unroll
        for (int dt = 0; dt < GQ_D/16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 x = qp[dt*4 + c];
                Qb[dt][4*c + 0] = (_Float16) (x.x*scale); Qb[dt][4*c + 1] = (_Float16) (x.y*scale);
                Qb[dt][4*c + 2] = (_Float16) (x.z*scale); Qb[dt][4*c + 3] = (_Float16) (x.w*scale);
            }
        }
    }
    gq_floatx8 O[GQ_D/16];
#pragma unroll
    for (int dt = 0; dt < GQ_D/16; ++dt) O[dt] = (gq_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -1e30f, l = 0.0f;

    // the flags of the workgroup's query groups for key tile kt, one byte each
    auto flagword = [&](int kt) {
        uint32_t wd = 0;
#pragma unroll
        for (int i = 0; i < NQG; ++i) wd |= (uint32_t) flags[(int64_t) kt*n_qg + min(qbase/16 + i, n_qg - 1)] << (8*i);
        return wd;
    };
    // tiles that every query group of the workgroup skips
    static_assert(NQG <= 4, "one flag word");
    constexpr uint32_t ALL2 = NQG == 4 ? 0x02020202u : NQG == 2 ? 0x0202u : 0x02u;
    auto skip = [&](int kt) { return flagword(kt) == ALL2; };
    auto next_tile = [&](int kt) {
        while (kt < kt_end && skip(kt)) ++kt;
        return kt;
    };
    auto uni = [](int c, int limit) { return __builtin_amdgcn_readfirstlane(c) < limit; };

    // thread tid holds chunk kdc (16 bytes) of keys kkey0 and kkey0 + 32; the first GQ_NVT threads chunk vdc of the 4 keys
    // of group vkg0
    typedef uint32_t pk_t[2][4]; typedef uint32_t pv_t[4][4];
    const int kkey0 = tid/16, kdc = tid % 16, vdc = tid % 16, vkg0 = tid/16;
    const int klds0 = kkey0*GQ_K_LD16 + kdc;
    auto load_k = [&](int kt, pk_t & pk) {
        const char * kp = Kh + ((int64_t) kt*GQ_KT + kkey0)*kv_stride_k + kdc*16;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 x = *(const uint4 *) (kp + (int64_t) i*(GQ_NT/16)*kv_stride_k);
            pk[i][0] = x.x; pk[i][1] = x.y; pk[i][2] = x.z; pk[i][3] = x.w;
        }
    };
    auto load_v = [&](int kt, pv_t & pv) {
        if (uni(tid, GQ_NVT)) {
            const char * vp = Vh + ((int64_t) kt*GQ_KT + vkg0*4)*kv_stride_k + vdc*16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x = *(const uint4 *) (vp + (int64_t) i*kv_stride_k);
                pv[i][0] = x.x; pv[i][1] = x.y; pv[i][2] = x.z; pv[i][3] = x.w;
            }
        }
    };
    auto store_k = [&](const pk_t & pk) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            lds[klds0 + i*(GQ_NT/16)*GQ_K_LD16] = make_uint4(pk[i][0], pk[i][1], pk[i][2], pk[i][3]);
        }
    };
    // V is stored transposed (row = dimension, 64 keys), the chunks of a row swizzled against LDS bank conflicts
    auto store_v = [&](const pv_t & pv) {
        uint2 * dstv = (uint2 *) (lds + GQ_LDS_K);
        if (uni(tid, GQ_NVT)) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sel = (j & 1) ? 0x07060302u : 0x05040100u;
                const uint32_t a = __builtin_amdgcn_perm(pv[1][j/2], pv[0][j/2], sel);
                const uint32_t b = __builtin_amdgcn_perm(pv[3][j/2], pv[2][j/2], sel);
                const int row = vdc*8 + j, chunk = (vkg0/2) ^ gq_vswz(row);
                dstv[row*(GQ_V_LD16*2) + chunk*2 + (vkg0 & 1)] = make_uint2(a, b);
            }
        }
    };

    int kt = next_tile(kt_begin);
    if (kt < kt_end) {
        pk_t pk; pv_t pv = {};
        load_k(kt, pk); load_v(kt, pv); store_k(pk); store_v(pv);
    }
    __syncthreads();
    const uint4 * Ks = lds, * Vt = lds + GQ_LDS_K;
    // V^T fragment (rows dt*16 + l16, keys sub*16..+15): the swizzle (2*dt + l16/8) % 8 split into its lane bit and a
    // constant, so that all 32 fragments of a tile share two address registers
    const uint4 * vp0 = Vt + l16*GQ_V_LD16 + (l16 >> 3), * vp1 = Vt + l16*GQ_V_LD16 + ((l16 >> 3) ^ 1);
    const uint32_t sel_lo = hh ? 0x01000504u : 0x05040100u, sel_hi = hh ? 0x03020706u : 0x07060302u;
    auto ld_v = [&](int dt, int sub) {
        const int o = dt*16*GQ_V_LD16 + 2*(sub ^ (dt % 4));
        union { uint4 u[2]; gq_halfx16 h; } r; r.u[0] = vp0[o]; r.u[1] = vp1[o]; return r.h;
    };
    while (kt < kt_end) {
        const int flag  = flags[(int64_t) kt*n_qg + fg];
        const int kbase = kt*GQ_KT;
        const int kt_nx = next_tile(kt + 1);
        const int kt_ld = min(kt_nx, kt_end - 1);       // after the last tile: a load and a store nobody reads
        pk_t pk; load_k(kt_ld, pk);
        uint32_t ph[GQ_NSUB][4];        // P as packed halves
        float alpha[GQ_STEPS]; bool resc[GQ_STEPS];
        if (flag != 2) {
            const float brow = flag == 1 ? __half2float(mrow[kbase]) : 0.0f;
#pragma unroll
            for (int step = 0; step < GQ_STEPS; ++step) {
                gq_floatx8 s[GQ_SUBS];
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss) {
                    const int sub = step*GQ_SUBS + ss;
                    const uint4 * kp = Ks + (sub*16 + l16)*GQ_K_LD16;
                    gq_halfx16 kf[GQ_LA];
#pragma unroll
                    for (int i = 0; i < GQ_LA; ++i) kf[i] = gq_ld_frag(kp, 2*i);
                    gq_floatx8 c = (gq_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int dt = 0; dt < GQ_D/16; ++dt) {
                        const gq_halfx16 a = kf[dt % GQ_LA];
                        if (dt + GQ_LA < GQ_D/16) kf[dt % GQ_LA] = gq_ld_frag(kp, 2*(dt + GQ_LA));
                        c = gq_wmma(a, Qb[dt], c);
                    }
                    gq_sched_pipeline();
                    s[ss] = c;
                }
                if (flag == 1) {
#pragma unroll
                    for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[ss][e] += brow;
                } else if (flag == 0) {
#pragma unroll
                    for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int k = kbase + (step*GQ_SUBS + ss)*16 + 2*e + hh;
                            s[ss][e] += __half2float(mrow[k]);
                        }
                }
                float mt = s[0][0];
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) mt = fmaxf(mt, s[ss][e]);
                mt = fmaxf(mt, gq_xchg16(mt));
                const float m_old = m, mn = fmaxf(m, mt);
                alpha[step] = __expf(m - mn);
                m = mn;
                float ps = 0.0f;
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { const float p = __expf(s[ss][e] - mn); s[ss][e] = p; ps += p; }
                l = l*alpha[step] + ps;
                resc[step] = __builtin_amdgcn_ballot_w32(mn != m_old) != 0;
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) ph[step*GQ_SUBS + ss][e2] = gq_pack_half2(s[ss][2*e2], s[ss][2*e2 + 1]);
            }
        }
        __syncthreads();        // every wave is done with the K tile
        store_k(pk);
        pv_t pv = {}; load_v(kt_ld, pv);
        if (flag != 2) {
#pragma unroll
            for (int step = 0; step < GQ_STEPS; ++step) {
                if (resc[step]) {
#pragma unroll
                    for (int dt = 0; dt < GQ_D/16; ++dt) O[dt] *= alpha[step];
                }
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss) {
                    const int sub = step*GQ_SUBS + ss;
                    // P^T fragment: lane (hh, q) needs the halves of keys 0..15 in order; it holds keys 4*e2 + hh and
                    // 4*e2 + 2 + hh in ph[e2], its partner lane the other two: one byte permute per dword
                    union { uint32_t u[8]; gq_halfx16 h; } r;
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                        const uint32_t x = ph[sub][e2], y = gq_xchg16(x);
                        r.u[2*e2]     = __builtin_amdgcn_perm(y, x, sel_lo);
                        r.u[2*e2 + 1] = __builtin_amdgcn_perm(y, x, sel_hi);
                    }
                    const gq_halfx16 Pb = r.h;
                    gq_halfx16 vf[GQ_LA];
#pragma unroll
                    for (int i = 0; i < GQ_LA; ++i) vf[i] = ld_v(i, sub);
#pragma unroll
                    for (int dt = 0; dt < GQ_D/16; ++dt) {
                        const gq_halfx16 a = vf[dt % GQ_LA];
                        if (dt + GQ_LA < GQ_D/16) vf[dt % GQ_LA] = ld_v(dt + GQ_LA, sub);
                        O[dt] = gq_wmma(a, Pb, O[dt]);
                    }
                    gq_sched_pipeline();
                }
            }
        }
        __syncthreads();        // every wave is done with the V tile
        store_v(pv);
        kt = kt_nx;
    }

    l += gq_xchg16(l);
    if (q_out < n_q) {
        float * op = part_O + (((int64_t) split*n_hq + hq)*n_q + q)*GQ_D;
#pragma unroll
        for (int dt = 0; dt < GQ_D/16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) op[dt*16 + 2*e + hh] = O[dt][e];
        if (hh == 0) part_ml[((int64_t) split*n_hq + hq)*n_q + q] = make_float2(m, l);
    }
}

// combine the K/V splits and normalize; grid (n_q, HQ), block 128; dst [n_q][HQ][128]
static __global__ void gq_combine(const float * __restrict__ part_O, const float2 * __restrict__ part_ml, int splits, int n_q,
        float * __restrict__ out) {
    const int q = blockIdx.x, hq = blockIdx.y, d = threadIdx.x, n_hq = gridDim.y;
    float M = -1e30f;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part_ml[((int64_t) s*n_hq + hq)*n_q + q].x);
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float2 ml = part_ml[((int64_t) s*n_hq + hq)*n_q + q];
        const float wgt = __expf(ml.x - M);
        L += ml.y*wgt; acc += part_O[(((int64_t) s*n_hq + hq)*n_q + q)*GQ_D + d]*wgt;
    }
    out[((int64_t) q*n_hq + hq)*GQ_D + d] = acc == 0.0f && L == 0.0f ? 0.0f : acc/L; // zeros for a fully masked query, as ggml-cpu
}

// ---- few queries (decode, the verify batches of speculative decoding), any number of query heads per K/V head ----
// GGML_CUDA_FATTN_GQA_SMALL=1 (default off; 2: also 17 queries and more, in query tiles). The tile loop is gq_attn's, the columns are not: a workgroup serves the
// qt_size queries of a query tile for all gqa query heads of its K/V head, as gqa*qt_size <= 256 columns
// (column = head*qt_size + query) packed 16 to a wave. Only the ceil(columns / 16) waves that hold columns run the WMMAs
// and the softmax, all 16 waves load the K and V tiles: every K/V row is read once per (query tile, K/V head) whatever
// the ratio, and 1 query of ratio 6 costs the arithmetic of one wave, 8 queries that of three.

// flags[kt*n_qt + qt] for key tile kt and the queries of query tile qt: 2 every mask value is -inf, 3 every value is
// zero, 1 every query has one value for the tile, 0 otherwise. grid (n_kt, n_qt), GQ_KT threads (one per key).
static __global__ void gq_small_flags(const half * __restrict__ mask, int64_t mask_stride, int n_q, int qt_size, uint8_t * __restrict__ flags) {
    const int kt = blockIdx.x, qt = blockIdx.y, t = threadIdx.x;
    const int q0 = qt*qt_size, q1 = min(q0 + qt_size, n_q);
    bool uni = true, inf = true, zero = true;
    for (int q = q0; q < q1; ++q) {     // at most 256 queries
        const half * row  = mask + (int64_t) q*mask_stride + (int64_t) kt*GQ_KT;
        const float ref_m = __half2float(row[0]), x = __half2float(row[t]);
        uni = uni && x == ref_m; inf = inf && x == -INFINITY; zero = zero && x == 0.0f;
    }
    const bool all_uni  = __syncthreads_and(uni);
    const bool all_inf  = __syncthreads_and(inf);
    const bool all_zero = __syncthreads_and(zero);
    if (t == 0) {
        flags[(int64_t) kt*gridDim.y + qt] = all_inf ? 2 : (all_zero ? 3 : (all_uni ? 1 : 0));
    }
}

// Arguments as gq_attn; gqa query heads per K/V head, qt_size queries per workgroup (gqa*qt_size <= 256);
// grid (query tiles, splits, K/V heads). Every loop over the keys ends at kt_end.
__launch_bounds__(GQ_NT)
static __global__ void gq_small(
        const float * __restrict__ Q, int64_t q_stride_q, int64_t q_stride_h,
        const char * __restrict__ K, const char * __restrict__ V, int64_t kv_stride_k, int64_t kv_stride_h,
        const half * __restrict__ mask, int64_t mask_stride, const uint8_t * __restrict__ flags,
        int n_q, int qt_size, int gqa, int n_kv, int n_hq, int kt_per_split, float scale,
        float * __restrict__ part_O, float2 * __restrict__ part_ml) {
    __shared__ uint4 lds[GQ_LDS_K + GQ_LDS_V];

    const int tid = threadIdx.x, lane = tid % GQ_WAVE, w = tid / GQ_WAVE, l16 = lane % 16, hh = lane / 16;
    const int hk = blockIdx.z, split = blockIdx.y, qt = blockIdx.x, n_qt = gridDim.x, qbase = qt*qt_size;
    const int n_col = gqa*qt_size;
    // the waves past the last column only load tiles; the columns past the last one of a wave and the queries past n_q
    // (a last query tile that is not full) repeat a valid one and store nothing
    const bool comp  = __builtin_amdgcn_readfirstlane(w) < (n_col + 15)/16;
    const int  col   = w*16 + l16, colc = min(col, n_col - 1);
    const int  hq    = hk*gqa + colc/qt_size, q_out = qbase + colc % qt_size, q = min(q_out, n_q - 1);
    const bool store = col < n_col && q_out < n_q;
    const int n_kt = n_kv/GQ_KT;
    const int kt_begin = split*kt_per_split, kt_end = min(kt_begin + kt_per_split, n_kt);
    const half * mrow = mask + (int64_t) q*mask_stride;
    const char * Kh = K + (int64_t) hk*kv_stride_h, * Vh = V + (int64_t) hk*kv_stride_h;

    gq_halfx16 Qb[GQ_D/16];
    {
        const float4 * qp = (const float4 *) (Q + (int64_t) q*q_stride_q + (int64_t) hq*q_stride_h);
#pragma unroll
        for (int dt = 0; dt < GQ_D/16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 x = qp[dt*4 + c];
                Qb[dt][4*c + 0] = (_Float16) (x.x*scale); Qb[dt][4*c + 1] = (_Float16) (x.y*scale);
                Qb[dt][4*c + 2] = (_Float16) (x.z*scale); Qb[dt][4*c + 3] = (_Float16) (x.w*scale);
            }
        }
    }
    gq_floatx8 O[GQ_D/16];
#pragma unroll
    for (int dt = 0; dt < GQ_D/16; ++dt) O[dt] = (gq_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -1e30f, l = 0.0f;

    // one flag per (key tile, workgroup), the same value in every lane: the key loop is scalar
    auto flag_at = [&](int kt) { return (int) __builtin_amdgcn_readfirstlane((uint32_t) flags[(int64_t) kt*n_qt + qt]); };
    auto next_tile = [&](int kt) {
        while (kt < kt_end && flag_at(kt) == 2) ++kt;
        return kt;
    };
    auto uni = [](int c, int limit) { return __builtin_amdgcn_readfirstlane(c) < limit; };

    // thread tid holds chunk kdc (16 bytes) of keys kkey0 and kkey0 + 32; the first GQ_NVT threads chunk vdc of the 4 keys
    // of group vkg0
    typedef uint32_t pk_t[2][4]; typedef uint32_t pv_t[4][4];
    const int kkey0 = tid/16, kdc = tid % 16, vdc = tid % 16, vkg0 = tid/16;
    const int klds0 = kkey0*GQ_K_LD16 + kdc;
    auto load_k = [&](int kt, pk_t & pk) {
        const char * kp = Kh + ((int64_t) kt*GQ_KT + kkey0)*kv_stride_k + kdc*16;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 x = *(const uint4 *) (kp + (int64_t) i*(GQ_NT/16)*kv_stride_k);
            pk[i][0] = x.x; pk[i][1] = x.y; pk[i][2] = x.z; pk[i][3] = x.w;
        }
    };
    auto load_v = [&](int kt, pv_t & pv) {
        if (uni(tid, GQ_NVT)) {
            const char * vp = Vh + ((int64_t) kt*GQ_KT + vkg0*4)*kv_stride_k + vdc*16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x = *(const uint4 *) (vp + (int64_t) i*kv_stride_k);
                pv[i][0] = x.x; pv[i][1] = x.y; pv[i][2] = x.z; pv[i][3] = x.w;
            }
        }
    };
    auto store_k = [&](const pk_t & pk) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            lds[klds0 + i*(GQ_NT/16)*GQ_K_LD16] = make_uint4(pk[i][0], pk[i][1], pk[i][2], pk[i][3]);
        }
    };
    // V is stored transposed (row = dimension, 64 keys), the chunks of a row swizzled against LDS bank conflicts
    auto store_v = [&](const pv_t & pv) {
        uint2 * dstv = (uint2 *) (lds + GQ_LDS_K);
        if (uni(tid, GQ_NVT)) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sel = (j & 1) ? 0x07060302u : 0x05040100u;
                const uint32_t a = __builtin_amdgcn_perm(pv[1][j/2], pv[0][j/2], sel);
                const uint32_t b = __builtin_amdgcn_perm(pv[3][j/2], pv[2][j/2], sel);
                const int row = vdc*8 + j, chunk = (vkg0/2) ^ gq_vswz(row);
                dstv[row*(GQ_V_LD16*2) + chunk*2 + (vkg0 & 1)] = make_uint2(a, b);
            }
        }
    };

    int kt = next_tile(kt_begin);
    if (kt < kt_end) {
        pk_t pk; pv_t pv = {};
        load_k(kt, pk); load_v(kt, pv); store_k(pk); store_v(pv);
    }
    __syncthreads();
    const uint4 * Ks = lds, * Vt = lds + GQ_LDS_K;
    const uint4 * vp0 = Vt + l16*GQ_V_LD16 + (l16 >> 3), * vp1 = Vt + l16*GQ_V_LD16 + ((l16 >> 3) ^ 1);
    const uint32_t sel_lo = hh ? 0x01000504u : 0x05040100u, sel_hi = hh ? 0x03020706u : 0x07060302u;
    auto ld_v = [&](int dt, int sub) {
        const int o = dt*16*GQ_V_LD16 + 2*(sub ^ (dt % 4));
        union { uint4 u[2]; gq_halfx16 h; } r; r.u[0] = vp0[o]; r.u[1] = vp1[o]; return r.h;
    };
    while (kt < kt_end) {       // kt grows by at least 1 per pass
        const int  flag  = flag_at(kt);
        const bool work  = comp && flag != 2;
        const int  kbase = kt*GQ_KT;
        const int  kt_nx = next_tile(kt + 1);
        const int  kt_ld = min(kt_nx, kt_end - 1);      // after the last tile: a load and a store nobody reads
        pk_t pk; load_k(kt_ld, pk);
        uint32_t ph[GQ_NSUB][4];        // P as packed halves
        float alpha[GQ_STEPS]; bool resc[GQ_STEPS];
        if (work) {
            const float brow = flag == 1 ? __half2float(mrow[kbase]) : 0.0f;
#pragma unroll
            for (int step = 0; step < GQ_STEPS; ++step) {
                gq_floatx8 s[GQ_SUBS];
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss) {
                    const int sub = step*GQ_SUBS + ss;
                    const uint4 * kp = Ks + (sub*16 + l16)*GQ_K_LD16;
                    gq_halfx16 kf[GQ_LA];
#pragma unroll
                    for (int i = 0; i < GQ_LA; ++i) kf[i] = gq_ld_frag(kp, 2*i);
                    gq_floatx8 c = (gq_floatx8) {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int dt = 0; dt < GQ_D/16; ++dt) {
                        const gq_halfx16 a = kf[dt % GQ_LA];
                        if (dt + GQ_LA < GQ_D/16) kf[dt % GQ_LA] = gq_ld_frag(kp, 2*(dt + GQ_LA));
                        c = gq_wmma(a, Qb[dt], c);
                    }
                    gq_sched_pipeline();
                    s[ss] = c;
                }
                if (flag == 1) {
#pragma unroll
                    for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[ss][e] += brow;
                } else if (flag == 0) {
#pragma unroll
                    for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int k = kbase + (step*GQ_SUBS + ss)*16 + 2*e + hh;
                            s[ss][e] += __half2float(mrow[k]);
                        }
                }
                float mt = s[0][0];
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) mt = fmaxf(mt, s[ss][e]);
                mt = fmaxf(mt, gq_xchg16(mt));
                const float m_old = m, mn = fmaxf(m, mt);
                alpha[step] = __expf(m - mn);
                m = mn;
                float ps = 0.0f;
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { const float p = __expf(s[ss][e] - mn); s[ss][e] = p; ps += p; }
                l = l*alpha[step] + ps;
                resc[step] = __builtin_amdgcn_ballot_w32(mn != m_old) != 0;
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss)
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) ph[step*GQ_SUBS + ss][e2] = gq_pack_half2(s[ss][2*e2], s[ss][2*e2 + 1]);
            }
        }
        __syncthreads();        // every wave is done with the K tile
        store_k(pk);
        pv_t pv = {}; load_v(kt_ld, pv);
        if (work) {
#pragma unroll
            for (int step = 0; step < GQ_STEPS; ++step) {
                if (resc[step]) {
#pragma unroll
                    for (int dt = 0; dt < GQ_D/16; ++dt) O[dt] *= alpha[step];
                }
#pragma unroll
                for (int ss = 0; ss < GQ_SUBS; ++ss) {
                    const int sub = step*GQ_SUBS + ss;
                    // P^T fragment, see gq_attn
                    union { uint32_t u[8]; gq_halfx16 h; } r;
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                        const uint32_t x = ph[sub][e2], y = gq_xchg16(x);
                        r.u[2*e2]     = __builtin_amdgcn_perm(y, x, sel_lo);
                        r.u[2*e2 + 1] = __builtin_amdgcn_perm(y, x, sel_hi);
                    }
                    const gq_halfx16 Pb = r.h;
                    gq_halfx16 vf[GQ_LA];
#pragma unroll
                    for (int i = 0; i < GQ_LA; ++i) vf[i] = ld_v(i, sub);
#pragma unroll
                    for (int dt = 0; dt < GQ_D/16; ++dt) {
                        const gq_halfx16 a = vf[dt % GQ_LA];
                        if (dt + GQ_LA < GQ_D/16) vf[dt % GQ_LA] = ld_v(dt + GQ_LA, sub);
                        O[dt] = gq_wmma(a, Pb, O[dt]);
                    }
                    gq_sched_pipeline();
                }
            }
        }
        __syncthreads();        // every wave is done with the V tile
        store_v(pv);
        kt = kt_nx;
    }

    l += gq_xchg16(l);
    if (store) {
        float * op = part_O + (((int64_t) split*n_hq + hq)*n_q + q)*GQ_D;
#pragma unroll
        for (int dt = 0; dt < GQ_D/16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) op[dt*16 + 2*e + hh] = O[dt][e];
        if (hh == 0) part_ml[((int64_t) split*n_hq + hq)*n_q + q] = make_float2(m, l);
    }
}

// ---- reference: the attention op evaluated without fp16 rounding of Q, S or P (measurement only) ----
// GGML_CUDA_FATTN_REF=1: f32 Q times the scale and the f16 K in double sums, the softmax and the sum over V in
// double, per (query, query head). Slow (a 512-token batch over 8192 keys takes a large fraction of a second);
// it is the yardstick for the logits of the kernels, on the same K/V cache.

// S and its maximum for the queries [q0, q0 + grid.x / n_hq) of one sequence, then P = exp(S - max) in place and its sum.
// grid (queries * n_hq), block 128; Sb [block][n_kv], ML [block] (max, sum of P)
static __global__ void gq_ref_s(const float * __restrict__ Q, int64_t q_stride_q, int64_t q_stride_h,
        const char * __restrict__ K, int64_t kv_stride_k, int64_t kv_stride_h, const half * __restrict__ mask, int64_t mask_stride,
        int q0, int n_hq, int gqa, int n_kv, int D, float scale, float * __restrict__ Sb, double * __restrict__ ML) {
    const int b = blockIdx.x, q = q0 + b/n_hq, hq = b % n_hq, t = threadIdx.x;
    const float * qp = Q + (int64_t) q*q_stride_q + (int64_t) hq*q_stride_h;
    const char  * Kh = K + (int64_t) (hq/gqa)*kv_stride_h;
    const half  * mrow = mask + (int64_t) q*mask_stride;
    float * Sp = Sb + (int64_t) b*n_kv;
    __shared__ float red[128];
    float mx = -INFINITY;
    for (int k = t; k < n_kv; k += 128) {
        const uint4 * kp = (const uint4 *) (Kh + (int64_t) k*kv_stride_k);     // 8 values per load
        double acc = 0.0;
        for (int c = 0; c < D/8; ++c) {
            const uint4 x = kp[c];
            const uint32_t w[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (double) qp[8*c + i]*(double) __half2float(__ushort_as_half((unsigned short) (w[i/2] >> (16*(i % 2)))));
            }
        }
        const float sv = (float) (acc*(double) scale + (double) __half2float(mrow[k]));
        Sp[k] = sv;
        mx = fmaxf(mx, sv);
    }
    red[t] = mx;
    __syncthreads();
    for (int w = 64; w > 0; w >>= 1) {
        if (t < w) red[t] = fmaxf(red[t], red[t + w]);
        __syncthreads();
    }
    const float M = red[0];
    __syncthreads();
    double l = 0.0;
    for (int k = t; k < n_kv; k += 128) {
        const float pv = M == -INFINITY ? 0.0f : (float) exp((double) Sp[k] - (double) M);
        Sp[k] = pv;
        l += (double) pv;
    }
    __shared__ double redl[128];
    redl[t] = l;
    __syncthreads();
    for (int w = 64; w > 0; w >>= 1) {
        if (t < w) redl[t] += redl[t + w];
        __syncthreads();
    }
    if (t == 0) {
        ML[b] = redl[0];
    }
}

// O = sum over the keys of P V / sum of P; grid (queries * n_hq), block 32: thread t sums the 8 dimensions 8*(t % 16)..
// over the even (t < 16) or odd keys, 16 bytes of a V row per load; D = 128; out [q][hq][D]
static __global__ void gq_ref_o(const char * __restrict__ V, int64_t kv_stride_k, int64_t kv_stride_h,
        int q0, int n_hq, int gqa, int n_kv, const float * __restrict__ Sb, const double * __restrict__ ML, float * __restrict__ out) {
    const int b = blockIdx.x, q = q0 + b/n_hq, hq = b % n_hq, t = threadIdx.x, c = t % 16;
    const char  * Vh = V + (int64_t) (hq/gqa)*kv_stride_h;
    const float * Sp = Sb + (int64_t) b*n_kv;
    double o[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = t/16; k < n_kv; k += 2) {
        const uint4 x = ((const uint4 *) (Vh + (int64_t) k*kv_stride_k))[c];
        const uint32_t w[4] = { x.x, x.y, x.z, x.w };
        const double pv = (double) Sp[k];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[i] += pv*(double) __half2float(__ushort_as_half((unsigned short) (w[i/2] >> (16*(i % 2)))));
        }
    }
    __shared__ double red[16][8];
    if (t >= 16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) red[c][i] = o[i];
    }
    __syncthreads();
    if (t < 16) {
        const double L = ML[b];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[((int64_t) q*n_hq + hq)*128 + 8*c + i] = L > 0.0 ? (float) ((o[i] + red[c][i])/L) : 0.0f;
        }
    }
}

int gq_env(const char * name, int dflt) {
    const char * e = getenv(name);
    return e ? atoi(e) : dflt;
}

} // namespace

#endif // defined(GGML_USE_HIP)

bool ggml_cuda_flash_attn_ext_gqa_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    // 0: off; 1: on from the default number of queries; n > 1: on from n queries
    static const int min_q = [] { const int v = gq_env("GGML_CUDA_FATTN_GQA_WMMA", 0); return v == 1 ? 16 : v; }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (min_q <= 0 || !GGML_CUDA_CC_IS_RDNA3(cc) || !amd_wmma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];

    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));

    const int64_t n_kv = K->ne[1], n_q = Q->ne[1], n_hq = Q->ne[2], n_hkv = K->ne[2];
    const int64_t gqa  = n_hkv > 0 && n_hq % n_hkv == 0 ? n_hq / n_hkv : 0;
    if (gqa != 4 && gqa != 8 && gqa != 16) {
        return false;
    }
    const int64_t qt = 256/gqa;
    const bool shape_ok =
        n_q >= min_q && n_kv % GQ_KT == 0 && n_kv >= GQ_KT && n_kv <= INT32_MAX && n_q <= INT32_MAX/GQ_D &&
        (n_q + qt - 1)/qt <= 65535 && n_hkv <= 65535 && n_hq <= 65535 &&
        Q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && Q->ne[0] == GQ_D && Q->ne[3] == 1 &&
        Q->nb[0] == 4 && Q->nb[1] % 16 == 0 && Q->nb[2] % 16 == 0 && (uintptr_t) Q->data % 16 == 0 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && K->ne[0] == GQ_D && K->ne[3] == 1 &&
        V->ne[0] == GQ_D && V->ne[1] == n_kv && V->ne[2] == n_hkv && V->ne[3] == 1 &&
        K->nb[0] == 2 && V->nb[0] == 2 && K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] &&
        (uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0 &&
        mask && mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && mask->ne[1] >= n_q && mask->ne[2] == 1 && mask->ne[3] == 1 &&
        mask->nb[0] == 2 && mask->nb[1] % 8 == 0 && (uintptr_t) mask->data % 8 == 0 &&
        !dst->src[4] && !dst->src[5] && !dst->src[6] && !dst->src[7] &&
        max_bias == 0.0f && softcap == 0.0f && ggml_get_op_params_i32(dst, 4) == 0 &&
        dst->ne[0] == GQ_D && dst->ne[1] == n_hq && dst->ne[2] == n_q && dst->ne[3] == 1 && ggml_is_contiguous(dst);
    if (!shape_ok) {
        return false;
    }

    cudaStream_t st = ctx.stream();
    const int n_kt = (int) (n_kv/GQ_KT);
    // a pass over the keys per workgroup: split it while the workgroups are fewer than the GPU runs at once
    const int n_qt = (int) ((n_q + qt - 1)/qt), n_qg = (int) ((n_q + 15)/16);
    const int n_wg = n_qt*(int) n_hkv;
    static const int splits_env = gq_env("GGML_CUDA_FATTN_GQA_WMMA_SPLITS", 0);
    int splits = splits_env > 0 ? splits_env : 1;
    if (splits_env <= 0) {
        while (n_wg*splits < 32 && splits < 16) {
            splits *= 2;
        }
    }
    splits = std::max(1, std::min(splits, std::max(1, n_kt/4)));
    const int kps = (n_kt + splits - 1)/splits;

    ggml_cuda_pool_alloc<uint8_t> flags(ctx.pool(), (size_t) n_kt*n_qg);
    ggml_cuda_pool_alloc<float>   pO(ctx.pool(), (size_t) splits*n_hq*n_q*GQ_D);
    ggml_cuda_pool_alloc<float2>  pml(ctx.pool(), (size_t) splits*n_hq*n_q);
    const int64_t ms = mask->nb[1]/2;
    gq_flags<<<dim3(n_kt, (unsigned) n_qg), 256, 0, st>>>((const half *) mask->data, ms, (int) n_q, flags.ptr);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid((unsigned) n_qt, splits, (unsigned) n_hkv);
    const int64_t qsq = Q->nb[1]/4, qsh = Q->nb[2]/4;
#define GQ_LAUNCH(G) \
    gq_attn<G><<<grid, GQ_NT, 0, st>>>((const float *) Q->data, qsq, qsh, (const char *) K->data, (const char *) V->data, \
        (int64_t) K->nb[1], (int64_t) K->nb[2], (const half *) mask->data, ms, flags.ptr, (int) n_q, (int) n_kv, (int) n_hq, kps, scale, \
        pO.ptr, pml.ptr)
    switch (gqa) {
        case 4:  GQ_LAUNCH(4);  break;
        case 8:  GQ_LAUNCH(8);  break;
        default: GQ_LAUNCH(16); break;
    }
#undef GQ_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    gq_combine<<<dim3((unsigned) n_q, (unsigned) n_hq), GQ_D, 0, st>>>(pO.ptr, pml.ptr, splits, (int) n_q, (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#endif
}

bool ggml_cuda_flash_attn_ext_gqa_small(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const int on     = gq_env("GGML_CUDA_FATTN_GQA_SMALL", 0);
    // 1: 1..16 queries; 2: prompt batches (17 queries and more) as well. _MAX_Q sets the largest batch itself,
    // _MIN_KV and _PROMPT_MIN_KV the shortest context taken with up to 16 and with more queries
    static const int max_q     = gq_env("GGML_CUDA_FATTN_GQA_SMALL_MAX_Q", on >= 2 ? INT32_MAX : 16);
    static const int min_kv    = gq_env("GGML_CUDA_FATTN_GQA_SMALL_MIN_KV", GQ_KT);
    static const int min_kv_pp = gq_env("GGML_CUDA_FATTN_GQA_SMALL_PROMPT_MIN_KV", GQ_KT);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (on <= 0 || !GGML_CUDA_CC_IS_RDNA3(cc) || !amd_wmma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];

    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));

    // n_s sequences, each with its own K/V stream and mask (a cache that is not unified)
    const int64_t n_kv = K->ne[1], n_q = Q->ne[1], n_hq = Q->ne[2], n_hkv = K->ne[2], n_s = Q->ne[3];
    const int64_t gqa  = n_hkv > 0 && n_hq % n_hkv == 0 ? n_hq / n_hkv : 0;
    if (gqa < 1 || gqa > 256 || n_q < 1 || n_q > max_q) {
        return false;
    }
    const bool shape_ok =
        n_kv % GQ_KT == 0 && n_kv >= std::max(n_q > 16 ? min_kv_pp : min_kv, GQ_KT) && n_kv <= INT32_MAX && n_q <= INT32_MAX/GQ_D && n_s >= 1 &&
        n_hkv <= 65535 && n_hq <= 65535 &&
        Q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && Q->ne[0] == GQ_D &&
        Q->nb[0] == 4 && Q->nb[1] % 16 == 0 && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 && (uintptr_t) Q->data % 16 == 0 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && K->ne[0] == GQ_D && K->ne[3] == n_s &&
        V->ne[0] == GQ_D && V->ne[1] == n_kv && V->ne[2] == n_hkv && V->ne[3] == n_s &&
        K->nb[0] == 2 && V->nb[0] == 2 && K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && K->nb[3] % 16 == 0 &&
        V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && V->nb[3] == K->nb[3] &&
        (uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0 &&
        mask && mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && mask->ne[1] >= n_q && mask->ne[2] == 1 && mask->ne[3] == n_s &&
        mask->nb[0] == 2 && mask->nb[1] % 2 == 0 && mask->nb[3] % 2 == 0 && (uintptr_t) mask->data % 2 == 0 &&
        !dst->src[4] && !dst->src[5] && !dst->src[6] && !dst->src[7] &&
        max_bias == 0.0f && softcap == 0.0f && ggml_get_op_params_i32(dst, 4) == 0 &&
        dst->ne[0] == GQ_D && dst->ne[1] == n_hq && dst->ne[2] == n_q && dst->ne[3] == n_s && ggml_is_contiguous(dst);
    if (!shape_ok) {
        return false;
    }

    // queries per workgroup: all of them when their columns fit (the small batches), otherwise query tiles of equal size,
    // whole waves of 16 queries per head where the ratio leaves room for that
    const int64_t qt_fit = 256/gqa >= 16 ? (256/gqa)/16*16 : 256/gqa;
    const int64_t n_qt   = (n_q + qt_fit - 1)/qt_fit;
    const int64_t qt     = (n_q + n_qt - 1)/n_qt;
    if (n_qt > 65535) {
        return false;
    }

    cudaStream_t st = ctx.stream();
    const int n_kt = (int) (n_kv/GQ_KT);
    // a pass over the keys per workgroup, split while the workgroups stay at 16 or fewer: a workgroup of 16 waves with this
    // many registers has a workgroup processor of the GPU (20 on gfx1151) to itself, and more workgroups than those are
    // slower than fewer (Nanbeige4.3-3B, 8 K/V heads, 1 token at 16k keys: 1 / 2 / 3 / 4 / 8 splits 62 / 49 / 59 / 60 / 74 ms
    // per step). GGML_CUDA_FATTN_GQA_SMALL_SPLITS forces the count.
    const int n_wg = (int) (n_qt*n_hkv);
    static const int splits_env = gq_env("GGML_CUDA_FATTN_GQA_SMALL_SPLITS", 0);
    int splits = splits_env > 0 ? splits_env : 16/n_wg;
    splits = std::max(1, std::min(std::min(splits, 256), std::max(1, n_kt/4)));
    const int kps = (n_kt + splits - 1)/splits;
    splits = (n_kt + kps - 1)/kps;

    ggml_cuda_pool_alloc<uint8_t> flags(ctx.pool(), (size_t) n_kt*n_qt);
    ggml_cuda_pool_alloc<float>   pO(ctx.pool(), (size_t) splits*n_hq*n_q*GQ_D);
    ggml_cuda_pool_alloc<float2>  pml(ctx.pool(), (size_t) splits*n_hq*n_q);
    const int64_t ms = mask->nb[1]/2, qsq = Q->nb[1]/4, qsh = Q->nb[2]/4;
    const dim3 grid((unsigned) n_qt, splits, (unsigned) n_hkv);
    // the sequences one after the other: the partials are reused, the launches of a stream run in order
    for (int64_t s = 0; s < n_s; ++s) {
        const float * Qs = (const float *) ((const char *) Q->data + s*Q->nb[3]);
        const char  * Ks = (const char *) K->data + s*K->nb[3], * Vs = (const char *) V->data + s*V->nb[3];
        const half  * Ms = (const half *) ((const char *) mask->data + s*mask->nb[3]);
        gq_small_flags<<<dim3(n_kt, (unsigned) n_qt), GQ_KT, 0, st>>>(Ms, ms, (int) n_q, (int) qt, flags.ptr);
        CUDA_CHECK(cudaGetLastError());
        gq_small<<<grid, GQ_NT, 0, st>>>(Qs, qsq, qsh, Ks, Vs, (int64_t) K->nb[1], (int64_t) K->nb[2], Ms, ms, flags.ptr,
            (int) n_q, (int) qt, (int) gqa, (int) n_kv, (int) n_hq, kps, scale, pO.ptr, pml.ptr);
        CUDA_CHECK(cudaGetLastError());
        gq_combine<<<dim3((unsigned) n_q, (unsigned) n_hq), GQ_D, 0, st>>>(pO.ptr, pml.ptr, splits, (int) n_q,
            (float *) dst->data + s*n_q*n_hq*GQ_D);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#endif
}

bool ggml_cuda_flash_attn_ext_ref(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const int on = gq_env("GGML_CUDA_FATTN_REF", 0);
    if (on <= 0) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];

    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));

    const int64_t D = Q->ne[0], n_kv = K->ne[1], n_q = Q->ne[1], n_hq = Q->ne[2], n_hkv = K->ne[2], n_s = Q->ne[3];
    const int64_t gqa = n_hkv > 0 && n_hq % n_hkv == 0 ? n_hq / n_hkv : 0;
    const bool shape_ok = gqa >= 1 && D == 128 && K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && K->nb[3] % 16 == 0 &&
        (uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0 && n_kv >= 1 && n_kv <= INT32_MAX && n_q >= 1 && n_q*n_hq <= INT32_MAX &&
        Q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && Q->nb[0] == 4 && Q->nb[1] % 4 == 0 && Q->nb[2] % 4 == 0 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && K->ne[0] == D && V->ne[0] == D && V->ne[1] == n_kv && V->ne[2] == n_hkv &&
        K->ne[3] == n_s && V->ne[3] == n_s && K->nb[0] == 2 && V->nb[0] == 2 && V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] &&
        mask && mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && mask->ne[1] >= n_q && mask->ne[2] == 1 && mask->ne[3] == n_s &&
        mask->nb[0] == 2 && !dst->src[4] && !dst->src[5] && !dst->src[6] && !dst->src[7] && max_bias == 0.0f && softcap == 0.0f &&
        dst->ne[0] == D && dst->ne[1] == n_hq && dst->ne[2] == n_q && dst->ne[3] == n_s && ggml_is_contiguous(dst);
    if (!shape_ok) {
        return false;
    }

    cudaStream_t st = ctx.stream();
    // at most 2^28 values of S at a time
    const int64_t qc = std::max<int64_t>(1, std::min<int64_t>(n_q, (int64_t(1) << 28)/(n_hq*n_kv)));
    ggml_cuda_pool_alloc<float>  Sb(ctx.pool(), (size_t) qc*n_hq*n_kv);
    ggml_cuda_pool_alloc<double> ML(ctx.pool(), (size_t) qc*n_hq);
    for (int64_t s = 0; s < n_s; ++s) {
        const float * Qs = (const float *) ((const char *) Q->data + s*Q->nb[3]);
        const char  * Ks = (const char *) K->data + s*K->nb[3], * Vs = (const char *) V->data + s*V->nb[3];
        const half  * Ms = (const half *) ((const char *) mask->data + s*mask->nb[3]);
        float * out = (float *) dst->data + s*n_q*n_hq*D;
        for (int64_t q0 = 0; q0 < n_q; q0 += qc) {
            const unsigned nb = (unsigned) (std::min(qc, n_q - q0)*n_hq);
            gq_ref_s<<<nb, 128, 0, st>>>(Qs, Q->nb[1]/4, Q->nb[2]/4, Ks, (int64_t) K->nb[1], (int64_t) K->nb[2], Ms, mask->nb[1]/2,
                (int) q0, (int) n_hq, (int) gqa, (int) n_kv, (int) D, scale, Sb.ptr, ML.ptr);
            CUDA_CHECK(cudaGetLastError());
            gq_ref_o<<<nb, 32, 0, st>>>(Vs, (int64_t) K->nb[1], (int64_t) K->nb[2], (int) q0, (int) n_hq, (int) gqa, (int) n_kv,
                Sb.ptr, ML.ptr, out);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#endif
}
