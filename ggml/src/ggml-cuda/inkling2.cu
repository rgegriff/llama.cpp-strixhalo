#include "inkling2.cuh"

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

static __global__ void situ_f32(
        const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32, params,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

// ggml_cuda_memcpy_1 is not used here: its __restrict__ pointers give read-only loads, which are not safe with PDL
template <int VEC>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const float * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else {
        v[0] = x[0];
    }
}

// the VEC elements are stride apart, they take one access only when they are adjacent
template <int VEC>
static __device__ __forceinline__ void depth_mix_store(float * x, const float (&v)[VEC], const int stride) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        if (stride == 1) {
            *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        x[j*stride] = v[j];
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
// a thread takes VEC adjacent elements per access, VEC = 4 needs n % 4 == 0 and 16 byte aligned rows
template <int block_size, int VEC>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }

        // dst is [Q, n, T]
        depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int  block_size = 192;
    const dim3 grid(Q, T, 1);

    // 16 byte accesses: n, the row strides and the base addresses must be multiples of 4 floats
    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;
    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
            (int) n, (int) B, (int) Q,
            (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
            (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n, const int64_t cur_s0, const int64_t cur_s1,
        const int64_t msg_s0, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    // the token 0 block prefetches the constant row into L2 while the previous kernel runs, one prefetch per 32 byte sector
    if (t == 0) {
        for (int k = tid*8; k < 2*n; k += block_size*8) {
            ggml_cuda_prefetch_l2(wr + k);
        }
    }

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i*cur_s0];
        const float m = xm[i*msg_s0];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s0, const int64_t cur_s1, const int64_t msg_s0, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    // the token 0 warps prefetch the constant weight rows into L2 while the down kernel runs, one prefetch per 32 byte sector
    if (t == 0 && i < n) {
        for (int k = lane*8; k < rank; k += WARP_SIZE*8) {
            ggml_cuda_prefetch_l2(wg + i*wg_s1 + k);
            ggml_cuda_prefetch_l2(wf + i*wf_s1 + k);
        }
    }

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;
    const float   c  = cur[t*cur_s1 + i*cur_s0];
    const float   m  = msg[t*msg_s1 + i*msg_s0];

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

// the strides in elements between the channels and the tokens of x, which is [n, T] or [1, n, T]
static void loop_ctrl_strides(const ggml_tensor * x, const int64_t n, const int64_t T, int64_t & s0, int64_t & s1) {
    const int d = x->ne[0] == n && x->ne[1] == T ? 0 : 1;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[d] == n && x->ne[d + 1] == T && ggml_nelements(x) == n*T);
    GGML_ASSERT(x->nb[d] % sizeof(float) == 0 && x->nb[d + 1] % sizeof(float) == 0);
    s0 = x->nb[d]/sizeof(float);
    s1 = x->nb[d + 1]/sizeof(float);
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = dst->ne[0];
    const int64_t T    = dst->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    int64_t cur_s0, cur_s1, msg_s0, msg_s1;
    loop_ctrl_strides(cur, n, T, cur_s0, cur_s1);
    loop_ctrl_strides(msg, n, T, msg_s0, msg_s1);

    cudaStream_t stream = ctx.stream();

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (w_down->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
    }
    {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (gate->nb[1]/sizeof(float)),
                (int64_t) (w_gain->nb[1]/sizeof(float)), (int64_t) (w_forget->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}

// one thread per bias row j, keeping its K <= GGML_CUDA_REL_BIAS_MAX_K weights in registers; a block takes the columns in tiles of REL_BIAS_COLS
// the dot product is full FP32 in k order, while the unfused MUL_MAT may use TF32 in cuBLAS, so the result is not bit-identical
static constexpr int REL_BIAS_COLS = 8;

static __global__ void rel_bias_f32(const float * w, const float * r, const float * s, float * dst,
        const int K, const int nrows_w, const int nrows, const int64_t ncols) {
    __shared__ float r_tile[REL_BIAS_COLS][GGML_CUDA_REL_BIAS_MAX_K];
    __shared__ float s_tile[REL_BIAS_COLS];

    ggml_cuda_pdl_lc();
    const int j = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    float wj[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        wj[k] = k < K && j < nrows_w ? w[(int64_t) j*K + k] : 0.0f;
    }

    for (int64_t c0 = (int64_t) blockIdx.y*REL_BIAS_COLS; c0 < ncols; c0 += (int64_t) gridDim.y*REL_BIAS_COLS) {
        const int nc = (int) min((int64_t) REL_BIAS_COLS, ncols - c0);

        __syncthreads();
        for (int t = threadIdx.x; t < nc*K; t += blockDim.x) {
            r_tile[t/K][t%K] = r[c0*K + t];
        }
        for (int t = threadIdx.x; t < nc; t += blockDim.x) {
            s_tile[t] = s[c0 + t];
        }
        __syncthreads();

        if (j >= nrows) {
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
                if (k < K) {
                    acc += wj[k]*r_tile[c][k];
                }
            }
            dst[(c0 + c)*nrows + j] = acc - s_tile[c];
        }
    }
}

// The same table as rel_bias_f32, tiled: a block computes 64 bias rows x 64 columns with w and r staged through LDS,
// so the w reads are coalesced and each value is read once per tile. Every output sums k = 0..K-1 in order with the
// same multiply-add as rel_bias_f32, so the output is bit-identical; ggml_cuda_op_rel_bias uses it instead of
// rel_bias_f32 (4.6x faster at a 512-token ubatch).
#define INKLING2_TT 64
#define INKLING2_TK 16
static __global__ void rel_bias_tiled_f32(const float * w_ptr, const float * r_ptr, const float * s_ptr, float * dst_ptr,
        const int n_rel, const int n_ext, const int n_bins, const int64_t n_rows) {
    __shared__ float Ws[INKLING2_TK][INKLING2_TT + 1];
    __shared__ float Rs[INKLING2_TK][INKLING2_TT + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16, t = threadIdx.x;
    const int     b0 = blockIdx.x*INKLING2_TT;
    const int64_t c0 = (int64_t) blockIdx.y*INKLING2_TT;
    float sum[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = 0.0f;
    for (int k0 = 0; k0 < n_rel; k0 += INKLING2_TK) {
        {
            const int row = t/4, kk = (t%4)*4;
            const int     b = b0 + row;
            const int64_t c = c0 + row;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int k = k0 + kk + e;
                Ws[kk + e][row] = (b < n_ext && k < n_rel) ? w_ptr[(int64_t) b*n_rel + k] : 0.0f;
                Rs[kk + e][row] = (c < n_rows && k < n_rel) ? r_ptr[c*n_rel + k] : 0.0f;
            }
        }
        __syncthreads();
        const int kn = min(INKLING2_TK, n_rel - k0);
        for (int kk = 0; kk < kn; ++kk) {
            float wv[4], rv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) wv[i] = Ws[kk][tx + 16*i];
#pragma unroll
            for (int j = 0; j < 4; ++j) rv[j] = Rs[kk][ty + 16*j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[i][j] += wv[i]*rv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t c = c0 + ty + 16*j;
        if (c >= n_rows) continue;
        const float sc = s_ptr[c];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = b0 + tx + 16*i;
            if (b < n_bins) dst_ptr[c*n_bins + b] = (b < n_ext ? sum[i][j] : 0.0f) - sc;
        }
    }
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(s) && ggml_is_contiguous(dst));

    const int     K     = (int) w->ne[0];
    const int     nrows = (int) dst->ne[0];
    const int64_t ncols = ggml_nrows(dst);
    GGML_ASSERT(K <= GGML_CUDA_REL_BIAS_MAX_K && r->ne[0] == K && w->ne[1] <= nrows && ggml_nelements(s) == ncols);

    const dim3 grid_t((nrows + INKLING2_TT - 1)/INKLING2_TT, (unsigned) ((ncols + INKLING2_TT - 1)/INKLING2_TT), 1);
    rel_bias_tiled_f32<<<grid_t, 256, 0, ctx.stream()>>>((const float *) w->data, (const float *) r->data,
            (const float *) s->data, (float *) dst->data, K, (int) w->ne[1], nrows, ncols);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// F32 GEMM for the small f32 weights of Inkling 2 (loop controller down/gain/forget, MoE router) at prefill:
//   dst[n][m] = sum_k A[m][k] * B[n][k],  A = src0 [M rows of K], B = src1 [N rows of K], dst [N rows of M].
// A block computes 64 m x 64 n, 256 threads with 4x4 outputs each (4 consecutive m, so float4 LDS reads and stores),
// K staged through LDS 16 at a time. Split-K writes partial sums to a buffer that a second kernel adds in split order,
// so the result is deterministic.
#define INK_GT 64
#define INK_GK 32
template <bool VEC>
static __global__ void __launch_bounds__(64) ink_f32_gemm(const float * __restrict__ A, int64_t lda, const float * __restrict__ B, int64_t ldb,
        float * __restrict__ C, int64_t ldc, const int M, const int N, const int K, const int k_per_split) {
    // 64 threads, 8x8 outputs each: m = 4tx + {0..3} and 32 + 4tx + {0..3}, the same for n with ty
    __shared__ float4 As[INK_GK][INK_GT/4 + 1];
    __shared__ float4 Bs[INK_GK][INK_GT/4 + 1];
    const int t = threadIdx.x, tx = t % 8, ty = t / 8;
    const int m0 = blockIdx.x*INK_GT, n0 = blockIdx.y*INK_GT;
    const int kb = blockIdx.z*k_per_split, ke = min(K, kb + k_per_split);
    float acc[8][8] = {};
    const int lr = t/8, lk = (t%8)*4;   // rows lr + 8h (h 0..7), k lk..lk+3
    for (int k0 = kb; k0 < ke; k0 += INK_GK) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const int r = lr + 8*h, k = k0 + lk;
            float a[4], b[4];
            if (VEC && k + 3 < ke) {
                const float4 av = m0 + r < M ? *(const float4 *) (A + (int64_t) (m0 + r)*lda + k) : make_float4(0, 0, 0, 0);
                const float4 bv = n0 + r < N ? *(const float4 *) (B + (int64_t) (n0 + r)*ldb + k) : make_float4(0, 0, 0, 0);
                a[0] = av.x; a[1] = av.y; a[2] = av.z; a[3] = av.w;
                b[0] = bv.x; b[1] = bv.y; b[2] = bv.z; b[3] = bv.w;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a[e] = (m0 + r < M && k + e < ke) ? A[(int64_t) (m0 + r)*lda + k + e] : 0.0f;
                    b[e] = (n0 + r < N && k + e < ke) ? B[(int64_t) (n0 + r)*ldb + k + e] : 0.0f;
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                ((float *) &As[lk + e][0])[r] = a[e];
                ((float *) &Bs[lk + e][0])[r] = b[e];
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < INK_GK; ++kk) {
            const float4 a0 = As[kk][tx], a1 = As[kk][tx + 8], b0 = Bs[kk][ty], b1 = Bs[kk][ty + 8];
            const float aa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(aa[i], bb[j], acc[j][i]);
        }
        __syncthreads();
    }
    float * Cz = C + (int64_t) blockIdx.z*N*ldc;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + ty*4 + (j % 4) + 32*(j / 4);
        if (n >= N) continue;
#pragma unroll
        for (int hm = 0; hm < 2; ++hm) {
            const int m = m0 + tx*4 + 32*hm;
            if (VEC && m + 3 < M) {
                *(float4 *) (Cz + (int64_t) n*ldc + m) = make_float4(acc[j][4*hm], acc[j][4*hm + 1], acc[j][4*hm + 2], acc[j][4*hm + 3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) if (m + i < M) Cz[(int64_t) n*ldc + m + i] = acc[j][4*hm + i];
            }
        }
    }
}

static __global__ void ink_f32_gemm_reduce(const float * __restrict__ P, int splits, int64_t plane, float * __restrict__ C,
        const int M, const int N, int64_t ldc) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) M*N) return;
    const int64_t n = i / M, m = i % M;
    float s = 0.0f;
    for (int z = 0; z < splits; ++z) s += P[z*plane + n*M + m];
    C[n*ldc + m] = s;
}

bool ggml_cuda_inkling_f32_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // GGML_CUDA_INKLING_F32_GEMM=2 (any non-zero value): every eligible matmul but the MoE router, whose logits pick the
    // experts, so a different summation order can flip a near-tied choice
    static const int mode = [] { const char * e = getenv("GGML_CUDA_INKLING_F32_GEMM"); return e ? atoi(e) : 0; }();
    if (mode == 0 || strncmp(dst->name, "ffn_moe_logits", 14) == 0) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src1->ne[0] != K ||
            dst->ne[0] != M || dst->ne[1] != N || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (N < 32 || N > 4096 || M < 32 || K < 16 || K > (1 << 20) || M > (1 << 20) ||
            src0->nb[0] != 4 || src1->nb[0] != 4 || dst->nb[0] != 4 || src0->nb[1] % 4 || src1->nb[1] % 4 || dst->nb[1] % 4) {
        return false;
    }
    const int64_t lda = src0->nb[1]/4, ldb = src1->nb[1]/4, ldc = dst->nb[1]/4;
    const int gm = (int) ((M + INK_GT - 1)/INK_GT), gn = (int) ((N + INK_GT - 1)/INK_GT);
    const int n_cu = ggml_cuda_info().devices[ctx.device].nsm;
    int splits = 1;
    if (gm*gn < 4*n_cu) {
        splits = (int) std::min<int64_t>((4*n_cu + gm*gn - 1)/(gm*gn), K/128);
        splits = std::max(1, std::min(splits, 32));
    }
    int kps = (int) ((K + splits - 1)/splits);
    kps = (kps + INK_GK - 1)/INK_GK*INK_GK;
    splits = (int) ((K + kps - 1)/kps);
    cudaStream_t st = ctx.stream();
    const bool vec = lda % 4 == 0 && ldb % 4 == 0 && ldc % 4 == 0 && M % 4 == 0 && (uintptr_t) src0->data % 16 == 0 &&
        (uintptr_t) src1->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0;
    const auto kern = vec ? ink_f32_gemm<true> : ink_f32_gemm<false>;
    if (splits == 1) {
        kern<<<dim3(gm, gn, 1), 64, 0, st>>>((const float *) src0->data, lda, (const float *) src1->data, ldb,
                (float *) dst->data, ldc, (int) M, (int) N, (int) K, kps);
    } else {
        ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) splits*M*N);
        kern<<<dim3(gm, gn, splits), 64, 0, st>>>((const float *) src0->data, lda, (const float *) src1->data, ldb,
                part.ptr, M, (int) M, (int) N, (int) K, kps);
        const int64_t n_el = M*N;
        ink_f32_gemm_reduce<<<(unsigned) ((n_el + 255)/256), 256, 0, st>>>(part.ptr, splits, (int64_t) M*N, (float *) dst->data,
                (int) M, (int) N, ldc);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
