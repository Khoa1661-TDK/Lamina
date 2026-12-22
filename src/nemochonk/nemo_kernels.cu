// src/nemochonk/nemo_kernels.cu - CUDA kernels for NemoChonk Nano (GGUF layout).
#include "nemo_types.hpp"
#include "lamina/kernels/q8_1_finite.hpp"

#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace lamina::nemochonk {
namespace {

void check_cuda(cudaError_t e, const char* where) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk ") + where + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

__global__ void copy_to_streams_kernel(const float* emb_rows, Work* w) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float x = emb_rows[r * kWidth + i];
    float* s = w->streams[r];
    s[i] = x;
    s[kWidth + i] = x;
    s[2 * kWidth + i] = x;
}

// Both MoE branches start at the same residual. Schedule their independent
// reductions in a single grid, using 128-bit float4 loads/stores.
template <bool Pair>
__global__ void read_wide_kernel(const float* __restrict__ streams, Read first, Read second,
                                 float* __restrict__ x, float* __restrict__ z, float eps) {
    const bool other = Pair && blockIdx.y;
    const Read read = other ? second : first;
    float* out = other ? z : x;
    __shared__ float sums[8];
    const int t = threadIdx.x;
    const float4* s0 = reinterpret_cast<const float4*>(streams + size_t(blockIdx.x) * 3 * kWidth);
    const float4* s1 = s0 + (kWidth / 4);
    const float4* s2 = s0 + (2 * kWidth / 4);
    const float4* nw = reinterpret_cast<const float4*>(read.norm);
    float4* y = reinterpret_cast<float4*>(out + size_t(blockIdx.x) * kWidth);
    const float a = read.w[0], b = read.w[1], c = read.w[2];
    float4 val[kWidth / 1024];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kWidth / 1024; ++i) {
        const int j = t + i * 256;
        const float4 v0 = s0[j], v1 = s1[j], v2 = s2[j];
        float4 r;
        r.x = a * v0.x + b * v1.x + c * v2.x;
        r.y = a * v0.y + b * v1.y + c * v2.y;
        r.z = a * v0.z + b * v1.z + c * v2.z;
        r.w = a * v0.w + b * v1.w + c * v2.w;
        val[i] = r;
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    ss = warp_sum(ss);
    if ((t & 31) == 0) sums[t >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(warp_sum((t & 31) < 8 ? sums[t & 31] : 0.f) / kWidth + eps);
#pragma unroll
    for (int i = 0; i < kWidth / 1024; ++i) {
        const int j = t + i * 256;
        const float4 n4 = nw[j];
        const float4 r = val[i];
        y[j] = make_float4(r.x * inv * n4.x, r.y * inv * n4.y, r.z * inv * n4.z, r.w * inv * n4.w);
    }
}

__global__ void write_wide_kernel(float* __restrict__ streams, Write write,
                                  const float* __restrict__ y, const float* __restrict__ extra) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    float4* s0 = reinterpret_cast<float4*>(streams + size_t(row) * 3 * kWidth);
    float4* s1 = s0 + (kWidth / 4);
    float4* s2 = s0 + (2 * kWidth / 4);
    float4 x = reinterpret_cast<const float4*>(y + size_t(row) * kWidth)[i];
    if (extra) {
        const float4 e = reinterpret_cast<const float4*>(extra + size_t(row) * kWidth)[i];
        x.x += e.x; x.y += e.y; x.z += e.z; x.w += e.w;
    }
    const float4 v0 = s0[i], v1 = s1[i], v2 = s2[i];
    const float* m = write.mix;
    const float w0 = write.w[0], w1 = write.w[1], w2 = write.w[2];
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];
    s0[i] = make_float4(m00 * v0.x + m01 * v1.x + m02 * v2.x + w0 * x.x,
                        m00 * v0.y + m01 * v1.y + m02 * v2.y + w0 * x.y,
                        m00 * v0.z + m01 * v1.z + m02 * v2.z + w0 * x.z,
                        m00 * v0.w + m01 * v1.w + m02 * v2.w + w0 * x.w);
    s1[i] = make_float4(m10 * v0.x + m11 * v1.x + m12 * v2.x + w1 * x.x,
                        m10 * v0.y + m11 * v1.y + m12 * v2.y + w1 * x.y,
                        m10 * v0.z + m11 * v1.z + m12 * v2.z + w1 * x.z,
                        m10 * v0.w + m11 * v1.w + m12 * v2.w + w1 * x.w);
    s2[i] = make_float4(m20 * v0.x + m21 * v1.x + m22 * v2.x + w2 * x.x,
                        m20 * v0.y + m21 * v1.y + m22 * v2.y + w2 * x.y,
                        m20 * v0.z + m21 * v1.z + m22 * v2.z + w2 * x.z,
                        m20 * v0.w + m21 * v1.w + m22 * v2.w + w2 * x.w);
}

// Fused write_wide + read_wide (or read_wide_pair): eliminates the 36 KB/tok DRAM re-read of streams!
template <bool Pair>
__global__ void write_read_wide_kernel(float* __restrict__ streams, Write write,
                                       const float* __restrict__ y, const float* __restrict__ extra,
                                       Read r1, Read r2, float* __restrict__ out1, float* __restrict__ out2,
                                       float eps) {
    __shared__ float sums1[8];
    __shared__ float sums2[Pair ? 8 : 1];
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    float4* s0 = reinterpret_cast<float4*>(streams + size_t(row) * 3 * kWidth);
    float4* s1 = s0 + (kWidth / 4);
    float4* s2 = s0 + (2 * kWidth / 4);
    const float4* yp = reinterpret_cast<const float4*>(y + size_t(row) * kWidth);
    const float4* ep = extra ? reinterpret_cast<const float4*>(extra + size_t(row) * kWidth) : nullptr;
    const float4* nw1 = reinterpret_cast<const float4*>(r1.norm);
    const float4* nw2 = Pair ? reinterpret_cast<const float4*>(r2.norm) : nullptr;
    float4* o1 = reinterpret_cast<float4*>(out1 + size_t(row) * kWidth);
    float4* o2 = Pair ? reinterpret_cast<float4*>(out2 + size_t(row) * kWidth) : nullptr;

    const float* m = write.mix;
    const float w0 = write.w[0], w1 = write.w[1], w2 = write.w[2];
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];
    const float a1 = r1.w[0], b1 = r1.w[1], c1 = r1.w[2];
    const float a2 = Pair ? r2.w[0] : 0.f, b2 = Pair ? r2.w[1] : 0.f, c2 = Pair ? r2.w[2] : 0.f;

    float4 val1[kWidth / 1024];
    float4 val2[Pair ? (kWidth / 1024) : 1];
    float ss1 = 0.f, ss2 = 0.f;

#pragma unroll
    for (int i = 0; i < kWidth / 1024; ++i) {
        const int j = t + i * 256;
        float4 x = yp[j];
        if (ep) {
            const float4 e = ep[j];
            x.x += e.x; x.y += e.y; x.z += e.z; x.w += e.w;
        }
        const float4 v0 = s0[j], v1 = s1[j], v2 = s2[j];
        const float4 ns0 = make_float4(m00 * v0.x + m01 * v1.x + m02 * v2.x + w0 * x.x,
                                       m00 * v0.y + m01 * v1.y + m02 * v2.y + w0 * x.y,
                                       m00 * v0.z + m01 * v1.z + m02 * v2.z + w0 * x.z,
                                       m00 * v0.w + m01 * v1.w + m02 * v2.w + w0 * x.w);
        const float4 ns1 = make_float4(m10 * v0.x + m11 * v1.x + m12 * v2.x + w1 * x.x,
                                       m10 * v0.y + m11 * v1.y + m12 * v2.y + w1 * x.y,
                                       m10 * v0.z + m11 * v1.z + m12 * v2.z + w1 * x.z,
                                       m10 * v0.w + m11 * v1.w + m12 * v2.w + w1 * x.w);
        const float4 ns2 = make_float4(m20 * v0.x + m21 * v1.x + m22 * v2.x + w2 * x.x,
                                       m20 * v0.y + m21 * v1.y + m22 * v2.y + w2 * x.y,
                                       m20 * v0.z + m21 * v1.z + m22 * v2.z + w2 * x.z,
                                       m20 * v0.w + m21 * v1.w + m22 * v2.w + w2 * x.w);
        s0[j] = ns0; s1[j] = ns1; s2[j] = ns2;

        const float4 q1 = make_float4(a1 * ns0.x + b1 * ns1.x + c1 * ns2.x,
                                      a1 * ns0.y + b1 * ns1.y + c1 * ns2.y,
                                      a1 * ns0.z + b1 * ns1.z + c1 * ns2.z,
                                      a1 * ns0.w + b1 * ns1.w + c1 * ns2.w);
        val1[i] = q1;
        ss1 += q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        if constexpr (Pair) {
            const float4 q2 = make_float4(a2 * ns0.x + b2 * ns1.x + c2 * ns2.x,
                                          a2 * ns0.y + b2 * ns1.y + c2 * ns2.y,
                                          a2 * ns0.z + b2 * ns1.z + c2 * ns2.z,
                                          a2 * ns0.w + b2 * ns1.w + c2 * ns2.w);
            val2[i] = q2;
            ss2 += q2.x * q2.x + q2.y * q2.y + q2.z * q2.z + q2.w * q2.w;
        }
    }
    ss1 = warp_sum(ss1);
    if constexpr (Pair) ss2 = warp_sum(ss2);
    if ((t & 31) == 0) {
        sums1[t >> 5] = ss1;
        if constexpr (Pair) sums2[t >> 5] = ss2;
    }
    __syncthreads();
    const float inv1 = rsqrtf(warp_sum((t & 31) < 8 ? sums1[t & 31] : 0.f) / kWidth + eps);
    const float inv2 = Pair ? rsqrtf(warp_sum((t & 31) < 8 ? sums2[t & 31] : 0.f) / kWidth + eps) : 0.f;
#pragma unroll
    for (int i = 0; i < kWidth / 1024; ++i) {
        const int j = t + i * 256;
        const float4 n4 = nw1[j];
        const float4 r = val1[i];
        o1[j] = make_float4(r.x * inv1 * n4.x, r.y * inv1 * n4.y, r.z * inv1 * n4.z, r.w * inv1 * n4.w);
        if constexpr (Pair) {
            const float4 n4b = nw2[j];
            const float4 rb = val2[i];
            o2[j] = make_float4(rb.x * inv2 * n4b.x, rb.y * inv2 * n4b.y, rb.z * inv2 * n4b.z, rb.w * inv2 * n4b.w);
        }
    }
}

template <int N, int D>
__device__ void convolve(int head, int lane, float* input, float (*hist)[N], const float* taps) {
    float x[D / 32], ss = 0.f;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) {
        const int i = head * D + lane + j * 32;
        const float4 t = reinterpret_cast<const float4*>(taps)[i];
        const float a = hist[0][i], b = hist[1][i], c = hist[2][i], d = input[i];
        hist[0][i] = b;
        hist[1][i] = c;
        hist[2][i] = d;
        const float f = t.x * a + t.y * b + t.z * c + t.w * d;
        x[j] = f * sigmoid(f);
        ss += x[j] * x[j];
    }
    const float norm = (D == 128) ? rsqrtf(warp_sum(ss) + 1.e-6f) : 1.f;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) input[head * D + lane + j * 32] = x[j] * norm;
}

template <int N, int D>
__device__ void save_history(int head, int lane, const float (&src)[3][N], float (&dst)[3][N]) {
#pragma unroll
    for (int j = 0; j < D; j += 32) {
        const int i = head * D + lane + j;
#pragma unroll
        for (int t = 0; t < 3; ++t) dst[t][i] = src[t][i];
    }
}

// The four-tap convolution depends on raw inputs only. Save each
// stripe's three preceding rows before modifying any input in place.
// Reuse the idle expert scratch, including a private history for stripe
// zero so the last stripe can commit state independently.
constexpr int stripe = 16;
struct History {
    float q[3][3072], k[3][9216], v[3][4608];
};
static_assert(sizeof(History) * ((kPromptChunk + stripe - 1) / stripe) <= sizeof(Work::partial));

template<int N>
__device__ void copy_start(int i, const float* x, const float (&state)[3][N], float (&dst)[3][N]) {
    const int start = blockIdx.y * stripe;
#pragma unroll
    for (int t = 0; t < 3; ++t) dst[t][i] = start ? x[(start - 3 + t) * N + i] : state[t][i];
}

__global__ void history_kernel(const DeltaWork* w, const DeltaState* state, History* histories) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    auto& start = histories[blockIdx.y];
    if (i < 3072) copy_start(i, w->q, state->q, start.q);
    else if (i < 12288) copy_start(i - 3072, w->k, state->k, start.k);
    else copy_start(i - 12288, w->v, state->v, start.v);
}

template<bool Striped>
__global__ void conv_kernel(DeltaWeights d, DeltaWork* w, DeltaState* state, int n, float decay_min,
                            Verification save, History* histories) {
    const int head = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * stripe;
    const int stop = Striped ? min(first + stripe, n) : n;
    auto* q = Striped ? histories[blockIdx.y].q : state->q;
    auto* k = Striped ? histories[blockIdx.y].k : state->k;
    auto* v = Striped ? histories[blockIdx.y].v : state->v;

    if constexpr (Striped) {
        // Keep the 3-step conv history and 4-tap weights in registers across the entire stripe.
        if (head < 24) {
            float4 taps[4];
            float h0[4], h1[4], h2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = head * 128 + lane + j * 32;
                taps[j] = reinterpret_cast<const float4*>(d.conv_q)[i];
                h0[j] = q[0][i];
                h1[j] = q[1][i];
                h2[j] = q[2][i];
            }
            const float dt_b = d.dt_bias[head];
            const float ssm_a = d.ssm_a[head];
            for (int r = first; r < stop; ++r) {
                float* input = w->q + r * 3072;
                float x[4], ss = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = head * 128 + lane + j * 32;
                    const float cur = input[i];
                    const float f = taps[j].x * h0[j] + taps[j].y * h1[j] + taps[j].z * h2[j] + taps[j].w * cur;
                    h0[j] = h1[j];
                    h1[j] = h2[j];
                    h2[j] = cur;
                    x[j] = f * sigmoid(f);
                    ss += x[j] * x[j];
                }
                const float norm = rsqrtf(warp_sum(ss) + 1.e-6f);
#pragma unroll
                for (int j = 0; j < 4; ++j) input[head * 128 + lane + j * 32] = x[j] * norm;
                if (!lane) {
                    const int idx = r * 24 + head;
                    const float dt = w->decay[idx] + dt_b;
                    const float softplus = dt > 20.f ? dt : log1pf(expf(dt));
                    float g = softplus * ssm_a;
                    if (decay_min < 0.f) g = fminf(fmaxf(g, decay_min), 0.f);
                    w->decay[idx] = expf(g);
                }
            }
            if (stop == n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = head * 128 + lane + j * 32;
                    state->q[0][i] = h0[j];
                    state->q[1][i] = h1[j];
                    state->q[2][i] = h2[j];
                }
            }
        } else if (head < 96) {
            const int kh = head - 24;
            float4 taps[4];
            float h0[4], h1[4], h2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = kh * 128 + lane + j * 32;
                taps[j] = reinterpret_cast<const float4*>(d.conv_k)[i];
                h0[j] = k[0][i];
                h1[j] = k[1][i];
                h2[j] = k[2][i];
            }
            for (int r = first; r < stop; ++r) {
                float* input = w->k + r * 9216;
                float x[4], ss = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = kh * 128 + lane + j * 32;
                    const float cur = input[i];
                    const float f = taps[j].x * h0[j] + taps[j].y * h1[j] + taps[j].z * h2[j] + taps[j].w * cur;
                    h0[j] = h1[j];
                    h1[j] = h2[j];
                    h2[j] = cur;
                    x[j] = f * sigmoid(f);
                    ss += x[j] * x[j];
                }
                const float norm = rsqrtf(warp_sum(ss) + 1.e-6f);
#pragma unroll
                for (int j = 0; j < 4; ++j) input[kh * 128 + lane + j * 32] = x[j] * norm;
                if (!lane) w->beta[r * 72 + kh] = sigmoid(w->beta[r * 72 + kh]);
            }
            if (stop == n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = kh * 128 + lane + j * 32;
                    state->k[0][i] = h0[j];
                    state->k[1][i] = h1[j];
                    state->k[2][i] = h2[j];
                }
            }
        } else {
            const int vh = head - 96;
            float4 taps[2];
            float h0[2], h1[2], h2[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = vh * 64 + lane + j * 32;
                taps[j] = reinterpret_cast<const float4*>(d.conv_v)[i];
                h0[j] = v[0][i];
                h1[j] = v[1][i];
                h2[j] = v[2][i];
            }
            for (int r = first; r < stop; ++r) {
                float* input = w->v + r * 4608;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i = vh * 64 + lane + j * 32;
                    const float cur = input[i];
                    const float f = taps[j].x * h0[j] + taps[j].y * h1[j] + taps[j].z * h2[j] + taps[j].w * cur;
                    h0[j] = h1[j];
                    h1[j] = h2[j];
                    h2[j] = cur;
                    input[i] = f * sigmoid(f);
                }
            }
            if (stop == n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i = vh * 64 + lane + j * 32;
                    state->v[0][i] = h0[j];
                    state->v[1][i] = h1[j];
                    state->v[2][i] = h2[j];
                }
            }
        }
        return;
    }

    for (int r = first; r < stop; ++r) {
        if (head < 24) {
            convolve<3072, 128>(head, lane, w->q + r * 3072, q, d.conv_q);
            if (!lane) {
                const int idx = r * 24 + head;
                const float dt = w->decay[idx] + d.dt_bias[head];
                const float softplus = dt > 20.f ? dt : log1pf(expf(dt));
                // GGUF ssm_a is already -exp(A_log)
                float g = softplus * d.ssm_a[head];
                if (decay_min < 0.f) g = fminf(fmaxf(g, decay_min), 0.f);
                w->decay[idx] = expf(g);
            }
        } else if (head < 96) {
            convolve<9216, 128>(head - 24, lane, w->k + r * 9216, k, d.conv_k);
            const int idx = r * 72 + (head - 24);
            if (!lane) w->beta[idx] = sigmoid(w->beta[idx]);
        } else {
            convolve<4608, 64>(head - 96, lane, w->v + r * 4608, v, d.conv_v);
        }
        if (save.snapshots && r + 1 < n) {
            auto& dst = save.snapshots[r].layers[save.layer];
            if (head < 24) save_history<3072, 128>(head, lane, state->q, dst.q);
            else if (head < 96) save_history<9216, 128>(head - 24, lane, state->k, dst.k);
            else save_history<4608, 64>(head - 96, lane, state->v, dst.v);
        }
    }
}

// GGUF stores k, v, beta in update-major order: (step=0..2, head=0..23, dim).
// Both prompt and decode use 1,536 warps (1 v-row per warp, 4.8 CTAs/SM) with float4 state & __ldg loads.
template <bool Save>
__global__ void __launch_bounds__(128)
update_kernel(DeltaWork* __restrict__ w, DeltaState* __restrict__ state, int n, Verification save) {
    const int h = blockIdx.y;
    const int v = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    float4 s = reinterpret_cast<const float4*>(state->s[h][v])[lane];
    const float* __restrict__ k_base = w->k;
    const float* __restrict__ q_base = w->q;
    const float* __restrict__ v_base = w->v;
    const float* __restrict__ b_base = w->beta;
    const float* __restrict__ d_base = w->decay;
    const float* __restrict__ g_base = w->gate;
    float* __restrict__ y_base = w->y;
    for (int r = 0; r < n; ++r) {
        const int head = r * 24 + h;
        const float dec = __ldg(d_base + head);
        s.x *= dec; s.y *= dec; s.z *= dec; s.w *= dec;
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int j = r * 72 + step * 24 + h;
            const float4 kv = __ldg(reinterpret_cast<const float4*>(k_base + j * 128) + lane);
            const float pred = fmaf(s.w, kv.w, fmaf(s.z, kv.z, fmaf(s.y, kv.y, s.x * kv.x)));
            const float delta = (__ldg(v_base + j * 64 + v) - warp_sum(pred)) * __ldg(b_base + j);
            s.x = fmaf(delta, kv.x, s.x); s.y = fmaf(delta, kv.y, s.y);
            s.z = fmaf(delta, kv.z, s.z); s.w = fmaf(delta, kv.w, s.w);
        }
        const float4 qv = __ldg(reinterpret_cast<const float4*>(q_base + head * 128) + lane);
        const float y = warp_sum(fmaf(s.w, qv.w, fmaf(s.z, qv.z, fmaf(s.y, qv.y, s.x * qv.x)))) * rsqrtf(128.f);
        if (!lane) {
            const float gate = __ldg(g_base + head * 64 + v);
            y_base[head * 64 + v] = y * gate * sigmoid(gate);
        }
        if constexpr (Save) {
            if (save.snapshots && r + 1 < n) {
                auto& dst = save.snapshots[r].layers[save.layer];
                reinterpret_cast<float4*>(dst.s[h][v])[lane] = s;
            }
        }
    }
    reinterpret_cast<float4*>(state->s[h][v])[lane] = s;
}

__device__ __forceinline__ void mma_f16_16x8x16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Per-chunk FP16 WY scratch for 16-token GDP blocks (48 Householder micro-steps).
// 64 chunks x 24 heads x 20,224 B = 29.63 MiB -> fits inside Work::partial (31.46 MiB) with zero extra VRAM.
struct WyChunk16 {
    uint32_t W[48][64];
    uint32_t U[48][32];
    uint32_t MQK[16][24];
    float gamma[16];
    float g_end[48];
};
static_assert(sizeof(WyChunk16) * ((kPromptChunk + 15) / 16) * 24 <= sizeof(Work::partial));

__global__ void __launch_bounds__(128)
wy16_stage1_kernel(const DeltaWork* __restrict__ w, WyChunk16* __restrict__ chunks, int n) {
    const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = c * 16;
    const int C_act = min(16, n - r0);
    const int M_act = C_act * 3;
    WyChunk16* out = chunks + c * 24 + h;

    __shared__ uint32_t sK[48][68];
    __shared__ uint32_t sQ[16][68];
    __shared__ float sT[48][49];
    __shared__ __half sB_t[128][50];
    __shared__ float sBeta[48];
    __shared__ float sLogG[16];
    __shared__ float sGamma[16];

    if (tid == 0) {
        float lg = 0.f;
        for (int tau = 0; tau < 16; ++tau) {
            if (tau < C_act) lg += logf(fmaxf(w->decay[(r0 + tau) * 24 + h], 1e-30f));
            sLogG[tau] = lg;
            sGamma[tau] = expf(lg);
        }
    }
    if (tid < 48) sBeta[tid] = (tid < M_act) ? w->beta[(r0 + tid / 3) * 72 + (tid % 3) * 24 + h] : 0.f;

    const int r_off = tid >> 5;
    const int col4 = tid & 31;
#pragma unroll
    for (int r = 0; r < 48; r += 4) {
        const int row = r + r_off;
        if (row < M_act) {
            const float4 v = reinterpret_cast<const float4*>(w->k + ((r0 + row / 3) * 72 + (row % 3) * 24 + h) * 128)[col4];
            sK[row][col4 * 2 + 0] = pack_f2h2(v.x, v.y);
            sK[row][col4 * 2 + 1] = pack_f2h2(v.z, v.w);
        } else {
            sK[row][col4 * 2 + 0] = 0u;
            sK[row][col4 * 2 + 1] = 0u;
        }
    }
#pragma unroll
    for (int tau = 0; tau < 16; tau += 4) {
        const int row = tau + r_off;
        if (row < C_act) {
            const float4 v = reinterpret_cast<const float4*>(w->q + ((r0 + row) * 24 + h) * 128)[col4];
            sQ[row][col4 * 2 + 0] = pack_f2h2(v.x, v.y);
            sQ[row][col4 * 2 + 1] = pack_f2h2(v.z, v.w);
        } else {
            sQ[row][col4 * 2 + 0] = 0u;
            sQ[row][col4 * 2 + 1] = 0u;
        }
    }
    __syncthreads();

    if (tid < 16) out->gamma[tid] = sGamma[tid];
    if (tid < 48) {
        const float lg_end = sLogG[C_act - 1];
        out->g_end[tid] = (tid < M_act) ? expf(lg_end - sLogG[tid / 3]) : 0.f;
    }

    for (int tile = warp; tile < 18; tile += 4) {
        if (tile < 12) {
            const int mi = (tile < 2) ? 0 : (tile < 6 ? 1 : 2);
            const int ni = (tile < 2) ? tile : (tile < 6 ? tile - 2 : tile - 6);
            const int rb = mi * 16, cb = ni * 8;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                mma_f16_16x8x16(acc, sK[rb + g][ks + t], sK[rb + g + 8][ks + t],
                                sK[rb + g][ks + t + 4], sK[rb + g + 8][ks + t + 4],
                                sK[cb + g][ks + t], sK[cb + g][ks + t + 4]);
            }
            auto wrL = [&](int r, int col, float v) {
                if (col < r && r < M_act) sT[r][col] = sBeta[r] * expf(sLogG[r / 3] - sLogG[col / 3]) * v;
                else sT[r][col] = (r == col) ? 1.f : 0.f;
            };
            wrL(rb + g, cb + 2 * t, acc[0]);
            wrL(rb + g, cb + 2 * t + 1, acc[1]);
            wrL(rb + g + 8, cb + 2 * t, acc[2]);
            wrL(rb + g + 8, cb + 2 * t + 1, acc[3]);
        } else {
            const int ni = tile - 12, cb = ni * 8;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                mma_f16_16x8x16(acc, sQ[g][ks + t], sQ[g + 8][ks + t],
                                sQ[g][ks + t + 4], sQ[g + 8][ks + t + 4],
                                sK[cb + g][ks + t], sK[cb + g][ks + t + 4]);
            }
            auto scQ = [&](int tau, int a, float v) -> float {
                return (tau < C_act && a < (tau + 1) * 3) ? (v * expf(sLogG[tau] - sLogG[a / 3])) : 0.f;
            };
            out->MQK[g][ni * 4 + t] = pack_f2h2(scQ(g, cb + 2 * t, acc[0]), scQ(g, cb + 2 * t + 1, acc[1]));
            out->MQK[g + 8][ni * 4 + t] = pack_f2h2(scQ(g + 8, cb + 2 * t, acc[2]), scQ(g + 8, cb + 2 * t + 1, acc[3]));
        }
    }
    for (int i = tid; i < 48 * 48; i += 128) {
        const int r = i / 48, col = i % 48;
        if (col > r) sT[r][col] = 0.f;
    }
    __syncthreads();

    if (warp < 3) {
        const int b = warp * 16;
        for (int i = 1; i < 16; ++i) {
            float val = 0.f;
            if (lane < i) {
                float sum = sT[b + i][b + lane];
                for (int k = lane + 1; k < i; ++k) sum = fmaf(sT[b + i][b + k], sT[b + k][b + lane], sum);
                val = -sum;
            }
            __syncwarp();
            if (lane < i) sT[b + i][b + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();
    {
        float m10[2], m21[2], m20a[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float s10 = 0.f, s21 = 0.f, s20 = 0.f;
            for (int k = col; k < 16; ++k) {
                s10 = fmaf(sT[16 + r][k], sT[k][col], s10);
                s21 = fmaf(sT[32 + r][16 + k], sT[16 + k][16 + col], s21);
                s20 = fmaf(sT[32 + r][k], sT[k][col], s20);
            }
            m10[p] = s10; m21[p] = s21; m20a[p] = s20;
        }
        __syncthreads();
        float* sM21 = reinterpret_cast<float*>(sQ);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            sT[16 + r][col] = m10[p]; sT[32 + r][col] = m20a[p]; sM21[idx] = m21[p];
        }
        __syncthreads();
        float t10[2], t21[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float s10 = 0.f, s21 = 0.f;
            for (int k = 0; k <= r; ++k) {
                s10 = fmaf(sT[16 + r][16 + k], sT[16 + k][col], s10);
                s21 = fmaf(sT[32 + r][32 + k], sM21[k * 16 + col], s21);
            }
            t10[p] = -s10; t21[p] = -s21;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            sT[16 + r][col] = t10[p]; sM21[idx] = t21[p];
        }
        __syncthreads();
        float m20[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float sum = sT[32 + r][col];
            for (int k = 0; k < 16; ++k) sum = fmaf(sT[32 + r][16 + k], sT[16 + k][col], sum);
            m20[p] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            sT[32 + r][col] = m20[p]; sT[32 + r][16 + col] = sM21[idx];
        }
        __syncthreads();
        float t20[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float sum = 0.f;
            for (int k = 0; k <= r; ++k) sum = fmaf(sT[32 + r][32 + k], sT[32 + k][col], sum);
            t20[p] = -sum;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid;
            sT[32 + (idx >> 4)][idx & 15] = t20[p];
        }
        __syncthreads();
    }

    for (int a = 0; a < 48; ++a) {
        const float sc = (a < M_act) ? (sBeta[a] * sGamma[a / 3]) : 0.f;
        const __half* kh = reinterpret_cast<const __half*>(sK[a]);
        sB_t[tid][a] = __float2half_rn(__half2float(kh[tid]) * sc);
    }
    __syncthreads();
    auto* sTh = reinterpret_cast<__half(*)[50]>(sK);
    for (int i = tid; i < 48 * 48; i += 128) sTh[i / 48][i % 48] = __float2half_rn(sT[i / 48][i % 48]);
    __syncthreads();

    for (int tile = warp; tile < 48; tile += 4) {
        const int mi = tile >> 4, ni = tile & 15, rb = mi * 16, cb = ni * 8, k_lim = (mi + 1) * 16;
        float acc[4] = {};
        for (int ks = 0; ks < k_lim; ks += 16) {
            const int ks2 = ks >> 1;
            const auto* a0p = reinterpret_cast<const uint32_t*>(sTh[rb + g]);
            const auto* a1p = reinterpret_cast<const uint32_t*>(sTh[rb + g + 8]);
            const auto* bp = reinterpret_cast<const uint32_t*>(sB_t[cb + g]);
            mma_f16_16x8x16(acc, a0p[ks2 + t], a1p[ks2 + t], a0p[ks2 + t + 4], a1p[ks2 + t + 4], bp[ks2 + t], bp[ks2 + t + 4]);
        }
        out->W[rb + g][ni * 4 + t] = pack_f2h2(acc[0], acc[1]);
        out->W[rb + g + 8][ni * 4 + t] = pack_f2h2(acc[2], acc[3]);
    }
    __syncthreads();

    if (tid < 64) {
        for (int a = 0; a < 48; ++a) {
            sB_t[tid][a] = (a < M_act) ? __float2half_rn(w->v[((r0 + a / 3) * 72 + (a % 3) * 24 + h) * 64 + tid] * sBeta[a]) : __float2half(0.f);
        }
    }
    __syncthreads();
    for (int tile = warp; tile < 24; tile += 4) {
        const int mi = tile >> 3, ni = tile & 7, rb = mi * 16, cb = ni * 8, k_lim = (mi + 1) * 16;
        float acc[4] = {};
        for (int ks = 0; ks < k_lim; ks += 16) {
            const int ks2 = ks >> 1;
            const auto* a0p = reinterpret_cast<const uint32_t*>(sTh[rb + g]);
            const auto* a1p = reinterpret_cast<const uint32_t*>(sTh[rb + g + 8]);
            const auto* bp = reinterpret_cast<const uint32_t*>(sB_t[cb + g]);
            mma_f16_16x8x16(acc, a0p[ks2 + t], a1p[ks2 + t], a0p[ks2 + t + 4], a1p[ks2 + t + 4], bp[ks2 + t], bp[ks2 + t + 4]);
        }
        out->U[rb + g][ni * 4 + t] = pack_f2h2(acc[0], acc[1]);
        out->U[rb + g + 8][ni * 4 + t] = pack_f2h2(acc[2], acc[3]);
    }
}

// Fast WY stage1 (variant C): exact bit-for-bit match to wy16_stage1_kernel.
// - Shared memory alias split at 4800 bytes: p1.{sQ[16][68] (4352B) + _pad[112] (448B) = 4800B}
//   aliases p2.sTh[48][50] (4800B), while p1.sT[48][49] aliases p2.sB_t[128][50] starting at byte 4800.
//   Barriers separate phases: after block inversion (__syncthreads()), sQ/sM21 is dead so sT->sTh writes
//   [0, 4800) without clobbering sT; after __syncthreads(), sT is dead so sB_t writes [4800, ...)
//   without clobbering sTh; after __syncthreads(), MMA reads sTh and sB_t.
// - Diagonal 16x16 inversion uses k-ordered column updates in registers (a[8] per lane, split across
//   half = lane >> 4, j = lane & 15) with __shfl_sync pivots, preserving the exact fmaf order of the
//   reference loop while eliminating intra-block shared-memory read-after-write traffic.
__global__ void __launch_bounds__(128)
wy16_stage1_fast_kernel(const DeltaWork* __restrict__ w, WyChunk16* __restrict__ chunks, int n) {
    const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = c * 16;
    const int C_act = min(16, n - r0);
    const int M_act = C_act * 3;
    WyChunk16* out = chunks + c * 24 + h;

    __shared__ uint32_t sK[48][68];
    union alignas(16) SmemAlias {
        struct {
            uint32_t sQ[16][68];
            uint32_t _pad[112];
            float sT[48][49];
        } p1;
        struct {
            __half sTh[48][50];
            __half sB_t[128][50];
        } p2;
    };
    __shared__ SmemAlias smem;
    auto& sQ = smem.p1.sQ;
    auto& sT = smem.p1.sT;
    auto& sTh = smem.p2.sTh;
    auto& sB_t = smem.p2.sB_t;
    __shared__ float sBeta[48];
    __shared__ float sLogG[16];
    __shared__ float sGamma[16];

    if (tid == 0) {
        float lg = 0.f;
        for (int tau = 0; tau < 16; ++tau) {
            if (tau < C_act) lg += logf(fmaxf(w->decay[(r0 + tau) * 24 + h], 1e-30f));
            sLogG[tau] = lg;
            sGamma[tau] = expf(lg);
        }
    }
    if (tid < 48) sBeta[tid] = (tid < M_act) ? w->beta[(r0 + tid / 3) * 72 + (tid % 3) * 24 + h] : 0.f;

    const int r_off = tid >> 5;
    const int col4 = tid & 31;
#pragma unroll
    for (int r = 0; r < 48; r += 4) {
        const int row = r + r_off;
        if (row < M_act) {
            const float4 v = reinterpret_cast<const float4*>(w->k + ((r0 + row / 3) * 72 + (row % 3) * 24 + h) * 128)[col4];
            sK[row][col4 * 2 + 0] = pack_f2h2(v.x, v.y);
            sK[row][col4 * 2 + 1] = pack_f2h2(v.z, v.w);
        } else {
            sK[row][col4 * 2 + 0] = 0u;
            sK[row][col4 * 2 + 1] = 0u;
        }
    }
#pragma unroll
    for (int tau = 0; tau < 16; tau += 4) {
        const int row = tau + r_off;
        if (row < C_act) {
            const float4 v = reinterpret_cast<const float4*>(w->q + ((r0 + row) * 24 + h) * 128)[col4];
            sQ[row][col4 * 2 + 0] = pack_f2h2(v.x, v.y);
            sQ[row][col4 * 2 + 1] = pack_f2h2(v.z, v.w);
        } else {
            sQ[row][col4 * 2 + 0] = 0u;
            sQ[row][col4 * 2 + 1] = 0u;
        }
    }
    __syncthreads();

    if (tid < 16) out->gamma[tid] = sGamma[tid];
    if (tid < 48) {
        const float lg_end = sLogG[C_act - 1];
        out->g_end[tid] = (tid < M_act) ? expf(lg_end - sLogG[tid / 3]) : 0.f;
    }

    for (int tile = warp; tile < 18; tile += 4) {
        if (tile < 12) {
            const int mi = (tile < 2) ? 0 : (tile < 6 ? 1 : 2);
            const int ni = (tile < 2) ? tile : (tile < 6 ? tile - 2 : tile - 6);
            const int rb = mi * 16, cb = ni * 8;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                mma_f16_16x8x16(acc, sK[rb + g][ks + t], sK[rb + g + 8][ks + t],
                                sK[rb + g][ks + t + 4], sK[rb + g + 8][ks + t + 4],
                                sK[cb + g][ks + t], sK[cb + g][ks + t + 4]);
            }
            auto wrL = [&](int r, int col, float v) {
                if (col < r && r < M_act) sT[r][col] = sBeta[r] * expf(sLogG[r / 3] - sLogG[col / 3]) * v;
                else sT[r][col] = (r == col) ? 1.f : 0.f;
            };
            wrL(rb + g, cb + 2 * t, acc[0]);
            wrL(rb + g, cb + 2 * t + 1, acc[1]);
            wrL(rb + g + 8, cb + 2 * t, acc[2]);
            wrL(rb + g + 8, cb + 2 * t + 1, acc[3]);
        } else {
            const int ni = tile - 12, cb = ni * 8;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                mma_f16_16x8x16(acc, sQ[g][ks + t], sQ[g + 8][ks + t],
                                sQ[g][ks + t + 4], sQ[g + 8][ks + t + 4],
                                sK[cb + g][ks + t], sK[cb + g][ks + t + 4]);
            }
            auto scQ = [&](int tau, int a, float v) -> float {
                return (tau < C_act && a < (tau + 1) * 3) ? (v * expf(sLogG[tau] - sLogG[a / 3])) : 0.f;
            };
            out->MQK[g][ni * 4 + t] = pack_f2h2(scQ(g, cb + 2 * t, acc[0]), scQ(g, cb + 2 * t + 1, acc[1]));
            out->MQK[g + 8][ni * 4 + t] = pack_f2h2(scQ(g + 8, cb + 2 * t, acc[2]), scQ(g + 8, cb + 2 * t + 1, acc[3]));
        }
    }
    // Only zero 16x16 blocks strictly above the diagonal; upper triangle inside
    // diagonal blocks is already written by wrL, avoiding concurrent zero writes.
    for (int i = tid; i < 48 * 48; i += 128) {
        const int r = i / 48, col = i % 48;
        if ((col >> 4) > (r >> 4)) sT[r][col] = 0.f;
    }
    __syncthreads();

    if (warp < 3) {
        const int b = warp * 16;
        const int half = lane >> 4;
        const int j = lane & 15;
        float a[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            a[r] = sT[b + (r << 1) + half][b + j];
        }
#pragma unroll
        for (int k = 1; k < 15; ++k) {
            const float pivot = __shfl_sync(0xffffffffu, -a[k >> 1], ((k & 1) << 4) | j);
            if (j < k) {
                if ((k & 1) == 0 && half == 1) {
                    const int r = k >> 1;
                    a[r] = fmaf(sT[b + k + 1][b + k], pivot, a[r]);
                }
#pragma unroll
                for (int r = (k >> 1) + 1; r < 8; ++r) {
                    const int i = (r << 1) + half;
                    a[r] = fmaf(sT[b + i][b + k], pivot, a[r]);
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = (r << 1) + half;
            if (j < i) {
                sT[b + i][b + j] = -a[r];
            }
        }
    }
    __syncthreads();
    {
        float m10[2], m21[2], m20a[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float s10 = 0.f, s21 = 0.f, s20 = 0.f;
#pragma unroll
            for (int k = col; k < 16; ++k) {
                s10 = fmaf(sT[16 + r][k], sT[k][col], s10);
                s21 = fmaf(sT[32 + r][16 + k], sT[16 + k][16 + col], s21);
                s20 = fmaf(sT[32 + r][k], sT[k][col], s20);
            }
            m10[p] = s10; m21[p] = s21; m20a[p] = s20;
        }
        __syncthreads();
        float* sM21 = reinterpret_cast<float*>(sQ);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            sT[16 + r][col] = m10[p]; sT[32 + r][col] = m20a[p]; sM21[idx] = m21[p];
        }
        __syncthreads();
        float t10[2], t21[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float s10 = 0.f, s21 = 0.f;
#pragma unroll
            for (int k = 0; k <= r; ++k) {
                s10 = fmaf(sT[16 + r][16 + k], sT[16 + k][col], s10);
                s21 = fmaf(sT[32 + r][32 + k], sM21[k * 16 + col], s21);
            }
            t10[p] = -s10; t21[p] = -s21;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            sT[16 + r][col] = t10[p]; sM21[idx] = t21[p];
        }
        __syncthreads();
        float m20[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float sum = sT[32 + r][col];
#pragma unroll
            for (int k = 0; k < 16; ++k) sum = fmaf(sT[32 + r][16 + k], sT[16 + k][col], sum);
            m20[p] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            sT[32 + r][col] = m20[p]; sT[32 + r][16 + col] = sM21[idx];
        }
        __syncthreads();
        float t20[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid, r = idx >> 4, col = idx & 15;
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k <= r; ++k) sum = fmaf(sT[32 + r][32 + k], sT[32 + k][col], sum);
            t20[p] = -sum;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid;
            sT[32 + (idx >> 4)][idx & 15] = t20[p];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = tid; i < 48 * 48; i += 128) sTh[i / 48][i % 48] = __float2half_rn(sT[i / 48][i % 48]);
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 48; ++a) {
        const float sc = (a < M_act) ? (sBeta[a] * sGamma[a / 3]) : 0.f;
        const __half* kh = reinterpret_cast<const __half*>(sK[a]);
        sB_t[tid][a] = __float2half_rn(__half2float(kh[tid]) * sc);
    }
    __syncthreads();

    for (int tile = warp; tile < 48; tile += 4) {
        const int mi = tile >> 4, ni = tile & 15, rb = mi * 16, cb = ni * 8, k_lim = (mi + 1) * 16;
        float acc[4] = {};
        for (int ks = 0; ks < k_lim; ks += 16) {
            const int ks2 = ks >> 1;
            const auto* a0p = reinterpret_cast<const uint32_t*>(sTh[rb + g]);
            const auto* a1p = reinterpret_cast<const uint32_t*>(sTh[rb + g + 8]);
            const auto* bp = reinterpret_cast<const uint32_t*>(sB_t[cb + g]);
            mma_f16_16x8x16(acc, a0p[ks2 + t], a1p[ks2 + t], a0p[ks2 + t + 4], a1p[ks2 + t + 4], bp[ks2 + t], bp[ks2 + t + 4]);
        }
        out->W[rb + g][ni * 4 + t] = pack_f2h2(acc[0], acc[1]);
        out->W[rb + g + 8][ni * 4 + t] = pack_f2h2(acc[2], acc[3]);
    }
    __syncthreads();

    if (tid < 64) {
        for (int a = 0; a < 48; ++a) {
            sB_t[tid][a] = (a < M_act) ? __float2half_rn(w->v[((r0 + a / 3) * 72 + (a % 3) * 24 + h) * 64 + tid] * sBeta[a]) : __float2half(0.f);
        }
    }
    __syncthreads();
    for (int tile = warp; tile < 24; tile += 4) {
        const int mi = tile >> 3, ni = tile & 7, rb = mi * 16, cb = ni * 8, k_lim = (mi + 1) * 16;
        float acc[4] = {};
        for (int ks = 0; ks < k_lim; ks += 16) {
            const int ks2 = ks >> 1;
            const auto* a0p = reinterpret_cast<const uint32_t*>(sTh[rb + g]);
            const auto* a1p = reinterpret_cast<const uint32_t*>(sTh[rb + g + 8]);
            const auto* bp = reinterpret_cast<const uint32_t*>(sB_t[cb + g]);
            mma_f16_16x8x16(acc, a0p[ks2 + t], a1p[ks2 + t], a0p[ks2 + t + 4], a1p[ks2 + t + 4], bp[ks2 + t], bp[ks2 + t + 4]);
        }
        out->U[rb + g][ni * 4 + t] = pack_f2h2(acc[0], acc[1]);
        out->U[rb + g + 8][ni * 4 + t] = pack_f2h2(acc[2], acc[3]);
    }
}

__global__ void __launch_bounds__(256)
wy16_stage2_kernel(DeltaWork* __restrict__ w, const WyChunk16* __restrict__ chunks,
                   DeltaState* __restrict__ state, int n, int n_chunks) {
    const int v_blk = blockIdx.x;
    const int h = blockIdx.y;
    const int v0 = v_blk * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    float s_reg[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = wn * 32 + ni * 8 + 2 * t;
        const float* r0p = state->s[h][v0 + wm * 16 + g] + col;
        const float* r1p = state->s[h][v0 + wm * 16 + g + 8] + col;
        s_reg[ni][0] = r0p[0]; s_reg[ni][1] = r0p[1];
        s_reg[ni][2] = r1p[0]; s_reg[ni][3] = r1p[1];
    }

    __shared__ uint32_t sS_h[32][68];
    union ABuf {
        uint32_t w[48][68];
        __half k_t[128][50];
    };
    __shared__ ABuf sA;
    __shared__ __half sU_t[32][50];
    __shared__ uint32_t sU_in[48][16];   // 3 KB: coalesced uint4 prefetch of ch->U[:, v0..v0+31]
    __shared__ float sY[16][33];

    const int w_r_off = tid >> 4;
    const int w_c4 = tid & 15;
    const int u_r_off = tid >> 2;   // 64 rows -> tid < 192 covers 48 rows x 4 uint4 (16 u32 = 32 halves)
    const int u_c4 = tid & 3;

    for (int c = 0; c < n_chunks; ++c) {
        const int r0 = c * 16;
        const int C_act = min(16, n - r0);
        const int M_act = C_act * 3;
        const WyChunk16* ch = chunks + c * 24 + h;

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c2 = wn * 16 + ni * 4 + t;
            sS_h[wm * 16 + g][c2] = pack_f2h2(s_reg[ni][0], s_reg[ni][1]);
            sS_h[wm * 16 + g + 8][c2] = pack_f2h2(s_reg[ni][2], s_reg[ni][3]);
        }
#pragma unroll
        for (int row = 0; row < 48; row += 16) {
            const int r = row + w_r_off;
            reinterpret_cast<uint4*>(sA.w[r])[w_c4] = reinterpret_cast<const uint4*>(ch->W[r])[w_c4];
        }
        if (u_r_off < 48) {
            reinterpret_cast<uint4*>(sU_in[u_r_off])[u_c4] =
                reinterpret_cast<const uint4*>(ch->U[u_r_off] + (v0 >> 1))[u_c4];
        }
        __syncthreads();

        for (int tile = warp; tile < 12; tile += 8) {
            const int mi = tile >> 2, ni = tile & 3;
            const int rb = mi * 16, cb = ni * 8;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                mma_f16_16x8x16(acc, sA.w[rb + g][ks + t], sA.w[rb + g + 8][ks + t],
                                sA.w[rb + g][ks + t + 4], sA.w[rb + g + 8][ks + t + 4],
                                sS_h[cb + g][ks + t], sS_h[cb + g][ks + t + 4]);
            }
            const int r_a = rb + g, r_b = r_a + 8;
            const int c0 = cb + 2 * t, c1 = c0 + 1;
            const __half2 ua = *reinterpret_cast<const __half2*>(&sU_in[r_a][c0 >> 1]);
            const __half2 ub = *reinterpret_cast<const __half2*>(&sU_in[r_b][c0 >> 1]);
            sU_t[c0][r_a] = __float2half_rn(__low2float(ua) - acc[0]);
            sU_t[c1][r_a] = __float2half_rn(__high2float(ua) - acc[1]);
            sU_t[c0][r_b] = __float2half_rn(__low2float(ub) - acc[2]);
            sU_t[c1][r_b] = __float2half_rn(__high2float(ub) - acc[3]);
        }
        __syncthreads();

        {
            const int qr = tid >> 5;
            const int qc4 = tid & 31;
#pragma unroll
            for (int tau = 0; tau < 16; tau += 8) {
                const int r = tau + qr;
                if (r < C_act) {
                    const float gt = ch->gamma[r];
                    const float4 qv = reinterpret_cast<const float4*>(w->q + ((r0 + r) * 24 + h) * 128)[qc4];
                    sA.w[r][qc4 * 2 + 0] = pack_f2h2(qv.x * gt, qv.y * gt);
                    sA.w[r][qc4 * 2 + 1] = pack_f2h2(qv.z * gt, qv.w * gt);
                } else {
                    sA.w[r][qc4 * 2 + 0] = 0u; sA.w[r][qc4 * 2 + 1] = 0u;
                }
            }
            for (int i = tid; i < 16 * 24; i += 256) sA.w[16 + i / 24][i % 24] = ch->MQK[i / 24][i % 24];
        }
        __syncthreads();

        if (warp < 4) {
            const int cb = warp * 8;
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 8) {
                mma_f16_16x8x16(acc, sA.w[g][ks + t], sA.w[g + 8][ks + t],
                                sA.w[g][ks + t + 4], sA.w[g + 8][ks + t + 4],
                                sS_h[cb + g][ks + t], sS_h[cb + g][ks + t + 4]);
            }
#pragma unroll
            for (int ks = 0; ks < 24; ks += 8) {
                const auto* bp = reinterpret_cast<const uint32_t*>(sU_t[cb + g]);
                mma_f16_16x8x16(acc, sA.w[16 + g][ks + t], sA.w[16 + g + 8][ks + t],
                                sA.w[16 + g][ks + t + 4], sA.w[16 + g + 8][ks + t + 4],
                                bp[ks + t], bp[ks + t + 4]);
            }
            const float inv = rsqrtf(128.f);
            const int c0 = cb + 2 * t, c1 = c0 + 1;
            sY[g][c0] = acc[0] * inv; sY[g][c1] = acc[1] * inv;
            sY[g + 8][c0] = acc[2] * inv; sY[g + 8][c1] = acc[3] * inv;
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int tau = idx >> 5, vi = idx & 31;
            if (tau < C_act) {
                const int head = (r0 + tau) * 24 + h;
                const float gv = w->gate[head * 64 + v0 + vi];
                w->y[head * 64 + v0 + vi] = sY[tau][vi] * gv * sigmoid(gv);
            }
        }

        {
            const int kr = tid >> 5;
            const int kc4 = tid & 31;
            const int d0 = kc4 * 4;
#pragma unroll
            for (int row = 0; row < 48; row += 8) {
                const int r = row + kr;
                if (r < M_act) {
                    const float ge = ch->g_end[r];
                    const float4 kv = reinterpret_cast<const float4*>(w->k + ((r0 + r / 3) * 72 + (r % 3) * 24 + h) * 128)[kc4];
                    sA.k_t[d0 + 0][r] = __float2half_rn(kv.x * ge);
                    sA.k_t[d0 + 1][r] = __float2half_rn(kv.y * ge);
                    sA.k_t[d0 + 2][r] = __float2half_rn(kv.z * ge);
                    sA.k_t[d0 + 3][r] = __float2half_rn(kv.w * ge);
                } else {
                    const __half z = __float2half(0.f);
                    sA.k_t[d0 + 0][r] = z; sA.k_t[d0 + 1][r] = z;
                    sA.k_t[d0 + 2][r] = z; sA.k_t[d0 + 3][r] = z;
                }
            }
        }
        __syncthreads();

        const float g_last = ch->gamma[C_act - 1];
        const auto* u0p = reinterpret_cast<const uint32_t*>(sU_t[wm * 16 + g]);
        const auto* u1p = reinterpret_cast<const uint32_t*>(sU_t[wm * 16 + g + 8]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_reg[ni][0] *= g_last; s_reg[ni][1] *= g_last;
            s_reg[ni][2] *= g_last; s_reg[ni][3] *= g_last;
            const int col = wn * 32 + ni * 8 + g;
            const auto* kp = reinterpret_cast<const uint32_t*>(sA.k_t[col]);
#pragma unroll
            for (int ks = 0; ks < 24; ks += 8) {
                mma_f16_16x8x16(s_reg[ni], u0p[ks + t], u1p[ks + t], u0p[ks + t + 4], u1p[ks + t + 4], kp[ks + t], kp[ks + t + 4]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = wn * 32 + ni * 8 + 2 * t;
        float* r0p = state->s[h][v0 + wm * 16 + g] + col;
        float* r1p = state->s[h][v0 + wm * 16 + g + 8] + col;
        r0p[0] = s_reg[ni][0]; r0p[1] = s_reg[ni][1];
        r1p[0] = s_reg[ni][2]; r1p[1] = s_reg[ni][3];
    }
}

__global__ void gated_norm_kernel(DeltaWork* w, const float* norm, float eps) {
    const int j = blockIdx.x * 64 + threadIdx.x;
    const int i = blockIdx.y * 1536 + j;
    const float a = w->y[i], b = w->y[i + 32];
    const float inv = rsqrtf(warp_sum(a * a + b * b) / 64.f + eps);
    w->y[i] = a * inv * norm[j];
    w->y[i + 32] = b * inv * norm[j + 32];
}

__global__ void route_kernel(const float* logits, const float* bias, int* ids, float* weights,
                             float scale, bool norm, bool bias_on_logits) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x;
    const float* lg = logits + r * kExperts;
    int* out_ids = ids + r * kTopK;
    float* out_w = weights + r * kTopK;

    float score[16], key[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        const float lv = lg[e];
        score[i] = sigmoid(lv);
        key[i] = (bias_on_logits ? lv : score[i]) + (bias ? bias[e] : 0.f);
    }
    float sum = 0.f;
    for (int k = 0; k < kTopK; ++k) {
        int id = lane;
        float best = key[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (key[i] > best) {
                id = i * 32 + lane;
                best = key[i];
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float val = __shfl_xor_sync(0xffffffffu, best, d);
            const int other = __shfl_xor_sync(0xffffffffu, id, d);
            if (val > best || (val == best && other < id)) {
                best = val;
                id = other;
            }
        }
        const float s = __shfl_sync(0xffffffffu, score[id / 32], id & 31);
        if (!lane) {
            out_ids[k] = id;
            out_w[k] = s;
        }
        sum += s;
        if ((id & 31) == lane) key[id / 32] = -CUDART_INF_F;
    }
    __syncwarp();
    if (lane < kTopK) {
        const float denom = norm ? fmaxf(sum, 1.e-30f) : 1.f;
        out_w[lane] *= scale / denom;
    }
}

__global__ void relu2_kernel(float* x, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float a = 16.f * tanhf(fmaxf(x[i], 0.f) / 16.f);
        x[i] = a * a;
    }
}

// Basalt PR 3057 fuses the two passes over a prompt expert's hidden
// activations. Retain this translation unit's fast-math tanhf and Lamina's
// finite Q8_1 scale contract, including zero blocks.
__global__ void prompt_relu2_q8_kernel(const float* x, lamina::kernels::BlockQ8_1* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float a = 16.f * tanhf(fmaxf(x[i], 0.f) / 16.f);
    lamina::kernels::q8_1_warp_block(a * a, out + i / 32, i % 32);
}

// Convert eight hidden rows directly to the dense kernel's word-major
// layout. Each warp quantizes one block, then two warps transpose it.
__global__ void prompt_relu2_tiles_kernel(const float* x, int* packed) {
    constexpr int nb = kExpertHidden / 32;
    __shared__ lamina::kernels::BlockQ8_1 tmp[8];
    const int col = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int b = blockIdx.x;
    const int row = blockIdx.y * 8 + col;
    const float a = 16.f * tanhf(fmaxf(x[(row * nb + b) * 32 + lane], 0.f) / 16.f);
    lamina::kernels::q8_1_warp_block(a * a, tmp + col, lane);
    __syncthreads();
    int* q = packed + blockIdx.y * nb * 72;
    const int c = threadIdx.x % 8;
    if (threadIdx.x < 64) {
        const int p = threadIdx.x / 8;
        q[(p * nb + b) * 8 + c] = reinterpret_cast<const int*>(tmp[c].qs)[p];
    }
    if (threadIdx.x < 8) reinterpret_cast<float*>(q + nb * 64)[b * 8 + c] = __low2float(tmp[c].ds);
}

// The peer event and the CPU pool join precede this launch. Load the
// requested rows directly, then combine in the original top-k order.
__global__ void mix_decode_kernel(const float* weights, const float* local, const float* remote,
                                  DecodeRows rows, float* out) {
    const int tok = blockIdx.y;
    const int ch = blockIdx.x * 128 + threadIdx.x;
    float values[kTopK];
#pragma unroll
    for (int i = 0; i < kTopK; ++i) {
        const int slot = tok * kTopK + i;
        const int id = rows.remote[slot];
        const float* row = id ? remote + (id - 1) * kExpertLatent : local + slot * kExpertLatent;
        values[i] = row[ch];
    }
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < kTopK; ++i) v = fmaf(weights[tok * kTopK + i], values[i], v);
    out[tok * kExpertLatent + ch] = v;
}

__global__ void mix_partials_kernel(const float* weights, const float* partial, float* out) {
    const int tok = blockIdx.y;
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const float* w = weights + tok * kTopK;
    const float* p = partial + tok * kTopK * kExpertLatent;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < kTopK; ++i) v = fmaf(w[i], p[i * kExpertLatent + ch], v);
    out[tok * kExpertLatent + ch] = v;
}

__global__ void rms_norm_kernel(const float* x, const float* w, int cols, float eps, float* out) {
    __shared__ float sums[8];
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const float* xr = x + r * cols;
    float* yr = out + r * cols;
    float ss = 0.f;
    for (int j = t; j < cols; j += 256) {
        const float v = xr[j];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((t & 31) == 0) sums[t >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(warp_sum((t & 31) < 8 ? sums[t & 31] : 0.f) / cols + eps);
    for (int j = t; j < cols; j += 256) yr[j] = xr[j] * inv * w[j];
}

__global__ void layernorm_affine_kernel(const float* x, const float* w, const float* b, int cols, float eps, float* out) {
    __shared__ float s_sum[8], s_sq[8];
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const float* xr = x + r * cols;
    float* yr = out + r * cols;
    float sum = 0.f, sq = 0.f;
    for (int j = t; j < cols; j += 256) {
        const float v = xr[j];
        sum += v;
        sq += v * v;
    }
    sum = warp_sum(sum);
    sq = warp_sum(sq);
    if ((t & 31) == 0) {
        s_sum[t >> 5] = sum;
        s_sq[t >> 5] = sq;
    }
    __syncthreads();
    const float mean = warp_sum((t & 31) < 8 ? s_sum[t & 31] : 0.f) / cols;
    const float var = fmaxf(warp_sum((t & 31) < 8 ? s_sq[t & 31] : 0.f) / cols - mean * mean, 0.f);
    const float inv = rsqrtf(var + eps);
    for (int j = t; j < cols; j += 256) {
        const float v = (xr[j] - mean) * inv;
        yr[j] = v * w[j] + (b ? b[j] : 0.f);
    }
}

__global__ void add_inplace_kernel(float* dst, const float* src, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void mtp_pair_norm_kernel(const float* emb_rows, const float* h_rows, const float* norm_e,
                                     const float* norm_h, float* out_2w, float eps) {
    __shared__ float sums[8];
    const int side = blockIdx.x;   // 0 = emb, 1 = h
    const int r = blockIdx.y;
    const int t = threadIdx.x;
    const float* src = (side == 0 ? emb_rows : h_rows) + r * kWidth;
    const float* nw = (side == 0 ? norm_e : norm_h);
    float* dst = out_2w + r * (2 * kWidth) + side * kWidth;
    float ss = 0.f;
    for (int j = t; j < kWidth; j += 256) {
        const float v = src[j];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((t & 31) == 0) sums[t >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(warp_sum((t & 31) < 8 ? sums[t & 31] : 0.f) / kWidth + eps);
    for (int j = t; j < kWidth; j += 256) dst[j] = src[j] * inv * nw[j];
}

// Warp-per-row vectorized GEMV kernels for F32 / BF16 / F16 matrices (handles any n_tok).
// The prompt router shares one F32 weight row across eight tokens.
// Keep each lane's input order identical to the one-token GEMV.
__global__ void router_prompt_kernel(const float4* x, const float4* w, float* y) {
    constexpr int stride = kWidth / 4;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32, first = blockIdx.y * 8;
    float sum[8] = {};
#pragma unroll 2
    for (int i = lane; i < stride; i += 32) {
        const float4 a = w[row * stride + i];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 b = x[(first + c) * stride + i];
            sum[c] = fmaf(a.x, b.x, sum[c]);
            sum[c] = fmaf(a.y, b.y, sum[c]);
            sum[c] = fmaf(a.z, b.z, sum[c]);
            sum[c] = fmaf(a.w, b.w, sum[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float v = warp_sum(sum[c]);
        if (!lane) y[(first + c) * kExperts + row] = v;
    }
}

// Keep each lane's input order identical to f32_gemv_kernel while reading weights once across 2 tokens.
__global__ void f32_gemv_pair_kernel(const float* x, const float* w, float* y, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= n_out) return;
    const int lane = threadIdx.x & 31;
    const int n4 = n_in >> 2;
    const auto* w4 = reinterpret_cast<const float4*>(w + size_t(row) * n_in);
    const auto* x0 = reinterpret_cast<const float4*>(x);
    const auto* x1 = reinterpret_cast<const float4*>(x + size_t(n_in));
    float s0 = 0.f, s1 = 0.f;
    for (int i = lane; i < n4; i += 32) {
        const float4 a = w4[i];
        const float4 b0 = x0[i];
        const float4 b1 = x1[i];
        s0 = fmaf(a.x, b0.x, s0);
        s0 = fmaf(a.y, b0.y, s0);
        s0 = fmaf(a.z, b0.z, s0);
        s0 = fmaf(a.w, b0.w, s0);
        s1 = fmaf(a.x, b1.x, s1);
        s1 = fmaf(a.y, b1.y, s1);
        s1 = fmaf(a.z, b1.z, s1);
        s1 = fmaf(a.w, b1.w, s1);
    }
    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    if (lane == 0) {
        y[row] = s0;
        y[size_t(n_out) + row] = s1;
    }
}

__global__ void f32_gemv_kernel(const float* x, const float* w, float* y, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int tok = blockIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x & 31;
    const float* wr = w + size_t(row) * n_in;
    const float* xt = x + size_t(tok) * n_in;
    float sum = 0.f;
    if ((n_in & 3) == 0) {
        const auto* w4 = reinterpret_cast<const float4*>(wr);
        const auto* x4 = reinterpret_cast<const float4*>(xt);
        const int n4 = n_in >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 a = w4[i];
            const float4 b = x4[i];
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
            sum = fmaf(a.z, b.z, sum);
            sum = fmaf(a.w, b.w, sum);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) sum = fmaf(wr[i], xt[i], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) y[size_t(tok) * n_out + row] = sum;
}

__device__ __forceinline__ uint32_t to_tf32(float f) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ void mma_tf32_16x8x8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 64x64x16 TF32 Tensor Core GEMM for F32 and BF16 prompt projections (n_in % 16 == 0).
template <bool IsBf16>
__global__ void __launch_bounds__(128)
gemm_tf32_64x64_kernel(const float* __restrict__ X, const void* __restrict__ W, float* __restrict__ Y,
                       int K, int M, int N) {
    const int bm = blockIdx.x * 64;
    const int bn = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 32;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ uint32_t sA[64][17];
    __shared__ uint32_t sB[64][17];
    float acc[2][4][4] = {};

    const int row0 = tid >> 1;          // 0..63
    const int col0 = (tid & 1) * 8;     // 0 or 8

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gr = bm + row0;
        if (gr < M) {
            if constexpr (IsBf16) {
                const auto* wr = reinterpret_cast<const __nv_bfloat16*>(W) + size_t(gr) * K + k0 + col0;
#pragma unroll
                for (int i = 0; i < 8; ++i) sA[row0][col0 + i] = to_tf32(__bfloat162float(wr[i]));
            } else {
                const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W) + size_t(gr) * K + k0 + col0);
                const float4 v0 = w4[0], v1 = w4[1];
                sA[row0][col0 + 0] = to_tf32(v0.x); sA[row0][col0 + 1] = to_tf32(v0.y);
                sA[row0][col0 + 2] = to_tf32(v0.z); sA[row0][col0 + 3] = to_tf32(v0.w);
                sA[row0][col0 + 4] = to_tf32(v1.x); sA[row0][col0 + 5] = to_tf32(v1.y);
                sA[row0][col0 + 6] = to_tf32(v1.z); sA[row0][col0 + 7] = to_tf32(v1.w);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sA[row0][col0 + i] = 0u;
        }
        const int gc = bn + row0;
        if (gc < N) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(gc) * K + k0 + col0);
            const float4 v0 = x4[0], v1 = x4[1];
            sB[row0][col0 + 0] = to_tf32(v0.x); sB[row0][col0 + 1] = to_tf32(v0.y);
            sB[row0][col0 + 2] = to_tf32(v0.z); sB[row0][col0 + 3] = to_tf32(v0.w);
            sB[row0][col0 + 4] = to_tf32(v1.x); sB[row0][col0 + 5] = to_tf32(v1.y);
            sB[row0][col0 + 6] = to_tf32(v1.z); sB[row0][col0 + 7] = to_tf32(v1.w);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sB[row0][col0 + i] = 0u;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a[mi][0] = sA[r0][ks + t];
                a[mi][1] = sA[r1][ks + t];
                a[mi][2] = sA[r0][ks + t + 4];
                a[mi][3] = sA[r1][ks + t + 4];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = sB[bc][ks + t];
                const uint32_t b1 = sB[bc][ks + t + 4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    mma_tf32_16x8x8(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wy + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wx + ni * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < M && c0 < N) Y[size_t(c0) * M + r0] = acc[mi][ni][0];
            if (r0 < M && c1 < N) Y[size_t(c1) * M + r0] = acc[mi][ni][1];
            if (r1 < M && c0 < N) Y[size_t(c0) * M + r1] = acc[mi][ni][2];
            if (r1 < M && c1 < N) Y[size_t(c1) * M + r1] = acc[mi][ni][3];
        }
    }
}

__device__ __forceinline__ void mma_bf16_16x8x16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 64x64x32 BF16 Tensor Core GEMM for BF16 or F32 prompt projections (2x throughput vs TF32, n_in % 32 == 0).
template <bool SrcF32>
__global__ void __launch_bounds__(128)
gemm_bf16_64x64_kernel(const float* __restrict__ X, const void* __restrict__ W_void, float* __restrict__ Y,
                       int K, int M, int N) {
    const int bm = blockIdx.x * 64;
    const int bn = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 32;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ uint32_t sA[64][17];   // 64 x 32 bf16 (16 u32 + 1 pad)
    __shared__ uint32_t sB[64][17];
    float acc[2][4][4] = {};

    const int row0 = tid >> 1;         // 0..63
    const int col2 = (tid & 1) * 8;    // 0 or 8 u32 (= 16 bf16)

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gr = bm + row0;
        if (gr < M) {
            if constexpr (SrcF32) {
                const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(W_void) + size_t(gr) * K + k0 + col2 * 2);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 fv = w4[i];
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                    sA[row0][col2 + i * 2 + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                    sA[row0][col2 + i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b1);
                }
            } else {
                const uint4* w4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(W_void) + size_t(gr) * K + k0 + col2 * 2);
                const uint4 v0 = w4[0], v1 = w4[1];
                sA[row0][col2 + 0] = v0.x; sA[row0][col2 + 1] = v0.y;
                sA[row0][col2 + 2] = v0.z; sA[row0][col2 + 3] = v0.w;
                sA[row0][col2 + 4] = v1.x; sA[row0][col2 + 5] = v1.y;
                sA[row0][col2 + 6] = v1.z; sA[row0][col2 + 7] = v1.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sA[row0][col2 + i] = 0u;
        }
        const int gc = bn + row0;
        if (gc < N) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(gc) * K + k0 + col2 * 2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 fv = x4[i];
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                sB[row0][col2 + i * 2 + 0] = *reinterpret_cast<const uint32_t*>(&b0);
                sB[row0][col2 + i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b1);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sB[row0][col2 + i] = 0u;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g, r1 = r0 + 8;
                a[mi][0] = sA[r0][ks + t];
                a[mi][1] = sA[r1][ks + t];
                a[mi][2] = sA[r0][ks + t + 4];
                a[mi][3] = sA[r1][ks + t + 4];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = sB[bc][ks + t];
                const uint32_t b1 = sB[bc][ks + t + 4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    mma_bf16_16x8x16(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wy + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wx + ni * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M && c0 < N) Y[size_t(c0) * M + r0] = acc[mi][ni][0];
            if (r0 < M && c1 < N) Y[size_t(c1) * M + r0] = acc[mi][ni][1];
            if (r1 < M && c0 < N) Y[size_t(c0) * M + r1] = acc[mi][ni][2];
            if (r1 < M && c1 < N) Y[size_t(c1) * M + r1] = acc[mi][ni][3];
        }
    }
}

__global__ void bf16_gemv_kernel(const float* x, const uint16_t* w, float* y, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int tok = blockIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x & 31;
    const auto* wr = reinterpret_cast<const __nv_bfloat16*>(w) + size_t(row) * n_in;
    const float* xt = x + size_t(tok) * n_in;
    float sum = 0.f;
    if ((n_in & 3) == 0) {
        const auto* w2 = reinterpret_cast<const uint2*>(wr);
        const auto* x4 = reinterpret_cast<const float4*>(xt);
        const int n4 = n_in >> 2;
        for (int i = lane; i < n4; i += 32) {
            const uint2 raw = w2[i];
            const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);
            const float4 xv = x4[i];
            sum = fmaf(f01.x, xv.x, sum);
            sum = fmaf(f01.y, xv.y, sum);
            sum = fmaf(f23.x, xv.z, sum);
            sum = fmaf(f23.y, xv.w, sum);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) sum = fmaf(__bfloat162float(wr[i]), xt[i], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) y[size_t(tok) * n_out + row] = sum;
}

__global__ void f16_gemv_kernel(const float* x, const uint16_t* w, float* y, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int tok = blockIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x & 31;
    const auto* wr = reinterpret_cast<const __half*>(w) + size_t(row) * n_in;
    const float* xt = x + size_t(tok) * n_in;
    float sum = 0.f;
    for (int i = lane; i < n_in; i += 32) sum = fmaf(__half2float(wr[i]), xt[i], sum);
    sum = warp_sum(sum);
    if (lane == 0) y[size_t(tok) * n_out + row] = sum;
}

__global__ void gather_rows_kernel(const float* src, const int* idx, float* dst, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c < cols) dst[size_t(r) * cols + c] = src[size_t(idx[r]) * cols + c];
}

__global__ void scatter_rows_kernel(const float* src, const int* idx, float* dst, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c < cols) dst[size_t(idx[r]) * cols + c] = src[size_t(r) * cols + c];
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n_elems) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (i + 1 < n_elems) {
        const float a = fminf(fmaxf(src[i], -65504.f), 65504.f);
        const float b = fminf(fmaxf(src[i + 1], -65504.f), 65504.f);
        const __half2 h2 = __floats2half2_rn(a, b);
        *reinterpret_cast<uint32_t*>(dst + i) = *reinterpret_cast<const uint32_t*>(&h2);
    } else if (i < n_elems) {
        dst[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(src[i], -65504.f), 65504.f)));
    }
}

__global__ void scatter_rows_f16_kernel(const uint16_t* __restrict__ src, const int* __restrict__ idx,
                                        float* __restrict__ dst, int cols) {
    const int r = blockIdx.y;
    const int c = (blockIdx.x * 128 + threadIdx.x) * 2;
    if (c + 1 < cols) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(src + size_t(r) * cols + c);
        const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        *reinterpret_cast<float2*>(dst + size_t(idx[r]) * cols + c) = fv;
    } else if (c < cols) {
        dst[size_t(idx[r]) * cols + c] = __half2float(__ushort_as_half(src[size_t(r) * cols + c]));
    }
}

__global__ void embed_f32_kernel(const float* table, const int* tokens, float* out) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = tokens[r];
    out[size_t(r) * kWidth + i] = (t >= 0 && t < kVocab) ? table[size_t(t) * kWidth + i] : 0.f;
}

__global__ void embed_bf16_kernel(const uint16_t* table, const int* tokens, float* out) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = tokens[r];
    const auto* bt = reinterpret_cast<const __nv_bfloat16*>(table);
    out[size_t(r) * kWidth + i] = (t >= 0 && t < kVocab) ? __bfloat162float(bt[size_t(t) * kWidth + i]) : 0.f;
}

__global__ void embed_f16_kernel(const uint16_t* table, const int* tokens, float* out) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = tokens[r];
    const auto* ht = reinterpret_cast<const __half*>(table);
    out[size_t(r) * kWidth + i] = (t >= 0 && t < kVocab) ? __half2float(ht[size_t(t) * kWidth + i]) : 0.f;
}

}   // namespace

void embed_copy_to_streams(const float* emb_rows, Work* w, int n, cudaStream_t stream) {
    copy_to_streams_kernel<<<dim3(kWidth / 256, n), 256, 0, stream>>>(emb_rows, w);
    check_cuda(cudaGetLastError(), "embed_copy_to_streams");
}

void read_wide(const float* streams, Read read, float* x, int n, float eps, cudaStream_t stream) {
    read_wide_kernel<false><<<n, 256, 0, stream>>>(streams, read, {}, x, nullptr, eps);
    check_cuda(cudaGetLastError(), "read_wide");
}

void read_wide_pair(const float* streams, Read first, Read second, float* x, float* y, int n, float eps,
                    cudaStream_t stream) {
    read_wide_kernel<true><<<dim3(n, 2), 256, 0, stream>>>(streams, first, second, x, y, eps);
    check_cuda(cudaGetLastError(), "read_wide_pair");
}

void write_wide(float* streams, Write write, const float* y, const float* extra, int n, cudaStream_t stream) {
    write_wide_kernel<<<dim3(kWidth / 1024, n), 256, 0, stream>>>(streams, write, y, extra);
    check_cuda(cudaGetLastError(), "write_wide");
}

void write_read_wide(float* streams, Write write, const float* y, const float* extra,
                     Read read, float* x, int n, float eps, cudaStream_t stream) {
    write_read_wide_kernel<false><<<n, 256, 0, stream>>>(streams, write, y, extra, read, {}, x, nullptr, eps);
    check_cuda(cudaGetLastError(), "write_read_wide");
}

void write_read_wide_pair(float* streams, Write write, const float* y, const float* extra,
                          Read first, Read second, float* x, float* z, int n, float eps, cudaStream_t stream) {
    write_read_wide_kernel<true><<<n, 256, 0, stream>>>(streams, write, y, extra, first, second, x, z, eps);
    check_cuda(cudaGetLastError(), "write_read_wide_pair");
}

void delta_product(const DeltaWeights& d, Work* work, DeltaState* state, int n,
                   float decay_min, float rms_eps, cudaStream_t stream, Verification save) {
    auto* w = &work->delta;
    if (n > stripe && !save.snapshots) {
        const int chunks = (n + stripe - 1) / stripe;
        auto* history = reinterpret_cast<History*>(work->partial);
        history_kernel<<<dim3(16896 / 128, chunks), 128, 0, stream>>>(w, state, history);
        conv_kernel<true><<<dim3(42, chunks), 128, 0, stream>>>(d, w, state, n, decay_min, save, history);
        if (n >= 64) {
            const int nc = (n + 15) / 16;
            auto* wy = reinterpret_cast<WyChunk16*>(work->partial);
            const char* fast_env = std::getenv("LAMINA_NEMO_MIXER_FAST");
            if (fast_env && std::strcmp(fast_env, "1") == 0) {
                wy16_stage1_fast_kernel<<<dim3(nc, 24), 128, 0, stream>>>(w, wy, n);
            } else {
                wy16_stage1_kernel<<<dim3(nc, 24), 128, 0, stream>>>(w, wy, n);
            }
            wy16_stage2_kernel<<<dim3(2, 24), 256, 0, stream>>>(w, wy, state, n, nc);
        } else {
            update_kernel<false><<<dim3(16, 24), 128, 0, stream>>>(w, state, n, save);
        }
    } else {
        conv_kernel<false><<<42, 128, 0, stream>>>(d, w, state, n, decay_min, save, nullptr);
        if (save.snapshots) update_kernel<true><<<dim3(16, 24), 128, 0, stream>>>(w, state, n, save);
        else update_kernel<false><<<dim3(16, 24), 128, 0, stream>>>(w, state, n, save);
    }
    gated_norm_kernel<<<dim3(24, n), 32, 0, stream>>>(w, d.o_norm, rms_eps);
    check_cuda(cudaGetLastError(), "delta_product");
}

void route_topk(const float* logits, const float* bias, int* ids, float* weights, int n,
                float scale, bool norm, bool bias_on_logits, cudaStream_t stream) {
    route_kernel<<<n, 32, 0, stream>>>(logits, bias, ids, weights, scale, norm, bias_on_logits);
    check_cuda(cudaGetLastError(), "route_topk");
}

void clamped_relu2(float* x, int n, cudaStream_t stream) {
    relu2_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
    check_cuda(cudaGetLastError(), "clamped_relu2");
}

void prompt_relu2_tiles(const float* x, uint8_t* out, int rows, cudaStream_t stream) {
    prompt_relu2_tiles_kernel<<<dim3(kExpertHidden / 32, rows / 8), 256, 0, stream>>>(
        x, reinterpret_cast<int*>(out));
    check_cuda(cudaGetLastError(), "prompt_relu2_tiles");
}

void prompt_relu2_q8(const float* x, uint8_t* out, int rows, cudaStream_t stream) {
    static_assert(kExpertHidden % 256 == 0);
    prompt_relu2_q8_kernel<<<rows * (kExpertHidden / 256), 256, 0, stream>>>(
        x, reinterpret_cast<lamina::kernels::BlockQ8_1*>(out));
    check_cuda(cudaGetLastError(), "prompt_relu2_q8");
}

void mix_decode(const float* weights, const float* local, const float* remote, DecodeRows rows,
                float* out, int n, cudaStream_t stream) {
    mix_decode_kernel<<<dim3(kExpertLatent / 128, n), 128, 0, stream>>>(weights, local, remote, rows, out);
    check_cuda(cudaGetLastError(), "mix_decode");
}

void mix_partials(const float* weights, const float* partial, float* out, int n, cudaStream_t stream) {
    mix_partials_kernel<<<dim3(kExpertLatent / 128, n), 128, 0, stream>>>(weights, partial, out);
    check_cuda(cudaGetLastError(), "mix_partials");
}

void rms_norm_rows(const float* x, const float* w, int n, int cols, float eps, float* out, cudaStream_t stream) {
    rms_norm_kernel<<<n, 256, 0, stream>>>(x, w, cols, eps, out);
    check_cuda(cudaGetLastError(), "rms_norm_rows");
}

void layernorm_affine_rows(const float* x, const float* w, const float* b, int n, int cols, float eps, float* out, cudaStream_t stream) {
    layernorm_affine_kernel<<<n, 256, 0, stream>>>(x, w, b, cols, eps, out);
    check_cuda(cudaGetLastError(), "layernorm_affine_rows");
}

void add_inplace(float* dst, const float* src, int n, cudaStream_t stream) {
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
    check_cuda(cudaGetLastError(), "add_inplace");
}

void mtp_pair_norm(const float* emb_rows, const float* h_rows, const float* norm_e, const float* norm_h,
                   float* out_2w, int n, float eps, cudaStream_t stream) {
    mtp_pair_norm_kernel<<<dim3(2, n), 256, 0, stream>>>(emb_rows, h_rows, norm_e, norm_h, out_2w, eps);
    check_cuda(cudaGetLastError(), "mtp_pair_norm");
}

void f32_gemv_rows(const float* x, const float* w, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream) {
    if (n_tok >= 32 && (n_in & 31) == 0 && n_out >= 16) {
        gemm_bf16_64x64_kernel<true><<<dim3((n_out + 63) / 64, (n_tok + 63) / 64), 128, 0, stream>>>(
            x, w, y, n_in, n_out, n_tok);
        check_cuda(cudaGetLastError(), "f32_gemv_rows/bf16_tc");
        return;
    }
    if (n_tok >= 32 && (n_in & 15) == 0 && n_out >= 16) {
        gemm_tf32_64x64_kernel<false><<<dim3((n_out + 63) / 64, (n_tok + 63) / 64), 128, 0, stream>>>(
            x, w, y, n_in, n_out, n_tok);
        check_cuda(cudaGetLastError(), "f32_gemv_rows/tf32");
        return;
    }
    if (n_in == kWidth && n_out == kExperts && n_tok >= 8) {
        const int rows = n_tok / 8 * 8;
        router_prompt_kernel<<<dim3(kExperts / 4, rows / 8), 128, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(w), y);
        x += rows * kWidth;
        y += rows * kExperts;
        n_tok -= rows;
    }
    if (n_tok == 2 && (n_in & 3) == 0) {
        f32_gemv_pair_kernel<<<(n_out + 3) / 4, 128, 0, stream>>>(x, w, y, n_in, n_out);
    } else if (n_tok) {
        f32_gemv_kernel<<<dim3((n_out + 3) / 4, n_tok), 128, 0, stream>>>(x, w, y, n_in, n_out);
    }
    check_cuda(cudaGetLastError(), "f32_gemv_rows");
}

void bf16_gemv_rows(const float* x, const uint16_t* w, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream) {
    if (n_tok >= 32 && (n_in & 31) == 0 && n_out >= 16) {
        gemm_bf16_64x64_kernel<false><<<dim3((n_out + 63) / 64, (n_tok + 63) / 64), 128, 0, stream>>>(
            x, w, y, n_in, n_out, n_tok);
        check_cuda(cudaGetLastError(), "bf16_gemv_rows/bf16_tc");
        return;
    }
    if (n_tok >= 32 && (n_in & 15) == 0 && n_out >= 16) {
        gemm_tf32_64x64_kernel<true><<<dim3((n_out + 63) / 64, (n_tok + 63) / 64), 128, 0, stream>>>(
            x, w, y, n_in, n_out, n_tok);
        check_cuda(cudaGetLastError(), "bf16_gemv_rows/tf32");
        return;
    }
    bf16_gemv_kernel<<<dim3((n_out + 3) / 4, n_tok), 128, 0, stream>>>(x, w, y, n_in, n_out);
    check_cuda(cudaGetLastError(), "bf16_gemv_rows");
}

void f16_gemv_rows(const float* x, const uint16_t* w, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream) {
    f16_gemv_kernel<<<dim3((n_out + 3) / 4, n_tok), 128, 0, stream>>>(x, w, y, n_in, n_out);
    check_cuda(cudaGetLastError(), "f16_gemv_rows");
}

void gather_rows_f32(const float* src, const int* idx, float* dst, int cols, int count, cudaStream_t stream) {
    if (count <= 0) return;
    gather_rows_kernel<<<dim3((cols + 255) / 256, count), 256, 0, stream>>>(src, idx, dst, cols);
    check_cuda(cudaGetLastError(), "gather_rows_f32");
}

void scatter_rows_f32(const float* src, const int* idx, float* dst, int cols, int count, cudaStream_t stream) {
    if (count <= 0) return;
    scatter_rows_kernel<<<dim3((cols + 255) / 256, count), 256, 0, stream>>>(src, idx, dst, cols);
    check_cuda(cudaGetLastError(), "scatter_rows_f32");
}

void f32_to_f16_rows(const float* src, uint16_t* dst, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    f32_to_f16_kernel<<<(n_elems + 511) / 512, 256, 0, stream>>>(src, dst, n_elems);
    check_cuda(cudaGetLastError(), "f32_to_f16_rows");
}

void scatter_rows_f16(const uint16_t* src, const int* idx, float* dst, int cols, int count, cudaStream_t stream) {
    if (count <= 0) return;
    scatter_rows_f16_kernel<<<dim3((cols + 255) / 256, count), 128, 0, stream>>>(src, idx, dst, cols);
    check_cuda(cudaGetLastError(), "scatter_rows_f16");
}

void embed_f32_rows(const float* table, const int* tokens, float* out, int n, cudaStream_t stream) {
    embed_f32_kernel<<<dim3(kWidth / 256, n), 256, 0, stream>>>(table, tokens, out);
    check_cuda(cudaGetLastError(), "embed_f32_rows");
}

void embed_bf16_rows(const uint16_t* table, const int* tokens, float* out, int n, cudaStream_t stream) {
    embed_bf16_kernel<<<dim3(kWidth / 256, n), 256, 0, stream>>>(table, tokens, out);
    check_cuda(cudaGetLastError(), "embed_bf16_rows");
}

__global__ void add_wide_routed_kernel(float* __restrict__ streams, const float* __restrict__ w,
                                         const float* __restrict__ routed) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= kWidth / 4) return;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float4 r = reinterpret_cast<const float4*>(routed + size_t(row) * kWidth)[j];
    float4* s0 = reinterpret_cast<float4*>(streams + size_t(row) * 3 * kWidth);
    float4* s1 = s0 + kWidth / 4;
    float4* s2 = s1 + kWidth / 4;
    float4 v0 = s0[j], v1 = s1[j], v2 = s2[j];
    v0.x += w0 * r.x; v0.y += w0 * r.y; v0.z += w0 * r.z; v0.w += w0 * r.w;
    v1.x += w1 * r.x; v1.y += w1 * r.y; v1.z += w1 * r.z; v1.w += w1 * r.w;
    v2.x += w2 * r.x; v2.y += w2 * r.y; v2.z += w2 * r.z; v2.w += w2 * r.w;
    s0[j] = v0; s1[j] = v1; s2[j] = v2;
}

__global__ void accum_weighted_rows_f32_kernel(const float* __restrict__ src,
                                               const int32_t* __restrict__ global_slots,
                                               const float* __restrict__ routing,
                                               float* __restrict__ mixture,
                                               int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= cols) return;
    const int s = global_slots[r];
    const int tok = s / kTopK;
    const float w = routing[s];
    atomicAdd(&mixture[size_t(tok) * cols + c], w * src[size_t(r) * cols + c]);
}

__global__ void add_f16_to_f32_inplace_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += __half2float(*reinterpret_cast<const __half*>(&src[i]));
}

void add_f16_to_f32_inplace(float* dst, const uint16_t* src, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    add_f16_to_f32_inplace_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(dst, src, n_elems);
    check_cuda(cudaGetLastError(), "add_f16_to_f32_inplace");
}

void add_wide_routed(float* streams, const float* w, const float* routed, int n, cudaStream_t stream) {
    if (n <= 0) return;
    add_wide_routed_kernel<<<dim3((kWidth / 4 + 255) / 256, n), 256, 0, stream>>>(streams, w, routed);
    check_cuda(cudaGetLastError(), "add_wide_routed");
}

void accum_weighted_rows_f32(const float* src, const int* global_slots, const float* routing,
                             float* mixture, int cols, int count, cudaStream_t stream) {
    if (count <= 0) return;
    accum_weighted_rows_f32_kernel<<<dim3((cols + 255) / 256, count), 256, 0, stream>>>(
        src, global_slots, routing, mixture, cols);
    check_cuda(cudaGetLastError(), "accum_weighted_rows_f32");
}

void embed_f16_rows(const uint16_t* table, const int* tokens, float* out, int n, cudaStream_t stream) {
    embed_f16_kernel<<<dim3(kWidth / 256, n), 256, 0, stream>>>(table, tokens, out);
    check_cuda(cudaGetLastError(), "embed_f16_rows");
}

namespace {

struct __align__(2) NemoQ8_0Block {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(NemoQ8_0Block) == 34, "Q8_0 AoS block must be 34 bytes");

__device__ __forceinline__ void nemo_q80_mma32(int d[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

__device__ __forceinline__ const NemoQ8_0Block* nemo_q80_load_w_block_ptr(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    size_t w_row_bytes, int gr, int M0, int kb) {
    const uint8_t* row_ptr = (gr < M0)
        ? (W0 + size_t(gr) * w_row_bytes)
        : (W1 + size_t(gr - M0) * w_row_bytes);
    return reinterpret_cast<const NemoQ8_0Block*>(row_ptr) + kb;
}

__device__ __forceinline__ void nemo_q80_store_grouped_y(
    float* __restrict__ Y0, float* __restrict__ Y1,
    int M0, int M1, int N, int r, int c, float val) {
    if (c < N) {
        if (r < M0) {
            Y0[size_t(c) * M0 + r] = val;
        } else if (r < M0 + M1) {
            Y1[size_t(c) * M1 + (r - M0)] = val;
        }
    }
}

__global__ void __launch_bounds__(128, 4)
nemo_q80_grouped_32x32_128t_dm_kernel(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                                      size_t w_row_bytes, const uint32_t* __restrict__ Xq,
                                      const float* __restrict__ Xd, float* __restrict__ Y0,
                                      float* __restrict__ Y1, int nb, int M0, int M1, int N) {
    const int bm = blockIdx.x * 32;
    const int bn = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 16;
    const int wx = (warp & 1) * 16;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int M_tot = M0 + M1;

    __shared__ uint32_t sA[2][32][9];
    __shared__ uint32_t sB[2][32][9];
    __shared__ float sAd[2][32];
    __shared__ float sBd[2][32];

    const int ar = tid >> 2;
    const int ah = tid & 3;
    const int bc = tid >> 2;
    const int bh = (tid & 3) * 2;
    const int gr = bm + ar;
    const int gc = bn + bc;

    auto ld = [&](int kb, uint32_t& aq0, uint32_t& aq1, float& ad, uint2& xb, float& xbd) {
        if (gr < M_tot) {
            const NemoQ8_0Block* wb = nemo_q80_load_w_block_ptr(W0, W1, w_row_bytes, gr, M0, kb);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wb->qs) + ah * 4;
            aq0 = uint32_t(w16[0]) | (uint32_t(w16[1]) << 16);
            aq1 = uint32_t(w16[2]) | (uint32_t(w16[3]) << 16);
            if (ah == 0) ad = __half2float(wb->d);
        } else {
            aq0 = 0u;
            aq1 = 0u;
            ad = 0.0f;
        }
        if (gc < N) {
            xb = *reinterpret_cast<const uint2*>(Xq + (size_t(kb) * N + gc) * 8 + bh);
            if (bh == 0) xbd = Xd[size_t(kb) * N + gc];
        } else {
            xb = make_uint2(0u, 0u);
            xbd = 0.0f;
        }
    };

    auto stf = [&](int st, uint32_t aq0, uint32_t aq1, float ad, const uint2& xb, float xbd) {
        sA[st][ar][ah * 2 + 0] = aq0;
        sA[st][ar][ah * 2 + 1] = aq1;
        if (ah == 0) sAd[st][ar] = ad;
        sB[st][bc][bh + 0] = xb.x;
        sB[st][bc][bh + 1] = xb.y;
        if (bh == 0) sBd[st][bc] = xbd;
    };

    float acc[2][4] = {};
    uint32_t aq0 = 0u, aq1 = 0u;
    float ad = 0.0f, xbd = 0.0f;
    uint2 xb = make_uint2(0u, 0u);

    ld(0, aq0, aq1, ad, xb, xbd);
    stf(0, aq0, aq1, ad, xb, xbd);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) ld(kb + 1, aq0, aq1, ad, xb, xbd);

        const int r0 = wy + g;
        const int r1 = r0 + 8;
        const uint32_t a0 = sA[cur][r0][t];
        const uint32_t a1 = sA[cur][r1][t];
        const uint32_t a2 = sA[cur][r0][t + 4];
        const uint32_t a3 = sA[cur][r1][t + 4];
        const float ad0 = sAd[cur][r0];
        const float ad1 = sAd[cur][r1];

        uint32_t b0[2], b1[2];
        float bd0[2], bd1[2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_idx = wx + ni * 8 + g;
            b0[ni] = sB[cur][c_idx][t];
            b1[ni] = sB[cur][c_idx][t + 4];
            bd0[ni] = sBd[cur][wx + ni * 8 + 2 * t];
            bd1[ni] = sBd[cur][wx + ni * 8 + 2 * t + 1];
        }

        int dm[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            nemo_q80_mma32(dm[ni], int(a0), int(a1), int(a2), int(a3), int(b0[ni]), int(b1[ni]));
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[ni][0] = fmaf(float(dm[ni][0]), ad0 * bd0[ni], acc[ni][0]);
            acc[ni][1] = fmaf(float(dm[ni][1]), ad0 * bd1[ni], acc[ni][1]);
            acc[ni][2] = fmaf(float(dm[ni][2]), ad1 * bd0[ni], acc[ni][2]);
            acc[ni][3] = fmaf(float(dm[ni][3]), ad1 * bd1[ni], acc[ni][3]);
        }

        if (kb + 1 < nb) stf(nxt, aq0, aq1, ad, xb, xbd);
        __syncthreads();
    }

    const int gr0 = bm + wy + g;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c0 = bn + wx + ni * 8 + 2 * t;
        nemo_q80_store_grouped_y(Y0, Y1, M0, M1, N, gr0, c0, acc[ni][0]);
        nemo_q80_store_grouped_y(Y0, Y1, M0, M1, N, gr0, c0 + 1, acc[ni][1]);
        nemo_q80_store_grouped_y(Y0, Y1, M0, M1, N, gr1, c0, acc[ni][2]);
        nemo_q80_store_grouped_y(Y0, Y1, M0, M1, N, gr1, c0 + 1, acc[ni][3]);
    }
}

}   // namespace

void q80_grouped_beta_decay_tc(const void* w0, const void* w1, const void* x_packed,
                               float* y0, float* y1, int n_in, int m0, int m1, int n,
                               cudaStream_t stream) {
    const int nb = n_in / 32;
    const size_t w_row_bytes = size_t(nb) * sizeof(NemoQ8_0Block);
    const auto* xq = reinterpret_cast<const uint32_t*>(x_packed);
    const auto* xd = reinterpret_cast<const float*>(xq + size_t(nb) * n * 8);
    nemo_q80_grouped_32x32_128t_dm_kernel<<<dim3((m0 + m1 + 31) / 32, (n + 31) / 32), 128, 0, stream>>>(
        static_cast<const uint8_t*>(w0), static_cast<const uint8_t*>(w1), w_row_bytes,
        xq, xd, y0, y1, nb, m0, m1, n);
    check_cuda(cudaGetLastError(), "q80_grouped_beta_decay_tc");
}

}   // namespace lamina::nemochonk
