// src/inkling2/inkling2_kernels.cuh - Inkling 2's own steps as kernels, for inkling2_engine.cu: the depth mix over the
// block inputs, the loop's messages and gates, the norms with their q8_1 images, the causal convolutions and their
// state, the attention with its distance bias and sink over a window ring or a range of cells, the router, the experts'
// sum, a prompt chunk's grouping of its routed entries.  A forward is T rows of consecutive positions of one sequence
// (a decode forward's 1..kMaxT, a prompt chunk's up to thousands); row t of a buffer [T][n] is n floats at t * n.  The
// matrix products are the shared kernels' (native_mmvq, native_mma, native_expert_grouped, MMQ, nvfp4_gemm, gemm32).
//
// The model as llama.cpp computes it (src/models/inkling2.cpp); the numbers behind the constants are in
// lamina/inkling2/geometry.hpp.
#pragma once

#include "inkling2_types.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/inkling2/kernel_sizes.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/fa_tile32.cuh"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/q8_1_il16.hpp"
#include "lamina/kernels/q8_halves.cuh"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace ik {
using lamina::kernels::BlockQ8_1;

using lamina::kQ8_0Bytes;
using lamina::kQ8_1Bytes;

using lamina::kernels::cp_async16;
using lamina::kernels::cp_async8;
using lamina::kernels::cp_commit;
using lamina::kernels::cp_wait;
using lamina::kernels::gated;
using lamina::kernels::h2;
using lamina::kernels::half_range;
using lamina::kernels::ldsm4;
using lamina::kernels::ldsm4t;
using lamina::kernels::mma16816;
using lamina::kernels::q8_1_ds;
using lamina::kernels::q8_1_quant;
using lamina::kernels::q8_1_warp_block;
using lamina::kernels::sigmoid_fast;
using lamina::kernels::silu_fast;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;

// An element of a kernel parameter's small array by a value known only at run time.  Indexing the array itself
// (a.x[c]) makes the compiler copy the struct onto every thread's stack - local memory written and read by each
// thread: a chunk's K and V convolution took 1.2 ms for 65,536 blocks that way, 0.05 without - so the elements are
// selected.
template <class P> __device__ __forceinline__ P at2(P const (&v)[2], int c) { return c == 0 ? v[0] : v[1]; }
template <class P> __device__ __forceinline__ P at3(P const (&v)[3], int c) {
    return c == 0 ? v[0] : c == 1 ? v[1] : v[2];
}

using lamina::kernels::warp_argmax;   // the largest of a warp's (value, index) pairs, the lower index of equals

// ---------------------------------------------------------------------------------------------- block-wide sums
/// K values a thread summed over a block of kTB threads: every thread gets the K block sums (shared `red`: [8][K])
template <int K> __device__ __forceinline__ void block_sums(float (&v)[K], float (*red)[K]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        v[k] = warp_sum(v[k]);
        if (lane == 0) red[warp][k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float s = 0.f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += red[w][k];
        v[k] = s;
    }
    __syncthreads();
}

/// The same in a block of up to 1,024 threads: the warps' sums gathered by the first warp (`red`: [32][K], `tot`: [K])
template <int K> __device__ __forceinline__ void block_sums_wide(float (&v)[K], float (*red)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = (int) (blockDim.x >> 5);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        v[k] = warp_sum(v[k]);
        if (lane == 0) red[warp][k] = v[k];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const float t = warp_sum(lane < nw ? red[lane][k] : 0.f);
            if (lane == 0) tot[k] = t;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = tot[k];
}

// Four values a load: a row kernel's time is its threads' loads in a row (~0.1 us each, whatever they bring), so a
// thread takes its values 16 bytes at a time and keeps them for the kernel's second step.  Rows are 16-byte aligned
// (their buffers, and widths that are multiples of 4).
__device__ __forceinline__ float4 ld4(const float* p, int i4) { return reinterpret_cast<const float4*>(p)[i4]; }
__device__ __forceinline__ void st4(float* p, int i4, float4 v) { reinterpret_cast<float4*>(p)[i4] = v; }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w); }
__device__ __forceinline__ float4 mul4(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }

// ---------------------------------------------------------------------------------------------- the depth mix
/// Before a layer's attention and before its MoE the input is a softmax mix of the RMS-normed block inputs and the
/// current state, a query a mix: scores = state . query / sqrt(N).  `blk`: the block inputs, normed already ([T][N]
/// each); `cur`: the state, raw; `q`: nq queries of N.  out[c] ([T][N]) the mix of query c; `cur_n`, when not null,
/// the normed state (a block's input-to-be).  nq 0: only cur_n.  The loop's messages are the same mix over the
/// previous pass (blk[0] its first block's output, cur its last).
struct MixIn {
    const float* blk[kBlk];
    const float* cur;
    const float* q;
    float* out;     // [nq][T][N]
    float* cur_n;   // [T][N] or null
    int nb, nq, N, T;
};
/// A block a query and a row (a row's queries side by side in the grid: its values come from the cache for all but the
/// first); a thread four values (N <= 4 x its threads), loaded once for the sums and the mix.
/// mix_kernel's work for block (c, t), every thread through to the end: the thread's four values of the mix (zeros
/// past N), stored into `out`, and the normed state into `cur_n`; with no query (nq 0) the state itself, raw, and
/// cur_n alone stored.
__device__ __forceinline__ float4 mix_do(const MixIn& a, int c, int t) {
    const int i4 = threadIdx.x;
    __shared__ float red[32][kBlk + 2];
    __shared__ float tot[kBlk + 2];
    const bool on = i4 < a.N / 4;
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x = z, bl[kBlk];
    float v[kBlk + 2];
#pragma unroll
    for (int k = 0; k < kBlk + 2; ++k) v[k] = 0.f;
#pragma unroll
    for (int j = 0; j < kBlk; ++j) bl[j] = z;
    if (on) {
        x = ld4(a.cur + (size_t) t * a.N, i4);
        const float4 q = a.nq > 0 ? ld4(a.q + (size_t) c * a.N, i4) : z;
        v[kBlk] = dot4(x, x);
        v[kBlk + 1] = dot4(x, q);
#pragma unroll
        for (int j = 0; j < kBlk; ++j)
            if (j < a.nb) {
                bl[j] = ld4(a.blk[j] + (size_t) t * a.N, i4);
                v[j] = dot4(bl[j], q);
            }
    }
    block_sums_wide<kBlk + 2>(v, red, tot);
    const float inv = rsqrtf(v[kBlk] / (float) a.N + 1e-6f);
    const float4 xn = mul4(x, inv);
    if (a.nq == 0) {
        if (on) st4(a.cur_n + (size_t) t * a.N, i4, xn);
        return x;
    }
    // softmax over the nb block inputs and the state (the state's term the last of the sum)
    const float sc = rsqrtf((float) a.N);
    const float s_cur = v[kBlk + 1] * inv * sc;
    float s[kBlk], mx = s_cur;
#pragma unroll
    for (int j = 0; j < kBlk; ++j) {
        s[j] = v[j] * sc;
        if (j < a.nb) mx = fmaxf(mx, s[j]);
    }
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kBlk; ++j)
        if (j < a.nb) {
            s[j] = __expf(s[j] - mx);
            sum += s[j];
        }
    const float e_cur = __expf(s_cur - mx);
    sum += e_cur;
    const float r = 1.0f / sum;
    float4 y = mul4(xn, e_cur * r);
#pragma unroll
    for (int j = 0; j < kBlk; ++j)
        if (j < a.nb) {
            const float wj = s[j] * r;
            y = make_float4(y.x + wj * bl[j].x, y.y + wj * bl[j].y, y.z + wj * bl[j].z, y.w + wj * bl[j].w);
        }
    if (!on) return y;
    st4(a.out + ((size_t) c * a.T + t) * a.N, i4, y);
    if (c == 0 && a.cur_n) st4(a.cur_n + (size_t) t * a.N, i4, xn);
    return y;
}
__global__ void __launch_bounds__(kWide) mix_kernel(MixIn a) { (void) mix_do(a, blockIdx.x, blockIdx.y); }

// ---------------------------------------------------------------------------------------------- the loop's gates
/// A looped layer's input u takes the previous pass's message m: (1 - tanh(F h)) u + tanh(G h) m, h = D [u / rms(u);
/// m / rms(m)].  D [R][2N], F and G [N][R] (GGUF rows).  n inputs a launch (the attention's three, or the MoE's one).
struct CtrlIn {
    const float* u[3];
    const float* m[3];
    const float* D[3];
    const float* G[3];
    const float* F[3];
    float* out[3];
    float* h;   // [n][T][R]
    int n, N, R;
};
constexpr int kRankMax = lamina::inkling2::sizes::kRankMax;
/// h: a block a row, an input and RB of the R outputs (grid (R / RB, T, n)); a thread four values of each half
template <int RB> __global__ void __launch_bounds__(kWide) ctrl_h_kernel(CtrlIn a) {
    const int r0 = blockIdx.x * RB, t = blockIdx.y, c = blockIdx.z, i4 = threadIdx.x;
    __shared__ float red[32][2 + 2 * RB];
    __shared__ float tot[2 + 2 * RB];
    float v[2 + 2 * RB];
#pragma unroll
    for (int q = 0; q < 2 + 2 * RB; ++q) v[q] = 0.f;
    if (i4 < a.N / 4) {
        const float4 u = ld4(a.u[c] + (size_t) t * a.N, i4), m = ld4(a.m[c] + (size_t) t * a.N, i4);
        v[0] = dot4(u, u);
        v[1] = dot4(m, m);
#pragma unroll
        for (int q = 0; q < RB; ++q) {
            const float* d = a.D[c] + (size_t) (r0 + q) * 2 * a.N;
            v[2 + 2 * q] = dot4(ld4(d, i4), u);
            v[3 + 2 * q] = dot4(ld4(d + a.N, i4), m);
        }
    }
    block_sums_wide<2 + 2 * RB>(v, red, tot);
    if (threadIdx.x == 0)
#pragma unroll
        for (int q = 0; q < RB; ++q)
            a.h[((size_t) c * gridDim.y + t) * a.R + r0 + q] =
                v[2 + 2 * q] * rsqrtf(v[0] / (float) a.N + 1e-6f) + v[3 + 2 * q] * rsqrtf(v[1] / (float) a.N + 1e-6f);
}
/// the gated rows: four threads an output, each a quarter of its R products in 16-byte loads (R a multiple of 16; a
/// thread alone took as long as its 2 R loads in a row).  Grid (ceil(4 N / kTB), T, n).
__global__ void __launch_bounds__(kTB) ctrl_apply_kernel(CtrlIn a) {
    const int t = blockIdx.y, c = blockIdx.z;
    const int i = (blockIdx.x * kTB + threadIdx.x) >> 2, part = threadIdx.x & 3;
    __shared__ float h[kRankMax];
    if (threadIdx.x < a.R) h[threadIdx.x] = a.h[((size_t) c * gridDim.y + t) * a.R + threadIdx.x];
    __syncthreads();
    float sg = 0.f, sf = 0.f;
    if (i < a.N) {
        const int per = a.R / 4;   // a thread's products
        const float4* g = reinterpret_cast<const float4*>(a.G[c] + (size_t) i * a.R + part * per);
        const float4* f = reinterpret_cast<const float4*>(a.F[c] + (size_t) i * a.R + part * per);
        const float* hp = h + part * per;
        for (int k = 0; k < per / 4; ++k) {
            const float4 gv = g[k], fv = f[k];
            const float h0 = hp[4 * k], h1 = hp[4 * k + 1], h2 = hp[4 * k + 2], h3 = hp[4 * k + 3];
            sg += gv.x * h0 + gv.y * h1 + gv.z * h2 + gv.w * h3;
            sf += fv.x * h0 + fv.y * h1 + fv.z * h2 + fv.w * h3;
        }
    }
    sg += __shfl_xor_sync(0xffffffffu, sg, 1);
    sg += __shfl_xor_sync(0xffffffffu, sg, 2);
    sf += __shfl_xor_sync(0xffffffffu, sf, 1);
    sf += __shfl_xor_sync(0xffffffffu, sf, 2);
    if (i >= a.N || part != 0) return;
    const size_t at = (size_t) t * a.N + i;
    a.out[c][at] = (1.0f - tanhf(sf)) * a.u[c][at] + tanhf(sg) * a.m[c][at];
}

// ---------------------------------------------------------------------------------------------- a layer split
/// The rows that carry a forward's state from a card to the next one: T rows of each of n buffers ([cap][N] each)
/// packed in a row for the copy (OUT), and unpacked on the other side.  Grid (ceil(N / 4 / kTB), T, n).
struct CarryIn {
    float* buf[kCarry];
    float* pack;
    int N, T;
};
template <bool OUT> __global__ void __launch_bounds__(kTB) carry_kernel(CarryIn a) {
    const int i4 = blockIdx.x * kTB + threadIdx.x, t = blockIdx.y, s = blockIdx.z;
    if (i4 >= a.N / 4) return;
    float* b = a.buf[0];
#pragma unroll
    for (int i = 1; i < kCarry; ++i) b = s == i ? a.buf[i] : b;
    float4* const row = reinterpret_cast<float4*>(b + (size_t) t * a.N);
    float4* const packed = reinterpret_cast<float4*>(a.pack + ((size_t) s * a.T + t) * a.N);
    if (OUT) packed[i4] = row[i4];
    else row[i4] = packed[i4];
}

// ---------------------------------------------------------------------------------------------- norms
/// y = x rsqrt(mean(x^2) + eps) w, and its q8_1 image (N / 32 blocks) where q is not null; n inputs a launch.  il:
/// the image's blocks interleaved (q8_1_il16.hpp), as the experts' NVFP4 kernels read them.  bm, pm,
/// dl, sl (with q, not with il): the rows as the columns of native_quantize_q8_1_il's copy too (native_q8_1_il_view),
/// cp its columns' pitch - what the products of several columns read.
struct NormIn {
    const float* x[3];
    const float* w[3];
    float* y[3];
    BlockQ8_1* q[3];
    int* bm[3];
    int* pm[3];
    float* dl[3];
    float* sl[3];
    int n, N, cp;
    float eps;
    bool il;
};
/// norm_kernel's work for row t of input c, the thread's four values in x (zeros past N)
__device__ __forceinline__ void norm_do(const NormIn& a, int t, int c, float4 x) {
    const int i4 = threadIdx.x;
    __shared__ float red[32][1];
    __shared__ float tot[1];
    const bool on = i4 < a.N / 4;
    const float* const wc = at3(a.w, c);
    float* const yc = at3(a.y, c);
    BlockQ8_1* const qc = at3(a.q, c);
    float v[1] = {dot4(x, x)};
    block_sums_wide<1>(v, red, tot);
    float4 y = mul4(x, rsqrtf(v[0] / (float) a.N + a.eps));
    if (on) {
        const float4 w = ld4(wc, i4);
        y = make_float4(y.x * w.x, y.y * w.y, y.z * w.z, y.w * w.w);
        st4(yc + (size_t) t * a.N, i4, y);
    }
    if (qc == nullptr) return;
    // over the block's eight threads, every lane of the warp before those past N leave: the absolute maximum, then
    // the codes' sum
    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = half_range(amax / 127.0f);
    const int8_t c0 = q8_1_quant(y.x, d, amax), c1 = q8_1_quant(y.y, d, amax), c2 = q8_1_quant(y.z, d, amax),
                 c3 = q8_1_quant(y.w, d, amax);
    int sum_q = (c0 + c1) + (c2 + c3);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    if (!on) return;
    BlockQ8_1* q = qc + (size_t) t * (a.N / 32) + i4 / 8;
    if (a.il) {   // (a thread's four values stand two bytes apart there)
        const int l = (i4 & 7) * 4;
        q->qs[lamina::kernels::q8_1_il16(l)] = c0;
        q->qs[lamina::kernels::q8_1_il16(l + 1)] = c1;
        q->qs[lamina::kernels::q8_1_il16(l + 2)] = c2;
        q->qs[lamina::kernels::q8_1_il16(l + 3)] = c3;
    } else {
        const uint32_t codes = (uint32_t) (uint8_t) c0 | (uint32_t) (uint8_t) c1 << 8 | (uint32_t) (uint8_t) c2 << 16 |
                               (uint32_t) (uint8_t) c3 << 24;
        *reinterpret_cast<uint32_t*>(q->qs + (i4 & 7) * 4) = codes;
        if (int* const bm = at3(a.bm, c)) {
            const int b = i4 / 8, p = i4 & 7;
            bm[(size_t) (8 * b + p) * a.cp + t] = (int) codes;
            at3(a.pm, c)[(size_t) (p * (a.N / 32) + b) * a.cp + t] = (int) codes;
        }
    }
    if ((i4 & 7) == 0) {
        const half2 ds = q8_1_ds(d, sum_q);
        q->ds = ds;
        if (float* const dl = at3(a.dl, c)) {
            dl[(size_t) (i4 / 8) * a.cp + t] = __low2float(ds);
            at3(a.sl, c)[(size_t) (i4 / 8) * a.cp + t] = __high2float(ds);
        }
    }
}
/// A block a row and an input; a thread four values, eight threads a q8_1 block.
__global__ void __launch_bounds__(kWide) norm_kernel(NormIn a) {
    const int t = blockIdx.x, c = blockIdx.y;
    const bool on = (int) threadIdx.x < a.N / 4;
    norm_do(a, t, c, on ? ld4(at3(a.x, c) + (size_t) t * a.N, threadIdx.x) : make_float4(0.f, 0.f, 0.f, 0.f));
}
/// A sublayer's input without the loop's gate in one launch: block (c, t) mixes row t for query c (mix_kernel's) and
/// norms the mix as input c (norm_kernel's: weight, rows, q8_1 image); with no query the state itself, raw, is normed.
/// The same sums as the two launches.  Grid (max(nq, 1), T).
__global__ void __launch_bounds__(kWide) mix_norm_kernel(MixIn m, NormIn a) {
    norm_do(a, blockIdx.y, blockIdx.x, mix_do(m, blockIdx.x, blockIdx.y));
}

/// norm_kernel for a chunk's rows, its values to the bit (no q8_1 image): a warp a row, a block 8 rows, where a
/// block a row would be thousands of small blocks.  A lane holds the 16-byte loads i4 = 32 w + lane of its row (N <=
/// 128 kNormW values); the row's sum of squares is norm_kernel's - each of its warps' sums by this warp's shuffles,
/// then those sums' own.  Grid (ceil(T / 8), n), block 256.
constexpr int kNormW = 32;     // 16-byte loads a lane at most: rows of up to 4,096 values
constexpr int kNormRows = 8;   // norm_rows_kernel's rows a block, a warp each
__global__ void __launch_bounds__(kNormRows * 32) norm_rows_kernel(NormIn a, int T) {
    const int t = blockIdx.x * kNormRows + (threadIdx.x >> 5), c = blockIdx.y, lane = threadIdx.x & 31;
    if (t >= T) return;
    const int n4 = a.N / 4, nw = (n4 + 31) / 32;
    const float* x = at3(a.x, c) + (size_t) t * a.N;
    const float* const wc = at3(a.w, c);
    float4 v[kNormW];
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kNormW; ++w) {
        if (w >= nw) break;
        const int i4 = 32 * w + lane;
        v[w] = i4 < n4 ? ld4(x, i4) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float s = warp_sum(dot4(v[w], v[w]));
        tot = lane == w ? s : tot;   // (norm_kernel's first warp gathers its warps' sums by lane)
    }
    tot = warp_sum(tot);
    const float inv = rsqrtf(tot / (float) a.N + a.eps);
    float* y = at3(a.y, c) + (size_t) t * a.N;
#pragma unroll
    for (int w = 0; w < kNormW; ++w) {
        if (w >= nw) break;
        const int i4 = 32 * w + lane;
        if (i4 >= n4) continue;
        const float4 o = mul4(v[w], inv), wt = ld4(wc, i4);
        st4(y, i4, make_float4(o.x * wt.x, o.y * wt.y, o.z * wt.z, o.w * wt.w));
    }
}

// ---------------------------------------------------------------------------------------------- small float products
/// y[t][o] = W[o] . x[t] for a float matrix of a few rows (the sink's, a full layer's convolution taps'): a block an
/// output and a row
__global__ void __launch_bounds__(kTB) sproj_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                                    float* __restrict__ y, int N, int n_out) {
    const int o = blockIdx.x, t = blockIdx.y;
    __shared__ float red[8][1];
    const float* w = W + (size_t) o * N;
    const float* xr = x + (size_t) t * N;
    float v[1] = {0.f};
    for (int i = threadIdx.x; i < N; i += kTB) v[0] += w[i] * xr[i];
    block_sums<1>(v, red);
    if (threadIdx.x == 0) y[(size_t) t * n_out + o] = v[0];
}

// ---------------------------------------------------------------------------------------------- the convolutions
/// The causal convolution's input `lag` rows before row t: this forward's rows, or the visit's state (the last C - 1
/// rows before the forward, oldest first)
__device__ __forceinline__ float conv_in(const float* raw, const float* state, int t, int lag, int n, int i, int C) {
    const int r = t - lag;
    return r >= 0 ? raw[(size_t) r * n + i] : state[(size_t) (C - 1 + r) * n + i];
}

/// A visit's state after a forward: the last C - 1 rows of [state | raw].  A thread a channel.
__global__ void conv_state_kernel(float* __restrict__ state, const float* __restrict__ raw, int n, int T, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float keep[7];   // (read_geometry: up to 8 taps; constant bounds: the rows stay in registers)
#pragma unroll
    for (int j = 0; j < 7; ++j)
        keep[j] = j < C - 1 ? conv_in(raw, state, T, C - 1 - j, n, i, C) : 0.f;   // rows T - (C-1) .. T - 1
#pragma unroll
    for (int j = 0; j < 7; ++j)
        if (j < C - 1) state[(size_t) j * n + i] = keep[j];
}

/// Every visit's states after the first `rows` rows of a decode forward of several: conv_state_kernel's for each of
/// a visit's four convolutions, from the rows the forward left the visit (`raw`: [visits][K's | V's | the attention's
/// output | the MoE's], `cap` rows each; `state` as
/// Engine::Visit::conv).  A block kTB of a visit's 2 KV + 2 N channels.
__global__ void __launch_bounds__(kTB) conv_commit_kernel(float* __restrict__ state, const float* __restrict__ raw,
                                                          int KV, int N, int C, int rows, int cap) {
    const int v = blockIdx.y, c = blockIdx.x * kTB + threadIdx.x, per = 2 * KV + 2 * N;
    if (c >= per) return;
    int n, i, before;   // the convolution's width, the channel in it, the channels of the convolutions before it
    if (c < 2 * KV) {
        n = KV;
        before = c < KV ? 0 : KV;
    } else {
        n = N;
        before = c < 2 * KV + N ? 2 * KV : 2 * KV + N;
    }
    i = c - before;
    float* st = state + (size_t) v * (C - 1) * per + (size_t) (C - 1) * before;
    const float* rw = raw + (size_t) v * cap * per + (size_t) cap * before;
    float keep[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) keep[j] = j < C - 1 ? conv_in(rw, st, rows, C - 1 - j, n, i, C) : 0.f;
#pragma unroll
    for (int j = 0; j < 7; ++j)
        if (j < C - 1) st[(size_t) j * n + i] = keep[j];
}

/// K and V of T rows from their projections: y = (x + sum over lags of w[C - 1 - lag] x(t - lag) [+ the row's own taps
/// d[lag] x(t - lag), a full layer's]) / sqrt(C + 1 or 2 C + 1); then K's rows clipped to an L2 norm of `clip` a head,
/// V's RMS-normed a head.  Taps `w`: [n][C] (a channel's C values); `dyn`: [T][HK][C] or null.  A block a row, a side
/// and a head; D threads.
struct KvIn {
    const float* raw[2];     // K's and V's projections [T][HK * D]
    const float* state[2];   // their states [C - 1][HK * D]
    const float* w[2];
    const float* dyn[2];
    float* out[2];   // [T][HK * D]
    int HK, D, C;
    float clip, eps;
};
__global__ void kv_conv_kernel(KvIn a) {
    const int g = blockIdx.x, side = blockIdx.y, t = blockIdx.z, i = threadIdx.x;
    __shared__ float part[4];
    const int n = a.HK * a.D, ch = g * a.D + i;
    const float* raw = at2(a.raw, side);
    const float* st = at2(a.state, side);
    const float* w = at2(a.w, side) + (size_t) ch * a.C;
    const float* const dy = at2(a.dyn, side);
    const float* dyn = dy ? dy + ((size_t) t * a.HK + g) * a.C : nullptr;
    float acc = 0.f, x0;
    if (a.C == 4) {   // (a channel's taps and the row's own in one load each: a thread's time is its loads in a row)
        const float4 wv = *reinterpret_cast<const float4*>(w);
        const float4 dv = dyn ? *reinterpret_cast<const float4*>(dyn) : make_float4(0.f, 0.f, 0.f, 0.f);
        x0 = conv_in(raw, st, t, 0, n, ch, 4);
        acc += (wv.w + dv.x) * x0;
        acc += (wv.z + dv.y) * conv_in(raw, st, t, 1, n, ch, 4);
        acc += (wv.y + dv.z) * conv_in(raw, st, t, 2, n, ch, 4);
        acc += (wv.x + dv.w) * conv_in(raw, st, t, 3, n, ch, 4);
    } else {
        for (int lag = 0; lag < a.C; ++lag) {
            const float x = conv_in(raw, st, t, lag, n, ch, a.C);
            acc += (w[a.C - 1 - lag] + (dyn ? dyn[lag] : 0.f)) * x;
        }
        x0 = raw[(size_t) t * n + ch];
    }
    const float y = (x0 + acc) * rsqrtf((float) ((dyn ? 2 : 1) * a.C + 1));
    const float ss = lamina::kernels::block128_sum(y * y, part);
    float f;
    if (side == 0) f = fminf(1.0f, a.clip / (sqrtf(ss) + 1e-6f));
    else f = rsqrtf(ss / (float) a.D + a.eps);
    at2(a.out, side)[(size_t) t * n + ch] = y * f;
}

/// q of T rows: its projection times the layer's per-value scale, clipped to an L2 norm of `clip` a head, times tau in
/// a full layer.  A block a row and a head; D threads.
__global__ void q_clip_kernel(const float* __restrict__ raw, const float* __restrict__ scale,
                              const float* __restrict__ tau, float* __restrict__ q, int H, int D, float clip) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    __shared__ float part[4];
    const float y = raw[((size_t) t * H + h) * D + i] * scale[(size_t) h * D + i];
    const float ss = lamina::kernels::block128_sum(y * y, part);
    const float f = fminf(1.0f, clip / (sqrtf(ss) + 1e-6f)) * (tau ? tau[t] : 1.0f);
    q[((size_t) t * H + h) * D + i] = y * f;
}

/// tau of T positions: 1 + alpha ln(max(1, (pos + 1) / floor)), a full layer's q and r scale
__global__ void tau_kernel(const int32_t* __restrict__ pos, float* __restrict__ tau, int T, float alpha, float floor_) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) tau[t] = 1.0f + alpha * logf(fmaxf(1.0f, ((float) pos[t] + 1.0f) / floor_));
}

constexpr int kRelMax = lamina::inkling2::sizes::kRelMax;   // the distance bias's values a head at most

/// r of a prompt chunk's rows, for bias_ring_kernel: the projection times the layer's scale, clipped to `clip` a
/// head, times tau: rc [T][H][R] (raw's place too: each value is read before it is written).  A warp a row and head.
__global__ void __launch_bounds__(32) r_clip_kernel(const float* raw, const float* __restrict__ scale,
                                                    const float* __restrict__ tau, float* rc, int H, int R,
                                                    float clip) {
    const int t = blockIdx.x, h = blockIdx.y, k = threadIdx.x;
    const float y = k < R ? raw[((size_t) t * H + h) * R + k] * scale[(size_t) h * R + k] : 0.f;
    const float ss = warp_sum(y * y);
    const float f = fminf(1.0f, clip / (sqrtf(ss) + 1e-6f)) * (tau ? tau[t] : 1.0f);
    if (k < R) rc[((size_t) t * H + h) * R + k] = y * f;
}
/// A chunk's distance bias by cell, as attn_tc_kernel reads it: ring[t][h][(c - first) mod ext] = table[p - c] . r -
/// sink for the ext cells c at and before the row's position p (r as r_clip_kernel leaves it), and far[t][h] = -sink,
/// the bias of a cell further away.  The sums are q_bias_kernel's (R4 > 0: in 16-byte groups; 0: a value at a time).
/// A block a row: a thread four cells, whose table rows it holds for every head (R4 quarters of a row's R values; R4
/// 0: any R, the rows read a head).  ext a multiple of 4, H R <= kRingRs.
struct RingIn {
    const float* r;       // [T][H][R]
    const float* table;   // [ext][R]
    const float* sink;    // [T][H]
    const int32_t* pos;   // [T]
    float* ring;          // [T][H][ext]
    float* far;           // [T][H]
    long long first;      // the position of the cells' slot 0
    int H, R, ext;
};
constexpr int kRingRs = lamina::inkling2::sizes::kRingRs;   // a row's r values, every head's
constexpr int kRingHeads = lamina::inkling2::sizes::kRingHeads;
template <int R4> __global__ void __launch_bounds__(kTB) bias_ring_kernel(RingIn a) {
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ float r[kRingRs];
    __shared__ float sk[kRingHeads];
    for (int k = i; k < a.H * a.R; k += (int) blockDim.x) r[k] = a.r[(size_t) t * a.H * a.R + k];
    if (i < a.H) {
        const float s = a.sink[(size_t) t * a.H + i];
        sk[i] = s;
        a.far[(size_t) t * a.H + i] = -s;
    }
    __syncthreads();
    const int e = (int) ((((long long) a.pos[t] - a.first) % a.ext + a.ext) % a.ext);   // the row's own cell
    for (int j4 = i; j4 < a.ext / 4; j4 += (int) blockDim.x) {
        const float* tb[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int d = e - (4 * j4 + u);
            if (d < 0) d += a.ext;
            tb[u] = a.table + (size_t) d * a.R;
        }
        if constexpr (R4 > 0) {
            float4 tv[4][R4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int k = 0; k < R4; ++k) tv[u][k] = ld4(tb[u], k);
            for (int h = 0; h < a.H; ++h) {
                const float* rh = r + h * a.R;
                float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < R4; ++k) {
                    const float r0 = rh[4 * k], r1 = rh[4 * k + 1], r2 = rh[4 * k + 2], r3 = rh[4 * k + 3];
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        o[u] += tv[u][k].x * r0 + tv[u][k].y * r1 + tv[u][k].z * r2 + tv[u][k].w * r3;
                }
                const float s = sk[h];
                st4(a.ring + ((size_t) t * a.H + h) * a.ext, j4, make_float4(o[0] - s, o[1] - s, o[2] - s, o[3] - s));
            }
        } else {
            for (int h = 0; h < a.H; ++h) {
                const float* rh = r + h * a.R;
                float o[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float s = 0.f;
                    for (int k = 0; k < a.R; ++k) s += tb[u][k] * rh[k];
                    o[u] = s - sk[h];
                }
                st4(a.ring + ((size_t) t * a.H + h) * a.ext, j4, make_float4(o[0], o[1], o[2], o[3]));
            }
        }
    }
}

/// A decode forward's q and its distance bias in one launch (the sink's product, q_clip_kernel's and tau_kernel's
/// work): q = its projection times the layer's scale, clipped, times tau; bias[d] = table[d] . r - sink for d < ext,
/// -sink at ext (a cell further away, which has no bias), r the distance projection scaled, clipped, times tau, sink =
/// w[h] . x.  A block a row and a head.
struct QbIn {
    const float* qraw;     // [T][H][D]
    const float* qscale;   // [H][D]
    const float* rraw;     // [T][H][R]
    const float* rscale;   // [H][R]
    const float* table;    // [ext][R]
    const float* sinkw;    // [H][N]
    const float* x;        // [T][N]: the q input, normed
    const int32_t* pos;    // [T]
    float* q;              // [T][H][D]
    float* bias;           // [T][H][ext + 1]
    int H, D, R, ext, N, full;
    float qclip, rclip, alpha, floor_;
};
template <int R4> __device__ __forceinline__ void q_bias_do(const QbIn& a, int t, int h) {
    const int i = threadIdx.x;
    __shared__ float red[32][3];
    __shared__ float tot[3];
    __shared__ float r[kRelMax];
    float v[3] = {0.f, 0.f, 0.f};
    if (i < a.N / 4) v[0] = dot4(ld4(a.sinkw + (size_t) h * a.N, i), ld4(a.x + (size_t) t * a.N, i));
    float qy = 0.f, ry = 0.f;
    if (i < a.D) {
        qy = a.qraw[((size_t) t * a.H + h) * a.D + i] * a.qscale[(size_t) h * a.D + i];
        v[1] = qy * qy;
    }
    if (i < a.R) {
        ry = a.rraw[((size_t) t * a.H + h) * a.R + i] * a.rscale[(size_t) h * a.R + i];
        v[2] = ry * ry;
    }
    block_sums_wide<3>(v, red, tot);
    const float tau = a.full ? 1.0f + a.alpha * logf(fmaxf(1.0f, ((float) a.pos[t] + 1.0f) / a.floor_)) : 1.0f;
    if (i < a.D) a.q[((size_t) t * a.H + h) * a.D + i] = qy * (fminf(1.0f, a.qclip / (sqrtf(v[1]) + 1e-6f)) * tau);
    if (i < a.R) r[i] = ry * (fminf(1.0f, a.rclip / (sqrtf(v[2]) + 1e-6f)) * tau);
    __syncthreads();
    const float sink = v[0];
    float* b = a.bias + ((size_t) t * a.H + h) * (a.ext + 1);
    for (int d = i; d < a.ext; d += (int) blockDim.x) {
        const float* tb = a.table + (size_t) d * a.R;
        float s = 0.f;
        if constexpr (R4 > 0) {   // (a count the compiler knows: the loop below leaves a frame on the threads' stacks)
#pragma unroll
            for (int k = 0; k < R4; ++k) {
                const float4 tv = ld4(tb, k);
                s += tv.x * r[4 * k] + tv.y * r[4 * k + 1] + tv.z * r[4 * k + 2] + tv.w * r[4 * k + 3];
            }
        } else if (a.R % 4 == 0) {
            for (int k = 0; k < a.R / 4; ++k) {
                const float4 tv = ld4(tb, k);
                s += tv.x * r[4 * k] + tv.y * r[4 * k + 1] + tv.z * r[4 * k + 2] + tv.w * r[4 * k + 3];
            }
        } else {
            for (int k = 0; k < a.R; ++k) s += tb[k] * r[k];
        }
        b[d] = s - sink;
    }
    if (i == 0) b[a.ext] = -sink;
}
template <int R4> __global__ void __launch_bounds__(kWide) q_bias_kernel(QbIn a) {
    q_bias_do<R4>(a, blockIdx.x, blockIdx.y);
}

// ---------------------------------------------------------------------------------------------- the cells
__device__ __forceinline__ int64_t cell_slot(const Cells& c, int64_t pos) {
    return c.ring ? pos % c.cap : pos - c.first;
}
__device__ __forceinline__ size_t cell_bytes(const Cells& c, int HK, int D) {
    return c.q8 ? (size_t) HK * (D / 32) * kQ8_0Bytes : (size_t) HK * D * 2;
}

/// Value `lane` of group b (32 values) of head g of a cell (`dst`: its K or V), a warp the group: halves, or ggml's
/// q8_0 (d = amax / 127, round(x / d))
__device__ __forceinline__ void cell_put32(const Cells& c, uint8_t* dst, int g, int b, int lane, float x, int D) {
    if (c.q8) {
        float d;
        const int8_t q = lamina::kernels::q8_0_code(x, d);
        uint8_t* blk = dst + ((size_t) g * (D / 32) + b) * kQ8_0Bytes;
        blk[2 + lane] = (uint8_t) q;
        if (lane == 0) *(__half*) blk = __float2half(d);
    } else {
        ((__half*) dst)[(size_t) g * D + b * 32 + lane] = __float2half(x);
    }
}
/// T rows' K and V into their cells (positions pos[t]).  A block a row, a side and a head; a warp a group of 32 values.
constexpr int kPutThreads = 128;   // cells_put_kernel's block
__global__ void __launch_bounds__(kPutThreads) cells_put_kernel(Cells c, const float* __restrict__ k,
                                                                const float* __restrict__ v,
                                                                const int32_t* __restrict__ pos, int HK, int D) {
    const int t = blockIdx.x, side = blockIdx.y, g = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t p = pos[t];
    if (!c.ring && (p < c.first || p >= c.first + c.cap)) return;   // another range's
    const float* src = (side ? v : k) + ((size_t) t * HK + g) * D;
    uint8_t* dst = (side ? c.v : c.k) + (size_t) cell_slot(c, p) * cell_bytes(c, HK, D);
    for (int b = warp; b < D / 32; b += kPutThreads / 32) cell_put32(c, dst, g, b, lane, src[b * 32 + lane], D);
}

/// A decode forward's K and V in one launch: kv_conv_kernel's rows into their cells (cells_put_kernel's store), and
/// with `keep` (a forward of one row) the convolutions' states after it (conv_state_kernel's: a thread has its
/// channel's rows in hand).  A block a row, a side and a head; D = 128 threads.
struct KvCellsIn {
    KvIn kv;
    float* keep[2];   // the states to write, or null
    Cells cells;
    const int32_t* pos;   // [T]
};
__device__ __forceinline__ void kv_cells_do(const KvCellsIn& b, int t, int side, int g) {
    const KvIn& a = b.kv;
    const int i = threadIdx.x;
    __shared__ float part[kHeadDim / 32];
    const int n = a.HK * a.D, ch = g * a.D + i;
    const float* raw = at2(a.raw, side);
    const float* st = at2(a.state, side);
    const float* w = at2(a.w, side) + (size_t) ch * a.C;
    const float* const dy = at2(a.dyn, side);
    const float* dyn = dy ? dy + ((size_t) t * a.HK + g) * a.C : nullptr;
    // the channel's rows, the newest first; with `keep` (one row) the state's rows shift by one: the row read at one
    // lag takes the value read at the lag before (no array of them: it would be the threads' stacks)
    float* const keep = at2(b.keep, side);
    float acc = 0.f, x0 = 0.f, prev = 0.f;
    for (int lag = 0; lag < a.C; ++lag) {
        const float x = conv_in(raw, st, t, lag, n, ch, a.C);
        acc += (w[a.C - 1 - lag] + (dyn ? dyn[lag] : 0.f)) * x;
        if (lag == 0) x0 = x;
        else if (keep) keep[(size_t) (a.C - 1 - lag) * n + ch] = prev;
        prev = x;
    }
    const float y = (x0 + acc) * rsqrtf((float) ((dyn ? 2 : 1) * a.C + 1));
    const float ss = lamina::kernels::block128_sum(y * y, part);
    const float val = y * (side == 0 ? fminf(1.0f, a.clip / (sqrtf(ss) + 1e-6f)) : rsqrtf(ss / (float) a.D + a.eps));
    at2(a.out, side)[(size_t) t * n + ch] = val;
    const Cells& c = b.cells;
    const int64_t p = b.pos[t];
    if (!c.ring && (p < c.first || p >= c.first + c.cap)) return;   // another range's
    uint8_t* dst = (side ? c.v : c.k) + (size_t) cell_slot(c, p) * cell_bytes(c, a.HK, a.D);
    cell_put32(c, dst, g, i >> 5, i & 31, val, a.D);   // (thread i: group i / 32's value i % 32)
}
__global__ void __launch_bounds__(kHeadDim) kv_cells_kernel(KvCellsIn b) {
    kv_cells_do(b, blockIdx.x, blockIdx.y, blockIdx.z);
}
/// q_bias_kernel's and kv_cells_kernel's work in one launch (the two read and write apart): block (t, y) with y < H
/// is q and the bias of row t and head y on kWide threads, the others K and V - side (y - H) / HK, head (y - H) % HK -
/// on the first 128 (the other warps leave at once).  Grid (T, H + 2 HK).
template <int R4> __global__ void __launch_bounds__(kWide) qkv_cells_kernel(QbIn a, KvCellsIn b) {
    const int y = (int) blockIdx.y;
    if (y < a.H) {
        q_bias_do<R4>(a, blockIdx.x, y);
        return;
    }
    if (threadIdx.x >= kHeadDim) return;
    kv_cells_do(b, blockIdx.x, (y - a.H) / b.kv.HK, (y - a.H) % b.kv.HK);
}

// ---------------------------------------------------------------------------------------------- the attention
// (AttnIn, the attention's arguments, and the stretches a range's cells are scored in: inkling2_types.hpp)

/// The stretches' partial sums joined with the zero sink, times sigmoid(gate): the attention's output of T rows as
/// floats ([T][H * D]) and as its q8_1 image.  A block a row and a query head; D threads (a warp a q8_1 block).
struct AttnOutIn {
    const float* part;    // [T][H][n_chunks][D + 2]
    const float* gate;    // [T][H * D], the gate's projection
    float* out;           // [T][H * D] or null
    BlockQ8_1* q;         // [T][H * D / 32]
    const int32_t* dyn;   // null, or AttnIn's (the stretches in use second)
    int H, D, n_chunks;
    const float* extra;   // [n_extra][T][H][D + 2]: other cards' sums over their cells (attn_join_kernel), or null
    int n_extra, T;
};
__global__ void __launch_bounds__(128) attn_out_kernel(AttnOutIn a) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int used = a.dyn ? a.dyn[1] : a.n_chunks;
    const float* p = a.part + ((size_t) t * a.H + h) * a.n_chunks * (a.D + 2);
    float mx = 0.f;   // the sink's logit
    for (int c = 0; c < used; ++c) mx = fmaxf(mx, p[(size_t) c * (a.D + 2)]);
    for (int e = 0; e < a.n_extra; ++e) {
        const float* pe = a.extra + (((size_t) e * a.T + t) * a.H + h) * (a.D + 2);
        if (pe[1] != 0.f) mx = fmaxf(mx, pe[0]);
    }
    float sum = __expf(-mx), acc = 0.f;
    for (int c = 0; c < used; ++c) {
        const float* pc = p + (size_t) c * (a.D + 2);
        if (pc[1] == 0.f) continue;
        const float w = __expf(pc[0] - mx);
        sum += w * pc[1];
        acc += w * pc[2 + i];
    }
    for (int e = 0; e < a.n_extra; ++e) {
        const float* pe = a.extra + (((size_t) e * a.T + t) * a.H + h) * (a.D + 2);
        if (pe[1] == 0.f) continue;
        const float w = __expf(pe[0] - mx);
        sum += w * pe[1];
        acc += w * pe[2 + i];
    }
    const size_t at = ((size_t) t * a.H + h) * a.D + i;
    const float y = gated(acc / sum, a.gate[at]);
    if (a.out) a.out[at] = y;
    q8_1_warp_block(y, [&] { return a.q + at / 32; }, i & 31, (i & 31) == 0);
}

/// A card's stretches joined into one partial sum a row and a query head, for the main card's attn_out_kernel: the
/// largest logit, the sum of exp(logit - it), that-weighted V (no sink, no gate: the main card's).  sum [T][H][D + 2];
/// a head whose cells are none: s = 0.  A block a row and a query head; D threads.
struct JoinIn {
    const float* part;    // [T][H][n_chunks][D + 2]
    float* sum;           // [T][H][D + 2]
    const int32_t* dyn;   // AttnIn's (the stretches in use second)
    int H, D, n_chunks;
};
__global__ void __launch_bounds__(128) attn_join_kernel(JoinIn a) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int used = a.dyn[1];
    const float* p = a.part + ((size_t) t * a.H + h) * a.n_chunks * (a.D + 2);
    float mx = -FLT_MAX;
    for (int c = 0; c < used; ++c)
        if (p[(size_t) c * (a.D + 2) + 1] != 0.f) mx = fmaxf(mx, p[(size_t) c * (a.D + 2)]);
    float sum = 0.f, acc = 0.f;
    for (int c = 0; c < used; ++c) {
        const float* pc = p + (size_t) c * (a.D + 2);
        if (pc[1] == 0.f) continue;
        const float w = __expf(pc[0] - mx);
        sum += w * pc[1];
        acc += w * pc[2 + i];
    }
    float* o = a.sum + ((size_t) t * a.H + h) * (a.D + 2);
    if (i == 0) {
        o[0] = mx;
        o[1] = sum;
    }
    o[2 + i] = acc;
}
/// A cell card's segments of a chunk joined into its one partial sum a row and head (attn_tc_kernel's `part` and
/// `seg`), for the main card's tc_merge_kernel: the largest logit, the sum of exp(logit - it), that-weighted V, into
/// `part`.  A block a row and a query head; D threads.
struct SegJoinIn {
    float* part;        // [T][H][D + 2]: the first segment's sums, and the joined ones
    const float* seg;   // [n_seg][T][H][D + 2]: the segments after the first
    int H, D, n_seg, T;
};
__global__ void __launch_bounds__(128) tc_join_kernel(SegJoinIn a) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float* p = a.part + ((size_t) t * a.H + h) * (a.D + 2);
    auto more = [&](int e) { return a.seg + (((size_t) e * a.T + t) * a.H + h) * (a.D + 2); };
    const float m0 = p[0], s0 = p[1], v0 = p[2 + i];
    float mx = s0 != 0.f ? m0 : -FLT_MAX;
    for (int e = 0; e < a.n_seg; ++e) {
        const float* pe = more(e);
        if (pe[1] != 0.f) mx = fmaxf(mx, pe[0]);
    }
    float sum = 0.f, acc = 0.f;
    if (s0 != 0.f) {
        const float w = __expf(m0 - mx);
        sum = w * s0;
        acc = w * v0;
    }
    for (int e = 0; e < a.n_seg; ++e) {
        const float* pe = more(e);
        if (pe[1] == 0.f) continue;
        const float w = __expf(pe[0] - mx);
        sum += w * pe[1];
        acc += w * pe[2 + i];
    }
    __syncthreads();   // (every thread has read the block's first two values)
    if (i == 0) {
        p[0] = sum != 0.f ? mx : m0;
        p[1] = sum;
    }
    p[2 + i] = acc;
}
/// -sink of each row and head out of its bias row (its last value): what a card's cells take for a bias
__global__ void nsink_kernel(const float* __restrict__ bias, float* __restrict__ ns, int rows, int ext) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) ns[i] = bias[(size_t) i * (ext + 1) + ext];
}

// ---------------------------------------------------------------------------------------------- after a sublayer
/// A sublayer's output through its causal convolution into the stream: y = (a + conv(a)) / sqrt(C + 1), then x = y (a
/// block's first attention: the stream starts again) or x += y.  `raw` the sublayer's rows [T][N], `state` its visit's.
__global__ void __launch_bounds__(kTB) post_conv_kernel(const float* __restrict__ raw, const float* __restrict__ state,
                                                        const float* __restrict__ w, float* __restrict__ x, int N,
                                                        int C, int fresh) {
    const int t = blockIdx.y, i = blockIdx.x * kTB + threadIdx.x;
    if (i >= N) return;
    float acc = 0.f;
    for (int lag = 0; lag < C; ++lag) acc += w[(size_t) i * C + C - 1 - lag] * conv_in(raw, state, t, lag, N, i, C);
    const float y = (raw[(size_t) t * N + i] + acc) * rsqrtf((float) (C + 1));
    float* o = x + (size_t) t * N + i;
    *o = fresh ? y : *o + y;
}

/// The same for a forward of one row, with the launches around it: with `rows` the sublayer's row is the routed
/// experts' rows by their weights (expert_sum_kernel's, written to `raw` as well); the convolution's state is kept
/// (conv_state_kernel's).  A thread a channel.
__global__ void __launch_bounds__(kTB) post_one_kernel(const float* __restrict__ rows, const float* __restrict__ w,
                                                       float* __restrict__ raw, float* __restrict__ state,
                                                       const float* __restrict__ cw, float* __restrict__ x, int N,
                                                       int C, int top_k, int fresh) {
    const int i = blockIdx.x * kTB + threadIdx.x;
    if (i >= N) return;
    float xs[8];   // the channel's rows, the newest first
    if (rows) {
        float acc = 0.f;
        for (int k = 0; k < top_k; ++k) acc += rows[(size_t) k * N + i] * w[k];
        raw[i] = acc;
        xs[0] = acc;
    } else {
        xs[0] = raw[i];
    }
    for (int lag = 1; lag < C; ++lag) xs[lag] = state[(size_t) (C - 1 - lag) * N + i];
    float acc = 0.f;
    for (int lag = 0; lag < C; ++lag) acc += cw[(size_t) i * C + C - 1 - lag] * xs[lag];
    const float y = (xs[0] + acc) * rsqrtf((float) (C + 1));
    float* o = x + i;
    *o = fresh ? y : *o + y;
    for (int j = 0; j < C - 1; ++j) state[(size_t) j * N + i] = xs[C - 2 - j];
}

// ---------------------------------------------------------------------------------------------- the router
/// T rows' router scores: p = sigmoid(W[e] . x) in floats.  A block a row and an expert.
__global__ void __launch_bounds__(kTB) route_dot_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                                        float* __restrict__ prob, int E, int N) {
    const int e = blockIdx.x, t = blockIdx.y;
    __shared__ float red[8][1];
    const float* w = W + (size_t) e * N;
    const float* xr = x + (size_t) t * N;
    float v[1] = {0.f};
    for (int i = threadIdx.x; i < N; i += kTB) v[0] += w[i] * xr[i];
    block_sums<1>(v, red);
    if (threadIdx.x == 0) prob[(size_t) t * E + e] = sigmoid_fast(v[0]);
}

/// T rows' experts picked and grouped, one block (a warp a row, T <= 8): the top_k largest p + bias in that order,
/// their p normalized (/ (sum + 1e-20)) times `scale` (ids, w: [T][top_k]); then the routed entries grouped by expert
/// for native_expert_grouped: a group an expert in use (its blob's address: the layer's slot of it), its entries the
/// rows that route to it; entry (t, k) writes row t * top_k + k.  The groups in the order of their first entry.  An
/// expert with no slot (slot_of < 0) gets no group: its entries are the CPU's (n_miss counts them).
struct PlanIn {
    const float* prob;          // [T][E]
    const float* bias;          // [E] or null
    const int32_t* slot_of;     // [E]
    unsigned long long slots;   // the layer's slots, `stride` apart
    size_t stride;
    int32_t* ids;   // [T][top_k]
    float* w;       // [T][top_k]
    unsigned long long* grp_ptr;
    int32_t* grp_start;   // [n + 1]
    int32_t* n_groups;
    int32_t* ent_dst;
    int32_t* ent_tok;
    int32_t* n_miss;   // entries without a slot
    int T, E, top_k;
    float scale;
};
constexpr int kTopMax = 32;
/// An expert's score as the picks rank it (a non-finite router row picks each expert once: NaN as the least of the
/// finite), and the mark of one picked
__device__ __forceinline__ float pick_score(float s) { return isnan(s) ? -FLT_MAX : s; }
__device__ __forceinline__ float picked() { return __int_as_float((int) 0xff800000u); }   // (-inf: below any score)
__global__ void __launch_bounds__(kTB) pick_plan_kernel(PlanIn a) {
    __shared__ float sel[kMaxT][kExpertMax];
    __shared__ int32_t sid[kTB];
    __shared__ int32_t lead[kTB], rank_[kTB], cnt[kTB], start[kTB + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = a.T * a.top_k;
    if (warp < a.T) {   // this warp's row
        const float* prob = a.prob + (size_t) warp * a.E;
        for (int e = lane; e < a.E; e += 32) sel[warp][e] = pick_score(prob[e] + (a.bias ? a.bias[e] : 0.f));
        __syncwarp();
        float sum = 0.f;
        float pw[kTopMax];
        for (int k = 0; k < a.top_k; ++k) {
            float best = picked();
            int bi = 0;
            for (int e = lane; e < a.E; e += 32)
                if (sel[warp][e] > best) {
                    best = sel[warp][e];
                    bi = e;
                }
            warp_argmax(best, bi);   // (the largest, the lower index of equals)
            if (lane == 0) {
                sid[warp * a.top_k + k] = bi;
                sel[warp][bi] = picked();
                pw[k] = prob[bi];
                sum += pw[k];
            }
            __syncwarp();
        }
        if (lane == 0) {
            const float r = a.scale / (sum + 1e-20f);
            for (int k = 0; k < a.top_k; ++k) {
                a.ids[(size_t) warp * a.top_k + k] = sid[warp * a.top_k + k];
                a.w[(size_t) warp * a.top_k + k] = pw[k] * r;
            }
        }
    }
    __syncthreads();
    const int i = threadIdx.x;
    const int e = i < n ? sid[i] : -1;
    const bool held = i < n && a.slot_of[e] >= 0;
    // an entry's leader: the first entry of its expert
    int l = i;
    if (held)
        for (int j = 0; j < i; ++j)
            if (sid[j] == e) {
                l = j;
                break;
            }
    lead[i] = held ? l : -1;
    __syncthreads();
    // a leader's group: the leaders before it; its entries: those it leads
    int g = 0, c = 0, before = 0;
    if (held && l == i) {
        for (int j = 0; j < i; ++j) g += lead[j] == j;
        for (int j = i; j < n; ++j) c += lead[j] == i;
    }
    if (held)
        for (int j = 0; j < i; ++j) before += lead[j] == l;   // this entry's place among its leader's
    rank_[i] = held && l == i ? g : -1;
    cnt[i] = c;
    __syncthreads();
    if (held && l == i) {   // a group's first entry: the entries of the groups before it
        int at = 0;
        for (int j = 0; j < n; ++j) at += rank_[j] >= 0 && rank_[j] < g ? cnt[j] : 0;
        start[g] = at;
        a.grp_start[g] = at;
    }
    if (i == 0) {
        int ng = 0, nm = 0;
        for (int j = 0; j < n; ++j) {
            ng += lead[j] == j;
            nm += lead[j] < 0;
        }
        *a.n_groups = ng;
        *a.n_miss = nm;
        a.grp_start[ng] = n - nm;
    }
    __syncthreads();
    if (!held) return;
    const int gi = rank_[l];
    if (l == i) a.grp_ptr[gi] = a.slots + (unsigned long long) a.slot_of[e] * a.stride;
    const int at = start[gi] + before;
    a.ent_tok[at] = i / a.top_k;
    a.ent_dst[at] = i;
}

/// One row's experts picked and grouped (pick_plan_kernel's result for T = 1, where every routed entry is a group of
/// its own): an expert's rank among the E (the largest p + bias first, the lower index of equals), counted by two
/// threads where 2 E fit the block; the top_k first take their places.
__global__ void __launch_bounds__(kTB) pick_one_kernel(PlanIn a) {
    __shared__ float sel[kExpertMax];
    __shared__ float pw[kTopMax];
    __shared__ int32_t sid[kTopMax], held[kTopMax];
    const int i = threadIdx.x;
    if (i < a.E) sel[i] = a.prob[i] + (a.bias ? a.bias[i] : 0.f);
    if (i < a.top_k) {   // (a row of NaN ranks nothing: its picks stay in range)
        sid[i] = 0;
        pw[i] = 0.f;
        held[i] = 0;
    }
    __syncthreads();
    const int per = 2 * a.E <= kTB ? 2 : 1;
    const int e = i / per, half = (a.E + 1) / 2;
    int rank = 0;
    if (e < a.E) {
        const float me = sel[e];
        const int j0 = per == 2 && (i & 1) ? half : 0, j1 = per == 2 && !(i & 1) ? half : a.E;
        for (int j = j0; j < j1; ++j) {
            const float o = sel[j];
            rank += (o > me || (o == me && j < e)) ? 1 : 0;
        }
    }
    if (per == 2) rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (e < a.E && (per == 1 || !(i & 1)) && rank < a.top_k) {
        sid[rank] = e;
        pw[rank] = a.prob[e];
        held[rank] = a.slot_of[e] >= 0 ? 1 : 0;
    }
    __syncthreads();
    if (i >= a.top_k) return;
    float sum = 0.f;
    int before = 0, ng = 0;
    for (int k = 0; k < a.top_k; ++k) {
        sum += pw[k];
        before += k < i ? held[k] : 0;
        ng += held[k];
    }
    a.ids[i] = sid[i];
    a.w[i] = pw[i] * (a.scale / (sum + 1e-20f));
    if (held[i]) {
        a.grp_ptr[before] = a.slots + (unsigned long long) a.slot_of[sid[i]] * a.stride;
        a.grp_start[before] = before;
        a.ent_tok[before] = 0;
        a.ent_dst[before] = i;
    }
    if (i == 0) {
        *a.n_groups = ng;
        *a.n_miss = a.top_k - ng;
        a.grp_start[ng] = ng;
    }
}

/// The MoE's output of T rows: the routed experts' rows by their weights, in the router's order.  rows [T * top_k][N].
/// `dscale` ([E], with `ids`): each expert's scale of its down rows, where the rows come without it (a prompt chunk's).
__global__ void __launch_bounds__(kTB) expert_sum_kernel(const float* __restrict__ rows, const float* __restrict__ w,
                                                         float* __restrict__ y, int N, int top_k,
                                                         const float* __restrict__ dscale,
                                                         const int32_t* __restrict__ ids) {
    const int t = blockIdx.y, i = blockIdx.x * kTB + threadIdx.x;
    if (i >= N) return;
    float acc = 0.f;
    for (int k = 0; k < top_k; ++k) {
        const size_t e = (size_t) t * top_k + k;
        acc += rows[e * N + i] * (w[e] * (dscale ? dscale[ids[e]] : 1.0f));
    }
    y[(size_t) t * N + i] = acc;
}

// ---------------------------------------------------------------------------------------------- a prompt chunk's
/// A window visit's cells in position order for a chunk at positions p0 ..: range slot j is position p0 - (win - 1) +
/// j.  The win - 1 cells before the chunk come from the ring (a position before 0: left as it is, never read).  A
/// block a cell and a side.
__global__ void __launch_bounds__(kTB)
ring_to_range_kernel(Cells ring, uint8_t* __restrict__ rk, uint8_t* __restrict__ rv, long long p0, int win, int bytes) {
    const long long pos = p0 - (win - 1) + blockIdx.x;
    if (pos < 0) return;
    const uint32_t* src = (const uint32_t*) ((blockIdx.y ? ring.v : ring.k) + (size_t) (pos % ring.cap) * bytes);
    uint32_t* dst = (uint32_t*) ((blockIdx.y ? rv : rk) + (size_t) blockIdx.x * bytes);
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) dst[i] = src[i];
}
/// The chunk's last cells back into the ring (its n rows' cells are range slots win - 1 ..): the positions the ring
/// holds after the chunk that are the chunk's own.  A block a cell and a side, the last cell first.
__global__ void __launch_bounds__(kTB) range_to_ring_kernel(Cells ring, const uint8_t* __restrict__ rk,
                                                            const uint8_t* __restrict__ rv, long long p0, int n,
                                                            int win, int bytes) {
    const long long pos = p0 + n - 1 - blockIdx.x;   // (the grid: min(n, the ring's cells))
    const uint32_t* src = (const uint32_t*) ((blockIdx.y ? rv : rk) + (size_t) (pos - p0 + win - 1) * bytes);
    uint32_t* dst = (uint32_t*) ((blockIdx.y ? ring.v : ring.k) + (size_t) (pos % ring.cap) * bytes);
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) dst[i] = src[i];
}
/// A window visit's ring as it stands once the chunk at positions p0 .. has passed position `at` - 1 (a checkpoint
/// inside the chunk), into `ok` and `ov` laid out as the ring: the slot of position q in [at - cap, at) holds q's cell,
/// from the chunk's range where it has q (range slot j is position p0 - (win - 1) + j), else from the ring, which
/// holds the positions before the chunk until range_to_ring_kernel writes the chunk's.  A block a slot and a side.
__global__ void __launch_bounds__(kTB) ring_at_kernel(Cells ring, const uint8_t* __restrict__ rk,
                                                      const uint8_t* __restrict__ rv, uint8_t* __restrict__ ok,
                                                      uint8_t* __restrict__ ov, long long p0, long long at, int win,
                                                      int bytes) {
    const long long cap = ring.cap, lo = at - cap, first = p0 - (win - 1);
    const long long q = lo + ((((long long) blockIdx.x - lo) % cap) + cap) % cap;   // the position slot x holds
    const uint8_t* const from = q >= first ? (blockIdx.y ? rv : rk) + (size_t) (q - first) * bytes
                                           : (blockIdx.y ? ring.v : ring.k) + (size_t) blockIdx.x * bytes;
    const uint32_t* src = (const uint32_t*) from;
    uint32_t* dst = (uint32_t*) ((blockIdx.y ? ov : ok) + (size_t) blockIdx.x * bytes);
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) dst[i] = src[i];
}
/// A visit's convolution states as they stand after a chunk's first `r` rows (a checkpoint inside it): for each of its
/// four convolutions the last C - 1 rows of [state | raw], as conv_state_kernel takes them after the whole chunk. `out`
/// is laid out as Engine::Visit::conv and holds the states from before the chunk where r < C - 1 (read, then written
/// over in place); the raws are the chunk's [T][KV] and [T][N].  A thread a channel of the visit's 2 KV + 2 N.
__global__ void __launch_bounds__(kTB) conv_at_kernel(float* __restrict__ out, const float* __restrict__ kraw,
                                                      const float* __restrict__ vraw, const float* __restrict__ oraw,
                                                      const float* __restrict__ fraw, int KV, int N, int C, int r) {
    const int c = blockIdx.x * kTB + threadIdx.x;
    if (c >= 2 * KV + 2 * N) return;
    const int which = c < KV ? 0 : c < 2 * KV ? 1 : c < 2 * KV + N ? 2 : 3;
    const int before = which == 0 ? 0 : which == 1 ? KV : which == 2 ? 2 * KV : 2 * KV + N, n = which < 2 ? KV : N;
    const float* const raw = which == 0 ? kraw : which == 1 ? vraw : which == 2 ? oraw : fraw;
    const int i = c - before;
    float* const st = out + (size_t) (C - 1) * before;
    float keep[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) keep[j] = j < C - 1 ? conv_in(raw, st, r, C - 1 - j, n, i, C) : 0.f;
#pragma unroll
    for (int j = 0; j < 7; ++j)
        if (j < C - 1) st[(size_t) j * n + i] = keep[j];
}

/// T rows' experts picked, a warp a row, as pick_plan_kernel picks them: ids, w [T][top_k].
struct PickIn {
    float* prob;         // [T][E]: the router's products, made the scores (their sigmoids) here
    const float* bias;   // [E] or null
    int32_t* ids;
    float* w;
    int E, top_k;
    float scale;
};
__global__ void __launch_bounds__(32) pick_kernel(PickIn a) {
    const int t = blockIdx.x, lane = threadIdx.x;
    __shared__ float sel[kExpertMax];
    float* prob = a.prob + (size_t) t * a.E;
    for (int e = lane; e < a.E; e += 32) {
        prob[e] = sigmoid_fast(prob[e]);
        sel[e] = pick_score(prob[e] + (a.bias ? a.bias[e] : 0.f));
    }
    __syncwarp();
    // (the picks go to their place as they are made, the weights scaled there after: arrays of them indexed by the
    // step would be a frame on every thread's stack, 256 bytes a thread of a chunk's every row)
    float sum = 0.f;
    int32_t* const ids = a.ids + (size_t) t * a.top_k;
    float* const w = a.w + (size_t) t * a.top_k;
    for (int k = 0; k < a.top_k; ++k) {
        float best = picked();
        int bi = 0;
        for (int e = lane; e < a.E; e += 32)
            if (sel[e] > best) {
                best = sel[e];
                bi = e;
            }
        warp_argmax(best, bi);   // (the largest, the lower index of equals)
        if (lane == 0) {
            const float pk = prob[bi];
            ids[k] = bi;
            sel[bi] = picked();
            w[k] = pk;
            sum += pk;
        }
        __syncwarp();
    }
    if (lane == 0) {
        const float r = a.scale / (sum + 1e-20f);
        for (int k = 0; k < a.top_k; ++k) w[k] = w[k] * r;
    }
}

// ---------------------------------------------------------------------------------------------- a chunk's grouping
/// A chunk's routed entries by expert on the card, every expert in its own number's slot: the host's grouping, an
/// expert's entries in their order.  group_mark_kernel sets each entry's token in its expert's mask and counts it
/// (cnt: kExpertMax counts, then E masks of W words; zero before it); group_kernel, a block an expert and 64 threads,
/// writes its bounds, its entries' token rows, outputs and expert, its tiles of kGroupTile entries for the FP16 tiles'
/// product (nvfp4_gemm's; the last expert's block fills the list up to tiles_cap with tiles of no entries) and its
/// matrices' address.
struct GroupIn {
    const int32_t* ids;   // [n_ent]: token t's k-th expert at t top_k + k
    int n_ent, top_k, E, W;
    int* cnt;
    int32_t *bounds, *ent_row, *ent_dst, *ent_exp, *tiles;
    int tiles_cap;
    unsigned long long* pptr;
    const uint8_t* slots;
    size_t stride;
};
__global__ void __launch_bounds__(kTB) group_mark_kernel(GroupIn a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_ent) return;
    const int e = a.ids[i], t = i / a.top_k;
    atomicOr(reinterpret_cast<unsigned*>(a.cnt + kExpertMax) + (size_t) e * a.W + (t >> 5), 1u << (t & 31));
    atomicAdd(a.cnt + e, 1);
}
__global__ void __launch_bounds__(64) group_kernel(GroupIn a) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    __shared__ int part[2][2];
    int base = 0, tb = 0;   // the entries and the tiles of the experts before this one
    for (int q = tid; q < e; q += 64) {
        const int c = a.cnt[q];
        base += c;
        tb += (c + kGroupTile - 1) / kGroupTile;
    }
    for (int o = 16; o > 0; o >>= 1) {
        base += __shfl_xor_sync(0xffffffffu, base, o);
        tb += __shfl_xor_sync(0xffffffffu, tb, o);
    }
    if (lane == 0) {
        part[wp][0] = base;
        part[wp][1] = tb;
    }
    __syncthreads();
    base = part[0][0] + part[1][0];
    tb = part[0][1] + part[1][1];
    const int c = a.cnt[e], nt = (c + kGroupTile - 1) / kGroupTile;
    if (tid == 0) {
        if (e == 0) a.bounds[0] = 0;
        a.bounds[e + 1] = base + c;
        a.pptr[e] = (unsigned long long) (uintptr_t) (a.slots + (size_t) e * a.stride);
    }
    for (int q = tid; q < nt; q += 64) a.tiles[tb + q] = e << 16 | q;
    if (e == a.E - 1)
        for (int q = tb + nt + tid; q < a.tiles_cap; q += 64) a.tiles[q] = e << 16 | 0xFFFF;
    // an entry's place among its expert's: the set bits before its token's
    const unsigned* const mask = reinterpret_cast<const unsigned*>(a.cnt + kExpertMax) + (size_t) e * a.W;
    __shared__ int wsum[2];
    int run = base;
    for (int w0 = 0; w0 < a.W; w0 += 64) {
        const int w = w0 + tid;
        unsigned bits = w < a.W ? mask[w] : 0u;
        const int pc = __popc(bits);
        int incl = pc;
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += u;
        }
        if (lane == 31) wsum[wp] = incl;
        __syncthreads();
        int pos = run + (wp == 1 ? wsum[0] : 0) + incl - pc;
        while (bits != 0u) {
            const int t = w * 32 + __ffs((int) bits) - 1;
            bits &= bits - 1u;
            const int32_t* const r = a.ids + (size_t) t * a.top_k;
            int q = 0;
            while (r[q] != e) ++q;
            a.ent_row[pos] = t;
            a.ent_dst[pos] = t * a.top_k + q;
            a.ent_exp[pos] = e;
            ++pos;
        }
        run += wsum[0] + wsum[1];
        __syncthreads();
    }
}

/// A chunk's routed entries after their gate/up products: h = beta tanh(g s / beta) sigmoid(g s) * lbeta tanh(u s /
/// lbeta), s the entry's expert's scale (`scale` [E], or null: 1).  gu [n][2 F], the gate first; h [n][F].
__global__ void situ_rows_kernel(const float* __restrict__ gu, const int32_t* __restrict__ ent_exp,
                                 const float* __restrict__ scale, float* __restrict__ h, long long n, int F, float beta,
                                 float lbeta) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * F) return;
    const long long r = i / F;
    const int k = (int) (i % F);
    const float s = scale ? scale[ent_exp[r]] : 1.0f;
    const float g = gu[r * 2 * F + k] * s, u = gu[r * 2 * F + F + k] * s;
    h[i] = beta * tanhf(g / beta) / (1.0f + __expf(-g)) * (lbeta * tanhf(u / lbeta));
}

// ---------------------------------------------------------------------------------------------- a chunk's loop gates
/// The gates' input of T rows for a GEMM: z[t] = [u / rms(u) ; m / rms(m)] (2 N floats).  A block a row.
__global__ void __launch_bounds__(kTB) ctrl_cat_kernel(const float* __restrict__ u, const float* __restrict__ m,
                                                       float* __restrict__ z, int N) {
    const int t = blockIdx.x;
    __shared__ float red[8][2];
    const float* ur = u + (size_t) t * N;
    const float* mr = m + (size_t) t * N;
    float v[2] = {0.f, 0.f};
    for (int i = threadIdx.x; i < N; i += kTB) {
        v[0] += ur[i] * ur[i];
        v[1] += mr[i] * mr[i];
    }
    block_sums<2>(v, red);
    const float iu = rsqrtf(v[0] / (float) N + 1e-6f), im = rsqrtf(v[1] / (float) N + 1e-6f);
    float* zr = z + (size_t) t * 2 * N;
    for (int i = threadIdx.x; i < N; i += kTB) {
        zr[i] = ur[i] * iu;
        zr[N + i] = mr[i] * im;
    }
}
/// The gate's h without z: a block 64 rows of T by the R = 64 outputs over one K slice of [u | m] (gridDim.y slices of
/// 2 N / gridDim.y columns, whole 16-column steps of one half each), its partial sums into part[slice][t][r] and its
/// rows' squares into sq[slice][t]; gate_h_join_kernel scales and joins them.  256 threads, a thread 4 rows by 4
/// outputs; the tiles k-major in shared memory.
constexpr int kGateRows = 64, kGateK = 16;
constexpr int kGateThreads = 256;   // the gate's tile kernels' block: 16 by 16 threads, a thread 4 rows by 4 outputs
__global__ void __launch_bounds__(kGateThreads)
gate_h_part_kernel(const float* __restrict__ u, const float* __restrict__ m, const float* __restrict__ D,
                   float* __restrict__ part, float* __restrict__ sq, int T, int N) {
    constexpr int R = 64;
    __shared__ __align__(16) float as[kGateK][kGateRows + 4];
    __shared__ __align__(16) float bs[kGateK][R + 4];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4, t0 = blockIdx.x * kGateRows;
    const int span = 2 * N / (int) gridDim.y, k0 = blockIdx.y * span, k1 = k0 + span;
    const int lr = tid >> 2, lq = (tid & 3) * 4;   // (the loads: a row or output, four columns)
    float acc[4][4] = {};
    float ss = 0.f;
    for (int k = k0; k < k1; k += kGateK) {
        const float* src = k < N ? u : m;
        const int kc = k < N ? k : k - N;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t0 + lr < T) a = *reinterpret_cast<const float4*>(src + (size_t) (t0 + lr) * N + kc + lq);
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        const float4 b = *reinterpret_cast<const float4*>(D + (size_t) lr * 2 * N + k + lq);
        as[lq][lr] = a.x;
        as[lq + 1][lr] = a.y;
        as[lq + 2][lr] = a.z;
        as[lq + 3][lr] = a.w;
        bs[lq][lr] = b.x;
        bs[lq + 1][lr] = b.y;
        bs[lq + 2][lr] = b.z;
        bs[lq + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < kGateK; ++q) {
            const float4 x = *reinterpret_cast<const float4*>(&as[q][ty * 4]);
            const float4 w = *reinterpret_cast<const float4*>(&bs[q][tx * 4]);
            const float xs[4] = {x.x, x.y, x.z, x.w}, ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xs[i], ws[j], acc[i][j]);
        }
        __syncthreads();
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if ((tid & 3) == 0 && t0 + lr < T) sq[(size_t) blockIdx.y * T + t0 + lr] = ss;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty * 4 + i;
        if (t < T)
            *reinterpret_cast<float4*>(part + ((size_t) blockIdx.y * T + t) * R + tx * 4) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}
/// h[t][r] = the u slices' sums / rms(u) + the m slices' (the first half of the S slices are u's).  A thread an output.
__global__ void gate_h_join_kernel(const float* __restrict__ part, const float* __restrict__ sq, float* __restrict__ h,
                                   int T, int N, int S) {
    constexpr int R = 64;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * R) return;
    const int t = i / R;
    float su = 0.f, sm = 0.f, qu = 0.f, qm = 0.f;
    for (int s = 0; s < S / 2; ++s) {
        su += part[(size_t) s * T * R + i];
        qu += sq[(size_t) s * T + t];
    }
    for (int s = S / 2; s < S; ++s) {
        sm += part[(size_t) s * T * R + i];
        qm += sq[(size_t) s * T + t];
    }
    h[i] = su * rsqrtf(qu / (float) N + 1e-6f) + sm * rsqrtf(qm / (float) N + 1e-6f);
}
/// out = (1 - tanh(F h)) u + tanh(G h) m: the gate's two products (R = 64) and its application in one launch, a block
/// 64 rows by 64 of the N outputs (grid (N / 64, ceil(T / 64))), 256 threads, a thread 4 rows by 4 outputs.
__global__ void __launch_bounds__(kGateThreads)
gate_apply_rows_kernel(const float* __restrict__ u, const float* __restrict__ m, const float* __restrict__ h,
                       const float* __restrict__ G, const float* __restrict__ F, float* __restrict__ out, int T,
                       int N) {
    constexpr int R = 64, KS = 32;
    __shared__ __align__(16) float hs[KS][kGateRows + 4];
    __shared__ __align__(16) float gs[KS][64 + 4];
    __shared__ __align__(16) float fs[KS][64 + 4];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int o0 = blockIdx.x * 64, t0 = blockIdx.y * kGateRows;
    float ag[4][4] = {}, af[4][4] = {};
    for (int k0 = 0; k0 < R; k0 += KS) {
        for (int e = tid; e < kGateRows * KS / 4; e += kGateThreads) {   // (a row or output, four of the step's
                                                                         // columns)
            const int r = e / (KS / 4), q = (e % (KS / 4)) * 4;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < T) a = *reinterpret_cast<const float4*>(h + (size_t) (t0 + r) * R + k0 + q);
            const float4 g = *reinterpret_cast<const float4*>(G + (size_t) (o0 + r) * R + k0 + q);
            const float4 f = *reinterpret_cast<const float4*>(F + (size_t) (o0 + r) * R + k0 + q);
            hs[q][r] = a.x;
            hs[q + 1][r] = a.y;
            hs[q + 2][r] = a.z;
            hs[q + 3][r] = a.w;
            gs[q][r] = g.x;
            gs[q + 1][r] = g.y;
            gs[q + 2][r] = g.z;
            gs[q + 3][r] = g.w;
            fs[q][r] = f.x;
            fs[q + 1][r] = f.y;
            fs[q + 2][r] = f.z;
            fs[q + 3][r] = f.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int q = 0; q < KS; ++q) {
            const float4 x = *reinterpret_cast<const float4*>(&hs[q][ty * 4]);
            const float4 wg = *reinterpret_cast<const float4*>(&gs[q][tx * 4]);
            const float4 wf = *reinterpret_cast<const float4*>(&fs[q][tx * 4]);
            const float xs[4] = {x.x, x.y, x.z, x.w}, g4[4] = {wg.x, wg.y, wg.z, wg.w},
                        f4[4] = {wf.x, wf.y, wf.z, wf.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ag[i][j] = fmaf(xs[i], g4[j], ag[i][j]);
                    af[i][j] = fmaf(xs[i], f4[j], af[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty * 4 + i;
        if (t >= T) continue;
        const size_t at = (size_t) t * N + o0 + tx * 4;
        const float4 uu = *reinterpret_cast<const float4*>(u + at), mm = *reinterpret_cast<const float4*>(m + at);
        float4 o;
        o.x = (1.0f - tanhf(af[i][0])) * uu.x + tanhf(ag[i][0]) * mm.x;
        o.y = (1.0f - tanhf(af[i][1])) * uu.y + tanhf(ag[i][1]) * mm.y;
        o.z = (1.0f - tanhf(af[i][2])) * uu.z + tanhf(ag[i][2]) * mm.z;
        o.w = (1.0f - tanhf(af[i][3])) * uu.w + tanhf(ag[i][3]) * mm.w;
        *reinterpret_cast<float4*>(out + at) = o;
    }
}
/// out = (1 - tanh(sf)) u + tanh(sg) m over n values (sg, sf: the gain's and the forget's products)
__global__ void ctrl_gate_kernel(const float* __restrict__ u, const float* __restrict__ m, const float* __restrict__ sg,
                                 const float* __restrict__ sf, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (1.0f - tanhf(sf[i])) * u[i] + tanhf(sg[i]) * m[i];
}

// ---------------------------------------------------------------------------------------------- a chunk's attention
// On the tensor cores: mma.m16n8k16 (FP16 in, FP32 sums), operands through ldmatrix from shared memory whose rows are
// padded so that ldmatrix's eight rows fall on distinct banks (the Hy4 path's tiles: src/hy4/hy4_prompt.cuh).
/// 16 bytes from `sh` bytes into the 8-byte words at p (sh 0, 2, 4 or 6: a q8_0 block's codes lie so in a K/V head's
/// 136 bytes), read as whole words: three, or two where they start at one (nothing past them is read)
__device__ __forceinline__ uint4 q8_codes16(const unsigned long long* __restrict__ p, int sh) {
    const unsigned long long w0 = p[0], w1 = p[1];
    unsigned long long lo = w0, hi = w1;
    if (sh) {
        const unsigned long long w2 = p[2];
        lo = (w0 >> (8 * sh)) | (w1 << (64 - 8 * sh));
        hi = (w1 >> (8 * sh)) | (w2 << (64 - 8 * sh));
    }
    return make_uint4((unsigned) lo, (unsigned) (lo >> 32), (unsigned) hi, (unsigned) (hi >> 32));
}
/// four q8_0 codes times their block's scale (twice in d), as halves
__device__ __forceinline__ uint2 q8_widen4(uint32_t w, __half2 d) {
    __half2 lo, hi;
    lamina::kernels::q8_widen4(w, d, lo, hi);
    return make_uint2(lamina::kernels::half2_bits(lo), lamina::kernels::half2_bits(hi));
}

constexpr int kTcPad = 136;                             // a row of 128 halves in shared memory (272 bytes)
constexpr int kTcRows = lamina::kernels::fa32::kRows;   // a decode forward's rows and query
                                                        // heads a block (attn_rows_kernel)

struct __align__(16) TcSmem {
    __half q[kTcRows * kTcPad];
    __half k[kTcCells * kTcPad];
    __half v[kTcCells * kTcPad];
    __half p[kTcRows * lamina::kernels::fa32::kPPad];
    float red[2][4][kTcRows];   // [max | sum][the cells' quarter][row]
};

/// A chunk's attention of one query head on the tensor cores, a warp 16 rows: block (b, h, s) takes rows 16 NW b ..
/// of head h over the cells its rows see, in tiles of 32 on the range's own grid (K and V of the head's K/V head as
/// halves in shared memory; with Q8 the q8_0 blocks arrive as stored and are widened there).  A warp scores its rows
/// against the tile (q in registers as the products' row operands, K through ldmatrix), turns the scores into
/// probabilities where they stand - a product's sums lie in the lanes as the next one's row operand - and adds the
/// tile's V rows.  Halves: the next tile arrives behind the products in the other of two buffers, one barrier a tile.
/// The cells are a range in position order (c.first): a full visit's from position 0, a window visit's from win - 1
/// before the chunk; a row sees those at or before it, and within `win` of it.  logit = q . k / sqrt(D) + the bias of
/// the cell's distance: ring[slot mod ext] within ext of the row (bias_ring_kernel), `far` past it; a tile every row
/// of the block sees whole and past the table takes neither a mask nor a load.  An online softmax that starts from
/// the zero sink (m = 0, l = 1); the output, divided by l and times sigmoid(gate), to out [T][H * D].  With a grid of
/// several segments (gridDim.z) a block takes its share of the tiles, for a few rows over many cells: more blocks
/// than the rows and heads make, the segments' partial sums joined by tc_merge_kernel.  D is 128, ext a multiple of
/// 32.  Grid (ceil(T / (16 NW)), H, segments), block 32 (NW + NP).
struct TcIn {
    Cells c;
    const float* q;       // [T][H][D]
    const float* ring;    // [T][H][ext]: the bias by cell; not read with ext 0
    const float* far;     // [T][H]: the bias of a cell past the table (-sink)
    const float* gate;    // [T][H * D]
    const int32_t* pos;   // [T]
    float* out;           // [T][H * D]
    int T, H, HK, ext, win;
    long long cells;    // the range's cells in use
    float* part;        // not null: [T][H][D + 2], a row and head's partial sums (the largest logit m, the sum of
                        // exp(logit - m), that-weighted V) instead of `out`: another card's share, or this one's
                        // where others' are joined to it (tc_merge_kernel)
    int no_sink;        // the sums without the zero sink (a card's cells alone)
    long long lo;       // a full visit's first cell on this card (the cells before it are other cards')
    float* seg;         // several segments: [segments - 1][T][H][D + 2], the sums of those after the first (the
                        // first one's to `part`)
    const __half* qh;   // not null: q as halves in place of `q` (a cell card's copy, rounded as the kernel rounds)
};
/// q as halves, two values a thread as the chunk kernel rounds them (__floats2half2_rn): a cell card's copy of a
/// chunk's q, half the bytes over the link
__global__ void q_halves_kernel(const float* __restrict__ q, __half2* __restrict__ h, long long n2) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) {
        const float2 v = reinterpret_cast<const float2*>(q)[i];
        h[i] = __floats2half2_rn(v.x, v.y);
    }
}
/// NP (q8_0 cells): warps of their own that fetch a tile's cells and widen them into halves for the next step while
/// the NW warps score the current one - two tiles of halves, one barrier a step for every warp, and the producers'
/// own (named barrier 1) around the raw tile they share.  0: every warp widens between two barriers.
template <int NW, bool Q8, int NP = 0> __global__ void __launch_bounds__((NW + NP) * 32) attn_tc_kernel(TcIn a) {
    static_assert(NP == 0 || Q8, "producer warps widen q8_0 cells");
    constexpr int D = kHeadDim, ROWS = 16 * NW, NT = 32 * NW;
    constexpr int kRawCell = (D / 32) * kQ8_0Bytes;                                      // a cell's q8_0 blocks
                                                                                         // of one K/V head
    __shared__ __align__(16) __half tile[Q8 && NP == 0 ? 1 : 2][2][kTcCells * kTcPad];   // [buffer][K | V]
    __shared__ __align__(16) uint8_t raw[2][Q8 ? kTcCells * kRawCell : 16];              // Q8: [K | V] as stored
    const int t0 = blockIdx.x * ROWS, h = blockIdx.y, g = h / (a.H / a.HK);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int li = lane >> 3, lr = lane & 7, tig = lane & 3;
    const int nrows = min(ROWS, a.T - t0);
    const long long p_first = a.pos[t0], p_last = a.pos[t0 + nrows - 1];
    const long long first = (long long) a.c.first;
    // the block's cells: slots [s_true, s_lo + cnt) of the range, its tiles from the grid's slot s_lo at or before
    const long long s_true = max(max(0LL, (a.win ? max(0LL, p_first - a.win + 1) : 0LL) - first), a.lo);
    const long long s_lo = s_true / kTcCells * kTcCells;
    const int c_min = (int) (s_true - s_lo);
    const int cnt = (int) (min(p_last - first + 1, a.cells) - s_lo);
    const size_t cbytes = cell_bytes(a.c, a.HK, D);
    const int n_all = (max(cnt, 0) + kTcCells - 1) / kTcCells, n_seg = (int) gridDim.z, sg = (int) blockIdx.z;
    const int it0 = (int) ((long long) n_all * sg / n_seg), n_tiles = (int) ((long long) n_all * (sg + 1) / n_seg);
    // (the threads that fetch and widen: the producers' where there are, else every one)
    const int ft = NP > 0 ? tid - NT : tid, fn = NP > 0 ? 32 * NP : NT;
    auto fetch = [&](int buf, int base) {
        if constexpr (Q8) {   // 17 chunks of 8 bytes a cell and side
            for (int i = ft; i < 2 * kTcCells * (kRawCell / 8); i += fn) {
                const int side = i >= kTcCells * (kRawCell / 8), j = i - side * kTcCells * (kRawCell / 8);
                const int c = j / (kRawCell / 8), ch = j % (kRawCell / 8);
                uint8_t* d = raw[side] + c * kRawCell + ch * 8;
                if (base + c < cnt)
                    cp_async8(d, (side ? a.c.v : a.c.k) + (size_t) (s_lo + base + c) * cbytes + (size_t) g * kRawCell +
                                     ch * 8);
                else *reinterpret_cast<unsigned long long*>(d) = 0ull;
            }
        } else {   // 16 chunks of 16 bytes a cell and side
            for (int i = tid; i < kTcCells * 16; i += NT) {
                const int c = i / 16, ch = i % 16;
                __half* kd = tile[buf][0] + c * kTcPad + ch * 8;
                __half* vd = tile[buf][1] + c * kTcPad + ch * 8;
                if (base + c < cnt) {
                    const size_t at = (size_t) (s_lo + base + c) * cbytes + (size_t) g * D * 2 + ch * 16;
                    cp_async16(kd, a.c.k + at);
                    cp_async16(vd, a.c.v + at);
                } else {
                    *reinterpret_cast<uint4*>(kd) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(vd) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        cp_commit();
    };
    auto widen = [&](int buf) {   // the raw tile's blocks into halves, eight values a step
        for (int i = ft; i < 2 * kTcCells * 16; i += fn) {
            const int side = i >= kTcCells * 16, j = i - side * kTcCells * 16, c = j / 16, u = j % 16, blk = u / 4;
            const uint8_t* cell = raw[side] + c * kRawCell;
            const __half dh = *reinterpret_cast<const __half*>(cell + blk * kQ8_0Bytes);
            const __half2 d = __halves2half2(dh, dh);
            const int at = blk * kQ8_0Bytes + 2 + (u % 4) * 8;   // the codes: at a word, or two bytes into one
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(cell + (at & ~3));
            uint32_t w0 = wp[0], w1 = wp[1];
            if (at & 2) {
                const uint32_t w2 = wp[2];
                w0 = (w0 >> 16) | (w1 << 16);
                w1 = (w1 >> 16) | (w2 << 16);
            }
            const uint2 x0 = q8_widen4(w0, d), x1 = q8_widen4(w1, d);
            *reinterpret_cast<uint4*>(tile[buf][side] + c * kTcPad + u * 8) = make_uint4(x0.x, x0.y, x1.x, x1.y);
        }
    };
    if constexpr (NP > 0) {
        if (tid >= NT) {   // a producer: tile it0 before the products start, then each step the next one
            auto bar = [] { lamina::kernels::bar_sync(1, 32 * NP); };
            if (it0 < n_tiles) {
                fetch(0, it0 * kTcCells);
                cp_wait<0>();
                bar();
                widen(0);
                bar();
                if (it0 + 1 < n_tiles) fetch(0, (it0 + 1) * kTcCells);
            }
            __syncthreads();
            for (int it = it0; it < n_tiles; ++it) {
                if (it + 1 < n_tiles) {
                    cp_wait<0>();
                    bar();
                    widen((it + 1 - it0) & 1);
                    bar();
                    if (it + 2 < n_tiles) fetch(0, (it + 2) * kTcCells);
                }
                __syncthreads();
            }
            return;
        }
        __syncthreads();   // (tile it0 is widened)
    } else {
        if (it0 < n_tiles) fetch(0, it0 * kTcCells);
    }
    const int rA = w * 16 + (lane >> 2), rB = rA + 8;
    const bool inA = rA < nrows, inB = rB < nrows;
    const size_t hA = (size_t) (t0 + (inA ? rA : 0)) * a.H + h, hB = (size_t) (t0 + (inB ? rB : 0)) * a.H + h;
    // q as the products' row operands: step ks is dims 16 ks .. +15
    unsigned qa[8][4];
    {
        if (a.qh != nullptr) {   // (halves already: their bits as the floats' rounding gives them)
            const unsigned* hA2 = reinterpret_cast<const unsigned*>(a.qh + hA * D + 2 * tig);
            const unsigned* hB2 = reinterpret_cast<const unsigned*>(a.qh + hB * D + 2 * tig);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa[ks][0] = inA ? hA2[8 * ks] : 0u;
                qa[ks][1] = inB ? hB2[8 * ks] : 0u;
                qa[ks][2] = inA ? hA2[8 * ks + 4] : 0u;
                qa[ks][3] = inB ? hB2[8 * ks + 4] : 0u;
            }
        } else {
            const float* qA = a.q + hA * D + 2 * tig;
            const float* qB = a.q + hB * D + 2 * tig;
            const float2 z = make_float2(0.f, 0.f);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const float2 a0 = inA ? *reinterpret_cast<const float2*>(qA + 16 * ks) : z;
                const float2 a1 = inB ? *reinterpret_cast<const float2*>(qB + 16 * ks) : z;
                const float2 a2 = inA ? *reinterpret_cast<const float2*>(qA + 16 * ks + 8) : z;
                const float2 a3 = inB ? *reinterpret_cast<const float2*>(qB + 16 * ks + 8) : z;
                qa[ks][0] = h2(a0.x, a0.y);
                qa[ks][1] = h2(a1.x, a1.y);
                qa[ks][2] = h2(a2.x, a2.y);
                qa[ks][3] = h2(a3.x, a3.y);
            }
        }
    }
    const float scale = rsqrtf((float) D);
    // a row's own slot from s_lo (the first row's: the block's nearest), and the bias past the table
    const int sA = inA ? (int) ((long long) a.pos[t0 + rA] - first - s_lo) : 0;
    const int sB = inB ? (int) ((long long) a.pos[t0 + rB] - first - s_lo) : 0;
    const int s_first = (int) (p_first - first - s_lo);
    const float fA = inA ? a.far[hA] : -INFINITY, fB = inB ? a.far[hB] : -INFINITY;
    const float* ringA = a.ring + hA * a.ext + 2 * tig;
    const float* ringB = a.ring + hB * a.ext + 2 * tig;
    int j0 = a.ext > 0 ? (int) ((s_lo + (long long) it0 * kTcCells) % a.ext) : 0;   // the tile's first slot in the ring
    const bool sink = !a.no_sink && sg == 0;
    float mA = sink ? 0.f : -1e30f, mB = mA, lA = sink ? 1.f : 0.f, lB = lA;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    for (int it = it0; it < n_tiles; ++it) {
        const int base = it * kTcCells;
        const __half *kt, *vt;
        if constexpr (NP > 0) {   // (the producers widened this one in the step before)
            kt = tile[(it - it0) & 1][0];
            vt = tile[(it - it0) & 1][1];
        } else if constexpr (Q8) {   // the blocks into halves, eight values a step; then the next tile's on their way
            cp_wait<0>();
            __syncthreads();   // the tile has arrived, and the last one's cells were read
            widen(0);
            __syncthreads();
            if (it + 1 < n_tiles) fetch(0, base + kTcCells);
            kt = tile[0][0];
            vt = tile[0][1];
        } else {
            cp_wait<0>();
            __syncthreads();   // the tile has arrived, and the last one's cells were read
            if (it + 1 < n_tiles) fetch((it + 1 - it0) & 1, base + kTcCells);
            kt = tile[(it - it0) & 1][0];
            vt = tile[(it - it0) & 1][1];
        }
        // a tile every row of the block sees whole and past the table: no cell's distance to look at
        const bool far =
            a.win == 0 && base >= c_min && base + kTcCells <= cnt && s_first - (base + kTcCells - 1) >= a.ext;
        float2 gA[4], gB[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) gA[nt] = gB[nt] = make_float2(0.f, 0.f);
        if (!far && a.ext > 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gA[nt] = *reinterpret_cast<const float2*>(ringA + j0 + 8 * nt);
                gB[nt] = *reinterpret_cast<const float2*>(ringB + j0 + 8 * nt);
            }
        }
        if (a.ext > 0) j0 = j0 + kTcCells >= a.ext ? j0 + kTcCells - a.ext : j0 + kTcCells;
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk += 2) {
            unsigned b[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) ldsm4(b[nt], kt + (nt * 8 + lr) * kTcPad + li * 8 + kk * 16);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) mma16816(sc[nt], qa[kk], b[nt][0], b[nt][1]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) mma16816(sc[nt], qa[kk + 1], b[nt][2], b[nt][3]);
        }
        float xA = -INFINITY, xB = -INFINITY;
        if (far) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    sc[nt][e] = sc[nt][e] * scale + fA;
                    sc[nt][2 + e] = sc[nt][2 + e] * scale + fB;
                    xA = fmaxf(xA, sc[nt][e]);
                    xB = fmaxf(xB, sc[nt][2 + e]);
                }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = base + nt * 8 + 2 * tig + e;
                    const int dA = sA - col, dB = sB - col;
                    const bool in = col >= c_min && col < cnt;
                    const bool okA = inA && in && dA >= 0 && (a.win == 0 || dA < a.win);
                    const bool okB = inB && in && dB >= 0 && (a.win == 0 || dB < a.win);
                    const float vA = dA < a.ext ? (e ? gA[nt].y : gA[nt].x) : fA;
                    const float vB = dB < a.ext ? (e ? gB[nt].y : gB[nt].x) : fB;
                    sc[nt][e] = okA ? sc[nt][e] * scale + vA : -INFINITY;
                    sc[nt][2 + e] = okB ? sc[nt][2 + e] * scale + vB : -INFINITY;
                    xA = fmaxf(xA, sc[nt][e]);
                    xB = fmaxf(xB, sc[nt][2 + e]);
                }
        }
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
        const float aA = __expf(mA - nA), aB = __expf(mB - nB);
        float sumA[4], sumB[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[nt][e] = sc[nt][e] == -INFINITY ? 0.f : __expf(sc[nt][e] - nA);
                sc[nt][2 + e] = sc[nt][2 + e] == -INFINITY ? 0.f : __expf(sc[nt][2 + e] - nB);
            }
            sumA[nt] = sc[nt][0] + sc[nt][1];
            sumB[nt] = sc[nt][2] + sc[nt][3];
            sumA[nt] += __shfl_xor_sync(0xffffffffu, sumA[nt], 1);
            sumA[nt] += __shfl_xor_sync(0xffffffffu, sumA[nt], 2);
            sumB[nt] += __shfl_xor_sync(0xffffffffu, sumB[nt], 1);
            sumB[nt] += __shfl_xor_sync(0xffffffffu, sumB[nt], 2);
        }
        lA = lA * aA + ((sumA[0] + sumA[1]) + (sumA[2] + sumA[3]));
        lB = lB * aB + ((sumB[0] + sumB[1]) + (sumB[2] + sumB[3]));
        mA = nA;
        mB = nB;
        if (__any_sync(0xffffffffu, aA != 1.f || aB != 1.f)) {   // (a row's largest logit moved: rare past the start)
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][0] *= aA;
                o[j][1] *= aA;
                o[j][2] *= aB;
                o[j][3] *= aB;
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {   // the tile's halves: the probabilities of 16 cells as a row operand
            const unsigned pa[4] = {h2(sc[2 * k][0], sc[2 * k][1]), h2(sc[2 * k][2], sc[2 * k][3]),
                                    h2(sc[2 * k + 1][0], sc[2 * k + 1][1]), h2(sc[2 * k + 1][2], sc[2 * k + 1][3])};
            const __half* vrow = vt + (16 * k + ((li & 1) << 3) + lr) * kTcPad + (li >> 1) * 8;
#pragma unroll
            for (int n4 = 0; n4 < 8; ++n4) {
                unsigned b[4];
                ldsm4t(b, vrow + n4 * 16);
                mma16816(o[2 * n4], pa, b[0], b[1]);
                mma16816(o[2 * n4 + 1], pa, b[2], b[3]);
            }
        }
        if constexpr (NP > 0) __syncthreads();   // (the producers' next tile is whole; this one may be written)
    }
    if (a.part) {   // the partial sums: a row's m and l by one of its lanes, its values by each lane's
        float* const to = sg == 0 ? a.part : a.seg + (size_t) (sg - 1) * a.T * a.H * (D + 2);
        float* pA = to + hA * (D + 2);
        float* pB = to + hB * (D + 2);
        if (tig == 0) {
            if (inA) *reinterpret_cast<float2*>(pA) = make_float2(mA, lA);
            if (inB) *reinterpret_cast<float2*>(pB) = make_float2(mB, lB);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d = j * 8 + 2 * tig;
            if (inA) *reinterpret_cast<float2*>(pA + 2 + d) = make_float2(o[j][0], o[j][1]);
            if (inB) *reinterpret_cast<float2*>(pB + 2 + d) = make_float2(o[j][2], o[j][3]);
        }
        return;
    }
    const float iA = 1.f / lA, iB = 1.f / lB;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = j * 8 + 2 * tig;
        if (inA) {
            const size_t at = hA * D + d;
            const float2 gt = *reinterpret_cast<const float2*>(a.gate + at);
            *reinterpret_cast<float2*>(a.out + at) = make_float2(gated(o[j][0] * iA, gt.x), gated(o[j][1] * iA, gt.y));
        }
        if (inB) {
            const size_t at = hB * D + d;
            const float2 gt = *reinterpret_cast<const float2*>(a.gate + at);
            *reinterpret_cast<float2*>(a.out + at) = make_float2(gated(o[j][2] * iB, gt.x), gated(o[j][3] * iB, gt.y));
        }
    }
}

/// A decode forward's rows (1 .. kMaxT) over a stretch of a visit's cells, on the tensor cores: block (cb, g) takes the
/// rows' query heads of K/V head g (row r: forward row r / QH, its head r % QH of g's; T QH <= 32) over stretch cb, in
/// tiles of 32 cells (K and V of the K/V head, halves, or with Q8 q8_0 blocks widened into halves as they are
/// stashed), so a visit's cells are read once whatever the rows (a full visit's cells are the time of a token deep in
/// a context).  A stretch's sums a row and head: m, the sum of exp(logit - m) and that-weighted V, no sink, into part
/// [T][H][n_chunks][D + 2] (m = -1e30 and a sum of 0 where a row sees none of the cells).  A row's sums do not depend
/// on the rows scored with it: a forward of several rows leaves what a row at a time leaves, to the bit.  A ring's
/// slot stands for the position last written there, and with `dyn` a ring's stretches start at slot dyn[2] and go on
/// past its end to its start (the drafter's rings: the cells in use alone).  The arithmetic is the chunks': q and the
/// probabilities as halves.  A tile's step is lamina/kernels/fa_tile32.cuh's (warps: scores m-tile w & 1 x cells
/// (w >> 1) * 8 .. +8; values m-tile w & 1 x dims (w >> 1) * 32 .. +32).  The next tile waits in registers through the
/// current one's products.  Grid (stretches, K/V heads), block 256.
constexpr int kRowsThreads = 256;   // attn_rows_kernel's block: 8 warps, a cell's eighth (Q8) or two of its chunks each
static_assert(kRowsThreads == 8 * kTcCells && 2 * kRowsThreads == kTcCells * (kHeadDim / 8), "attn_rows_kernel's tile");
template <bool Q8> __global__ void __launch_bounds__(kRowsThreads, 1) attn_rows_kernel(AttnIn a, int T) {
    constexpr int D = kHeadDim;
    __shared__ TcSmem sm;
    const int cb = blockIdx.x, g = blockIdx.y;
    if (a.dyn && cb >= a.dyn[1]) return;
    const int QH = a.H / a.HK, NQ = T * QH;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int tig = lane & 3;
    const long long live = *a.live, last = live - 1, cap = (long long) a.c.cap, first = (long long) a.c.first;
    // the block's cells: slots [s_lo, s_lo + cnt) - a range's stretch_lo's, a ring's with `dyn` modulo its size
    const bool wrap = a.c.ring && a.dyn != nullptr;
    long long s_lo;
    int cnt;
    if (!a.c.ring) {
        const int i = a.dyn[2] + cb;
        s_lo = max(stretch_lo(i), (long long) a.dyn[0]);
        cnt = (int) (min(stretch_lo(i + 1), live) - s_lo);
    } else {
        const int chunk = a.dyn ? a.dyn[0] : a.chunk;
        s_lo = (a.dyn ? a.dyn[2] : 0) + (long long) cb * chunk;
        cnt = wrap ? chunk : (int) (min(s_lo + chunk, cap) - s_lo);
    }
    const size_t cbytes = cell_bytes(a.c, a.HK, D);
    auto slot_of = [&](int col) { return wrap ? (s_lo + col) % cap : s_lo + col; };
    // the queries as halves
    for (int i = tid; i < kTcRows * (D / 4); i += kRowsThreads) {
        const int r = i / (D / 4), c4 = i % (D / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < NQ)
            v = *reinterpret_cast<const float4*>(a.q + ((size_t) (r / QH) * a.H + g * QH + r % QH) * D + 4 * c4);
        *reinterpret_cast<uint2*>(sm.q + r * kTcPad + 4 * c4) = make_uint2(h2(v.x, v.y), h2(v.z, v.w));
    }
    // a tile: 32 cells of K and of V (attn_tc_kernel's)
    uint4 nk[2], nv[2];
    [[maybe_unused]] __half dk = __float2half(0.f), dv = dk;
    auto fetch = [&](int base) {
        if constexpr (Q8) {
            const int c = tid / 8, pc = tid % 8;
            nk[0] = nv[0] = make_uint4(0, 0, 0, 0);
            dk = dv = __float2half(0.f);
            if (base + c < cnt) {   // (a head's 136 bytes start at a word; block j's codes 34 j + 2 bytes in)
                const size_t head = (size_t) slot_of(base + c) * cbytes + (size_t) g * (D / 32) * kQ8_0Bytes;
                const int o = (pc / 2) * kQ8_0Bytes + 2 + (pc % 2) * 16;
                const uint8_t *kb = a.c.k + head, *vb = a.c.v + head;
                dk = *reinterpret_cast<const __half*>(kb + (pc / 2) * kQ8_0Bytes);
                dv = *reinterpret_cast<const __half*>(vb + (pc / 2) * kQ8_0Bytes);
                nk[0] = q8_codes16(reinterpret_cast<const unsigned long long*>(kb) + o / 8, o % 8);
                nv[0] = q8_codes16(reinterpret_cast<const unsigned long long*>(vb) + o / 8, o % 8);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = tid + kRowsThreads * j, c = i / 16, ch = i % 16;
                if (base + c < cnt) {
                    const size_t at = (size_t) slot_of(base + c) * cbytes + (size_t) g * D * 2 + ch * 16;
                    nk[j] = *reinterpret_cast<const uint4*>(a.c.k + at);
                    nv[j] = *reinterpret_cast<const uint4*>(a.c.v + at);
                } else {
                    nk[j] = nv[j] = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };
    auto stash = [&] {
        if constexpr (Q8) {
            const int c = tid / 8, pc = tid % 8;
            const __half2 dk2 = __halves2half2(dk, dk), dv2 = __halves2half2(dv, dv);
            const uint2 k0 = q8_widen4(nk[0].x, dk2), k1 = q8_widen4(nk[0].y, dk2), k2 = q8_widen4(nk[0].z, dk2),
                        k3 = q8_widen4(nk[0].w, dk2);
            const uint2 v0 = q8_widen4(nv[0].x, dv2), v1 = q8_widen4(nv[0].y, dv2), v2 = q8_widen4(nv[0].z, dv2),
                        v3 = q8_widen4(nv[0].w, dv2);
            uint4* kd = reinterpret_cast<uint4*>(sm.k + c * kTcPad + pc * 16);
            uint4* vd = reinterpret_cast<uint4*>(sm.v + c * kTcPad + pc * 16);
            kd[0] = make_uint4(k0.x, k0.y, k1.x, k1.y);
            kd[1] = make_uint4(k2.x, k2.y, k3.x, k3.y);
            vd[0] = make_uint4(v0.x, v0.y, v1.x, v1.y);
            vd[1] = make_uint4(v2.x, v2.y, v3.x, v3.y);
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = tid + kRowsThreads * j, c = i / 16, ch = i % 16;
                *reinterpret_cast<uint4*>(sm.k + c * kTcPad + ch * 8) = nk[j];
                *reinterpret_cast<uint4*>(sm.v + c * kTcPad + ch * 8) = nv[j];
            }
        }
    };
    fetch(0);
    stash();
    const int nt = w >> 1;
    const int rA = (w & 1) * 16 + (lane >> 2), rB = rA + 8;
    const bool inA = rA < NQ, inB = rB < NQ;
    const int tA = inA ? rA / QH : 0, tB = inB ? rB / QH : 0, hA = inA ? rA % QH : 0, hB = inB ? rB % QH : 0;
    const long long pA = a.pos[tA], pB = a.pos[tB];
    const float* bA = a.bias + ((size_t) tA * a.H + g * QH + hA) * (a.ext + 1);
    const float* bB = a.bias + ((size_t) tB * a.H + g * QH + hB) * (a.ext + 1);
    const float scale = rsqrtf((float) D);
    // nothing yet: a largest logit that any real one passes, finite (no cell, no NaN)
    float mA = -1e30f, mB = mA, lA = 0.f, lB = 0.f;
    float o[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    // a cell's logit: q . k / sqrt(D) + the bias of its distance, where the row sees it
    const auto logit = [&](int col, float& sa, float& sb) {
        const long long slot = slot_of(col);
        const long long cp = a.c.ring ? last - ((last - slot) % cap + cap) % cap : first + slot;
        const long long dA = pA - cp, dB = pB - cp;
        const bool okA = inA && col < cnt && cp >= 0 && dA >= 0 && (a.win == 0 || dA < a.win);
        const bool okB = inB && col < cnt && cp >= 0 && dB >= 0 && (a.win == 0 || dB < a.win);
        sa = okA ? sa * scale + bA[dA < a.ext ? dA : a.ext] : -INFINITY;
        sb = okB ? sb * scale + bB[dB < a.ext ? dB : a.ext] : -INFINITY;
    };
    const int n_tiles = (max(cnt, 0) + kTcCells - 1) / kTcCells;
    for (int it = 0; it < n_tiles; ++it) {
        const int base = it * kTcCells;
        __syncthreads();   // the tile (and the queries) in shared memory
        if (it + 1 < n_tiles) fetch(base + kTcCells);
        lamina::kernels::fa32::step<kTcPad, D / 16, D / 32, 2, false>(sm.q, sm.k, sm.v, sm.p, sm.red, base, logit, mA,
                                                                      mB, lA, lB, o);
        __syncthreads();   // the tile's cells and probabilities are read
        if (it + 1 < n_tiles) stash();
    }
    // a row's m and sum by one of its lanes, its values by each lane's eight
    float* oA = a.part + (((size_t) tA * a.H + g * QH + hA) * a.n_chunks + cb) * (D + 2);
    float* oB = a.part + (((size_t) tB * a.H + g * QH + hB) * a.n_chunks + cb) * (D + 2);
    if (nt == 0 && tig == 0) {
        if (inA) *reinterpret_cast<float2*>(oA) = make_float2(mA, lA);
        if (inB) *reinterpret_cast<float2*>(oB) = make_float2(mB, lB);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = nt * 32 + j * 8 + 2 * tig;
        if (inA) *reinterpret_cast<float2*>(oA + 2 + d) = make_float2(o[j][0], o[j][1]);
        if (inB) *reinterpret_cast<float2*>(oB + 2 + d) = make_float2(o[j][2], o[j][3]);
    }
}

/// A chunk's attention where cells are on cards: this card's partial sums (with the zero sink) and the cards' joined,
/// divided by their sum and times sigmoid(gate): out [T][H * D].  A block a row and a query head; D threads.
struct TcMergeIn {
    const float* part;    // [T][H][D + 2]
    const float* extra;   // [n_extra][cap][H][D + 2]: the cards'
    const float* seg;     // [n_seg][T][H][D + 2]: this card's segments after the first
    const float* gate;    // [T][H * D]
    float* out;           // [T][H * D]
    int H, D, n_extra, cap, n_seg, T;
};
__global__ void __launch_bounds__(128) tc_merge_kernel(TcMergeIn a) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const float* p = a.part + ((size_t) t * a.H + h) * (a.D + 2);
    auto more = [&](int e) {   // the cards' sums, then the segments'
        return e < a.n_extra ? a.extra + (((size_t) e * a.cap + t) * a.H + h) * (a.D + 2)
                             : a.seg + (((size_t) (e - a.n_extra) * a.T + t) * a.H + h) * (a.D + 2);
    };
    float mx = p[0];
    for (int e = 0; e < a.n_extra + a.n_seg; ++e) {
        const float* pe = more(e);
        if (pe[1] != 0.f) mx = fmaxf(mx, pe[0]);
    }
    const float w0 = __expf(p[0] - mx);
    float sum = w0 * p[1], acc = w0 * p[2 + i];
    for (int e = 0; e < a.n_extra + a.n_seg; ++e) {
        const float* pe = more(e);
        if (pe[1] == 0.f) continue;
        const float w = __expf(pe[0] - mx);
        sum += w * pe[1];
        acc += w * pe[2 + i];
    }
    const size_t at = ((size_t) t * a.H + h) * a.D + i;
    a.out[at] = gated(acc / sum, a.gate[at]);
}

// ---------------------------------------------------------------------------------------------- BF16 in a chunk
/// n BF16 values as floats
__global__ void bf16_floats_kernel(const uint16_t* __restrict__ w, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((unsigned) w[i] << 16);
}
/// Rows gathered or scattered by index: dst[r] = src[idx[r]] (`scatter` 0) or dst[idx[r]] = src[r]; n values a row
__global__ void rows_index_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx,
                                  float* __restrict__ dst, int rows, int n, int scatter) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long) rows * n) return;
    const int r = (int) (i / n), c = (int) (i % n);
    if (scatter) dst[(size_t) idx[r] * n + c] = src[i];
    else dst[i] = src[(size_t) idx[r] * n + c];
}

/// With experts in RAM: the entries whose expert has no slot take the CPU's rows, which come packed in the entries'
/// order and without the down rows' scale (`scale` [experts], or null).  A block an entry.
__global__ void __launch_bounds__(kTB) cpu_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ ids,
                                                       const int32_t* __restrict__ slot_of,
                                                       const float* __restrict__ scale, float* __restrict__ rows,
                                                       int N) {
    const int e = blockIdx.x;
    if (slot_of[ids[e]] >= 0) return;
    __shared__ int at;
    if (threadIdx.x == 0) {
        int k = 0;   // the CPU's entries before it
        for (int i = 0; i < e; ++i) k += slot_of[ids[i]] < 0 ? 1 : 0;
        at = k;
    }
    __syncthreads();
    const float* s = src + (size_t) at * N;
    float* d = rows + (size_t) e * N;
    const float sc = scale != nullptr ? scale[ids[e]] : 1.0f;
    for (int i = threadIdx.x; i < N; i += kTB) d[i] = s[i] * sc;
}

// ---------------------------------------------------------------------------------------------- checks
/// The first non-finite value's index among n floats into *at (a device int64, -1 before), for LAMINA_INK_NAN
__global__ void nonfinite_kernel(const float* __restrict__ x, long long n, long long* __restrict__ at) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    if (!(fabsf(v) <= FLT_MAX)) atomicMin((unsigned long long*) at, (unsigned long long) i);
}

// ---------------------------------------------------------------------------------------------- the head
/// cap tanh(x / cap) over rows of V logits (cap 0: as they are); bad[row] = 1 where a row holds a non-finite one
/// (zeroed before the launch)
__global__ void softcap_kernel(float* __restrict__ lg, long long n, float cap, int V, int32_t* __restrict__ bad) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = cap > 0.f ? cap * tanhf(lg[i] / cap) : lg[i];
    if (cap > 0.f) lg[i] = v;
    if (!(fabsf(v) <= FLT_MAX)) bad[i / V] = 1;
}

}   // namespace ik
