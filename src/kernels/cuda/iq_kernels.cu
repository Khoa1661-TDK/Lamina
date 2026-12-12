// src/kernels/cuda/iq_kernels.cu - see include/lamina/kernels/iq_kernels.hpp.
//
// The dequantizers and the q8_1 quantizer are transcribed from llama.cpp (ggml/src/ggml-cuda/dequantize.cuh,
// quantize.cu at the commit in third_party/ggml/VERSION.txt; MIT license, third_party/ggml/LICENSE), the dot products
// in iq_dot.cuh.
#include "dequant8.cuh"
#include "fwht.cuh"
#include "iq_dot.cuh"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/expf_contract.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/per_device.cuh"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/q8_1_il16.hpp"
#include "q8_1_il.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

// The q8 blocks' sizes (ggml_type.hpp) are ggml-common.h's
static_assert(sizeof(block_q8_0) == lamina::kQ8_0Bytes && sizeof(block_q8_1) == lamina::kQ8_1Bytes &&
              sizeof(block_q8_K) == lamina::kQ8KBytes && QK8_0 == lamina::kQ8Values && QK8_1 == lamina::kQ8Values &&
              QK_K == lamina::kQ8KValues);

namespace lamina::kernels {
namespace {

/// silu(g) * u, with the clamp (swiglu_limit > 0: silu(min(g, L)) * clamp(u, -L, L)); without it the expression as the
/// kernels had it.  ggml-cuda's SiLU (this file compiles without fast math, for the exact kernels' IEEE arithmetic).
__device__ __forceinline__ float swiglu_l(float g, float u, float lim) {
    if (lim > 0.f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return silu_fast(g) * u;
}

/// A layout's activation of a gate and an up value (ExpertAct): SwiGLU, Inkling 2's (the gate capped at beta and up
/// at lbeta), or ggml's tanh GELU of the gate times up
__device__ __forceinline__ float expert_act(float g, float u, const NativeExpertLayout& L) {
    if (L.act == ExpertAct::inkling)
        return L.act_beta * tanhf(g / L.act_beta) / (1.0f + __expf(-g)) * (L.act_lbeta * tanhf(u / L.act_lbeta));
    if (L.act == ExpertAct::gelu) return gelu_tanh(g) * u;
    return swiglu_l(g, u, L.swiglu_limit);
}
/// A blob's two scales (its gate/up rows' products, its down rows'), or 1: `which` 0 or 1
__device__ __forceinline__ float blob_scale(unsigned long long blob, const NativeExpertLayout& L, int which) {
    return L.scale_off ? ((const float*) ((const uint8_t*) blob + L.scale_off))[which] : 1.0f;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cuda_failed("%s: %s", what, cudaGetErrorString(e));
    }
}

template <int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// mmvq_kernel for NC columns from their interleaved (position-major) copy, or one from its q8_1 blocks: a warp takes R
// rows, decodes each call's weights once and keeps row_dot's lane-strided sum per (row, column), so every value is
// bitwise mmvq_kernel's.
template <int NC, int R>
__global__ void __launch_bounds__(128) mmvq_il_iq3_s_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                            const void* __restrict__ xq, const float* __restrict__ xd,
                                                            float* __restrict__ y, int n_in, int n_out) {
    using F = Fmt<GgmlType::IQ3_S>;
    const int lane = threadIdx.x & 31;
    const auto x = q8_1_cols<NC, true>(xq, xd, n_in / 32);
    const int nb = n_in / F::qk;
    // a grid-stride loop, though the grid gives each warp one group: native_mmvq_il_kernel's form, which its
    // rows-a-warp table is measured on
    for (int grp = blockIdx.x * 4 + (threadIdx.x >> 5); grp * R < n_out; grp += gridDim.x * 4) {
        const int row0 = grp * R;
        float acc[R][NC];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[i][c] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                IQ3SCols wv;
                wv.load(w + (size_t) row * row_bytes, kbx, iqs);
                float o[NC];
                wv.apply<NC>(x, kbx * (F::qk / 32) + iqs / 2, o);
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[i][c] += o[c];
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = warp_sum(acc[i][c]);
                if (lane == 0 && row0 + i < n_out) y[(size_t) c * n_out + row0 + i] = s;
            }
    }
}

// ---------------------------------------------------------------- grouped native experts
// Two kernels a call.  The first computes a group's gate and up rows for one chunk of 32 rows of n_ff - one q8_1 block
// of h - SwiGLU and that block for each entry; the second the down rows.  A warp takes several rows at once, one
// lane-strided accumulator each, so every value's sums and their order are `row_dot`'s.
constexpr int GUS_ROWS = 2, GUS_WARPS = 16;   // gate and up rows per warp; 16 warps x 2 rows = one q8_1 block
constexpr int GUS_BATCH = 8;                  // entries whose block of h is staged at once
constexpr int DOWN_ROWS = 4, DOWN_WARPS = 8;

// The K-quants' gate/up rows need more registers than the i-quants': with one block per SM they do not spill (Q4_K,
// Q5_K 15-17% faster at 2-4 tokens), while the i-quants run best at the occupancy the compiler picks (0: no bound).
template <int T> constexpr int gus_min_blocks() {
    return T == GgmlType::Q4_K || T == GgmlType::Q5_K || T == GgmlType::Q6_K ? 1 : 0;
}

template <int TG>
__global__ void __launch_bounds__(GUS_WARPS * 32, gus_min_blocks<TG>())
native_gus_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                  const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
    using F = Fmt<TG>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float sh[GUS_BATCH][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) (32 * c + GUS_ROWS * warp) * L.gu_row;
    __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const float sc = blob_scale(grp_ptr[g], L, 0);
    for (int b0 = e0; b0 < e1; b0 += GUS_BATCH) {
        const int b1 = min(e1, b0 + GUS_BATCH);
        for (int e = b0; e < b1; ++e) {
            const block_q8_1* x = xq + (size_t) ent_tok[e] * xb;
            float sg[GUS_ROWS], su[GUS_ROWS];
#pragma unroll
            for (int i = 0; i < GUS_ROWS; ++i) sg[i] = su[i] = 0.0f;
            for (int k = lane; k < nb * F::ipb; k += 32) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                const block_q8_1* xk = x + kbx * (F::qk / 32);
#pragma unroll
                for (int i = 0; i < GUS_ROWS; ++i) {
                    sg[i] += F::dot(wg + (size_t) i * L.gu_row, xk, kbx, iqs);
                    su[i] += F::dot(wu + (size_t) i * L.gu_row, xk, kbx, iqs);
                }
            }
#pragma unroll
            for (int i = 0; i < GUS_ROWS; ++i) {
                const float gv = warp_sum(sg[i]) * sc, uv = warp_sum(su[i]) * sc;
                if (lane == 0) sh[e - b0][GUS_ROWS * warp + i] = expert_act(gv, uv, L);
            }
        }
        __syncthreads();
        for (int e = b0 + warp; e < b1; e += GUS_WARPS)   // an entry's block of h, as quantize_q8_1_kernel
            q8_1_warp_block(sh[e - b0][lane], [&] { return hq + (size_t) e * hb + c; }, lane, lane == 0);
        __syncthreads();
    }
}

template <int TD>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
native_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                   const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    using F = Fmt<TD>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * DOWN_WARPS + warp) * DOWN_ROWS;
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r0 * L.d_row;
    __builtin_assume(__isGlobal(wr));
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const float sc = blob_scale(grp_ptr[g], L, 1);
    for (int e = e0; e < e1; ++e) {
        const block_q8_1* x = hq + (size_t) e * hb;
        float sd[DOWN_ROWS];
#pragma unroll
        for (int i = 0; i < DOWN_ROWS; ++i) sd[i] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const block_q8_1* xk = x + kbx * (F::qk / 32);
#pragma unroll
            for (int i = 0; i < DOWN_ROWS; ++i) sd[i] += F::dot(wr + (size_t) i * L.d_row, xk, kbx, iqs);
        }
        float v[DOWN_ROWS];
#pragma unroll
        for (int i = 0; i < DOWN_ROWS; ++i) v[i] = warp_sum(sd[i]) * sc;
        if (lane == 0) {
            float* o = out + (size_t) ent_dst[e] * L.n_embd + r0;
            if constexpr (DOWN_ROWS == 4) *(float4*) o = make_float4(v[0], v[1], v[2], v[3]);
            else if constexpr (DOWN_ROWS == 2) *(float2*) o = make_float2(v[0], v[1]);
            else
#pragma unroll
                for (int i = 0; i < DOWN_ROWS; ++i) o[i] = v[i];
        }
    }
}

// ---------------------------------------------------------------- the same, decoded once
// The two kernels above for the formats with a Split (iq_dot.cuh) and rows of NS calls: a row takes G lanes instead of
// the warp, with the same values bitwise.  Lane t of a G-lane group stands for the warp's lanes t + G j: it sums each
// one's calls t + G j, t + G j + 32, ... in row_dot's order and folds those sums in warp_sum's order (its xor 16 .. G
// steps in registers, the rest by shuffles within the group).  A call's weights are decoded once for NE entries x[c],
// and an entry's activation block is fetched once for the R rows w[r]; `lut` is the format's codebook.
template <int TY, int G, int NS, int R, int NE>
__device__ __forceinline__ void rows_sub(const uint8_t* const (&w)[R], const block_q8_1* const (&x)[NE], int t,
                                         const void* lut, float (&out)[R][NE]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    constexpr int J = 32 / G;
    float acc[J][R][NE];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NE; ++c) acc[j][r][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int k0 = G * j; k0 < NS; k0 += 32) {
            const int k = k0 + t;
            if (NS % G != 0 && k >= NS) continue;
            // k0 a multiple of the block's calls: the thread's lane alone picks the slice, its block a constant away
            // (not for IQ3_S: see native_gus_sub_kernel)
            constexpr bool aligned = G % F::ipb == 0 && 32 % F::ipb == 0 && TY != GgmlType::IQ3_S;
            const int kbx = aligned ? k0 / F::ipb + t / F::ipb : k / F::ipb;
            const int iqs = F::step * ((aligned ? t : k) % F::ipb);
            typename S::W wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = S::load(w[r], kbx, iqs, lut);
#pragma unroll
            for (int c = 0; c < NE; ++c) {
                const typename S::A a = S::fetch(x[c] + kbx * (F::qk / 32), iqs);
#pragma unroll
                for (int r = 0; r < R; ++r) acc[j][r][c] += S::apply(wv[r], a);
            }
        }
#pragma unroll
    for (int h = J / 2; h >= 1; h /= 2)
#pragma unroll
        for (int j = 0; j < h; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NE; ++c) acc[j][r][c] = __fadd_rn(acc[j][r][c], acc[j + h][r][c]);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NE; ++c) {
            float v = acc[0][r][c];
#pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            out[r][c] = v;
        }
}

// The gate and up rows of h's column `col` for the NE entries from `tok` on, SwiGLU into sh[c][col]; a row's NS
// calls a q8_1 block each (n_embd / 32 of them)
template <int TG, int NS, int NE>
__device__ __forceinline__ void gus_sub_pass(const uint8_t* wg, const uint8_t* wu, const block_q8_1* __restrict__ xq,
                                             const int32_t* __restrict__ tok, int t, const void* lut, float (*sh)[32],
                                             int col, float lim) {
    const uint8_t* const w[2] = {wg, wu};
    const block_q8_1* x[NE];
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = xq + (size_t) tok[c] * NS;
    float v[2][NE];
    rows_sub<TG, 16, NS, 2, NE>(w, x, t, lut, v);
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c) sh[c][col] = swiglu_l(v[0][c], v[1][c], lim);
}

// native_gus_kernel for gate/up rows of NS calls (n_embd 2560: 80, 2048: 64): a half-warp takes a column of h (its gate
// and up rows), two entries a pass at MINB blocks an SM, the codebook copied to shared memory (its scattered lookups
// 5-15% faster there).  Two blocks (64 registers at 80 calls; four entries took 128, one block an SM, 2-17% slower at
// 1-2 tokens), but IQ3_S at 80 calls on an RTX 50 at one: its two-block code keeps a 104-byte frame in the entry loop,
// 7-8% slower there.  The other framed instances (the 3090's IQ2_XXS at 80 calls and IQ3_S at 64, the RTX 50's IQ2_S
// at 80, 8 bytes) keep two: one block an SM is later at a token (IQ3_S 2.8%, IQ2_XXS 4-12% at 1-4 tokens), sooner at
// 2-8 for IQ3_S (2-16%) and at 8 for IQ2_XXS (12.5%); the other instances 2-19% later at one.
template <int TG, int NS, int MINB = 2>
__global__ void __launch_bounds__(GUS_WARPS * 32, MINB)
native_gus_sub_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                      const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
    using S = Split<TG>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float sh[GUS_BATCH][32];
    __shared__ __align__(16) uint32_t s_grid[S::grid_bytes > 0 ? S::grid_bytes / 4 : 1];
    const void* lut = nullptr;
    if constexpr (S::grid_bytes > 0) {
        for (int i = threadIdx.x; i < S::grid_bytes / 4; i += blockDim.x) s_grid[i] = ((const uint32_t*) S::grid())[i];
        lut = s_grid;
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const int col = GUS_ROWS * warp + (lane >> 4), t = lane & 15;
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) (32 * c + col) * L.gu_row;
    // global loads save registers and 2-9% on the tiers' GPUs, but IQ3_S's two-block kernel then spills 368 bytes on
    // sm_120 and runs 4-19% slower, and its one-block kernel, with no spill, 3% (an RTX 5070 Ti's launch 13.5 us
    // against 13.1)
    if constexpr (TG != GgmlType::IQ3_S) __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    const int hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int b0 = e0; b0 < e1; b0 += GUS_BATCH) {
        const int b1 = min(e1, b0 + GUS_BATCH);
        for (int e = b0; e < b1; e += 2) {
            if (b1 - e == 1)
                gus_sub_pass<TG, NS, 1>(wg, wu, xq, ent_tok + e, t, lut, sh + (e - b0), col, L.swiglu_limit);
            else gus_sub_pass<TG, NS, 2>(wg, wu, xq, ent_tok + e, t, lut, sh + (e - b0), col, L.swiglu_limit);
        }
        __syncthreads();
        for (int e = b0 + warp; e < b1; e += GUS_WARPS)   // as native_gus_kernel
            q8_1_warp_block(sh[e - b0][lane], [&] { return hq + (size_t) e * hb + c; }, lane, lane == 0);
        __syncthreads();
    }
}

// The down row r for the NE entries from `e` on
template <int TD, int G, int NS, int NE>
__device__ __forceinline__ void down_pass(const uint8_t* wr, const block_q8_1* __restrict__ hq, int hb, int e, int t,
                                          const int32_t* __restrict__ ent_dst, int64_t n_embd, int r, const void* lut,
                                          float* __restrict__ out) {
    const uint8_t* const w[1] = {wr};
    const block_q8_1* x[NE];
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = hq + (size_t) (e + c) * hb;
    float v[1][NE];
    rows_sub<TD, G, NS, 1, NE>(w, x, t, lut, v);
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c) out[(size_t) ent_dst[e + c] * n_embd + r] = v[0][c];
}

// native_down_kernel for down rows of NS calls (n_ff 640, 512): G lanes a row, DOWN_WARPS * 32 / G rows a block, up to
// four entries a pass (two or one: 1-11% slower)
template <int TD, int G, int NS>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
native_down_sub_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                       const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    using S = Split<TD>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ __align__(16) uint32_t s_grid[S::grid_bytes > 0 ? S::grid_bytes / 4 : 1];
    const void* lut = nullptr;
    if constexpr (S::grid_bytes > 0) {   // the codebook in shared memory, as native_gus_sub_kernel
        for (int i = threadIdx.x; i < S::grid_bytes / 4; i += blockDim.x) s_grid[i] = ((const uint32_t*) S::grid())[i];
        lut = s_grid;
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, t = lane & (G - 1);
    const int r = (blockIdx.x * DOWN_WARPS + (threadIdx.x >> 5)) * (32 / G) + lane / G;
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    __builtin_assume(__isGlobal(wr));
    const int hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += 4) {
        switch (min(4, e1 - e)) {
            case 1: down_pass<TD, G, NS, 1>(wr, hq, hb, e, t, ent_dst, L.n_embd, r, lut, out); break;
            case 2: down_pass<TD, G, NS, 2>(wr, hq, hb, e, t, ent_dst, L.n_embd, r, lut, out); break;
            case 3: down_pass<TD, G, NS, 3>(wr, hq, hb, e, t, ent_dst, L.n_embd, r, lut, out); break;
            default: down_pass<TD, G, NS, 4>(wr, hq, hb, e, t, ent_dst, L.n_embd, r, lut, out); break;
        }
    }
}

// ---------------------------------------------------------------- NVFP4 experts, interleaved activations
// native_gus_kernel<40> and native_down_kernel<40> with the weights decoded once (Split<40>) against activations whose
// q8_1 blocks are interleaved (NativeExpertLayout::x_il), the values bitwise theirs: G lanes take a column of h (its
// gate and up rows of NS calls), a block of G warps one q8_1 block of it, which it writes interleaved for the down
// rows; P entries a pass.  At Inkling 2 Mini's shape (72 and 36 calls) 8 lanes a column and 4 a down row: a token's
// 8 experts in 54 us where the kernels above take 63, a window's 49 experts in 350 against 430 (RTX 3090; with the
// loads alone the layout takes 53; 16 lanes a column or 8 a row within 2% of it).  P is 4 on the cards before the
// RTX 50s - an expert routed by three or four of a window's rows is read once: the window's 49 experts in 338 us, a
// token's 8 as before - and 2 on an RTX 50, where four entries a pass left the window's time as it was (272 us) and
// took a token's 8 experts 2% longer (49.0 us against 48.0): il_pass().
template <int G, int NS, int NE>
__device__ __forceinline__ void gus_il_pass(const uint8_t* wg, const uint8_t* wu, const block_q8_1* __restrict__ xq,
                                            const int32_t* __restrict__ tok, int t, float (*sh)[32], int col, float sc,
                                            const NativeExpertLayout& L) {
    const uint8_t* const w[2] = {wg, wu};
    const block_q8_1* x[NE];
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = xq + (size_t) tok[c] * NS;
    float v[2][NE];
    rows_sub<GgmlType::NVFP4, G, NS, 2, NE>(w, x, t, nullptr, v);
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c) sh[c][col] = expert_act(v[0][c] * sc, v[1][c] * sc, L);
}

template <int G, int NS, int P>
__global__ void __launch_bounds__(G * 32)
native_gus_il_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                     const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                     const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float sh[GUS_BATCH][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const int col = (32 / G) * warp + lane / G, t = lane & (G - 1);
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) (32 * c + col) * L.gu_row;
    __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    const int hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const float sc = blob_scale(grp_ptr[g], L, 0);
    for (int b0 = e0; b0 < e1; b0 += GUS_BATCH) {
        const int b1 = min(e1, b0 + GUS_BATCH);
        if constexpr (P == 4) {
            for (int e = b0; e < b1;) {
                const int n = b1 - e;
                if (n >= 4) gus_il_pass<G, NS, 4>(wg, wu, xq, ent_tok + e, t, sh + (e - b0), col, sc, L);
                else if (n == 3) gus_il_pass<G, NS, 3>(wg, wu, xq, ent_tok + e, t, sh + (e - b0), col, sc, L);
                else if (n == 2) gus_il_pass<G, NS, 2>(wg, wu, xq, ent_tok + e, t, sh + (e - b0), col, sc, L);
                else gus_il_pass<G, NS, 1>(wg, wu, xq, ent_tok + e, t, sh + (e - b0), col, sc, L);
                e += n >= 4 ? 4 : n;
            }
        } else {
            for (int e = b0; e < b1; e += 2) {
                if (b1 - e == 1) gus_il_pass<G, NS, 1>(wg, wu, xq, ent_tok + e, t, sh + (e - b0), col, sc, L);
                else gus_il_pass<G, NS, 2>(wg, wu, xq, ent_tok + e, t, sh + (e - b0), col, sc, L);
            }
        }
        __syncthreads();
        for (int e = b0 + warp; e < b1; e += G)   // an entry's block of h, as native_gus_kernel, interleaved
            q8_1_warp_block(sh[e - b0][lane], [&] { return hq + (size_t) e * hb + c; }, q8_1_il16(lane), lane == 0);
        __syncthreads();
    }
}

template <int G, int NS, int NE>
__device__ __forceinline__ void down_il_pass(const uint8_t* wr, const block_q8_1* __restrict__ hq, int e, int t,
                                             const int32_t* __restrict__ ent_dst, int64_t n_embd, int r, float sc,
                                             float* __restrict__ out) {
    const uint8_t* const w[1] = {wr};
    const block_q8_1* x[NE];
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = hq + (size_t) (e + c) * NS;
    float v[1][NE];
    rows_sub<GgmlType::NVFP4, G, NS, 1, NE>(w, x, t, nullptr, v);
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c) out[(size_t) ent_dst[e + c] * n_embd + r] = v[0][c] * sc;
}

template <int G, int NS, int P>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
native_down_il_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                      const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int lane = threadIdx.x & 31, t = lane & (G - 1);
    const int r = (blockIdx.x * DOWN_WARPS + (threadIdx.x >> 5)) * (32 / G) + lane / G;
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    __builtin_assume(__isGlobal(wr));
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const float sc = blob_scale(grp_ptr[g], L, 1);
    if constexpr (P == 4) {
        for (int e = e0; e < e1;) {
            const int n = e1 - e;
            if (n >= 4) down_il_pass<G, NS, 4>(wr, hq, e, t, ent_dst, L.n_embd, r, sc, out);
            else if (n == 3) down_il_pass<G, NS, 3>(wr, hq, e, t, ent_dst, L.n_embd, r, sc, out);
            else if (n == 2) down_il_pass<G, NS, 2>(wr, hq, e, t, ent_dst, L.n_embd, r, sc, out);
            else down_il_pass<G, NS, 1>(wr, hq, e, t, ent_dst, L.n_embd, r, sc, out);
            e += n >= 4 ? 4 : n;
        }
    } else {
        for (int e = e0; e < e1; e += 2) {
            if (e1 - e == 1) down_il_pass<G, NS, 1>(wr, hq, e, t, ent_dst, L.n_embd, r, sc, out);
            else down_il_pass<G, NS, 2>(wr, hq, e, t, ent_dst, L.n_embd, r, sc, out);
        }
    }
}
constexpr int IL_GU_G = 8, IL_GU_NS = 72, IL_DOWN_G = 4, IL_DOWN_NS = 36;
/// an RTX 50 or later (its own instances above)
bool rtx50() { return device_cc("native_expert_grouped") >= kCcRtx50; }
/// The entries a pass of the interleaved kernels on the current card: 4, and 2 on an RTX 50 (see above)
int il_pass() { return rtx50() ? 2 : 4; }

// The decoded-once kernels' widths: Flash-Next's (n_embd 2560, n_ff 640) for every layout, Qwen4-35B-A3B's (2048, 512)
// where the layout asks for them (NativeExpertLayout::shape_rows)
constexpr lamina::core::ModelGeometry kSubWide = lamina::core::kCompiledShapes[lamina::core::kShapeFlashNext];
constexpr lamina::core::ModelGeometry kSubNarrow = lamina::core::kCompiledShapes[lamina::core::kShapeQwen4A3B];
static_assert(kSubWide.n_embd == 80 * 32 && kSubWide.n_ff == 640 && kSubNarrow.n_embd == 64 * 32 &&
                  kSubNarrow.n_ff == 512,
              "the decoded-once kernels' instances");

// ---------------------------------------------------------------- Hadamard-folded experts (hadamard.hpp)
// h is rotated over 128 of its n_ff values at a time, more than a block of the kernels above holds, so a layer takes
// three kernels: the gate and up rows of 160 calls (n_embd 2560), h's floats by column; h rotated and quantized, an
// entry's 128 values a warp; the down rows (native_down_sub_kernel).  At Flash-Next's widths alone, in its trellis
// formats' calls of 16 weights; a token's q8_1 row is n_embd / 32 blocks, a down row G lanes.
constexpr int kHadCallValues = Fmt<GgmlType::TQP5>::qk / Fmt<GgmlType::TQP5>::ipb;
constexpr int kHadXBlocks = (int) kSubWide.n_embd / 32, kHadGuCalls = (int) kSubWide.n_embd / kHadCallValues,
              kHadDownCalls = (int) kSubWide.n_ff / kHadCallValues, kHadDownG = 8;

// The gate and up rows of h's column `col` for the NE entries from `e` on, SwiGLU into their rows of h
template <int TG, int NE>
__device__ __forceinline__ void gu_h_pass(const uint8_t* wg, const uint8_t* wu, const block_q8_1* __restrict__ xq,
                                          const int32_t* __restrict__ tok, int t, const void* lut, float* h, int n_ff,
                                          float lim) {
    const uint8_t* const w[2] = {wg, wu};
    const block_q8_1* x[NE];
#pragma unroll
    for (int c = 0; c < NE; ++c) x[c] = xq + (size_t) tok[c] * kHadXBlocks;
    float v[2][NE];
    rows_sub<TG, 16, kHadGuCalls, 2, NE>(w, x, t, lut, v);
    if (t == 0)
#pragma unroll
        for (int c = 0; c < NE; ++c) h[(size_t) c * n_ff] = swiglu_l(v[0][c], v[1][c], lim);
}

template <int TG>
__global__ void __launch_bounds__(GUS_WARPS * 32, 2)
native_gu_h_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                   const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ hf) {
    using S = Split<TG>;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ __align__(16) uint32_t s_grid[S::grid_bytes / 4];
    for (int i = threadIdx.x; i < S::grid_bytes / 4; i += blockDim.x) s_grid[i] = ((const uint32_t*) S::grid())[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const int col = 32 * c + GUS_ROWS * warp + (lane >> 4), t = lane & 15;
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) col * L.gu_row;
    __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    constexpr int n_ff = (int) kSubWide.n_ff;   // native_expert_grouped takes no other
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += 2) {
        float* h = hf + (size_t) e * n_ff + col;
        if (e1 - e == 1) gu_h_pass<TG, 1>(wg, wu, xq, ent_tok + e, t, s_grid, h, n_ff, L.swiglu_limit);
        else gu_h_pass<TG, 2>(wg, wu, xq, ent_tok + e, t, s_grid, h, n_ff, L.swiglu_limit);
    }
}

// The plan's entries' h: 128 values a warp, signs and rotation in registers, each register a q8_1 block
constexpr int kHadRows = 8;   // the Hadamard rotations' blocks of 128 a block, a warp each
__global__ void __launch_bounds__(kHadRows * 32) h_rotate_q8_1_kernel(const float* __restrict__ hf,
                                                                      block_q8_1* __restrict__ hq,
                                                                      const float* __restrict__ signs, float scale,
                                                                      const int32_t* __restrict__ grp_start,
                                                                      const int32_t* __restrict__ n_groups, int n_ff) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, parts = n_ff / cpu::kHadamardBlock;
    const int i = blockIdx.x * kHadRows + warp, e = grp_start[0] + i / parts, b = i % parts;
    if (e >= grp_start[*n_groups]) return;
    const float* h = hf + (size_t) e * n_ff + b * cpu::kHadamardBlock;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = j * 32 + lane;
        v[j] = signs != nullptr ? h[at] * signs[b * cpu::kHadamardBlock + at] : h[at];
    }
    fwht128_warp(v, lane, scale);
    block_q8_1* y = hq + (size_t) e * (n_ff / 32) + b * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) q8_1_warp_block(v[j], [&] { return &y[j]; }, lane, lane == 0);
}

// hadamard_rows: a warp a row's 128 values
template <typename T> __device__ __forceinline__ float had_ld(const T* p) { return *p; }
template <> __device__ __forceinline__ float had_ld<__half>(const __half* p) { return __half2float(*p); }
template <typename T> __device__ __forceinline__ void had_st(T* p, float v) { *p = v; }
template <> __device__ __forceinline__ void had_st<__half>(__half* p, float v) { *p = __float2half(v); }
template <typename T>
__global__ void __launch_bounds__(kHadRows * 32) hadamard_rows_kernel(const T* x, T* y, const float* __restrict__ signs,
                                                                      float scale, int64_t rows, int64_t width) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * kHadRows + warp, parts = width / cpu::kHadamardBlock, row = i / parts;
    if (row >= rows) return;
    const int b = (int) (i % parts);
    const int64_t r0 = row * width + b * cpu::kHadamardBlock;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = j * 32 + lane;
        v[j] = signs != nullptr ? had_ld<T>(x + r0 + at) * signs[b * cpu::kHadamardBlock + at] : had_ld<T>(x + r0 + at);
    }
    fwht128_warp(v, lane, scale);
#pragma unroll
    for (int j = 0; j < 4; ++j) had_st<T>(y + r0 + j * 32 + lane, v[j]);
}

// The decoded-once kernels' formats: gate/up rows of 80 calls at n_embd 2560 (64 at 2048); down rows (n_ff 640) of
// IQ4_NL (40 calls, 8 lanes a row; 4 or 16: 3-6% slower) and Q2_0 (20 calls, 4 lanes; 8 or 16: up to 14% slower at 8
// tokens), at n_ff 512 32 and 16 calls on as many lanes
// clang-format off
#define LAMINA_GU_SUB_FMTS(X)                                                                                          \
    X(GgmlType::IQ2_XXS) X(GgmlType::IQ2_XS) X(GgmlType::IQ3_XXS) X(GgmlType::IQ3_S) X(GgmlType::IQ2_S)                \
    X(GgmlType::IQ4_XS) X(GgmlType::Q2_0)
// clang-format on
/// a layout's gate/up rows' calls for native_gus_sub_kernel (80 or 64), or 0: the generic kernel
int gu_sub_ns(const NativeExpertLayout& L) {
    if (L.act != ExpertAct::swiglu || L.scale_off != 0) return 0;
    switch (L.gu_type) {
        // clang-format off
#define LAMINA_GU_SUB(T) case T:
        LAMINA_GU_SUB_FMTS(LAMINA_GU_SUB)
#undef LAMINA_GU_SUB
            return L.n_embd == kSubWide.n_embd || (L.shape_rows && L.n_embd == kSubNarrow.n_embd) ? (int) (L.n_embd / 32)
                                                                                                   : 0;
        default: return 0;
    }
    // clang-format on
}
bool il_fits(const NativeExpertLayout& L) {
    return L.gu_type == GgmlType::NVFP4 && L.d_type == GgmlType::NVFP4 && L.gu_act == GgmlType::Q8_1 &&
           L.d_act == GgmlType::Q8_1 && L.had_block == 0 && L.n_embd == IL_GU_NS * 32 && L.n_ff == IL_DOWN_NS * 32;
}
constexpr int DOWN_G_IQ4_NL = 8, DOWN_G_Q2_0 = 4;
int down_sub_g(const NativeExpertLayout& L) {
    const bool ff = L.n_ff == kSubWide.n_ff || (L.shape_rows && L.n_ff == kSubNarrow.n_ff);
    const int G = !ff || L.scale_off != 0        ? 0
                  : L.d_type == GgmlType::IQ4_NL ? DOWN_G_IQ4_NL
                  : L.d_type == GgmlType::Q2_0   ? DOWN_G_Q2_0
                                                 : 0;
    return G > 0 && L.n_embd % (DOWN_WARPS * 32 / G) == 0 ? G : 0;
}

__global__ void rows_out_kernel(const float4* __restrict__ src, const int32_t* __restrict__ n_groups,
                                const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                long long n4, float4* const* out, uint32_t* const* flag, const int32_t* ring,
                                unsigned* counter) {
    const int e0 = grp_start[0];
    const long long total = (long long) (grp_start[*n_groups] - e0) * n4, step = (long long) gridDim.x * blockDim.x;
    float4* o = *out;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        const long long at = (long long) ent_dst[e0 + i / n4] * n4 + i % n4;
        o[at] = src[at];
    }
    uint32_t* f = *flag;
    if (f == nullptr) return;
    __shared__ bool last;
    __threadfence_system();   // this thread's rows before the block counts as done
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        *counter = 0u;   // for the next launch
        *(volatile uint32_t*) f = (uint32_t) *ring;
    }
}

// Activation-contract-aware native expert kernels: --expert-math exact.  The kernels above are --expert-math fast
// (llama.cpp's q8_1 contract, every format).  NativeFmt's Q4_K/Q5_K gate/up layers use Q8_K rows, while Q8_0 down
// layers use Q8_0 hidden rows; these kernels keep those formats all the way through the grouped hit path.
__device__ __forceinline__ int native_q8_0_contract_code(float xi, float amax) {
    const float inv = amax == 0.0f ? 0.0f : __fdiv_rn(127.0f, amax);
    const float z = amax == 0.0f ? 0.0f : __fmul_rn(xi, inv);
    const int q = amax == 0.0f ? 0 : __float2int_rn(z);
    return max(-127, min(127, q));
}

template <int TG>
__global__ void __launch_bounds__(GUS_WARPS * 32)
native_gus_contract_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                           const void* __restrict__ xq, int64_t x_stride, NativeExpertLayout L, void* __restrict__ hq) {
    using F = Fmt<TG>;
    static_assert(TG == GgmlType::Q4_K || TG == GgmlType::Q5_K, "native Q8_K GU is only defined for K-quants");
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ float sh[GUS_BATCH][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = blockIdx.x;
    const uint8_t* wg = (const uint8_t*) grp_ptr[g] + (size_t) (32 * c + GUS_ROWS * warp) * L.gu_row;
    __builtin_assume(__isGlobal(wg));
    const uint8_t* wu = wg + L.up_off;
    const int nb = (int) (L.n_embd / F::qk), hb = (int) (L.n_ff / 32);
    const size_t block_stride = L.gu_row / (size_t) nb;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int b0 = e0; b0 < e1; b0 += GUS_BATCH) {
        const int b1 = min(e1, b0 + GUS_BATCH);
        for (int e = b0; e < b1; ++e) {
            const block_q8_K* x = (const block_q8_K*) ((const uint8_t*) xq + (size_t) ent_tok[e] * (size_t) x_stride);
            // The warp's four dots at once, one per eight-lane group: group q takes row q >> 1 of the gate (q even)
            // or the up (q odd) matrix, each in the CPU's own order (row_dot_k_q8_k_cpu_avx2), so the values are
            // bitwise those of the four dots in turn.
            static_assert(GUS_ROWS == 2, "four eight-lane groups: the gate and up dots of two rows");
            const int q = lane >> 3;
            const float dv = row_dot_k_q8_k_cpu_avx2<TG == GgmlType::Q5_K>(
                (q & 1 ? wu : wg) + (size_t) (q >> 1) * L.gu_row, block_stride, x, nb, lane, L.q5k_fma);
            float sg[GUS_ROWS], su[GUS_ROWS];
            sg[0] = __shfl_sync(0xffffffffu, dv, 0);
            su[0] = __shfl_sync(0xffffffffu, dv, 8);
            sg[1] = __shfl_sync(0xffffffffu, dv, 16);
            su[1] = __shfl_sync(0xffffffffu, dv, 24);
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < GUS_ROWS; ++i) {
                    const float lim = L.swiglu_limit;
                    const float gd = lim > 0.f ? fminf(sg[i], lim) : sg[i];
                    const float ud = lim > 0.f ? fminf(fmaxf(su[i], -lim), lim) : su[i];
                    const float ee = expf_contract(-gd);
                    const float den = __fadd_rn(1.0f, ee);
                    const float sil = __fdiv_rn(gd, den);
                    sh[e - b0][GUS_ROWS * warp + i] = __fmul_rn(sil, ud);
                }
            }
        }
        __syncthreads();
        for (int e = b0 + warp; e < b1; e += GUS_WARPS) {
            const float xi = sh[e - b0][lane];
            float amax = fabsf(xi);
            amax = warp_max(amax);
            if (L.d_act == GgmlType::Q8_0) {
                uint8_t* y = (uint8_t*) hq + (size_t) e * (size_t) hb * kQ8_0Bytes + (size_t) c * kQ8_0Bytes;
                const float d32 = amax / 127.0f;
                if (lane == 0) {
                    const uint16_t bits = f16_from_f32(d32);
                    y[0] = (uint8_t) bits;
                    y[1] = (uint8_t) (bits >> 8);
                }
                const int q = native_q8_0_contract_code(xi, amax);
                y[2 + lane] = (uint8_t) (int8_t) q;
            } else {
                uint8_t* y = (uint8_t*) hq + (size_t) e * (size_t) hb * kQ8_1Bytes + (size_t) c * kQ8_1Bytes;
                const float d32 = __fdiv_rn(amax, 127.0f);
                // ggml's AVX2 quantize_row_q8_1 computes the reciprocal once,
                // multiplies by 127/max, and converts with _MM_ROUND_NEAREST
                // (ties-to-even).  Division plus roundf is a different contract
                // at half-integer thresholds and changes the hidden bytes.
                const float id = amax == 0.0f ? 0.0f : __fdiv_rn(127.0f, amax);
                const float z = amax == 0.0f ? 0.0f : __fmul_rn(xi, id);
                const int q = amax == 0.0f ? 0 : __float2int_rn(z);
                int sumq = q;
                sumq = warp_sum(sumq);
                if (lane == 0)
                    *reinterpret_cast<half2*>(y) =
                        __halves2half2(__float2half(d32), __float2half(__fmul_rn((float) sumq, d32)));
                y[4 + lane] = (uint8_t) (int8_t) q;
            }
        }
        __syncthreads();
    }
}

// native_exact_dot_rows: one row per eight-lane group, as the exact kernels take them
__global__ void exact_dot_rows_kernel(int type, const uint8_t* __restrict__ rows, size_t row_bytes, int n_rows,
                                      const void* __restrict__ x, int nb, bool fma_mins, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int r = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4 + (lane >> 3);
    const uint8_t* row = rows + (size_t) min(r, n_rows - 1) * row_bytes;   // every lane takes part in the shuffles
    const size_t bs = row_bytes / (size_t) nb;
    float v = 0.0f;
    if (type == GgmlType::Q4_K) v = row_dot_k_q8_k_cpu_avx2<false>(row, bs, (const block_q8_K*) x, nb, lane, fma_mins);
    else if (type == GgmlType::Q5_K)
        v = row_dot_k_q8_k_cpu_avx2<true>(row, bs, (const block_q8_K*) x, nb, lane, fma_mins);
    else if (type == GgmlType::Q8_0) v = row_dot_q8_0_q8_0(row, bs, (const block_q8_0*) x, nb, lane);
    else if (type == GgmlType::Q5_1) v = row_dot_q5_1_q8_1_cpu_avx2(row, (const block_q8_1*) x, nb, lane);
    if ((lane & 7) == 0 && r < n_rows) out[r] = v;
}

__global__ void native_q8_0_contract_probe_kernel(const float* x, uint8_t* y, int nblocks) {
    const int b = blockIdx.x;
    if (b >= nblocks || threadIdx.x != 0) return;
    const float* xb = x + (size_t) b * 32;
    uint8_t* out = y + (size_t) b * kQ8_0Bytes;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
    const float d32 = amax / 127.0f;
    const uint16_t bits = f16_from_f32(d32);
    out[0] = (uint8_t) bits;
    out[1] = (uint8_t) (bits >> 8);
    for (int i = 0; i < 32; ++i) out[2 + i] = (uint8_t) (int8_t) native_q8_0_contract_code(xb[i], amax);
}

template <int TD>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
native_down_contract_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                            const void* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * DOWN_WARPS + warp) * DOWN_ROWS;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nb = (int) (L.n_ff / 32);   // the hidden's blocks of 32: Q8_0 for a Q8_0 down, q8_1 for Q5_1's
    const size_t block_stride = L.d_row / (size_t) nb;
    // The CPU-order dots, the warp's four rows at once: eight-lane group q takes row r0 + q, so each row's value is
    // bitwise the one-row-per-warp result (see row_dot_q5_1_q8_1_cpu_avx2).
    static_assert(DOWN_ROWS == 4, "four eight-lane groups: one row each");
    static_assert(TD == GgmlType::Q8_0 || TD == GgmlType::Q5_1, "the contract downs: Q8_0 and Q5_1");
    for (int e = e0; e < e1; ++e) {
        const uint8_t* wrow = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) (r0 + (lane >> 3)) * L.d_row;
        float vq;
        if constexpr (TD == GgmlType::Q8_0) {
            const block_q8_0* x = (const block_q8_0*) ((const uint8_t*) hq + (size_t) e * nb * kQ8_0Bytes);
            vq = row_dot_q8_0_q8_0(wrow, block_stride, x, nb, lane);
        } else {
            const block_q8_1* x = (const block_q8_1*) ((const uint8_t*) hq + (size_t) e * nb * kQ8_1Bytes);
            vq = row_dot_q5_1_q8_1_cpu_avx2(wrow, x, nb, lane);
        }
        float v[DOWN_ROWS];
#pragma unroll
        for (int i = 0; i < DOWN_ROWS; ++i) v[i] = __shfl_sync(0xffffffffu, vq, 8 * i);
        if (lane == 0) *(float4*) (out + (size_t) ent_dst[e] * L.n_embd + r0) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long ib = i / 32, iqs = i % 32;
    q8_1_warp_block(x[i], [&] { return &y[ib]; }, (int) iqs, iqs == 0);   // #606: q8_1_finite.hpp
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template <typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template <> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template <> __device__ __forceinline__ __half cvt<__half>(float v) { return __float2half(v); }

template <typename dst_t> __device__ void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t> __device__ void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t> __device__ void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* grid =
        (const uint8_t*) (iq2s_grid + (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t> __device__ void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint8_t* grid1 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template <typename dst_t> __device__ void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template <typename dst_t> __device__ void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
// 32-value blocks: a "superblock" is 8 of them; thread tid writes 8 values of block tid % 8
template <typename dst_t> __device__ void dq_q5_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_1* x = (const block_q5_1*) vx + ibs * (QK_K / QK5_1);
    const int ib = tid % 8, il = tid / 8;
    const float2 dm = __half22float2(x[ib].dm);
    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));
    dst_t* y = yy + 32 * ib;
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        y[iqs] = cvt<dst_t>((float) ((x[ib].qs[iqs] & 0xf) | xh_0) * dm.x + dm.y);
        y[iqs + 16] = cvt<dst_t>((float) ((x[ib].qs[iqs] >> 4) | xh_1) * dm.x + dm.y);
    }
}
template <typename dst_t> __device__ void dq_iq1_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float) x[ibs].d * (2 * ((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib] >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}

// TQP: one 256-value call = two 128-blocks; thread tid decodes block tid / 16, lane (tid >> 1) & 7, its steps 4 * half
// .. + 3 (8 values, 2 a step), through the fp16 codebook, what the fork's ggml reads the type as
template <int K, typename dst_t> __device__ void dq_tqp(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const int blk = tid >> 4, l = (tid >> 1) & 7, half = tid & 1;
    const uint8_t* b = (const uint8_t*) vx + (size_t) (2 * ibs + blk) * (2 + 8 * K);
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) b));
    uint32_t s[8];
    tqp_states8<K>(b + 2, l, s);
    dst_t* y = yy + blk * 128 + 16 * l + 8 * half;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pa = ((const uint32_t*) tq_lut_f16)[(s[4 * half + i] * 0x9e3779b1u) >> 21];
        y[2 * i + 0] = cvt<dst_t>(d * __half2float(__ushort_as_half((unsigned short) (pa & 0xFFFFu))));
        y[2 * i + 1] = cvt<dst_t>(d * __half2float(__ushort_as_half((unsigned short) (pa >> 16))));
    }
}

// BF16: thread tid 8 of the superblock's 256 values
template <typename dst_t> __device__ void dq_bf16(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const uint16_t* x = (const uint16_t*) vx + ibs * QK_K + 8 * tid;
    dst_t* y = yy + 8 * tid;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(bf16_float(x[j]));
}
// MXFP4: 8 blocks of 32 a superblock; thread tid 4 bytes of block tid % 8 (their low nibbles the block's first 16
// values, the high ones its last 16)
template <typename dst_t> __device__ void dq_mxfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_mxfp4* x = (const block_mxfp4*) vx + ibs * (QK_K / QK_MXFP4);
    const int ib = tid % 8, il = tid / 8;
    const float d = e8m0_half(x[ib].e);
    dst_t* y = yy + 32 * ib;
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        y[iqs] = cvt<dst_t>(d * (float) kvalues_mxfp4[x[ib].qs[iqs] & 0xf]);
        y[iqs + 16] = cvt<dst_t>(d * (float) kvalues_mxfp4[x[ib].qs[iqs] >> 4]);
    }
}
// NVFP4: 4 blocks of 64 a superblock, each four sub-blocks of 16 with a scale; thread tid 4 bytes of a sub-block (their
// low nibbles among its first 8 values, the high ones among its last 8)
template <typename dst_t> __device__ void dq_nvfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_nvfp4* x = (const block_nvfp4*) vx + ibs * (QK_K / QK_NVFP4) + tid / 8;
    const int s = (tid % 8) / 2, half = tid % 2;
    const float d = ue4m3_half(x->d[s]);
    dst_t* y = yy + 64 * (tid / 8) + 16 * s + 4 * half;
    for (int j = 0; j < 4; ++j) {
        const uint8_t b = x->qs[8 * s + 4 * half + j];
        y[j] = cvt<dst_t>(d * (float) kvalues_mxfp4[b & 0xf]);
        y[j + 8] = cvt<dst_t>(d * (float) kvalues_mxfp4[b >> 4]);
    }
}

// The formats the dense path widens too (dequant8.cuh): thread tid the 8 values tid % 4 of the superblock's 32-value
// group tid / 4
template <int TY, typename dst_t> __device__ void dq_shared(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    constexpr int bytes256 = Dq8Block<TY>::bytes * (QK_K / Dq8Block<TY>::values);   // a superblock's
    float v[8];
    dequant8<TY>((const uint8_t*) vx + ibs * bytes256, tid / 4, tid % 4, v);
    dst_t* y = yy + 8 * tid;
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = cvt<dst_t>(v[k]);
}

template <typename dst_t>
__device__ __forceinline__ void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid) {
    switch (ty) {
        case GgmlType::BF16: dq_bf16(vx, ibs, y, tid); break;
        case GgmlType::MXFP4: dq_mxfp4(vx, ibs, y, tid); break;
        case GgmlType::NVFP4: dq_nvfp4(vx, ibs, y, tid); break;
        case GgmlType::TQP5: dq_tqp<5>(vx, ibs, y, tid); break;
        case GgmlType::TQP6: dq_tqp<6>(vx, ibs, y, tid); break;
        case GgmlType::TQP7: dq_tqp<7>(vx, ibs, y, tid); break;
        case GgmlType::IQ2_XXS: dq_iq2_xxs(vx, ibs, y, tid); break;
        case GgmlType::IQ2_XS: dq_iq2_xs(vx, ibs, y, tid); break;
        case GgmlType::IQ3_XXS: dq_iq3_xxs(vx, ibs, y, tid); break;
        case GgmlType::IQ4_NL: dq_shared<GgmlType::IQ4_NL>(vx, ibs, y, tid); break;
        case GgmlType::IQ3_S: dq_iq3_s(vx, ibs, y, tid); break;
        case GgmlType::IQ2_S: dq_iq2_s(vx, ibs, y, tid); break;
        case GgmlType::IQ1_M: dq_iq1_m(vx, ibs, y, tid); break;
        case GgmlType::IQ4_XS: dq_shared<GgmlType::IQ4_XS>(vx, ibs, y, tid); break;
        case GgmlType::Q3_K: dq_shared<GgmlType::Q3_K>(vx, ibs, y, tid); break;
        case GgmlType::Q2_0: dq_shared<GgmlType::Q2_0>(vx, ibs, y, tid); break;
        case GgmlType::Q4_K: dq_shared<GgmlType::Q4_K>(vx, ibs, y, tid); break;
        case GgmlType::Q5_K: dq_shared<GgmlType::Q5_K>(vx, ibs, y, tid); break;
        case GgmlType::Q4_0: dq_shared<GgmlType::Q4_0>(vx, ibs, y, tid); break;
        case GgmlType::Q4_1: dq_shared<GgmlType::Q4_1>(vx, ibs, y, tid); break;
        case GgmlType::Q2_K: dq_shared<GgmlType::Q2_K>(vx, ibs, y, tid); break;
        case GgmlType::Q5_0: dq_shared<GgmlType::Q5_0>(vx, ibs, y, tid); break;
        case GgmlType::Q5_1: dq_q5_1(vx, ibs, y, tid); break;
        case GgmlType::Q8_0: dq_shared<GgmlType::Q8_0>(vx, ibs, y, tid); break;
        case GgmlType::Q6_K: dq_shared<GgmlType::Q6_K>(vx, ibs, y, tid); break;
        case GgmlType::IQ1_S: dq_iq1_s(vx, ibs, y, tid); break;
        default: break;
    }
}

// flat: superblock i -> y + 256 i
template <typename dst_t>
__global__ void dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y) {
    const int64_t i = blockIdx.x;
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, threadIdx.x);
}

// several experts at once, expert z's blob at blobs[z]: first its gate and up superblocks, a gate row and its up row
// interleaved (rows 2r and 2r + 1), then its down superblocks (as dequant_flat_kernel)
__global__ void dequant_experts_kernel(int gu_ty, int d_ty, const uint8_t* const* __restrict__ blobs, size_t up_off,
                                       size_t down_off, int64_t per_row, int64_t gu_blocks, __half* __restrict__ gu,
                                       __half* __restrict__ dn, int64_t gu_elems, int64_t dn_elems) {
    const uint8_t* b = blobs[blockIdx.z];
    const int64_t i = blockIdx.x;
    if (i < 2 * gu_blocks) {
        const int parity = (int) (i / gu_blocks);
        const int64_t j = i % gu_blocks, r = j / per_row, c = j % per_row;
        dq_dispatch<__half>(gu_ty, parity ? b + up_off : b, j,
                            gu + blockIdx.z * gu_elems + ((2 * r + parity) * per_row + c) * QK_K, threadIdx.x);
    } else {
        const int64_t j = i - 2 * gu_blocks;
        dq_dispatch<__half>(d_ty, b + down_off, j, dn + blockIdx.z * dn_elems + j * QK_K, threadIdx.x);
    }
}

// the formats dq_dispatch dequantizes
bool is_iq(int t) {
    return t == GgmlType::IQ2_XXS || t == GgmlType::IQ2_XS || t == GgmlType::IQ3_XXS || t == GgmlType::IQ4_NL ||
           t == GgmlType::IQ3_S || t == GgmlType::IQ2_S || t == GgmlType::IQ4_XS || t == GgmlType::IQ1_M ||
           t == GgmlType::Q2_0 || t == GgmlType::Q3_K || t == GgmlType::Q4_K || t == GgmlType::Q5_K ||
           t == GgmlType::Q6_K || t == GgmlType::IQ1_S || t == GgmlType::Q4_0 || t == GgmlType::Q5_0 ||
           t == GgmlType::Q5_1 || t == GgmlType::Q8_0 || t == GgmlType::BF16 || t == GgmlType::MXFP4 ||
           t == GgmlType::Q4_1 || t == GgmlType::Q2_K || t == GgmlType::NVFP4 ||
           (t >= GgmlType::TQP5 && t <= GgmlType::TQP7);
}

}   // namespace

bool iq_supported(int t) noexcept { return is_iq(t); }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case GgmlType::IQ2_XXS: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case GgmlType::IQ2_XS: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case GgmlType::IQ3_XXS: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case GgmlType::IQ4_NL: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case GgmlType::IQ3_S: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case GgmlType::IQ2_S: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case GgmlType::IQ1_M: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case GgmlType::IQ4_XS: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case GgmlType::Q3_K: return (size_t) (n / 256) * sizeof(block_q3_K);
        case GgmlType::Q2_0: return (size_t) (n / 64) * sizeof(block_q2_0);
        case GgmlType::Q4_K: return (size_t) (n / 256) * sizeof(block_q4_K);
        case GgmlType::Q5_K: return (size_t) (n / 256) * sizeof(block_q5_K);
        case GgmlType::Q6_K: return (size_t) (n / 256) * sizeof(block_q6_K);
        case GgmlType::IQ1_S: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case GgmlType::Q4_0: return (size_t) (n / 32) * sizeof(block_q4_0);
        case GgmlType::Q4_1: return (size_t) (n / 32) * sizeof(block_q4_1);
        case GgmlType::Q2_K: return (size_t) (n / 256) * sizeof(block_q2_K);
        case GgmlType::Q5_0: return (size_t) (n / 32) * sizeof(block_q5_0);
        case GgmlType::Q5_1: return (size_t) (n / 32) * sizeof(block_q5_1);
        case GgmlType::Q8_0: return (size_t) (n / 32) * sizeof(block_q8_0);
        case GgmlType::BF16: return (size_t) n * 2;
        case GgmlType::MXFP4: return (size_t) (n / 32) * sizeof(block_mxfp4);
        case GgmlType::NVFP4: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case GgmlType::TQP5: return (size_t) (n / 128) * sizeof(block_tqp5);
        case GgmlType::TQP6: return (size_t) (n / 128) * sizeof(block_tqp6);
        case GgmlType::TQP7: return (size_t) (n / 128) * sizeof(block_tqp7);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_cols % 32 != 0) {   // a block's 32 values from one row, a warp's full-mask shuffles
        refuse("quantize_q8_1_rows: rows of %lld values, not whole blocks of 32", (long long) n_cols);
    }
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    quantize_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

// clang-format off
/// The types iq_mmvq takes: those native_mmvq hands it, and those neither native_mmvq nor bf16_gemv runs (Inkling 2's
/// dense products)
#define LAMINA_IQ_MMVQ_FMTS(X)                                                                                         \
    X(GgmlType::Q5_1) X(GgmlType::IQ2_XXS) X(GgmlType::IQ2_XS) X(GgmlType::IQ3_XXS) X(GgmlType::IQ1_S)                 \
    X(GgmlType::IQ3_S) X(GgmlType::IQ2_S) X(GgmlType::IQ1_M) X(GgmlType::MXFP4) X(GgmlType::NVFP4) X(GgmlType::Q4_1)     \
    X(GgmlType::Q2_K) LAMINA_TQP_FMTS(X)
// clang-format on
void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const int qk = fmt_qk(t);
    if (qk <= 0 || n_in <= 0 || n_in % qk != 0 || n_out <= 0 || ncols < 1) {
        refuse("iq_mmvq: type %d over %d x %d values, %d columns", t, n_out, n_in, ncols);
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
        // clang-format off
#define LAMINA_MMVQ(T) case T: mmvq_kernel<T><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols); break;
        LAMINA_IQ_MMVQ_FMTS(LAMINA_MMVQ)
#undef LAMINA_MMVQ
        default: refuse("iq_mmvq: type %d is not supported", t);
    }
    // clang-format on
    check("iq_mmvq");
}

bool iq_mmvq_il_supported(int t) noexcept { return t == GgmlType::IQ3_S; }

namespace {
template <int R>
void launch_iq3_s_il(const uint8_t* w, size_t rb, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out,
                     int ncols, cudaStream_t s) {
    const unsigned blocks = (unsigned) (((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {
        mmvq_il_iq3_s_kernel<1, R><<<blocks, 128, 0, s>>>(w, rb, x_q8_1, nullptr, y, n_in, n_out);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    with_count<2, kMmvqMaxCols>(ncols, [&](auto cols) {
        constexpr int N = cols;
        mmvq_il_iq3_s_kernel<N, R><<<blocks, 128, 0, s>>>(w, rb, parts.pm, parts.d, y, n_in, n_out);
    });
}
}   // namespace

void iq_mmvq_il(int t, const void* w, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out, int ncols,
                void* stream, int rows) {
    if (t != GgmlType::IQ3_S || ncols < 1 || ncols > kMmvqMaxCols || n_in % 256 != 0) {
        refuse("iq_mmvq_il: type %d, %d columns are not supported", t, ncols);
    }
    const size_t rb = iq_row_bytes(t, n_in);
    const auto* W = (const uint8_t*) w;
    cudaStream_t s = (cudaStream_t) stream;
    switch (rows) {
        case 1: launch_iq3_s_il<1>(W, rb, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        case 4: launch_iq3_s_il<4>(W, rb, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
        default: launch_iq3_s_il<2>(W, rb, x_q8_1, x_il, y, n_in, n_out, ncols, s); break;
    }
    check("iq_mmvq_il");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream) {
    if (n < 0 || n % 256 != 0 || !is_iq(t)) {
        refuse("iq_dequant_f16: bad arguments");
    }
    if (n == 0) return;
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst);
    check("iq_dequant_f16");
}

namespace {
__global__ void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, size_t row_bytes, int64_t n_rows,
                                  const int32_t* __restrict__ tokens, int64_t n_embd, float* __restrict__ y) {
    const int t = blockIdx.y;
    const int64_t b = blockIdx.x;
    const int32_t tok = tokens[t];
    float* out = y + (size_t) t * n_embd + b * QK_K;
    if (tok < 0 || tok >= n_rows) {   // no row: zeros, not a read outside the table
        for (int i = (int) threadIdx.x; i < QK_K; i += (int) blockDim.x) out[i] = 0.f;
        return;
    }
    dq_dispatch<float>(ty, table + (size_t) tok * row_bytes, b, out, threadIdx.x);
}
}   // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, int64_t n_rows, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream) {
    if (n_tok <= 0) return;
    if (!iq_embed_supported(t, n_embd)) {
        refuse("iq_embed_rows: bad arguments");
    }
    embed_rows_kernel<<<dim3((unsigned) (n_embd / kIqEmbedRowValues), (unsigned) n_tok), 32, 0,
                        (cudaStream_t) stream>>>(t, (const uint8_t*) table, row_bytes, n_rows, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n < 0 || n % 256 != 0 || !is_iq(t)) {
        refuse("iq_dequant_f32: bad arguments");
    }
    if (n == 0) return;
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_experts_f16(int gu_type, int d_type, const uint8_t* const* blobs, int n, size_t up_off, size_t down_off,
                            int64_t n_ff, int64_t n_embd, uint16_t* gu, uint16_t* dn, void* stream) {
    if (n <= 0) return;
    if (n_embd % 256 != 0 || (n_embd * n_ff) % 256 != 0 || !is_iq(gu_type) || !is_iq(d_type) || n > kMaxGridYZ) {
        refuse("iq_dequant_experts_f16: bad arguments");
    }
    const int64_t per_row = n_embd / 256, gu_blocks = n_ff * per_row, d_blocks = n_embd * n_ff / 256;
    dequant_experts_kernel<<<dim3((unsigned) (2 * gu_blocks + d_blocks), 1, (unsigned) n), 32, 0,
                             (cudaStream_t) stream>>>(gu_type, d_type, blobs, up_off, down_off, per_row, gu_blocks,
                                                      (__half*) gu, (__half*) dn, 2 * n_ff * n_embd, n_embd * n_ff);
    check("iq_dequant_experts_f16");
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, bool fp_rows) noexcept {
    auto fp = [](int t) { return t == GgmlType::BF16 || t == GgmlType::MXFP4 || t == GgmlType::NVFP4; };
    if (!fp_rows && (fp(gu_type) || fp(d_type))) return false;
    const int qg = fmt_qk(gu_type), qd = fmt_qk(d_type);
    return qg > 0 && qd > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0;
}
void native_exact_dot_rows(int type, const void* rows, size_t row_bytes, int n_rows, const void* x, int64_t n,
                           bool q5k_fma, float* out, void* stream) {
    const int qk = type == GgmlType::Q4_K || type == GgmlType::Q5_K ? 256 : 32;
    if (n_rows <= 0 || n % qk != 0 ||
        (type != GgmlType::Q5_1 && type != GgmlType::Q8_0 && type != GgmlType::Q4_K && type != GgmlType::Q5_K)) {
        refuse("native_exact_dot_rows: type %d, %lld values", type, (long long) n);
    }
    const unsigned warps = (unsigned) ((n_rows + 3) / 4);
    exact_dot_rows_kernel<<<(warps + 7) / 8, 256, 0, (cudaStream_t) stream>>>(type, (const uint8_t*) rows, row_bytes,
                                                                              n_rows, x, (int) (n / qk), q5k_fma, out);
    check("native_exact_dot_rows");
}

void native_q8_0_contract_probe(const float* x, int64_t n, void* y, void* stream) {
    if (n <= 0 || n % 32 != 0) {
        refuse("native_q8_0_contract_probe: n must be a positive multiple of 32");
    }
    native_q8_0_contract_probe_kernel<<<(unsigned) (n / 32), 1, 0, (cudaStream_t) stream>>>(x, (uint8_t*) y,
                                                                                            (int) (n / 32));
    check("native_q8_0_contract_probe");
}

bool native_expert_exact_supported(int gu_type, int d_type, int gu_act, int d_act) noexcept {
    // native_expert_grouped's contract dispatch: Q8_K gate/up kernels, then the contract down kernels.  A Q4_K / Q5_K
    // down's Q8_K hidden is not among them: the gate/up kernel writes Q8_0 or Q8_1 (n_ff 640 has no K-quant down)
    const bool gu = gu_act == GgmlType::Q8_K && (gu_type == GgmlType::Q4_K || gu_type == GgmlType::Q5_K);
    const bool dn =
        (d_act == GgmlType::Q8_0 && d_type == GgmlType::Q8_0) || (d_act == GgmlType::Q8_1 && d_type == GgmlType::Q5_1);
    return gu && dn;
}

bool native_expert_il(const NativeExpertLayout& L) { return il_fits(L); }

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int gu_act, int d_act) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    // A negative activation type is q8_1, the GPU's own activations: Hy4-flash's, Inkling 2's, the qwen35 path's, the
    // draft layer's and the file check's layouts. The Flash-Next paths pass the CPU pool's types (NativeFmt's gu_act,
    // d_act), which --expert-math sets for the same weight types: not inferred from them here.
    if (gu_act < 0) gu_act = GgmlType::Q8_1;
    if (d_act < 0) d_act = GgmlType::Q8_1;
    L.gu_act = gu_act;
    L.d_act = d_act;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff, bool rotated) {
    const size_t q81 = (size_t) (n_ff / 32) * sizeof(block_q8_1);
    const size_t q80 = (size_t) (n_ff / 32) * kQ8_0Bytes;
    const size_t quant = ((size_t) cap * std::max(q81, q80) + 255) & ~(size_t) 255;
    return rotated ? quant + (size_t) cap * (size_t) n_ff * sizeof(float) : quant;   // the rotated layers' h
                                                                                     // in floats, after it
}

namespace {
// a width the rotation's kernels take: whole blocks
void check_hadamard_width(const char* fn, int64_t width) {
    if (width <= 0 || width % cpu::kHadamardBlock != 0)
        refuse("%s: a width of %lld, not whole blocks of %d", fn, (long long) width, cpu::kHadamardBlock);
}
}   // namespace

void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, const float* signs, void* stream) {
    if (rows <= 0) return;
    check_hadamard_width("hadamard_rows", width);
    const unsigned blocks = (unsigned) ((rows * (width / cpu::kHadamardBlock) + (kHadRows - 1)) / kHadRows);
    hadamard_rows_kernel<float><<<blocks, kHadRows * 32, 0, (cudaStream_t) stream>>>(
        x, y, signs, 1.0f / std::sqrt((float) cpu::kHadamardBlock), rows, width);
    check("hadamard_rows");
}

void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, const float* signs, void* stream) {
    if (rows <= 0) return;
    check_hadamard_width("hadamard_rows_f16", width);
    const unsigned blocks = (unsigned) ((rows * (width / cpu::kHadamardBlock) + (kHadRows - 1)) / kHadRows);
    hadamard_rows_kernel<__half><<<blocks, kHadRows * 32, 0, (cudaStream_t) stream>>>(
        (const __half*) x, (__half*) x, signs, 1.0f / std::sqrt((float) cpu::kHadamardBlock), rows, width);
    check("hadamard_rows_f16");
}

namespace {
// native_expert_grouped's launches: its refusals, then a member a path (the interleaved activations; the
// Hadamard-folded experts; else gate/up, then down)
struct Grouped {
    const NativeExpertLayout& L;
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    int64_t cap_groups, cap_entries;
    const void* x_q8_1;
    int64_t x_stride;
    void* scratch;
    float* out;
    cudaStream_t s;
    const block_q8_1* X = (const block_q8_1*) x_q8_1;
    block_q8_1* hq = (block_q8_1*) scratch;                             // the hidden rows' q8_1
    dim3 ggu = dim3((unsigned) (L.n_ff / 32), (unsigned) cap_groups);   // the gate/up kernels' grid

    void validate() const {
        // the activations: q8_1 throughout, or a pair of --expert-math exact's kernels (SwiGLU, no per-expert scales)
        const bool q8_1 = L.gu_act == GgmlType::Q8_1 && L.d_act == GgmlType::Q8_1;
        if (!q8_1 && (!native_expert_exact_supported(L.gu_type, L.d_type, L.gu_act, L.d_act) ||
                      L.act != ExpertAct::swiglu || L.scale_off != 0)) {
            refuse("native_expert_grouped: activations %d / %d over types %d / %d (act %d) have no kernels", L.gu_act,
                   L.d_act, L.gu_type, L.d_type, (int) L.act);
        }
        if (L.n_ff % 32 != 0 || L.n_embd % (DOWN_WARPS * DOWN_ROWS) != 0) {
            refuse("native_expert_grouped: n_ff %lld / n_embd %lld do not divide into the kernels' rows",
                   (long long) L.n_ff, (long long) L.n_embd);
        }
        // the Q8_1 kernels read their rows unpadded (n_embd / 32 blocks of 36 bytes); only the Q8_K ones take x_stride
        if (L.gu_act != GgmlType::Q8_K && x_stride != (L.n_embd / 32) * kQ8_1Bytes) {
            refuse("native_expert_grouped: q8_1 rows of %lld bytes, the kernels read %lld", (long long) x_stride,
                   (long long) (L.n_embd / 32) * kQ8_1Bytes);
        }
    }
    void interleaved() const {
        if (!il_fits(L)) {
            refuse("native_expert_grouped: interleaved activations for a layout without their kernels");
        }
        const bool four = il_pass() == 4;
        if (four)
            native_gus_il_kernel<IL_GU_G, IL_GU_NS, 4>
                <<<ggu, IL_GU_G * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        else
            native_gus_il_kernel<IL_GU_G, IL_GU_NS, 2>
                <<<ggu, IL_GU_G * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        check("native_expert_grouped/gu");
        const dim3 gdi((unsigned) (L.n_embd / (DOWN_WARPS * 32 / IL_DOWN_G)), (unsigned) cap_groups);
        if (four)
            native_down_il_kernel<IL_DOWN_G, IL_DOWN_NS, 4>
                <<<gdi, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else
            native_down_il_kernel<IL_DOWN_G, IL_DOWN_NS, 2>
                <<<gdi, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        check("native_expert_grouped/down");
    }
    // the trellis formats, at the geometry their kernels take
    void folded() const {
        if (L.had_block != cpu::kHadamardBlock || L.n_embd != kSubWide.n_embd || L.n_ff != kSubWide.n_ff) {
            refuse("native_expert_grouped: a rotation of %d over %lld x %lld (the folded kernels take Flash-Next's "
                   "%d over %lld x %lld alone)",
                   L.had_block, (long long) L.n_embd, (long long) L.n_ff, cpu::kHadamardBlock,
                   (long long) kSubWide.n_embd, (long long) kSubWide.n_ff);
        }
        if (L.act != ExpertAct::swiglu || L.scale_off != 0)
            refuse("native_expert_grouped: the folded kernels take SwiGLU without per-expert scales (act %d, scales "
                   "at %zu)",
                   (int) L.act, L.scale_off);
        auto* hf = (float*) ((uint8_t*) scratch + native_expert_scratch_bytes(cap_entries, L.n_ff));
        const unsigned parts = (unsigned) (L.n_ff / cpu::kHadamardBlock);
        const dim3 gs((unsigned) (L.n_embd / (DOWN_WARPS * 32 / kHadDownG)), (unsigned) cap_groups);
        // clang-format off
#define LAMINA_GU_H(T) case T: native_gu_h_kernel<T><<<ggu, GUS_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hf); break;
        switch (L.gu_type) { LAMINA_TQP_FMTS(LAMINA_GU_H) default: refuse("native_expert_grouped: folded gate/up type %d", L.gu_type); }
#undef LAMINA_GU_H
        // clang-format on
        check("native_expert_grouped/gu");
        h_rotate_q8_1_kernel<<<(unsigned) (((size_t) cap_entries * parts + (kHadRows - 1)) / kHadRows), kHadRows * 32,
                               0, s>>>(hf, hq, L.d_signs, 1.0f / std::sqrt((float) cpu::kHadamardBlock), grp_start,
                                       n_groups, (int) L.n_ff);
        check("native_expert_grouped/rotate");
        // clang-format off
#define LAMINA_DOWN_H(T) case T: native_down_sub_kernel<T, kHadDownG, kHadDownCalls><<<gs, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        switch (L.d_type) { LAMINA_TQP_FMTS(LAMINA_DOWN_H) default: refuse("native_expert_grouped: folded down type %d", L.d_type); }
#undef LAMINA_DOWN_H
        check("native_expert_grouped/down");
        // clang-format on
    }
    void gate_up() const {
        if (L.gu_act == GgmlType::Q8_K) {
            switch (L.gu_type) {
                case GgmlType::Q4_K:
                    native_gus_contract_kernel<GgmlType::Q4_K><<<ggu, GUS_WARPS * 32, 0, s>>>(
                        grp_ptr, grp_start, n_groups, ent_tok, x_q8_1, x_stride, L, scratch);
                    break;
                case GgmlType::Q5_K:
                    native_gus_contract_kernel<GgmlType::Q5_K><<<ggu, GUS_WARPS * 32, 0, s>>>(
                        grp_ptr, grp_start, n_groups, ent_tok, x_q8_1, x_stride, L, scratch);
                    break;
                default: refuse("native_expert_grouped: Q8_K gate/up type %d", L.gu_type);
            }
        } else if (const int ns = gu_sub_ns(L); ns > 0) {
            if (L.gu_type == GgmlType::IQ3_S && ns == 80 && rtx50())
                native_gus_sub_kernel<GgmlType::IQ3_S, 80, 1>
                    <<<ggu, GUS_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            else switch (L.gu_type) {
                // clang-format off
#define LAMINA_GU_SUB(T) case T: if (ns == 80) native_gus_sub_kernel<T, 80><<<ggu, GUS_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); \
                                     else native_gus_sub_kernel<T, 64><<<ggu, GUS_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                LAMINA_GU_SUB_FMTS(LAMINA_GU_SUB)
#undef LAMINA_GU_SUB
            }
            // clang-format on
        } else switch (L.gu_type) {
            // clang-format off
#define LAMINA_GU(T) case T: native_gus_kernel<T><<<ggu, GUS_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            LAMINA_FMTS(LAMINA_GU)
#undef LAMINA_GU
            default: refuse("native_expert_grouped: gate/up type %d", L.gu_type);
        }
        // clang-format on
    }
    void down() const {
        const dim3 gd((unsigned) (L.n_embd / (DOWN_WARPS * DOWN_ROWS)), (unsigned) cap_groups);
        if (L.d_act == GgmlType::Q8_0 && L.d_type == GgmlType::Q8_0) {
            native_down_contract_kernel<GgmlType::Q8_0>
                <<<gd, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, scratch, L, out);
        } else if (L.gu_act == GgmlType::Q8_K && L.d_act == GgmlType::Q8_1 && L.d_type == GgmlType::Q5_1) {
            native_down_contract_kernel<GgmlType::Q5_1>
                <<<gd, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, scratch, L, out);
        } else if (const int G = down_sub_g(L); G > 0) {
            const dim3 gs((unsigned) (L.n_embd / (DOWN_WARPS * 32 / G)), (unsigned) cap_groups);
            const bool wide = L.n_ff == kSubWide.n_ff;
            if (L.d_type == GgmlType::IQ4_NL && wide)
                native_down_sub_kernel<GgmlType::IQ4_NL, DOWN_G_IQ4_NL, 40>
                    <<<gs, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else if (L.d_type == GgmlType::IQ4_NL)
                native_down_sub_kernel<GgmlType::IQ4_NL, DOWN_G_IQ4_NL, 32>
                    <<<gs, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else if (wide)
                native_down_sub_kernel<GgmlType::Q2_0, DOWN_G_Q2_0, 20>
                    <<<gs, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else
                native_down_sub_kernel<GgmlType::Q2_0, DOWN_G_Q2_0, 16>
                    <<<gs, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        } else {
            switch (L.d_type) {
                // clang-format off
#define LAMINA_DOWN(T) case T: native_down_kernel<T><<<gd, DOWN_WARPS * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                LAMINA_FMTS(LAMINA_DOWN)
#undef LAMINA_DOWN
                default: refuse("native_expert_grouped: down type %d", L.d_type);
                    // clang-format on
            }
        }
    }
};
}   // namespace

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, int64_t x_stride, void* scratch, float* out,
                           void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const auto s = (cudaStream_t) stream;
    const Grouped g{L,           grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups,
                    cap_entries, x_q8_1,  x_stride,  scratch,  out,     s};
    g.validate();
    if (L.x_il) return g.interleaved();
    if (L.had_block > 0) return g.folded();
    g.gate_up();
    check("native_expert_grouped/gu");
    g.down();
    check("native_expert_grouped/down");
}

void native_expert_rows_out(const float* rows, const int32_t* n_groups, const int32_t* grp_start,
                            const int32_t* ent_dst, int64_t n_embd, int64_t max_rows, float* const* out,
                            uint32_t* const* flag, const int32_t* ring, unsigned* counter, void* stream) {
    const long long n4 = n_embd / 4, most = max_rows * n4;
    const unsigned blocks = (unsigned) std::min<long long>((most + 255) / 256, 256);
    rows_out_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((const float4*) rows, n_groups, grp_start, ent_dst, n4,
                                                               (float4* const*) out, flag, ring, counter);
    check("native_expert_rows_out");
}

}   // namespace lamina::kernels
