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
#include "lamina/kernels/nemo_prompt.hpp"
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

/// A layout's activation of a gate and an up value: SwiGLU, or (act 1, Inkling 2's) the gate capped at beta and up at
/// lbeta, beta tanh(g / beta) sigmoid(g) * lbeta tanh(u / lbeta)
__device__ __forceinline__ float expert_act(float g, float u, const NativeExpertLayout& L) {
    if (L.act == 1)
        return L.act_beta * tanhf(g / L.act_beta) / (1.0f + __expf(-g)) * (L.act_lbeta * tanhf(u / L.act_lbeta));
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

// Multi-column Q8_1 accessor directly over contiguous [ncols, n_in/32] block_q8_1 rows.
template <int NC>
struct PlainQ81Cols {
    const block_q8_1* x;
    int stride;
    __device__ __forceinline__ void u(int b, int p, int (&out)[NC]) const {
#pragma unroll
        for (int c = 0; c < NC; ++c) out[c] = get_int_b4(x[(size_t) c * stride + b].qs, p);
    }
    __device__ __forceinline__ void scales(int b, float (&d)[NC]) const {
#pragma unroll
        for (int c = 0; c < NC; ++c) d[c] = __low2float(x[(size_t) c * stride + b].ds);
    }
};

struct IQ2SCols {
    uint32_t g[8];
    int ls0, ls1;
    float dw;
    __device__ __forceinline__ void load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        ls0 = bq2->scales[iqs / 2] & 0x0F;
        ls1 = bq2->scales[iqs / 2] >> 4;
        dw = __half2float(bq2->d);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = ((const uint2*) iq2s_grid)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
            const uint2 m = sign_masks(signs_packed_8[l0 / 2]);
            // IQ2_S magnitudes are 8, 25 or 43. Negation cannot
            // overflow a byte, so apply the signs once across columns.
            g[l0] = (gp.x ^ m.x) + (m.x & 0x01010101u);
            g[l0 + 1] = (gp.y ^ m.y) + (m.y & 0x01010101u);
        }
    }
    template <int NC, class X> __device__ __forceinline__ void apply(const X& x, int b, float (&out)[NC]) const {
        int sp0[NC], sp1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sp0[c] = sp1[c] = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            int u[NC];
            x.u(b, l, u);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sp0[c] = LAMINA_DP4A((int) g[l], u[c], sp0[c]);
            }
        }
#pragma unroll
        for (int l = 4; l < 8; ++l) {
            int u[NC];
            x.u(b, l, u);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sp1[c] = LAMINA_DP4A((int) g[l], u[c], sp1[c]);
            }
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int sumi0 = sp0[c], sumi1 = sp1[c];
            const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            out[c] = (dw * d8[c]) * sumi;
        }
    }
};

struct IQ3XXSCols {
    uint32_t g[8];
    int ls;
    float dw;
    __device__ __forceinline__ void load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = iq3xxs_grid[q3[l0 + 0]], gy = iq3xxs_grid[q3[l0 + 1]];
            const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
            // Each IQ3_XXS grid byte is in [4,62]. Negate selected bytes
            // once for all columns. Complement + 1 cannot carry into a neighbor.
            g[l0] = (gx ^ m.x) + (m.x & 0x01010101u);
            g[l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
        }
        ls = aux32 >> 28;
        dw = __half2float(bq3->d);
    }
    template <int NC, class X> __device__ __forceinline__ void apply(const X& x, int b, float (&out)[NC]) const {
        int sp[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sp[c] = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            int u[NC];
            x.u(b, l, u);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sp[c] = LAMINA_DP4A((int) g[l], u[c], sp[c]);
            }
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = sp[c];
            sumi = (ls * sumi + sumi / 2) / 2;
            out[c] = (dw * d8[c]) * sumi;
        }
    }
};

template <class Cols, int NC, class X>
__device__ __forceinline__ void multi_dot(const uint8_t* wr, X xc, int nb, int lane, float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int k = lane; k < nb * 8; k += 32) {
        const int kbx = k / 8, iqs = 2 * (k % 8);
        Cols wv;
        wv.load(wr, kbx, iqs);
        float o[NC];
        wv.template apply<NC>(xc, k, o);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += o[c];
    }
}

template <class Cols, int NC>
__global__ void __launch_bounds__(128) mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                         const block_q8_1* __restrict__ x, float* __restrict__ y,
                                                         int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 256;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    const PlainQ81Cols<NC> xc{x, n_in / 32};
    float acc[NC];
    multi_dot<Cols, NC>(wr, xc, nb, lane, acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = warp_sum(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// Match native_quantize_q8_1, but keep only the position-major copy.
// A warp owns one Q8_1 block. Adjacent columns occupy adjacent words so
// multi_dot can fetch eight columns in two int4 loads per position.
__global__ void nemo_pack_kernel(const float* x, int* packed, int nb) {
    __shared__ block_q8_1 tmp[8];
    const int col = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int b = blockIdx.x;
    const int base = blockIdx.y * 8 * nb;
    const auto code = q8_1_warp_block(x[(base + col * nb + b) * 32 + lane],
                                     [&] { return tmp + col; }, lane, lane == 0);
    __syncwarp();
    int* dst = packed + base * 9;
    if (lane < 8) dst[(lane * nb + b) * 8 + col] = get_int_b4(tmp[col].qs, lane);
    if (lane == 0) reinterpret_cast<float*>(dst + nb * 64)[b * 8 + col] = __low2float(code.ds);
}

template <class Cols>
__global__ void __launch_bounds__(128) nemo_dense_kernel(const uint8_t* w, size_t stride, const int* packed,
                                                         float* y, int nb, int outputs) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= outputs) return;
    const int lane = threadIdx.x & 31;
    const int* q = packed + blockIdx.y * 8 * nb * 9;
    const Q81Il<8, true> x{q, reinterpret_cast<const float*>(q + 64 * nb), nb};
    float acc[8];
    multi_dot<Cols, 8>(w + row * stride, x, nb / 8, lane, acc);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float v = warp_sum(acc[c]);
        if (!lane) y[(blockIdx.y * 8 + c) * outputs + row] = v;
    }
}

// A prompt batch contains groups of NC slots with the same expert. Read
// arbitrary token rows for up, contiguous hidden rows for down. Keep the
// prefill activation in its original compilation unit (fast-math tanhf).
template <int NC>
struct IndexedQ81Cols {
    const block_q8_1* rows[NC];
    __device__ __forceinline__ void u(int b, int p, int (&out)[NC]) const {
#pragma unroll
        for (int c = 0; c < NC; ++c) out[c] = get_int_b4(rows[c][b].qs, p);
    }
    __device__ __forceinline__ void scales(int b, float (&out)[NC]) const {
#pragma unroll
        for (int c = 0; c < NC; ++c) out[c] = __low2float(rows[c][b].ds);
    }
};

template <int NC, bool Up>
__global__ void __launch_bounds__(128) nemo_prompt_kernel(NemoExpertBatch batch,
                                                          const block_q8_1* x, float* y) {
    constexpr int K = Up ? 768 : 4096, N = Up ? 4096 : 768;
    const int slot = blockIdx.y * NC;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const auto* w = Up ? batch.up[slot] : batch.dn[slot];
    IndexedQ81Cols<NC> xc;
#pragma unroll
    for (int i = 0; i < NC; ++i)
        xc.rows[i] = x + (Up ? batch.tok[slot + i] : slot + i) * (K / 32);
    float acc[NC];
    multi_dot<IQ3XXSCols, NC>(w + row * (K / 256) * sizeof(block_iq3_xxs), xc, K / 256, lane, acc);
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const float sum = warp_sum(acc[i]);
        if (!lane) y[(Up ? slot + i : batch.dst[slot + i]) * N + row] = sum;
    }
}

// Each warp gathers 4 consecutive blocks from each of eight token
// rows. Keep the same interleaved layout as the packed dense projection.
__global__ void nemo_latent_tiles_kernel(NemoPromptBatch batch, const block_q8_1* x, int* packed) {
    constexpr int nb = 768 / 32;
    const int col = threadIdx.x % 8;
    const int b = threadIdx.x / 8;
    const int tile = blockIdx.x;
    const auto& src = x[batch.tok[8 * tile + col] * nb + b];
    int* q = packed + tile * nb * 72;
#pragma unroll
    for (int p = 0; p < 8; ++p) q[(p * nb + b) * 8 + col] = get_int_b4(src.qs, p);
    reinterpret_cast<float*>(q + nb * 64)[b * 8 + col] = __low2float(src.ds);
}

template <bool Up>
__global__ void __launch_bounds__(128) nemo_tiles_kernel(NemoPromptBatch batch, const int* packed, float* y) {
    constexpr int K = Up ? 768 : 4096, N = Up ? 4096 : 768, nb = K / 32;
    const int tile = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const auto* w = Up ? batch.up[tile] : batch.dn[tile];
    const int* q = packed + tile * nb * 72;
    const Q81Il<8, true> x{q, reinterpret_cast<const float*>(q + nb * 64), nb};
    float acc[8];
    multi_dot<IQ3XXSCols, 8>(w + row * (K / 256) * sizeof(block_iq3_xxs), x, K / 256, lane, acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sum = warp_sum(acc[i]);
        if (!lane) y[(Up ? tile * 8 + i : batch.dst[tile * 8 + i]) * N + row] = sum;
    }
}

// Staging an expert must not change its CPU arithmetic. Eight lanes
// reproduce the eight AVX2 int32 accumulators, including the per-block
// FMA and the exact (_mm_add_ps, hadd, hadd) tree of iq_avx2.cpp.
// Each signed grid byte has magnitude <= 62 and activations are in
// [-127,127], so the pairwise maddubs sums never saturate.
template <int K, int N>
__global__ void __launch_bounds__(128) nemo_cold_kernel(const NemoColdTile* tiles,
                                                        const block_q8_K* x, float* output) {
    const auto tile = tiles[blockIdx.y];
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + threadIdx.x / 8;
    constexpr int blocks = K / 256;
    const auto* w = reinterpret_cast<const block_iq3_xxs*>(tile.weights) + row * blocks;
    // Tail tiles repeat the last valid activation in the unused columns.
    // This removes 64 conditionals from each block's dot product. Only
    // real columns are stored, including on a one-token final tile.
    int base[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) base[c] = (tile.first + min(c, tile.count - 1)) * blocks;
    float sums[8] = {};
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        int acc[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned aux = get_int_b2(w[b].qs, 16 + j);
            const unsigned signs = (aux >> (7 * (lane / 2))) & 127u;
            const uint2 masks = ksign_masks(signs);
            const unsigned mask = lane & 1 ? masks.y : masks.x;
            const unsigned grid = iq3xxs_grid[w[b].qs[j * 8 + lane]];
            const int code = int((grid ^ mask) + (mask & 0x01010101u));
            const int scale = 2 * int(aux >> 28) + 1;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int word = get_int_b4(x[base[c] + b].qs, j * 8 + lane);
                acc[c] += scale * LAMINA_DP4A(code, word, 0);
            }
        }
        const float dw = __half2float(w[b].d) * 0.25f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            sums[c] = fmaf(dw * x[base[c] + b].d, float(acc[c]), sums[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float v = sums[c];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (!lane && c < tile.count) output[(tile.first + c) * N + row] = v;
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
    if (L.act != 0 || L.scale_off != 0) return 0;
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
           t == GgmlType::Q6_K || t == GgmlType::IQ1_S || t == GgmlType::Q5_0 || t == GgmlType::Q5_1 ||
           t == GgmlType::Q8_0 || t == GgmlType::BF16 || t == GgmlType::MXFP4 || t == GgmlType::NVFP4 ||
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
    X(GgmlType::IQ3_S) X(GgmlType::IQ2_S) X(GgmlType::IQ1_M) X(GgmlType::MXFP4) X(GgmlType::NVFP4) LAMINA_TQP_FMTS(X)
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
    if (ncols == 2 || ncols == 3 || ncols == 4 || ncols == 8) {
        auto launch_multi = [&]<class Cols>() {
            switch (ncols) {
                case 2: mmvq_multi_kernel<Cols, 2><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out); break;
                case 3: mmvq_multi_kernel<Cols, 3><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out); break;
                case 4: mmvq_multi_kernel<Cols, 4><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out); break;
                case 8: mmvq_multi_kernel<Cols, 8><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out); break;
            }
        };
        if (t == GgmlType::IQ3_S) {
            launch_multi.template operator()<IQ3SCols>();
            check("iq_mmvq");
            return;
        }
        if (t == GgmlType::IQ2_S) {
            launch_multi.template operator()<IQ2SCols>();
            check("iq_mmvq");
            return;
        }
        if (t == GgmlType::IQ3_XXS) {
            launch_multi.template operator()<IQ3XXSCols>();
            check("iq_mmvq");
            return;
        }
    }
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
        if (!q8_1 && (!native_expert_exact_supported(L.gu_type, L.d_type, L.gu_act, L.d_act) || L.act != 0 ||
                      L.scale_off != 0)) {
            refuse("native_expert_grouped: activations %d / %d over types %d / %d (act %d) have no kernels", L.gu_act,
                   L.d_act, L.gu_type, L.d_type, L.act);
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
        if (L.act != 0 || L.scale_off != 0)
            refuse("native_expert_grouped: the folded kernels take SwiGLU without per-expert scales (act %d, scales "
                   "at %zu)",
                   L.act, L.scale_off);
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

namespace {

__device__ __forceinline__ float nemo_clamped_relu2_val(float v) {
    if (v <= 0.0f) return 0.0f;
    const float a = 16.0f * tanhf(v * 0.0625f);
    return a * a;
}

template <int TU>
__global__ void __launch_bounds__(512)
nemo_grouped_up_q8_kernel(NemoExpertBatch batch, size_t up_row, int n_lat, int n_ff,
                          const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    using F = Fmt<TU>;
    const int c = blockIdx.x;
    const int s = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = c * 32 + warp * 2;
    const uint8_t* wr = batch.up[s] + (size_t) r0 * up_row;
    const int nb = n_lat / F::qk;
    const block_q8_1* x = xq + (size_t) batch.tok[s] * (n_lat / 32);

    float s0 = 0.0f, s1 = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        s0 += F::dot(wr, xk, kbx, iqs);
        s1 += F::dot(wr + up_row, xk, kbx, iqs);
    }
    const float v0 = nemo_clamped_relu2_val(warp_sum(s0));
    const float v1 = nemo_clamped_relu2_val(warp_sum(s1));

    __shared__ float sh[32];
    if (lane == 0) {
        sh[warp * 2 + 0] = v0;
        sh[warp * 2 + 1] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        q8_1_warp_block(sh[lane], [&] { return hq + (size_t) s * (n_ff / 32) + c; }, lane, lane == 0);
    }
}

template <int TD>
__global__ void __launch_bounds__(256)
nemo_grouped_down_kernel(NemoExpertBatch batch, size_t down_row, int n_lat, int n_ff,
                         const block_q8_1* __restrict__ hq, float* __restrict__ out) {
    using F = Fmt<TD>;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + warp) * 4;
    const int s = blockIdx.y;
    const uint8_t* wr = batch.dn[s] + (size_t) r0 * down_row;
    const int nb = n_ff / F::qk;
    const block_q8_1* x = hq + (size_t) s * (n_ff / 32);

    float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) sd[i] += F::dot(wr + (size_t) i * down_row, xk, kbx, iqs);
    }
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = warp_sum(sd[i]);
    if (lane == 0) {
        *(float4*) (out + (size_t) batch.dst[s] * n_lat + r0) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ void nemo_clamped_relu2_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long ib = i / 32, iqs = i % 32;
    const float v = nemo_clamped_relu2_val(x[i]);
    q8_1_warp_block(v, [&] { return &y[ib]; }, (int) iqs, iqs == 0);
}

#define LAMINA_NEMO_FMTS(X)                                                                                            \
    X(GgmlType::IQ3_XXS) X(GgmlType::IQ3_S) X(GgmlType::IQ2_S) X(GgmlType::IQ2_XXS) X(GgmlType::IQ2_XS)                \
    X(GgmlType::IQ1_S) X(GgmlType::IQ1_M) X(GgmlType::IQ4_NL) X(GgmlType::IQ4_XS) X(GgmlType::Q2_0)                    \
    X(GgmlType::Q3_K) X(GgmlType::Q4_K) X(GgmlType::Q5_K) X(GgmlType::Q6_K) X(GgmlType::Q5_0)                          \
    X(GgmlType::Q5_1) X(GgmlType::Q8_0) X(GgmlType::MXFP4) X(GgmlType::NVFP4)

bool nemo_type_ok(int t) noexcept {
    switch (t) {
#define LAMINA_NEMO_OK(T) case T: return true;
        LAMINA_NEMO_FMTS(LAMINA_NEMO_OK)
#undef LAMINA_NEMO_OK
        default: return false;
    }
}

}   // namespace

namespace {
// The first eight words of each block hold signed byte magnitudes.
// Each half-block is contiguous across the 16 output rows of an MMA
// fragment. The ninth word preserves the original FP16 scale and
// unmodified integer sub-block factors, including both IQ2_S factors.
template <int Type> __global__ void nemo_mma_weights(const uint8_t* orig, int* data, int nb, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * m) return;
    const int r = i / nb, k = i % nb;
    using F = std::conditional_t<Type == GgmlType::IQ2_S, IQ2SCols,
                                 std::conditional_t<Type == GgmlType::IQ3_S, IQ3SCols, IQ3XXSCols>>;
    F a;
    constexpr int sz = Type == GgmlType::IQ2_S ? sizeof(block_iq2_s)
                       : Type == GgmlType::IQ3_S ? sizeof(block_iq3_s) : sizeof(block_iq3_xxs);
    a.load(orig + r * (nb / 8) * sz, k / 8, (k % 8) * 2);
    if constexpr (Type == GgmlType::IQ3_S) {
        // Convert the split positive and masked terms to signed bytes.
#pragma unroll
        for (int j = 0; j < 8; ++j) a.g[j] = __vsub4(a.g[j], 2u * a.gm[j]);
    }
    auto* dst = reinterpret_cast<int4*>(data);
    dst[(k * 2) * m + r] = make_int4(a.g[0], a.g[1], a.g[2], a.g[3]);
    dst[(k * 2 + 1) * m + r] = make_int4(a.g[4], a.g[5], a.g[6], a.g[7]);
    int ls;
    if constexpr (Type == GgmlType::IQ2_S) ls = a.ls0 + 16 * a.ls1;
    else if constexpr (Type == GgmlType::IQ3_S) ls = a.sc;
    else ls = a.ls;
    data[8 * nb * m + k * m + r] = int(__half_as_ushort(__float2half(a.dw))) | (ls << 16);
}
__global__ void nemo_mma_pack(const float* x, int* dst, int nb, int n) {
    __shared__ block_q8_1 tmp[8];
    int r = blockIdx.y * 8 + threadIdx.x / 32, k = blockIdx.x, l = threadIdx.x % 32;
    auto code = q8_1_warp_block(x[(r * nb + k) * 32 + l], [&] { return tmp + threadIdx.x / 32; }, l, l == 0);
    __syncwarp();
    if (l < 8) dst[((k * 2 + l / 4) * n + r) * 4 + l % 4] = get_int_b4(tmp[threadIdx.x / 32].qs, l);
    if (!l) reinterpret_cast<float*>(dst + 8 * nb * n)[k * n + r] = __low2float(code.ds);
}
__device__ __forceinline__ void iq_mma16(int (&d)[4], int a, int b, int c) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void iq_mma32(int (&d)[4], int a, int b, int c, int e, int f, int g) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(f), "r"(g));
}
// A CTA covers 16 output rows by C tokens. Each warp owns two of
// the original MMVQ K lanes, numbered warp and warp+16. Do the integer
// dot on tensor cores, then apply exactly the same truncating integer
// scales, FP32 accumulation order and XOR reduction as the vector path.
// IQ2_S needs independent dots for its two groups of sixteen values.
template <int Type, bool Aligned>
__global__ void __launch_bounds__(512) nemo_mma_kernel(const int* __restrict__ w, const int* __restrict__ x,
                                                       float* __restrict__ y, int nb, int m, int n, int stride) {
    constexpr int C = 32;
    int tid = threadIdx.x, warp = tid / 32, l = tid % 32;
    // Work on 256 neighboring weight rows at a time for L2 reuse.
    const int r = (blockIdx.x % 16 + 16 * blockIdx.y) * 16;
    if (r >= m) return;
    const int c = blockIdx.x / 16 * C;
    float sum[2][C / 8][4] = {};
    for (int t = 0; t < nb; t += 32) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
            int k = t + p * 16 + warp;
            if (!Aligned && k >= nb) continue;
            const int* a = w + 8 * k * m + r * 4 + l;
            const int* b = x + 8 * k * n + c * 4 + l;
            int u = a[0], v = a[32], f = a[4 * m], g = a[4 * m + 32];
            const int* d = w + 8 * nb * m + k * m + r + l / 4;
            const float* e = reinterpret_cast<const float*>(x + 8 * nb * n) + k * n + c + (l % 4) * 2;
#pragma unroll
            for (int j = 0; j < C / 8; j++) {
                int o[4], z[4];
                if constexpr (Type == GgmlType::IQ2_S) {
                    iq_mma16(o, u, v, b[j * 32]);
                    iq_mma16(z, f, g, b[j * 32 + n * 4]);
                } else iq_mma32(o, u, v, f, g, b[j * 32], b[j * 32 + n * 4]);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int scale = d[i / 2 * 8], ls = scale >> 16;
                    float ds = __half2float(__ushort_as_half(scale & 0xffff)) * e[j * 8 + i % 2];
                    int val;
                    if constexpr (Type == GgmlType::IQ2_S) val = (o[i] * (ls & 15) + z[i] * (ls >> 4) + (o[i] + z[i]) / 2) / 4;
                    else if constexpr (Type == GgmlType::IQ3_S) val = ls * o[i];
                    else val = (ls * o[i] + o[i] / 2) / 2;
                    sum[p][j][i] += ds * val;
                }
            }
        }
    }
    // Fold XOR 16 locally. Transpose the other 16 partials in shared
    // memory with a two-word pad to avoid bank conflicts on readback.
    __shared__ __align__(16) float tmp[16][16 * C + 2];
#pragma unroll
    for (int j = 0; j < C / 8; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) tmp[warp][l + 32 * (j * 4 + i)] = sum[0][j][i] + sum[1][j][i];
    __syncthreads();
    float result = 0.f;
#pragma unroll
    for (int j = 0; j < C / 2; j++) {
        // One half-warp now owns a single output. Unpack the MMA
        // fragment number, its lane and the element within that lane.
        int ix = tid / 16 + j * 32;
        float v = tmp[tid % 16][ix];
#pragma unroll
        for (int delta = 8; delta; delta >>= 1) v += __shfl_xor_sync(0xffffffff, v, delta);
        if (tid % 16 == j) result = v;
    }
    // Reuse the first plane after every warp has read its partials.
    // Scatter one result per thread, then write contiguous float4s.
    __syncthreads();
    const int ix = tid / 16 + tid % 16 * 32;
    const int token = (ix / 128) * 8 + (ix % 4) * 2 + (ix / 32) % 2;
    const int output = (ix % 32) / 4 + 8 * ((ix / 64) % 2);
    tmp[0][token * 16 + output] = result;
    __syncthreads();
    if (tid < 128)
        reinterpret_cast<float4*>(y + (c + tid / 4) * stride + r)[tid % 4] =
            reinterpret_cast<float4*>(tmp[0])[tid];
}
}   // namespace

void nemo_mma_prompt(int type, const void* weights, const float* x, float* y, int width, int outputs, int rows,
                     void* wbuf, size_t wbytes, void* xbuf, size_t xbytes, void* stream) {
    if ((type != GgmlType::IQ2_S && type != GgmlType::IQ3_XXS && type != GgmlType::IQ3_S) || width <= 0 || width % 256 || outputs <= 0 ||
        outputs % 16 || rows <= 0 || rows % 32)
        refuse("nemo_mma_prompt: unsupported type or dimensions");
    const int nb = width / 32;
    const size_t row_bytes = size_t(nb) * 36;
    if (wbytes < 16 * row_bytes || xbytes < rows * row_bytes) refuse("nemo_mma_prompt: insufficient scratch");
    const int limit = int(std::min(size_t(outputs), wbytes / row_bytes)) & ~15;
    auto* ws = static_cast<int*>(wbuf);
    auto* xs = static_cast<int*>(xbuf);
    const auto st = static_cast<cudaStream_t>(stream);
    nemo_mma_pack<<<dim3(nb, rows / 8), 256, 0, st>>>(x, xs, nb, rows);
    const size_t stride = iq_row_bytes(type, width);
    auto run = [&]<int Type>() {
        for (int offset = 0; offset < outputs; offset += limit) {
            const int m = std::min(limit, outputs - offset);
            const auto* w = static_cast<const uint8_t*>(weights) + offset * stride;
            nemo_mma_weights<Type><<<(m * nb + 255) / 256, 256, 0, st>>>(w, ws, nb, m);
            const dim3 grid(rows / 32 * 16, (m + 255) / 256);
            if (nb % 32 == 0)
                nemo_mma_kernel<Type, true><<<grid, 512, 0, st>>>(ws, xs, y + offset, nb, m, rows, outputs);
            else
                nemo_mma_kernel<Type, false><<<grid, 512, 0, st>>>(ws, xs, y + offset, nb, m, rows, outputs);
        }
    };
    if (type == GgmlType::IQ2_S) run.template operator()<GgmlType::IQ2_S>();
    else if (type == GgmlType::IQ3_S) run.template operator()<GgmlType::IQ3_S>();
    else run.template operator()<GgmlType::IQ3_XXS>();
    check("nemo_mma_prompt");
}

namespace {

// Zero-extra-VRAM 32-row SOA tiles for coalesced IQ3_XXS / IQ2_S access on both sm_86 and sm_120.
struct Iq3Tile32 {
    uint2 qs[8][32];       // 8 sub-blocks x 32 rows x 8B = 2048 B
    uint32_t aux[8][32];   // 8 sub-blocks x 32 rows x 4B = 1024 B
    uint16_t d[32];        // 32 rows x 2B                =   64 B
};
static_assert(sizeof(Iq3Tile32) == 32 * sizeof(block_iq3_xxs));

struct Iq2sTile32 {
    uint32_t qs[8][32];      // 1024 B
    uint32_t signs[8][32];   // 1024 B
    uint8_t qh[8][32];       //  256 B
    uint8_t scales[8][32];   //  256 B
    uint16_t d[32];          //   64 B
};
static_assert(sizeof(Iq2sTile32) == 32 * sizeof(block_iq2_s));

struct Iq3sTile32 {
    uint2 qs[8][32];         // 2048 B
    uint32_t signs[8][32];   // 1024 B
    uint8_t qh[8][32];       //  256 B
    uint8_t scales[4][32];   //  128 B
    uint16_t d[32];          //   64 B
};
static_assert(sizeof(Iq3sTile32) == 32 * sizeof(block_iq3_s));

struct Q80Tile32 {
    uint32_t qs[8][32];      // 1024 B (8 u32 = 32 int8 per row)
    uint16_t d[32];          //   64 B
};
static_assert(sizeof(Q80Tile32) == 32 * sizeof(block_q8_0));

__global__ void repack_iq3_xxs_soa_kernel(const uint8_t* __restrict__ src, Iq3Tile32* __restrict__ dst,
                                          int nsb, int n_out_orig) {
    const int kbx = blockIdx.x;
    const int tm = blockIdx.y;
    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tm * 32 + lane;
    Iq3Tile32* out = dst + size_t(tm) * nsb + kbx;
    if (row < n_out_orig) {
        const block_iq3_xxs* bq = reinterpret_cast<const block_iq3_xxs*>(src + size_t(row) * nsb * sizeof(block_iq3_xxs)) + kbx;
        out->qs[sub][lane] = make_uint2(uint32_t(get_int_b2(bq->qs, 2 * sub)), uint32_t(get_int_b2(bq->qs, 2 * sub + 1)));
        out->aux[sub][lane] = uint32_t(get_int_b2(bq->qs, QK_K / 16 + sub));
        if (sub == 0) out->d[lane] = *reinterpret_cast<const uint16_t*>(&bq->d);
    } else {
        out->qs[sub][lane] = make_uint2(0u, 0u);
        out->aux[sub][lane] = 0u;
        if (sub == 0) out->d[lane] = 0u;
    }
}

__global__ void repack_iq2_s_soa_kernel(const uint8_t* __restrict__ src, Iq2sTile32* __restrict__ dst,
                                        int nsb, int n_out_orig) {
    const int kbx = blockIdx.x;
    const int tm = blockIdx.y;
    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tm * 32 + lane;
    Iq2sTile32* out = dst + size_t(tm) * nsb + kbx;
    if (row < n_out_orig) {
        const block_iq2_s* bq = reinterpret_cast<const block_iq2_s*>(src + size_t(row) * nsb * sizeof(block_iq2_s)) + kbx;
        out->qs[sub][lane] = uint32_t(get_int_b2(bq->qs, sub));
        out->signs[sub][lane] = uint32_t(get_int_b2(bq->qs, QK_K / 32 + sub));
        out->qh[sub][lane] = bq->qh[sub];
        out->scales[sub][lane] = bq->scales[sub];
        if (sub == 0) out->d[lane] = *reinterpret_cast<const uint16_t*>(&bq->d);
    } else {
        out->qs[sub][lane] = 0u;
        out->signs[sub][lane] = 0u;
        out->qh[sub][lane] = 0u;
        out->scales[sub][lane] = 0u;
        if (sub == 0) out->d[lane] = 0u;
    }
}

__global__ void repack_iq3_s_soa_kernel(const uint8_t* __restrict__ src, Iq3sTile32* __restrict__ dst,
                                        int nsb, int n_out_orig) {
    const int kbx = blockIdx.x;
    const int tm = blockIdx.y;
    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tm * 32 + lane;
    Iq3sTile32* out = dst + size_t(tm) * nsb + kbx;
    if (row < n_out_orig) {
        const block_iq3_s* bq = reinterpret_cast<const block_iq3_s*>(src + size_t(row) * nsb * sizeof(block_iq3_s)) + kbx;
        out->qs[sub][lane] = make_uint2(uint32_t(get_int_b2(bq->qs, 2 * sub)), uint32_t(get_int_b2(bq->qs, 2 * sub + 1)));
        out->signs[sub][lane] = uint32_t(get_int_b2(bq->signs, sub));
        out->qh[sub][lane] = bq->qh[sub];
        if (sub < 4) out->scales[sub][lane] = bq->scales[sub];
        if (sub == 0) out->d[lane] = *reinterpret_cast<const uint16_t*>(&bq->d);
    } else {
        out->qs[sub][lane] = make_uint2(0u, 0u);
        out->signs[sub][lane] = 0u;
        out->qh[sub][lane] = 0u;
        if (sub < 4) out->scales[sub][lane] = 0u;
        if (sub == 0) out->d[lane] = 0u;
    }
}

__global__ void repack_q8_0_soa_kernel(const uint8_t* __restrict__ src, Q80Tile32* __restrict__ dst,
                                       int nb, int n_out_orig) {
    const int kb = blockIdx.x;
    const int tm = blockIdx.y;
    const int w = threadIdx.x >> 5;     // 0..7
    const int lane = threadIdx.x & 31;  // 0..31 row within tile
    const int row = tm * 32 + lane;
    Q80Tile32* out = dst + size_t(tm) * nb + kb;
    if (row < n_out_orig) {
        const block_q8_0* bq = reinterpret_cast<const block_q8_0*>(src + size_t(row) * nb * sizeof(block_q8_0)) + kb;
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(bq->qs) + w * 2;
        out->qs[w][lane] = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
        if (w == 0) out->d[lane] = *reinterpret_cast<const uint16_t*>(&bq->d);
    } else {
        out->qs[w][lane] = 0u;
        if (w == 0) out->d[lane] = 0u;
    }
}

template <int NSB>
__global__ void repack_iq3_experts_inplace_kernel(uint8_t* __restrict__ base, size_t mat_off, size_t blob_bytes) {
    extern __shared__ uint16_t s_raw[];
    constexpr int strip_u16 = 32 * NSB * (sizeof(block_iq3_xxs) / 2);
    uint8_t* strip = base + size_t(blockIdx.y) * blob_bytes + mat_off + size_t(blockIdx.x) * 32 * NSB * sizeof(block_iq3_xxs);
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(strip);
    for (int i = threadIdx.x; i < strip_u16; i += 256) s_raw[i] = src16[i];
    __syncthreads();

    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(s_raw);
    Iq3Tile32* out_tiles = reinterpret_cast<Iq3Tile32*>(strip);
#pragma unroll
    for (int kbx = 0; kbx < NSB; ++kbx) {
        const block_iq3_xxs* bq = reinterpret_cast<const block_iq3_xxs*>(
            s_bytes + (size_t(lane) * NSB + kbx) * sizeof(block_iq3_xxs));
        Iq3Tile32* out = out_tiles + kbx;
        out->qs[sub][lane] = make_uint2(uint32_t(get_int_b2(bq->qs, 2 * sub)), uint32_t(get_int_b2(bq->qs, 2 * sub + 1)));
        out->aux[sub][lane] = uint32_t(get_int_b2(bq->qs, QK_K / 16 + sub));
        if (sub == 0) out->d[lane] = *reinterpret_cast<const uint16_t*>(&bq->d);
    }
}

template <bool Relu2>
__global__ void nemo_tc_pack_act_kernel(const float* __restrict__ x, uint32_t* __restrict__ qs_out,
                                        float* __restrict__ d_out, int nb, int N, int dst_off, int stride_n) {
    __shared__ block_q8_1 tmp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.y * 8 + warp;
    const int kb = blockIdx.x;
    if (tok >= N) return;
    float v = x[(size_t(tok) * nb + kb) * 32 + lane];
    if constexpr (Relu2) v = nemo_clamped_relu2_val(v);
    const Q81Code code = q8_1_warp_block(v, [&] { return tmp + warp; }, lane, lane == 0);
    __syncwarp();
    const int out_tok = dst_off + tok;
    if (lane < 8) qs_out[(size_t(kb) * stride_n + out_tok) * 8 + lane] = get_int_b4(tmp[warp].qs, lane);
    if (lane == 0) d_out[size_t(kb) * stride_n + out_tok] = __low2float(code.ds);
}

template <int TYPE>
__global__ void __launch_bounds__(256)
nemo_tc_dense_128x64_kernel(const uint8_t* __restrict__ W, size_t w_row_bytes,
                            const uint32_t* __restrict__ Xq, const float* __restrict__ Xd,
                            float* __restrict__ Y, int nb, int M, int N) {
    const int bm = blockIdx.x * 128;
    const int bn = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 32;

    __shared__ uint32_t sA[2][128][9];
    __shared__ uint32_t sB[2][64][9];
    __shared__ float sAd[2][128];
    __shared__ float sAd1[TYPE == GgmlType::IQ2_S ? 2 : 1][TYPE == GgmlType::IQ2_S ? 128 : 1];
    __shared__ float sBd[2][64];
    __shared__ uint32_t sGrid3s[TYPE == GgmlType::IQ3_S ? 512 : 1];
    if constexpr (TYPE == GgmlType::IQ3_S) {
        sGrid3s[tid] = iq3s_grid[tid];
        sGrid3s[tid + 256] = iq3s_grid[tid + 256];
        __syncthreads();
    }

    float acc[2][4][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 2;
    const int b_half = (tid & 3) * 2;
    const int ar = tid >> 1;
    const int ah = tid & 1;

    auto load_stage = [&](int stage, int kb) {
        const int gc = bn + b_row;
        if (gc < N) {
            const uint32_t* xp = Xq + (size_t(kb) * N + gc) * 8 + b_half;
            sB[stage][b_row][b_half + 0] = xp[0];
            sB[stage][b_row][b_half + 1] = xp[1];
            if (b_half == 0) sBd[stage][b_row] = Xd[size_t(kb) * N + gc];
        } else {
            sB[stage][b_row][b_half + 0] = 0u;
            sB[stage][b_row][b_half + 1] = 0u;
            if (b_half == 0) sBd[stage][b_row] = 0.0f;
        }
        const int gr = bm + ar;
        if constexpr (TYPE == GgmlType::Q8_0) {
            if (gr < M) {
                const block_q8_0* wb = reinterpret_cast<const block_q8_0*>(W + size_t(gr) * w_row_bytes) + kb;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wb->qs) + ah * 8;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sA[stage][ar][ah * 4 + i] = uint32_t(w16[2 * i]) | (uint32_t(w16[2 * i + 1]) << 16);
                if (ah == 0) sAd[stage][ar] = __half2float(wb->d);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) sA[stage][ar][ah * 4 + i] = 0u;
                if (ah == 0) sAd[stage][ar] = 0.0f;
            }
        } else if constexpr (TYPE == GgmlType::IQ3_XXS) {
            const int kbx = kb >> 3;
            const int iqs = (kb & 7) * 2;
            uint32_t aux_even = 0u;
            uint32_t q3_w = 0u;
            float dw = 0.0f;
            if (gr < M) {
                const block_iq3_xxs* bq3 = reinterpret_cast<const block_iq3_xxs*>(W + size_t(gr) * w_row_bytes) + kbx;
                q3_w = uint32_t(get_int_b2(bq3->qs, iqs + ah));
                if (ah == 0) {
                    aux_even = uint32_t(get_int_b2(bq3->qs, QK_K / 16 + (iqs >> 1)));
                    dw = __half2float(bq3->d);
                }
            }
            const uint32_t aux32 = __shfl_sync(0xffffffffu, aux_even, lane & ~1);
            if (gr < M) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int l0 = ah * 4 + p * 2;
                    const uint32_t gx = iq3xxs_grid[(q3_w >> (p * 16)) & 0xFFu];
                    const uint32_t gy = iq3xxs_grid[(q3_w >> (p * 16 + 8)) & 0xFFu];
                    const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
                    sA[stage][ar][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
                    sA[stage][ar][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
                }
                if (ah == 0) {
                    const float ls = float(aux32 >> 28);
                    sAd[stage][ar] = dw * (0.5f * ls + 0.25f);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) sA[stage][ar][ah * 4 + i] = 0u;
                if (ah == 0) sAd[stage][ar] = 0.0f;
            }
        } else if constexpr (TYPE == GgmlType::IQ3_S) {
            if (gr < M) {
                const int kbx = kb >> 3;
                const int sub = kb & 7;
                const int iqs = sub * 2;
                const block_iq3_s* bq3 = reinterpret_cast<const block_iq3_s*>(W + size_t(gr) * w_row_bytes) + kbx;
                const uint32_t q3_w = uint32_t(get_int_b2(bq3->qs, iqs + ah));
                const int qh = bq3->qh[sub];
                const uint32_t signs_w = uint32_t(get_int_b2(bq3->signs, sub));
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int l0 = ah * 4 + p * 2;
                    const uint32_t gx = sGrid3s[((q3_w >> (p * 16)) & 0xFFu) | ((qh << (8 - l0)) & 0x100)];
                    const uint32_t gy = sGrid3s[((q3_w >> (p * 16 + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100)];
                    const uint2 m = sign_masks((signs_w >> ((l0 >> 1) * 8)) & 0xFFu);
                    sA[stage][ar][l0 + 0] = __vsub4(gx, 2u * (gx & m.x));
                    sA[stage][ar][l0 + 1] = __vsub4(gy, 2u * (gy & m.y));
                }
                if (ah == 0) {
                    const int sc = 1 + 2 * ((bq3->scales[iqs >> 2] >> ((iqs << 1) & 0x04)) & 0x0F);
                    sAd[stage][ar] = __half2float(bq3->d) * float(sc);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) sA[stage][ar][ah * 4 + i] = 0u;
                if (ah == 0) sAd[stage][ar] = 0.0f;
            }
        } else if constexpr (TYPE == GgmlType::IQ2_S) {
            if (gr < M) {
                const int kbx = kb >> 3;
                const int sub = kb & 7;
                const block_iq2_s* bq2 = reinterpret_cast<const block_iq2_s*>(W + size_t(gr) * w_row_bytes) + kbx;
                const uint32_t qs_w = uint32_t(get_int_b2(bq2->qs, sub));
                const int qh = bq2->qh[sub];
                const uint32_t signs_w = uint32_t(get_int_b2(bq2->qs, QK_K / 32 + sub));
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = ah * 2 + p;
                    const int l0 = idx * 2;
                    const uint32_t qbyte = (qs_w >> (idx * 8)) & 0xFFu;
                    const uint32_t sbyte = (signs_w >> (idx * 8)) & 0xFFu;
                    const uint2 gp = reinterpret_cast<const uint2*>(iq2s_grid)[qbyte | ((qh << (8 - l0)) & 0x300)];
                    const uint2 m = sign_masks(sbyte);
                    sA[stage][ar][l0 + 0] = (gp.x ^ m.x) + (m.x & 0x01010101u);
                    sA[stage][ar][l0 + 1] = (gp.y ^ m.y) + (m.y & 0x01010101u);
                }
                const uint8_t sc = bq2->scales[sub];
                const float dw = __half2float(bq2->d);
                if (ah == 0) sAd[stage][ar] = dw * (0.25f * float(sc & 0x0F) + 0.125f);
                else sAd1[stage][ar] = dw * (0.25f * float(sc >> 4) + 0.125f);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) sA[stage][ar][ah * 4 + i] = 0u;
                if (ah == 0) sAd[stage][ar] = 0.0f;
                else sAd1[stage][ar] = 0.0f;
            }
        }
    };

    load_stage(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(nxt, kb + 1);

        uint32_t a_reg[2][4];
        float ad0[2], ad1[2];
        float ad0_hi[2], ad1_hi[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wy + mi * 16 + g;
            const int r1 = r0 + 8;
            a_reg[mi][0] = sA[cur][r0][t];
            a_reg[mi][1] = sA[cur][r1][t];
            a_reg[mi][2] = sA[cur][r0][t + 4];
            a_reg[mi][3] = sA[cur][r1][t + 4];
            ad0[mi] = sAd[cur][r0];
            ad1[mi] = sAd[cur][r1];
            if constexpr (TYPE == GgmlType::IQ2_S) {
                ad0_hi[mi] = sAd1[cur][r0];
                ad1_hi[mi] = sAd1[cur][r1];
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int bc = wx + ni * 8 + g;
            const uint32_t b0 = sB[cur][bc][t];
            const uint32_t b1 = sB[cur][bc][t + 4];
            const float bd0 = sBd[cur][wx + ni * 8 + 2 * t];
            const float bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if constexpr (TYPE == GgmlType::IQ2_S) {
                    int o[4], z[4];
                    iq_mma16(o, int(a_reg[mi][0]), int(a_reg[mi][1]), int(b0));
                    iq_mma16(z, int(a_reg[mi][2]), int(a_reg[mi][3]), int(b1));
                    acc[mi][ni][0] = fmaf(fmaf(float(o[0]), ad0[mi], float(z[0]) * ad0_hi[mi]), bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(fmaf(float(o[1]), ad0[mi], float(z[1]) * ad0_hi[mi]), bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(fmaf(float(o[2]), ad1[mi], float(z[2]) * ad1_hi[mi]), bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(fmaf(float(o[3]), ad1[mi], float(z[3]) * ad1_hi[mi]), bd1, acc[mi][ni][3]);
                } else {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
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

template <int TYPE>
__global__ void __launch_bounds__(256)
nemo_tc_dense_128x64_soa_kernel(const void* __restrict__ W_void, int n_blk,
                                const uint32_t* __restrict__ Xq, const float* __restrict__ Xd,
                                float* __restrict__ Y, int M, int N) {
    constexpr bool IsIq2s = (TYPE == GgmlType::IQ2_S);
    constexpr bool IsIq3s = (TYPE == GgmlType::IQ3_S);
    constexpr bool IsQ80 = (TYPE == GgmlType::Q8_0);
    const int tm0 = blockIdx.x * 4;
    const int bm = tm0 * 32;
    const int bn = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 32;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 2;
    const int b_half = (tid & 3) * 2;
    const int a_tile = warp >> 1;
    const int a_ah = warp & 1;
    const int a_row = a_tile * 32 + lane;
    const int gr = bm + a_row;
    const bool valid_m = (gr < M);

    __shared__ uint32_t sA[2][128][9];
    __shared__ uint32_t sB[2][64][9];
    __shared__ float sAd[2][128];
    __shared__ float sAd1[IsIq2s ? 2 : 1][IsIq2s ? 128 : 1];
    __shared__ float sBd[2][64];
    __shared__ uint32_t sGrid3[(TYPE == GgmlType::IQ3_XXS) ? 256 : (IsIq3s ? 512 : 1)];
    __shared__ uint2 sGrid2[IsIq2s ? 1024 : 1];

    if constexpr (TYPE == GgmlType::IQ3_XXS) {
        sGrid3[tid] = iq3xxs_grid[tid];
        __syncthreads();
    } else if constexpr (IsIq3s) {
        sGrid3[tid] = iq3s_grid[tid];
        sGrid3[tid + 256] = iq3s_grid[tid + 256];
        __syncthreads();
    } else if constexpr (IsIq2s) {
        const auto* g2 = reinterpret_cast<const uint2*>(iq2s_grid);
#pragma unroll
        for (int i = 0; i < 4; ++i) sGrid2[tid + i * 256] = g2[tid + i * 256];
        __syncthreads();
    }

    float acc[2][4][4] = {};
    float dw_reg = 0.0f;

    auto load_d = [&](int kbx) {
        if constexpr (!IsQ80) {
            if (!valid_m) {
                dw_reg = 0.0f;
                return;
            }
            if constexpr (TYPE == GgmlType::IQ3_XXS) {
                const auto* W = static_cast<const Iq3Tile32*>(W_void);
                dw_reg = __half2float(__ushort_as_half(W[size_t(tm0 + a_tile) * n_blk + kbx].d[lane]));
            } else if constexpr (IsIq2s) {
                const auto* W = static_cast<const Iq2sTile32*>(W_void);
                dw_reg = __half2float(__ushort_as_half(W[size_t(tm0 + a_tile) * n_blk + kbx].d[lane]));
            } else if constexpr (IsIq3s) {
                const auto* W = static_cast<const Iq3sTile32*>(W_void);
                dw_reg = __half2float(__ushort_as_half(W[size_t(tm0 + a_tile) * n_blk + kbx].d[lane]));
            }
        }
    };

    auto load_stage = [&](int stage, int kbx, int sub) {
        const int kb = IsQ80 ? kbx : (kbx * 8 + sub);
        const int gc = bn + b_row;
        if (gc < N) {
            const uint32_t* xp = Xq + (size_t(kb) * N + gc) * 8 + b_half;
            sB[stage][b_row][b_half + 0] = xp[0];
            sB[stage][b_row][b_half + 1] = xp[1];
            if (b_half == 0) sBd[stage][b_row] = Xd[size_t(kb) * N + gc];
        } else {
            sB[stage][b_row][b_half + 0] = 0u;
            sB[stage][b_row][b_half + 1] = 0u;
            if (b_half == 0) sBd[stage][b_row] = 0.0f;
        }
        if (valid_m) {
            if constexpr (TYPE == GgmlType::IQ3_XXS) {
                const Iq3Tile32* tp = static_cast<const Iq3Tile32*>(W_void) + size_t(tm0 + a_tile) * n_blk + kbx;
                const uint2 qv = tp->qs[sub][lane];
                const uint32_t q3 = a_ah ? qv.y : qv.x;
                const uint32_t aux = tp->aux[sub][lane];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int l0 = a_ah * 4 + p * 2;
                    const uint32_t gx = sGrid3[(q3 >> (p * 16)) & 0xFFu];
                    const uint32_t gy = sGrid3[(q3 >> (p * 16 + 8)) & 0xFFu];
                    const uint2 m = ksign_masks((aux >> (7 * l0 / 2)) & 0x7F);
                    sA[stage][a_row][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
                    sA[stage][a_row][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
                }
                if (a_ah == 0) sAd[stage][a_row] = dw_reg * (0.5f * float(aux >> 28) + 0.25f);
            } else if constexpr (IsIq2s) {
                const Iq2sTile32* tp = static_cast<const Iq2sTile32*>(W_void) + size_t(tm0 + a_tile) * n_blk + kbx;
                const uint32_t qs_w = tp->qs[sub][lane];
                const uint32_t signs_w = tp->signs[sub][lane];
                const int qh = tp->qh[sub][lane];
                const uint8_t sc = tp->scales[sub][lane];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = a_ah * 2 + p;
                    const int l0 = idx * 2;
                    const uint32_t qbyte = (qs_w >> (idx * 8)) & 0xFFu;
                    const uint32_t sbyte = (signs_w >> (idx * 8)) & 0xFFu;
                    const uint2 gp = sGrid2[qbyte | ((qh << (8 - l0)) & 0x300)];
                    const uint2 m = sign_masks(sbyte);
                    sA[stage][a_row][l0 + 0] = (gp.x ^ m.x) + (m.x & 0x01010101u);
                    sA[stage][a_row][l0 + 1] = (gp.y ^ m.y) + (m.y & 0x01010101u);
                }
                if (a_ah == 0) sAd[stage][a_row] = dw_reg * (0.25f * float(sc & 0x0F) + 0.125f);
                else sAd1[stage][a_row] = dw_reg * (0.25f * float(sc >> 4) + 0.125f);
            } else if constexpr (IsIq3s) {
                const Iq3sTile32* tp = static_cast<const Iq3sTile32*>(W_void) + size_t(tm0 + a_tile) * n_blk + kbx;
                const uint2 qv = tp->qs[sub][lane];
                const uint32_t q3 = a_ah ? qv.y : qv.x;
                const uint32_t signs_w = tp->signs[sub][lane];
                const int qh = tp->qh[sub][lane];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int l0 = a_ah * 4 + p * 2;
                    const uint32_t gx = sGrid3[((q3 >> (p * 16)) & 0xFFu) | ((qh << (8 - l0)) & 0x100)];
                    const uint32_t gy = sGrid3[((q3 >> (p * 16 + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100)];
                    const uint2 m = sign_masks((signs_w >> ((l0 >> 1) * 8)) & 0xFFu);
                    sA[stage][a_row][l0 + 0] = __vsub4(gx, 2u * (gx & m.x));
                    sA[stage][a_row][l0 + 1] = __vsub4(gy, 2u * (gy & m.y));
                }
                if (a_ah == 0) {
                    const int sc = 1 + 2 * ((tp->scales[sub >> 1][lane] >> ((sub & 1) * 4)) & 0x0F);
                    sAd[stage][a_row] = dw_reg * float(sc);
                }
            } else if constexpr (IsQ80) {
                const Q80Tile32* tp = static_cast<const Q80Tile32*>(W_void) + size_t(tm0 + a_tile) * n_blk + kbx;
#pragma unroll
                for (int i = 0; i < 4; ++i) sA[stage][a_row][a_ah * 4 + i] = tp->qs[a_ah * 4 + i][lane];
                if (a_ah == 0) sAd[stage][a_row] = __half2float(__ushort_as_half(tp->d[lane]));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) sA[stage][a_row][a_ah * 4 + i] = 0u;
            if (a_ah == 0) sAd[stage][a_row] = 0.0f;
            else if constexpr (IsIq2s) sAd1[stage][a_row] = 0.0f;
        }
    };

    load_d(0);
    load_stage(0, 0, 0);
    __syncthreads();

    const int nb = IsQ80 ? n_blk : (n_blk * 8);
    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) {
            const int nkb = kb + 1;
            if constexpr (IsQ80) {
                load_stage(nxt, nkb, 0);
            } else {
                if ((nkb & 7) == 0) load_d(nkb >> 3);
                load_stage(nxt, nkb >> 3, nkb & 7);
            }
        }

        uint32_t a_reg[2][4];
        float ad0[2], ad1[2];
        float ad0_hi[2], ad1_hi[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wy + mi * 16 + g;
            const int r1 = r0 + 8;
            a_reg[mi][0] = sA[cur][r0][t];
            a_reg[mi][1] = sA[cur][r1][t];
            a_reg[mi][2] = sA[cur][r0][t + 4];
            a_reg[mi][3] = sA[cur][r1][t + 4];
            ad0[mi] = sAd[cur][r0];
            ad1[mi] = sAd[cur][r1];
            if constexpr (IsIq2s) {
                ad0_hi[mi] = sAd1[cur][r0];
                ad1_hi[mi] = sAd1[cur][r1];
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int bc = wx + ni * 8 + g;
            const uint32_t b0 = sB[cur][bc][t];
            const uint32_t b1 = sB[cur][bc][t + 4];
            const float bd0 = sBd[cur][wx + ni * 8 + 2 * t];
            const float bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if constexpr (IsIq2s) {
                    int o[4], z[4];
                    iq_mma16(o, int(a_reg[mi][0]), int(a_reg[mi][1]), int(b0));
                    iq_mma16(z, int(a_reg[mi][2]), int(a_reg[mi][3]), int(b1));
                    acc[mi][ni][0] = fmaf(fmaf(float(o[0]), ad0[mi], float(z[0]) * ad0_hi[mi]), bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(fmaf(float(o[1]), ad0[mi], float(z[1]) * ad0_hi[mi]), bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(fmaf(float(o[2]), ad1[mi], float(z[2]) * ad1_hi[mi]), bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(fmaf(float(o[3]), ad1[mi], float(z[3]) * ad1_hi[mi]), bd1, acc[mi][ni][3]);
                } else {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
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

__global__ void argmax_margin_kernel(const float* __restrict__ logits, int n_vocab,
                                     int32_t* __restrict__ out_idx, float* __restrict__ out_margin) {
    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = 0;
    for (int i = threadIdx.x; i < n_vocab; i += 256) {
        const float v = logits[i];
        if (v > v1) {
            v2 = v1;
            v1 = v;
            i1 = i;
        } else if (v > v2) {
            v2 = v;
        }
    }
    __shared__ float sv1[8], sv2[8];
    __shared__ int si1[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off);
        const int oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
        if (ov1 > v1) {
            v2 = fmaxf(v1, ov2);
            v1 = ov1;
            i1 = oi1;
        } else if (ov1 > v2 && oi1 != i1) {
            v2 = ov1;
        } else if (ov2 > v2) {
            v2 = ov2;
        }
    }
    if (lane == 0) {
        sv1[warp] = v1;
        sv2[warp] = v2;
        si1[warp] = i1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv1 = sv1[0], bv2 = sv2[0];
        int bi1 = si1[0];
        for (int w = 1; w < 8; ++w) {
            if (sv1[w] > bv1) {
                bv2 = fmaxf(bv1, sv2[w]);
                bv1 = sv1[w];
                bi1 = si1[w];
            } else if (sv1[w] > bv2 && si1[w] != bi1) {
                bv2 = sv1[w];
            } else if (sv2[w] > bv2) {
                bv2 = sv2[w];
            }
        }
        *out_idx = bi1;
        *out_margin = (bv2 > -INFINITY) ? (bv1 - bv2) : 100.0f;
    }
}

}   // namespace

void nemo_argmax_margin(const float* logits, int n_vocab, int32_t* out_idx, float* out_margin, void* stream) {
    argmax_margin_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, n_vocab, out_idx, out_margin);
    check("nemo_argmax_margin");
}

void nemo_repack_iq_soa(int type, const void* src, void* dst, int n_in, int n_out_pad, void* stream,
                        int n_out_orig) {
    if (n_out_orig < 0) n_out_orig = n_out_pad;
    if (n_in <= 0 || n_out_pad <= 0 || n_out_pad % 32 != 0 || n_out_orig <= 0 || n_out_orig > n_out_pad)
        refuse("nemo_repack_iq_soa: invalid dims (%d, %d, orig=%d)", n_in, n_out_pad, n_out_orig);
    const auto st = static_cast<cudaStream_t>(stream);
    if (type == GgmlType::Q8_0) {
        if (n_in % 32 != 0) refuse("nemo_repack_iq_soa: Q8_0 n_in %d %% 32 != 0", n_in);
        const int nb = n_in / 32;
        repack_q8_0_soa_kernel<<<dim3(nb, n_out_pad / 32), 256, 0, st>>>(
            static_cast<const uint8_t*>(src), static_cast<Q80Tile32*>(dst), nb, n_out_orig);
        check("nemo_repack_iq_soa/q8_0");
        return;
    }
    if (n_in % 256 != 0) refuse("nemo_repack_iq_soa: IQ n_in %d %% 256 != 0", n_in);
    const int nsb = n_in / 256;
    const dim3 grid(nsb, n_out_pad / 32);
    if (type == GgmlType::IQ3_XXS) {
        repack_iq3_xxs_soa_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(src),
                                                        static_cast<Iq3Tile32*>(dst), nsb, n_out_orig);
    } else if (type == GgmlType::IQ2_S) {
        repack_iq2_s_soa_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(src),
                                                      static_cast<Iq2sTile32*>(dst), nsb, n_out_orig);
    } else if (type == GgmlType::IQ3_S) {
        repack_iq3_s_soa_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(src),
                                                      static_cast<Iq3sTile32*>(dst), nsb, n_out_orig);
    } else {
        refuse("nemo_repack_iq_soa: unsupported type %d", type);
    }
    check("nemo_repack_iq_soa");
}

void nemo_repack_iq3_experts_inplace(uint8_t* base, int n_experts, size_t down_off, size_t blob_bytes, void* stream) {
    if (n_experts <= 0) return;
    const auto st = static_cast<cudaStream_t>(stream);
    // UP: 4096 x 768 -> 128 tiles, nsb=3 -> 9408 B smem
    repack_iq3_experts_inplace_kernel<3><<<dim3(4096 / 32, n_experts), 256, 32 * 3 * sizeof(block_iq3_xxs), st>>>(
        base, 0, blob_bytes);
    check("nemo_repack_iq3_experts_inplace/up");
    // DOWN: 768 x 4096 -> 24 tiles, nsb=16 -> 50176 B dynamic smem
    constexpr size_t dn_smem = 32 * 16 * sizeof(block_iq3_xxs);
    const cudaError_t ae = cudaFuncSetAttribute(repack_iq3_experts_inplace_kernel<16>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(dn_smem));
    if (ae != cudaSuccess) cuda_failed("nemo_repack_iq3_experts_inplace/attr: %s", cudaGetErrorString(ae));
    repack_iq3_experts_inplace_kernel<16><<<dim3(768 / 32, n_experts), 256, dn_smem, st>>>(
        base, down_off, blob_bytes);
    check("nemo_repack_iq3_experts_inplace/down");
}

namespace {

// Zero-overhead SOA tile for 32 rows x 1 MXFP4 block (exact 32 * 17 = 544 B, 16-byte aligned).
struct __align__(16) Mxfp4Tile32 {
    uint4 qs[32];    // 32 rows x 16 bytes of E2M1 nibble pairs (low: 0..15, high: 16..31)
    uint8_t e[32];   // 32 E8M0 shared scales
};
static_assert(sizeof(Mxfp4Tile32) == 32 * sizeof(block_mxfp4));

template <int NB>
__global__ void __launch_bounds__(256)
repack_mxfp4_experts_inplace_kernel(uint8_t* __restrict__ base, size_t mat_off, size_t blob_bytes) {
    extern __shared__ uint32_t words[];
    const int tm = blockIdx.x;
    const int e = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr size_t tile_bytes = size_t(32) * NB * sizeof(block_mxfp4);
    uint8_t* tp = base + size_t(e) * blob_bytes + mat_off + size_t(tm) * tile_bytes;

    // An odd shared row stride avoids a 32-way bank conflict for DOWN.
    // Both row lengths are multiples of eight bytes, so no vector spans rows.
    constexpr int row_words = NB * sizeof(block_mxfp4) / 4;
    for (int i = tid; i < tile_bytes / 8; i += 256) {
        const uint2 v = reinterpret_cast<const uint2*>(tp)[i];
        const int j = i * 2 + (i * 2) / row_words;
        words[j] = v.x;
        words[j + 1] = v.y;
    }
    __syncthreads();

    auto* out = reinterpret_cast<Mxfp4Tile32*>(tp);
    for (int idx = tid; idx < NB * 32; idx += 256) {
        const int kb = idx >> 5;
        const int r = idx & 31;
        // A 17-byte block spans exactly five words. The clamped shift
        // selects the high word when the exponent ends a word.
        const uint32_t* src = words + r * (row_words + 1) + (kb * 17 >> 2);
        const int shift = (kb & 3) * 8;
        out[kb].e[r] = uint8_t(src[0] >> shift);
        out[kb].qs[r] = make_uint4(
            __funnelshift_rc(src[0], src[1], shift + 8),
            __funnelshift_rc(src[1], src[2], shift + 8),
            __funnelshift_rc(src[2], src[3], shift + 8),
            __funnelshift_rc(src[3], src[4], shift + 8));
    }
}

template <int NC, class Q8Cols>
__device__ __forceinline__ void mxfp4_soa_dot(const Mxfp4Tile32* __restrict__ tp, int lane,
                                              const Q8Cols& xc, int kb, float acc[NC]) {
    const uint4 qv = tp->qs[lane];
    const float dw = e8m0_half(tp->e[lane]);
    const int2 v[4] = {
        get_int_from_table_16(int(qv.x), kvalues_mxfp4),
        get_int_from_table_16(int(qv.y), kvalues_mxfp4),
        get_int_from_table_16(int(qv.z), kvalues_mxfp4),
        get_int_from_table_16(int(qv.w), kvalues_mxfp4),
    };
    int sumi[NC] = {};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        int qlo[NC], qhi[NC];
        xc.u(kb, l, qlo);
        xc.u(kb, l + 4, qhi);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            sumi[c] = LAMINA_DP4A(v[l].x, qlo[c], sumi[c]);
            sumi[c] = LAMINA_DP4A(v[l].y, qhi[c], sumi[c]);
        }
    }
    float d8[NC];
    xc.scales(kb, d8);
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = fmaf(dw * d8[c], float(sumi[c]), acc[c]);
}

}   // namespace

void nemo_repack_mxfp4_experts_inplace(uint8_t* base, int n_experts, size_t down_off, size_t blob_bytes, void* stream) {
    if (n_experts <= 0) return;
    const auto st = static_cast<cudaStream_t>(stream);
    // Each of the 32 rows has one extra word of shared memory.
    constexpr size_t up_smem = 32 * (24 * sizeof(block_mxfp4) + sizeof(uint32_t));
    repack_mxfp4_experts_inplace_kernel<24><<<dim3(4096 / 32, n_experts), 256, up_smem, st>>>(
        base, 0, blob_bytes);
    check("nemo_repack_mxfp4_experts_inplace/up");
    // DOWN: 768 x 4096 -> 24 tiles, nb=128 -> 69760 B dynamic smem (< 99 KiB on sm_86 / sm_120)
    constexpr size_t dn_smem = 32 * (128 * sizeof(block_mxfp4) + sizeof(uint32_t));
    const cudaError_t ae = cudaFuncSetAttribute(repack_mxfp4_experts_inplace_kernel<128>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(dn_smem));
    if (ae != cudaSuccess) cuda_failed("nemo_repack_mxfp4_experts_inplace/attr: %s", cudaGetErrorString(ae));
    repack_mxfp4_experts_inplace_kernel<128><<<dim3(768 / 32, n_experts), 256, dn_smem, st>>>(
        base, down_off, blob_bytes);
    check("nemo_repack_mxfp4_experts_inplace/down");
}

void nemo_tc_pack_act(const float* x, void* packed, int width, int rows, bool relu2, void* stream) {
    if (width <= 0 || width % 32 != 0 || rows <= 0) refuse("nemo_tc_pack_act: invalid dimensions");
    const int nb = width / 32;
    auto* qs = static_cast<uint32_t*>(packed);
    auto* ds = reinterpret_cast<float*>(qs + size_t(nb) * rows * 8);
    const dim3 grid(nb, (rows + 7) / 8);
    if (relu2) nemo_tc_pack_act_kernel<true><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, qs, ds, nb, rows, 0, rows);
    else nemo_tc_pack_act_kernel<false><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, qs, ds, nb, rows, 0, rows);
    check("nemo_tc_pack_act");
}

void nemo_tc_pack_act_slice(const float* x, void* packed, int width, int rows, int dst_off, int total_rows,
                            bool relu2, void* stream) {
    if (width <= 0 || width % 32 != 0 || rows <= 0 || dst_off < 0 || dst_off + rows > total_rows)
        refuse("nemo_tc_pack_act_slice: invalid dimensions");
    const int nb = width / 32;
    auto* qs = static_cast<uint32_t*>(packed);
    auto* ds = reinterpret_cast<float*>(qs + size_t(nb) * total_rows * 8);
    const dim3 grid(nb, (rows + 7) / 8);
    if (relu2) nemo_tc_pack_act_kernel<true><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, qs, ds, nb, rows, dst_off, total_rows);
    else nemo_tc_pack_act_kernel<false><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, qs, ds, nb, rows, dst_off, total_rows);
    check("nemo_tc_pack_act_slice");
}

__global__ void __launch_bounds__(256)
nemo_tc_dense_128x128_q80_soa_kernel(const Q80Tile32* __restrict__ W, int n_blk,
                                     const uint32_t* __restrict__ Xq, const float* __restrict__ Xd,
                                     float* __restrict__ Y, int M, int N) {
    const int tm0 = blockIdx.x * 4;
    const int bm = tm0 * 32;
    const int bn = blockIdx.y * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 2) * 64;
    const int wx = (warp & 3) * 32;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int a_tile = warp >> 1;
    const int a_ah = warp & 1;
    const int a_row = a_tile * 32 + lane;
    const int br = tid >> 1;
    const int bh = (tid & 1) * 4;
    __shared__ uint32_t sA[2][128][9];
    __shared__ uint32_t sB[2][128][9];
    __shared__ float sAd[2][128];
    __shared__ float sBd[2][128];
    float acc[4][4][4] = {};

    auto ld = [&](int kb, uint4& xb, float& xbd, uint32_t& aq0, uint32_t& aq1, uint32_t& aq2, uint32_t& aq3, float& ad) {
        xb = *reinterpret_cast<const uint4*>(Xq + (size_t(kb) * N + bn + br) * 8 + bh);
        if (bh == 0) xbd = Xd[size_t(kb) * N + bn + br];
        const Q80Tile32* tp = W + size_t(tm0 + a_tile) * n_blk + kb;
        aq0 = tp->qs[a_ah * 4 + 0][lane];
        aq1 = tp->qs[a_ah * 4 + 1][lane];
        aq2 = tp->qs[a_ah * 4 + 2][lane];
        aq3 = tp->qs[a_ah * 4 + 3][lane];
        if (a_ah == 0) ad = __half2float(__ushort_as_half(tp->d[lane]));
    };
    auto stf = [&](int st, const uint4& xb, float xbd, uint32_t aq0, uint32_t aq1, uint32_t aq2, uint32_t aq3, float ad) {
        sB[st][br][bh + 0] = xb.x;
        sB[st][br][bh + 1] = xb.y;
        sB[st][br][bh + 2] = xb.z;
        sB[st][br][bh + 3] = xb.w;
        if (bh == 0) sBd[st][br] = xbd;
        sA[st][a_row][a_ah * 4 + 0] = aq0;
        sA[st][a_row][a_ah * 4 + 1] = aq1;
        sA[st][a_row][a_ah * 4 + 2] = aq2;
        sA[st][a_row][a_ah * 4 + 3] = aq3;
        if (a_ah == 0) sAd[st][a_row] = ad;
    };

    uint4 xb{};
    float xbd = 0.0f, ad = 0.0f;
    uint32_t aq0 = 0, aq1 = 0, aq2 = 0, aq3 = 0;
    ld(0, xb, xbd, aq0, aq1, aq2, aq3, ad);
    stf(0, xb, xbd, aq0, aq1, aq2, aq3, ad);
    __syncthreads();

    for (int kb = 0; kb < n_blk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_blk) ld(kb + 1, xb, xbd, aq0, aq1, aq2, aq3, ad);
        uint32_t a[4][4];
        float ad0[4], ad1[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = wy + mi * 16 + g;
            const int r1 = r0 + 8;
            a[mi][0] = sA[cur][r0][t];
            a[mi][1] = sA[cur][r1][t];
            a[mi][2] = sA[cur][r0][t + 4];
            a[mi][3] = sA[cur][r1][t + 4];
            ad0[mi] = sAd[cur][r0];
            ad1[mi] = sAd[cur][r1];
        }
        uint32_t b0[4], b1[4];
        float bd0[4], bd1[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int bc = wx + ni * 8 + g;
            b0[ni] = sB[cur][bc][t];
            b1[ni] = sB[cur][bc][t + 4];
            bd0[ni] = sBd[cur][wx + ni * 8 + 2 * t];
            bd1[ni] = sBd[cur][wx + ni * 8 + 2 * t + 1];
        }
        int dm[4][4][4] = {};
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                iq_mma32(dm[mi][ni], int(a[mi][0]), int(a[mi][1]), int(a[mi][2]), int(a[mi][3]),
                         int(b0[ni]), int(b1[ni]));
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] = fmaf(float(dm[mi][ni][0]), ad0[mi] * bd0[ni], acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(float(dm[mi][ni][1]), ad0[mi] * bd1[ni], acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(float(dm[mi][ni][2]), ad1[mi] * bd0[ni], acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(float(dm[mi][ni][3]), ad1[mi] * bd1[ni], acc[mi][ni][3]);
            }
        if (kb + 1 < n_blk) stf(nxt, xb, xbd, aq0, aq1, aq2, aq3, ad);
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = bm + wy + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wx + ni * 8 + 2 * t;
            Y[size_t(c0) * M + r0] = acc[mi][ni][0];
            Y[size_t(c0 + 1) * M + r0] = acc[mi][ni][1];
            Y[size_t(c0) * M + r1] = acc[mi][ni][2];
            Y[size_t(c0 + 1) * M + r1] = acc[mi][ni][3];
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_tc_dense_64x128_q80_soa_kernel(const Q80Tile32* __restrict__ W, int n_blk,
                                    const uint32_t* __restrict__ Xq, const float* __restrict__ Xd,
                                    float* __restrict__ Y, int M, int N) {
    const int tm0 = blockIdx.x * 2;
    const int bm = tm0 * 32;
    const int bn = blockIdx.y * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 2) * 32;
    const int wx = (warp & 3) * 32;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int a_tile = warp >> 2;
    const int a_ah = warp & 3;
    const int a_row = a_tile * 32 + lane;
    const int br = tid >> 1;
    const int bh = (tid & 1) * 4;
    __shared__ uint32_t sA[2][64][9];
    __shared__ uint32_t sB[2][128][9];
    __shared__ float sAd[2][64];
    __shared__ float sBd[2][128];
    float acc[2][4][4] = {};
    auto load_st = [&](int st, int kb) {
        const uint4 xb = *reinterpret_cast<const uint4*>(Xq + (size_t(kb) * N + bn + br) * 8 + bh);
        sB[st][br][bh + 0] = xb.x;
        sB[st][br][bh + 1] = xb.y;
        sB[st][br][bh + 2] = xb.z;
        sB[st][br][bh + 3] = xb.w;
        if (bh == 0) sBd[st][br] = Xd[size_t(kb) * N + bn + br];
        const Q80Tile32* tp = W + size_t(tm0 + a_tile) * n_blk + kb;
        sA[st][a_row][a_ah * 2 + 0] = tp->qs[a_ah * 2 + 0][lane];
        sA[st][a_row][a_ah * 2 + 1] = tp->qs[a_ah * 2 + 1][lane];
        if (a_ah == 0) sAd[st][a_row] = __half2float(__ushort_as_half(tp->d[lane]));
    };
    load_st(0, 0);
    __syncthreads();
    for (int kb = 0; kb < n_blk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_blk) load_st(nxt, kb + 1);
        uint32_t a[2][4];
        float ad0[2], ad1[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wy + mi * 16 + g;
            const int r1 = r0 + 8;
            a[mi][0] = sA[cur][r0][t];
            a[mi][1] = sA[cur][r1][t];
            a[mi][2] = sA[cur][r0][t + 4];
            a[mi][3] = sA[cur][r1][t + 4];
            ad0[mi] = sAd[cur][r0];
            ad1[mi] = sAd[cur][r1];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int bc = wx + ni * 8 + g;
            const uint32_t b0 = sB[cur][bc][t];
            const uint32_t b1 = sB[cur][bc][t + 4];
            const float bd0 = sBd[cur][wx + ni * 8 + 2 * t];
            const float bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int d[4];
                iq_mma32(d, int(a[mi][0]), int(a[mi][1]), int(a[mi][2]), int(a[mi][3]), int(b0), int(b1));
                acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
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
            Y[size_t(c0) * M + r0] = acc[mi][ni][0];
            Y[size_t(c0 + 1) * M + r0] = acc[mi][ni][1];
            Y[size_t(c0) * M + r1] = acc[mi][ni][2];
            Y[size_t(c0 + 1) * M + r1] = acc[mi][ni][3];
        }
    }
}

void nemo_tc_dense(int type, const void* weights, const void* packed, float* y, int width, int outputs,
                   int rows, void* stream, bool soa) {
    if (width <= 0 || width % 32 != 0 || outputs <= 0 || rows <= 0)
        refuse("nemo_tc_dense: invalid dimensions");
    if (type != GgmlType::Q8_0 && width % 256 != 0)
        refuse("nemo_tc_dense: IQ width must be multiple of 256");
    const int nb = width / 32;
    const size_t stride = iq_row_bytes(type, width);
    const auto* qs = static_cast<const uint32_t*>(packed);
    const auto* ds = reinterpret_cast<const float*>(qs + size_t(nb) * rows * 8);
    const dim3 grid((outputs + 127) / 128, (rows + 63) / 64);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const uint8_t*>(weights);
    switch (type) {
        case GgmlType::IQ3_XXS:
            if (soa) nemo_tc_dense_128x64_soa_kernel<GgmlType::IQ3_XXS><<<grid, 256, 0, st>>>(w, width / 256, qs, ds, y, outputs, rows);
            else nemo_tc_dense_128x64_kernel<GgmlType::IQ3_XXS><<<grid, 256, 0, st>>>(w, stride, qs, ds, y, nb, outputs, rows);
            break;
        case GgmlType::IQ2_S:
            if (soa) nemo_tc_dense_128x64_soa_kernel<GgmlType::IQ2_S><<<grid, 256, 0, st>>>(w, width / 256, qs, ds, y, outputs, rows);
            else nemo_tc_dense_128x64_kernel<GgmlType::IQ2_S><<<grid, 256, 0, st>>>(w, stride, qs, ds, y, nb, outputs, rows);
            break;
        case GgmlType::IQ3_S:
            if (soa) nemo_tc_dense_128x64_soa_kernel<GgmlType::IQ3_S><<<grid, 256, 0, st>>>(w, width / 256, qs, ds, y, outputs, rows);
            else nemo_tc_dense_128x64_kernel<GgmlType::IQ3_S><<<grid, 256, 0, st>>>(w, stride, qs, ds, y, nb, outputs, rows);
            break;
        case GgmlType::Q8_0:
            if (soa && outputs >= 4096 && rows >= 512 && (outputs % 128 == 0) && (rows % 128 == 0))
                nemo_tc_dense_128x128_q80_soa_kernel<<<dim3(outputs / 128, rows / 128), 256, 0, st>>>(
                    reinterpret_cast<const Q80Tile32*>(w), nb, qs, ds, y, outputs, rows);
            else if (soa && outputs >= 1024 && rows >= 512 && (outputs % 64 == 0) && (rows % 128 == 0))
                nemo_tc_dense_64x128_q80_soa_kernel<<<dim3(outputs / 64, rows / 128), 256, 0, st>>>(
                    reinterpret_cast<const Q80Tile32*>(w), nb, qs, ds, y, outputs, rows);
            else if (soa) nemo_tc_dense_128x64_soa_kernel<GgmlType::Q8_0><<<grid, 256, 0, st>>>(w, nb, qs, ds, y, outputs, rows);
            else nemo_tc_dense_128x64_kernel<GgmlType::Q8_0><<<grid, 256, 0, st>>>(w, stride, qs, ds, y, nb, outputs, rows);
            break;
        default:
            refuse("nemo_tc_dense: unsupported type %d", type);
    }
    check("nemo_tc_dense");
}

namespace {

__global__ void __launch_bounds__(256)
nemo_tc_moe_up_iq3_xxs_kernel(const NemoTcMoETile* __restrict__ tiles, const int32_t* __restrict__ tok_ids,
                              const uint32_t* __restrict__ Xq, const float* __restrict__ Xd, int n_tok,
                              uint32_t* __restrict__ Hq, float* __restrict__ Hd, int total_rows) {
    constexpr int nsb = 768 / 256;
    constexpr int nb = 768 / 32;
    constexpr size_t w_row_bytes = nsb * sizeof(block_iq3_xxs);

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int bm = blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 16;

    union Smem {
#if __CUDA_ARCH__ < 1000
        struct {
            uint16_t sW[128][50];
            uint32_t sA[128][9];
            uint32_t sB[32][9];
            float sAd[128];
            float sBd[32];
            uint32_t sGrid[256];
        } mma;
#else
        struct {
            uint32_t sA[2][128][9];
            uint32_t sB[2][32][9];
            float sAd[2][128];
            float sBd[2][32];
        } mma;
#endif
        struct {
            float out[16][128];
            block_q8_1 tmp[8];
        } epi;
    };
    __shared__ Smem smem;
    __shared__ int32_t s_tok[32];

#if __CUDA_ARCH__ < 1000
    smem.mma.sGrid[tid] = iq3xxs_grid[tid];
#endif
    if (tid < 32) s_tok[tid] = (tid < tile.count) ? tok_ids[tile.row_off + tid] : -1;
    __syncthreads();

    float acc[2][2][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 3;
    const int b_w = tid & 7;
    const int ar = tid >> 1;
    const int ah = tid & 1;

#if __CUDA_ARCH__ < 1000
    // sm_86 (RTX 3080 Ti): coalesced 1-warp-per-row superblock loader into smem (3x faster!)
    for (int kbx = 0; kbx < nsb; ++kbx) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = warp * 16 + i;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(
                tile.w + size_t(bm + row) * w_row_bytes + size_t(kbx) * sizeof(block_iq3_xxs));
            smem.mma.sW[row][lane] = src[lane];
            if (lane < 17) smem.mma.sW[row][32 + lane] = src[32 + lane];
        }
        __syncthreads();
        const float dw = __half2float(__ushort_as_half(smem.mma.sW[ar][0]));
        for (int sub = 0; sub < 8; ++sub) {
            const int kb = kbx * 8 + sub;
            const int gc = s_tok[b_row];
            if (gc >= 0) {
                smem.mma.sB[b_row][b_w] = Xq[(size_t(kb) * n_tok + gc) * 8 + b_w];
                if (b_w == 0) smem.mma.sBd[b_row] = Xd[size_t(kb) * n_tok + gc];
            } else {
                smem.mma.sB[b_row][b_w] = 0u;
                if (b_w == 0) smem.mma.sBd[b_row] = 0.0f;
            }
            const int q_off = 1 + (sub * 2 + ah) * 2;
            const uint32_t q3_w = uint32_t(smem.mma.sW[ar][q_off]) | (uint32_t(smem.mma.sW[ar][q_off + 1]) << 16);
            const int a_off = 1 + (QK_K / 16 + sub) * 2;
            const uint32_t aux32 = uint32_t(smem.mma.sW[ar][a_off]) | (uint32_t(smem.mma.sW[ar][a_off + 1]) << 16);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l0 = ah * 4 + p * 2;
                const uint32_t gx = smem.mma.sGrid[(q3_w >> (p * 16)) & 0xFFu];
                const uint32_t gy = smem.mma.sGrid[(q3_w >> (p * 16 + 8)) & 0xFFu];
                const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
                smem.mma.sA[ar][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
                smem.mma.sA[ar][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
            }
            if (ah == 0) smem.mma.sAd[ar] = dw * (0.5f * float(aux32 >> 28) + 0.25f);
            __syncthreads();

            if (wx < tile.count) {
                uint32_t a_reg[2][4];
                float ad0[2], ad1[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r0 = wy + mi * 16 + g;
                    const int r1 = r0 + 8;
                    a_reg[mi][0] = smem.mma.sA[r0][t];
                    a_reg[mi][1] = smem.mma.sA[r1][t];
                    a_reg[mi][2] = smem.mma.sA[r0][t + 4];
                    a_reg[mi][3] = smem.mma.sA[r1][t + 4];
                    ad0[mi] = smem.mma.sAd[r0];
                    ad1[mi] = smem.mma.sAd[r1];
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    if (wx + ni * 8 >= tile.count) break;
                    const int bc = wx + ni * 8 + g;
                    const uint32_t b0 = smem.mma.sB[bc][t];
                    const uint32_t b1 = smem.mma.sB[bc][t + 4];
                    const float bd0 = smem.mma.sBd[wx + ni * 8 + 2 * t];
                    const float bd1 = smem.mma.sBd[wx + ni * 8 + 2 * t + 1];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d[4];
                        iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                                 int(b0), int(b1));
                        acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    auto load_stage = [&](int stage, int kb) {
        const int gc = s_tok[b_row];
        if (gc >= 0) {
            smem.mma.sB[stage][b_row][b_w] = Xq[(size_t(kb) * n_tok + gc) * 8 + b_w];
            if (b_w == 0) smem.mma.sBd[stage][b_row] = Xd[size_t(kb) * n_tok + gc];
        } else {
            smem.mma.sB[stage][b_row][b_w] = 0u;
            if (b_w == 0) smem.mma.sBd[stage][b_row] = 0.0f;
        }
        const int gr = bm + ar;
        const int kbx = kb >> 3;
        const int iqs = (kb & 7) * 2;
        const block_iq3_xxs* bq3 = reinterpret_cast<const block_iq3_xxs*>(tile.w + size_t(gr) * w_row_bytes) + kbx;
        const uint32_t q3_w = uint32_t(get_int_b2(bq3->qs, iqs + ah));
        const uint32_t aux_even = (ah == 0) ? uint32_t(get_int_b2(bq3->qs, QK_K / 16 + (iqs >> 1))) : 0u;
        const uint32_t aux32 = __shfl_sync(0xffffffffu, aux_even, lane & ~1);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = ah * 4 + p * 2;
            const uint32_t gx = iq3xxs_grid[(q3_w >> (p * 16)) & 0xFFu];
            const uint32_t gy = iq3xxs_grid[(q3_w >> (p * 16 + 8)) & 0xFFu];
            const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
            smem.mma.sA[stage][ar][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
            smem.mma.sA[stage][ar][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
        }
        if (ah == 0) {
            const float ls = float(aux32 >> 28);
            smem.mma.sAd[stage][ar] = __half2float(bq3->d) * (0.5f * ls + 0.25f);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(nxt, kb + 1);

        if (wx < tile.count) {
            uint32_t a_reg[2][4];
            float ad0[2], ad1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a_reg[mi][0] = smem.mma.sA[cur][r0][t];
                a_reg[mi][1] = smem.mma.sA[cur][r1][t];
                a_reg[mi][2] = smem.mma.sA[cur][r0][t + 4];
                a_reg[mi][3] = smem.mma.sA[cur][r1][t + 4];
                ad0[mi] = smem.mma.sAd[cur][r0];
                ad1[mi] = smem.mma.sAd[cur][r1];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (wx + ni * 8 >= tile.count) break;
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = smem.mma.sB[cur][bc][t];
                const uint32_t b1 = smem.mma.sB[cur][bc][t + 4];
                const float bd0 = smem.mma.sBd[cur][wx + ni * 8 + 2 * t];
                const float bd1 = smem.mma.sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }
#endif

    // Fused clamped_relu2 + Q8_1 TC-pack epilogue (two 16-row passes over 128 channels = 4 blocks).
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1 && tile.count <= 16) break;
        if ((warp & 1) == half) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int lc0 = ni * 8 + 2 * t;
                    const int lc1 = lc0 + 1;
                    smem.epi.out[lc0][r0] = nemo_clamped_relu2_val(acc[mi][ni][0]);
                    smem.epi.out[lc1][r0] = nemo_clamped_relu2_val(acc[mi][ni][1]);
                    smem.epi.out[lc0][r1] = nemo_clamped_relu2_val(acc[mi][ni][2]);
                    smem.epi.out[lc1][r1] = nemo_clamped_relu2_val(acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int task = it * 8 + warp;
            const int lr = task >> 2;
            const int blk = task & 3;
            const int c = half * 16 + lr;
            if (c < tile.count) {
                const float v = smem.epi.out[lr][blk * 32 + lane];
                const Q81Code code = q8_1_warp_block(v, [&] { return smem.epi.tmp + warp; }, lane, lane == 0);
                __syncwarp();
                const int kb_out = (bm >> 5) + blk;
                const int out_row = tile.row_off + c;
                if (lane < 8)
                    Hq[(size_t(kb_out) * total_rows + out_row) * 8 + lane] = get_int_b4(smem.epi.tmp[warp].qs, lane);
                if (lane == 0) Hd[size_t(kb_out) * total_rows + out_row] = __low2float(code.ds);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
nemo_tc_moe_down_iq3_xxs_kernel(const NemoTcMoETile* __restrict__ tiles, const int32_t* __restrict__ dst_ids,
                                const uint32_t* __restrict__ Hq, const float* __restrict__ Hd, int total_rows,
                                float* __restrict__ dst) {
    constexpr int nsb = 4096 / 256;
    constexpr int nb = 4096 / 32;
    constexpr size_t w_row_bytes = nsb * sizeof(block_iq3_xxs);

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int bm = blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 16;

    __shared__ int32_t s_dst[32];
    if (tid < 32) s_dst[tid] = (tid < tile.count) ? dst_ids[tile.row_off + tid] : -1;

    float acc[2][2][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 3;
    const int b_w = tid & 7;
    const int ar = tid >> 1;
    const int ah = tid & 1;

#if __CUDA_ARCH__ < 1000
    __shared__ uint16_t sW[128][50];
    __shared__ uint32_t sA[128][9];
    __shared__ uint32_t sB[32][9];
    __shared__ float sAd[128];
    __shared__ float sBd[32];
    __shared__ uint32_t sGrid[256];

    sGrid[tid] = iq3xxs_grid[tid];
    __syncthreads();

    for (int kbx = 0; kbx < nsb; ++kbx) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = warp * 16 + i;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(
                tile.w + size_t(bm + row) * w_row_bytes + size_t(kbx) * sizeof(block_iq3_xxs));
            sW[row][lane] = src[lane];
            if (lane < 17) sW[row][32 + lane] = src[32 + lane];
        }
        __syncthreads();
        const float dw = __half2float(__ushort_as_half(sW[ar][0]));
        for (int sub = 0; sub < 8; ++sub) {
            const int kb = kbx * 8 + sub;
            if (b_row < tile.count) {
                const int r_in = tile.row_off + b_row;
                sB[b_row][b_w] = Hq[(size_t(kb) * total_rows + r_in) * 8 + b_w];
                if (b_w == 0) sBd[b_row] = Hd[size_t(kb) * total_rows + r_in];
            } else {
                sB[b_row][b_w] = 0u;
                if (b_w == 0) sBd[b_row] = 0.0f;
            }
            const int q_off = 1 + (sub * 2 + ah) * 2;
            const uint32_t q3_w = uint32_t(sW[ar][q_off]) | (uint32_t(sW[ar][q_off + 1]) << 16);
            const int a_off = 1 + (QK_K / 16 + sub) * 2;
            const uint32_t aux32 = uint32_t(sW[ar][a_off]) | (uint32_t(sW[ar][a_off + 1]) << 16);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int l0 = ah * 4 + p * 2;
                const uint32_t gx = sGrid[(q3_w >> (p * 16)) & 0xFFu];
                const uint32_t gy = sGrid[(q3_w >> (p * 16 + 8)) & 0xFFu];
                const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
                sA[ar][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
                sA[ar][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
            }
            if (ah == 0) sAd[ar] = dw * (0.5f * float(aux32 >> 28) + 0.25f);
            __syncthreads();

            if (wx < tile.count) {
                uint32_t a_reg[2][4];
                float ad0[2], ad1[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r0 = wy + mi * 16 + g;
                    const int r1 = r0 + 8;
                    a_reg[mi][0] = sA[r0][t];
                    a_reg[mi][1] = sA[r1][t];
                    a_reg[mi][2] = sA[r0][t + 4];
                    a_reg[mi][3] = sA[r1][t + 4];
                    ad0[mi] = sAd[r0];
                    ad1[mi] = sAd[r1];
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    if (wx + ni * 8 >= tile.count) break;
                    const int bc = wx + ni * 8 + g;
                    const uint32_t b0 = sB[bc][t];
                    const uint32_t b1 = sB[bc][t + 4];
                    const float bd0 = sBd[wx + ni * 8 + 2 * t];
                    const float bd1 = sBd[wx + ni * 8 + 2 * t + 1];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d[4];
                        iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                                 int(b0), int(b1));
                        acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    __shared__ uint32_t sA[2][128][9];
    __shared__ uint32_t sB[2][32][9];
    __shared__ float sAd[2][128];
    __shared__ float sBd[2][32];
    __syncthreads();

    auto load_stage = [&](int stage, int kb) {
        if (b_row < tile.count) {
            const int r_in = tile.row_off + b_row;
            sB[stage][b_row][b_w] = Hq[(size_t(kb) * total_rows + r_in) * 8 + b_w];
            if (b_w == 0) sBd[stage][b_row] = Hd[size_t(kb) * total_rows + r_in];
        } else {
            sB[stage][b_row][b_w] = 0u;
            if (b_w == 0) sBd[stage][b_row] = 0.0f;
        }
        const int gr = bm + ar;
        const int kbx = kb >> 3;
        const int iqs = (kb & 7) * 2;
        const block_iq3_xxs* bq3 = reinterpret_cast<const block_iq3_xxs*>(tile.w + size_t(gr) * w_row_bytes) + kbx;
        const uint32_t q3_w = uint32_t(get_int_b2(bq3->qs, iqs + ah));
        const uint32_t aux_even = (ah == 0) ? uint32_t(get_int_b2(bq3->qs, QK_K / 16 + (iqs >> 1))) : 0u;
        const uint32_t aux32 = __shfl_sync(0xffffffffu, aux_even, lane & ~1);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = ah * 4 + p * 2;
            const uint32_t gx = iq3xxs_grid[(q3_w >> (p * 16)) & 0xFFu];
            const uint32_t gy = iq3xxs_grid[(q3_w >> (p * 16 + 8)) & 0xFFu];
            const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
            sA[stage][ar][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
            sA[stage][ar][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
        }
        if (ah == 0) {
            const float ls = float(aux32 >> 28);
            sAd[stage][ar] = __half2float(bq3->d) * (0.5f * ls + 0.25f);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(nxt, kb + 1);

        if (wx < tile.count) {
            uint32_t a_reg[2][4];
            float ad0[2], ad1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a_reg[mi][0] = sA[cur][r0][t];
                a_reg[mi][1] = sA[cur][r1][t];
                a_reg[mi][2] = sA[cur][r0][t + 4];
                a_reg[mi][3] = sA[cur][r1][t + 4];
                ad0[mi] = sAd[cur][r0];
                ad1[mi] = sAd[cur][r1];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (wx + ni * 8 >= tile.count) break;
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = sB[cur][bc][t];
                const uint32_t b1 = sB[cur][bc][t + 4];
                const float bd0 = sBd[cur][wx + ni * 8 + 2 * t];
                const float bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }
#endif

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wy + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int lc0 = wx + ni * 8 + 2 * t;
            const int lc1 = lc0 + 1;
            if (lc0 < tile.count) {
                const int d0 = s_dst[lc0];
                dst[size_t(d0) * 768 + r0] = acc[mi][ni][0];
                dst[size_t(d0) * 768 + r1] = acc[mi][ni][2];
            }
            if (lc1 < tile.count) {
                const int d1 = s_dst[lc1];
                dst[size_t(d1) * 768 + r0] = acc[mi][ni][1];
                dst[size_t(d1) * 768 + r1] = acc[mi][ni][3];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_tc_moe_up_iq3_xxs_soa_kernel(const NemoTcMoETile* __restrict__ tiles, const int32_t* __restrict__ tok_ids,
                                  const uint32_t* __restrict__ Xq, const float* __restrict__ Xd, int n_tok,
                                  uint32_t* __restrict__ Hq, float* __restrict__ Hd, int total_rows) {
    constexpr int nsb = 768 / 256;
    constexpr int nb = 768 / 32;

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int tm0 = blockIdx.x * 4;
    const int bm = tm0 * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 16;

    union Smem {
        struct {
            uint32_t sA[2][128][9];
            uint32_t sB[2][32][9];
            float sAd[2][128];
            float sBd[2][32];
            uint32_t sGrid[256];
        } mma;
        struct {
            float out[16][128];
            block_q8_1 tmp[8];
        } epi;
    };
    __shared__ Smem smem;
    __shared__ int32_t s_tok[32];

    smem.mma.sGrid[tid] = iq3xxs_grid[tid];
    if (tid < 32) s_tok[tid] = (tid < tile.count) ? tok_ids[tile.row_off + tid] : -1;
    __syncthreads();

    float acc[2][2][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 3;
    const int b_w = tid & 7;
    const int a_tile = warp >> 1;
    const int a_ah = warp & 1;
    const int a_row = a_tile * 32 + lane;
    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(tile.w);

    float dw_reg = 0.0f;
    auto load_d = [&](int kbx) {
        dw_reg = __half2float(__ushort_as_half(W[size_t(tm0 + a_tile) * nsb + kbx].d[lane]));
    };
    auto load_stage = [&](int stage, int kbx, int sub) {
        const int kb = kbx * 8 + sub;
        const int gc = s_tok[b_row];
        if (gc >= 0) {
            smem.mma.sB[stage][b_row][b_w] = Xq[(size_t(kb) * n_tok + gc) * 8 + b_w];
            if (b_w == 0) smem.mma.sBd[stage][b_row] = Xd[size_t(kb) * n_tok + gc];
        } else {
            smem.mma.sB[stage][b_row][b_w] = 0u;
            if (b_w == 0) smem.mma.sBd[stage][b_row] = 0.0f;
        }
        const Iq3Tile32* tp = W + size_t(tm0 + a_tile) * nsb + kbx;
        const uint2 qv = tp->qs[sub][lane];
        const uint32_t q3 = a_ah ? qv.y : qv.x;
        const uint32_t aux = tp->aux[sub][lane];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = a_ah * 4 + p * 2;
            const uint32_t gx = smem.mma.sGrid[(q3 >> (p * 16)) & 0xFFu];
            const uint32_t gy = smem.mma.sGrid[(q3 >> (p * 16 + 8)) & 0xFFu];
            const uint2 m = ksign_masks((aux >> (7 * l0 / 2)) & 0x7F);
            smem.mma.sA[stage][a_row][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
            smem.mma.sA[stage][a_row][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
        }
        if (a_ah == 0) smem.mma.sAd[stage][a_row] = dw_reg * (0.5f * float(aux >> 28) + 0.25f);
    };

    load_d(0);
    load_stage(0, 0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) {
            const int nkb = kb + 1;
            if ((nkb & 7) == 0) load_d(nkb >> 3);
            load_stage(nxt, nkb >> 3, nkb & 7);
        }
        if (wx < tile.count) {
            uint32_t a_reg[2][4];
            float ad0[2], ad1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a_reg[mi][0] = smem.mma.sA[cur][r0][t];
                a_reg[mi][1] = smem.mma.sA[cur][r1][t];
                a_reg[mi][2] = smem.mma.sA[cur][r0][t + 4];
                a_reg[mi][3] = smem.mma.sA[cur][r1][t + 4];
                ad0[mi] = smem.mma.sAd[cur][r0];
                ad1[mi] = smem.mma.sAd[cur][r1];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (wx + ni * 8 >= tile.count) break;
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = smem.mma.sB[cur][bc][t];
                const uint32_t b1 = smem.mma.sB[cur][bc][t + 4];
                const float bd0 = smem.mma.sBd[cur][wx + ni * 8 + 2 * t];
                const float bd1 = smem.mma.sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1 && tile.count <= 16) break;
        if ((warp & 1) == half) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int lc0 = ni * 8 + 2 * t;
                    const int lc1 = lc0 + 1;
                    smem.epi.out[lc0][r0] = nemo_clamped_relu2_val(acc[mi][ni][0]);
                    smem.epi.out[lc1][r0] = nemo_clamped_relu2_val(acc[mi][ni][1]);
                    smem.epi.out[lc0][r1] = nemo_clamped_relu2_val(acc[mi][ni][2]);
                    smem.epi.out[lc1][r1] = nemo_clamped_relu2_val(acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int task = it * 8 + warp;
            const int lr = task >> 2;
            const int blk = task & 3;
            const int c = half * 16 + lr;
            if (c < tile.count) {
                const float v = smem.epi.out[lr][blk * 32 + lane];
                const Q81Code code = q8_1_warp_block(v, [&] { return smem.epi.tmp + warp; }, lane, lane == 0);
                __syncwarp();
                const int kb_out = (bm >> 5) + blk;
                const int out_row = tile.row_off + c;
                if (lane < 8)
                    Hq[(size_t(kb_out) * total_rows + out_row) * 8 + lane] = get_int_b4(smem.epi.tmp[warp].qs, lane);
                if (lane == 0) Hd[size_t(kb_out) * total_rows + out_row] = __low2float(code.ds);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
nemo_tc_moe_down_iq3_xxs_soa_kernel(const NemoTcMoETile* __restrict__ tiles, const int32_t* __restrict__ dst_ids,
                                    const uint32_t* __restrict__ Hq, const float* __restrict__ Hd, int total_rows,
                                    float* __restrict__ dst) {
    constexpr int nsb = 4096 / 256;
    constexpr int nb = 4096 / 32;

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int tm0 = blockIdx.x * 4;
    const int bm = tm0 * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 16;

    __shared__ uint32_t sA[2][128][9];
    __shared__ uint32_t sB[2][32][9];
    __shared__ float sAd[2][128];
    __shared__ float sBd[2][32];
    __shared__ uint32_t sGrid[256];
    __shared__ int32_t s_dst[32];

    sGrid[tid] = iq3xxs_grid[tid];
    if (tid < 32) s_dst[tid] = (tid < tile.count) ? dst_ids[tile.row_off + tid] : -1;
    __syncthreads();

    float acc[2][2][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 3;
    const int b_w = tid & 7;
    const int a_tile = warp >> 1;
    const int a_ah = warp & 1;
    const int a_row = a_tile * 32 + lane;
    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(tile.w);

    float dw_reg = 0.0f;
    auto load_d = [&](int kbx) {
        dw_reg = __half2float(__ushort_as_half(W[size_t(tm0 + a_tile) * nsb + kbx].d[lane]));
    };
    auto load_stage = [&](int stage, int kbx, int sub) {
        const int kb = kbx * 8 + sub;
        if (b_row < tile.count) {
            const int r_in = tile.row_off + b_row;
            sB[stage][b_row][b_w] = Hq[(size_t(kb) * total_rows + r_in) * 8 + b_w];
            if (b_w == 0) sBd[stage][b_row] = Hd[size_t(kb) * total_rows + r_in];
        } else {
            sB[stage][b_row][b_w] = 0u;
            if (b_w == 0) sBd[stage][b_row] = 0.0f;
        }
        const Iq3Tile32* tp = W + size_t(tm0 + a_tile) * nsb + kbx;
        const uint2 qv = tp->qs[sub][lane];
        const uint32_t q3 = a_ah ? qv.y : qv.x;
        const uint32_t aux = tp->aux[sub][lane];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = a_ah * 4 + p * 2;
            const uint32_t gx = sGrid[(q3 >> (p * 16)) & 0xFFu];
            const uint32_t gy = sGrid[(q3 >> (p * 16 + 8)) & 0xFFu];
            const uint2 m = ksign_masks((aux >> (7 * l0 / 2)) & 0x7F);
            sA[stage][a_row][l0 + 0] = (gx ^ m.x) + (m.x & 0x01010101u);
            sA[stage][a_row][l0 + 1] = (gy ^ m.y) + (m.y & 0x01010101u);
        }
        if (a_ah == 0) sAd[stage][a_row] = dw_reg * (0.5f * float(aux >> 28) + 0.25f);
    };

    load_d(0);
    load_stage(0, 0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) {
            const int nkb = kb + 1;
            if ((nkb & 7) == 0) load_d(nkb >> 3);
            load_stage(nxt, nkb >> 3, nkb & 7);
        }
        if (wx < tile.count) {
            uint32_t a_reg[2][4];
            float ad0[2], ad1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a_reg[mi][0] = sA[cur][r0][t];
                a_reg[mi][1] = sA[cur][r1][t];
                a_reg[mi][2] = sA[cur][r0][t + 4];
                a_reg[mi][3] = sA[cur][r1][t + 4];
                ad0[mi] = sAd[cur][r0];
                ad1[mi] = sAd[cur][r1];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (wx + ni * 8 >= tile.count) break;
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = sB[cur][bc][t];
                const uint32_t b1 = sB[cur][bc][t + 4];
                const float bd0 = sBd[cur][wx + ni * 8 + 2 * t];
                const float bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wy + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int lc0 = wx + ni * 8 + 2 * t;
            const int lc1 = lc0 + 1;
            if (lc0 < tile.count) {
                const int d0 = s_dst[lc0];
                dst[size_t(d0) * 768 + r0] = acc[mi][ni][0];
                dst[size_t(d0) * 768 + r1] = acc[mi][ni][2];
            }
            if (lc1 < tile.count) {
                const int d1 = s_dst[lc1];
                dst[size_t(d1) * 768 + r0] = acc[mi][ni][1];
                dst[size_t(d1) * 768 + r1] = acc[mi][ni][3];
            }
        }
    }
}

}   // namespace

void nemo_tc_moe_up_iq3_xxs(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                            const void* lat_packed, int n_tok, void* hid_packed, int total_rows,
                            void* stream, bool soa) {
    if (ntiles <= 0 || total_rows <= 0) return;
    const auto* xq = static_cast<const uint32_t*>(lat_packed);
    const auto* xd = reinterpret_cast<const float*>(xq + size_t(768 / 32) * n_tok * 8);
    auto* hq = static_cast<uint32_t*>(hid_packed);
    auto* hd = reinterpret_cast<float*>(hq + size_t(4096 / 32) * total_rows * 8);
    if (soa) {
        nemo_tc_moe_up_iq3_xxs_soa_kernel<<<dim3(4096 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            tiles, tok_ids, xq, xd, n_tok, hq, hd, total_rows);
    } else {
        nemo_tc_moe_up_iq3_xxs_kernel<<<dim3(4096 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            tiles, tok_ids, xq, xd, n_tok, hq, hd, total_rows);
    }
    check("nemo_tc_moe_up_iq3_xxs");
}

void nemo_tc_moe_down_iq3_xxs(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                              const void* hid_packed, int total_rows, float* dst, void* stream, bool soa) {
    if (ntiles <= 0 || total_rows <= 0) return;
    const auto* hq = static_cast<const uint32_t*>(hid_packed);
    const auto* hd = reinterpret_cast<const float*>(hq + size_t(4096 / 32) * total_rows * 8);
    if (soa) {
        nemo_tc_moe_down_iq3_xxs_soa_kernel<<<dim3(768 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            tiles, dst_ids, hq, hd, total_rows, dst);
    } else {
        nemo_tc_moe_down_iq3_xxs_kernel<<<dim3(768 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            tiles, dst_ids, hq, hd, total_rows, dst);
    }
    check("nemo_tc_moe_down_iq3_xxs");
}

namespace {

__global__ void __launch_bounds__(256)
nemo_tc_moe_up_mxfp4_soa_kernel(const NemoTcMoETile* __restrict__ tiles, const int32_t* __restrict__ tok_ids,
                                const uint32_t* __restrict__ Xq, const float* __restrict__ Xd, int n_tok,
                                uint32_t* __restrict__ Hq, float* __restrict__ Hd, int total_rows) {
    constexpr int nb = 768 / 32;

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int tm0 = blockIdx.x * 4;
    const int bm = tm0 * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 16;

    union Smem {
        struct {
            uint32_t sA[2][128][9];
            uint32_t sB[2][32][9];
            float sAd[2][128];
            float sBd[2][32];
        } mma;
        struct {
            float out[16][128];
            block_q8_1 tmp[8];
        } epi;
    };
    __shared__ Smem smem;
    __shared__ int32_t s_tok[32];

    if (tid < 32) s_tok[tid] = (tid < tile.count) ? tok_ids[tile.row_off + tid] : -1;
    __syncthreads();

    float acc[2][2][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 3;
    const int b_w = tid & 7;
    const int a_tile = warp >> 1;
    const int a_ah = warp & 1;
    const int a_row = a_tile * 32 + lane;
    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(tile.w);

    auto load_stage = [&](int stage, int kb) {
        const int gc = s_tok[b_row];
        if (gc >= 0) {
            smem.mma.sB[stage][b_row][b_w] = Xq[(size_t(kb) * n_tok + gc) * 8 + b_w];
            if (b_w == 0) smem.mma.sBd[stage][b_row] = Xd[size_t(kb) * n_tok + gc];
        } else {
            smem.mma.sB[stage][b_row][b_w] = 0u;
            if (b_w == 0) smem.mma.sBd[stage][b_row] = 0.0f;
        }
        const Mxfp4Tile32* tp = W + size_t(tm0 + a_tile) * nb + kb;
        const uint2* qp = reinterpret_cast<const uint2*>(&tp->qs[lane]);
        const uint2 q2 = qp[a_ah];
        const int2 v0 = get_int_from_table_16(int(q2.x), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(int(q2.y), kvalues_mxfp4);
        const int l0 = a_ah * 2;
        smem.mma.sA[stage][a_row][l0 + 0] = uint32_t(v0.x);
        smem.mma.sA[stage][a_row][l0 + 4] = uint32_t(v0.y);
        smem.mma.sA[stage][a_row][l0 + 1] = uint32_t(v1.x);
        smem.mma.sA[stage][a_row][l0 + 5] = uint32_t(v1.y);
        if (a_ah == 0) smem.mma.sAd[stage][a_row] = e8m0_half(tp->e[lane]);
    };

    load_stage(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(nxt, kb + 1);
        if (wx < tile.count) {
            uint32_t a_reg[2][4];
            float ad0[2], ad1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a_reg[mi][0] = smem.mma.sA[cur][r0][t];
                a_reg[mi][1] = smem.mma.sA[cur][r1][t];
                a_reg[mi][2] = smem.mma.sA[cur][r0][t + 4];
                a_reg[mi][3] = smem.mma.sA[cur][r1][t + 4];
                ad0[mi] = smem.mma.sAd[cur][r0];
                ad1[mi] = smem.mma.sAd[cur][r1];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (wx + ni * 8 >= tile.count) break;
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = smem.mma.sB[cur][bc][t];
                const uint32_t b1 = smem.mma.sB[cur][bc][t + 4];
                const float bd0 = smem.mma.sBd[cur][wx + ni * 8 + 2 * t];
                const float bd1 = smem.mma.sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1 && tile.count <= 16) break;
        if ((warp & 1) == half) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int lc0 = ni * 8 + 2 * t;
                    const int lc1 = lc0 + 1;
                    smem.epi.out[lc0][r0] = nemo_clamped_relu2_val(acc[mi][ni][0]);
                    smem.epi.out[lc1][r0] = nemo_clamped_relu2_val(acc[mi][ni][1]);
                    smem.epi.out[lc0][r1] = nemo_clamped_relu2_val(acc[mi][ni][2]);
                    smem.epi.out[lc1][r1] = nemo_clamped_relu2_val(acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int task = it * 8 + warp;
            const int lr = task >> 2;
            const int blk = task & 3;
            const int c = half * 16 + lr;
            if (c < tile.count) {
                const float v = smem.epi.out[lr][blk * 32 + lane];
                const Q81Code code = q8_1_warp_block(v, [&] { return smem.epi.tmp + warp; }, lane, lane == 0);
                __syncwarp();
                const int kb_out = (bm >> 5) + blk;
                const int out_row = tile.row_off + c;
                if (lane < 8)
                    Hq[(size_t(kb_out) * total_rows + out_row) * 8 + lane] = get_int_b4(smem.epi.tmp[warp].qs, lane);
                if (lane == 0) Hd[size_t(kb_out) * total_rows + out_row] = __low2float(code.ds);
                // All eight readers must finish before the warp overwrites tmp on the next row.
                __syncwarp();
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
nemo_tc_moe_down_mxfp4_soa_kernel(const NemoTcMoETile* __restrict__ tiles, const int32_t* __restrict__ dst_ids,
                                  const uint32_t* __restrict__ Hq, const float* __restrict__ Hd, int total_rows,
                                  float* __restrict__ dst) {
    constexpr int nb = 4096 / 32;

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int tm0 = blockIdx.x * 4;
    const int bm = tm0 * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = (warp >> 1) * 32;
    const int wx = (warp & 1) * 16;

    __shared__ uint32_t sA[2][128][9];
    __shared__ uint32_t sB[2][32][9];
    __shared__ float sAd[2][128];
    __shared__ float sBd[2][32];
    __shared__ int32_t s_dst[32];

    if (tid < 32) s_dst[tid] = (tid < tile.count) ? dst_ids[tile.row_off + tid] : -1;
    __syncthreads();

    float acc[2][2][4] = {};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_row = tid >> 3;
    const int b_w = tid & 7;
    const int a_tile = warp >> 1;
    const int a_ah = warp & 1;
    const int a_row = a_tile * 32 + lane;
    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(tile.w);

    auto load_stage = [&](int stage, int kb) {
        if (b_row < tile.count) {
            const int r_in = tile.row_off + b_row;
            sB[stage][b_row][b_w] = Hq[(size_t(kb) * total_rows + r_in) * 8 + b_w];
            if (b_w == 0) sBd[stage][b_row] = Hd[size_t(kb) * total_rows + r_in];
        } else {
            sB[stage][b_row][b_w] = 0u;
            if (b_w == 0) sBd[stage][b_row] = 0.0f;
        }
        const Mxfp4Tile32* tp = W + size_t(tm0 + a_tile) * nb + kb;
        const uint2* qp = reinterpret_cast<const uint2*>(&tp->qs[lane]);
        const uint2 q2 = qp[a_ah];
        const int2 v0 = get_int_from_table_16(int(q2.x), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(int(q2.y), kvalues_mxfp4);
        const int l0 = a_ah * 2;
        sA[stage][a_row][l0 + 0] = uint32_t(v0.x);
        sA[stage][a_row][l0 + 4] = uint32_t(v0.y);
        sA[stage][a_row][l0 + 1] = uint32_t(v1.x);
        sA[stage][a_row][l0 + 5] = uint32_t(v1.y);
        if (a_ah == 0) sAd[stage][a_row] = e8m0_half(tp->e[lane]);
    };

    load_stage(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(nxt, kb + 1);
        if (wx < tile.count) {
            uint32_t a_reg[2][4];
            float ad0[2], ad1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy + mi * 16 + g;
                const int r1 = r0 + 8;
                a_reg[mi][0] = sA[cur][r0][t];
                a_reg[mi][1] = sA[cur][r1][t];
                a_reg[mi][2] = sA[cur][r0][t + 4];
                a_reg[mi][3] = sA[cur][r1][t + 4];
                ad0[mi] = sAd[cur][r0];
                ad1[mi] = sAd[cur][r1];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (wx + ni * 8 >= tile.count) break;
                const int bc = wx + ni * 8 + g;
                const uint32_t b0 = sB[cur][bc][t];
                const uint32_t b1 = sB[cur][bc][t + 4];
                const float bd0 = sBd[cur][wx + ni * 8 + 2 * t];
                const float bd1 = sBd[cur][wx + ni * 8 + 2 * t + 1];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4];
                    iq_mma32(d, int(a_reg[mi][0]), int(a_reg[mi][1]), int(a_reg[mi][2]), int(a_reg[mi][3]),
                             int(b0), int(b1));
                    acc[mi][ni][0] = fmaf(float(d[0]), ad0[mi] * bd0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(float(d[1]), ad0[mi] * bd1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(float(d[2]), ad1[mi] * bd0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(float(d[3]), ad1[mi] * bd1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wy + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int lc0 = wx + ni * 8 + 2 * t;
            const int lc1 = lc0 + 1;
            if (lc0 < tile.count) {
                const int d0 = s_dst[lc0];
                dst[size_t(d0) * 768 + r0] = acc[mi][ni][0];
                dst[size_t(d0) * 768 + r1] = acc[mi][ni][2];
            }
            if (lc1 < tile.count) {
                const int d1 = s_dst[lc1];
                dst[size_t(d1) * 768 + r0] = acc[mi][ni][1];
                dst[size_t(d1) * 768 + r1] = acc[mi][ni][3];
            }
        }
    }
}

template <int NC, bool Up>
__global__ void __launch_bounds__(256)
nemo_prompt_mxfp4_soa_kernel(NemoExpertBatch batch, const block_q8_1* __restrict__ x, float* __restrict__ y) {
    constexpr int K = Up ? 768 : 4096;
    constexpr int N = Up ? 4096 : 768;
    constexpr int nb = K / 32;
    const int tm = blockIdx.x;
    const int slot = blockIdx.y * NC;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sRed[NC][8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(Up ? batch.up[slot] : batch.dn[slot]) + size_t(tm) * nb;
    IndexedQ81Cols<NC> xc;
#pragma unroll
    for (int i = 0; i < NC; ++i)
        xc.rows[i] = x + size_t(Up ? batch.tok[slot + i] : slot + i) * nb;

    float acc[NC] = {};
    for (int kb = warp; kb < nb; kb += 8) mxfp4_soa_dot<NC>(W + kb, lane, xc, kb, acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) sRed[c][warp][lane] = acc[c];
    __syncthreads();

    if (warp < NC) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[warp][w][lane];
        y[size_t(Up ? (slot + warp) : batch.dst[slot + warp]) * N + tm * 32 + lane] = sum;
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_up_mxfp4_soa_kernel(NemoExpertBatch batch, int n_lat, int n_ff,
                                 const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;

    __shared__ float sRed[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.up[s]) + size_t(tm) * xb;
    PlainQ81Cols<1> xc{xq + size_t(batch.tok[s]) * xb, xb};
    float acc[1] = {0.0f};
    for (int kb = warp; kb < xb; kb += 8) mxfp4_soa_dot<1>(W + kb, lane, xc, kb, acc);
    sRed[warp][lane] = acc[0];
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[w][lane];
        q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(s) * hb + tm; }, lane, lane == 0);
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_mxfp4_soa_kernel(NemoExpertBatch batch, int n_lat, int n_ff,
                                   const block_q8_1* __restrict__ hq, float* __restrict__ out) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hb = n_ff / 32;

    __shared__ float sRed[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.dn[s]) + size_t(tm) * hb;
    PlainQ81Cols<1> xc{hq + size_t(s) * hb, hb};
    float acc[1] = {0.0f};
    for (int kb = warp; kb < hb; kb += 8) mxfp4_soa_dot<1>(W + kb, lane, xc, kb, acc);
    sRed[warp][lane] = acc[0];
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[w][lane];
        out[size_t(batch.dst[s]) * n_lat + tm * 32 + lane] = sum;
    }
}

}   // namespace

void nemo_tc_moe_up_mxfp4(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                          const void* lat_packed, int n_tok, void* hid_packed, int total_rows,
                          void* stream, bool soa) {
    if (ntiles <= 0 || total_rows <= 0) return;
    if (!soa) refuse("nemo_tc_moe_up_mxfp4: requires SOA-repacked experts");
    const auto* xq = static_cast<const uint32_t*>(lat_packed);
    const auto* xd = reinterpret_cast<const float*>(xq + size_t(768 / 32) * n_tok * 8);
    auto* hq = static_cast<uint32_t*>(hid_packed);
    auto* hd = reinterpret_cast<float*>(hq + size_t(4096 / 32) * total_rows * 8);
    nemo_tc_moe_up_mxfp4_soa_kernel<<<dim3(4096 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        tiles, tok_ids, xq, xd, n_tok, hq, hd, total_rows);
    check("nemo_tc_moe_up_mxfp4");
}

void nemo_tc_moe_down_mxfp4(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                            const void* hid_packed, int total_rows, float* dst, void* stream,
                            bool soa) {
    if (ntiles <= 0 || total_rows <= 0) return;
    if (!soa) refuse("nemo_tc_moe_down_mxfp4: requires SOA-repacked experts");
    const auto* hq = static_cast<const uint32_t*>(hid_packed);
    const auto* hd = reinterpret_cast<const float*>(hq + size_t(4096 / 32) * total_rows * 8);
    nemo_tc_moe_down_mxfp4_soa_kernel<<<dim3(768 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        tiles, dst_ids, hq, hd, total_rows, dst);
    check("nemo_tc_moe_down_mxfp4");
}

void nemo_pack_prompt(const float* x, void* packed, int width, int rows, void* stream) {
    const dim3 grid(width / 32, rows / 8);
    nemo_pack_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(x, static_cast<int*>(packed), width / 32);
    check("nemo_pack_prompt");
}

void nemo_dense_prompt(int type, const void* w, const void* packed, float* y, int width, int outputs,
                       int rows, void* stream) {
    const dim3 grid((outputs + 3) / 4, rows / 8);
    const size_t stride = iq_row_bytes(type, width);
    auto run = [&]<class Cols>() {
        nemo_dense_kernel<Cols><<<grid, 128, 0, (cudaStream_t)stream>>>(
            static_cast<const uint8_t*>(w), stride, static_cast<const int*>(packed), y, width / 32, outputs);
    };
    switch (type) {
        case GgmlType::IQ3_XXS: run.template operator()<IQ3XXSCols>(); break;
        case GgmlType::IQ2_S: run.template operator()<IQ2SCols>(); break;
        case GgmlType::IQ3_S: run.template operator()<IQ3SCols>(); break;
        default: refuse("nemo_dense_prompt: unsupported type %d", type);
    }
    check("nemo_dense_prompt");
}

void nemo_cold_iq3_xxs(const NemoColdTile* tiles, int ntiles, const void* q8k,
                       bool up, float* output, void* stream) {
    if (!ntiles) return;
    const auto* x = static_cast<const block_q8_K*>(q8k);
    if (up)
        nemo_cold_kernel<768, 4096><<<dim3(4096 / 16, ntiles), 128, 0, (cudaStream_t) stream>>>(tiles, x, output);
    else
        nemo_cold_kernel<4096, 768><<<dim3(768 / 16, ntiles), 128, 0, (cudaStream_t) stream>>>(tiles, x, output);
    check("nemo_cold_iq3_xxs");
}

void nemo_gather_latent(const NemoPromptBatch& batch, const void* xq, void* packed, void* stream) {
    nemo_latent_tiles_kernel<<<batch.count / 8, 192, 0, (cudaStream_t)stream>>>(
        batch, static_cast<const block_q8_1*>(xq), static_cast<int*>(packed));
    check("nemo_gather_latent");
}

void nemo_prompt_tiles(const NemoPromptBatch& batch, bool up, const void* packed, float* y, void* stream) {
    const dim3 grid((up ? 4096 : 768) / 4, batch.count / 8);
    const int* q = static_cast<const int*>(packed);
    if (up) nemo_tiles_kernel<true><<<grid, 128, 0, (cudaStream_t)stream>>>(batch, q, y);
    else nemo_tiles_kernel<false><<<grid, 128, 0, (cudaStream_t)stream>>>(batch, q, y);
    check("nemo_prompt_tiles");
}

namespace {

// Coalesced 1-row-per-lane IQ3_XXS SOA dot product against NC broadcast Q8_1 blocks (32 K-elements).
template <int NC, class XCols>
__device__ __forceinline__ void iq3_soa_sub_dot(const Iq3Tile32* tp, int sub, int lane, float dw,
                                                const uint32_t* sGrid, const XCols& xc, int kb, float (&acc)[NC]) {
    const uint2 qv = tp->qs[sub][lane];
    const uint32_t aux = tp->aux[sub][lane];
    const float w_scale = dw * (0.5f * float(aux >> 28) + 0.25f);
    int sumi[NC] = {};
#pragma unroll
    for (int ah = 0; ah < 2; ++ah) {
        const uint32_t q3 = ah ? qv.y : qv.x;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = ah * 4 + p * 2;
            const uint32_t gx = sGrid[(q3 >> (p * 16)) & 0xFFu];
            const uint32_t gy = sGrid[(q3 >> (p * 16 + 8)) & 0xFFu];
            const uint2 m = ksign_masks((aux >> (7 * l0 / 2)) & 0x7F);
            const int wx = int((gx ^ m.x) + (m.x & 0x01010101u));
            const int wy = int((gy ^ m.y) + (m.y & 0x01010101u));
            int u0[NC], u1[NC];
            xc.u(kb, l0 + 0, u0);
            xc.u(kb, l0 + 1, u1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sumi[c] = LAMINA_DP4A(wx, u0[c], sumi[c]);
                sumi[c] = LAMINA_DP4A(wy, u1[c], sumi[c]);
            }
        }
    }
    float xd[NC];
    xc.scales(kb, xd);
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = fmaf(float(sumi[c]), w_scale * xd[c], acc[c]);
}

// Coalesced 1-row-per-lane IQ3_XXS SOA dot product reading iq3xxs_grid via L1/RO cache (zero smem for decode).
template <int NC, class XCols>
__device__ __forceinline__ void iq3_soa_sub_dot_l1(const Iq3Tile32* tp, int sub, int r, float dw,
                                                   const XCols& xc, int kb, float (&acc)[NC]) {
    const uint2 qv = tp->qs[sub][r];
    const uint32_t aux = tp->aux[sub][r];
    const float w_scale = dw * (0.5f * float(aux >> 28) + 0.25f);
    int sumi[NC] = {};
#pragma unroll
    for (int ah = 0; ah < 2; ++ah) {
        const uint32_t q3 = ah ? qv.y : qv.x;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = ah * 4 + p * 2;
            const uint32_t gx = __ldg(iq3xxs_grid + ((q3 >> (p * 16)) & 0xFFu));
            const uint32_t gy = __ldg(iq3xxs_grid + ((q3 >> (p * 16 + 8)) & 0xFFu));
            const uint2 m = ksign_masks((aux >> (7 * l0 / 2)) & 0x7F);
            const int wx = int((gx ^ m.x) + (m.x & 0x01010101u));
            const int wy = int((gy ^ m.y) + (m.y & 0x01010101u));
            int u0[NC], u1[NC];
            xc.u(kb, l0 + 0, u0);
            xc.u(kb, l0 + 1, u1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sumi[c] = LAMINA_DP4A(wx, u0[c], sumi[c]);
                sumi[c] = LAMINA_DP4A(wy, u1[c], sumi[c]);
            }
        }
    }
    float xd[NC];
    xc.scales(kb, xd);
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = fmaf(float(sumi[c]), w_scale * xd[c], acc[c]);
}

// Coalesced 1-row-per-lane IQ2_S SOA dot product against NC broadcast Q8_1 blocks (32 K-elements).
// Reads iq2s_grid directly via L1/RO cache (no 8 KB smem copy overhead in decode).
template <int NC, class XCols>
__device__ __forceinline__ void iq2s_soa_sub_dot_l1(const Iq2sTile32* tp, int sub, int r, float dw,
                                                    const XCols& xc, int kb, float (&acc)[NC]) {
    const uint32_t qs_w = tp->qs[sub][r];
    const uint32_t signs_w = tp->signs[sub][r];
    const int qh = tp->qh[sub][r];
    const uint8_t sc = tp->scales[sub][r];
    const float w_lo = dw * (0.25f * float(sc & 0x0F) + 0.125f);
    const float w_hi = dw * (0.25f * float(sc >> 4) + 0.125f);
    int sum_lo[NC] = {};
    int sum_hi[NC] = {};
    const auto* g2 = reinterpret_cast<const uint2*>(iq2s_grid);
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const int l0 = idx * 2;
        const uint32_t qbyte = (qs_w >> (idx * 8)) & 0xFFu;
        const uint32_t sbyte = (signs_w >> (idx * 8)) & 0xFFu;
        const uint2 gp = __ldg(g2 + (qbyte | ((qh << (8 - l0)) & 0x300)));
        const uint2 m = sign_masks(sbyte);
        const int wx = int((gp.x ^ m.x) + (m.x & 0x01010101u));
        const int wy = int((gp.y ^ m.y) + (m.y & 0x01010101u));
        int u0[NC], u1[NC];
        xc.u(kb, l0 + 0, u0);
        xc.u(kb, l0 + 1, u1);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (idx < 2) {
                sum_lo[c] = LAMINA_DP4A(wx, u0[c], sum_lo[c]);
                sum_lo[c] = LAMINA_DP4A(wy, u1[c], sum_lo[c]);
            } else {
                sum_hi[c] = LAMINA_DP4A(wx, u0[c], sum_hi[c]);
                sum_hi[c] = LAMINA_DP4A(wy, u1[c], sum_hi[c]);
            }
        }
    }
    float xd[NC];
    xc.scales(kb, xd);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = fmaf(fmaf(float(sum_lo[c]), w_lo, float(sum_hi[c]) * w_hi), xd[c], acc[c]);
    }
}

template <int NC, bool Up>
__global__ void __launch_bounds__(256)
nemo_prompt_iq3_xxs_soa_kernel(NemoExpertBatch batch, const block_q8_1* __restrict__ x, float* __restrict__ y) {
    constexpr int K = Up ? 768 : 4096;
    constexpr int N = Up ? 4096 : 768;
    constexpr int nsb = K / 256;
    constexpr int nb = K / 32;
    const int tm = blockIdx.x;
    const int slot = blockIdx.y * NC;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t sGrid[256];
    __shared__ float sRed[NC][8][32];
    sGrid[tid] = iq3xxs_grid[tid];
    __syncthreads();

    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(Up ? batch.up[slot] : batch.dn[slot]) + size_t(tm) * nsb;
    IndexedQ81Cols<NC> xc;
#pragma unroll
    for (int i = 0; i < NC; ++i)
        xc.rows[i] = x + size_t(Up ? batch.tok[slot + i] : slot + i) * nb;

    float acc[NC] = {};
    for (int kb = warp; kb < nb; kb += 8) {
        const int kbx = kb >> 3;
        const int sub = kb & 7;
        const Iq3Tile32* tp = W + kbx;
        const float dw = __half2float(__ushort_as_half(tp->d[lane]));
        iq3_soa_sub_dot<NC>(tp, sub, lane, dw, sGrid, xc, kb, acc);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) sRed[c][warp][lane] = acc[c];
    __syncthreads();

    if (warp < NC) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[warp][w][lane];
        y[size_t(Up ? (slot + warp) : batch.dst[slot + warp]) * N + tm * 32 + lane] = sum;
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_up_iq3_xxs_soa_kernel(NemoExpertBatch batch, int n_lat, int n_ff,
                                   const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = n_lat / 256;
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;

    __shared__ uint32_t sGrid[256];
    __shared__ float sRed[8][32];
    sGrid[tid] = iq3xxs_grid[tid];
    __syncthreads();

    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(batch.up[s]) + size_t(tm) * nsb;
    PlainQ81Cols<1> xc{xq + size_t(batch.tok[s]) * xb, xb};
    float acc[1] = {0.0f};
    for (int kb = warp; kb < xb; kb += 8) {
        const Iq3Tile32* tp = W + (kb >> 3);
        const float dw = __half2float(__ushort_as_half(tp->d[lane]));
        iq3_soa_sub_dot<1>(tp, kb & 7, lane, dw, sGrid, xc, kb, acc);
    }
    sRed[warp][lane] = acc[0];
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[w][lane];
        q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(s) * hb + tm; }, lane, lane == 0);
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_iq3_xxs_soa_kernel(NemoExpertBatch batch, int n_lat, int n_ff,
                                     const block_q8_1* __restrict__ hq, float* __restrict__ out) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = n_ff / 256;
    const int hb = n_ff / 32;

    __shared__ uint32_t sGrid[256];
    __shared__ float sRed[8][32];
    sGrid[tid] = iq3xxs_grid[tid];
    __syncthreads();

    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(batch.dn[s]) + size_t(tm) * nsb;
    PlainQ81Cols<1> xc{hq + size_t(s) * hb, hb};
    float acc[1] = {0.0f};
    for (int kb = warp; kb < hb; kb += 8) {
        const Iq3Tile32* tp = W + (kb >> 3);
        const float dw = __half2float(__ushort_as_half(tp->d[lane]));
        iq3_soa_sub_dot<1>(tp, kb & 7, lane, dw, sGrid, xc, kb, acc);
    }
    sRed[warp][lane] = acc[0];
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[w][lane];
        out[size_t(batch.dst[s]) * n_lat + tm * 32 + lane] = sum;
    }
}

}   // namespace

void nemo_prompt_iq3_xxs(const NemoExpertBatch& batch, int cols, bool up, const void* xq, float* y, void* stream,
                         bool soa) {
    const auto* x = static_cast<const block_q8_1*>(xq);
    const auto st = static_cast<cudaStream_t>(stream);
    if (soa) {
        auto launch_soa = [&]<int NC>() {
            const dim3 grid((up ? 4096 : 768) / 32, batch.count / NC);
            if (up) nemo_prompt_iq3_xxs_soa_kernel<NC, true><<<grid, 256, 0, st>>>(batch, x, y);
            else nemo_prompt_iq3_xxs_soa_kernel<NC, false><<<grid, 256, 0, st>>>(batch, x, y);
        };
        switch (cols) {
            case 1: launch_soa.template operator()<1>(); break;
            case 2: launch_soa.template operator()<2>(); break;
            case 4: launch_soa.template operator()<4>(); break;
            case 8: launch_soa.template operator()<8>(); break;
            default: refuse("nemo_prompt_iq3_xxs: invalid column count %d", cols);
        }
        check("nemo_prompt_iq3_xxs/soa");
        return;
    }
    auto launch = [&]<int NC>() {
        const dim3 grid((up ? 4096 : 768) / 4, batch.count / NC);
        if (up) nemo_prompt_kernel<NC, true><<<grid, 128, 0, st>>>(batch, x, y);
        else nemo_prompt_kernel<NC, false><<<grid, 128, 0, st>>>(batch, x, y);
    };
    switch (cols) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 4: launch.template operator()<4>(); break;
        case 8: launch.template operator()<8>(); break;
        default: refuse("nemo_prompt_iq3_xxs: invalid column count %d", cols);
    }
    check("nemo_prompt_iq3_xxs");
}

bool nemo_grouped_supported(int up_type, int down_type) noexcept {
    return nemo_type_ok(up_type) && nemo_type_ok(down_type);
}

void nemo_grouped_moe(int up_type, int down_type, size_t up_row, size_t down_row, int n_lat, int n_ff,
                      const NemoExpertBatch& batch, const void* x_q8_1, void* h_q8_1, float* out, void* stream,
                      bool soa) {
    if (batch.count <= 0) return;
    const auto s = (cudaStream_t) stream;
    const auto* xq = (const block_q8_1*) x_q8_1;
    auto* hq = (block_q8_1*) h_q8_1;
    if (soa && up_type == GgmlType::IQ3_XXS && down_type == GgmlType::IQ3_XXS) {
        nemo_grouped_up_iq3_xxs_soa_kernel<<<dim3((unsigned)(n_ff / 32), (unsigned)batch.count), 256, 0, s>>>(
            batch, n_lat, n_ff, xq, hq);
        check("nemo_grouped_moe/up_soa");
        nemo_grouped_down_iq3_xxs_soa_kernel<<<dim3((unsigned)(n_lat / 32), (unsigned)batch.count), 256, 0, s>>>(
            batch, n_lat, n_ff, hq, out);
        check("nemo_grouped_moe/down_soa");
        return;
    }
    if (soa && up_type == GgmlType::MXFP4 && down_type == GgmlType::MXFP4) {
        nemo_grouped_up_mxfp4_soa_kernel<<<dim3((unsigned)(n_ff / 32), (unsigned)batch.count), 256, 0, s>>>(
            batch, n_lat, n_ff, xq, hq);
        check("nemo_grouped_moe/up_mxfp4_soa");
        nemo_grouped_down_mxfp4_soa_kernel<<<dim3((unsigned)(n_lat / 32), (unsigned)batch.count), 256, 0, s>>>(
            batch, n_lat, n_ff, hq, out);
        check("nemo_grouped_moe/down_mxfp4_soa");
        return;
    }
    const dim3 g_up((unsigned) (n_ff / 32), (unsigned) batch.count);
    switch (up_type) {
#define LAMINA_NEMO_UP(T)                                                                                              \
    case T: nemo_grouped_up_q8_kernel<T><<<g_up, 512, 0, s>>>(batch, up_row, n_lat, n_ff, xq, hq); break;
        LAMINA_NEMO_FMTS(LAMINA_NEMO_UP)
#undef LAMINA_NEMO_UP
        default: refuse("nemo_grouped_moe: unsupported up type %d", up_type);
    }
    check("nemo_grouped_moe/up");
    const dim3 g_dn((unsigned) (n_lat / 32), (unsigned) batch.count);
    switch (down_type) {
#define LAMINA_NEMO_DN(T)                                                                                              \
    case T: nemo_grouped_down_kernel<T><<<g_dn, 256, 0, s>>>(batch, down_row, n_lat, n_ff, hq, out); break;
        LAMINA_NEMO_FMTS(LAMINA_NEMO_DN)
#undef LAMINA_NEMO_DN
        default: refuse("nemo_grouped_moe: unsupported down type %d", down_type);
    }
    check("nemo_grouped_moe/down");
}

void nemo_clamped_relu2_q8_1(const float* x, int64_t n, void* y_q8_1, void* stream) {
    if (n <= 0) return;
    nemo_clamped_relu2_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        x, (block_q8_1*) y_q8_1, (long long) n);
    check("nemo_clamped_relu2_q8_1");
}

namespace {

template <bool Dual, bool Relu>
__global__ void nemo_pack_pair_kernel(const float* __restrict__ x, int* __restrict__ packed, int nb,
                                      block_q8_1* __restrict__ plain) {
    __shared__ block_q8_1 tmp[8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int b = blockIdx.x * 4 + (warp >> 1), col = warp & 1;
    if (b >= nb) return;
    const int off = col * nb + b;
    float f = x[off * 32 + lane];
    if constexpr (Relu) f = nemo_clamped_relu2_val(f);
    const Q81Code code = q8_1_warp_block(f, [&] { return tmp + warp; }, lane, lane == 0);
    __syncwarp();
    if (lane < 8) {
        const int u = get_int_b4(tmp[warp].qs, lane);
        packed[(lane * nb + b) * 2 + col] = u;
        if constexpr (Dual) reinterpret_cast<int*>(plain[off].qs)[lane] = u;
    }
    if (lane == 0) {
        reinterpret_cast<float*>(packed + 16 * nb)[b * 2 + col] = __low2float(code.ds);
        if constexpr (Dual) plain[off].ds = code.ds;
    }
}

template <class C, int Width, int Rows>
__global__ void __launch_bounds__(128)
nemo_pair_dense_kernel(const uint8_t* __restrict__ w, size_t stride, const int* __restrict__ q,
                       float* __restrict__ y, int width, int outputs) {
    const int row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * Rows;
    if (row >= outputs) return;
    const int lane = threadIdx.x & 31;
    const int nb = (Width ? Width : width) / 32;
    const Q81Il<2, true> x{q, reinterpret_cast<const float*>(q + 16 * nb), nb};
    float sum[Rows][2]{};
#pragma unroll 4
    for (int k = lane; k < nb; k += 32) {
        const int kbx = k >> 3, iqs = 2 * (k & 7);
#pragma unroll
        for (int rr = 0; rr < Rows; ++rr) {
            const int r = row + rr < outputs ? row + rr : outputs - 1;
            C c;
            c.load(w + (size_t) r * stride, kbx, iqs);
            float o[2];
            c.template apply<2>(x, k, o);
            sum[rr][0] += o[0];
            sum[rr][1] += o[1];
        }
    }
#pragma unroll
    for (int rr = 0; rr < Rows; ++rr) {
        const float a = warp_sum(sum[rr][0]);
        const float b = warp_sum(sum[rr][1]);
        if (lane == 0 && row + rr < outputs) {
            y[row + rr] = a;
            y[outputs + row + rr] = b;
        }
    }
}

struct TwoTokQ81 {
    const block_q8_1* x0;
    const block_q8_1* x1;
    __device__ __forceinline__ void u(int b, int p, int (&out)[2]) const {
        out[0] = get_int_b4(x0[b].qs, p);
        out[1] = get_int_b4(x1[b].qs, p);
    }
    __device__ __forceinline__ void scales(int b, float (&d)[2]) const {
        d[0] = __low2float(x0[b].ds);
        d[1] = __low2float(x1[b].ds);
    }
};

__global__ void __launch_bounds__(512)
nemo_grouped_up_iq3_xxs_dedup_kernel(NemoDedupBatch batch, size_t up_row, int n_lat, int n_ff,
                                     const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    using F = Fmt<GgmlType::IQ3_XXS>;
    const int c = blockIdx.x;
    const int s = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = c * 32 + warp * 2;
    const uint8_t* wr = batch.up[s] + (size_t) r0 * up_row;
    const int nb = n_lat / F::qk;
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;
    const int t0 = batch.tok0[s];
    const int t1 = batch.tok1[s];

    __shared__ float sh0[32];
    __shared__ float sh1[32];

    if (t1 < 0) {
        const block_q8_1* x = xq + (size_t) t0 * xb;
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const block_q8_1* xk = x + kbx * (F::qk / 32);
            s0 += F::dot(wr, xk, kbx, iqs);
            s1 += F::dot(wr + up_row, xk, kbx, iqs);
        }
        const float v0 = nemo_clamped_relu2_val(warp_sum(s0));
        const float v1 = nemo_clamped_relu2_val(warp_sum(s1));
        if (lane == 0) {
            sh0[warp * 2 + 0] = v0;
            sh0[warp * 2 + 1] = v1;
        }
        __syncthreads();
        if (warp == 0) {
            q8_1_warp_block(sh0[lane], [&] { return hq + (size_t) batch.hq0[s] * hb + c; }, lane, lane == 0);
        }
    } else {
        const TwoTokQ81 xp{xq + (size_t) t0 * xb, xq + (size_t) t1 * xb};
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        for (int k = lane; k < nb * 8; k += 32) {
            const int kbx = k >> 3, iqs = 2 * (k & 7);
            IQ3XXSCols w0, w1;
            w0.load(wr, kbx, iqs);
            float o0[2];
            w0.apply<2>(xp, k, o0);
            a0 += o0[0];
            a1 += o0[1];
            w1.load(wr + up_row, kbx, iqs);
            float o1[2];
            w1.apply<2>(xp, k, o1);
            b0 += o1[0];
            b1 += o1[1];
        }
        const float v00 = nemo_clamped_relu2_val(warp_sum(a0));
        const float v01 = nemo_clamped_relu2_val(warp_sum(b0));
        const float v10 = nemo_clamped_relu2_val(warp_sum(a1));
        const float v11 = nemo_clamped_relu2_val(warp_sum(b1));
        if (lane == 0) {
            sh0[warp * 2 + 0] = v00;
            sh0[warp * 2 + 1] = v01;
            sh1[warp * 2 + 0] = v10;
            sh1[warp * 2 + 1] = v11;
        }
        __syncthreads();
        if (warp == 0) {
            q8_1_warp_block(sh0[lane], [&] { return hq + (size_t) batch.hq0[s] * hb + c; }, lane, lane == 0);
        } else if (warp == 1) {
            q8_1_warp_block(sh1[lane], [&] { return hq + (size_t) batch.hq1[s] * hb + c; }, lane, lane == 0);
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_iq3_xxs_dedup_kernel(NemoDedupBatch batch, size_t down_row, int n_lat, int n_ff,
                                       const block_q8_1* __restrict__ hq, float* __restrict__ out) {
    using F = Fmt<GgmlType::IQ3_XXS>;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + warp) * 4;
    const int s = blockIdx.y;
    const uint8_t* wr = batch.dn[s] + (size_t) r0 * down_row;
    const int nb = n_ff / F::qk;
    const int hb = n_ff / 32;
    const int t1 = batch.tok1[s];

    if (t1 < 0) {
        const block_q8_1* x = hq + (size_t) batch.hq0[s] * hb;
        float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const block_q8_1* xk = x + kbx * (F::qk / 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) sd[i] += F::dot(wr + (size_t) i * down_row, xk, kbx, iqs);
        }
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = warp_sum(sd[i]);
        if (lane == 0) {
            *(float4*) (out + (size_t) batch.dst0[s] * n_lat + r0) = make_float4(v[0], v[1], v[2], v[3]);
        }
    } else {
        const TwoTokQ81 hp{hq + (size_t) batch.hq0[s] * hb, hq + (size_t) batch.hq1[s] * hb};
        float sd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = lane; k < nb * 8; k += 32) {
            const int kbx = k >> 3, iqs = 2 * (k & 7);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                IQ3XXSCols wv;
                wv.load(wr + (size_t) i * down_row, kbx, iqs);
                float o[2];
                wv.apply<2>(hp, k, o);
                sd0[i] += o[0];
                sd1[i] += o[1];
            }
        }
        float v0[4], v1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v0[i] = warp_sum(sd0[i]);
            v1[i] = warp_sum(sd1[i]);
        }
        if (lane == 0) {
            *(float4*) (out + (size_t) batch.dst0[s] * n_lat + r0) = make_float4(v0[0], v0[1], v0[2], v0[3]);
            *(float4*) (out + (size_t) batch.dst1[s] * n_lat + r0) = make_float4(v1[0], v1[1], v1[2], v1[3]);
        }
    }
}

// Coalesced 1-row-per-lane IQ3_S SOA dot product reading iq3s_grid via L1/RO cache.
template <int NC, class XCols>
__device__ __forceinline__ void iq3s_soa_sub_dot_l1(const Iq3sTile32* tp, int sub, int r, float dw,
                                                    const XCols& xc, int kb, float (&acc)[NC]) {
    const uint2 qv = tp->qs[sub][r];
    const uint32_t signs_w = tp->signs[sub][r];
    const int qh = tp->qh[sub][r];
    const int sc = 1 + 2 * ((tp->scales[sub >> 1][r] >> ((sub & 1) * 4)) & 0x0F);
    const float w_scale = dw * float(sc);
    int sumi[NC] = {};
#pragma unroll
    for (int ah = 0; ah < 2; ++ah) {
        const uint32_t q3 = ah ? qv.y : qv.x;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l0 = ah * 4 + p * 2;
            const uint32_t gx = __ldg(iq3s_grid + (((q3 >> (p * 16)) & 0xFFu) | ((qh << (8 - l0)) & 0x100)));
            const uint32_t gy = __ldg(iq3s_grid + (((q3 >> (p * 16 + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100)));
            const uint2 m = sign_masks((signs_w >> ((l0 >> 1) * 8)) & 0xFFu);
            const int wx = int(__vsub4(gx, 2u * (gx & m.x)));
            const int wy = int(__vsub4(gy, 2u * (gy & m.y)));
            int u0[NC], u1[NC];
            xc.u(kb, l0 + 0, u0);
            xc.u(kb, l0 + 1, u1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sumi[c] = LAMINA_DP4A(wx, u0[c], sumi[c]);
                sumi[c] = LAMINA_DP4A(wy, u1[c], sumi[c]);
            }
        }
    }
    float xd[NC];
    xc.scales(kb, xd);
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = fmaf(float(sumi[c]), w_scale * xd[c], acc[c]);
}

// Coalesced 1-row-per-lane Q8_0 SOA dot product (1 block = 32 K-elements, zero lookup tables!).
template <int NC, class XCols>
__device__ __forceinline__ void q8_0_soa_dot(const Q80Tile32* tp, int r, const XCols& xc, int kb, float (&acc)[NC]) {
    const float dw = __half2float(__ushort_as_half(tp->d[r]));
    int sumi[NC] = {};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int w = int(tp->qs[l][r]);
        int u[NC];
        xc.u(kb, l, u);
#pragma unroll
        for (int c = 0; c < NC; ++c) sumi[c] = LAMINA_DP4A(w, u[c], sumi[c]);
    }
    float xd[NC];
    xc.scales(kb, xd);
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = fmaf(float(sumi[c]), dw * xd[c], acc[c]);
}

// One warp reads two K blocks across 16 adjacent rows. Keep the split4
// summation tree: combine sub-blocks four apart in the warp, then two
// apart and one apart in shared memory, then add the four warp groups.
__global__ void __launch_bounds__(512)
nemo_pair_dense_q8_16_kernel(const Q80Tile32* __restrict__ w, const int* __restrict__ q,
                             float* __restrict__ y, int width, int outputs) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = lane & 15;
    const int out = blockIdx.x * 16 + row;
    const int nb = width / 32;
    const Q81Il<2, true> x{q, reinterpret_cast<const float*>(q + 16 * nb), nb};
    const Q80Tile32* W = w + size_t(out >> 5) * nb;
    const int start = 8 * (warp >> 2) + (warp & 3) + 4 * (lane >> 4);
    float acc[2]{};
    for (int kb = start; kb < nb; kb += 32) q8_0_soa_dot<2>(W + kb, out & 31, x, kb, acc);
    __shared__ float partial[16][2][16];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 16);
        if (lane < 16) partial[warp][c][row] = acc[c];
    }
    __syncthreads();
    if (warp == 0) {
        const int col = lane >> 4;
        float sums[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * i;
            sums[i] = (partial[j][col][row] + partial[j + 2][col][row]) +
                      (partial[j + 1][col][row] + partial[j + 3][col][row]);
        }
        y[col * outputs + out] = sums[0] + sums[1] + sums[2] + sums[3];
    }
}

// Verify three or four rows per weight read. Match the one-column MMVQ
// reduction exactly, including the order of the final four additions.
template <int NC>
__global__ void __launch_bounds__(128)
nemo_multi_q8_soa_kernel(const Q80Tile32* __restrict__ w, const block_q8_1* __restrict__ q,
                         float* __restrict__ y, int nb, int outputs) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + (lane & 3);
    const PlainQ81Cols<NC> x{q, nb};
    float acc[NC]{};
    if (row < outputs) {
        const Q80Tile32* W = w + size_t(row >> 5) * nb;
        for (int kb = warp * 8 + (lane >> 2); kb < nb; kb += 32)
            q8_0_soa_dot<NC>(W + kb, row & 31, x, kb, acc);
    }
    __shared__ float partial[4][NC * 4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], off);
        if (lane < 4) partial[warp][4 * c + lane] = acc[c];
    }
    __syncthreads();
    const int t = threadIdx.x;
    if (t < NC * 4 && row < outputs)
        y[(t >> 2) * outputs + row] = partial[0][t] + partial[1][t] + partial[2][t] + partial[3][t];
}

// Fast SOA pair decode: 4 warps/CTA (128 threads), all 4 warps split kbx%4 on 4 rows x 8 subs (M/4 CTAs).
template <int TYPE>
__global__ void __launch_bounds__(128)
nemo_pair_dense_soa_split4_kernel(const void* __restrict__ w_void, const int* __restrict__ q,
                                  float* __restrict__ y, int width, int outputs) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 2;
    const int r4 = lane & 3;
    const int out_row = blockIdx.x * 4 + r4;
    const bool valid = (out_row < outputs);
    const int tm = out_row >> 5;
    const int r = out_row & 31;
    const int nsb = width / 256;
    const int nb = width / 32;
    const Q81Il<2, true> x{q, reinterpret_cast<const float*>(q + 16 * nb), nb};

    float acc[2] = {0.0f, 0.0f};
    if (valid) {
        if constexpr (TYPE == GgmlType::IQ3_XXS) {
            const Iq3Tile32* W = static_cast<const Iq3Tile32*>(w_void) + size_t(tm) * nsb;
            for (int kbx = warp; kbx < nsb; kbx += 4) {
                const Iq3Tile32* tp = W + kbx;
                const float dw = __half2float(__ushort_as_half(tp->d[r]));
                iq3_soa_sub_dot_l1<2>(tp, sub, r, dw, x, kbx * 8 + sub, acc);
            }
        } else if constexpr (TYPE == GgmlType::IQ2_S) {
            const Iq2sTile32* W = static_cast<const Iq2sTile32*>(w_void) + size_t(tm) * nsb;
            for (int kbx = warp; kbx < nsb; kbx += 4) {
                const Iq2sTile32* tp = W + kbx;
                const float dw = __half2float(__ushort_as_half(tp->d[r]));
                iq2s_soa_sub_dot_l1<2>(tp, sub, r, dw, x, kbx * 8 + sub, acc);
            }
        } else if constexpr (TYPE == GgmlType::IQ3_S) {
            const Iq3sTile32* W = static_cast<const Iq3sTile32*>(w_void) + size_t(tm) * nsb;
            for (int kbx = warp; kbx < nsb; kbx += 4) {
                const Iq3sTile32* tp = W + kbx;
                const float dw = __half2float(__ushort_as_half(tp->d[r]));
                iq3s_soa_sub_dot_l1<2>(tp, sub, r, dw, x, kbx * 8 + sub, acc);
            }
        } else if constexpr (TYPE == GgmlType::Q8_0) {
            const Q80Tile32* W = static_cast<const Q80Tile32*>(w_void) + size_t(tm) * nb;
            for (int kb = warp * 8 + sub; kb < nb; kb += 32) {
                q8_0_soa_dot<2>(W + kb, r, x, kb, acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], off);
        acc[1] += __shfl_xor_sync(0xffffffffu, acc[1], off);
    }
    __shared__ float sRed[4][2][4];
    if (lane < 4) {
        sRed[warp][0][r4] = acc[0];
        sRed[warp][1][r4] = acc[1];
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int o = blockIdx.x * 4 + threadIdx.x;
        if (o < outputs) {
            y[o] = sRed[0][0][threadIdx.x] + sRed[1][0][threadIdx.x] + sRed[2][0][threadIdx.x] + sRed[3][0][threadIdx.x];
            y[size_t(outputs) + o] =
                sRed[0][1][threadIdx.x] + sRed[1][1][threadIdx.x] + sRed[2][1][threadIdx.x] + sRed[3][1][threadIdx.x];
        }
    }
}

// Fast SOA pair decode for large M >= 4096: 4 warps/CTA, 2 warps per 8 rows (split kbx even/odd), M/16 CTAs.
template <int TYPE>
__global__ void __launch_bounds__(128)
nemo_pair_dense_soa_split2_kernel(const void* __restrict__ w_void, const int* __restrict__ q,
                                  float* __restrict__ y, int width, int outputs) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wgrp = warp >> 1;
    const int kpart = warp & 1;
    const int s4 = lane >> 3;
    const int r8 = lane & 7;
    const int out_row = blockIdx.x * 16 + wgrp * 8 + r8;
    const int tm = out_row >> 5;
    const int r = out_row & 31;
    const int nsb = width / 256;
    const int nb = width / 32;
    const Q81Il<2, true> x{q, reinterpret_cast<const float*>(q + 16 * nb), nb};

    float acc[2] = {0.0f, 0.0f};
    if constexpr (TYPE == GgmlType::IQ3_XXS) {
        const Iq3Tile32* W = static_cast<const Iq3Tile32*>(w_void) + size_t(tm) * nsb;
        for (int kbx = kpart; kbx < nsb; kbx += 2) {
            const Iq3Tile32* tp = W + kbx;
            const float dw = __half2float(__ushort_as_half(tp->d[r]));
            iq3_soa_sub_dot_l1<2>(tp, s4, r, dw, x, kbx * 8 + s4, acc);
            iq3_soa_sub_dot_l1<2>(tp, s4 + 4, r, dw, x, kbx * 8 + s4 + 4, acc);
        }
    } else if constexpr (TYPE == GgmlType::IQ2_S) {
        const Iq2sTile32* W = static_cast<const Iq2sTile32*>(w_void) + size_t(tm) * nsb;
        for (int kbx = kpart; kbx < nsb; kbx += 2) {
            const Iq2sTile32* tp = W + kbx;
            const float dw = __half2float(__ushort_as_half(tp->d[r]));
            iq2s_soa_sub_dot_l1<2>(tp, s4, r, dw, x, kbx * 8 + s4, acc);
            iq2s_soa_sub_dot_l1<2>(tp, s4 + 4, r, dw, x, kbx * 8 + s4 + 4, acc);
        }
    } else if constexpr (TYPE == GgmlType::IQ3_S) {
        const Iq3sTile32* W = static_cast<const Iq3sTile32*>(w_void) + size_t(tm) * nsb;
        for (int kbx = kpart; kbx < nsb; kbx += 2) {
            const Iq3sTile32* tp = W + kbx;
            const float dw = __half2float(__ushort_as_half(tp->d[r]));
            iq3s_soa_sub_dot_l1<2>(tp, s4, r, dw, x, kbx * 8 + s4, acc);
            iq3s_soa_sub_dot_l1<2>(tp, s4 + 4, r, dw, x, kbx * 8 + s4 + 4, acc);
        }
    }
    acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 16);
    acc[1] += __shfl_xor_sync(0xffffffffu, acc[1], 16);
    acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 8);
    acc[1] += __shfl_xor_sync(0xffffffffu, acc[1], 8);
    __shared__ float sRed[2][2][2][8];
    if (lane < 8) {
        sRed[wgrp][kpart][0][r8] = acc[0];
        sRed[wgrp][kpart][1][r8] = acc[1];
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int g = threadIdx.x >> 3;
        const int rr = threadIdx.x & 7;
        const int o = blockIdx.x * 16 + threadIdx.x;
        y[o] = sRed[g][0][0][rr] + sRed[g][1][0][rr];
        y[size_t(outputs) + o] = sRed[g][0][1][rr] + sRed[g][1][1][rr];
    }
}

template <int TYPE>
__global__ void __launch_bounds__(128)
nemo_iq_mmvq_soa_kernel(const void* __restrict__ w_void, const block_q8_1* __restrict__ xq,
                        float* __restrict__ y, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 2;
    const int r4 = lane & 3;
    const int out_row = blockIdx.x * 4 + r4;
    const bool valid = (out_row < n_out);
    const int col = blockIdx.y;
    const int tm = out_row >> 5;
    const int r = out_row & 31;
    const int nsb = n_in / 256;
    const int nb = n_in / 32;
    const PlainQ81Cols<1> xc{xq + size_t(col) * nb, nb};

    float acc[1] = {0.0f};
    if (valid) {
        if constexpr (TYPE == GgmlType::IQ3_XXS) {
            const Iq3Tile32* W = static_cast<const Iq3Tile32*>(w_void) + size_t(tm) * nsb;
            for (int kbx = warp; kbx < nsb; kbx += 4) {
                const Iq3Tile32* tp = W + kbx;
                const float dw = __half2float(__ushort_as_half(tp->d[r]));
                iq3_soa_sub_dot_l1<1>(tp, sub, r, dw, xc, kbx * 8 + sub, acc);
            }
        } else if constexpr (TYPE == GgmlType::IQ2_S) {
            const Iq2sTile32* W = static_cast<const Iq2sTile32*>(w_void) + size_t(tm) * nsb;
            for (int kbx = warp; kbx < nsb; kbx += 4) {
                const Iq2sTile32* tp = W + kbx;
                const float dw = __half2float(__ushort_as_half(tp->d[r]));
                iq2s_soa_sub_dot_l1<1>(tp, sub, r, dw, xc, kbx * 8 + sub, acc);
            }
        } else if constexpr (TYPE == GgmlType::IQ3_S) {
            const Iq3sTile32* W = static_cast<const Iq3sTile32*>(w_void) + size_t(tm) * nsb;
            for (int kbx = warp; kbx < nsb; kbx += 4) {
                const Iq3sTile32* tp = W + kbx;
                const float dw = __half2float(__ushort_as_half(tp->d[r]));
                iq3s_soa_sub_dot_l1<1>(tp, sub, r, dw, xc, kbx * 8 + sub, acc);
            }
        } else if constexpr (TYPE == GgmlType::Q8_0) {
            const Q80Tile32* W = static_cast<const Q80Tile32*>(w_void) + size_t(tm) * nb;
            for (int kb = warp * 8 + sub; kb < nb; kb += 32) {
                q8_0_soa_dot<1>(W + kb, r, xc, kb, acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], off);
    __shared__ float sRed[4][4];
    if (lane < 4) sRed[warp][r4] = acc[0];
    __syncthreads();
    if (threadIdx.x < 4) {
        const int o = blockIdx.x * 4 + threadIdx.x;
        if (o < n_out) {
            y[size_t(col) * n_out + o] =
                sRed[0][threadIdx.x] + sRed[1][threadIdx.x] + sRed[2][threadIdx.x] + sRed[3][threadIdx.x];
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_up_iq3_xxs_dedup_soa_kernel(NemoDedupBatch batch, int n_lat, int n_ff,
                                         const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = n_lat / 256;
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;
    const int t0 = batch.tok0[s];
    const int t1 = batch.tok1[s];

    __shared__ uint32_t sGrid[256];
    __shared__ float sRed0[8][32];
    __shared__ float sRed1[8][32];
    sGrid[tid] = iq3xxs_grid[tid];
    __syncthreads();

    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(batch.up[s]) + size_t(tm) * nsb;
    if (t1 < 0) {
        PlainQ81Cols<1> xc{xq + size_t(t0) * xb, xb};
        float acc[1] = {0.0f};
        for (int kb = warp; kb < xb; kb += 8) {
            const Iq3Tile32* tp = W + (kb >> 3);
            const float dw = __half2float(__ushort_as_half(tp->d[lane]));
            iq3_soa_sub_dot<1>(tp, kb & 7, lane, dw, sGrid, xc, kb, acc);
        }
        sRed0[warp][lane] = acc[0];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(batch.hq0[s]) * hb + tm; }, lane, lane == 0);
        }
    } else {
        TwoTokQ81 xp{xq + size_t(t0) * xb, xq + size_t(t1) * xb};
        float acc[2] = {0.0f, 0.0f};
        for (int kb = warp; kb < xb; kb += 8) {
            const Iq3Tile32* tp = W + (kb >> 3);
            const float dw = __half2float(__ushort_as_half(tp->d[lane]));
            iq3_soa_sub_dot<2>(tp, kb & 7, lane, dw, sGrid, xp, kb, acc);
        }
        sRed0[warp][lane] = acc[0];
        sRed1[warp][lane] = acc[1];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(batch.hq0[s]) * hb + tm; }, lane, lane == 0);
        } else if (warp == 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed1[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(batch.hq1[s]) * hb + tm; }, lane, lane == 0);
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_iq3_xxs_dedup_soa_kernel(NemoDedupBatch batch, int n_lat, int n_ff,
                                           const block_q8_1* __restrict__ hq, float* __restrict__ out) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = n_ff / 256;
    const int hb = n_ff / 32;
    const int t1 = batch.tok1[s];

    __shared__ uint32_t sGrid[256];
    __shared__ float sRed0[8][32];
    __shared__ float sRed1[8][32];
    sGrid[tid] = iq3xxs_grid[tid];
    __syncthreads();

    const Iq3Tile32* W = reinterpret_cast<const Iq3Tile32*>(batch.dn[s]) + size_t(tm) * nsb;
    if (t1 < 0) {
        PlainQ81Cols<1> xc{hq + size_t(batch.hq0[s]) * hb, hb};
        float acc[1] = {0.0f};
        for (int kb = warp; kb < hb; kb += 8) {
            const Iq3Tile32* tp = W + (kb >> 3);
            const float dw = __half2float(__ushort_as_half(tp->d[lane]));
            iq3_soa_sub_dot<1>(tp, kb & 7, lane, dw, sGrid, xc, kb, acc);
        }
        sRed0[warp][lane] = acc[0];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            out[size_t(batch.dst0[s]) * n_lat + tm * 32 + lane] = sum;
        }
    } else {
        TwoTokQ81 hp{hq + size_t(batch.hq0[s]) * hb, hq + size_t(batch.hq1[s]) * hb};
        float acc[2] = {0.0f, 0.0f};
        for (int kb = warp; kb < hb; kb += 8) {
            const Iq3Tile32* tp = W + (kb >> 3);
            const float dw = __half2float(__ushort_as_half(tp->d[lane]));
            iq3_soa_sub_dot<2>(tp, kb & 7, lane, dw, sGrid, hp, kb, acc);
        }
        sRed0[warp][lane] = acc[0];
        sRed1[warp][lane] = acc[1];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            out[size_t(batch.dst0[s]) * n_lat + tm * 32 + lane] = sum;
        } else if (warp == 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed1[w][lane];
            out[size_t(batch.dst1[s]) * n_lat + tm * 32 + lane] = sum;
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_up_mxfp4_dedup_soa_kernel(NemoDedupBatch batch, int n_lat, int n_ff,
                                       const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;
    const int t0 = batch.tok0[s];
    const int t1 = batch.tok1[s];

    __shared__ float sRed0[8][32];
    __shared__ float sRed1[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.up[s]) + size_t(tm) * xb;
    if (t1 < 0) {
        PlainQ81Cols<1> xc{xq + size_t(t0) * xb, xb};
        float acc[1] = {0.0f};
        for (int kb = warp; kb < xb; kb += 8) mxfp4_soa_dot<1>(W + kb, lane, xc, kb, acc);
        sRed0[warp][lane] = acc[0];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(batch.hq0[s]) * hb + tm; }, lane, lane == 0);
        }
    } else {
        TwoTokQ81 xp{xq + size_t(t0) * xb, xq + size_t(t1) * xb};
        float acc[2] = {0.0f, 0.0f};
        for (int kb = warp; kb < xb; kb += 8) mxfp4_soa_dot<2>(W + kb, lane, xp, kb, acc);
        sRed0[warp][lane] = acc[0];
        sRed1[warp][lane] = acc[1];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(batch.hq0[s]) * hb + tm; }, lane, lane == 0);
        } else if (warp == 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed1[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_val(sum), [&] { return hq + size_t(batch.hq1[s]) * hb + tm; }, lane, lane == 0);
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_mxfp4_dedup_soa_kernel(NemoDedupBatch batch, int n_lat, int n_ff,
                                         const block_q8_1* __restrict__ hq, float* __restrict__ out) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hb = n_ff / 32;
    const int t1 = batch.tok1[s];

    __shared__ float sRed0[8][32];
    __shared__ float sRed1[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.dn[s]) + size_t(tm) * hb;
    if (t1 < 0) {
        PlainQ81Cols<1> xc{hq + size_t(batch.hq0[s]) * hb, hb};
        float acc[1] = {0.0f};
        for (int kb = warp; kb < hb; kb += 8) mxfp4_soa_dot<1>(W + kb, lane, xc, kb, acc);
        sRed0[warp][lane] = acc[0];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            out[size_t(batch.dst0[s]) * n_lat + tm * 32 + lane] = sum;
        }
    } else {
        TwoTokQ81 hp{hq + size_t(batch.hq0[s]) * hb, hq + size_t(batch.hq1[s]) * hb};
        float acc[2] = {0.0f, 0.0f};
        for (int kb = warp; kb < hb; kb += 8) mxfp4_soa_dot<2>(W + kb, lane, hp, kb, acc);
        sRed0[warp][lane] = acc[0];
        sRed1[warp][lane] = acc[1];
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            out[size_t(batch.dst0[s]) * n_lat + tm * 32 + lane] = sum;
        } else if (warp == 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed1[w][lane];
            out[size_t(batch.dst1[s]) * n_lat + tm * 32 + lane] = sum;
        }
    }
}

}   // namespace

void nemo_iq_mmvq_soa(int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                      int ncols, void* stream) {
    if (ncols <= 0) return;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    const dim3 grid((unsigned)((n_out + 3) / 4), (unsigned)ncols);
    switch (type) {
        case GgmlType::IQ3_XXS:
            nemo_iq_mmvq_soa_kernel<GgmlType::IQ3_XXS><<<grid, 128, 0, s>>>(weights, xq, y, n_in, n_out);
            break;
        case GgmlType::IQ2_S:
            nemo_iq_mmvq_soa_kernel<GgmlType::IQ2_S><<<grid, 128, 0, s>>>(weights, xq, y, n_in, n_out);
            break;
        case GgmlType::IQ3_S:
            nemo_iq_mmvq_soa_kernel<GgmlType::IQ3_S><<<grid, 128, 0, s>>>(weights, xq, y, n_in, n_out);
            break;
        case GgmlType::Q8_0:
            if (ncols == 3 || ncols == 4) {
                const auto* w = static_cast<const Q80Tile32*>(weights);
                if (ncols == 3)
                    nemo_multi_q8_soa_kernel<3><<<grid.x, 128, 0, s>>>(w, xq, y, n_in / 32, n_out);
                else
                    nemo_multi_q8_soa_kernel<4><<<grid.x, 128, 0, s>>>(w, xq, y, n_in / 32, n_out);
            } else {
                nemo_iq_mmvq_soa_kernel<GgmlType::Q8_0><<<grid, 128, 0, s>>>(weights, xq, y, n_in, n_out);
            }
            break;
        default:
            refuse("nemo_iq_mmvq_soa: unsupported type %d", type);
    }
    check("nemo_iq_mmvq_soa");
}

void nemo_pack_pair(const float* x, void* packed, int width, void* plain_q8_1, bool relu2, void* stream) {
    const int nb = width / 32;
    const unsigned blocks = (unsigned) ((nb + 3) / 4);
    const auto s = (cudaStream_t) stream;
    int* p = static_cast<int*>(packed);
    auto* pl = static_cast<block_q8_1*>(plain_q8_1);
    if (pl && relu2) nemo_pack_pair_kernel<true, true><<<blocks, 256, 0, s>>>(x, p, nb, pl);
    else if (pl) nemo_pack_pair_kernel<true, false><<<blocks, 256, 0, s>>>(x, p, nb, pl);
    else if (relu2) nemo_pack_pair_kernel<false, true><<<blocks, 256, 0, s>>>(x, p, nb, nullptr);
    else nemo_pack_pair_kernel<false, false><<<blocks, 256, 0, s>>>(x, p, nb, nullptr);
    check("nemo_pack_pair");
}

void nemo_pair_dense(int type, const void* w, const void* packed, float* y, int width, int outputs, void* stream,
                     bool soa) {
    const size_t rb = iq_row_bytes(type, width);
    const auto* W = static_cast<const uint8_t*>(w);
    const auto* Q = static_cast<const int*>(packed);
    const auto s = (cudaStream_t) stream;
    if (soa && type == GgmlType::Q8_0 && outputs % 16 == 0) {
        nemo_pair_dense_q8_16_kernel<<<outputs / 16, 512, 0, s>>>(
            static_cast<const Q80Tile32*>(w), Q, y, width, outputs);
        check("nemo_pair_dense/q8_16");
        return;
    }
    if (soa && (type == GgmlType::IQ3_XXS || type == GgmlType::IQ2_S || type == GgmlType::IQ3_S || type == GgmlType::Q8_0)) {
        const bool use_split2 = (outputs >= 4096 && (outputs % 16) == 0 && type != GgmlType::Q8_0);
        if (use_split2) {
            const unsigned g = (unsigned)(outputs / 16);
            if (type == GgmlType::IQ3_XXS)
                nemo_pair_dense_soa_split2_kernel<GgmlType::IQ3_XXS><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
            else if (type == GgmlType::IQ2_S)
                nemo_pair_dense_soa_split2_kernel<GgmlType::IQ2_S><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
            else
                nemo_pair_dense_soa_split2_kernel<GgmlType::IQ3_S><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
        } else {
            const unsigned g = (unsigned)((outputs + 3) / 4);
            if (type == GgmlType::IQ3_XXS)
                nemo_pair_dense_soa_split4_kernel<GgmlType::IQ3_XXS><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
            else if (type == GgmlType::IQ2_S)
                nemo_pair_dense_soa_split4_kernel<GgmlType::IQ2_S><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
            else if (type == GgmlType::IQ3_S)
                nemo_pair_dense_soa_split4_kernel<GgmlType::IQ3_S><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
            else
                nemo_pair_dense_soa_split4_kernel<GgmlType::Q8_0><<<g, 128, 0, s>>>(W, Q, y, width, outputs);
        }
        check("nemo_pair_dense/soa");
        return;
    }
    auto launch = [&]<class C>() {
        if (width == 3072) {
            if (outputs == 4096 || outputs == 4608) {
                nemo_pair_dense_kernel<C, 3072, 2><<<(unsigned) ((outputs + 7) / 8), 128, 0, s>>>(W, rb, Q, y, width, outputs);
            } else {
                nemo_pair_dense_kernel<C, 3072, 1><<<(unsigned) ((outputs + 3) / 4), 128, 0, s>>>(W, rb, Q, y, width, outputs);
            }
        } else {
            nemo_pair_dense_kernel<C, 0, 1><<<(unsigned) ((outputs + 3) / 4), 128, 0, s>>>(W, rb, Q, y, width, outputs);
        }
    };
    if (type == GgmlType::IQ3_XXS) launch.template operator()<IQ3XXSCols>();
    else if (type == GgmlType::IQ2_S) launch.template operator()<IQ2SCols>();
    else if (type == GgmlType::IQ3_S) launch.template operator()<IQ3SCols>();
    else refuse("nemo_pair_dense: unsupported type %d", type);
    check("nemo_pair_dense");
}

void nemo_grouped_iq3_xxs_dedup(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoDedupBatch& batch,
                                const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa) {
    if (batch.count <= 0) return;
    const auto s = (cudaStream_t) stream;
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    auto* hq = static_cast<block_q8_1*>(h_q8_1);
    const dim3 g_up((unsigned) (n_ff / 32), (unsigned) batch.count);
    const dim3 g_dn((unsigned) (n_lat / 32), (unsigned) batch.count);
    if (soa) {
        nemo_grouped_up_iq3_xxs_dedup_soa_kernel<<<g_up, 256, 0, s>>>(batch, n_lat, n_ff, xq, hq);
        check("nemo_grouped_iq3_xxs_dedup/up_soa");
        nemo_grouped_down_iq3_xxs_dedup_soa_kernel<<<g_dn, 256, 0, s>>>(batch, n_lat, n_ff, hq, out);
        check("nemo_grouped_iq3_xxs_dedup/down_soa");
        return;
    }
    nemo_grouped_up_iq3_xxs_dedup_kernel<<<g_up, 512, 0, s>>>(batch, up_row, n_lat, n_ff, xq, hq);
    check("nemo_grouped_iq3_xxs_dedup/up");
    nemo_grouped_down_iq3_xxs_dedup_kernel<<<g_dn, 256, 0, s>>>(batch, down_row, n_lat, n_ff, hq, out);
    check("nemo_grouped_iq3_xxs_dedup/down");
}

void nemo_prompt_mxfp4(const NemoExpertBatch& batch, int cols, bool up, const void* xq, float* y, void* stream,
                       bool soa) {
    if (batch.count <= 0) return;
    if (!soa) refuse("nemo_prompt_mxfp4: requires SOA-repacked experts");
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const block_q8_1*>(xq);
    const dim3 grid(up ? (4096 / 32) : (768 / 32), unsigned(batch.count / cols));
    auto launch = [&]<int NC>() {
        if (up) nemo_prompt_mxfp4_soa_kernel<NC, true><<<grid, 256, 0, st>>>(batch, x, y);
        else nemo_prompt_mxfp4_soa_kernel<NC, false><<<grid, 256, 0, st>>>(batch, x, y);
    };
    switch (cols) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 4: launch.template operator()<4>(); break;
        case 8: launch.template operator()<8>(); break;
        default: refuse("nemo_prompt_mxfp4: invalid column count %d", cols);
    }
    check("nemo_prompt_mxfp4/soa");
}

void nemo_grouped_mxfp4_dedup(size_t /*up_row*/, size_t /*down_row*/, int n_lat, int n_ff, const NemoDedupBatch& batch,
                              const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa) {
    if (batch.count <= 0) return;
    if (!soa) refuse("nemo_grouped_mxfp4_dedup: requires SOA-repacked experts");
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    auto* hq = static_cast<block_q8_1*>(h_q8_1);
    const dim3 g_up(unsigned(n_ff / 32), unsigned(batch.count));
    const dim3 g_dn(unsigned(n_lat / 32), unsigned(batch.count));
    nemo_grouped_up_mxfp4_dedup_soa_kernel<<<g_up, 256, 0, s>>>(batch, n_lat, n_ff, xq, hq);
    check("nemo_grouped_mxfp4_dedup/up_soa");
    nemo_grouped_down_mxfp4_dedup_soa_kernel<<<g_dn, 256, 0, s>>>(batch, n_lat, n_ff, hq, out);
    check("nemo_grouped_mxfp4_dedup/down_soa");
}

#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
bool nemo_mxfp4_fp4_code_loads_sm120a() noexcept;
cudaError_t nemo_launch_grouped_mxfp4_fp4(int n_lat, int n_ff, const NemoExpertBatch& batch,
                                          const void* x_q8_1, void* h_q8_1, float* out, void* stream);
cudaError_t nemo_launch_grouped_mxfp4_dedup_fp4(int n_lat, int n_ff, const NemoDedupBatch& batch,
                                                const void* x_q8_1, void* h_q8_1, float* out, void* stream);
bool nemo_mxf4_fp4x2_code_loads_sm120a() noexcept;
cudaError_t nemo_launch_q8_1_soa_to_fp4x2(const void* q8_packed, int n_tok, int nb,
                                          void* fp4_packed, void* stream);
cudaError_t nemo_launch_tc_moe_up_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                                              const void* lat_fp4, int n_tok, void* hid_fp4, int total_rows,
                                              void* stream);
cudaError_t nemo_launch_tc_moe_down_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                                                const void* hid_fp4, int total_rows, float* dst, void* stream);
#endif

bool nemo_mxfp4_fp4_available() noexcept {
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    return nemo_mxfp4_fp4_code_loads_sm120a();
#else
    return false;
#endif
}

bool nemo_mxf4_fp4x2_available() noexcept {
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    return nemo_mxf4_fp4x2_code_loads_sm120a();
#else
    return false;
#endif
}

void nemo_q8_1_soa_to_fp4x2(const void* q8_packed, int n_tok, int nb, void* fp4_packed, void* stream) {
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    if (nemo_mxf4_fp4x2_code_loads_sm120a()) {
        const cudaError_t e = nemo_launch_q8_1_soa_to_fp4x2(q8_packed, n_tok, nb, fp4_packed, stream);
        if (e != cudaSuccess) cuda_failed("nemo_q8_1_soa_to_fp4x2: %s", cudaGetErrorString(e));
        return;
    }
#endif
    refuse("nemo_q8_1_soa_to_fp4x2: requires sm_120a");
}

void nemo_tc_moe_up_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                                const void* lat_fp4, int n_tok, void* hid_fp4, int total_rows,
                                void* stream) {
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    if (nemo_mxf4_fp4x2_code_loads_sm120a()) {
        const cudaError_t e = nemo_launch_tc_moe_up_mxfp4_fp4x2(tiles, ntiles, tok_ids, lat_fp4, n_tok, hid_fp4, total_rows, stream);
        if (e != cudaSuccess) cuda_failed("nemo_tc_moe_up_mxfp4_fp4x2: %s", cudaGetErrorString(e));
        return;
    }
#endif
    refuse("nemo_tc_moe_up_mxfp4_fp4x2: requires sm_120a");
}

void nemo_tc_moe_down_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                                  const void* hid_fp4, int total_rows, float* dst, void* stream) {
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    if (nemo_mxf4_fp4x2_code_loads_sm120a()) {
        const cudaError_t e = nemo_launch_tc_moe_down_mxfp4_fp4x2(tiles, ntiles, dst_ids, hid_fp4, total_rows, dst, stream);
        if (e != cudaSuccess) cuda_failed("nemo_tc_moe_down_mxfp4_fp4x2: %s", cudaGetErrorString(e));
        return;
    }
#endif
    refuse("nemo_tc_moe_down_mxfp4_fp4x2: requires sm_120a");
}

void nemo_grouped_mxfp4_fp4(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoExpertBatch& batch,
                            const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa) {
    if (batch.count <= 0) return;
    if (!soa) refuse("nemo_grouped_mxfp4_fp4: requires SOA-repacked experts");
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    if (nemo_mxfp4_fp4_code_loads_sm120a()) {
        const cudaError_t e = nemo_launch_grouped_mxfp4_fp4(n_lat, n_ff, batch, x_q8_1, h_q8_1, out, stream);
        if (e != cudaSuccess) cuda_failed("nemo_grouped_mxfp4_fp4: %s", cudaGetErrorString(e));
        return;
    }
#endif
    nemo_grouped_moe(GgmlType::MXFP4, GgmlType::MXFP4, up_row, down_row, n_lat, n_ff, batch, x_q8_1, h_q8_1, out,
                     stream, true);
}

void nemo_grouped_mxfp4_dedup_fp4(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoDedupBatch& batch,
                                  const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa) {
    if (batch.count <= 0) return;
    if (!soa) refuse("nemo_grouped_mxfp4_dedup_fp4: requires SOA-repacked experts");
#ifdef LAMINA_HAVE_NEMO_MXFP4_FP4
    if (nemo_mxfp4_fp4_code_loads_sm120a()) {
        const cudaError_t e = nemo_launch_grouped_mxfp4_dedup_fp4(n_lat, n_ff, batch, x_q8_1, h_q8_1, out, stream);
        if (e != cudaSuccess) cuda_failed("nemo_grouped_mxfp4_dedup_fp4: %s", cudaGetErrorString(e));
        return;
    }
#endif
    nemo_grouped_mxfp4_dedup(up_row, down_row, n_lat, n_ff, batch, x_q8_1, h_q8_1, out, stream, true);
}

}   // namespace lamina::kernels
