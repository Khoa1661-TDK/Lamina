// include/lamina/kernels/fa_frag.cuh - flash attention in FlashAttention-2's layout on the tensor cores, the
// probabilities kept in registers: a thread holds rows rA (its m-tile's row lane / 4) and rB = rA + 8 of mma.m16n8k16's
// fragments, a row's values on the four lanes of its quad (tig = lane & 3).  The queries as A fragments, a tile's
// online softmax in base 2 (fex2_fm) into the A fragments of the P V step, a quad's sums and maxima: Gemma 4's prompt
// and decode attention (src/gemma4/gemma4_fa.cuh), the qwen35 path's prompt attention (src/qwen35/q36_attn.cuh).
#pragma once

#include "lamina/kernels/fast_math.cuh"
#include "lamina/kernels/warp.cuh"

#include <cmath>

namespace lamina::kernels::fa_frag {

/// v summed over the four lanes of its quad, every lane's
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(kFullMask, v, 1);
    v += __shfl_xor_sync(kFullMask, v, 2);
    return v;
}

/// the largest v of its quad, every lane's
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 2));
    return v;
}

/// The queries of rows rA and rB (FP32 from rowA and rowB) as the A fragments of KS steps of 16 dims: qa[k][0] row
/// rA's dims 16 k + 2 tig, +1, [1] row rB's, [2] / [3] the same 8 dims on; zeros for a row that is not valid
template <int KS>
__device__ __forceinline__ void load_queries(unsigned (&qa)[KS][4], const float* rowA, const float* rowB, bool okA,
                                             bool okB, int tig) {
#pragma unroll
    for (int k = 0; k < KS; ++k) {
        const int d = 16 * k + 2 * tig;
        const float2 x0 = okA ? *reinterpret_cast<const float2*>(rowA + d) : make_float2(0.f, 0.f);
        const float2 x1 = okB ? *reinterpret_cast<const float2*>(rowB + d) : make_float2(0.f, 0.f);
        const float2 x2 = okA ? *reinterpret_cast<const float2*>(rowA + d + 8) : make_float2(0.f, 0.f);
        const float2 x3 = okB ? *reinterpret_cast<const float2*>(rowB + d + 8) : make_float2(0.f, 0.f);
        qa[k][0] = h2(x0.x, x0.y);
        qa[k][1] = h2(x1.x, x1.y);
        qa[k][2] = h2(x2.x, x2.y);
        qa[k][3] = h2(x3.x, x3.y);
    }
}

/// One tile's online softmax for rows rA and rB, in base 2.  The scores s (n-tile n: cells base + 8 n + 2 tig, +1, row
/// rA's in [0], [1], rB's in [2], [3]) times `scale` (log2(e) times the attention's scale) where the row sees the cell,
/// -inf where not: every cell unless the tile is `masked`, else where keepA(cell) / keepB(cell) holds.  The rows'
/// maxima mA and mB, the lane's part of their sums lA and lB (the quad's parts summed once, at the end: quad_sum) and
/// the outputs o rescaled to the new maxima; the probabilities into pa as the A fragments of the P V step, one a
/// 16-cell step.  A row that has seen no cell yet keeps its sums and outputs (its probabilities 0).
template <int NT, int OT, class KeepA, class KeepB>
__device__ __forceinline__ void online_softmax(float (&s)[NT][4], int base, int tig, bool masked, float scale,
                                               KeepA keepA, KeepB keepB, float& mA, float& mB, float& lA, float& lB,
                                               unsigned (&pa)[NT / 2][4], float (&o)[OT][4]) {
    static_assert(NT % 2 == 0, "fa_frag: two 8-cell n-tiles a 16-cell step of P V");
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int cell = base + 8 * n + 2 * tig + e;
            const bool seeA = !masked || keepA(cell), seeB = !masked || keepB(cell);
            s[n][e] = seeA ? s[n][e] * scale : -INFINITY;
            s[n][2 + e] = seeB ? s[n][2 + e] * scale : -INFINITY;
            xA = fmaxf(xA, s[n][e]);
            xB = fmaxf(xB, s[n][2 + e]);
        }
    xA = quad_max(xA);
    xB = quad_max(xB);
    const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
    const bool eA = nA == -INFINITY, eB = nB == -INFINITY;   // no cell seen yet
    const float aA = eA ? 1.f : fex2_fm(mA - nA), aB = eB ? 1.f : fex2_fm(mB - nB);
    mA = nA;
    mB = nB;
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const float p0A = eA ? 0.f : fex2_fm(s[n][0] - nA), p1A = eA ? 0.f : fex2_fm(s[n][1] - nA);
        const float p0B = eB ? 0.f : fex2_fm(s[n][2] - nB), p1B = eB ? 0.f : fex2_fm(s[n][3] - nB);
        sA += p0A + p1A;
        sB += p0B + p1B;
        pa[n >> 1][(n & 1) * 2] = h2(p0A, p1A);
        pa[n >> 1][(n & 1) * 2 + 1] = h2(p0B, p1B);
    }
    lA = lA * aA + sA;
    lB = lB * aB + sB;
#pragma unroll
    for (int n = 0; n < OT; ++n) {
        o[n][0] *= aA;
        o[n][1] *= aA;
        o[n][2] *= aB;
        o[n][3] *= aB;
    }
}

}   // namespace lamina::kernels::fa_frag
