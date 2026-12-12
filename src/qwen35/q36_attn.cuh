// src/qwen35/q36_attn.cuh - the qwen35 path's prompt attention on the tensor cores (flash attention, causal, the cache
// in FP16 or q8_0 rows), in FlashAttention-2's layout: a block takes kRows query rows (its tokens' G query heads of one
// KV head, row r: token r / G, head r % G) and walks the cells its last token sees in tiles of kBc.  Warp w owns m-tile
// w whole: its rows' scores over a tile's cells (Q's FP16 fragments in registers, K through ldmatrix), their online
// softmax inside the warp (a row's cells on its quad; the sums kept per lane until the end), the probabilities as the
// value products' A fragments (registers, no shared memory), and its rows' 256 outputs (V through ldmatrix.trans).
// The tiles in two FP16 stages (lamina/kernels/fa_tile64.cuh's layout and loader), one barrier a tile: FP16 cells
// through cp.async; q8_0 cells as each thread's own 16-byte pieces through cp.async into a raw stage, which the same
// thread turns into the FP16 stage the next tile reads (no barrier between: a thread reads only what it copied).  The
// longest blocks (a chunk's last tokens) first.  exp2 on the scores times scale * log2(e): the probabilities enter the
// products in FP16.  The output, divided by the sum and times sigmoid(gate), goes to `out` [T][H][256].
#pragma once

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/fa_tile64.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace q36a {

using lamina::kernels::cp_async16;
using lamina::kernels::cp_commit;
using lamina::kernels::cp_wait;
using lamina::kernels::gated;
using lamina::kernels::h2;
using lamina::kernels::ldsm4;
using lamina::kernels::ldsm4t;
using lamina::kernels::mma16816;
namespace fa64 = lamina::kernels::fa64;

constexpr int kHD = 256;                    // the head size
constexpr int kQ8Row = kHD + 16;            // a q8_0 cell: its 256 values in int8, then its eight blocks' FP16 scales
constexpr int kRows = 128;                  // query rows a block
constexpr int kBc = fa64::kBc;              // cells a tile
constexpr int kThreads = kRows / 16 * 32;   // a warp an m-tile
using lamina::kernels::kLog2e;
struct Smem {   // the FP16 stages; q8_0: then a tile's raw values, K's and V's (kHD bytes a cell)
    __half k[2][kBc * kHD];
    __half v[2][kBc * kHD];
};
constexpr size_t kRawBytes = 2 * kBc * kHD;
constexpr size_t smem_bytes(bool q8) { return sizeof(Smem) + (q8 ? kRawBytes : 0); }
constexpr int kRawPer = kBc * kHD / 16 / kThreads;   // a thread's 16-byte pieces of a raw K (V) tile
static_assert(kBc * kHD / 16 % kThreads == 0, "the raw tiles' pieces over the block");

using lamina::kernels::fex2_fm;

/// This thread's pieces of cells [0, n) of a q8_0 tile into `raw` (K's, then V's), their blocks' scales into d
__device__ __forceinline__ void raw_load(uint8_t* raw, const uint8_t* kq, const uint8_t* vq, int n,
                                         float (&d)[2][kRawPer]) {
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int k = 0; k < kRawPer; ++k) {
            const int i = (int) threadIdx.x + kThreads * k, c = i >> 4, j = i & 15;
            uint8_t* dst = raw + s * kBc * kHD + c * kHD + j * 16;
            if (c < n) {
                const uint8_t* row = (s ? vq : kq) + (size_t) c * kQ8Row;
                cp_async16(dst, row + j * 16);
                d[s][k] = __half2float(reinterpret_cast<const __half*>(row + kHD)[j >> 1]);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                d[s][k] = 0.f;
            }
        }
}

/// This thread's pieces of `raw` into the FP16 stage, each value times its block's scale
__device__ __forceinline__ void raw_store(__half* k16, __half* v16, const uint8_t* raw, const float (&d)[2][kRawPer]) {
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int k = 0; k < kRawPer; ++k) {
            const int i = (int) threadIdx.x + kThreads * k, c = i >> 4, j = i & 15;
            const uint4 r = *reinterpret_cast<const uint4*>(raw + s * kBc * kHD + c * kHD + j * 16);
            const int8_t* b = reinterpret_cast<const int8_t*>(&r);
            const float x = d[s][k];
            __half* dst = s ? v16 : k16;
            *reinterpret_cast<uint4*>(dst + fa64::kv_at<kHD>(c, 2 * j)) = make_uint4(
                h2(b[0] * x, b[1] * x), h2(b[2] * x, b[3] * x), h2(b[4] * x, b[5] * x), h2(b[6] * x, b[7] * x));
            *reinterpret_cast<uint4*>(dst + fa64::kv_at<kHD>(c, 2 * j + 1)) = make_uint4(
                h2(b[8] * x, b[9] * x), h2(b[10] * x, b[11] * x), h2(b[12] * x, b[13] * x), h2(b[14] * x, b[15] * x));
        }
}

/// A chunk's attention in parts of each block's tiles (grid z, parts_for): part z's outputs before the division (part
/// 0's in o0, the output's own buffer; the others' in o), its rows' maxima of the scores times scale * log2(e) (m) and
/// their sums (l), row r = token * H + head; k_fa_merge joins them.  o0 null: one part, the outputs themselves.
struct Parts {
    float* o0 = nullptr;   // [T * H][kHD]
    float* o = nullptr;    // [parts - 1][T * H][kHD]
    float* m = nullptr;    // [parts][T * H]
    float* l = nullptr;    // [parts][T * H]
};
constexpr int kMaxParts = 4;
constexpr double kPartCost = 0.02;   // a part's cost against the share of the waves it fills (the merge, Q's loads)
/// The parts the scratch of `floats` holds for `rows` (T * H) rows: part 0 in the output, each other part's outputs
/// and every part's maxima and sums in the scratch
inline int parts_room(size_t floats, size_t rows) { return (int) ((floats + rows * kHD) / (rows * (kHD + 2))); }
/// The parts the blocks of a chunk take: 1, or where a chunk at depth (p0 >= T: its blocks' cells about equal, the
/// longest first no longer filling the last wave) leaves the device's last wave of `slots` blocks partly empty, the
/// count up to `most` that fills its waves best for its cost
inline int parts_for(int blocks, int slots, int most, int p0, int T) {
    if (slots <= 0 || blocks <= 0 || p0 < T) return 1;
    auto score = [&](int s) {   // the waves' share the blocks of s parts fill, less the parts' cost
        const int64_t b = (int64_t) blocks * s;
        return (double) b / (double) ((b + slots - 1) / slots * slots) - kPartCost * (s - 1);
    };
    int best = 1;
    for (int s = 2; s <= std::min(most, kMaxParts); ++s)
        if (score(s) > score(best)) best = s;
    return best;
}

/// A prompt chunk's attention: T tokens at positions p0 + t, the cache (FP16, [HKV][ctx][256], or q8_0 rows with Q8)
/// holding every cell up to p0 + T - 1, queries q and gates [T][H][256] (FP32).  grid (ceil(T / (kRows / G)), HKV,
/// parts), block kThreads, shared smem_bytes(Q8).
template <int G, bool Q8>
__global__ void __launch_bounds__(kThreads, 1) k_fa_prompt(const float* __restrict__ q, const __half* __restrict__ kc,
                                                           const __half* __restrict__ vc,
                                                           const float* __restrict__ gate, float* __restrict__ out,
                                                           int T, int H, int ctx, int p0, float scale, Parts parts) {
    constexpr int TT = kRows / G;   // tokens a block
    extern __shared__ __align__(16) unsigned char fa_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(fa_raw);
    uint8_t* const raw = fa_raw + sizeof(Smem);
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, tig = lane & 3;
    const int li = lane >> 3, lr = lane & 7;   // ldmatrix: this lane's matrix and row in it
    const int kvh = (int) blockIdx.y, t0 = ((int) gridDim.x - 1 - (int) blockIdx.x) * TT;
    // this thread's two rows of the m-tile, their tokens and positions (a padding row sees nothing)
    const int rA = w * 16 + (lane >> 2), rB = rA + 8;
    const int tA = t0 + rA / G, tB = t0 + rB / G;
    const bool okA = rA < TT * G && tA < T, okB = rB < TT * G && tB < T;
    const int posA = okA ? p0 + tA : -1, posB = okB ? p0 + tB : -1;
    const size_t qA = okA ? ((size_t) tA * H + kvh * G + rA % G) * kHD : 0;
    const size_t qB = okB ? ((size_t) tB * H + kvh * G + rB % G) * kHD : 0;
    // the queries as A fragments: a0 (row rA, dims 16k + 2 tig, +1), a1 (row rB), a2 / a3 the same 8 dims on
    unsigned qa[16][4];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = 16 * k + 2 * tig;
        const float2 x0 = okA ? *reinterpret_cast<const float2*>(q + qA + d) : make_float2(0.f, 0.f);
        const float2 x1 = okB ? *reinterpret_cast<const float2*>(q + qB + d) : make_float2(0.f, 0.f);
        const float2 x2 = okA ? *reinterpret_cast<const float2*>(q + qA + d + 8) : make_float2(0.f, 0.f);
        const float2 x3 = okB ? *reinterpret_cast<const float2*>(q + qB + d + 8) : make_float2(0.f, 0.f);
        qa[k][0] = h2(x0.x, x0.y);
        qa[k][1] = h2(x1.x, x1.y);
        qa[k][2] = h2(x2.x, x2.y);
        qa[k][3] = h2(x3.x, x3.y);
    }
    const int n_cells = p0 + min(t0 + TT, T);   // the block's last token sees the cells below this
    const int n_tiles = (n_cells + kBc - 1) / kBc;
    // this part's tiles [it0, it1) of the block's
    const int np = (int) gridDim.z, z = (int) blockIdx.z;
    const int it0 = (int) ((int64_t) n_tiles * z / np), it1 = (int) ((int64_t) n_tiles * (z + 1) / np);
    const int open = p0 + t0;   // every row sees the cells up to this one: a tile below it needs no mask
    const __half* kh = kc + (size_t) kvh * ctx * kHD;
    const __half* vh = vc + (size_t) kvh * ctx * kHD;
    const uint8_t* kq = reinterpret_cast<const uint8_t*>(kc) + (size_t) kvh * ctx * kQ8Row;
    const uint8_t* vq = reinterpret_cast<const uint8_t*>(vc) + (size_t) kvh * ctx * kQ8Row;
    const float sl2 = scale * kLog2e;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    float o[32][4];   // n-tile n: dims 8 n .. + 7 of rows rA (0, 1) and rB (2, 3)
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float d[2][kRawPer];        // q8_0: the scales of this thread's raw pieces
    const int b0 = it0 * kBc;   // the part's first cell
    if (it0 < it1) {
        if constexpr (Q8) {
            raw_load(raw, kq + (size_t) b0 * kQ8Row, vq + (size_t) b0 * kQ8Row, min(kBc, n_cells - b0), d);
            cp_commit();
            cp_wait<0>();
            raw_store(sm.k[0], sm.v[0], raw, d);
            if (it0 + 1 < it1) {
                const int nb = b0 + kBc;
                raw_load(raw, kq + (size_t) nb * kQ8Row, vq + (size_t) nb * kQ8Row, n_cells - nb, d);
            }
            cp_commit();
        } else {
            fa64::load_tile<kHD, kHD>(sm.k[0], kh + (size_t) b0 * kHD, min(kBc, n_cells - b0));
            fa64::load_tile<kHD, kHD>(sm.v[0], vh + (size_t) b0 * kHD, min(kBc, n_cells - b0));
            cp_commit();
            cp_wait<0>();
        }
    }
    __syncthreads();
    for (int it = it0; it < it1; ++it) {
        const int st = (it - it0) & 1, base = it * kBc;
        if constexpr (!Q8) {   // the next tile into the other stage, read last before the barrier that ended the tile
                               // before
            if (it + 1 < it1) {
                const int nb = base + kBc, n = min(kBc, n_cells - nb);
                fa64::load_tile<kHD, kHD>(sm.k[st ^ 1], kh + (size_t) nb * kHD, n);
                fa64::load_tile<kHD, kHD>(sm.v[st ^ 1], vh + (size_t) nb * kHD, n);
            }
            cp_commit();
        }
        // the scores: n-tile n holds cells base + 8 n .. + 7
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        const __half* kt = sm.k[st];
#pragma unroll
        for (int k = 0; k < 16; ++k)
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned b[4];
                ldsm4(b, kt + fa64::kv_at<kHD>(np * 16 + ((li >> 1) << 3) + lr, 2 * k + (li & 1)));
                mma16816(s[2 * np], qa[k], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[k], b[2], b[3]);
            }
        // the mask at the block's diagonal, the rows' maxima over their quads
        const bool masked = base + kBc - 1 > open;
        float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int cell = base + 8 * n + 2 * tig + e;
                s[n][e] = !masked || cell <= posA ? s[n][e] * sl2 : -INFINITY;
                s[n][2 + e] = !masked || cell <= posB ? s[n][2 + e] * sl2 : -INFINITY;
                xA = fmaxf(xA, s[n][e]);
                xB = fmaxf(xB, s[n][2 + e]);
            }
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
        const bool eA = nA == -INFINITY, eB = nB == -INFINITY;   // no cell seen yet (a padding row)
        const float aA = eA ? 1.f : fex2_fm(mA - nA), aB = eB ? 1.f : fex2_fm(mB - nB);
        mA = nA;
        mB = nB;
        // the probabilities as the A fragments of the tile's two 16-cell steps, the lane's part of the rows' sums
        unsigned pa[2][4];
        float sA = 0.f, sB = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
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
        for (int n = 0; n < 32; ++n) {
            o[n][0] *= aA;
            o[n][1] *= aA;
            o[n][2] *= aB;
            o[n][3] *= aB;
        }
        const __half* vt = sm.v[st];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int n2 = 0; n2 < 16; ++n2) {
                unsigned b[4];
                ldsm4t(b, vt + fa64::kv_at<kHD>(16 * kk + ((li & 1) << 3) + lr, 2 * n2 + (li >> 1)));
                mma16816(o[2 * n2], pa[kk], b[0], b[1]);
                mma16816(o[2 * n2 + 1], pa[kk], b[2], b[3]);
            }
        if constexpr (Q8) {   // the next tile's pieces into the other stage, the one after it into the raw stage
            if (it + 1 < it1) {
                cp_wait<0>();
                raw_store(sm.k[st ^ 1], sm.v[st ^ 1], raw, d);
                if (it + 2 < it1) {
                    const int nb = base + 2 * kBc;
                    raw_load(raw, kq + (size_t) nb * kQ8Row, vq + (size_t) nb * kQ8Row, n_cells - nb, d);
                }
                cp_commit();
            }
        } else {
            cp_wait<0>();
        }
        __syncthreads();   // the other stage written, this one read by every warp
    }
    // the output: divided by the rows' sums, times sigmoid(gate)
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    if (parts.o0 != nullptr) {                  // a part's: the outputs before the division, the rows' maxima and sums
        const size_t pz = (size_t) z * T * H;   // the part's rows
        float* const po = z == 0 ? parts.o0 : parts.o + (pz - (size_t) T * H) * kHD;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            const int dn = n * 8 + 2 * tig;
            if (okA) *reinterpret_cast<float2*>(po + qA + dn) = make_float2(o[n][0], o[n][1]);
            if (okB) *reinterpret_cast<float2*>(po + qB + dn) = make_float2(o[n][2], o[n][3]);
        }
        if (tig == 0 && okA) {
            parts.m[pz + qA / kHD] = mA;
            parts.l[pz + qA / kHD] = lA;
        }
        if (tig == 0 && okB) {
            parts.m[pz + qB / kHD] = mB;
            parts.l[pz + qB / kHD] = lB;
        }
        return;
    }
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int dn = n * 8 + 2 * tig;
        if (okA) {
            const float2 g = *reinterpret_cast<const float2*>(gate + qA + dn);
            *reinterpret_cast<float2*>(out + qA + dn) = make_float2(gated(o[n][0] * iA, g.x), gated(o[n][1] * iA, g.y));
        }
        if (okB) {
            const float2 g = *reinterpret_cast<const float2*>(gate + qB + dn);
            *reinterpret_cast<float2*>(out + qB + dn) = make_float2(gated(o[n][2] * iB, g.x), gated(o[n][3] * iB, g.y));
        }
    }
}

/// The parts joined: row blockIdx.x's outputs, each part's weighted by 2^(its maximum - the largest), divided by the
/// weighted sums, times sigmoid(gate), into `out` (part 0's buffer may be it: a thread reads its value first).
/// `rows`: T * H.  grid (rows), block kHD.
__global__ void __launch_bounds__(kHD) k_fa_merge(Parts parts, int n_parts, int rows, const float* __restrict__ gate,
                                                  float* out) {
    const int r = (int) blockIdx.x, d = (int) threadIdx.x;
    float mx = -INFINITY;
    for (int z = 0; z < n_parts; ++z) mx = fmaxf(mx, parts.m[(size_t) z * rows + r]);
    float l = 0.f, o = 0.f;
    for (int z = 0; z < n_parts; ++z) {
        const float mz = parts.m[(size_t) z * rows + r];
        if (mz == -INFINITY) continue;   // (a part of no cell)
        const float w = fex2_fm(mz - mx);
        l += parts.l[(size_t) z * rows + r] * w;
        const float* oz = z == 0 ? parts.o0 : parts.o + (size_t) (z - 1) * rows * kHD;
        o += oz[(size_t) r * kHD + d] * w;
    }
    const size_t i = (size_t) r * kHD + d;
    out[i] = gated(l > 0.f ? o / l : 0.f, gate[i]);
}

}   // namespace q36a
