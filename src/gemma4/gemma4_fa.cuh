// src/gemma4/gemma4_fa.cuh - Gemma 4's prompt attention on the tensor cores (flash attention in FlashAttention-2's
// layout, as the qwen35 path's q36_attn.cuh): a block takes rows<HD>() query rows of one KV head (row r: token r / G,
// query head r % G of the KV head's G) and walks the cells its tokens see (causal; a window layer's last `window`
// positions) in tiles of kBc.  A warp holds 256 dims of its m-tile's 16 rows: a 256-wide head whole, a 512-wide one in
// halves on two warps, whose scores are summed through shared memory.  Q's FP16 fragments in registers, K through
// ldmatrix, the online softmax on a row's quad, the probabilities as the value products' A fragments, V through
// ldmatrix.trans.  One stage each for K and V (the layout of lamina/kernels/fa_tile64.cuh), two barriers a tile: a
// tile's K is loaded while the tile before has its values summed, its V while its scores are taken.  Scores in FP32 at
// scale 1 (the q norm scales), probabilities in FP16, the outputs in FP32.  A window layer's chunk keeps its own K and
// V apart (Src::sk, sv) until the chunk is done: its ring holds the cells before the chunk.  The full layers' decode
// attention (k_fa_dec) is the same arithmetic split over chunks of cells (flash-decoding).  Included by
// gemma4_engine.cu after its headers, inside its anonymous namespace.
#pragma once

namespace g4fa {

using lamina::kernels::cp_async16;
using lamina::kernels::cp_commit;
using lamina::kernels::cp_wait;
using lamina::kernels::h2;
using lamina::kernels::ldsm4;
using lamina::kernels::ldsm4t;
using lamina::kernels::mma16816;
namespace fa64 = lamina::kernels::fa64;

constexpr int kBc = 32;          // cells a tile
constexpr int kSRow = kBc + 8;   // a row's floats in the halves' scores: a half-warp's four rows on distinct banks
constexpr int kWarps = lamina::gemma4::sizes::kFaWarps;   // warps a block
constexpr int kThreads = 32 * kWarps;                     // threads a block
constexpr int kDW = lamina::gemma4::sizes::kFaWarpDims;   // a warp's dims of its rows
constexpr int kQSteps = kDW / 16;                         // the scores' k steps a warp takes
constexpr int kOTiles = kDW / 8;                          // a warp's 8-dim output tiles

/// warps an m-tile (a 512-wide head's halves), query rows a block
template <int HD> __host__ __device__ constexpr int halves() { return HD / kDW; }
template <int HD> __host__ __device__ constexpr int rows() { return lamina::gemma4::sizes::fa_rows(HD); }

template <int HD> struct Smem {
    __half k[kBc * HD];
    __half v[kBc * HD];
    float s[halves<HD>() > 1 ? halves<HD>() * rows<HD>() * kSRow : 1];   // each half's scores [half][row][cell]
};

/// A layer's cells as the prompt attention reads them: [HKV][cap][HD] FP16 by position (a window layer's ring by
/// position modulo `ring`); a window layer's chunk's own rows at positions p0 + t in sk / sv [T][HKV][HD] (null: in the
/// cells)
struct Src {
    const __half* k = nullptr;
    const __half* v = nullptr;
    int cap = 0, ring = 0;
    const __half* sk = nullptr;
    const __half* sv = nullptr;
};

using lamina::kernels::fex2_fm;
using lamina::kernels::kLog2e;

/// a position's cell: its own, or a window layer's place in its ring (the position modulo `ring`)
__device__ __forceinline__ int cell_slot(int pos, int ring) { return ring ? pos % ring : pos; }

/// Cells base .. base + n - 1 of KV head kvh (K's or V's: `cells`, `chunk`) into a tile through cp.async, zeros past
/// them (which the mask keeps out).  A whole tile in one place (the cells without the ring's wrap, or the chunk's own
/// rows), its rows a stride apart: each thread copies the same 16-byte piece of every (kThreads / (HD / 8))-th cell, at
/// offsets of its first; any other tile a piece at a time, each cell's place its own.
template <int HD>
__device__ __forceinline__ void load(__half* dst, const __half* cells, const __half* chunk, const Src& s, int kvh,
                                     int HKV, int base, int n, int p0) {
    constexpr int J = HD / 8, STEP = kThreads / J, PER = kBc / STEP;   // a cell's pieces, a thread's cells
    const __half* row0 = nullptr;
    size_t stride = 0;
    if (n == kBc) {
        if (chunk != nullptr && base >= p0) {
            row0 = chunk + ((size_t) (base - p0) * HKV + kvh) * HD;
            stride = (size_t) HKV * HD;
        } else if (chunk == nullptr || base + kBc <= p0) {
            const int slot = cell_slot(base, s.ring);
            if (slot + kBc <= (s.ring ? s.ring : s.cap)) {
                row0 = cells + ((size_t) kvh * s.cap + slot) * HD;
                stride = HD;
            }
        }
    }
    if (row0 != nullptr) {
        const int j = (int) threadIdx.x % J, c0 = (int) threadIdx.x / J;
        const __half* g = row0 + c0 * stride + j * 8;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            cp_async16(dst + fa64::kv_at<HD>(c0 + STEP * k, j), g + (size_t) k * STEP * stride);
        return;
    }
    for (int i = (int) threadIdx.x; i < kBc * J; i += kThreads) {
        const int c = i / J, j = i % J;
        __half* d = dst + fa64::kv_at<HD>(c, j);
        if (c < n) {
            const int p = base + c;
            const __half* row = chunk != nullptr && p >= p0
                                    ? chunk + ((size_t) (p - p0) * HKV + kvh) * HD
                                    : cells + ((size_t) kvh * s.cap + cell_slot(p, s.ring)) * HD;
            cp_async16(d, row + j * 8);
        } else {
            *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
        }
    }
}

/// T query rows' heads at positions p0 + t (q: [T][H][HD], FP32) over their cells into out [T][H][HD].  `window` > 0: a
/// row sees the positions within `window` of its own.  PICTURES: `see` holds the last position row t sees, past its own
/// for a picture's rows (its picture's last: the chunk's own cells); else causal (a kernel of its own: the text's
/// prompts ran 2% slower through the checks).  grid (ceil(T / (rows<HD>() / G)), HKV), block kThreads, dynamic shared
/// sizeof(Smem<HD>).
template <int HD, bool PICTURES>
__global__ void __launch_bounds__(kThreads, 1) k_fa(const float* __restrict__ q, Src src, float* __restrict__ out,
                                                    int T, int H, int p0, int window, const int32_t* __restrict__ see) {
    constexpr int R = rows<HD>(), NH = halves<HD>(), MT = kWarps / NH;
    extern __shared__ __align__(16) unsigned char fa_raw[];
    Smem<HD>& sm = *reinterpret_cast<Smem<HD>*>(fa_raw);
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, tig = lane & 3;
    const int li = lane >> 3, lr = lane & 7;   // ldmatrix: this lane's matrix and row in it
    const int mt = w % MT, hf = w / MT;        // the warp's m-tile and its half of the dims
    const int HKV = (int) gridDim.y, G = H / HKV, TT = R / G;
    const int kvh = (int) blockIdx.y, t0 = ((int) gridDim.x - 1 - (int) blockIdx.x) * TT;   // the longest first
    // this thread's two rows of the m-tile, their tokens and positions (a padding row sees nothing)
    const int rA = mt * 16 + (lane >> 2), rB = rA + 8;
    const int tA = t0 + rA / G, tB = t0 + rB / G;
    const bool okA = rA < TT * G && tA < T, okB = rB < TT * G && tB < T;
    const int posA = p0 + tA, posB = p0 + tB;
    const int upA = PICTURES && okA ? see[tA] : posA, upB = PICTURES && okB ? see[tB] : posB;
    const size_t qA = okA ? ((size_t) tA * H + kvh * G + rA % G) * HD + hf * kDW : 0;
    const size_t qB = okB ? ((size_t) tB * H + kvh * G + rB % G) * HD + hf * kDW : 0;
    // the queries as A fragments: a0 (row rA, dims 16k + 2 tig, +1), a1 (row rB), a2 / a3 the same 8 dims on
    unsigned qa[kQSteps][4];
#pragma unroll
    for (int k = 0; k < kQSteps; ++k) {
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
    // the cells the block's rows see: [lo, hi)
    int hi = p0 + min(t0 + TT, T);
    const int lo = window > 0 ? max(0, p0 + t0 - window + 1) : 0;
    // every row sees the cells [open_lo, open_hi): a tile within them needs no mask (a padding row's sums are not
    // written)
    const int open_hi = p0 + t0 + 1, open_lo = window > 0 ? hi - window : 0;
    if constexpr (PICTURES) {   // a picture's rows see to its end
        __shared__ int hi_s;
        if (threadIdx.x == 0) hi_s = hi;
        __syncthreads();
        if (okA) atomicMax(&hi_s, upA + 1);
        if (okB) atomicMax(&hi_s, upB + 1);
        __syncthreads();
        hi = hi_s;
    }
    const int n_tiles = (hi - lo + kBc - 1) / kBc;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    float o[kOTiles][4];   // n-tile n: dims 8 n .. + 7 of the warp's half, rows rA (0, 1) and rB (2, 3)
#pragma unroll
    for (int n = 0; n < kOTiles; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    load<HD>(sm.k, src.k, src.sk, src, kvh, HKV, lo, min(kBc, hi - lo), p0);
    cp_commit();
    load<HD>(sm.v, src.v, src.sv, src, kvh, HKV, lo, min(kBc, hi - lo), p0);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    for (int it = 0; it < n_tiles; ++it) {
        const int base = lo + it * kBc;
        // the scores over the warp's dims: n-tile n holds cells base + 8 n .. + 7
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < kQSteps; ++k)
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned b[4];
                ldsm4(b, sm.k + fa64::kv_at<HD>(np * 16 + ((li >> 1) << 3) + lr, hf * (kDW / 8) + 2 * k + (li & 1)));
                mma16816(s[2 * np], qa[k], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[k], b[2], b[3]);
            }
        if constexpr (NH > 1) {   // this half's scores for the other's warp
            float* mine = sm.s + hf * R * kSRow;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = 8 * n + 2 * tig;
                *reinterpret_cast<float2*>(mine + rA * kSRow + c) = make_float2(s[n][0], s[n][1]);
                *reinterpret_cast<float2*>(mine + rB * kSRow + c) = make_float2(s[n][2], s[n][3]);
            }
        }
        cp_wait<0>();      // this tile's V (loaded while the scores were taken)
        __syncthreads();   // K read, V in place (and the halves' scores written): the next tile's K into its stage
        if (it + 1 < n_tiles) load<HD>(sm.k, src.k, src.sk, src, kvh, HKV, base + kBc, min(kBc, hi - base - kBc), p0);
        cp_commit();
        if constexpr (NH > 1) {   // the other half's scores added (the same sum on both warps)
            const float* other = sm.s + (1 - hf) * R * kSRow;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = 8 * n + 2 * tig;
                const float2 a = *reinterpret_cast<const float2*>(other + rA * kSRow + c);
                const float2 b = *reinterpret_cast<const float2*>(other + rB * kSRow + c);
                s[n][0] += a.x;
                s[n][1] += a.y;
                s[n][2] += b.x;
                s[n][3] += b.y;
            }
        }
        // the mask (causal, the window) where a row of the block may not see a cell of the tile, the rows' maxima over
        // their quads
        const bool masked = base + kBc > open_hi || base < open_lo;
        float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int cell = base + 8 * n + 2 * tig + e;
                const bool seeA = !masked || (okA && cell <= upA && (window == 0 || cell > posA - window));
                const bool seeB = !masked || (okB && cell <= upB && (window == 0 || cell > posB - window));
                s[n][e] = seeA ? s[n][e] * kLog2e : -INFINITY;
                s[n][2 + e] = seeB ? s[n][2 + e] * kLog2e : -INFINITY;
                xA = fmaxf(xA, s[n][e]);
                xB = fmaxf(xB, s[n][2 + e]);
            }
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
        const bool eA = nA == -INFINITY, eB = nB == -INFINITY;   // no cell seen yet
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
        for (int n = 0; n < kOTiles; ++n) {
            o[n][0] *= aA;
            o[n][1] *= aA;
            o[n][2] *= aB;
            o[n][3] *= aB;
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int n2 = 0; n2 < kOTiles / 2; ++n2) {
                unsigned b[4];
                ldsm4t(b, sm.v + fa64::kv_at<HD>(16 * kk + ((li & 1) << 3) + lr, hf * (kDW / 8) + 2 * n2 + (li >> 1)));
                mma16816(o[2 * n2], pa[kk], b[0], b[1]);
                mma16816(o[2 * n2 + 1], pa[kk], b[2], b[3]);
            }
        cp_wait<0>();      // the next tile's K
        __syncthreads();   // V read, the next K in place: the next tile's V into its stage
        if (it + 1 < n_tiles) load<HD>(sm.v, src.v, src.sv, src, kvh, HKV, base + kBc, min(kBc, hi - base - kBc), p0);
        cp_commit();
    }
    // the output divided by the rows' sums
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int n = 0; n < kOTiles; ++n) {
        const int dn = n * 8 + 2 * tig;
        if (okA) *reinterpret_cast<float2*>(out + qA + dn) = make_float2(o[n][0] * iA, o[n][1] * iA);
        if (okB) *reinterpret_cast<float2*>(out + qB + dn) = make_float2(o[n][2] * iB, o[n][3] * iB);
    }
}

// ------------------------------------------------------------------------------------------------ decode attention
constexpr int kDecDW = 128;   // a decode warp's dims of its rows
constexpr int kDecBc = 16;    // cells a decode tile

/// a decode block's m-tiles: MT, and a quarter of a 512-wide head's dims (or a half of a 256-wide one) a warp
template <int HD> __host__ __device__ constexpr int dec_parts() { return HD / kDecDW; }
template <int HD, int MT> __host__ __device__ constexpr int dec_threads() { return 32 * MT * dec_parts<HD>(); }
template <int HD, int MT> struct DecSmem {
    __half k[kDecBc * HD];
    __half v[kDecBc * HD];
    float s[dec_parts<HD>() * MT * 16 * kDecBc];   // each part's scores [part][row][cell]
};

/// Decode attention on the tensor cores (flash-decoding): T <= kMaxT rows at positions *pos0 + t, each seeing the cells
/// [lo_r, p_r] (a full layer: from 0; a window layer: its last `window` positions).  A block takes one chunk of
/// `chunk` cells of one KV head for MT m-tiles of the T G query rows (row r: token r / G, query head r % G; grid z:
/// the next MT m-tiles), the layout of k_fa: a warp a part of the dims (kDecDW) of its m-tile, the parts' scores summed
/// through shared memory, K and V in tiles of kDecBc cells.  Writes each row's partial accumulator, maximum and sum for
/// the chunk as k_attn_dec does (k_attn_merge combines them); a chunk past a row's cells writes nothing for it.  grid
/// (n_chunk, HKV, ceil(T G / (16 MT))), block dec_threads<HD, MT>(), dynamic shared sizeof(DecSmem<HD, MT>).
template <int HD, int MT>
__global__ void __launch_bounds__(dec_threads<HD, MT>())
k_fa_dec(const float* __restrict__ q, Src c, const int32_t* __restrict__ pos0, int T, int H, int window, int chunk,
         int n_chunk, float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl) {
    constexpr int NP = dec_parts<HD>(), KS = kDecDW / 16, OT = kDecDW / 8, J = HD / 8, R = 16 * MT;
    extern __shared__ __align__(16) unsigned char dec_raw[];
    DecSmem<HD, MT>& sm = *reinterpret_cast<DecSmem<HD, MT>*>(dec_raw);
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, tig = lane & 3;
    const int li = lane >> 3, lr = lane & 7;
    const int mt = w % MT, part = w / MT;
    const int HKV = (int) gridDim.y, G = H / HKV, n_rows = T * G;
    const int kvh = (int) blockIdx.y, row0 = (int) blockIdx.z * R;
    const int rA = row0 + mt * 16 + (lane >> 2), rB = rA + 8;
    const bool okA = rA < n_rows, okB = rB < n_rows;
    const int tA = rA / G, tB = rB / G;
    const int p_first = *pos0, posA = p_first + tA, posB = p_first + tB;
    const int lo = window > 0 ? max(0, p_first - window + 1) : 0;
    const int t_first = row0 / G, t_last = (min(n_rows, row0 + R) - 1) / G;   // the block's tokens
    const int c0 = lo + (int) blockIdx.x * chunk;
    const int end = min(c0 + chunk, p_first + t_last + 1);
    if (c0 >= end) return;
    // every row of the block sees the cells [open_lo, open_hi): a tile within them needs no mask
    const int open_hi = p_first + t_first + 1, open_lo = window > 0 ? p_first + t_last - window + 1 : 0;
    auto load = [&](__half* dst, const __half* cells, int base) {   // a tile's cells from base, zeros past `end`
        const int n = min(kDecBc, end - base);
        for (int i = (int) threadIdx.x; i < kDecBc * J; i += dec_threads<HD, MT>()) {
            const int cell = i / J, j = i % J;
            __half* d = dst + fa64::kv_at<HD>(cell, j);
            if (cell < n) {
                const int p = base + cell;
                cp_async16(d, cells + ((size_t) kvh * c.cap + cell_slot(p, c.ring)) * HD + j * 8);
            } else {
                *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    const size_t qA = okA ? ((size_t) tA * H + kvh * G + rA % G) * HD + part * kDecDW : 0;
    const size_t qB = okB ? ((size_t) tB * H + kvh * G + rB % G) * HD + part * kDecDW : 0;
    unsigned qa[KS][4];
#pragma unroll
    for (int k = 0; k < KS; ++k) {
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
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    float o[OT][4];   // n-tile n: dims 8 n .. + 7 of the warp's part, rows rA (0, 1) and rB (2, 3)
#pragma unroll
    for (int n = 0; n < OT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    load(sm.k, c.k, c0);
    cp_commit();
    load(sm.v, c.v, c0);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    for (int base = c0; base < end; base += kDecBc) {
        float s[2][4] = {};   // n-tile n: cells base + 8 n .. + 7
#pragma unroll
        for (int k = 0; k < KS; ++k) {
            unsigned b[4];
            ldsm4(b, sm.k + fa64::kv_at<HD>(((li >> 1) << 3) + lr, part * (kDecDW / 8) + 2 * k + (li & 1)));
            mma16816(s[0], qa[k], b[0], b[1]);
            mma16816(s[1], qa[k], b[2], b[3]);
        }
        float* mine = sm.s + (part * R + mt * 16) * kDecBc;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int cell = 8 * n + 2 * tig;
            *reinterpret_cast<float2*>(mine + (lane >> 2) * kDecBc + cell) = make_float2(s[n][0], s[n][1]);
            *reinterpret_cast<float2*>(mine + ((lane >> 2) + 8) * kDecBc + cell) = make_float2(s[n][2], s[n][3]);
        }
        cp_wait<0>();      // this tile's V
        __syncthreads();   // K read, V in place, the parts' scores written: the next tile's K into its stage
        if (base + kDecBc < end) load(sm.k, c.k, base + kDecBc);
        cp_commit();
#pragma unroll
        for (int other = 0; other < NP; ++other) {   // the other parts' scores added (the same sums on each part)
            if (other == part) continue;
            const float* their = sm.s + (other * R + mt * 16) * kDecBc;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int cell = 8 * n + 2 * tig;
                const float2 a = *reinterpret_cast<const float2*>(their + (lane >> 2) * kDecBc + cell);
                const float2 b = *reinterpret_cast<const float2*>(their + ((lane >> 2) + 8) * kDecBc + cell);
                s[n][0] += a.x;
                s[n][1] += a.y;
                s[n][2] += b.x;
                s[n][3] += b.y;
            }
        }
        const bool masked = base + kDecBc > open_hi || base < open_lo;
        float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int cell = base + 8 * n + 2 * tig + e;
                const bool seeA = !masked || (okA && cell <= posA && (window == 0 || cell > posA - window));
                const bool seeB = !masked || (okB && cell <= posB && (window == 0 || cell > posB - window));
                s[n][e] = seeA ? s[n][e] * kLog2e : -INFINITY;
                s[n][2 + e] = seeB ? s[n][2 + e] * kLog2e : -INFINITY;
                xA = fmaxf(xA, s[n][e]);
                xB = fmaxf(xB, s[n][2 + e]);
            }
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
        const bool eA = nA == -INFINITY, eB = nB == -INFINITY;
        const float aA = eA ? 1.f : fex2_fm(mA - nA), aB = eB ? 1.f : fex2_fm(mB - nB);
        mA = nA;
        mB = nB;
        unsigned pa[4];
        float sA = 0.f, sB = 0.f;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float p0A = eA ? 0.f : fex2_fm(s[n][0] - nA), p1A = eA ? 0.f : fex2_fm(s[n][1] - nA);
            const float p0B = eB ? 0.f : fex2_fm(s[n][2] - nB), p1B = eB ? 0.f : fex2_fm(s[n][3] - nB);
            sA += p0A + p1A;
            sB += p0B + p1B;
            pa[n * 2] = h2(p0A, p1A);
            pa[n * 2 + 1] = h2(p0B, p1B);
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
#pragma unroll
        for (int n2 = 0; n2 < OT / 2; ++n2) {
            unsigned b[4];
            ldsm4t(b, sm.v + fa64::kv_at<HD>(((li & 1) << 3) + lr, part * (kDecDW / 8) + 2 * n2 + (li >> 1)));
            mma16816(o[2 * n2], pa, b[0], b[1]);
            mma16816(o[2 * n2 + 1], pa, b[2], b[3]);
        }
        cp_wait<0>();      // the next tile's K
        __syncthreads();   // V and the scores read, the next K in place: the next tile's V into its stage
        if (base + kDecBc < end) load(sm.v, c.v, base + kDecBc);
        cp_commit();
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    // the partials, as k_attn_dec writes them: the maximum in natural units (the scores were in base 2)
    const size_t oA = ((size_t) tA * H + kvh * G + rA % G) * n_chunk + blockIdx.x;
    const size_t oB = ((size_t) tB * H + kvh * G + rB % G) * n_chunk + blockIdx.x;
    const bool liveA = okA && c0 <= posA, liveB = okB && c0 <= posB;   // (a chunk past a row's cells: nothing)
#pragma unroll
    for (int n = 0; n < OT; ++n) {
        const int d = part * kDecDW + n * 8 + 2 * tig;
        if (liveA) *reinterpret_cast<float2*>(pacc + oA * HD + d) = make_float2(o[n][0], o[n][1]);
        if (liveB) *reinterpret_cast<float2*>(pacc + oB * HD + d) = make_float2(o[n][2], o[n][3]);
    }
    if (part == 0 && tig == 0) {
        if (liveA) {
            pm[oA] = lA > 0.f ? mA / kLog2e : -INFINITY;
            pl[oA] = lA;
        }
        if (liveB) {
            pm[oB] = lB > 0.f ? mB / kLog2e : -INFINITY;
            pl[oB] = lB;
        }
    }
}

/// A window layer's chunk's own K and V (sk, sv [T][HKV][hd]) of its last n rows into the ring at their positions p0 +
/// t: grid (n, HKV), block hd / 8
__global__ void k_ring_put(const __half* sk, const __half* sv, __half* k, __half* v, int T, int n, int HKV, int hd,
                           int ring, int p0) {
    const int t = T - n + (int) blockIdx.x, kvh = (int) blockIdx.y, j = (int) threadIdx.x;
    const size_t from = ((size_t) t * HKV + kvh) * hd + (size_t) j * 8;
    const size_t to = ((size_t) kvh * ring + (p0 + t) % ring) * hd + (size_t) j * 8;
    *reinterpret_cast<uint4*>(k + to) = *reinterpret_cast<const uint4*>(sk + from);
    *reinterpret_cast<uint4*>(v + to) = *reinterpret_cast<const uint4*>(sv + from);
}

}   // namespace g4fa
