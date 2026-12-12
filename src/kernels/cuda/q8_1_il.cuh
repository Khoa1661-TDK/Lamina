// src/kernels/cuda/q8_1_il.cuh - the interleaved copy of 2..8 q8_1 activation columns (native_mmvq.hpp) as the
// multi-column dot products read it, for native_mmvq.cu and iq_kernels.cu.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/q8_1_block.hpp"
#include "lamina/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {
namespace {

// ---- the writer: a kernel's output rows as q8_1 beside their floats (native_mmvq.hpp's Q81Out),
// native_quantize_q8_1's bytes (q8_1_warp_block) and native_quantize_q8_1_il's copy.

/// The warp's 32 values (lane l: value l) as block b of column c of `o`.  Every lane of the warp calls it.
__device__ __forceinline__ void q8_1_out_lanes(const Q81Out& o, int c, int b, float x, int lane) {
    BlockQ8_1* const blk = static_cast<BlockQ8_1*>(o.q) + (std::size_t) c * o.nb + b;
    const Q81Code code = q8_1_warp_block(x, [&] { return blk; }, lane, lane == 0);
    if (o.il.bm == nullptr) return;
    // code word p (codes 4p .. 4p + 3), four lanes' codes, on the first of them
    const int u = (int) (uint8_t) code.q;
    const uint32_t w = (uint32_t) u | (uint32_t) (uint8_t) __shfl_down_sync(kFullMask, u, 1) << 8 |
                       (uint32_t) (uint8_t) __shfl_down_sync(kFullMask, u, 2) << 16 |
                       (uint32_t) (uint8_t) __shfl_down_sync(kFullMask, u, 3) << 24;
    const int p = lane >> 2;
    if ((lane & 3) == 0) {
        o.il.bm[(std::size_t) (8 * b + p) * o.cp + c] = (int) w;
        o.il.pm[(std::size_t) (p * o.nb + b) * o.cp + c] = (int) w;
    }
    if (lane == 0 && o.il.d != nullptr) {
        o.il.d[(std::size_t) b * o.cp + c] = __low2float(code.ds);
        o.il.s[(std::size_t) b * o.cp + c] = __high2float(code.ds);
    }
}

// NC columns of the block-major (PM false) or position-major copy: u(b, p, o) = int p of q8_1 block b of every column,
// scales(b, o) = their scales, sums(b, o) = their sums
template <int NC, bool PM> struct Q81Il {
    static constexpr int CP = native_q8_1_il_cp(NC);
    const int* __restrict__ q;
    const float* __restrict__ d;
    int nb;   // blocks a column
    __device__ __forceinline__ void u(int b, int p, int (&o)[NC]) const {
        const int* s = q + std::size_t(PM ? p * nb + b : b * 8 + p) * CP;
        if constexpr (CP == 2) {
            const int2 a = *reinterpret_cast<const int2*>(s);
            o[0] = a.x;
            o[1] = a.y;
        } else {
            const int4 a = *reinterpret_cast<const int4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = *reinterpret_cast<const int4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
    __device__ __forceinline__ void scales(int b, float (&o)[NC]) const { cols(d + std::size_t(b) * CP, o); }
    // the sums follow the scales (q8_1_il_parts)
    __device__ __forceinline__ void sums(int b, float (&o)[NC]) const { cols(d + (std::size_t(nb) + b) * CP, o); }
    __device__ __forceinline__ static void cols(const float* __restrict__ s, float (&o)[NC]) {
        if constexpr (CP == 2) {
            const float2 a = *reinterpret_cast<const float2*>(s);
            o[0] = a.x;
            o[1] = a.y;
        } else {
            const float4 a = *reinterpret_cast<const float4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const float4 e = *reinterpret_cast<const float4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    }
};

// One column's plain q8_1 blocks (36 bytes: the half2 scale and sum, then 32 codes) behind Q81Il's interface
struct Q81One {
    const uint8_t* __restrict__ x;
    __device__ __forceinline__ void u(int b, int p, int (&o)[1]) const {
        o[0] = reinterpret_cast<const int*>(x + std::size_t(b) * kQ8_1Bytes + 4)[p];
    }
    __device__ __forceinline__ void scales(int b, float (&o)[1]) const {
        o[0] = __low2float(*reinterpret_cast<const half2*>(x + std::size_t(b) * kQ8_1Bytes));
    }
    __device__ __forceinline__ void sums(int b, float (&o)[1]) const {
        o[0] = __high2float(*reinterpret_cast<const half2*>(x + std::size_t(b) * kQ8_1Bytes));
    }
};

// The activations a kernel for NC columns reads: one column's q8_1 blocks, 2+ columns' interleaved copy (nb blocks a
// column)
template <int NC, bool PM> __device__ __forceinline__ auto q8_1_cols(const void* xq, const float* xd, int nb) {
    if constexpr (NC == 1) return Q81One{static_cast<const uint8_t*>(xq)};
    else return Q81Il<NC, PM>{static_cast<const int*>(xq), xd, nb};
}

// The copy's parts inside the buffer native_q8_1_il_bytes sizes: bm, pm (int32), d and s (float).
struct Q81IlParts {
    const int* bm;
    const int* pm;
    const float* d;
    const float* s;
};
inline Q81IlParts q8_1_il_parts(const void* x_il, int n_in, int ncols) {
    const std::size_t blocks = std::size_t(n_in / 32) * std::size_t(native_q8_1_il_cp(ncols)), words = 8 * blocks;
    const int* bm = static_cast<const int*>(x_il);
    const float* d = reinterpret_cast<const float*>(bm + 2 * words);
    return {bm, bm + words, d, d + blocks};
}

}   // namespace
}   // namespace lamina::kernels
