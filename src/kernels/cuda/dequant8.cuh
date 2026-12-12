// src/kernels/cuda/dequant8.cuh - the dequantization of the formats the dense prompt path (dequant_f16.cu) and the
// grouped experts (iq_kernels.cu) both widen, written once: eight consecutive values of a 32-value group.  Both files
// compile without --use_fast_math, so the two paths' values are the same bits.
//
// Arithmetic transcribed from ggml/src/ggml-quants.c at the pinned llama.cpp (MIT License, Copyright (c) 2023-2026
// The ggml authors): dequantize_row_q2_0/q4_0/q4_1/q5_0/q8_0/q2_K/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs; Q3_K's scales as
// ggml-cuda's dequantize_block_q3_K takes them from the bytes.  The blocks are 2-byte aligned (their sizes are even,
// their fp16 scales first or last), so a value's bytes come in 16-bit loads.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/k_scales.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace lamina::kernels {
namespace {

/// A format's block: its values and bytes (host and device).
template <int TYPE> struct Dq8Block;
template <> struct Dq8Block<GgmlType::Q2_0> {
    static constexpr int values = 64, bytes = 18;
};
template <> struct Dq8Block<GgmlType::Q4_0> {
    static constexpr int values = 32, bytes = 18;
};
template <> struct Dq8Block<GgmlType::Q4_1> {
    static constexpr int values = 32, bytes = 20;
};
template <> struct Dq8Block<GgmlType::Q2_K> {
    static constexpr int values = 256, bytes = 84;
};
template <> struct Dq8Block<GgmlType::Q5_0> {
    static constexpr int values = 32, bytes = 22;
};
template <> struct Dq8Block<GgmlType::Q8_0> {
    static constexpr int values = kQ8Values, bytes = kQ8_0Bytes;
};
template <> struct Dq8Block<GgmlType::IQ4_NL> {
    static constexpr int values = 32, bytes = 18;
};
template <> struct Dq8Block<GgmlType::Q3_K> {
    static constexpr int values = 256, bytes = 110;
};
template <> struct Dq8Block<GgmlType::Q4_K> {
    static constexpr int values = 256, bytes = 144;
};
template <> struct Dq8Block<GgmlType::Q5_K> {
    static constexpr int values = 256, bytes = 176;
};
template <> struct Dq8Block<GgmlType::Q6_K> {
    static constexpr int values = 256, bytes = 210;
};
template <> struct Dq8Block<GgmlType::IQ4_XS> {
    static constexpr int values = 256, bytes = 136;
};

__device__ const int8_t kDq8Iq4nl[16] = LAMINA_IQ4NL_VALUES;

__device__ __forceinline__ uint32_t dq8_ld2(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float dq8_half(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}
__device__ __forceinline__ uint64_t dq8_ld8(const uint8_t* p) {   // 8 bytes at a 2-byte aligned address
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint64_t) q[0] | ((uint64_t) q[1] << 16) | ((uint64_t) q[2] << 32) | ((uint64_t) q[3] << 48);
}
__device__ __forceinline__ int dq8_byte(uint64_t w, int k) { return (int) (w >> (8 * k)) & 0xFF; }

/// Values [8 piece, 8 piece + 8) of the 32-value group `gi` of the blocks from `row` (gi counted from its first
/// block), as floats.
template <int TYPE> __device__ __forceinline__ void dequant8(const uint8_t* row, int gi, int piece, float (&v)[8]) {
    using B = Dq8Block<TYPE>;
    if constexpr (TYPE == GgmlType::Q2_0) {   // d qs[16]: value e's 2 bits at bit 2 (e % 4) of byte e / 4
        const uint8_t* b = row + (size_t) (gi / 2) * B::bytes;
        const float d = dq8_half(b);
        const uint32_t q = dq8_ld2(b + 2 + ((gi % 2) * 32 + 8 * piece) / 4);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = (float) ((int) ((q >> (2 * k)) & 3) - 1) * d;
    } else if constexpr (TYPE == GgmlType::Q4_0 || TYPE == GgmlType::IQ4_NL) {   // d qs[16]: values j, j + 16 in byte j
        const uint8_t* b = row + (size_t) gi * B::bytes;
        const float d = dq8_half(b);
        const uint64_t q = dq8_ld8(b + 2 + 8 * (piece & 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int nib = piece < 2 ? (dq8_byte(q, k) & 0xF) : (dq8_byte(q, k) >> 4);
            if constexpr (TYPE == GgmlType::Q4_0) v[k] = (float) (nib - 8) * d;
            else v[k] = d * (float) kDq8Iq4nl[nib];
        }
    } else if constexpr (TYPE == GgmlType::Q4_1) {   // d m qs[16]: values j, j + 16 in byte j
        const uint8_t* b = row + (size_t) gi * B::bytes;
        const float d = dq8_half(b), m = dq8_half(b + 2);
        const uint64_t q = dq8_ld8(b + 4 + 8 * (piece & 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = (float) (piece < 2 ? (dq8_byte(q, k) & 0xF) : (dq8_byte(q, k) >> 4)) * d + m;
    } else if constexpr (TYPE == GgmlType::Q2_K) {   // scales[16] qs[64] d dmin: a 128-value half's 32 bytes, 2 bits a
                                                     // value at bit 2 j of the 32 values of plane j
        const uint8_t* b = row + (size_t) (gi / 8) * B::bytes;
        const int g = gi % 8, n = g / 4, j = g % 4, sc = b[8 * n + 2 * j + (piece >= 2 ? 1 : 0)];
        const float dl = dq8_half(b + 80) * (float) (sc & 0xF), ml = dq8_half(b + 82) * (float) (sc >> 4);
        const uint64_t q = dq8_ld8(b + 16 + 32 * n + 8 * piece);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = dl * (float) ((dq8_byte(q, k) >> (2 * j)) & 3) - ml;
    } else if constexpr (TYPE == GgmlType::Q5_0) {   // d qh[4] qs[16]: value j's fifth bit at bit j of qh
        const uint8_t* b = row + (size_t) gi * B::bytes;
        const float d = dq8_half(b);
        const uint32_t qh = dq8_ld2(b + 2) | (dq8_ld2(b + 4) << 16);
        const uint64_t q = dq8_ld8(b + 6 + 8 * (piece & 1));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = 8 * (piece & 1) + k, lb = dq8_byte(q, k);
            const int x =
                piece < 2 ? ((lb & 0x0F) | (((qh >> j) << 4) & 0x10)) : ((lb >> 4) | ((qh >> (j + 12)) & 0x10));
            v[k] = (float) (x - 16) * d;
        }
    } else if constexpr (TYPE == GgmlType::Q8_0) {   // d qs[32]
        const uint8_t* b = row + (size_t) gi * B::bytes;
        const float d = dq8_half(b);
        const uint64_t q = dq8_ld8(b + 2 + 8 * piece);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = (float) (int8_t) dq8_byte(q, k) * d;
    } else if constexpr (TYPE == GgmlType::Q3_K) {   // hmask[32] qs[64] scales[12] d
        const uint8_t* b = row + (size_t) (gi / 8) * B::bytes;
        const int g = gi % 8, n = g / 4, jj = g % 4, is = 8 * n + 2 * jj + (piece >= 2 ? 1 : 0);
        const uint8_t* sc = b + 96;
        const int8_t us = is < 4    ? (int8_t) ((sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4))
                          : is < 8  ? (int8_t) ((sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4))
                          : is < 12 ? (int8_t) ((sc[is - 8] >> 4) | (((sc[is] >> 4) & 3) << 4))
                                    : (int8_t) ((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4));
        const float dl = dq8_half(b + 108) * (float) (us - 32);
        const uint64_t hm = dq8_ld8(b + 8 * piece), q = dq8_ld8(b + 32 + 32 * n + 8 * piece);
        const int m = 1 << (4 * n + jj);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            v[k] = dl * (float) (((dq8_byte(q, k) >> (2 * jj)) & 3) - ((dq8_byte(hm, k) & m) ? 0 : 4));
    } else if constexpr (TYPE == GgmlType::Q4_K || TYPE == GgmlType::Q5_K) {   // d dmin scales[12] [qh[32]] qs[128]
        const uint8_t* b = row + (size_t) (gi / 8) * B::bytes;
        const int g = gi % 8, j64 = g / 2, hi = g % 2;
        int sc, m;
        scale_min_k4(g, b + 4, sc, m);
        const float d1 = dq8_half(b) * (float) sc, m1 = dq8_half(b + 2) * (float) m;
        if constexpr (TYPE == GgmlType::Q4_K) {
            const uint64_t q = dq8_ld8(b + 16 + 32 * j64 + 8 * piece);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int lb = dq8_byte(q, k);
                v[k] = d1 * (float) (hi ? (lb >> 4) : (lb & 0xF)) - m1;
            }
        } else {
            const uint64_t qh = dq8_ld8(b + 16 + 8 * piece), ql = dq8_ld8(b + 48 + 32 * j64 + 8 * piece);
            const int ub = 2 * j64 + hi;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int lb = dq8_byte(ql, k), nib = hi ? (lb >> 4) : (lb & 0xF);
                v[k] = d1 * (float) (nib + (((dq8_byte(qh, k) >> ub) & 1) ? 16 : 0)) - m1;
            }
        }
    } else if constexpr (TYPE == GgmlType::Q6_K) {   // ql[128] qh[64] scales[16] d
        const uint8_t* b = row + (size_t) (gi / 8) * B::bytes;
        const int g = gi % 8, n = g / 4, qu = g % 4;
        const uint64_t ql = dq8_ld8(b + 64 * n + ((qu & 1) ? 32 : 0) + 8 * piece);
        const uint64_t qh = dq8_ld8(b + 128 + 32 * n + 8 * piece);
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float ds = dq8_half(b + 208) * (float) sc[piece / 2 + 2 * qu];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = dq8_byte(ql, k), hb = dq8_byte(qh, k);
            const int q = ((qu >= 2) ? (lb >> 4) : (lb & 0xF)) | (((hb >> (2 * qu)) & 3) << 4);
            v[k] = ds * (float) (q - 32);
        }
    } else if constexpr (TYPE == GgmlType::IQ4_XS) {   // d scales_h scales_l[4] qs[128]
        const uint8_t* b = row + (size_t) (gi / 8) * B::bytes;
        const int ib = gi % 8;
        const uint32_t scales_h = dq8_ld2(b + 2);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = dq8_half(b) * (float) (ls - 32);
        const uint64_t q = dq8_ld8(b + 8 + 16 * ib + 8 * (piece & 1));   // pieces 0, 1: the low nibbles; 2, 3: the high
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lb = dq8_byte(q, k);
            v[k] = dl * (float) kDq8Iq4nl[piece >= 2 ? (lb >> 4) : (lb & 0xf)];
        }
    } else {
        static_assert(TYPE < 0, "dequant8: a format it does not have");
    }
}

}   // namespace
}   // namespace lamina::kernels
