// src/kernels/cuda/iq_dot.cuh - the GGUF formats' dot products against q8_1 activations (one call covers a slice of a
// block), for iq_kernels.cu and the parity test that keeps its earlier expert kernels: the i-quants, Q4_0, Q4_1, Q5_0,
// Q5_1, Q2_K, IQ1_S, NVFP4, MXFP4, BF16 and Gyro-L's trellis here, the formats the dense products run too from
// vecdotq.cuh; and --expert-math exact's dots against the CPU's activation formats (Q8_K, Q8_0, Q8_1).
//
// Transcribed from llama.cpp (ggml/src/ggml-cuda/vecdotq.cuh at the commit in third_party/ggml/VERSION.txt; MIT
// license, third_party/ggml/LICENSE); the i-quants apply their signs another way (`sign_masks`), with the same
// integer sums.  The block structs and codebook grids come from its ggml-common.h, included unchanged.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common-tq.h"
#include "ggml-common.h"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/fp4_bits.cuh"
#include "lamina/kernels/warp.cuh"
#include "tq_lut_i8.cuh"
#include "tq_states8.cuh"
#include "vecdotq.cuh"
#include <type_traits>

namespace lamina::kernels {
namespace {

// ---------------------------------------------------------------- the i-quants' dot products
// The i-quants' signs as byte masks (0xff where a value is negative), four values a word: the multiply puts sign bit
// i on bit 7 of byte i, and prmt's sign-replicate mode (bit 3 of a selector nibble, which __byte_perm drops) fills
// the byte with it.  Their dot products take sum(s g u) = sum(g u) - 2 sum((g & m) u) over the grid's unsigned
// values: the integers llama.cpp's sign-applied grid gives, in fewer instructions than __vcmpne4 and __vsub4.
__device__ __forceinline__ uint32_t msb_bytes(uint32_t x) {
    uint32_t d;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(d) : "r"(x));
    return d;
}
__device__ __forceinline__ uint2 sign_masks(uint32_t s8) {   // bit i of s8 -> byte i of (x, y)
    return make_uint2(msb_bytes((s8 & 0x0F) * 0x10204080u), msb_bytes((s8 >> 4 & 0x0F) * 0x10204080u));
}
__device__ __forceinline__ uint2 ksign_masks(uint32_t v7) {   // 7 sign bits, the eighth their parity (ksigns_iq2xs)
    return sign_masks(v7 | (__popc(v7) & 1) << 7);
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq,
                                                      const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                                      const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sp = 0, sn = 0;   // sum(g u), and over the negative values
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
        const uint2 m = ksign_masks((aux32 >> (7 * k0 / 2)) & 0x7F);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sp = LAMINA_DP4A((int) grid_pos.x, u0, sp);
        sn = LAMINA_DP4A((int) (grid_pos.x & m.x), u0, sn);
        sp = LAMINA_DP4A((int) grid_pos.y, u1, sp);
        sn = LAMINA_DP4A((int) (grid_pos.y & m.y), u1, sn);
    }
    int sumi = sp - 2 * sn;
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sp[2] = {0, 0}, sn[2] = {0, 0};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint2 m = ksign_masks(q2[l0 / 2] >> 9);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        const int h = l0 / 4;
        sp[h] = LAMINA_DP4A((int) grid_pos.x, u0, sp[h]);
        sn[h] = LAMINA_DP4A((int) (grid_pos.x & m.x), u0, sn[h]);
        sp[h] = LAMINA_DP4A((int) grid_pos.y, u1, sp[h]);
        sn[h] = LAMINA_DP4A((int) (grid_pos.y & m.y), u1, sn[h]);
    }
    const int sumi0 = sp[0] - 2 * sn[0], sumi1 = sp[1] - 2 * sn[1];
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sp[2] = {0, 0}, sn[2] = {0, 0};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2s_grid)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const uint2 m = sign_masks(signs_packed_8[l0 / 2]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        const int h = l0 / 4;
        sp[h] = LAMINA_DP4A((int) grid_pos.x, u0, sp[h]);
        sn[h] = LAMINA_DP4A((int) (grid_pos.x & m.x), u0, sn[h]);
        sp[h] = LAMINA_DP4A((int) grid_pos.y, u1, sp[h]);
        sn[h] = LAMINA_DP4A((int) (grid_pos.y & m.y), u1, sn[h]);
    }
    const int sumi0 = sp[0] - 2 * sn[0], sumi1 = sp[1] - 2 * sn[1];
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq,
                                                      const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                                      const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sp = 0, sn = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t gx = iq3xxs_grid[q3[l0 + 0]], gy = iq3xxs_grid[q3[l0 + 1]];
        const uint2 m = ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sp = LAMINA_DP4A((int) gx, u0, sp);
        sn = LAMINA_DP4A((int) (gx & m.x), u0, sn);
        sp = LAMINA_DP4A((int) gy, u1, sp);
        sn = LAMINA_DP4A((int) (gy & m.y), u1, sn);
    }
    int sumi = sp - 2 * sn;
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sp = 0, sn = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t gx = iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t gy = iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const uint2 m = sign_masks(signs_packed_8[l0 / 2]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sp = LAMINA_DP4A((int) gx, u0, sp);
        sn = LAMINA_DP4A((int) (gx & m.x), u0, sn);
        sp = LAMINA_DP4A((int) gy, u1, sp);
        sn = LAMINA_DP4A((int) (gy & m.y), u1, sn);
    }
    int sumi = sp - 2 * sn;
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

// vec_dot_iq3_s_q8_1 for several activation columns: the grid values, masks and scale decoded once (`load`), each
// column's integer sums and float expression as above (`apply`; X::u(b, p, u) gives int p of q8_1 block b of every
// column, X::scales(b, d) their __low2float scales).
struct IQ3SCols {
    uint32_t g[8], gm[8];   // grid words, and their negative values' bytes
    int sc;
    float dw;
    __device__ __forceinline__ void load(const void* __restrict__ vbq, const int& kbx, const int& iqs) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t gx = iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t gy = iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint2 m = sign_masks(signs_packed_8[l0 / 2]);
            g[l0] = gx;
            gm[l0] = gx & m.x;
            g[l0 + 1] = gy;
            gm[l0 + 1] = gy & m.y;
        }
        sc = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        dw = __half2float(bq3->d);
    }
    template <int NC, class X> __device__ __forceinline__ void apply(const X& x, const int& b, float (&out)[NC]) const {
        int u[8][NC];   // every position's activations first, so that their loads overlap
#pragma unroll
        for (int l = 0; l < 8; ++l) x.u(b, l, u[l]);
        int sp[NC], sn[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sp[c] = sn[c] = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sp[c] = LAMINA_DP4A((int) g[l], u[l][c], sp[c]);
                sn[c] = LAMINA_DP4A((int) gm[l], u[l][c], sn[c]);
            }
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = sp[c] - 2 * sn[c];
            sumi *= sc;
            const float d = dw * d8[c];
            out[c] = d * sumi;
        }
    }
};

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = LAMINA_DP4A(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = LAMINA_DP4A(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = LAMINA_DP4A(u0, 0x01010101, sumy);
        sumy = LAMINA_DP4A(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

constexpr int VDR_Q5_1 = 2;   // VDR_Q5_1_Q8_1_MMVQ

// The weights are llama.cpp's; the min term is not.  llama.cpp multiplies the Q5_1 min by the q8_1 block's stored
// sum, d times the codes' sum rounded to FP16; like ggml-cpu, and like llama.cpp's own Q4_K / Q5_K dots, the min
// multiplies the codes' integer sum here (sumu), d applied after.
__device__ __forceinline__ float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_1* bq5_1 = (const block_q5_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_1; ++i) {
        const int vl = get_int_b4(bq5_1->qs, iqs + i);
        const int vh = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = LAMINA_DP4A(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = LAMINA_DP4A(vi1, u1, sumi);
        sumu = LAMINA_DP4A(0x01010101, u1, LAMINA_DP4A(0x01010101, u0, sumu));
    }
    const float2 dm5 = __half22float2(bq5_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return sumi * (dm5.x * d8) + sumu * (dm5.y * d8);
}

// Q4_0 (the experts of Google's quantization-aware Gemma 4 files), llama.cpp's MMVQ dot and VDR: the -8 taken from
// the q8_1 block's stored sum.
constexpr int VDR_Q4_0 = 2;   // VDR_Q4_0_Q8_1_MMVQ
__device__ __forceinline__ float vec_dot_q4_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_0* bq4_0 = (const block_q4_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0; ++i) {
        const int v = get_int_b2(bq4_0->qs, iqs + i);
        sumi = LAMINA_DP4A((v >> 0) & 0x0F0F0F0F, get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = LAMINA_DP4A((v >> 4) & 0x0F0F0F0F, get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    const float2 ds8 = __half22float2(bq8_1->ds);
    return __half2float(bq4_0->d) * (sumi * ds8.x - (8 * VDR_Q4_0 / QI4_0) * ds8.y);
}

// Q4_1 (in unsloth's Q4_0 and Q4_1 files of Gemma 4), llama.cpp's weights and VDR; its min times the codes' integer
// sum, as Q5_1's above.
constexpr int VDR_Q4_1 = 2;   // VDR_Q4_1_Q8_1_MMVQ
__device__ __forceinline__ float vec_dot_q4_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_1* bq4_1 = (const block_q4_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_1; ++i) {
        const int v = get_int_b4(bq4_1->qs, iqs + i);
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
        sumi = LAMINA_DP4A((v >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = LAMINA_DP4A((v >> 4) & 0x0F0F0F0F, u1, sumi);
        sumu = LAMINA_DP4A(0x01010101, u1, LAMINA_DP4A(0x01010101, u0, sumu));
    }
    const float2 dm4 = __half22float2(bq4_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return sumi * (dm4.x * d8) + sumu * (dm4.y * d8);
}

// Q2_K (unsloth's UD-Q2_K_XL and UD-IQ2_XXS of Gemma 4), llama.cpp's MMVQ dot and VDR as they are: a call takes 2 x 4
// bytes of a 128-value half's codes, iqs in 0, 2 .. 14, against the four q8_1 blocks its 2-bit planes meet.
constexpr int VDR_Q2_K = 2;   // VDR_Q2_K_Q8_1_MMVQ
__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_K* bq2_K = (const block_q2_K*) vbq + kbx;
    const int bq8_offset = QR2_K * (iqs / QI8_1), iqs8 = iqs % QI8_1;
    int v[VDR_Q2_K];
#pragma unroll
    for (int j = 0; j < VDR_Q2_K; ++j) v[j] = get_int_b4(bq2_K->qs, iqs + j);
    // a plane i's scale: byte 2 i + (iqs8 >= QI8_1 / 2) of the half's eight
    const int sc_shift = 8 * (iqs8 / (QI8_1 / 2));
    const int scales[2] = {get_int_b4(bq2_K->scales, 2 * (iqs / QI8_1) + 0) >> sc_shift,
                           get_int_b4(bq2_K->scales, 2 * (iqs / QI8_1) + 1) >> sc_shift};
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[i / 2] >> (16 * (i % 2));
        int sumi_d = 0, sumi_m = 0;
#pragma unroll
        for (int j = 0; j < VDR_Q2_K; ++j) {
            const int u = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + j);
            sumi_d = LAMINA_DP4A((v[j] >> (2 * i)) & 0x03030303, u, sumi_d);
            sumi_m = LAMINA_DP4A(0x01010101, u, sumi_m);
        }
        const float d8 = __low2float(bq8_1[bq8_offset + i].ds);
        sumf_d += d8 * (sumi_d * (sc & 0xF));
        sumf_m += d8 * (sumi_m * ((sc >> 4) & 0xF));
    }
    const float2 dm2 = __half22float2(bq2_K->dm);
    return dm2.x * sumf_d - dm2.y * sumf_m;
}

// Q5_0 down (unsloth's Dynamic 3.1 UD-IQ2_XS, UD-Q2_K_XL, UD-Q3_K_XL, UD-IQ4_XS), llama.cpp's weights and VDR.  Its -16
// goes into the integer sum, as MMQ's load_tiles_q5_0 and ggml-cpu's dot put it, where llama.cpp's vec_dot takes it
// from the q8_1 block's stored FP16 sum (Q5_1's min above).  A 22-byte block: 16-bit reads.
constexpr int VDR_Q5_0 = 2;   // VDR_Q5_0_Q8_1_MMVQ
__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_0; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = LAMINA_DP4A((int) __vsubss4(vi0, 0x10101010), u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = LAMINA_DP4A((int) __vsubss4(vi1, 0x10101010), u1, sumi);
    }
    return sumi * (__half2float(bq5_0->d) * __low2float(bq8_1->ds));
}

// IQ1_S gate/up (UD-IQ1_S), VDR 1.  As for Q5_1, the delta term takes the codes' integer sum (ggml-cpu's bsums)
// rather than the block's stored FP16 sum, llama.cpp's.
__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0, sumy = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = LAMINA_DP4A(grid0, u0, sumi);
        sumi = LAMINA_DP4A(grid1, u1, sumi);
        sumy = LAMINA_DP4A(0x01010101, u1, LAMINA_DP4A(0x01010101, u0, sumy));
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    return d1q * __low2float(bq8_1[iqs].ds) * (sumi + sumy * delta);
}

// ------------------------------------------------------------ the other formats' dots split (Split, vecdotq.cuh)
// the i-quants' grid words and their negative values' bytes; sp - 2 sn over a block's 8 ints (h: two halves' sums)
struct SplitGrid {
    uint32_t g[8], gm[8];
    __device__ __forceinline__ void put(int l0, uint32_t gx, uint32_t gy, uint2 m) {
        g[l0] = gx;
        gm[l0] = gx & m.x;
        g[l0 + 1] = gy;
        gm[l0 + 1] = gy & m.y;
    }
    __device__ __forceinline__ int sum(const SplitAct<8>& a) const {
        int sp = 0, sn = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            sp = LAMINA_DP4A((int) g[l], a.u[l], sp);
            sn = LAMINA_DP4A((int) gm[l], a.u[l], sn);
        }
        return sp - 2 * sn;
    }
    __device__ __forceinline__ int sum_half(const SplitAct<8>& a, int h) const {
        int sp = 0, sn = 0;
#pragma unroll
        for (int l = 4 * h; l < 4 * h + 4; ++l) {
            sp = LAMINA_DP4A((int) g[l], a.u[l], sp);
            sn = LAMINA_DP4A((int) gm[l], a.u[l], sn);
        }
        return sp - 2 * sn;
    }
};
// the i-quants of 8 calls a block: call iqs takes q8_1 block iqs / 2 of the weight block's 8
struct SplitIq8 {
    using A = SplitAct<8>;
    __device__ static A fetch(const block_q8_1* __restrict__ bq8_1, int iqs) { return fetch8(bq8_1 + iqs / 2); }
};
template <> struct Split<GgmlType::IQ2_XXS> : SplitIq8 {   // IQ2_XXS
    struct W : SplitGrid {
        int ls;
        float dw;
    };
    static constexpr int grid_bytes = sizeof(iq2xxs_grid);
    __device__ static const void* grid() { return iq2xxs_grid; }
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void* __restrict__ lut) {
        W w;
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) lut)[aux8[k0 / 2]];
            w.put(k0, grid_pos.x, grid_pos.y, ksign_masks((aux32 >> (7 * k0 / 2)) & 0x7F));
        }
        w.ls = aux32 >> 27 | 1;
        w.dw = __half2float(bq2->d);
        return w;
    }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = w.sum(a);
        sumi = sumi * w.ls / 8;
        const float d = w.dw * a.d8;
        return d * sumi;
    }
};
// IQ2_XS and IQ2_S: two halves with a 4-bit scale each
struct SplitLs2 : SplitIq8 {
    struct W : SplitGrid {
        int ls0, ls1;
        float dw;
    };
    __device__ static float apply(const W& w, const A& a) {
        const int sumi0 = w.sum_half(a, 0), sumi1 = w.sum_half(a, 1);
        const int sumi = (sumi0 * w.ls0 + sumi1 * w.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = w.dw * a.d8;
        return d * sumi;
    }
};
template <> struct Split<GgmlType::IQ2_XS> : SplitLs2 {   // IQ2_XS
    static constexpr int grid_bytes = sizeof(iq2xs_grid);
    __device__ static const void* grid() { return iq2xs_grid; }
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void* __restrict__ lut) {
        W w;
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = (const uint16_t*) &q2_packed;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2*) lut)[q2[l0 / 2] & 0x1FF];
            w.put(l0, grid_pos.x, grid_pos.y, ksign_masks(q2[l0 / 2] >> 9));
        }
        w.ls0 = bq2->scales[iqs / 2] & 0x0F;
        w.ls1 = bq2->scales[iqs / 2] >> 4;
        w.dw = __half2float(bq2->d);
        return w;
    }
};
template <> struct Split<GgmlType::IQ2_S> : SplitLs2 {   // IQ2_S
    static constexpr int grid_bytes = sizeof(iq2s_grid);
    __device__ static const void* grid() { return iq2s_grid; }
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void* __restrict__ lut) {
        W w;
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2*) lut)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
            w.put(l0, grid_pos.x, grid_pos.y, sign_masks(signs_packed_8[l0 / 2]));
        }
        w.ls0 = bq2->scales[iqs / 2] & 0x0F;
        w.ls1 = bq2->scales[iqs / 2] >> 4;
        w.dw = __half2float(bq2->d);
        return w;
    }
};
template <> struct Split<GgmlType::IQ3_XXS> : SplitIq8 {   // IQ3_XXS
    struct W : SplitGrid {
        int ls;
        float dw;
    };
    static constexpr int grid_bytes = sizeof(iq3xxs_grid);
    __device__ static const void* grid() { return iq3xxs_grid; }
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void* __restrict__ lut) {
        const uint32_t* grid32 = (const uint32_t*) lut;
        W w;
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2)
            w.put(l0, grid32[q3[l0 + 0]], grid32[q3[l0 + 1]], ksign_masks((aux32 >> (7 * l0 / 2)) & 0x7F));
        w.ls = aux32 >> 28;
        w.dw = __half2float(bq3->d);
        return w;
    }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = w.sum(a);
        sumi = (w.ls * sumi + sumi / 2) / 2;
        const float d = w.dw * a.d8;
        return d * sumi;
    }
};
template <> struct Split<GgmlType::IQ3_S> : SplitIq8 {   // IQ3_S
    struct W : SplitGrid {
        int sc;
        float dw;
    };
    static constexpr int grid_bytes = sizeof(iq3s_grid);
    __device__ static const void* grid() { return iq3s_grid; }
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void* __restrict__ lut) {
        const uint32_t* grid32 = (const uint32_t*) lut;
        W w;
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2)
            w.put(l0, grid32[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)], grid32[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)],
                  sign_masks(signs_packed_8[l0 / 2]));
        w.sc = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        w.dw = __half2float(bq3->d);
        return w;
    }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = w.sum(a);
        sumi *= w.sc;
        const float d = w.dw * a.d8;
        return d * sumi;
    }
};
template <>
struct Split<GgmlType::IQ4_NL> : SplitNoGrid {   // IQ4_NL: a call takes ints iqs, iqs + 1, iqs + 4, iqs + 5 of the q8_1
                                                 // block
    using A = SplitAct<4>;
    struct W {
        int2 v[2];
        float dw;
    };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void*) {
        W w;
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
#pragma unroll
        for (int l = 0; l < 2; ++l) w.v[l] = get_int_from_table_16(get_int_b2(bq4->qs, iqs + l), kIq4nlValues);
        w.dw = __half2float(bq4->d);
        return w;
    }
    __device__ static A fetch(const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        A a;
        a.u[0] = q8[0];
        a.u[1] = q8[4];
        a.u[2] = q8[1];
        a.u[3] = q8[5];
        a.d8 = __low2float(bq8_1->ds);
        return a;
    }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = LAMINA_DP4A(w.v[l].x, a.u[2 * l + 0], sumi);
            sumi = LAMINA_DP4A(w.v[l].y, a.u[2 * l + 1], sumi);
        }
        const float d = w.dw * a.d8;
        return d * sumi;
    }
};
// Gyro-L's pair trellis (TQP5, TQP6, TQP7: third_party/ggml-tq): a call is a lane of 8 steps (tq_states8.cuh), 16
// weights.  A state hashes to a point of the int8 codebook (`grid`, one global scale): two weights, so the lane's 16
// are 4 ints of int8 and the dot is 4 dp4a.  The lane reads half of q8_1 block l / 2.
template <int K> struct SplitTqp {
    using A = SplitAct<4>;
    struct W {
        int q[4];
        float dw;
    };
    static constexpr int grid_bytes = sizeof(tq_lut_i8);
    __device__ static const void* grid() { return tq_lut_i8; }
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void* lut) {
        const uint8_t* b = (const uint8_t*) vbq + (size_t) kbx * (2 + 8 * K);
        uint32_t s[8];
        tqp_states8<K>(b + 2, iqs / 4, s);
        const uint16_t* t = (const uint16_t*) lut;
        W w;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w.q[i] = (int) ((uint32_t) t[(s[2 * i] * 0x9e3779b1u) >> 21] |
                            ((uint32_t) t[(s[2 * i + 1] * 0x9e3779b1u) >> 21] << 16));
        w.dw = __half2float(__ushort_as_half(*(const uint16_t*) b));
        return w;
    }
    __device__ static A fetch(const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int l = iqs / 4;
        const block_q8_1* b8 = bq8_1 + l / 2;
        const int* q8 = (const int*) b8->qs + 4 * (l & 1);
        A a;
#pragma unroll
        for (int i = 0; i < 4; ++i) a.u[i] = q8[i];
        a.d8 = __low2float(b8->ds);
        return a;
    }
    __device__ static float apply(const W& w, const A& a) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sumi = LAMINA_DP4A(w.q[i], a.u[i], sumi);
        return w.dw * (a.d8 * TQ_LUT_I8_SCALE) * (float) sumi;
    }
};
template <> struct Split<GgmlType::TQP5> : SplitTqp<5> {};
template <> struct Split<GgmlType::TQP6> : SplitTqp<6> {};
template <> struct Split<GgmlType::TQP7> : SplitTqp<7> {};

// ---------------------------------------------------------------- NVFP4 and MXFP4
// E2M1 codes (ggml-common.h's kvalues_fp4: the values doubled) against q8_1.  NVFP4: a block of 64 values is four
// sub-blocks of 16, a UE4M3 scale each; a sub-block's 8 bytes hold its first 8 values in the low nibbles and its last
// 8 in the high ones.  MXFP4: a block of 32, one E8M0 scale, the low nibbles its first 16 values.
// (ue4m3_half, a sub-block's scale: fp4_bits.cuh)
/// GGML_E8M0_TO_FP32_HALF
__device__ __forceinline__ float e8m0_half(uint8_t x) {
    return __uint_as_float(x < 2 ? 0x00200000u << x : (uint32_t) (x - 1) << 23);
}
__device__ __forceinline__ int get_int_b1(const void* x, const int& i32) {
    const uint8_t* x8 = (const uint8_t*) x;
    return (int) ((uint32_t) x8[4 * i32] | (uint32_t) x8[4 * i32 + 1] << 8 | (uint32_t) x8[4 * i32 + 2] << 16 |
                  (uint32_t) x8[4 * i32 + 3] << 24);
}
// one call: two sub-blocks (iqs 0 or 4, the block's ints); bq8_1 the q8_1 blocks of this weight block's 64 values
__device__ __forceinline__ float vec_dot_nvfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iqs0 = iqs + 2 * i, is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0 + 1), kvalues_mxfp4);
        const block_q8_1* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = LAMINA_DP4A(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = LAMINA_DP4A(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = LAMINA_DP4A(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = LAMINA_DP4A(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);
        const float d = ue4m3_half(bq4->d[is]) * __low2float(bq8->ds);
        sum += d * (float) sumi;
    }
    return sum;
}
// NVFP4 decoded once (rows_sub), against activations interleaved within each 16 values (q8_1_il16.hpp): the order a
// weight word's nibbles have, so a word's half is the selector of one prmt over the eight magnitudes.  The selector's
// sign-replicate bit is the value's sign bit and leaves a negative value's byte 0; the same with the sign bits
// flipped gives the negative values' magnitudes, summed apart and subtracted: vec_dot_nvfp4_q8_1's integers, and its
// floats in its order, in two thirds of its instructions.
template <> struct Split<GgmlType::NVFP4> : SplitNoGrid {
    using A = SplitAct<8>;
    struct W {
        uint32_t p[8], n[8];
        float d[2];
    };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const void*) {
        constexpr uint32_t m0 = 0x03020100u, m1 = 0x0C080604u;   // kvalues_mxfp4's magnitudes
        const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
        W w;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (uint32_t) get_int_b4(bq4->qs, iqs + l), qn = q ^ 0x88888888u;
            w.p[2 * l] = prmt_sel(m0, m1, q);
            w.p[2 * l + 1] = prmt_sel(m0, m1, q >> 16);
            w.n[2 * l] = prmt_sel(m0, m1, qn);
            w.n[2 * l + 1] = prmt_sel(m0, m1, qn >> 16);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) w.d[i] = ue4m3_half(bq4->d[(iqs >> 1) + i]);
        return w;
    }
    __device__ static A fetch(const block_q8_1* __restrict__ bq8_1, int iqs) { return fetch8(bq8_1 + (iqs >> 2)); }
    __device__ static float apply(const W& w, const A& a) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int sp = 0, sn = 0;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                sp = LAMINA_DP4A((int) w.p[4 * i + h], a.u[4 * i + h], sp);
                sn = LAMINA_DP4A((int) w.n[4 * i + h], a.u[4 * i + h], sn);
            }
            const float d = w.d[i] * a.d8;
            sum += d * (float) (sp - sn);
        }
        return sum;
    }
};
// one call: half a block (iqs 0 or 2)
__device__ __forceinline__ float vec_dot_mxfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_mxfp4* bq4 = (const block_mxfp4*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int2 v = get_int_from_table_16(get_int_b1(bq4->qs, iqs + l), kvalues_mxfp4);
        sumi = LAMINA_DP4A(v.x, q8[l + 0], sumi);
        sumi = LAMINA_DP4A(v.y, q8[l + 4], sumi);
    }
    const float d = e8m0_half(bq4->e) * __low2float(bq8_1->ds);
    return d * (float) sumi;
}

// ---------------------------------------------------------------- BF16
// A weight as its file's bfloat16 (the top 16 bits of the float) against q8_1: one call 8 values of a 32-value "block"
// (iqs 0, 2, 4, 6: the q8_1 block's ints).
__device__ __forceinline__ float bf16_float(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ float vec_dot_bf16_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const uint16_t* w = (const uint16_t*) vbq + (size_t) kbx * 32 + 4 * iqs;
    const int8_t* q = bq8_1->qs + 4 * iqs;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += bf16_float(w[i]) * (float) q[i];
    return sum * __low2float(bq8_1->ds);
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template <int TY> struct Fmt;
template <> struct Fmt<GgmlType::IQ2_XXS> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ2_XS> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ3_XXS> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ4_NL> {
    static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ3_S> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ2_S> {
    static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ1_M> {
    static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq1_m_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q2_0> {
    static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q2_0_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q4_K> {
    static constexpr int qk = 256, ipb = QI4_K / 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q5_K> {
    static constexpr int qk = 256, ipb = QI5_K / 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q4_0> {
    static constexpr int qk = 32, ipb = QI4_0 / VDR_Q4_0, step = VDR_Q4_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_0_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q5_0> {
    static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_0_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q4_1> {
    static constexpr int qk = 32, ipb = QI4_1 / VDR_Q4_1, step = VDR_Q4_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_1_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q2_K> {
    static constexpr int qk = 256, ipb = QI2_K / VDR_Q2_K, step = VDR_Q2_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q2_K_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q5_1> {
    static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_1_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q8_0> {
    static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q6_K> {
    static constexpr int qk = 256, ipb = QI6_K, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::Q3_K> {
    static constexpr int qk = 256, ipb = QI3_K, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q3_K_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ1_S> {
    static constexpr int qk = 256, ipb = QI1_S, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq1_s_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::IQ4_XS> {
    static constexpr int qk = 256, ipb = QI4_XS / 4, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
    }
};

template <> struct Fmt<GgmlType::BF16> {
    static constexpr int qk = 32, ipb = 4, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_bf16_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::MXFP4> {
    static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_mxfp4_q8_1(v, y, kbx, iqs);
    }
};
template <> struct Fmt<GgmlType::NVFP4> {
    static constexpr int qk = 64, ipb = 2, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_nvfp4_q8_1(v, y, kbx, iqs);
    }
};

#define LAMINA_TQP_FMT(T)                                                                                              \
    template <> struct Fmt<T> {                                                                                        \
        static constexpr int qk = 128, ipb = 8, step = 4;                                                              \
        __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {                            \
            return Split<T>::apply(Split<T>::load(v, kbx, iqs, tq_lut_i8), Split<T>::fetch(y, iqs));                   \
        }                                                                                                              \
    };
LAMINA_TQP_FMT(GgmlType::TQP5)
LAMINA_TQP_FMT(GgmlType::TQP6)
LAMINA_TQP_FMT(GgmlType::TQP7)
#undef LAMINA_TQP_FMT

// Every format above, for the dispatch switches: X(type) once per Fmt<type>.
// clang-format off
#define LAMINA_TQP_FMTS(X) X(GgmlType::TQP5) X(GgmlType::TQP6) X(GgmlType::TQP7)
// clang-format on
// clang-format off
#define LAMINA_FMTS(X)                                                                                                 \
    X(GgmlType::Q4_0) X(GgmlType::Q5_0) X(GgmlType::Q5_1) X(GgmlType::Q8_0) X(GgmlType::Q3_K) X(GgmlType::Q4_K)        \
    X(GgmlType::Q5_K) X(GgmlType::Q6_K) X(GgmlType::IQ2_XXS) X(GgmlType::IQ2_XS) X(GgmlType::IQ3_XXS)                  \
    X(GgmlType::IQ1_S) X(GgmlType::IQ4_NL) X(GgmlType::IQ3_S) X(GgmlType::IQ2_S) X(GgmlType::IQ4_XS)                   \
    X(GgmlType::IQ1_M) X(GgmlType::BF16) X(GgmlType::MXFP4) X(GgmlType::NVFP4) X(GgmlType::Q2_0) X(GgmlType::Q4_1)     \
    X(GgmlType::Q2_K) LAMINA_TQP_FMTS(X)
// clang-format on

inline int fmt_qk(int t) {
    switch (t) {
        // clang-format off
#define LAMINA_QK(T) case T: return Fmt<T>::qk;
        LAMINA_FMTS(LAMINA_QK)
#undef LAMINA_QK
        default: return 0;
    }
    // clang-format on
}

// The --expert-math exact dots below each compute ONE ROW PER EIGHT-LANE GROUP: lane l = lane & 7 of a group owns
// AVX2 accumulator l, and the group reduces its eight accumulators with width-8 shuffles.  A warp's four groups
// therefore take four rows at once (the callers pass each group its own row), and every group performs exactly the
// operations of the one-row-per-warp form, so the values are bitwise unchanged.  Every lane receives its own group's
// result.  All 32 lanes must call together (the shuffles are warp-wide); a caller with one row passes it to all four.

// Match ggml's x86 implementation (its AVX2 branch).  ggml keeps
// eight independent float accumulators, with each accumulator receiving the
// integer dot for four bytes in the qx/qy vectors.  The qx vector is ordered
// as q5_1 low nibbles [0..15], then high nibbles [0..15].  It applies the
// d*d product with a fused multiply-add, horizontally reduces the eight
// accumulators in hsum_float_8 order, and adds the separately accumulated
// m*s term afterward.
__device__ __forceinline__ float row_dot_q5_1_q8_1_cpu_avx2(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    const int l = lane & 7;
    float acc = 0.0f;
    float summs = 0.0f;
    {
        const block_q5_1* w = (const block_q5_1*) row;
        const int qbase = l * 4;
        for (int ib = 0; ib < nb; ++ib) {
            const uint32_t qh = (uint32_t) get_int_b4(w[ib].qh, 0);
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = qbase + j;
                const int qbyte = p < 16 ? p : p - 16;
                const int qshift = p < 16 ? 0 : 4;
                const int q = ((int) w[ib].qs[qbyte] >> qshift & 0x0f) | (((qh >> p) & 1) << 4);
                sumi += q * (int) ((const int8_t*) x[ib].qs)[p];
            }
            const float2 dm5 = __half22float2(w[ib].dm);
            const float2 ds8 = __half22float2(x[ib].ds);
            const float d5d8 = __fmul_rn(dm5.x, ds8.x);
            acc = __fmaf_rn((float) sumi, d5d8, acc);
            if (l == 0) {
                summs = __fadd_rn(summs, __fmul_rn(dm5.y, ds8.y));
            }
        }
    }
    const unsigned mask = kFullMask;
    // Every lane must execute the same shuffle instructions.  Having only
    // lane 0 issue these shuffles would read undefined values because lanes
    // 1..7 would be at a different shuffle instruction.
    const float a0 = __shfl_sync(mask, acc, 0, 8);
    const float a1 = __shfl_sync(mask, acc, 1, 8);
    const float a2 = __shfl_sync(mask, acc, 2, 8);
    const float a3 = __shfl_sync(mask, acc, 3, 8);
    const float a4 = __shfl_sync(mask, acc, 4, 8);
    const float a5 = __shfl_sync(mask, acc, 5, 8);
    const float a6 = __shfl_sync(mask, acc, 6, 8);
    const float a7 = __shfl_sync(mask, acc, 7, 8);
    float result = 0.0f;
    if (l == 0) {
        const float lo0 = __fadd_rn(a0, a4);
        const float lo1 = __fadd_rn(a1, a5);
        const float lo2 = __fadd_rn(a2, a6);
        const float lo3 = __fadd_rn(a3, a7);
        const float left = __fadd_rn(__fadd_rn(lo0, lo2), __fadd_rn(lo1, lo3));
        result = __fadd_rn(left, summs);
    }
    return __shfl_sync(mask, result, 0, 8);
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template <int TY> __device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

// ---------------------------------------------------------------- native activation-contract dots
// The native CPU path uses ggml's vec_dot_type, not the CUDA q8_1 convenience format.  UD-Q4_K_XL has
// Q4_K/Q5_K -> Q8_K for gate/up and Q5_1 -> Q8_1 or Q8_0 -> Q8_0 for down.  These helpers follow each dot's x86 AVX2
// branch in ggml: a lane of an eight-lane group owns 32 values of a super-block (Q8_0: 4 of a block), one of the AVX2
// accumulator's eight floats, and the group sums them in hsum_float_8's order.  The quantized codes and scale/min
// terms are the CPU contract's.
// A K-quant super-block's eight 6-bit scales as bytes and its eight mins as two words, sub-block i's min byte i % 4 of
// word i / 4 (ggml's kmask unpacking): a lane reads mins 2l and 2l + 1 at its runtime l by shifts, where bytes of an
// array would sit in a stack frame
__device__ __forceinline__ void unpack_k_scales_mins(const uint8_t* src, uint8_t (&sc)[8], uint32_t (&mn)[2]) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    const uint32_t* p = (const uint32_t*) src;
    uint32_t u[4] = {p[0], p[1], p[2], 0};
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const uint32_t aux = u[1] & kmask1;
    u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = aux;
    u[0] &= kmask1;
    const uint8_t* b = (const uint8_t*) u;
#pragma unroll
    for (int i = 0; i < 8; ++i) sc[i] = b[i];
    mn[0] = u[2];
    mn[1] = u[3];
}
__device__ __forceinline__ int32_t k_min(const uint32_t (&mn)[2], int i) {
    return (int32_t) (((i < 4 ? mn[0] : mn[1]) >> (8 * (i & 3))) & 0xff);
}

// ggml's x86 Q4_K/Q5_K x Q8_K dots (their AVX2 branch).  A lane-strided form, mathematically
// equivalent, sums every block's floats in another order.  So: eight persistent main accumulators and four persistent
// min accumulators, exactly as ggml_vec_dot_q4_K_q8_K / q5_K_q8_K do, then reproduce hsum_float_8 and its
// final min reduction.  Lanes 0..7 of each eight-lane group own the main
// accumulators and its lanes 0..3 the min accumulators; the result is broadcast
// to the group so the caller can still consume the group's lane zero.  Q5_K's
// `summs += dmin * total` is C, not an intrinsic: one FMA where GCC or Clang
// compiled ggml, a product then a sum where MSVC did (`fma_mins`, probed by
// cpu::ggml_q5_K_mins_rounding).
template <bool Q5>
__device__ __forceinline__ float row_dot_k_q8_k_cpu_avx2(const uint8_t* row, size_t block_stride, const block_q8_K* x,
                                                         int nb, int lane, bool fma_mins) {
    using W = typename std::conditional<Q5, block_q5_K, block_q4_K>::type;
    const int l = lane & 7;
    float acc = 0.0f;
    float acc_m = 0.0f;
    float summs = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const W* w = (const W*) (row + (size_t) kbx * block_stride);
        const block_q8_K* a = x + kbx;
        uint8_t sc[8];
        uint32_t mn[2];
        unpack_k_scales_mins(w->scales, sc, mn);

        // This is the integer grouping produced by AVX2 maddubs/madd in ggml:
        // each output lane sums four adjacent q4/q5 bytes, with the low and high
        // nibbles occupying the two 32-value halves of each 64-value quarter.
        {
            int32_t si = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int32_t lo = 0, hi = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int qi = 4 * l + p;
                    int qlo = (int) (w->qs[j * 32 + qi] & 0x0f);
                    int qhi = (int) (w->qs[j * 32 + qi] >> 4);
                    if constexpr (Q5) {
                        qlo |= ((int) (w->qh[qi] >> (2 * j + 0)) & 1) << 4;
                        qhi |= ((int) (w->qh[qi] >> (2 * j + 1)) & 1) << 4;
                    }
                    lo += qlo * (int) a->qs[j * 64 + qi];
                    hi += qhi * (int) a->qs[j * 64 + 32 + qi];
                }
                si += (int32_t) sc[2 * j + 0] * lo + (int32_t) sc[2 * j + 1] * hi;
            }
            const float2 dm = __half22float2(w->dm);
            const float d = __fmul_rn(a->d, dm.x);
            acc = fmaf(d, (float) si, acc);
        }

        // ggml's q8sums/hadd/madd path forms four signed-int32 min products.
        int32_t mi = 0;
        if (l < 4) {
            const int group = l * 4;
            const int qsum0 = (int) a->bsums[group + 0] + (int) a->bsums[group + 1];
            const int qsum1 = (int) a->bsums[group + 2] + (int) a->bsums[group + 3];
            mi = k_min(mn, 2 * l) * qsum0 + k_min(mn, 2 * l + 1) * qsum1;
        }
        if constexpr (Q5) {
            // AVX2 Q5_K reduces the four signed integer min products inside
            // each 256-element block, then adds dmin times them into a
            // persistent summs (one FMA, or a product and a sum: fma_mins).
            // Q4_K keeps its four-lane packed min accumulator below.
            const int32_t mi0 = __shfl_sync(0xffffffffu, mi, 0, 8);
            const int32_t mi1 = __shfl_sync(0xffffffffu, mi, 1, 8);
            const int32_t mi2 = __shfl_sync(0xffffffffu, mi, 2, 8);
            const int32_t mi3 = __shfl_sync(0xffffffffu, mi, 3, 8);
            if (l == 0) {
                const int32_t t01 = mi0 + mi1;
                const int32_t t23 = mi2 + mi3;
                const int32_t total = t01 + t23;
                const float2 dm = __half22float2(w->dm);
                const float dmin = -__fmul_rn(a->d, dm.y);
                summs = fma_mins ? fmaf(dmin, (float) total, summs) : __fadd_rn(summs, __fmul_rn(dmin, (float) total));
            }
        } else if (l < 4) {
            const float2 dm = __half22float2(w->dm);
            const float dmin = -__fmul_rn(a->d, dm.y);
            acc_m = fmaf(dmin, (float) mi, acc_m);
        }
    }
    const unsigned mask = kFullMask;
    const float v = acc;
    // Every lane executes every shuffle.  Keeping the shuffles out of the
    // lane-zero branch is required by CUDA's warp-synchronous contract.
    const float a0 = __shfl_sync(mask, v, 0, 8);
    const float a1 = __shfl_sync(mask, v, 1, 8);
    const float a2 = __shfl_sync(mask, v, 2, 8);
    const float a3 = __shfl_sync(mask, v, 3, 8);
    const float a4 = __shfl_sync(mask, v, 4, 8);
    const float a5 = __shfl_sync(mask, v, 5, 8);
    const float a6 = __shfl_sync(mask, v, 6, 8);
    const float a7 = __shfl_sync(mask, v, 7, 8);
    const float m0 = __shfl_sync(mask, l < 4 ? acc_m : 0.0f, 0, 8);
    const float m1 = __shfl_sync(mask, l < 4 ? acc_m : 0.0f, 1, 8);
    const float m2 = __shfl_sync(mask, l < 4 ? acc_m : 0.0f, 2, 8);
    const float m3 = __shfl_sync(mask, l < 4 ? acc_m : 0.0f, 3, 8);
    float result = 0.0f;
    if (l == 0) {
        // Same sequence as hsum_float_8: high+low, movehl pair, then scalar add.
        const float r0 = __fadd_rn(a0, a4);
        const float r1 = __fadd_rn(a1, a5);
        const float r2 = __fadd_rn(a2, a6);
        const float r3 = __fadd_rn(a3, a7);
        const float main = __fadd_rn(__fadd_rn(r0, r2), __fadd_rn(r1, r3));
        if constexpr (Q5) result = __fadd_rn(main, summs);
        else {
            const float minsum = __fadd_rn(__fadd_rn(m0, m2), __fadd_rn(m1, m3));
            result = __fadd_rn(main, minsum);
        }
    }
    return __shfl_sync(mask, result, 0, 8);
}

// ggml's x86 Q8_0 x Q8_0 dot (its AVX2 branch): a lane of an eight-lane group four values of each block, its blocks
// `block_stride` bytes apart, the group's sums in hsum_float_8's order
__device__ __forceinline__ float row_dot_q8_0_q8_0(const uint8_t* row, size_t block_stride, const block_q8_0* x, int nb,
                                                   int lane) {
    const int l = lane & 7;
    float acc = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const auto* w = (const block_q8_0*) (row + (size_t) kbx * block_stride);
        const block_q8_0* a = x + kbx;
        int32_t si = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) si += (int32_t) w->qs[4 * l + j] * (int32_t) a->qs[4 * l + j];
        const float d = __fmul_rn(__half2float(w->d), __half2float(a->d));
        acc = fmaf(d, (float) si, acc);
    }
    const unsigned mask = kFullMask;
    const float v = acc;
    const float a0 = __shfl_sync(mask, v, 0, 8), a1 = __shfl_sync(mask, v, 1, 8);
    const float a2 = __shfl_sync(mask, v, 2, 8), a3 = __shfl_sync(mask, v, 3, 8);
    const float a4 = __shfl_sync(mask, v, 4, 8), a5 = __shfl_sync(mask, v, 5, 8);
    const float a6 = __shfl_sync(mask, v, 6, 8), a7 = __shfl_sync(mask, v, 7, 8);
    float result = 0.0f;
    if (l == 0) {
        const float r0 = __fadd_rn(a0, a4), r1 = __fadd_rn(a1, a5);
        const float r2 = __fadd_rn(a2, a6), r3 = __fadd_rn(a3, a7);
        result = __fadd_rn(__fadd_rn(r0, r2), __fadd_rn(r1, r3));
    }
    return __shfl_sync(mask, result, 0, 8);
}

}   // namespace
}   // namespace lamina::kernels
