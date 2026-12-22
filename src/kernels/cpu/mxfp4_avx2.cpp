#include "lamina/kernels/cpu/iq_avx2.hpp"
#include <immintrin.h>
#include <bit>
#include <cassert>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "f16c.hpp"
#include "ggml-common.h"

namespace lamina::kernels::cpu {
namespace {
struct E8M0Half {
    float value[256]{};
    constexpr E8M0Half() {
        for (unsigned i = 0; i < 256; ++i) value[i] = std::bit_cast<float>(i < 2 ? 0x00200000u << i : (i - 1) << 23);
    }
};
constexpr E8M0Half scales{};

// Share MXFP4 unpacking across tokens. Keep ggml's even/odd FMA chains
// and horizontal reduction order for bit-identical AVX2 results.
template <int T>
void mxfp4_rows_impl(const uint8_t* w, size_t stride, int nb, const void* const* act, float* const* out, int r0,
                     int r1) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    float d[128][T];
    for (int i = 0; i < nb; ++i)
        for (int t = 0; t < T; ++t) d[i][t] = h2f(static_cast<const block_q8_0*>(act[t])[i].d);
    for (int r = r0; r < r1; ++r) {
        const auto* x = reinterpret_cast<const block_mxfp4*>(w + size_t(r) * stride);
        __m256 sum[2][T]{};
        for (int i = 0; i < nb; i += 2) {
            for (int j = 0; j < 2; ++j) {
                const auto& b = x[i + j];
                const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) b.qs));
                const __m256i idx = _mm256_blend_epi32(q, _mm256_srli_epi16(q, 4), 0xf0);
                const __m256i v = _mm256_shuffle_epi8(lut, _mm256_and_si256(idx, _mm256_set1_epi8(15)));
                const __m256i mag = _mm256_abs_epi8(v);
                const float scale = scales.value[b.e];
                for (int t = 0; t < T; ++t) {
                    const auto& y = static_cast<const block_q8_0*>(act[t])[i + j];
                    const __m256i a = _mm256_loadu_si256((const __m256i*) y.qs);
                    const __m256i p = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a, v));
                    const __m256i z = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
                    sum[j][t] = _mm256_fmadd_ps(_mm256_set1_ps(scale * d[i + j][t]), _mm256_cvtepi32_ps(z), sum[j][t]);
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            const __m256 a = _mm256_add_ps(sum[0][t], sum[1][t]);
            __m128 b = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
            b = _mm_add_ps(b, _mm_movehl_ps(b, b));
            out[t][r] = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
        }
    }
}
// Unsigned magnitude LUT for FP4 E2M1 (|kvalues_fp4[i]|, repeated in both 128-bit lanes).
// Lets vpshufb compute mag in parallel with vpsllw sign extraction, removing vpabsb from
// the critical path while remaining bitwise identical (including +/-0 and a=-128).
alignas(32) constexpr int8_t kMagFp4[32] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
};

inline float hsum8(__m256 a) {
    __m128 b = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
    b = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}

inline __m256 dot_block_ms(const uint8_t* bp, __m256i a, float d, __m256 sum,
                           __m256i lut_mag, __m256i m0f, __m256i ones) {
    const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (bp + 1)));
    const __m256i idx = _mm256_blend_epi32(q, _mm256_srli_epi16(q, 4), 0xf0);
    const __m256i mag = _mm256_shuffle_epi8(lut_mag, _mm256_and_si256(idx, m0f));
    const __m256i sgn = _mm256_slli_epi16(idx, 4);
    const __m256i p = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a, sgn));
    const __m256i z = _mm256_madd_epi16(p, ones);
    return _mm256_fmadd_ps(_mm256_set1_ps(scales.value[bp[0]] * d), _mm256_cvtepi32_ps(z), sum);
}

// Fast bitwise-exact implementation:
// - Parallel mag/sign decode (no vpabsb on critical path)
// - Specialized NB=24 (n=768, 408B rows) and NB=128 (n=4096, 2176B rows)
// - n=768: R=4 for nt=1 with aligned hoisted Q8_0 acts, R=2 for nt=2..4
// - n=4096: R=1 sequential stream with T0 prefetch ahead
template <int T, int NB, int PF>
void mxfp4_rows1_fast_impl(const uint8_t* w, size_t stride, const void* const* act, float* const* out, int r0,
                           int r1) {
    const __m256i lut_mag = _mm256_load_si256((const __m256i*) kMagFp4);
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    float d[T][NB];
    for (int t = 0; t < T; ++t) {
        const auto* yt = static_cast<const block_q8_0*>(act[t]);
        for (int i = 0; i < NB; ++i) d[t][i] = h2f(yt[i].d);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + size_t(r) * stride;
        __m256 s0[T]{}, s1[T]{};
        for (int i = 0; i < NB; i += 2) {
            if constexpr (PF > 0) {
                if (i + PF < NB) _mm_prefetch((const char*) (x + (i + PF) * 17), _MM_HINT_T0);
            }
            const uint8_t* b0 = x + size_t(i) * 17;
            const uint8_t* b1 = b0 + 17;
            if constexpr (T == 1) {
                const auto* y0 = static_cast<const block_q8_0*>(act[0]);
                s0[0] = dot_block_ms(b0, _mm256_loadu_si256((const __m256i*) y0[i].qs), d[0][i], s0[0], lut_mag, m0f,
                                     ones);
                s1[0] = dot_block_ms(b1, _mm256_loadu_si256((const __m256i*) y0[i + 1].qs), d[0][i + 1], s1[0], lut_mag,
                                     m0f, ones);
            } else {
                const __m256i q0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b0 + 1)));
                const __m256i idx0 = _mm256_blend_epi32(q0, _mm256_srli_epi16(q0, 4), 0xf0);
                const __m256i mag0 = _mm256_shuffle_epi8(lut_mag, _mm256_and_si256(idx0, m0f));
                const __m256i sgn0 = _mm256_slli_epi16(idx0, 4);
                const float sc0 = scales.value[b0[0]];
                for (int t = 0; t < T; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i*) static_cast<const block_q8_0*>(act[t])[i].qs);
                    const __m256i p = _mm256_maddubs_epi16(mag0, _mm256_sign_epi8(a, sgn0));
                    const __m256i z = _mm256_madd_epi16(p, ones);
                    s0[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc0 * d[t][i]), _mm256_cvtepi32_ps(z), s0[t]);
                }
                const __m256i q1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b1 + 1)));
                const __m256i idx1 = _mm256_blend_epi32(q1, _mm256_srli_epi16(q1, 4), 0xf0);
                const __m256i mag1 = _mm256_shuffle_epi8(lut_mag, _mm256_and_si256(idx1, m0f));
                const __m256i sgn1 = _mm256_slli_epi16(idx1, 4);
                const float sc1 = scales.value[b1[0]];
                for (int t = 0; t < T; ++t) {
                    const __m256i a =
                        _mm256_loadu_si256((const __m256i*) static_cast<const block_q8_0*>(act[t])[i + 1].qs);
                    const __m256i p = _mm256_maddubs_epi16(mag1, _mm256_sign_epi8(a, sgn1));
                    const __m256i z = _mm256_madd_epi16(p, ones);
                    s1[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc1 * d[t][i + 1]), _mm256_cvtepi32_ps(z), s1[t]);
                }
            }
        }
        for (int t = 0; t < T; ++t) out[t][r] = hsum8(_mm256_add_ps(s0[t], s1[t]));
    }
}

template <int T, int NB>
void mxfp4_rows2_fast_impl(const uint8_t* w, size_t stride, const void* const* act, float* const* out, int r0,
                           int r1) {
    const __m256i lut_mag = _mm256_load_si256((const __m256i*) kMagFp4);
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    float d[T][NB];
    for (int t = 0; t < T; ++t) {
        const auto* yt = static_cast<const block_q8_0*>(act[t]);
        for (int i = 0; i < NB; ++i) d[t][i] = h2f(yt[i].d);
    }
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint8_t* x0 = w + size_t(r) * stride;
        const uint8_t* x1 = x0 + stride;
        __m256 s00[T]{}, s01[T]{}, s10[T]{}, s11[T]{};
        for (int i = 0; i < NB; i += 2) {
            const size_t o0 = size_t(i) * 17;
            const size_t o1 = o0 + 17;
            for (int t = 0; t < T; ++t) {
                const auto* yt = static_cast<const block_q8_0*>(act[t]);
                const __m256i a0 = _mm256_loadu_si256((const __m256i*) yt[i].qs);
                s00[t] = dot_block_ms(x0 + o0, a0, d[t][i], s00[t], lut_mag, m0f, ones);
                s10[t] = dot_block_ms(x1 + o0, a0, d[t][i], s10[t], lut_mag, m0f, ones);
                const __m256i a1 = _mm256_loadu_si256((const __m256i*) yt[i + 1].qs);
                s01[t] = dot_block_ms(x0 + o1, a1, d[t][i + 1], s01[t], lut_mag, m0f, ones);
                s11[t] = dot_block_ms(x1 + o1, a1, d[t][i + 1], s11[t], lut_mag, m0f, ones);
            }
        }
        for (int t = 0; t < T; ++t) {
            out[t][r + 0] = hsum8(_mm256_add_ps(s00[t], s01[t]));
            out[t][r + 1] = hsum8(_mm256_add_ps(s10[t], s11[t]));
        }
    }
    if (r < r1) mxfp4_rows1_fast_impl<T, NB, 0>(w, stride, act, out, r, r1);
}

template <int NB>
void mxfp4_rows4_t1_fast_impl(const uint8_t* w, size_t stride, const void* const* act, float* const* out, int r0,
                              int r1) {
    const __m256i lut_mag = _mm256_load_si256((const __m256i*) kMagFp4);
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const auto* y = static_cast<const block_q8_0*>(act[0]);
    alignas(32) float d[NB];
    alignas(32) int8_t aq[NB][32];
    for (int i = 0; i < NB; ++i) {
        d[i] = h2f(y[i].d);
        _mm256_store_si256((__m256i*) aq[i], _mm256_loadu_si256((const __m256i*) y[i].qs));
    }
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* x0 = w + size_t(r) * stride;
        const uint8_t* x1 = x0 + stride;
        const uint8_t* x2 = x1 + stride;
        const uint8_t* x3 = x2 + stride;
        __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
        __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
        __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();
        for (int i = 0; i < NB; i += 2) {
            const __m256i a0 = _mm256_load_si256((const __m256i*) aq[i]);
            const float d0 = d[i];
            const size_t o0 = size_t(i) * 17;
            s00 = dot_block_ms(x0 + o0, a0, d0, s00, lut_mag, m0f, ones);
            s10 = dot_block_ms(x1 + o0, a0, d0, s10, lut_mag, m0f, ones);
            s20 = dot_block_ms(x2 + o0, a0, d0, s20, lut_mag, m0f, ones);
            s30 = dot_block_ms(x3 + o0, a0, d0, s30, lut_mag, m0f, ones);

            const __m256i a1 = _mm256_load_si256((const __m256i*) aq[i + 1]);
            const float d1 = d[i + 1];
            const size_t o1 = o0 + 17;
            s01 = dot_block_ms(x0 + o1, a1, d1, s01, lut_mag, m0f, ones);
            s11 = dot_block_ms(x1 + o1, a1, d1, s11, lut_mag, m0f, ones);
            s21 = dot_block_ms(x2 + o1, a1, d1, s21, lut_mag, m0f, ones);
            s31 = dot_block_ms(x3 + o1, a1, d1, s31, lut_mag, m0f, ones);
        }
        out[0][r + 0] = hsum8(_mm256_add_ps(s00, s01));
        out[0][r + 1] = hsum8(_mm256_add_ps(s10, s11));
        out[0][r + 2] = hsum8(_mm256_add_ps(s20, s21));
        out[0][r + 3] = hsum8(_mm256_add_ps(s30, s31));
    }
    if (r < r1) mxfp4_rows1_fast_impl<1, NB, 0>(w, stride, act, out, r, r1);
}

// Prefill-optimized MXFP4 kernel:
// - Repacks Q8_0 activations once into aligned [NB][T] 32-byte chunks with adjacent scales
// - Eliminates 34-byte-stride unaligned activation loads inside the inner loop
// - Inline parallel mag/sign decode, exact even/odd FMA chains and horizontal reduction order
// - Spill-free tiling: R=4 for NB=24 nt=1, R=2 for NB=24 nt=2, R=1 otherwise
template <int NB, int T>
struct alignas(64) PackedAct {
    alignas(32) int8_t qs[NB][T][32];
    alignas(32) float d[NB][T];
};

template <int NB, int T>
inline void pack_q8_0_once(const void* const* act, PackedAct<NB, T>& pa) {
    for (int t = 0; t < T; ++t) {
        const auto* yt = static_cast<const block_q8_0*>(act[t]);
        for (int i = 0; i < NB; ++i) {
            pa.d[i][t] = h2f(yt[i].d);
            _mm256_store_si256(reinterpret_cast<__m256i*>(pa.qs[i][t]),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yt[i].qs)));
        }
    }
}

template <int T>
inline void dot_block_packed_ms(const uint8_t* bp, const int8_t qs[T][32], const float dt[T],
                                __m256 (&sum)[T], __m256i lut_mag, __m256i m0f, __m256i ones) {
    const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1)));
    const __m256i idx = _mm256_blend_epi32(q, _mm256_srli_epi16(q, 4), 0xf0);
    const __m256i mag = _mm256_shuffle_epi8(lut_mag, _mm256_and_si256(idx, m0f));
    const __m256i sgn = _mm256_slli_epi16(idx, 4);
    const float sc = scales.value[bp[0]];
    if constexpr (T == 1) {
        const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[0]));
        const __m256i p = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a, sgn));
        const __m256i z = _mm256_madd_epi16(p, ones);
        sum[0] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[0]), _mm256_cvtepi32_ps(z), sum[0]);
    } else if constexpr (T == 2) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[0]));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[1]));
        const __m256i p0 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a0, sgn));
        const __m256i p1 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a1, sgn));
        const __m256i z0 = _mm256_madd_epi16(p0, ones);
        const __m256i z1 = _mm256_madd_epi16(p1, ones);
        sum[0] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[0]), _mm256_cvtepi32_ps(z0), sum[0]);
        sum[1] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[1]), _mm256_cvtepi32_ps(z1), sum[1]);
    } else if constexpr (T == 3) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[0]));
        const __m256i p0 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a0, sgn));
        const __m256i z0 = _mm256_madd_epi16(p0, ones);
        sum[0] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[0]), _mm256_cvtepi32_ps(z0), sum[0]);

        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[1]));
        const __m256i p1 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a1, sgn));
        const __m256i z1 = _mm256_madd_epi16(p1, ones);
        sum[1] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[1]), _mm256_cvtepi32_ps(z1), sum[1]);

        const __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[2]));
        const __m256i p2 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a2, sgn));
        const __m256i z2 = _mm256_madd_epi16(p2, ones);
        sum[2] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[2]), _mm256_cvtepi32_ps(z2), sum[2]);
    } else {
        static_assert(T == 4);
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[0]));
        const __m256i p0 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a0, sgn));
        const __m256i z0 = _mm256_madd_epi16(p0, ones);
        sum[0] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[0]), _mm256_cvtepi32_ps(z0), sum[0]);

        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[1]));
        const __m256i p1 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a1, sgn));
        const __m256i z1 = _mm256_madd_epi16(p1, ones);
        sum[1] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[1]), _mm256_cvtepi32_ps(z1), sum[1]);

        const __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[2]));
        const __m256i p2 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a2, sgn));
        const __m256i z2 = _mm256_madd_epi16(p2, ones);
        sum[2] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[2]), _mm256_cvtepi32_ps(z2), sum[2]);

        const __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qs[3]));
        const __m256i p3 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(a3, sgn));
        const __m256i z3 = _mm256_madd_epi16(p3, ones);
        sum[3] = _mm256_fmadd_ps(_mm256_set1_ps(sc * dt[3]), _mm256_cvtepi32_ps(z3), sum[3]);
    }
}

template <int T, int NB, int PF>
void mxfp4_rows1_zen_tail(const uint8_t* w, size_t stride, const PackedAct<NB, T>& pa, float* const* out, int r0,
                          int r1) {
    const __m256i lut_mag = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMagFp4));
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + size_t(r) * stride;
        __m256 s0[T]{}, s1[T]{};
        for (int i = 0; i < NB; i += 2) {
            if constexpr (PF > 0) {
                if (i + PF < NB) _mm_prefetch(reinterpret_cast<const char*>(x + size_t(i + PF) * 17), _MM_HINT_T0);
            }
            const uint8_t* b0 = x + size_t(i) * 17;
            const uint8_t* b1 = b0 + 17;
            dot_block_packed_ms<T>(b0, pa.qs[i], pa.d[i], s0, lut_mag, m0f, ones);
            dot_block_packed_ms<T>(b1, pa.qs[i + 1], pa.d[i + 1], s1, lut_mag, m0f, ones);
        }
        for (int t = 0; t < T; ++t) out[t][r] = hsum8(_mm256_add_ps(s0[t], s1[t]));
    }
}

template <int T, int NB, int PF>
void mxfp4_rows1_zen_impl(const uint8_t* w, size_t stride, const void* const* act, float* const* out, int r0, int r1) {
    PackedAct<NB, T> pa;
    pack_q8_0_once<NB, T>(act, pa);
    mxfp4_rows1_zen_tail<T, NB, PF>(w, stride, pa, out, r0, r1);
}

template <int NB, int PF>
void mxfp4_rows2_t2_zen_impl(const uint8_t* w, size_t stride, const void* const* act, float* const* out, int r0,
                             int r1) {
    PackedAct<NB, 2> pa;
    pack_q8_0_once<NB, 2>(act, pa);
    const __m256i lut_mag = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMagFp4));
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint8_t* x0 = w + size_t(r) * stride;
        const uint8_t* x1 = x0 + stride;
        __m256 s00[2]{}, s01[2]{}, s10[2]{}, s11[2]{};
        for (int i = 0; i < NB; i += 2) {
            if constexpr (PF > 0) {
                if (i + PF < NB) {
                    _mm_prefetch(reinterpret_cast<const char*>(x0 + size_t(i + PF) * 17), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x1 + size_t(i + PF) * 17), _MM_HINT_T0);
                }
            }
            const size_t o0 = size_t(i) * 17;
            const size_t o1 = o0 + 17;
            const __m256i a00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.qs[i][0]));
            const __m256i a01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.qs[i][1]));
            s00[0] = dot_block_ms(x0 + o0, a00, pa.d[i][0], s00[0], lut_mag, m0f, ones);
            s10[0] = dot_block_ms(x1 + o0, a00, pa.d[i][0], s10[0], lut_mag, m0f, ones);
            s00[1] = dot_block_ms(x0 + o0, a01, pa.d[i][1], s00[1], lut_mag, m0f, ones);
            s10[1] = dot_block_ms(x1 + o0, a01, pa.d[i][1], s10[1], lut_mag, m0f, ones);

            const __m256i a10 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.qs[i + 1][0]));
            const __m256i a11 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.qs[i + 1][1]));
            s01[0] = dot_block_ms(x0 + o1, a10, pa.d[i + 1][0], s01[0], lut_mag, m0f, ones);
            s11[0] = dot_block_ms(x1 + o1, a10, pa.d[i + 1][0], s11[0], lut_mag, m0f, ones);
            s01[1] = dot_block_ms(x0 + o1, a11, pa.d[i + 1][1], s01[1], lut_mag, m0f, ones);
            s11[1] = dot_block_ms(x1 + o1, a11, pa.d[i + 1][1], s11[1], lut_mag, m0f, ones);
        }
        out[0][r + 0] = hsum8(_mm256_add_ps(s00[0], s01[0]));
        out[1][r + 0] = hsum8(_mm256_add_ps(s00[1], s01[1]));
        out[0][r + 1] = hsum8(_mm256_add_ps(s10[0], s11[0]));
        out[1][r + 1] = hsum8(_mm256_add_ps(s10[1], s11[1]));
    }
    if (r < r1) mxfp4_rows1_zen_tail<2, NB, 0>(w, stride, pa, out, r, r1);
}

template <int NB, int PF>
void mxfp4_rows4_t1_zen_impl(const uint8_t* w, size_t stride, const void* const* act, float* const* out, int r0,
                             int r1) {
    PackedAct<NB, 1> pa;
    pack_q8_0_once<NB, 1>(act, pa);
    const __m256i lut_mag = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMagFp4));
    const __m256i m0f = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* x0 = w + size_t(r) * stride;
        const uint8_t* x1 = x0 + stride;
        const uint8_t* x2 = x1 + stride;
        const uint8_t* x3 = x2 + stride;
        __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
        __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
        __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();
        for (int i = 0; i < NB; i += 2) {
            if constexpr (PF > 0) {
                if (i + PF < NB) {
                    _mm_prefetch(reinterpret_cast<const char*>(x0 + size_t(i + PF) * 17), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x1 + size_t(i + PF) * 17), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x2 + size_t(i + PF) * 17), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(x3 + size_t(i + PF) * 17), _MM_HINT_T0);
                }
            }
            const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.qs[i][0]));
            const float d0 = pa.d[i][0];
            const size_t o0 = size_t(i) * 17;
            s00 = dot_block_ms(x0 + o0, a0, d0, s00, lut_mag, m0f, ones);
            s10 = dot_block_ms(x1 + o0, a0, d0, s10, lut_mag, m0f, ones);
            s20 = dot_block_ms(x2 + o0, a0, d0, s20, lut_mag, m0f, ones);
            s30 = dot_block_ms(x3 + o0, a0, d0, s30, lut_mag, m0f, ones);

            const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa.qs[i + 1][0]));
            const float d1 = pa.d[i + 1][0];
            const size_t o1 = o0 + 17;
            s01 = dot_block_ms(x0 + o1, a1, d1, s01, lut_mag, m0f, ones);
            s11 = dot_block_ms(x1 + o1, a1, d1, s11, lut_mag, m0f, ones);
            s21 = dot_block_ms(x2 + o1, a1, d1, s21, lut_mag, m0f, ones);
            s31 = dot_block_ms(x3 + o1, a1, d1, s31, lut_mag, m0f, ones);
        }
        out[0][r + 0] = hsum8(_mm256_add_ps(s00, s01));
        out[0][r + 1] = hsum8(_mm256_add_ps(s10, s11));
        out[0][r + 2] = hsum8(_mm256_add_ps(s20, s21));
        out[0][r + 3] = hsum8(_mm256_add_ps(s30, s31));
    }
    if (r < r1) mxfp4_rows1_zen_tail<1, NB, 0>(w, stride, pa, out, r, r1);
}

template <int PF_24, int PF_128>
void dispatch_zen(const uint8_t* w, size_t stride, int n, const void* const* act, int nt, float* const* out, int r0,
                  int r1) {
    assert((n == 768 || n == 4096) && nt >= 1 && nt <= 4);
    if (n == 768) {
        switch (nt) {
            case 1: return mxfp4_rows4_t1_zen_impl<24, PF_24>(w, stride, act, out, r0, r1);
            case 2: return mxfp4_rows2_t2_zen_impl<24, PF_24>(w, stride, act, out, r0, r1);
            case 3: return mxfp4_rows1_zen_impl<3, 24, PF_24>(w, stride, act, out, r0, r1);
            case 4: return mxfp4_rows1_zen_impl<4, 24, PF_24>(w, stride, act, out, r0, r1);
        }
    } else {
        switch (nt) {
            case 1: return mxfp4_rows1_zen_impl<1, 128, PF_128>(w, stride, act, out, r0, r1);
            case 2: return mxfp4_rows1_zen_impl<2, 128, PF_128>(w, stride, act, out, r0, r1);
            case 3: return mxfp4_rows1_zen_impl<3, 128, PF_128>(w, stride, act, out, r0, r1);
            case 4: return mxfp4_rows1_zen_impl<4, 128, PF_128>(w, stride, act, out, r0, r1);
        }
    }
}
}   // namespace
void mxfp4_rows_avx2(const uint8_t* w, size_t stride, int n, const void* const* act, int nt, float* const* out, int r0,
                     int r1) {
    assert((n == 768 || n == 4096) && nt >= 1 && nt <= 4);
    switch (nt) {
        case 1: return mxfp4_rows_impl<1>(w, stride, n / 32, act, out, r0, r1);
        case 2: return mxfp4_rows_impl<2>(w, stride, n / 32, act, out, r0, r1);
        case 3: return mxfp4_rows_impl<3>(w, stride, n / 32, act, out, r0, r1);
        case 4: return mxfp4_rows_impl<4>(w, stride, n / 32, act, out, r0, r1);
    }
}
void mxfp4_rows_avx2_fast(const uint8_t* w, size_t stride, int n, const void* const* act, int nt, float* const* out,
                          int r0, int r1) {
    assert((n == 768 || n == 4096) && nt >= 1 && nt <= 4);
    if (n == 768) {
        switch (nt) {
            case 1: return mxfp4_rows4_t1_fast_impl<24>(w, stride, act, out, r0, r1);
            case 2: return mxfp4_rows2_fast_impl<2, 24>(w, stride, act, out, r0, r1);
            case 3: return mxfp4_rows2_fast_impl<3, 24>(w, stride, act, out, r0, r1);
            case 4: return mxfp4_rows2_fast_impl<4, 24>(w, stride, act, out, r0, r1);
        }
    } else {
        switch (nt) {
            case 1: return mxfp4_rows1_fast_impl<1, 128, 8>(w, stride, act, out, r0, r1);
            case 2: return mxfp4_rows1_fast_impl<2, 128, 8>(w, stride, act, out, r0, r1);
            case 3: return mxfp4_rows1_fast_impl<3, 128, 8>(w, stride, act, out, r0, r1);
            case 4: return mxfp4_rows1_fast_impl<4, 128, 8>(w, stride, act, out, r0, r1);
        }
    }
}
void mxfp4_rows_avx2_prefill(const uint8_t* w, size_t stride, int n, const void* const* act, int nt,
                             float* const* out, int r0, int r1) {
    dispatch_zen<0, 8>(w, stride, n, act, nt, out, r0, r1);
}
}   // namespace lamina::kernels::cpu
