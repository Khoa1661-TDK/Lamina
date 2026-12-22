// tests/kernels/cpu/mxfp4_fast_parity.cpp - Standalone byte-parity regression test
// for mxfp4_rows_avx2 vs mxfp4_rows_avx2_fast (widths 768 & 4096, nt 1..4).
//
// Standalone build & run (CPU only, no CMake/GPU needed):
//   g++ -std=c++20 -O3 -mavx2 -mfma -mf16c \
//       -Iinclude -Isrc/kernels/cpu -Ithird_party/ggml \
//       src/kernels/cpu/mxfp4_avx2.cpp tests/kernels/cpu/mxfp4_fast_parity.cpp \
//       -o /tmp/mxfp4_fast_parity && /tmp/mxfp4_fast_parity

#include "lamina/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using lamina::kernels::cpu::mxfp4_rows_avx2;
using lamina::kernels::cpu::mxfp4_rows_avx2_fast;

namespace {

uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

bool check_case(const char* label, const uint8_t* w, size_t stride, int n, const void* const* act, int nt,
                int max_rows, int r0, int r1) {
    constexpr uint32_t kSentinelBits = 0x7fc0deadU;
    float sentinel = 0.f;
    std::memcpy(&sentinel, &kSentinelBits, sizeof(sentinel));

    std::vector<float> o0[4], o1[4];
    float* po0[4];
    float* po1[4];
    for (int t = 0; t < 4; ++t) {
        o0[t].assign(size_t(max_rows), sentinel);
        o1[t].assign(size_t(max_rows), sentinel);
        po0[t] = o0[t].data();
        po1[t] = o1[t].data();
    }

    mxfp4_rows_avx2(w, stride, n, act, nt, po0, r0, r1);
    mxfp4_rows_avx2_fast(w, stride, n, act, nt, po1, r0, r1);

    for (int t = 0; t < 4; ++t) {
        if (std::memcmp(o0[t].data(), o1[t].data(), size_t(max_rows) * sizeof(float)) != 0) {
            std::printf("FAIL %s n=%d stride=%zu nt=%d [%d,%d) t=%d\n", label, n, stride, nt, r0, r1, t);
            return false;
        }
        // Verify guard elements outside [r0, r1) and untouched tokens >= nt remain sentinel.
        for (int r = 0; r < max_rows; ++r) {
            if (t >= nt || r < r0 || r >= r1) {
                uint32_t bits = 0;
                std::memcpy(&bits, &o1[t][r], sizeof(bits));
                if (bits != kSentinelBits) {
                    std::printf("FAIL guard %s n=%d stride=%zu nt=%d [%d,%d) t=%d r=%d\n",
                                label, n, stride, nt, r0, r1, t, r);
                    return false;
                }
            }
        }
    }
    return true;
}

}   // namespace

int main() {
    std::mt19937 rng(42);
    const int ranges[][2] = {
        {0, 0}, {5, 5},
        {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 7},
        {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}, {1, 8},
        {2, 5}, {3, 10}, {7, 13},
    };

    for (int n : {768, 4096}) {
        const int nb = n / 32;
        const int max_rows = (n == 768) ? 64 : 32;
        const size_t tight_stride = size_t(nb) * 17;
        const size_t padded_stride = tight_stride + 13;   // unaligned row stride

        for (size_t stride : {tight_stride, padded_stride}) {
            // Allocate with extra leading padding to test nonzero unaligned weight offsets.
            constexpr size_t kLeadOffset = 7;
            std::vector<uint8_t> wbuf(kLeadOffset + stride * size_t(max_rows));
            uint8_t* w = wbuf.data() + kLeadOffset;

            // Realistic exponents (110..129) and random nibbles
            for (int r = 0; r < max_rows; ++r) {
                uint8_t* row = w + size_t(r) * stride;
                for (int b = 0; b < nb; ++b) {
                    row[size_t(b) * 17] = uint8_t(rng() % 20 + 110);
                    for (int k = 1; k < 17; ++k) row[size_t(b) * 17 + k] = uint8_t(rng());
                }
            }

            block_q8_0 a[4][128]{};
            const void* act[4];
            for (int t = 0; t < 4; ++t) {
                for (int b = 0; b < nb; ++b) {
                    float d = (int(rng() % 2000) - 1000) * 0.001f;
                    a[t][b].d = f32_to_f16_bits(d);
                    for (int k = 0; k < 32; ++k) a[t][b].qs[k] = int8_t(int(rng() % 255) - 127);
                }
                act[t] = a[t];
            }

            const int extra_ranges[][2] = {
                {0, max_rows},
                {1, max_rows - 1},
                {max_rows - 3, max_rows},
                {max_rows - 1, max_rows},
            };
            for (int nt = 1; nt <= 4; ++nt) {
                for (auto& rg : ranges)
                    if (!check_case("random", w, stride, n, act, nt, max_rows, rg[0], rg[1])) return 1;
                for (auto& rg : extra_ranges)
                    if (!check_case("random_tail", w, stride, n, act, nt, max_rows, rg[0], rg[1])) return 1;
            }

            // Edge exponents (e=0,1,2,127,200,254,255), a=-128, and +/-0 nibbles (0x08/0x80)
            static constexpr uint8_t kEdgeExps[] = {0, 1, 2, 127, 200, 254, 255};
            for (int r = 0; r < max_rows; ++r) {
                uint8_t* row = w + size_t(r) * stride;
                for (int b = 0; b < nb; ++b) {
                    row[size_t(b) * 17] = kEdgeExps[(r * nb + b) % (sizeof(kEdgeExps) / sizeof(kEdgeExps[0]))];
                    for (int k = 1; k < 17; ++k)
                        row[size_t(b) * 17 + k] = uint8_t((k % 3 == 0) ? 0x08 : (k % 3 == 1) ? 0x80 : rng());
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int b = 0; b < nb; ++b) {
                    a[t][b].qs[b % 32] = int8_t(-128);
                    a[t][b].qs[(b + 1) % 32] = int8_t(127);
                }
            }
            for (int nt = 1; nt <= 4; ++nt) {
                for (auto& rg : ranges)
                    if (!check_case("edge", w, stride, n, act, nt, max_rows, rg[0], rg[1])) return 1;
                for (auto& rg : extra_ranges)
                    if (!check_case("edge_tail", w, stride, n, act, nt, max_rows, rg[0], rg[1])) return 1;
            }
        }
    }

    std::puts("PASS mxfp4_fast_parity: n={768,4096} nt=1..4 aligned/unaligned/tail/offset/edge");
    return 0;
}
