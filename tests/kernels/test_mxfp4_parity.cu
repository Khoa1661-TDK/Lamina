// Model-free NemoChonk MXFP4 checks. The prompt oracle reads the actual Q8_1
// bytes, so rounding activations to int8 isn't counted as a matrix error.
#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/nemo_prompt.hpp"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace lamina::kernels;
using lamina::core::DeviceBuffer;
constexpr int lat = 768, hid = 4096, rows = 32, type = lamina::GgmlType::MXFP4;
constexpr size_t matrix = lat * hid / 32 * 17;

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

template <class T> T* buffer(DeviceBuffer& b, size_t n, const T* src = nullptr) {
    if (!b.alloc(n * sizeof(T))) check(b.refusal());
    if (src) check(cudaMemcpy(b.get(), src, n * sizeof(T), cudaMemcpyHostToDevice));
    return b.as<T>();
}

template <class T> std::vector<T> readback(const T* data, size_t n) {
    std::vector<T> result(n);
    check(cudaMemcpy(result.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

void compare(const char* label, int n, const std::vector<float>& ref, float* y) {
    auto got = readback(y, ref.size());
    float worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float err = std::abs(got[i] - ref[i]) / (1 + std::abs(ref[i]));
        if (!std::isfinite(err) || err > 0.0002f) {
            std::fprintf(stderr, "%s %d at %zu: got %g expected %g\n", label, n, i, got[i], ref[i]);
            std::exit(1);
        }
        worst = std::max(err, worst);
    }
    std::printf("PASS %s %d max_abs_over_1_plus_abs_ref=%.6g\n", label, n, worst);
}

void compare_bitwise_f32(const char* label, int n, const std::vector<float>& ref, float* y) {
    auto got = readback(y, ref.size());
    size_t diffs = 0;
    float worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &ref[i], 4);
        if (a != b) {
            if (diffs < 5)
                std::fprintf(stderr, "%s %d BIT DIFF at %zu: got %.9g (0x%08x) expected %.9g (0x%08x)\n",
                             label, n, i, got[i], a, ref[i], b);
            ++diffs;
        }
        float err = std::abs(got[i] - ref[i]) / (1 + std::abs(ref[i]));
        if (!std::isfinite(err) || err > 0.0002f) {
            std::fprintf(stderr, "%s %d FAIL at %zu: got %g expected %g\n", label, n, i, got[i], ref[i]);
            std::exit(1);
        }
        worst = std::max(err, worst);
    }
    if (diffs > 0) {
        std::fprintf(stderr, "FAIL %s %d: %zu bitwise diffs (max_err=%.6g)\n", label, n, diffs, worst);
        std::exit(1);
    }
    std::printf("PASS %s %d bitwise-exact (%zu floats)\n", label, n, ref.size());
}

void compare_bitwise_u8(const char* label, int n, const std::vector<uint8_t>& ref, uint8_t* y) {
    auto got = readback(y, ref.size());
    if (got != ref) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i] != ref[i]) {
                std::fprintf(stderr, "FAIL %s %d byte diff at %zu: got 0x%02x expected 0x%02x\n",
                             label, n, i, got[i], ref[i]);
                std::exit(1);
            }
        }
    }
    std::printf("PASS %s %d bitwise-exact (%zu bytes)\n", label, n, ref.size());
}

void bench_fp4_vs_soa(int n_lat, int n_ff) {
    constexpr int n_experts = 32;   // 32 * 3.34 MB = ~107 MB (> 32 MB L2 -> cold weights)
    const size_t mat = size_t(n_lat) * n_ff / 32 * 17;
    const size_t exp_bytes = 2 * mat;
    std::mt19937 rng(12345);
    std::vector<uint8_t> w(n_experts * exp_bytes);
    for (size_t i = 0; i < w.size(); ++i) w[i] = i % 17 ? uint8_t(rng()) : uint8_t(118 + rng() % 4);
    DeviceBuffer d_w, d_x, d_q, d_h, d_y;
    auto* soa = buffer(d_w, w.size(), w.data());
    nemo_repack_mxfp4_experts_inplace(soa, n_experts, mat, exp_bytes, nullptr);
    std::vector<float> x(4 * n_lat);
    for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 1000.0f;
    auto* dx = buffer(d_x, x.size(), x.data());
    auto* q = buffer<uint8_t>(d_q, 4 * (n_lat / 32) * 36);
    auto* h = buffer<uint8_t>(d_h, 40 * (n_ff / 32) * 36);
    auto* y = buffer<float>(d_y, 40 * n_lat);
    quantize_q8_1_rows(dx, 4, n_lat, q, nullptr);
    check(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    check(cudaEventCreate(&ev0));
    check(cudaEventCreate(&ev1));
    const size_t up_row = size_t(n_lat / 32) * 17;
    const size_t dn_row = size_t(n_ff / 32) * 17;

    auto time_fn = [&](auto&& fn, int iters) -> float {
        for (int i = 0; i < 20; ++i) fn(i);
        check(cudaDeviceSynchronize());
        check(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn(i);
        check(cudaEventRecord(ev1));
        check(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms * 1000.0f / iters;
    };

    std::puts("\n--- Microbench: MXFP4 SOA DP4A vs sm_120a native FP4 TC (RTX 5060 Ti) ---");
    for (bool cold : {false, true}) {
        const int iters = cold ? 400 : 800;
        std::printf("[%s L2]\n", cold ? "COLD" : "WARM");
        for (int cnt : {1, 2, 4, 8}) {
            auto mk = [&](int iter) {
                NemoExpertBatch b{};
                b.count = cnt;
                const int base = cold ? ((iter * cnt) % n_experts) : 0;
                for (int i = 0; i < cnt; ++i) {
                    const int e = (base + i) % n_experts;
                    b.up[i] = soa + size_t(e) * exp_bytes;
                    b.dn[i] = b.up[i] + mat;
                    b.tok[i] = i % 2;
                    b.dst[i] = i;
                }
                return b;
            };
            const float us_dp4a = time_fn([&](int i) {
                nemo_grouped_moe(type, type, up_row, dn_row, n_lat, n_ff, mk(i), q, h, y, nullptr, true);
            }, iters);
            const float us_fp4 = time_fn([&](int i) {
                nemo_grouped_mxfp4_fp4(up_row, dn_row, n_lat, n_ff, mk(i), q, h, y, nullptr, true);
            }, iters);
            std::printf("  grouped cnt=%d:  DP4A=%7.2f us   FP4=%7.2f us   speedup=%.3fx\n",
                        cnt, us_dp4a, us_fp4, us_dp4a / us_fp4);
        }
        for (int mode = 0; mode < 2; ++mode) {   // 0: mix 1+2, 1: all-2
            for (int cnt : {2, 4, 8}) {
                auto mk = [&](int iter) {
                    NemoDedupBatch d{};
                    d.count = cnt;
                    const int base = cold ? ((iter * cnt) % n_experts) : 0;
                    int hq = 0;
                    for (int i = 0; i < cnt; ++i) {
                        const int e = (base + i) % n_experts;
                        d.up[i] = soa + size_t(e) * exp_bytes;
                        d.dn[i] = d.up[i] + mat;
                        d.tok0[i] = 0;
                        d.dst0[i] = hq;
                        d.hq0[i] = hq++;
                        if (mode == 1 || (i % 2 == 0)) {
                            d.tok1[i] = 1;
                            d.dst1[i] = hq;
                            d.hq1[i] = hq++;
                        } else {
                            d.tok1[i] = -1;
                            d.dst1[i] = -1;
                            d.hq1[i] = -1;
                        }
                    }
                    return d;
                };
                const float us_dp4a = time_fn([&](int i) {
                    nemo_grouped_mxfp4_dedup(up_row, dn_row, n_lat, n_ff, mk(i), q, h, y, nullptr, true);
                }, iters);
                const float us_fp4 = time_fn([&](int i) {
                    nemo_grouped_mxfp4_dedup_fp4(up_row, dn_row, n_lat, n_ff, mk(i), q, h, y, nullptr, true);
                }, iters);
                std::printf("  dedup(%s) cnt=%d: DP4A=%7.2f us   FP4=%7.2f us   speedup=%.3fx\n",
                            mode ? "all2" : "mix ", cnt, us_dp4a, us_fp4, us_dp4a / us_fp4);
            }
        }
    }
    check(cudaEventDestroy(ev0));
    check(cudaEventDestroy(ev1));
}

float dot(const uint8_t* w, const uint8_t* x, int width) {
    constexpr int values[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    double sum = 0;
    for (int b = 0; b < width / 32; ++b, w += 17, x += 36) {
        __half scale;
        std::memcpy(&scale, x, sizeof(scale));
        int acc = 0;
        for (int j = 0; j < 16; ++j)
            acc += values[w[1 + j] & 15] * int8_t(x[4 + j]) + values[w[1 + j] >> 4] * int8_t(x[20 + j]);
        sum += std::ldexp(double(acc) * __half2float(scale), int(w[0]) - 128);
    }
    return float(sum);
}
}   // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    int ndev = 0;
    check(cudaGetDeviceCount(&ndev));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s sm_%d%d (nemo_mxfp4_fp4_available=%d)\n",
                prop.name, prop.major, prop.minor, int(nemo_mxfp4_fp4_available()));
    std::mt19937 rng(42);
    std::vector<uint8_t> w(4 * matrix);
    for (size_t i = 0; i < w.size(); ++i) w[i] = i % 17 ? uint8_t(rng()) : 118 + rng() % 4;
    DeviceBuffer raw, packed, input, act, scratch, output, reference;
    auto* aos = buffer(raw, w.size(), w.data());
    auto* soa = buffer(packed, w.size(), w.data());
    nemo_repack_mxfp4_experts_inplace(soa, 2, matrix, 2 * matrix, nullptr);
    auto actual = readback(soa, w.size());
    for (int m = 0; m < 4; ++m) {
        int nb = (m % 2 ? hid : lat) / 32;
        for (int i = 0; i < lat * hid / 32; ++i) {
            int row = i / nb, lane = row % 32;
            auto* src = w.data() + m * matrix + i * 17;
            auto* tile = actual.data() + m * matrix + ((row / 32) * nb + i % nb) * 544;
            if (tile[512 + lane] != src[0] || std::memcmp(tile + 16 * lane, src + 1, 16)) return 1;
        }
    }
    std::puts("PASS repack UP and DOWN byte-exact");
    std::vector<float> x(rows * hid);
    for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 1000;
    auto* dx = buffer(input, x.size(), x.data());
    auto* q = buffer<uint8_t>(act, rows * hid / 32 * 36);
    auto* h = buffer<uint8_t>(scratch, rows * hid / 32 * 36);
    auto* y = buffer<float>(output, rows * hid);
    auto* ref = buffer<float>(reference, rows * lat);
    NemoExpertBatch batch{};
    for (bool up : {true, false}) {
        int k = up ? lat : hid, n = up ? hid : lat;
        quantize_q8_1_rows(dx, 8, k, q, nullptr);
        auto q8 = readback(q, 8 * k / 32 * 36);
        std::vector<float> expected(8 * n);
        batch.count = 8;
        for (int i = 0; i < 8; ++i) {
            batch.up[i] = soa;
            batch.dn[i] = soa + matrix;
            batch.tok[i] = batch.dst[i] = 7 - i;
            for (int j = 0; j < n; ++j)
                expected[(up ? i : batch.dst[i]) * n + j] = dot(w.data() + (up ? 0 : matrix) + j * k / 32 * 17,
                                                                q8.data() + (up ? batch.tok[i] : i) * k / 32 * 36, k);
        }
        for (int cols : {1, 2, 4, 8}) {
            check(cudaMemset(y, 0xff, expected.size() * sizeof(float)));
            nemo_prompt_mxfp4(batch, cols, up, q, y, nullptr);
            compare(up ? "prompt UP cols" : "prompt DOWN cols", cols, expected, y);
        }
    }
    quantize_q8_1_rows(dx, rows, lat, q, nullptr);
    auto grouped = [&](int count, bool repacked, float* out) {
        batch.count = count;
        for (int i = 0; i < count; ++i) {
            batch.up[i] = (repacked ? soa : aos) + (count == 3 && i == 2 ? 2 * matrix : 0);
            batch.dn[i] = batch.up[i] + matrix;
            batch.tok[i] = count == 3 ? i % 2 : (i + 1) % count;
            batch.dst[i] = count - i - 1;
        }
        check(cudaMemset(out, 0xff, count * lat * sizeof(float)));
        nemo_grouped_moe(type, type, lat / 32 * 17, hid / 32 * 17, lat, hid, batch, q, h, out, nullptr, repacked);
    };
    grouped(3, false, ref);
    auto expected = readback(ref, 3 * lat);
    grouped(3, true, y);
    compare("grouped vs AoS rows", 3, expected, y);
    NemoDedupBatch d{};
    d.count = 2;
    for (int i = 0; i < 2; ++i) {
        d.up[i] = batch.up[2 * i];
        d.dn[i] = batch.dn[2 * i];
        d.tok0[i] = 0;
        d.tok1[i] = i ? -1 : 1;
        d.dst0[i] = 2 - 2 * i;
        d.dst1[i] = 1;
        d.hq0[i] = 2 * i;
        d.hq1[i] = 1;
    }
    check(cudaMemset(y, 0xff, 3 * lat * sizeof(float)));
    nemo_grouped_mxfp4_dedup(lat / 32 * 17, hid / 32 * 17, lat, hid, d, q, h, y, nullptr);
    compare("dedup 1+2 vs AoS rows", 3, expected, y);

    // Bitwise parity: sm_120a native FP4 TC vs existing SOA DP4A (including hidden Q8_1 bytes).
    DeviceBuffer h_ref_buf;
    auto* h_ref = buffer<uint8_t>(h_ref_buf, rows * hid / 32 * 36);
    const size_t up_row = size_t(lat / 32) * 17;
    const size_t dn_row = size_t(hid / 32) * 17;
    const size_t hq_block_bytes = size_t(hid / 32) * 36;
    for (int cnt : {1, 2, 3, 8}) {
        batch.count = cnt;
        for (int i = 0; i < cnt; ++i) {
            batch.up[i] = soa + (i & 1) * 2 * matrix;
            batch.dn[i] = batch.up[i] + matrix;
            batch.tok[i] = i % 4;
            batch.dst[i] = cnt - 1 - i;
        }
        check(cudaMemset(h_ref, 0xaa, size_t(cnt) * hq_block_bytes));
        check(cudaMemset(ref, 0xff, size_t(cnt) * lat * sizeof(float)));
        nemo_grouped_moe(type, type, up_row, dn_row, lat, hid, batch, q, h_ref, ref, nullptr, true);
        auto exp_h = readback(h_ref, size_t(cnt) * hq_block_bytes);
        auto exp_y = readback(ref, size_t(cnt) * lat);
        check(cudaMemset(h, 0x55, size_t(cnt) * hq_block_bytes));
        check(cudaMemset(y, 0xff, size_t(cnt) * lat * sizeof(float)));
        nemo_grouped_mxfp4_fp4(up_row, dn_row, lat, hid, batch, q, h, y, nullptr, true);
        compare_bitwise_u8("fp4 grouped hidden vs SOA", cnt, exp_h, h);
        compare_bitwise_f32("fp4 grouped out vs SOA", cnt, exp_y, y);
    }
    // Edge-case Q8_1 bytes covering all signed int8 values including -128, -65, -64, -1, 0, 1, 63, 64, 127.
    {
        std::vector<uint8_t> edge_q8(2 * (lat / 32) * 36);
        const __half one = __float2half(0.25f);
        for (int tok = 0; tok < 2; ++tok) {
            for (int kb = 0; kb < lat / 32; ++kb) {
                uint8_t* blk = edge_q8.data() + size_t(tok * (lat / 32) + kb) * 36;
                std::memcpy(blk, &one, sizeof(one));
                blk[2] = blk[3] = 0;
                for (int j = 0; j < 32; ++j)
                    blk[4 + j] = uint8_t(int8_t(-128 + ((tok * 73 + kb * 19 + j * 13) & 255)));
            }
        }
        DeviceBuffer eq_buf;
        auto* eq = buffer(eq_buf, edge_q8.size(), edge_q8.data());
        NemoDedupBatch ed{};
        ed.count = 4;
        int hq_n = 0;
        for (int i = 0; i < 4; ++i) {
            ed.up[i] = soa + (i & 1) * 2 * matrix;
            ed.dn[i] = ed.up[i] + matrix;
            ed.tok0[i] = 0;
            ed.dst0[i] = hq_n;
            ed.hq0[i] = hq_n++;
            if (i < 2) {
                ed.tok1[i] = 1;
                ed.dst1[i] = hq_n;
                ed.hq1[i] = hq_n++;
            } else {
                ed.tok1[i] = -1;
                ed.dst1[i] = -1;
                ed.hq1[i] = -1;
            }
        }
        check(cudaMemset(h_ref, 0xaa, size_t(hq_n) * hq_block_bytes));
        check(cudaMemset(ref, 0xff, size_t(hq_n) * lat * sizeof(float)));
        nemo_grouped_mxfp4_dedup(up_row, dn_row, lat, hid, ed, eq, h_ref, ref, nullptr, true);
        auto exp_h = readback(h_ref, size_t(hq_n) * hq_block_bytes);
        auto exp_y = readback(ref, size_t(hq_n) * lat);
        check(cudaMemset(h, 0x55, size_t(hq_n) * hq_block_bytes));
        check(cudaMemset(y, 0xff, size_t(hq_n) * lat * sizeof(float)));
        nemo_grouped_mxfp4_dedup_fp4(up_row, dn_row, lat, hid, ed, eq, h, y, nullptr, true);
        compare_bitwise_u8("fp4 dedup edge-q8 hidden vs SOA", hq_n, exp_h, h);
        compare_bitwise_f32("fp4 dedup edge-q8 out vs SOA", hq_n, exp_y, y);
        // Also test single-token edge-q8 through grouped path.
        batch.count = 2;
        for (int i = 0; i < 2; ++i) {
            batch.up[i] = soa + i * 2 * matrix;
            batch.dn[i] = batch.up[i] + matrix;
            batch.tok[i] = i;
            batch.dst[i] = i;
        }
        check(cudaMemset(h_ref, 0xaa, 2 * hq_block_bytes));
        check(cudaMemset(ref, 0xff, 2 * lat * sizeof(float)));
        nemo_grouped_moe(type, type, up_row, dn_row, lat, hid, batch, eq, h_ref, ref, nullptr, true);
        exp_h = readback(h_ref, 2 * hq_block_bytes);
        exp_y = readback(ref, 2 * lat);
        check(cudaMemset(h, 0x55, 2 * hq_block_bytes));
        check(cudaMemset(y, 0xff, 2 * lat * sizeof(float)));
        nemo_grouped_mxfp4_fp4(up_row, dn_row, lat, hid, batch, eq, h, y, nullptr, true);
        compare_bitwise_u8("fp4 grouped edge-q8 hidden vs SOA", 2, exp_h, h);
        compare_bitwise_f32("fp4 grouped edge-q8 out vs SOA", 2, exp_y, y);
    }
    // Dedup all-1, all-2, and mixed 1+2.
    for (int mode = 0; mode < 3; ++mode) {
        NemoDedupBatch dd{};
        dd.count = 4;
        int hq_n = 0;
        for (int i = 0; i < 4; ++i) {
            dd.up[i] = soa + (i & 1) * 2 * matrix;
            dd.dn[i] = dd.up[i] + matrix;
            dd.tok0[i] = i % 2;
            dd.dst0[i] = hq_n;
            dd.hq0[i] = hq_n++;
            const bool two = (mode == 2) || (mode == 1 && (i % 2 == 0));
            if (two) {
                dd.tok1[i] = (i + 1) % 2;
                dd.dst1[i] = hq_n;
                dd.hq1[i] = hq_n++;
            } else {
                dd.tok1[i] = -1;
                dd.dst1[i] = -1;
                dd.hq1[i] = -1;
            }
        }
        check(cudaMemset(h_ref, 0xaa, size_t(hq_n) * hq_block_bytes));
        check(cudaMemset(ref, 0xff, size_t(hq_n) * lat * sizeof(float)));
        nemo_grouped_mxfp4_dedup(up_row, dn_row, lat, hid, dd, q, h_ref, ref, nullptr, true);
        auto exp_h = readback(h_ref, size_t(hq_n) * hq_block_bytes);
        auto exp_y = readback(ref, size_t(hq_n) * lat);
        check(cudaMemset(h, 0x55, size_t(hq_n) * hq_block_bytes));
        check(cudaMemset(y, 0xff, size_t(hq_n) * lat * sizeof(float)));
        nemo_grouped_mxfp4_dedup_fp4(up_row, dn_row, lat, hid, dd, q, h, y, nullptr, true);
        const char* lbl = mode == 0 ? "fp4 dedup all1 vs SOA" : mode == 1 ? "fp4 dedup mix vs SOA" : "fp4 dedup all2 vs SOA";
        compare_bitwise_u8(lbl, hq_n, exp_h, h);
        compare_bitwise_f32(lbl, hq_n, exp_y, y);
    }

    DeviceBuffer tc, ids, dst, tiles;
    auto* tx = buffer<uint8_t>(tc, rows * lat / 32 * 36);
    nemo_tc_pack_act(dx, tx, lat, rows, false, nullptr);
    for (int count : {13, 32}) {
        grouped(count, false, ref);
        NemoTcMoETile pair[] = {{soa, 0, count}, {soa + matrix, 0, count}};
        auto* t = buffer(tiles, 2, pair);
        auto* tok = buffer(ids, count, batch.tok);
        auto* dest = buffer(dst, count, batch.dst);
        check(cudaMemset(y, 0xff, count * lat * sizeof(float)));
        nemo_tc_moe_up_mxfp4(t, 1, tok, tx, rows, h, count, nullptr, true);
        nemo_tc_moe_down_mxfp4(t + 1, 1, dest, h, count, y, nullptr, true);
        compare("TC MoE vs AoS count", count, readback(ref, count * lat), y);
    }

    if (run_bench && nemo_mxfp4_fp4_available()) bench_fp4_vs_soa(lat, hid);

    // Verify safe guard and fallback on non-sm_120 device (e.g. RTX 3080 Ti GPU 1).
    if (ndev > 1) {
        cudaDeviceProp p1{};
        check(cudaGetDeviceProperties(&p1, 1));
        check(cudaSetDevice(1));
        const bool avail1 = nemo_mxfp4_fp4_available();
        std::printf("%s sm_%d%d (nemo_mxfp4_fp4_available=%d)\n",
                    p1.name, p1.major, p1.minor, int(avail1));
        if (!(p1.major == 12 && p1.minor == 0) && avail1) {
            std::fprintf(stderr, "FAIL: expected fp4 unavailable on sm_%d%d\n", p1.major, p1.minor);
            std::exit(1);
        }
        DeviceBuffer w1, q1, h1, hr1, y1, r1;
        auto* soa1 = buffer(w1, 2 * matrix, actual.data());
        auto* qq1 = buffer<uint8_t>(q1, 2 * (lat / 32) * 36);
        auto* hh1 = buffer<uint8_t>(h1, 2 * hq_block_bytes);
        auto* hhr1 = buffer<uint8_t>(hr1, 2 * hq_block_bytes);
        auto* yy1 = buffer<float>(y1, 2 * lat);
        auto* rr1 = buffer<float>(r1, 2 * lat);
        DeviceBuffer x1;
        auto* dx1 = buffer(x1, 2 * lat, x.data());
        quantize_q8_1_rows(dx1, 2, lat, qq1, nullptr);
        NemoExpertBatch b1{};
        b1.count = 2;
        for (int i = 0; i < 2; ++i) {
            b1.up[i] = soa1;
            b1.dn[i] = soa1 + matrix;
            b1.tok[i] = i;
            b1.dst[i] = i;
        }
        nemo_grouped_moe(type, type, up_row, dn_row, lat, hid, b1, qq1, hhr1, rr1, nullptr, true);
        nemo_grouped_mxfp4_fp4(up_row, dn_row, lat, hid, b1, qq1, hh1, yy1, nullptr, true);
        compare_bitwise_f32("fallback grouped on dev1", 2, readback(rr1, 2 * lat), yy1);
        NemoDedupBatch d1{};
        d1.count = 1;
        d1.up[0] = soa1;
        d1.dn[0] = soa1 + matrix;
        d1.tok0[0] = 0;
        d1.tok1[0] = 1;
        d1.dst0[0] = 0;
        d1.dst1[0] = 1;
        d1.hq0[0] = 0;
        d1.hq1[0] = 1;
        nemo_grouped_mxfp4_dedup(up_row, dn_row, lat, hid, d1, qq1, hhr1, rr1, nullptr, true);
        nemo_grouped_mxfp4_dedup_fp4(up_row, dn_row, lat, hid, d1, qq1, hh1, yy1, nullptr, true);
        compare_bitwise_f32("fallback dedup on dev1", 2, readback(rr1, 2 * lat), yy1);
        check(cudaSetDevice(0));
    }
}
