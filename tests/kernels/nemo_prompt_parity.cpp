// Exercise both prompt projections without a model file. The reference uses
// one token per MMVQ call so it never enters the multi-column implementation.
#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/iq_avx2.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include "nemo_engine.hpp"
#include "ggml-cpu.h"
#include <stdexcept>

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace lamina::kernels;
using lamina::GgmlType;

void check(cudaError_t result) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
}

// All verify window sizes must preserve the single-column SOA accumulation order.
void compare_q80_verify(int k, int cols, bool relu, cudaStream_t stream) {
    constexpr int n = 512;
    const size_t bytes = size_t(k / 32) * n * lamina::kQ8_0Bytes;
    std::mt19937 rng(47);
    std::vector<uint8_t> w(bytes);
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < bytes; i += lamina::kQ8_0Bytes) w[i + 1] = 0x14;
    std::vector<float> x(cols * k), ref(cols * n), got(cols * n);
    for (float& v : x) v = float(int(rng() % 2000) - 1000) / 300.f;
    lamina::core::DeviceBuffer raw, soa, dx, q, pair, y;
    const size_t qbytes = size_t(k / 32) * cols * 36;
    if (!raw.alloc(bytes) || !soa.alloc(bytes) || !dx.alloc(x.size() * 4) ||
        !q.alloc(qbytes) || !pair.alloc(qbytes) || !y.alloc(got.size() * 4)) std::exit(1);
    check(cudaMemcpyAsync(raw.get(), w.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx.get(), x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));
    nemo_repack_iq_soa(GgmlType::Q8_0, raw.get(), soa.get(), k, n, stream);
    if (relu) nemo_clamped_relu2_q8_1(dx.as<float>(), cols * k, q.get(), stream);
    else native_quantize_q8_1(dx.as<float>(), q.get(), k, cols, stream);
    for (int c = 0; c < cols; ++c)
        nemo_iq_mmvq_soa(GgmlType::Q8_0, soa.get(), q.as<uint8_t>() + c * (qbytes / cols),
                         y.as<float>() + c * n, k, n, 1, stream);
    check(cudaMemcpyAsync(ref.data(), y.get(), ref.size() * 4, cudaMemcpyDeviceToHost, stream));
    check(cudaMemsetAsync(y.get(), 0xff, got.size() * sizeof(float), stream));
    if (cols == 2) {
        nemo_pack_pair(dx.as<float>(), pair.get(), k, nullptr, relu, stream);
        nemo_pair_dense(GgmlType::Q8_0, soa.get(), pair.get(), y.as<float>(), k, n, stream, true);
    } else {
        nemo_iq_mmvq_soa(GgmlType::Q8_0, soa.get(), q.get(), y.as<float>(), k, n, cols, stream);
    }
    check(cudaMemcpyAsync(got.data(), y.get(), got.size() * 4, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (std::memcmp(ref.data(), got.data(), ref.size() * 4)) {
        std::fprintf(stderr, "Q8_0 cols=%d mismatch at K=%d, relu=%d\n", cols, k, int(relu));
        std::exit(1);
    }
    std::printf("Q8_0 cols=%d K=%d relu=%d matches SOA MMVQ bitwise\n", cols, k, int(relu));
}

// Grouped non-SOA Q8_0 beta+decay TC wrapper must bitwise match two nemo_tc_dense calls.
void compare_q80_grouped_beta_decay(cudaStream_t stream) {
    constexpr int k = 3072, m0 = 72, m1 = 24, max_n = 1024;
    const size_t w0_bytes = size_t(k / 32) * m0 * lamina::kQ8_0Bytes;
    const size_t w1_bytes = size_t(k / 32) * m1 * lamina::kQ8_0Bytes;
    const size_t act_bytes = size_t(k / 32) * max_n * 36;
    std::mt19937 rng(701);
    auto make_q80 = [&](size_t bytes) {
        std::vector<uint8_t> w(bytes);
        for (auto& b : w) b = uint8_t(rng());
        for (size_t i = 0; i < bytes; i += lamina::kQ8_0Bytes)
            w[i + 1] = uint8_t((rng() & 1 ? 0x80 : 0x00) | (0x10 + rng() % 0x18));
        return w;
    };
    const auto w0 = make_q80(w0_bytes);
    const auto w1 = make_q80(w1_bytes);
    std::vector<float> x(size_t(max_n) * k);
    for (float& v : x) v = float(int(rng() % 2000) - 1000) / 300.f;
    lamina::core::DeviceBuffer dw0, dw1, dx, packed, ref0, ref1, got0, got1;
    if (!dw0.alloc(w0_bytes) || !dw1.alloc(w1_bytes) || !dx.alloc(x.size() * 4) ||
        !packed.alloc(act_bytes) || !ref0.alloc(size_t(max_n) * m0 * 4) ||
        !ref1.alloc(size_t(max_n) * m1 * 4) || !got0.alloc(size_t(max_n) * m0 * 4) ||
        !got1.alloc(size_t(max_n) * m1 * 4)) std::exit(1);
    check(cudaMemcpyAsync(dw0.get(), w0.data(), w0_bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dw1.get(), w1.data(), w1_bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx.get(), x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));
    for (int n : {128, 160, 512, 1024}) {
        const size_t n0 = size_t(n) * m0, n1 = size_t(n) * m1;
        nemo_tc_pack_act(dx.as<float>(), packed.get(), k, n, false, stream);
        nemo_tc_dense(GgmlType::Q8_0, dw0.get(), packed.get(), ref0.as<float>(), k, m0, n, stream, false);
        nemo_tc_dense(GgmlType::Q8_0, dw1.get(), packed.get(), ref1.as<float>(), k, m1, n, stream, false);
        check(cudaMemsetAsync(got0.get(), 0xff, n0 * 4, stream));
        check(cudaMemsetAsync(got1.get(), 0xff, n1 * 4, stream));
        lamina::nemochonk::q80_grouped_beta_decay_tc(dw0.get(), dw1.get(), packed.get(),
                                                     got0.as<float>(), got1.as<float>(),
                                                     k, m0, m1, n, stream);
        std::vector<float> r0(n0), r1(n1), g0(n0), g1(n1);
        check(cudaMemcpyAsync(r0.data(), ref0.get(), n0 * 4, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(r1.data(), ref1.get(), n1 * 4, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(g0.data(), got0.get(), n0 * 4, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(g1.data(), got1.get(), n1 * 4, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < n0; ++i) {
            if (!std::isfinite(g0[i]) || std::memcmp(&g0[i], &r0[i], sizeof(float))) {
                std::fprintf(stderr, "q80_grouped_beta_decay_tc beta mismatch n=%d i=%zu expected %a got %a\n",
                             n, i, r0[i], g0[i]);
                std::exit(1);
            }
        }
        for (size_t i = 0; i < n1; ++i) {
            if (!std::isfinite(g1[i]) || std::memcmp(&g1[i], &r1[i], sizeof(float))) {
                std::fprintf(stderr, "q80_grouped_beta_decay_tc decay mismatch n=%d i=%zu expected %a got %a\n",
                             n, i, r1[i], g1[i]);
                std::exit(1);
            }
        }
    }
}

void compare(int type, int k, int n, int cols, bool expert, cudaStream_t stream, int tile_rows = 0) {
    const int rows = tile_rows ? tile_rows : kNemoMaxGrouped;
    const bool q80 = type == GgmlType::Q8_0;
    const size_t block = q80 ? lamina::kQ8_0Bytes : iq_row_bytes(type, 256);
    const size_t matrix = block * (k / (q80 ? 32 : 256)) * n;
    std::mt19937 rng(42);
    std::vector<uint8_t> weights(matrix * (expert ? 2 : 1));
    for (auto& b : weights) b = uint8_t(rng());
    // Give all superblocks small finite FP16 scales.
    for (size_t i = 0; i < weights.size(); i += block) weights[i + 1] = 0x14;
    std::vector<float> x(rows * k);
    for (auto& f : x) f = float(int(rng() % 2000) - 1000) / 300.f;

    lamina::core::DeviceBuffer dw, dx, q, ref, out;
    if (!dw.alloc(weights.size()) || !dx.alloc(x.size() * 4) || !q.alloc(rows * k / 32 * 36) ||
        !ref.alloc(rows * n * 4) || !out.alloc(rows * n * 4)) std::exit(1);
    check(cudaMemcpyAsync(dw.get(), weights.data(), weights.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx.get(), x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));
    native_quantize_q8_1(dx.as<float>(), q.get(), k * rows, 1, stream);
    NemoPromptBatch tiles{};
    tiles.count = tile_rows;
    NemoExpertBatch batch{};
    batch.count = rows;
    const bool up = k == 768;
    if (tile_rows && !up)
        lamina::nemochonk::prompt_relu2_q8(dx.as<float>(), q.as<uint8_t>(), rows, stream);
    for (int i = 0; i < rows; ++i) {
        const int src = expert && up ? (i * 7 + 3) % rows : i;
        const int dst = expert && !up ? rows - i - 1 : i;
        const uint8_t* w = dw.as<uint8_t>() + (expert && (i / cols) % 2 ? matrix : 0);
        if (tile_rows) {
            tiles.up[i / 8] = tiles.dn[i / 8] = w;
            tiles.tok[i] = src;
            tiles.dst[i] = dst;
        } else {
            batch.up[i] = batch.dn[i] = w;
            batch.tok[i] = src;
            batch.dst[i] = dst;
        }
        native_mmvq(type, w, q.as<uint8_t>() + src * k / 32 * 36, ref.as<float>() + dst * n, k, n, 1, stream);
    }
    lamina::core::DeviceBuffer packed;
    if (tile_rows) {
        if (!packed.alloc(rows * k / 32 * 36)) std::exit(1);
        if (up) nemo_gather_latent(tiles, q.get(), packed.get(), stream);
        else lamina::nemochonk::prompt_relu2_tiles(dx.as<float>(), packed.as<uint8_t>(), rows, stream);
        nemo_prompt_tiles(tiles, up, packed.get(), out.as<float>(), stream);
    } else if (expert) {
        nemo_prompt_iq3_xxs(batch, cols, up, q.get(), out.as<float>(), stream);
    } else {
        nemo_pack_prompt(dx.as<float>(), q.get(), k, rows, stream);
        if (q80) nemo_q80_prompt(dw.get(), q.get(), out.as<float>(), k, n, rows, stream);
        else nemo_dense_prompt(type, dw.get(), q.get(), out.as<float>(), k, n, rows, stream);
    }
    check(cudaStreamSynchronize(stream));
    std::vector<float> expected(rows * n), actual(rows * n);
    check(cudaMemcpy(expected.data(), ref.get(), expected.size() * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(), out.get(), actual.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "type %d, K %d, cols %d, index %zu, expected %a, got %a\n",
                         type, k, cols, i, expected[i], actual[i]);
            std::exit(1);
        }
    }
}
// Force a short last weight slice and compare the entire output,
// including the FP32 addition order, with the previous prompt kernel.
void compare_mma(int type, int width, cudaStream_t stream) {
    constexpr int rows = 128, outputs = 80, slice = 32;
    const size_t scratch = width / 32 * 36;
    const size_t block = iq_row_bytes(type, 256);
    std::mt19937 rng(57);
    std::vector<uint8_t> weights(iq_row_bytes(type, width) * outputs);
    for (auto& v : weights) v = uint8_t(rng());
    for (size_t i = 0; i < weights.size(); i += block) weights[i + 1] = 0x10 + rng() % 12;
    std::vector<float> x(rows * width);
    for (size_t i = width; i < x.size(); ++i) x[i] = float(int(rng() % 2000) - 1000) / 300.f;
    lamina::core::DeviceBuffer dw, dx, xs, ws, ref, out;
    const size_t bytes = rows * outputs * sizeof(float);
    if (!dw.alloc(weights.size()) || !dx.alloc(x.size() * sizeof(float)) || !xs.alloc(rows * scratch) ||
        !ws.alloc(slice * scratch) || !ref.alloc(bytes) || !out.alloc(bytes)) std::exit(1);
    check(cudaMemcpyAsync(dw.get(), weights.data(), weights.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    nemo_pack_prompt(dx.as<float>(), xs.get(), width, rows, stream);
    nemo_dense_prompt(type, dw.get(), xs.get(), ref.as<float>(), width, outputs, rows, stream);
    nemo_mma_prompt(type, dw.get(), dx.as<float>(), out.as<float>(), width, outputs, rows,
                    ws.get(), slice * scratch, xs.get(), rows * scratch, stream);
    std::vector<float> expected(rows * outputs), actual(rows * outputs);
    check(cudaMemcpyAsync(expected.data(), ref.get(), bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "Integer MMA mismatch for type %d, K %d, index %zu, expected %a, got %a\n",
                         type, width, i, expected[i], actual[i]);
            std::exit(1);
        }
    }
}

// Exercise short phases, including fewer jobs than threads. Publish ordinary
// output from each task and check it as soon as the caller regains control.
void compare_drain() {
    using namespace lamina::nemochonk;
    for (int threads : {1, 4, 8}) {
        CpuPool pool(threads);
        std::atomic<int> seen[97]{};
        int result[97]{};
        for (int step = 1; step <= 1500; ++step) {
            const int n = (step * 31) % 98;
            pool.parallel_for(n, [&](int task, int tid) {
                if (task < 0 || task >= n || tid < 0 || tid >= threads || seen[task].fetch_add(1)) std::exit(1);
                if ((task + step) % 19 == 0) std::this_thread::yield();
                result[task] = step * 100 + task;
            });
            for (int i = 0; i < n; ++i) {
                if (seen[i].exchange(0) != 1 || result[i] != step * 100 + i) std::exit(1);
            }
        }
    }
}

// CPU workers can read the pinned latent rows while their caller queues
// CUDA work. No worker may outlive the references passed to parallel_for.
void compare_pool() {
    using namespace lamina::nemochonk;
    for (int threads : {1, 4}) {
        CpuPool pool(threads);
        const auto caller = std::this_thread::get_id();
        int launches = 0;
        for (int n : {0, 1, 3, 8, 64}) {
            std::atomic<int> finished{0};
            auto task = [&](int, int) { ++finished; };
            const int before = launches;
            pool.parallel_for(n, task, [&] {
                if (std::this_thread::get_id() != caller) std::exit(1);
                ++launches;
            });
            if (launches != before + 1 || finished != n) std::exit(1);
        }
        if (threads == 1) continue;
        std::atomic<int> finished{0};
        try {
            pool.parallel_for(64, [&](int, int) { ++finished; }, [] { throw std::runtime_error("launch failed"); });
            std::exit(1);
        } catch (const std::runtime_error&) {
            if (finished != 64) std::exit(1);
        }
        pool.parallel_for(5, [&](int, int) { ++finished; });
        if (finished != 69) std::exit(1);
    }
}

// Four queries stay on the warp indexer and single-block selector. Compare
// those results with the tiled prompt path and the parallel decode selector.
void compare_attention(cudaStream_t stream, bool fp8) {
    using namespace lamina::nemochonk;
    constexpr int cap = 262144, batch = 32;
    constexpr size_t bytes = batch * 4096 * sizeof(float);
    lamina::core::DeviceBuffer cache, scratch, work, pos, input, out, zero;
    std::vector<int> positions(cap);
    for (int i = 0; i < cap; ++i) positions[i] = i;
    std::mt19937 rng(573);
    std::vector<float> data(4096 * 512);
    for (auto& f : data) f = float(int(rng() % 20000) - 10000) / 5000.f;
    if (!cache.alloc(size_t(cap) * (fp8 ? kFp8RowBytes : 1280)) ||
        !scratch.alloc(attention_scratch_bytes(cap)) || !work.alloc(sizeof(Work)) ||
        !input.alloc(data.size() * sizeof(float)) || !pos.alloc(positions.size() * sizeof(int)) ||
        !out.alloc(bytes) || !zero.alloc(batch * 4 * sizeof(float))) std::exit(1);
    check(cudaMemcpyAsync(input.get(), data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(pos.get(), positions.data(), positions.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(zero.get(), 0, batch * 4 * sizeof(float), stream));
    auto x = input.as<float>();
    for (int i = 0; i < cap; i += 2048)
        attention_store(pos.as<int>() + i, x + i, x + 524288 + i, x + 1048576 + i, cache.as<uint16_t>(), 2048,
                        stream, fp8);
    std::vector<float> ref(batch * 4096), got(ref.size());
    for (int ctx : {2059, 32767, 32769, 65539, 149001, cap}) {
        const int bucket = ctx == 149001 ? cap : ctx;
        for (bool ties : {false, true}) {
            // Zero head weights force equal scores, including the top-k boundary.
            const float* weights = ties ? zero.as<float>() : x + 1500000;
            auto run = [&](int r, int count) {
                attention(pos.as<int>() + ctx - batch + r, cap, bucket, x + r * 4096, x + 256 * r,
                          x + 524288 + 256 * r, x + 1320000 + 512 * r, x + 1048576 + 128 * r,
                          weights + r * 4, cache.as<uint16_t>(), scratch.get(), out.as<float>() + 4096 * r,
                          stream, count, fp8, work.as<Work>());
            };
            for (int r = 0; r < batch; r += 4) run(r, 4);
            check(cudaMemcpyAsync(ref.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
            for (int n : {batch, 16, 1, 2, 3}) {
                const int first = batch - n;
                check(cudaMemsetAsync(out.get(), 0xff, bytes, stream));
                run(first, n);
                check(cudaMemcpyAsync(got.data(), out.get(), bytes, cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                // A full FP8 prompt tile uses FP16 tensor cores and online softmax.
                // Keep the tiled indexer bit-exact at 16 rows and whenever the
                // score workspace forces smaller tiles, including long contexts.
                const bool flash = fp8 && n == 32 &&
                                   sizeof(Work::partial) / sizeof(uint32_t) >= size_t(n) * (bucket + 2048);
                double error2 = 0, norm2 = 0;
                for (size_t i = first * 4096; i < got.size(); ++i) {
                    const double delta = double(got[i]) - ref[i];
                    error2 += delta * delta;
                    norm2 += double(ref[i]) * ref[i];
                    if (!std::isfinite(delta) ||
                        (flash ? std::abs(delta) > 2e-4 : std::memcmp(&got[i], &ref[i], sizeof(float)) != 0)) {
                        std::fprintf(stderr, "Attention fp8=%d ctx=%d ties=%d rows=%d i=%zu expected %a got %a\n",
                                     fp8, ctx, ties, n, i, ref[i], got[i]);
                        std::exit(1);
                    }
                }
                if (flash && error2 > 5e-5 * 5e-5 * norm2) {
                    std::fprintf(stderr, "FP8 prompt attention ctx=%d ties=%d relative L2=%g\n",
                                 ctx, ties, std::sqrt(error2 / norm2));
                    std::exit(1);
                }
            }
        }
    }
}

// Remote rows may be interspersed with local results in an arbitrary
// top-k order. The fused decode gather must not change the FMA order.
void compare_decode(cudaStream_t stream) {
    using namespace lamina::nemochonk;
    constexpr int slots = kMaxVerify * kTopK;
    constexpr size_t bytes = slots * kExpertLatent * sizeof(float);
    std::mt19937 gen(920);
    std::vector<float> ordered(slots * kExpertLatent), remote(ordered.size()), weights(slots);
    for (float& v : ordered) v = float(int(gen() % 10000) - 5000) / 1337.f;
    for (float& v : weights) v = float(gen() % 10000) / 10000.f;
    DecodeRows rows;
    int cursor = 0;
    for (int i = slots - 1; i >= 0; --i) {
        if (i % 3 == 0) continue;
        std::copy_n(ordered.data() + i * kExpertLatent, kExpertLatent, remote.data() + cursor * kExpertLatent);
        rows.remote[i] = ++cursor;
    }
    lamina::core::DeviceBuffer local, dremote, dw, ref, out;
    if (!local.alloc(bytes) || !dremote.alloc(bytes) || !dw.alloc(slots * sizeof(float)) ||
        !ref.alloc(bytes / kTopK) || !out.alloc(bytes / kTopK)) std::exit(1);
    check(cudaMemcpyAsync(local.get(), ordered.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dremote.get(), remote.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dw.get(), weights.data(), slots * sizeof(float), cudaMemcpyHostToDevice, stream));
    mix_partials(dw.as<float>(), local.as<float>(), ref.as<float>(), kMaxVerify, stream);
    for (int slot = 0; slot < slots; ++slot) {
        if (rows.remote[slot])
            check(cudaMemsetAsync(local.as<float>() + slot * kExpertLatent, 0, kExpertLatent * sizeof(float), stream));
    }
    mix_decode(dw.as<float>(), local.as<float>(), dremote.as<float>(), rows, out.as<float>(), kMaxVerify, stream);
    std::vector<float> expected(kMaxVerify * kExpertLatent), actual(expected.size());
    check(cudaMemcpyAsync(expected.data(), ref.get(), bytes / kTopK, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(actual.data(), out.get(), bytes / kTopK, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (std::memcmp(expected.data(), actual.data(), bytes / kTopK)) {
        std::fprintf(stderr, "Fused decode mismatch\n");
        std::exit(1);
    }
}

struct ScopedEnv {
    const char* name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* key) : name(key) {
        if (const char* v = std::getenv(key)) {
            had = true;
            prev = v;
        }
    }
    void set(const char* val) const {
#ifdef _WIN32
        _putenv_s(name, val ? val : "");
#else
        if (val) setenv(name, val, 1);
        else unsetenv(name);
#endif
    }
    ~ScopedEnv() { set(had ? prev.c_str() : nullptr); }
};

// A partial final stripe must see raw history from the preceding stripe.
// Compare the result and all recurrent state with short sequential calls,
// and verify LAMINA_NEMO_MIXER_FAST=1 matches 0 bitwise across prompt sizes.
void compare_history(cudaStream_t stream) {
    using namespace lamina::nemochonk;
    constexpr int count = 33;
    std::mt19937 rng(112);
    lamina::core::DeviceBuffer work, state, weights;
    constexpr int nw = 4 * 9216;
    if (!work.alloc(sizeof(Work)) || !state.alloc(sizeof(DeltaState)) || !weights.alloc(nw * 4))
        std::exit(1);
    auto* w = work.as<Work>();
    auto* d = state.as<DeltaState>();
    std::vector<float> values(nw);
    for (float& x : values) x = -float(1 + rng() % 100) / 100.f;
    check(cudaMemcpy(weights.get(), values.data(), nw * 4, cudaMemcpyHostToDevice));
    DeltaWeights params{};
    params.conv_q = params.conv_k = params.conv_v = weights.as<float>();
    params.ssm_a = params.dt_bias = params.o_norm = weights.as<float>();
    auto fill_buf = [&](float* dst, int n, int width, int off, int seed) {
        std::mt19937 gen(seed);
        gen.discard(size_t(off) * width);
        std::vector<float> x(size_t(n) * width);
        for (float& v : x) v = float(int(gen() % 2000) - 1000) / 2000.f;
        check(cudaMemcpyAsync(dst, x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    };
    auto fill_inputs = [&](int n, int off, int base_seed) {
        fill_buf(w->delta.q, n, 3072, off, base_seed + 1);
        fill_buf(w->delta.k, n, 9216, off, base_seed + 2);
        fill_buf(w->delta.v, n, 4608, off, base_seed + 3);
        fill_buf(w->delta.gate, n, 1536, off, base_seed + 4);
        fill_buf(w->delta.beta, n, 72, off, base_seed + 5);
        fill_buf(w->delta.decay, n, 24, off, base_seed + 6);
    };
    auto run = [&](int chunk) {
        std::vector<float> y(count * 1536 + sizeof(DeltaState) / 4);
        check(cudaMemsetAsync(d, 0, sizeof(DeltaState), stream));
        for (int off = 0; off < count; off += chunk) {
            const int n = std::min(chunk, count - off);
            fill_inputs(n, off, 0);
            delta_product(params, w, d, n, -10.f, 1.e-6f, stream, {});
            check(cudaMemcpyAsync(y.data() + off * 1536, w->delta.y, n * 1536 * 4,
                                  cudaMemcpyDeviceToHost, stream));
        }
        check(cudaMemcpyAsync(y.data() + count * 1536, d, sizeof(DeltaState), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return y;
    };
    const auto expected = run(16);
    const auto actual = run(count);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "Recurrent history mismatch at %zu\n", i);
            std::exit(1);
        }
    }
    ScopedEnv mixer_env("LAMINA_NEMO_MIXER_FAST");
    std::vector<float> init_state(sizeof(DeltaState) / sizeof(float));
    for (int n : {64, 65, 129, 191, 512, 1023, 1024}) {
        auto run_arm = [&](const char* flag) {
            mixer_env.set(flag);
            std::mt19937 sgen(1000 + n);
            for (float& v : init_state) v = float(int(sgen() % 2000) - 1000) / 4000.f;
            check(cudaMemcpyAsync(d, init_state.data(), sizeof(DeltaState), cudaMemcpyHostToDevice, stream));
            fill_inputs(n, 0, 100 + n);
            check(cudaMemsetAsync(w->delta.y, 0xff, size_t(n) * 1536 * 4, stream));
            delta_product(params, w, d, n, -10.f, 1.e-6f, stream, {});
            std::vector<float> out(size_t(n) * 1536 + sizeof(DeltaState) / 4);
            check(cudaMemcpyAsync(out.data(), w->delta.y, size_t(n) * 1536 * 4,
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(out.data() + size_t(n) * 1536, d, sizeof(DeltaState),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            return out;
        };
        const auto ref = run_arm("0");
        const auto got = run_arm("1");
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(got[i]) || std::memcmp(&got[i], &ref[i], sizeof(float))) {
                std::fprintf(stderr, "delta_product mixer_fast mismatch n=%d i=%zu expected %a got %a\n",
                             n, i, ref[i], got[i]);
                std::exit(1);
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
void compare_mxfp4_cpu(int k) {
    if (!cpu::cpu_avx2_ok() || cpu::cpu_avx512_ok()) return;
    ggml_cpu_init();
    constexpr int rows = 97;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, k);
    const size_t act = ggml_row_size(GGML_TYPE_Q8_0, k);
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    std::mt19937 rng(42);
    std::vector<uint8_t> w(rows * stride), q(4 * act);
    for (auto& byte : w) byte = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += 17) w[i] = uint8_t(110 + rng() % 20);
    std::vector<float> x(k);
    const void* inputs[4];
    float ref[4][rows]{}, got[4][rows]{};
    float* outputs[4];
    for (int t = 0; t < 4; ++t) {
        for (float& v : x) v = float(int(rng() % 2000) - 1000) / 300.f;
        quantize(x.data(), q.data() + t * act, k);
        inputs[t] = q.data() + t * act;
        outputs[t] = got[t];
        for (int r = 1; r < rows; ++r)
            dot(k, &ref[t][r], 0, w.data() + r * stride, 0, inputs[t], 0, 1);
    }
    for (int nt = 1; nt <= 4; ++nt) {
        std::memset(got, 0, sizeof(got));
        cpu::mxfp4_rows_avx2(w.data(), stride, k, inputs, nt, outputs, 1, rows);
        if (std::memcmp(got, ref, nt * sizeof(ref[0]))) {
            std::fprintf(stderr, "MXFP4 AVX2 mismatch for K=%d, tokens=%d\n", k, nt);
            std::exit(1);
        }
    }
    std::printf("MXFP4 AVX2 K=%d, 1-4 tokens match ggml bitwise\n", k);
}

// Check both projections and all tail lengths against the actual AVX2
// kernel. This is stricter than comparing greedy outputs after a move.
void compare_cold(int k, int n, cudaStream_t stream) {
    if (!cpu::cpu_avx2_ok()) return;
    constexpr int type = GgmlType::IQ3_XXS;
    constexpr int rows = 36;
    const size_t stride = iq_row_bytes(type, k), matrix = n * stride;
    const size_t act = k / 256 * lamina::kQ8KBytes;
    std::mt19937 rng(873);
    std::vector<uint8_t> w(2 * matrix), q(rows * act);
    for (auto& b : w) b = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += iq_row_bytes(type, 256)) w[i + 1] = 0x91 + rng() % 24;
    std::vector<float> x(k), ref(rows * n), out(rows * n);
    lamina::core::DeviceBuffer dw, dq, dy, dt;
    NemoColdTile tiles[8];
    if (!dw.alloc(w.size()) || !dq.alloc(q.size()) || !dy.alloc(out.size() * sizeof(float)) ||
        !dt.alloc(sizeof(tiles))) std::exit(1);
    int r = 0;
    for (int i = 0; i < 8; ++i) {
        const size_t offset = (i % 2) * matrix;
        tiles[i] = {dw.as<uint8_t>() + offset, r, i + 1};
        for (int j = 0; j <= i; ++j, ++r) {
            for (float& f : x) f = r == 0 ? 0.f : float(int(rng() % 2000) - 1000) / 300.f;
            cpu::q8k_quant_avx2(x.data(), q.data() + r * act, k);
            const void* a = q.data() + r * act;
            float* y = ref.data() + r * n;
            cpu::iq256_rows(type, w.data() + offset, stride, k, &a, 1, &y, 0, n);
        }
    }
    check(cudaMemcpyAsync(dw.get(), w.data(), w.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dq.get(), q.data(), q.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dt.get(), tiles, sizeof(tiles), cudaMemcpyHostToDevice, stream));
    nemo_cold_iq3_xxs(dt.as<NemoColdTile>(), 8, dq.get(), k == 768, dy.as<float>(), stream);
    check(cudaMemcpyAsync(out.data(), dy.get(), out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i]) || std::memcmp(&ref[i], &out[i], sizeof(float))) {
            std::fprintf(stderr, "Q8_K K %d index %zu expected %a got %a\n", k, i, ref[i], out[i]);
            std::exit(1);
        }
    }
}
#endif
}  // namespace

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int type : {GgmlType::IQ3_XXS, GgmlType::IQ2_S, GgmlType::IQ3_S})
        compare(type, 3072, 513, 8, false, stream);
    for (int cols : {2, 3, 4}) {
        for (int k : {768, 1536, 3072, 4608, 9216, 12288}) compare_q80_verify(k, cols, false, stream);
        for (int k : {4096, 12288}) compare_q80_verify(k, cols, true, stream);
    }
    compare_q80_grouped_beta_decay(stream);
    for (int k : {768, 3072}) compare(GgmlType::Q8_0, k, 513, 8, false, stream);
    for (int rows : {8, 72, kNemoPromptRows}) {
        compare(GgmlType::IQ3_XXS, 768, 4096, 8, true, stream, rows);
        compare(GgmlType::IQ3_XXS, 4096, 768, 8, true, stream, rows);
    }
    for (int cols : {1, 2, 4, 8}) {
        compare(GgmlType::IQ3_XXS, 768, 4096, cols, true, stream);
        compare(GgmlType::IQ3_XXS, 4096, 768, cols, true, stream);
    }
#if defined(__x86_64__) || defined(_M_X64)
    compare_mxfp4_cpu(768);
    compare_mxfp4_cpu(4096);
    compare_cold(768, 4096, stream);
    compare_cold(4096, 768, stream);
#endif
    for (int type : {GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S})
        for (int width : {1536, 3072, 4096, 12288}) compare_mma(type, width, stream);
    compare_drain();
    compare_pool();
    compare_decode(stream);
    compare_history(stream);
    compare_attention(stream, true);
    compare_attention(stream, false);
    check(cudaStreamDestroy(stream));
    std::puts("NemoChonk integer MMA, packed dense, q80_grouped_beta_decay_tc, delta_product mixer_fast, resident and staged expert projections, sparse attention passed");
}
