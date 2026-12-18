// src/nemochonk/nemo_serve.cpp - Lamina --serve protocol and CLI generate mode for NemoChonk Nano.
#include "lamina/nemochonk/engine.hpp"
#include "nemo_engine.hpp"

#include "lamina/core/gpu_select.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace lamina::nemochonk {

// A checkpoint holds the recurrent layers and the last target hidden row.
// Prompt ends also have valid logits, so an exact retry can skip prefill.
// SequenceCache keeps the KV on device while this conversation is live and
// copies it to RAM only when a different conversation needs the device.
class NemoCache final : public lamina::core::SequenceCache {
public:
    NemoCache(NemoEngine& e, const lamina::core::CacheOptions& options)
        : SequenceCache(options, sizeof(Recurrent) + (kWidth + kVocab) * sizeof(float)), e_(e),
          row_bytes_(e.fp8_kv ? kFp8RowBytes : (2 * 256 + 128) * sizeof(uint16_t)), every_(options.every) {
        whole_prompt = true;
        keep_ends = true;
        open(options);
    }

    void record(const std::vector<int32_t>& ids, size_t start, size_t stop, size_t boundary) {
        if (!enabled()) return;
        set(start, ids.data() + start, stop - start);
        const bool end = stop == ids.size();
        if (stop == boundary || start / every_ != stop / every_ || (end && stop >= 512))
            checkpoint(stop, nullptr, end);
    }

    void report() {
        if (!enabled()) return;
        shed();
        lamina::program::serve_print("%s\n", cache_line().c_str());
    }

private:
    NemoEngine& e_;
    size_t row_bytes_, every_;

    void transfer(void* device, uint8_t* host, size_t bytes, bool save) {
        if (!bytes) return;
        const auto err = save ? cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, e_.stream_)
                              : cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, e_.stream_);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("NemoChonk prompt cache: ") + cudaGetErrorString(err));
    }

    void state_copy(uint8_t* host, bool save) {
        transfer(e_.state_, host, sizeof(Recurrent), save);
        host += sizeof(Recurrent);
        if (e_.use_mtp) transfer(e_.d_mtp_h_, host, kWidth * sizeof(float), save);
        // Only a checkpoint marked 'end' can answer without recomputing logits.
        transfer(e_.d_logits_, host + kWidth * sizeof(float), kVocab * sizeof(float), save);
        e_.sync_stream();
    }
    bool state_save(int64_t, void* host, bool filled) override {
        if (!filled) state_copy(static_cast<uint8_t*>(host), true);
        return true;
    }
    bool state_load(int64_t pos, const void* host) override {
        state_copy(static_cast<uint8_t*>(const_cast<void*>(host)), false);
        e_.pos = pos;
        return true;
    }
    void state_zero() override { e_.reset(); }

    uint64_t kv_bytes(int64_t cells) const override {
        return row_bytes_ * (kKvLayers * cells + (e_.use_mtp && cells ? cells - 1 : 0));
    }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool save) override {
        // The layer stride is the length of the parked conversation, even
        // when only part of it is coming back. MTP row t needs token t+1,
        // so leave out the final pair and rebuild it on the next extension.
        for (auto* layer : e_.kv_) {
            transfer(layer, host, cells * row_bytes_, save);
            host += held * row_bytes_;
        }
        if (e_.use_mtp && cells > 1) transfer(e_.mtp_kv_, host, (cells - 1) * row_bytes_, save);
        e_.sync_stream();
        return true;
    }
};

namespace {

using Clock = std::chrono::steady_clock;
namespace proto = lamina::program::proto;
using lamina::program::serve_print;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Args {
    std::string model;
    std::string tokens;
    std::string force;
    std::string dump_full;
    std::string profile;
    int64_t max_ctx = 262144;
    int n_gen = 128;
    int threads = 0;
    int drafts = 3;
    double expert_vram = -1.0;
    lamina::core::CacheOptions cache;
    bool serve = false;
    bool use_mtp = true;
    bool use_graphs = true;
    bool fp8_kv = false;
    std::vector<int> tier_devs;
};

int parse_args(int argc, char** argv, Args& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "lamina nemochonk: %s needs a value\n", a.c_str());
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--native" || a == "--model") {
            const char* v = next();
            if (!v) return 2;
            o.model = v;
        } else if (a == "--max-context" || a == "--ctx") {
            const char* v = next();
            if (!v) return 2;
            o.max_ctx = std::atoll(v);
        } else if (a == "--tokens") {
            const char* v = next();
            if (!v) return 2;
            o.tokens = v;
        } else if (a == "--tokens-file") {
            const char* v = next();
            if (!v) return 2;
            if (const std::string e = lamina::program::read_tokens_file(v, o.tokens); !e.empty()) {
                std::fprintf(stderr, "lamina nemochonk: %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--n") {
            const char* v = next();
            if (!v) return 2;
            o.n_gen = std::atoi(v);
        } else if (a == "--force") {
            const char* v = next();
            if (!v) return 2;
            o.force = v;
        } else if (a == "--dump-full-logits") {
            const char* v = next();
            if (!v) return 2;
            o.dump_full = v;
        } else if (a == "--cpu-threads" || a == "--pool-workers") {
            const char* v = next();
            if (!v) return 2;
            o.threads = std::atoi(v);
        } else if (a == "--serve") {
            o.serve = true;
        } else if (a == "--expert-vram") {
            const char* v = next();
            if (!v) return 2;
            o.expert_vram = std::atof(v);
        } else if (a == "--expert-profile") {
            const char* v = next();
            if (!v) return 2;
            o.profile = v;
        } else if (a == "--no-mtp") {
            o.use_mtp = false;
        } else if (a == "--drafts-per-step") {
            const char* v = next();
            if (!v) return 2;
            o.drafts = std::max(0, std::min(kMaxVerify - 1, std::atoi(v)));
            if (o.drafts == 0) o.use_mtp = false;
        } else if (a == "--kv") {
            const char* v = next();
            if (!v) return 2;
            std::string kv = v;
            o.fp8_kv = (kv == "fp8" || kv == "q8_0");
        } else if (a == "--tier-gpus") {
            const char* v = next();
            if (!v) return 2;
            for (const int32_t d : lamina::program::parse_ids(v)) o.tier_devs.push_back(int(d));
        } else if (a == "--no-graph") {
            o.use_graphs = false;
        } else if (o.cache.parse(a, [&] {
                       const char* value = next();
                       return std::string(value ? value : "");
                   }, false)) {
            if (i >= argc) return 2;
        } else if (a == "--file-cache" || a == "--no-file-cache" ||
                   a == "--arena-place" || a == "--no-arena-place" || a == "--kv-grow" ||
                   a == "--no-kv-grow" || a == "--vision" || a == "--ssd-keepalive" ||
                   a == "--no-ssd-keepalive" || a == "--tier-doorbell") {
            // Accepted for compatibility with lamina server defaults
        } else if (a == "--prefill" || a == "--prefill-min" || a == "--prefill-pass" ||
                   a == "--arena-pin" || a == "--park-mib" || a == "--prompt-cache-disk" ||
                   a == "--prompt-cache-disk-gib" || a == "--expert-profile-save" ||
                   a == "--expert-profile-save-every" || a == "--spec-min-p" ||
                   a == "--spec-lookup" || a == "--warm-ms" || a == "--prefill-lend" ||
                   a == "--adapt-every" || a == "--drafter" || a == "--mtp" || a == "--emb") {
            if (!next()) return 2;
        } else {
            // Ignore unknown flags softly when invoked from lamina serve
            if (i + 1 < argc && argv[i + 1][0] != '-') ++i;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina nemochonk: --native MODEL is required\n");
        return 2;
    }
    return 0;
}

void prefill_prompt(NemoEngine& E, const std::vector<int32_t>& ids, size_t reuse,
                    const std::function<bool()>& stopped, const std::function<void(size_t)>& on_pp,
                    NemoCache* cache = nullptr) {
    const size_t total = ids.size();
    // End a chunk at the same 64-row checkpoint as small prompts. The
    // checkpoint must leave 128..191 tokens even with wider prompt buffers.
    const size_t boundary = on_pp && total >= 512 ? (total - 128) / 64 * 64 : 0;
    // A restored state does not depend on the former continuation. Replace
    // its last draft KV row with the pair from the new continuation.
    if (reuse && reuse < total && E.use_mtp)
        E.mtp_prefill_cache(ids.data() + reuse, E.d_mtp_h(), int(reuse - 1), 1);
    size_t i = reuse;
    while (i < total) {
        if (stopped && stopped()) return;
        const size_t end = i < boundary ? boundary : total;
        const int cur = int(std::min<size_t>(kPromptChunk, end - i));
        const bool last_chunk = (i + cur == total);
        const int64_t chunk_start = E.pos;
        E.forward(ids.data() + i, cur, last_chunk ? 1 : 0, false);

        if (E.use_mtp) {
            // Include the next chunk's first token to form the final pair.
            const int pairs = cur - int(last_chunk);
            if (pairs) E.mtp_prefill_cache(ids.data() + i + 1, E.last_hidden_dev(0), int(chunk_start), pairs);
            E.remember_prompt_hidden(cur - 1);
        }
        if (cache) cache->record(ids, i, i + cur, boundary);
        E.sync_stream();
        i += cur;
        if (on_pp) on_pp(i - reuse);
    }
}

void run_serve_loop(NemoEngine& E, const lamina::core::CacheOptions& options) {
    NemoCache cache(E, options);
    lamina::program::ServeInput input(!lamina::program::serve_io().in_process);
    serve_print("READY %d stop eos=%d\n", E.max_ctx, E.m->hp.eos_id);
    std::string line;
    uint64_t draw_counter = 0;

    while (input.next(line)) {
        if (line == proto::kQuit) {
            input.quit();
            break;
        }
        if (line.rfind("GEN ", 0) != 0) {
            serve_print("ERR expected GEN <max_new> [key=value ...] <ids>\n");
            continue;
        }
        lamina::program::GenRequest rq;
        std::string bad = lamina::program::parse_gen(line.c_str() + 4, false, rq);
        if (bad.empty()) bad = lamina::program::gen_fits(rq, E.m->hp.n_vocab, E.max_ctx - kMaxVerify);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            continue;
        }
        input.start_request();

        const auto& ids = rq.ids;
        const int64_t hits0 = E.hits_gpu0 + E.hits_gpu1;
        const int64_t lookups0 = E.lookups;

        const auto t_pp0 = Clock::now();
        const size_t reuse = cache.begin(std::vector<int64_t>(ids.begin(), ids.end()), {});
        if (reuse > 0) serve_print("RESUME %zu\n", reuse);

        prefill_prompt(
            E, ids, reuse, [&] { return input.stop.load(); },
            [&](size_t done) { serve_print("PP %zu %zu\n", done, ids.size() - reuse); }, &cache);
        const double prompt_ms = ms_since(t_pp0);

        if (input.stop.load()) {
            cache.report();
            lamina::program::print_done({0, ids.size(), prompt_ms, 0.0, proto::kFinishCancel, 0, 0, reuse,
                                         (E.hits_gpu0 + E.hits_gpu1) - hits0, E.lookups - lookups0,
                                         (long long) (E.pos - int64_t(reuse)), 0});
            continue;
        }

        lamina::kernels::SamplerParams sp = lamina::program::sampler_params(rq.smp);
        sp.counter = draw_counter;

        std::vector<int32_t> hist = ids;
        const auto t_dec0 = Clock::now();
        long long produced = 0, kept_total = 0, offered_total = 0;
        const char* finish = proto::kFinishLength;

        auto emit = [&](int32_t tok) -> bool {
            // The HTTP service identifies a natural stop from the EOS token,
            // just as it does for the other native engines.
            serve_print("T %d\n", tok);
            hist.push_back(tok);
            ++produced;
            if (tok == E.m->hp.eos_id) {
                finish = proto::kFinishStop;
                return false;
            }
            if (produced >= rq.max_new) return false;
            if (E.pos >= E.max_ctx - kMaxVerify) {
                finish = proto::kFinishLength;
                return false;
            }
            if (input.stop.load()) {
                finish = proto::kFinishStop;
                return false;
            }
            return true;
        };

        int32_t nx = E.sample(sp, 0, hist);
        ++sp.counter;
        while (produced < rq.max_new) {
            if (!emit(nx)) break;
            if (E.use_mtp && E.drafts > 0 && E.pos + 1 + E.drafts < E.max_ctx) {
                const int nd = int(std::min<long long>(E.drafts, rq.max_new - produced));
                std::vector<int32_t> prop;
                prop.reserve(nd);
                int32_t cur_tok = nx;
                const float* cur_h = E.d_mtp_h();
                for (int d = 0; d < nd; ++d) {
                    float margin = 0.0f;
                    const bool want_margin = (d == 0 && nd >= 2 && E.mtp_gate_ > 0.0f);
                    cur_tok = E.mtp_draft_one(cur_tok, cur_h, int(E.pos) - 1 + d, E.d_mtp_h_tmp(),
                                              want_margin ? &margin : nullptr);
                    cur_h = E.d_mtp_h_tmp();
                    prop.push_back(cur_tok);
                    if (want_margin && margin < E.mtp_gate_) break;
                }
                offered_total += int(prop.size());
                std::vector<int32_t> out_toks;
                const int acc = E.verify_drafts(nx, prop, sp, hist, out_toks);
                kept_total += acc;
                sp.counter += uint64_t(out_toks.size());
                cache.append(0, nx);
                for (int k = 0; k < acc; ++k) cache.append(0, prop[k]);
                bool cont = true;
                for (size_t k = 0; k + 1 < out_toks.size(); ++k) {
                    if (!emit(out_toks[k])) {
                        cont = false;
                        break;
                    }
                }
                if (!cont) break;
                nx = out_toks.back();
            } else {
                E.forward(&nx, 1, 1, false);
                cache.append(0, nx);
                nx = E.sample(sp, 0, hist);
                ++sp.counter;
            }
        }
        draw_counter = sp.counter;
        const double decode_ms = ms_since(t_dec0);
        cache.report();
        lamina::program::print_done({produced, ids.size(), prompt_ms, decode_ms, finish, kept_total, offered_total,
                                     reuse, (E.hits_gpu0 + E.hits_gpu1) - hits0, E.lookups - lookups0,
                                     (long long) (ids.size() - reuse), 0});
    }
}

}   // namespace

int check_args(int argc, char** argv) {
    Args o;
    return parse_args(argc, argv, o);
}

int run(int argc, char** argv) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;

    int gpu0 = 0;
    cudaGetDevice(&gpu0);
    int gpu1 = o.tier_devs.empty() ? -1 : o.tier_devs[0];

    auto model = std::make_unique<NemoModel>();
    std::string err;
    if (!load_model(o.model, *model, gpu0, gpu1, double(o.max_ctx), o.fp8_kv, o.use_mtp,
                    o.expert_vram, o.profile, err)) {
        std::fprintf(stderr, "lamina nemochonk: %s\n", err.c_str());
        return 1;
    }

    NemoEngine E;
    E.use_graphs = o.use_graphs;
    E.init(std::move(model), int(o.max_ctx), o.fp8_kv, o.use_mtp, o.drafts, o.threads);

    if (o.serve) {
        run_serve_loop(E, o.cache);
        return 0;
    }

    // Standalone CLI generate mode
    std::vector<int32_t> prompt, forced;
    int n_gen = o.n_gen;
    if (const std::string e = lamina::program::gen_inputs(o.tokens, o.force, E.m->hp.n_vocab, E.max_ctx - kMaxVerify,
                                                          prompt, forced, n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina nemochonk: %s\n", e.c_str());
        return 2;
    }

    const auto t0 = Clock::now();
    prefill_prompt(E, prompt, 0, nullptr, nullptr);
    const double pp_ms = ms_since(t0);

    lamina::kernels::SamplerParams greedy{};
    greedy.greedy = true;
    greedy.temperature = 0.f;

    std::vector<int32_t> hist = prompt;
    const auto d0 = Clock::now();
    int32_t nx = E.sample(greedy, 0, hist);
    int produced = 0, kept_total = 0, offered_total = 0;
    std::vector<int32_t> generated;
    while (produced < n_gen) {
        if (nx == E.m->hp.eos_id) break;
        generated.push_back(nx);
        hist.push_back(nx);
        ++produced;
        if (produced >= n_gen) break;
        if (E.use_mtp && E.drafts > 0 && E.pos + 1 + E.drafts < E.max_ctx) {
            const int nd = std::min(E.drafts, n_gen - produced);
            std::vector<int32_t> prop;
            int32_t cur_tok = nx;
            const float* cur_h = E.d_mtp_h();
            for (int d = 0; d < nd; ++d) {
                cur_tok = E.mtp_draft_one(cur_tok, cur_h, int(E.pos) - 1 + d, E.d_mtp_h_tmp());
                cur_h = E.d_mtp_h_tmp();
                prop.push_back(cur_tok);
            }
            offered_total += nd;
            std::vector<int32_t> out_toks;
            const int acc = E.verify_drafts(nx, prop, greedy, hist, out_toks);
            kept_total += acc;
            for (size_t k = 0; k + 1 < out_toks.size() && produced < n_gen; ++k) {
                if (out_toks[k] == E.m->hp.eos_id) {
                    produced = n_gen;
                    break;
                }
                generated.push_back(out_toks[k]);
                hist.push_back(out_toks[k]);
                ++produced;
            }
            nx = out_toks.back();
        } else {
            E.forward(&nx, 1, 1, false);
            nx = E.sample(greedy, 0, hist);
        }
    }
    const double dec_ms = ms_since(d0);
    std::printf("tokens:");
    for (int32_t t : generated) std::printf(" %d", t);
    std::printf("\n");
    const double gpu_hit = E.lookups > 0 ? 100.0 * double(E.hits_gpu0 + E.hits_gpu1) / double(E.lookups) : 0.0;
    const double g0_hit = E.lookups > 0 ? 100.0 * double(E.hits_gpu0) / double(E.lookups) : 0.0;
    const double g1_hit = E.lookups > 0 ? 100.0 * double(E.hits_gpu1) / double(E.lookups) : 0.0;
    std::fprintf(stderr,
                 "lamina nemochonk: pp=%zu (%.1f ms, %.1f t/s)  tg=%d (%.1f ms, %.1f t/s)  "
                 "mtp=%d/%d  hit=%.1f%% (gpu0=%.1f%% gpu1=%.1f%% cpu=%.1f%%)\n",
                 prompt.size(), pp_ms, prompt.size() * 1000.0 / std::max(pp_ms, 0.1),
                 produced, dec_ms, produced * 1000.0 / std::max(dec_ms, 0.1),
                 kept_total, offered_total, gpu_hit, g0_hit, g1_hit, 100.0 - gpu_hit);
    return 0;
}

}   // namespace lamina::nemochonk
