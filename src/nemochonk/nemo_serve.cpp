// src/nemochonk/nemo_serve.cpp - Lamina --serve protocol and CLI generate mode for NemoChonk Nano.
#include "lamina/nemochonk/engine.hpp"
#include "nemo_engine.hpp"

#include "lamina/core/gpu_select.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "lamina/spec/suffix_drafter.hpp"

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

    size_t every() const { return every_; }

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
    std::string spec_corpus;
    int64_t max_ctx = 262144;
    int n_gen = 128;
    int threads = 0;
    int drafts = 3;
    int lookup = 0;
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
        } else if (a == "--spec-lookup") {
            const char* v = next();
            if (!v) return 2;
            o.lookup = std::max(0, std::atoi(v));
        } else if (a == "--spec-corpus") {
            const char* v = next();
            if (!v) return 2;
            o.spec_corpus = v;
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
                   a == "--warm-ms" || a == "--prefill-lend" ||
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
    if ((!stopped || !stopped()) && total > reuse + kPromptChunk) {
        if (cache && cache->enabled()) {
            // Compute the exact checkpoint stops that match record() (every `every_` tokens, plus boundary & end).
            const size_t ev = cache->every();
            std::vector<NemoEngine::LayerCkpt> cks;
            size_t prev_p = reuse;
            while (prev_p < total) {
                const size_t seg_end = prev_p < boundary ? boundary : total;
                const size_t cur = std::min<size_t>(kPromptChunk, seg_end - prev_p);
                const size_t stop = prev_p + cur;
                const bool end = (stop == total);
                if (stop == boundary || (ev > 0 && prev_p / ev != stop / ev) || (end && stop >= 512)) {
                    NemoEngine::LayerCkpt c;
                    c.rel_end = int(stop - reuse);
                    c.is_end = end;
                    cks.push_back(c);
                }
                prev_p = stop;
            }
            // Keep at most the latest 16 intermediate checkpoints (matching SequenceCache's cap) + end.
            if (cks.size() > 16) {
                cks.erase(cks.begin(), cks.end() - 16);
            }
            const size_t state_bytes = sizeof(Recurrent) + (kWidth + kVocab) * sizeof(float);
            std::vector<std::unique_ptr<uint8_t[]>> own_bufs;
            own_bufs.reserve(cks.size());
            for (auto& c : cks) {
                void* p = cache->prepare_more();
                if (p) {
                    c.host = p;
                } else {
                    own_bufs.emplace_back(new uint8_t[state_bytes]());
                    c.host = own_bufs.back().get();
                }
            }
            if (E.forward_prompt_layered(ids.data() + reuse, int(total - reuse), true, E.use_mtp, 0,
                                         cks.data(), int(cks.size()))) {
                size_t prev_set = reuse;
                for (const auto& c : cks) {
                    const size_t stop = reuse + size_t(c.rel_end);
                    cache->set(prev_set, ids.data() + prev_set, stop - prev_set);
                    prev_set = stop;
                    const bool is_owned = std::any_of(own_bufs.begin(), own_bufs.end(),
                                                      [&](const auto& b) { return b.get() == c.host; });
                    if (is_owned) {
                        // Fallback if prepare_more returned null: copy into a freshly created checkpoint slot.
                        void* p = cache->prepare_more();
                        if (p) {
                            std::memcpy(p, c.host, state_bytes);
                            cache->checkpoint(stop, p, c.is_end);
                        }
                    } else {
                        cache->checkpoint(stop, c.host, c.is_end);
                    }
                }
                if (prev_set < total) cache->set(prev_set, ids.data() + prev_set, total - prev_set);
                if (on_pp) on_pp(total - reuse);
                return;
            }
            // If layered prefill declined, unused prepared buffers are harmlessly released by drop_prepared on next call.
        } else if (E.forward_prompt_layered(ids.data() + reuse, int(total - reuse), true, E.use_mtp)) {
            if (on_pp) on_pp(total - reuse);
            return;
        }
    }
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

class SessionSuffixCache {
public:
    SessionSuffixCache(int match, size_t total_cap)
        : match_(match > 0 ? match : 8), half_cap_(total_cap / 2) {
        if (match_ > 0 && half_cap_ >= 1024) {
            cur_ = std::make_unique<lamina::spec::SuffixDrafter>(match_, 32, half_cap_);
            prev_ = std::make_unique<lamina::spec::SuffixDrafter>(match_, 32, half_cap_);
        }
    }

    void record(const int32_t* toks, size_t n) {
        if (!cur_ || !toks || n < (size_t) match_) return;
        if (n >= half_cap_) {
            toks += n - (half_cap_ - 1);
            n = half_cap_ - 1;
        }
        if (cur_->size() + n + 1 > half_cap_) {
            std::swap(cur_, prev_);
            cur_->reset();
        }
        if (cur_->size() > 0) {
            const int32_t sep = -1;
            cur_->append(&sep, 1);
        }
        cur_->append(toks, n);
    }

    int propose_for(const int32_t* q, size_t qn, int max_k, int32_t* out, int32_t stop_tok) const {
        if (!cur_) return 0;
        const int c = cur_->propose_for(q, qn, max_k, out, stop_tok);
        if (c > 1) return c;
        return prev_ ? prev_->propose_for(q, qn, max_k, out, stop_tok) : 0;
    }

    size_t memory_bytes() const {
        return (cur_ ? cur_->memory_bytes() : 0) + (prev_ ? prev_->memory_bytes() : 0);
    }
    bool enabled() const { return cur_ != nullptr; }
    size_t capacity() const { return half_cap_ * 2; }

private:
    int match_;
    size_t half_cap_;
    std::unique_ptr<lamina::spec::SuffixDrafter> cur_;
    std::unique_ptr<lamina::spec::SuffixDrafter> prev_;
};

// Only index this request's prompt and emitted tokens. A suffix can fill
// the verifier even when the separate MTP chain is limited to one draft.
class DraftWindow {
public:
    DraftWindow(int match, size_t prompt_size, const lamina::spec::SuffixDrafter* corpus = nullptr,
                const SessionSuffixCache* session = nullptr)
        : corpus_(corpus), session_(session) {
        if (match > 0) lookup_ = std::make_unique<lamina::spec::SuffixDrafter>(match, 32, prompt_size + 256);
    }

    std::vector<int32_t> propose(NemoEngine& E, const std::vector<int32_t>& hist, long long remaining, bool gate) {
        const int32_t anchor = hist.back();
        const int room = int(std::min<long long>({remaining, kMaxVerify - 1, E.max_ctx - E.pos - 1}));
        if (lookup_ && room > 1) {
            lookup_->sync(hist.data(), hist.size(), indexed_);
            int32_t ids[kMaxVerify - 1];
            int count = lookup_->propose(room, ids);
            // A matched turn boundary must not commit tokens from the next turn.
            const auto* eos = std::find(ids, ids + count, E.m->hp.eos_id);
            if (eos != ids + count) count = int(eos - ids) + 1;
            if (count > 1) {
                // Skipping mtp_draft_one must still store the anchor's KV.
                // verify_drafts refreshes subsequent rows on acceptance.
                E.mtp_prefill_cache(&anchor, E.d_mtp_h(), int(E.pos) - 1, 1);
                return {ids, ids + count};
            }
        }
        if (session_ && room > 1) {
            int32_t ids[kMaxVerify - 1];
            const int count = session_->propose_for(hist.data(), hist.size(), room, ids, E.m->hp.eos_id);
            if (count > 1) {
                E.mtp_prefill_cache(&anchor, E.d_mtp_h(), int(E.pos) - 1, 1);
                return {ids, ids + count};
            }
        }
        if (corpus_ && room > 1) {
            int32_t ids[kMaxVerify - 1];
            const int count = corpus_->propose_for(hist.data(), hist.size(), room, ids, E.m->hp.eos_id);
            if (count > 1) {
                E.mtp_prefill_cache(&anchor, E.d_mtp_h(), int(E.pos) - 1, 1);
                return {ids, ids + count};
            }
        }
        const int nd = int(std::min<long long>(E.drafts, remaining));
        std::vector<int32_t> prop;
        prop.reserve(nd);
        int32_t token = anchor;
        const float* hidden = E.d_mtp_h();
        for (int d = 0; d < nd; ++d) {
            float margin = 0.0f;
            const bool want_margin = gate && d == 0 && nd >= 2 && E.mtp_gate_ > 0.0f;
            token = E.mtp_draft_one(token, hidden, int(E.pos) - 1 + d, E.d_mtp_h_tmp(),
                                    want_margin ? &margin : nullptr);
            hidden = E.d_mtp_h_tmp();
            prop.push_back(token);
            if (want_margin && margin < E.mtp_gate_) break;
        }
        return prop;
    }

private:
    std::unique_ptr<lamina::spec::SuffixDrafter> lookup_;
    const lamina::spec::SuffixDrafter* corpus_ = nullptr;
    const SessionSuffixCache* session_ = nullptr;
    size_t indexed_ = 0;
};

std::unique_ptr<lamina::spec::SuffixDrafter> load_spec_corpus(const std::string& path, int match, int n_vocab) {
    if (path.empty()) return nullptr;
    std::string text;
    if (const std::string e = lamina::program::read_tokens_file(path, text); !e.empty()) {
        std::fprintf(stderr, "lamina nemochonk: spec corpus ignored (%s)\n", e.c_str());
        return nullptr;
    }
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 4);
    size_t files = 1;
    const char* p = text.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',') ++p;
        if (!*p) break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            std::fprintf(stderr, "lamina nemochonk: spec corpus parse error in %s\n", path.c_str());
            return nullptr;
        }
        if (v < 0) {
            if (!ids.empty() && ids.back() >= 0) {
                ids.push_back(-1);
                ++files;
            }
        } else if (v < n_vocab) {
            ids.push_back(int32_t(v));
        }
        p = end;
    }
    if (ids.empty()) return nullptr;
    const int min_match = match > 0 ? match : 8;
    auto drafter = std::make_unique<lamina::spec::SuffixDrafter>(min_match, 32, ids.size() + 16);
    drafter->append(ids.data(), ids.size());
    std::fprintf(stderr, "lamina nemochonk: loaded spec corpus %s (%zu tokens, %zu docs, min_match=%d, %.1f MiB RAM)\n",
                 path.c_str(), ids.size(), files, min_match, double(drafter->memory_bytes()) / (1024.0 * 1024.0));
    return drafter;
}

void run_serve_loop(NemoEngine& E, const lamina::core::CacheOptions& options, int lookup,
                    const lamina::spec::SuffixDrafter* corpus) {
    NemoCache cache(E, options);
    size_t session_cap = (lookup > 0 && E.use_mtp) ? 524288 : 0;   // auto cross-request rolling suffix cache
    if (const char* env = std::getenv("LAMINA_SPEC_SESSION"); env && env[0]) {
        const long long v = std::atoll(env);
        session_cap = v > 0 ? size_t(v) : 0;
    }
    SessionSuffixCache session(lookup, session_cap);
    if (session.enabled())
        std::fprintf(stderr, "lamina nemochonk: auto session suffix cache enabled (%zu tokens, min_match=%d, %.1f MiB RAM)\n",
                     session.capacity(), lookup > 0 ? lookup : 8, double(session.memory_bytes()) / (1024.0 * 1024.0));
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
        const bool greedy_ok = E.use_mtp && (sp.greedy || sp.temperature <= 0.f);
        DraftWindow window(greedy_ok ? lookup : 0, ids.size(), greedy_ok ? corpus : nullptr,
                           (greedy_ok && session.enabled()) ? &session : nullptr);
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
                const auto prop = window.propose(E, hist, rq.max_new - produced, true);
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
        if (session.enabled()) {
            if (ids.size() > reuse) session.record(ids.data() + reuse, ids.size() - reuse);
            if (produced > 0 && hist.size() > ids.size())
                session.record(hist.data() + ids.size(), size_t(hist.size() - ids.size()));
        }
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

    std::string corpus_path = o.spec_corpus;
    if (corpus_path.empty()) {
        if (const char* env = std::getenv("LAMINA_SPEC_CORPUS"); env && env[0]) corpus_path = env;
    }
    auto corpus = load_spec_corpus(corpus_path, o.lookup, E.m->hp.n_vocab);

    if (o.serve) {
        E.preallocate();
        run_serve_loop(E, o.cache, o.lookup, corpus.get());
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
    DraftWindow window(E.use_mtp ? o.lookup : 0, prompt.size(), E.use_mtp ? corpus.get() : nullptr);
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
            const auto prop = window.propose(E, hist, n_gen - produced, false);
            offered_total += int(prop.size());
            std::vector<int32_t> out_toks;
            const int acc = E.verify_drafts(nx, prop, greedy, hist, out_toks);
            kept_total += acc;
            nx = out_toks.back();
            for (size_t k = 0; k + 1 < out_toks.size() && produced < n_gen; ++k) {
                if (out_toks[k] == E.m->hp.eos_id) {
                    // Stop without counting the unused generation budget as emitted tokens.
                    nx = E.m->hp.eos_id;
                    break;
                }
                generated.push_back(out_toks[k]);
                hist.push_back(out_toks[k]);
                ++produced;
            }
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
