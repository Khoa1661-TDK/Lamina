// src/gemma4/gemma4_serve.cpp - the Gemma 4 engine's protocol (--serve: Serve, its conversation cache) and its command
// line (run_engine: the parse, the setup, generate mode); lamina::gemma4::run and check_args
// (lamina/gemma4/engine.hpp).
#include "gemma4_engine.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>

using lamina::program::serve_print;

namespace lamina::gemma4 {

using lamina::core::Fatal;

// ------------------------------------------------------------------------------------------------ serve
/// --serve's conversation cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the live conversation's end or up to kMaxT cells before it (the
/// rings keep them), one of its checkpoints (the window layers' rings), or a conversation another request replaced,
/// parked in RAM or on the disk tier with its full layers' cells.
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const lamina::core::CacheOptions& o) : SequenceCache(o, e.state_bytes()), E(e) {}

protected:
    bool state_save(int64_t, void* host, bool filled) override {
        return filled || E.state_out(static_cast<uint8_t*>(host));
    }
    bool state_load(int64_t pos, const void* host) override {
        if (!E.state_in(pos, static_cast<const uint8_t*>(host))) return false;
        E.seq.resize((size_t) pos);   // (the cache sets the tokens: begin() returns where the state continues)
        return true;
    }
    void state_zero() override { E.reset(); }
    bool state_rewind(int64_t pos) override {
        E.pos = pos;
        E.seq.resize((size_t) pos);
        return true;
    }
    uint64_t kv_bytes(int64_t cells) const override { return E.kv_bytes(cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return E.kv_range(0, cells, held, host, to_host);
    }
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        return E.kv_range(lo, hi, held, host, to_host);
    }
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return E.kv_bytes(held - lo); }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.kv_pack(lo, hi, copy, held, out);
    }
};

namespace {

/// "" where each picture's rows fit a prompt chunk (they see each other in one forward), else why not
std::string picture_fits(const Engine& E, const lamina::program::ImageCells& ir) {
    for (const auto& pc : ir.pictures)
        if (pc.n > E.tmax)
            return "a picture of " + std::to_string(pc.n) + " rows is more than a prompt chunk's " +
                   std::to_string(E.tmax) + ": --prefill " + std::to_string(pc.n) + " or more takes it";
    return {};
}

}   // namespace

/// lamina's engine protocol, one request at a time: GEN <max_new> [key=value ...] <ids>, or with --vision GENI
/// <max_new> [keys] <file> <ids> -> RESUME (the tokens the state already held), PP lines while the prompt is read, a T
/// line a token, DONE; STOP ends a request at its next step, QUIT the loop.
struct Serve {
    Engine& E;
    lamina::program::ServeInput* in = nullptr;
    lamina::core::CacheOptions copt;
    std::unique_ptr<Cache> cache;   // null: off

    Serve(Engine& e, const lamina::core::CacheOptions& co) : E(e), copt(co) {
        if (copt.chain <= 0) {
            std::fprintf(stderr, "lamina serve: prompt cache: off (the held conversation continues when a request "
                                 "extends it)\n");
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->free_rewind = kMaxT;   // (the rings keep kMaxT cells to spare)
        char per_token[64];
        std::snprintf(per_token, sizeof per_token, " (%.1f KiB a token)", (double) E.kv_bytes(1) / 1024.0);
        cache->open(copt, ", one at each " + std::to_string(copt.every) + " cells of a read", per_token);
    }
    void print_cache() {
        if (cache) serve_print("%s\n", cache->cache_line().c_str());
    }

    struct Request {
        bool geni = false;
        lamina::program::GenRequest rq;
        lamina::program::ImageCells ir;
        const float* bias = nullptr;
        size_t reuse = 0;
        std::vector<float> lg;
        int64_t fresh = 0, noted = 0;
        double prompt_ms = 0, decode_ms = 0;
        long long produced = 0, offered = 0, kept = 0;
        const char* finish = proto::kFinishLength;
    };

    void request(const std::string& line) {
        Request r;
        if (!parse(line, r)) return;
        resume(r);
        if (!read(r)) return;
        decode(r);
        answer(r);
    }

    bool parse(const std::string& line, Request& r) {
        const Geometry& g = E.m->g;
        r.geni = proto::has_fields(line, proto::kGenI);
        std::string bad = lamina::program::parse_gen(line.c_str() + (r.geni ? 5 : 4), r.geni, r.rq);
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, g.n_vocab, E.ctx - kMaxT);
        if (bad.empty()) (void) E.logit_bias.set(r.rq.smp.bias, g.n_vocab, r.bias, bad);
        if (bad.empty() && r.geni) {
            if (!E.vision) bad = "this engine was started without --vision";
            else
                bad = lamina::program::image_cells(r.rq.emb, r.rq.ids, {E.m->image_pad}, g.n_embd, r.rq.img_keys, r.ir);
            if (bad.empty()) bad = picture_fits(E, r.ir);
        }
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        in->start_request();
        return true;
    }

    void resume(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        if (cache) {
            std::vector<lamina::core::ImgKey> keys;
            for (const auto& pc : r.ir.pictures) keys.push_back({pc.cell, lamina::core::picture_key(pc.key, pc.n)});
            const int64_t held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), keys);
            r.reuse = (size_t) std::max<int64_t>(0, held);
            if (r.reuse == ids.size() && !E.logits_held) {   // a whole prompt without its logits: read again
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                E.reset();
                r.reuse = 0;
            }
        } else {
            size_t common = 0;
            while (common < E.seq.size() && common < ids.size() && E.seq[common] == ids[common]) ++common;
            if (common > 0 && common == E.seq.size() && common < ids.size()) r.reuse = common;
            else E.reset();
        }
        E.pos = (int64_t) r.reuse;
        E.seq.assign(ids.begin(), ids.begin() + (ptrdiff_t) r.reuse);
        if (r.reuse == ids.size()) r.lg = E.held_logits;
        E.logits_held = false;
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
    }

    bool read(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        r.noted = (int64_t) r.reuse;
        auto note = [&](int64_t upto) {
            if (!cache || upto <= r.noted) return;
            cache->set(r.noted, ids.data() + r.noted, upto - r.noted);
            r.noted = upto;
        };
        auto last_pp = Clock::now();
        E.img = r.geni ? &r.ir : nullptr;
        const int64_t done = E.feed(ids.data() + r.reuse, r.fresh, [&](int64_t d) {
            if (d == r.fresh || ms_since(last_pp) > 250) {
                serve_print("PP %lld %lld %.0f %.1f\n", (long long) d, (long long) r.fresh, ms_since(t0),
                            (double) d / std::max(1e-9, ms_since(t0) / 1000.0));
                last_pp = Clock::now();
            }
            const int64_t at = (int64_t) r.reuse + d;
            if (cache && d < r.fresh && at % copt.every < E.tmax) {   // a checkpoint at each `every` cells of a read
                note(at);
                cache->checkpoint(at);
            }
            return !in->stop.load();
        });
        E.img = nullptr;
        note((int64_t) r.reuse + done);
        r.prompt_ms = ms_since(t0);
        if (done < r.fresh) {
            if (cache) cache->shed();
            print_cache();
            lamina::program::print_done(
                {0, ids.size(), r.prompt_ms, 0.0, proto::kFinishCancel, 0, 0, r.reuse, 0, 0, (long long) done, 0});
            if (cache) cache->spare();
            return false;
        }
        if (r.fresh > 0) {
            E.host_logits(0, r.lg);
            if (cache && r.fresh > 1) {   // the prompt's end with its logits
                E.end_logits = &r.lg;
                cache->checkpoint((int64_t) ids.size(), nullptr, true);
                E.end_logits = nullptr;
            }
        } else {
            CK(cudaMemcpyAsync(E.logits, r.lg.data(), r.lg.size() * 4, cudaMemcpyHostToDevice, E.st));
        }
        return true;
    }

    void decode(Request& r) {
        const long long max_new = r.rq.max_new;
        std::vector<int32_t>& ids = r.rq.ids;
        lamina::kernels::SamplerParams sp = lamina::program::sampler_params(r.rq.smp);
        sp.logit_bias = r.bias;
        std::vector<int32_t> hist;   // the penalties' history: the prompt's text (no picture)
        for (const int32_t t : ids)
            if (t >= 0) hist.push_back(t);
        const auto d0 = Clock::now();
        if (!r.rq.score.empty())
            lamina::program::print_logprobs(r.rq.score, r.lg.empty() ? nullptr : r.lg.data(), (int64_t) r.lg.size());
        int32_t nx = E.pick_next(sp, 0, hist);
        const std::vector<int32_t>& ends = E.m->end_ids;
        auto emit = [&](int32_t t) {
            serve_print("T %d\n", t);
            ++r.produced;
            hist.push_back(t);
            const bool eos = std::find(ends.begin(), ends.end(), t) != ends.end();
            if (const char* f = lamina::program::finish_of(eos, in->stop.load(),
                                                           r.produced >= max_new || E.pos + 2 * kMaxT >= E.ctx)) {
                r.finish = f;
                return false;
            }
            return true;
        };
        while (true) {
            if (nx < 0) {
                r.finish = proto::kFinishNonfinite;
                break;
            }
            if (!emit(nx)) break;
            if (E.drafts > 0) {
                const int n = (int) std::min<long long>(E.drafts, max_new - r.produced);
                bool going = true;
                const Engine::Window w = E.drafted(nx, n, sp, hist.data(), (int64_t) hist.size() - 1,
                                                   [&](int32_t t, int) { return going = emit(t); });
                r.offered += (long long) w.drafts.size();
                r.kept += w.kept;
                if (!going) break;
                nx = w.next;
            } else {
                E.put_tokens(&nx, 1);
                E.forward(1, 1);
                E.keep_rows({nx}, 1);
                nx = E.pick_next(sp, 0, hist);
            }
        }
        if (std::strcmp(r.finish, proto::kFinishNonfinite) == 0) {
            E.reset();
            if (cache) cache->poison(0);
            std::fprintf(stderr, "lamina serve: non-finite logits: the request ends, and the next one reads its "
                                 "prompt from the start\n");
        } else if (cache && E.pos > r.noted) {
            cache->set(r.noted, E.seq.data() + r.noted, E.pos - r.noted);   // the answer's
        }
        r.decode_ms = ms_since(d0);
    }

    void answer(Request& r) {
        if (cache) {
            cache->touch(0);
            cache->shed();
        }
        print_cache();
        lamina::program::print_done({r.produced, r.rq.ids.size(), r.prompt_ms, r.decode_ms, r.finish, r.kept, r.offered,
                                     r.reuse, 0, 0, (long long) r.fresh, 0});
        lamina::program::print_request_line(
            r.rq.ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
            r.offered > 0 ? ", drafts " + std::to_string(r.kept) + " of " + std::to_string(r.offered) : std::string());
        if (cache) {
            std::fprintf(stderr, "lamina serve: prompt cache: %s\n", cache->summary().c_str());
            cache->spare();
        }
    }

    int run() {
        serve_print("READY %lld stop\n", (long long) (E.ctx - kMaxT));
        print_cache();
        lamina::program::ServeInput input(true);
        in = &input;
        for (;;) {
            std::string line;
            if (!in->next(line, [this] { return cache && cache->write_ahead(); })) return 0;
            if (line.empty()) continue;
            if (proto::has_fields(line, proto::kGen) || proto::has_fields(line, proto::kGenI)) request(line);
            else if (proto::has_fields(line, proto::kLend))
                serve_print("ERR %sGemma 4's engine lends no VRAM\n", std::string(proto::kNoLoan).c_str());
            else if (line == proto::kUnlend) serve_print("UNLENT\n");
            else if (line == proto::kQuit) in->quit();
            else
                serve_print("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> "
                            "<id,id,...>\n");
        }
    }
};

// ------------------------------------------------------------------------------------------------ the command line
// --prefill auto (the default): a prompt chunk's rows, doubled up to the most while the VRAM holds the whole context
// beside them (the 78K-token prompt: 12B 1,844 / 1,965 / 2,013 tok/s at 1,024 / 2,048 / 4,096 rows, 26B-A4B 3,129 /
// 3,556 / 3,961; at 8,192 12B 1,949, 26B-A4B 4,061)
constexpr int kPrefillRows = 1024, kPrefillMaxRows = 4096;
constexpr int kDraftsPerStep = 3;   // --drafts-per-step's default with a drafter: the fastest on each size (12B, 26B,
                                    // 31B: 182, 258, 87 tok/s against 161, 251, 79 at 2 drafts and 170, 230, 83 at 4)

struct Args {
    std::string model, tokens, force, dump_full, emb_file, drafter, drafter_flag = lamina::kDrafterFlag;
    int64_t max_ctx = 0;               // (0: what the free VRAM holds, up to the trained context)
    std::optional<uint64_t> reserve;   // the VRAM left free (core::gpu_default_reserve's)
    // the layer split: the GPUs it may take (CUDA ordinals, the model's first: the family switch's --gpu cards; none:
    // the current one), the layers each takes (none: the fewest that hold the model), each one's reserve in MiB ("-":
    // its default)
    std::vector<std::string> stage_gpus, layer_split, stage_reserve;
    int n_gen = 64, drafts = kDraftsPerStep, prefill = kPrefillRows, prefill_max = kPrefillMaxRows;
    bool serve = false, graphs = true, vision = false;
    lamina::core::CacheOptions copt;
};

/// A comma-separated list's items
std::vector<std::string> items(const std::string& v) {
    std::vector<std::string> out;
    for (size_t at = 0; at <= v.size();) {
        const size_t comma = std::min(v.find(',', at), v.size());
        out.push_back(v.substr(at, comma - at));
        at = comma + 1;
    }
    return out;
}

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = 8192;   // (a checkpoint at each multiple of 8,192 cells of a read)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "lamina: %s needs a value\n", a.c_str());
                throw Fatal{2};
            }
            return argv[++i];
        };
        if (a == "--native" || a == "--model") o.model = next();
        else if (a == "--max-context") o.max_ctx = std::max<int64_t>(0, std::atoll(next()));
        else if (a == "--vram-reserve-mib") o.reserve = (uint64_t) std::max(0, std::atoi(next())) << 20;
        else if (a == "--stage-gpus") o.stage_gpus = items(next());
        else if (a == "--layer-split") o.layer_split = items(next());
        else if (a == "--stage-reserve-mib") o.stage_reserve = items(next());
        else if (a == "--tokens") o.tokens = next();
        else if (a == "--tokens-file") {
            if (const std::string e = lamina::program::read_tokens_file(next(), o.tokens); !e.empty()) {
                std::fprintf(stderr, "lamina: %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--n") o.n_gen = std::atoi(next());
        else if (a == "--force") o.force = next();
        else if (a == "--dump-full-logits") o.dump_full = next();
        else if (a == "--serve") o.serve = true;
        else if (a == "--no-graph") o.graphs = false;
        else if (a == "--prefill") {   // (auto: the default; N: chunks of N rows alone)
            const std::string v = next();
            const bool fixed = v != "auto";
            o.prefill = fixed ? std::max(0, std::atoi(v.c_str())) : kPrefillRows;
            o.prefill_max = fixed ? o.prefill : kPrefillMaxRows;
        } else if (a == "--vision") o.vision = true;
        else if (a == "--emb") o.emb_file = next();
        else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else if (lamina::is_drafter_flag(a, i + 1 < argc ? argv[i + 1] : "")) {
            o.drafter_flag = a;
            o.drafter = next();
        } else {
            std::fprintf(stderr, "lamina: Gemma 4's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (!o.drafter.empty()) {
        if (const std::string e =
                lamina::drafter_mismatch(o.drafter_flag, o.drafter, lamina::DrafterKind::Gemma4Assistant, "Gemma 4",
                                         "its gemma4-assistant file (unsloth's mtp-*.gguf beside the model)");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
    }
    return 0;
}

/// Generate mode: --tokens read, --n tokens greedy (--force's ids fed in their place; with a drafter and no --force,
/// drafted windows), the full logits (--dump-full-logits) and the run's numbers
int generate(Engine& E, Args& o) {
    const Model& m = *E.m;
    std::vector<int32_t> prompt, forced;
    if (const std::string e =
            lamina::program::gen_inputs(o.tokens, o.force, m.g.n_vocab, E.ctx - kMaxT, prompt, forced, o.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    lamina::program::ImageCells ir;
    if (!o.emb_file.empty()) {
        if (const std::string ve = lamina::program::image_cells(o.emb_file, prompt, {m.image_pad}, m.g.n_embd, {}, ir);
            !ve.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", ve.c_str());
            return 2;
        }
        if (const std::string e = picture_fits(E, ir); !e.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", e.c_str());
            return 2;
        }
        E.img = &ir;
    }
    FILE* ff = o.dump_full.empty() ? nullptr : std::fopen(o.dump_full.c_str(), "wb");
    const auto t0 = Clock::now();
    E.feed(prompt.data(), (int64_t) prompt.size());
    E.img = nullptr;
    std::vector<float> lg;
    E.host_logits(0, lg);
    const double pp_ms = ms_since(t0);
    const lamina::kernels::SamplerParams greedy = lamina::program::sampler_params({});
    const auto t1 = Clock::now();
    std::vector<int32_t> gen;
    int64_t offered = 0, kept = 0, windows = 0;
    int32_t x = -1;
    E.host_picks(1, &x);
    if (E.drafts > 0 && forced.empty()) {
        std::vector<int32_t> hist(prompt.begin(), prompt.end());
        while (x >= 0) {
            gen.push_back(x);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if ((int) gen.size() >= o.n_gen) break;
            hist.push_back(x);
            const int n = std::min(E.drafts, o.n_gen - (int) gen.size());
            const Engine::Window w =
                E.drafted(x, n, greedy, hist.data(), (int64_t) hist.size() - 1, [&](int32_t t, int k) {
                    gen.push_back(t);
                    hist.push_back(t);
                    if (ff) {
                        E.host_logits(k, lg);
                        std::fwrite(lg.data(), 4, lg.size(), ff);
                    }
                    return (int) gen.size() < o.n_gen;
                });
            ++windows;
            offered += (int64_t) w.drafts.size();
            kept += w.kept;
            if ((int) gen.size() >= o.n_gen) break;
            x = w.next;
            if (ff) E.host_logits(w.kept, lg);
        }
    } else {
        for (int i = 0; i < o.n_gen && x >= 0; ++i) {
            gen.push_back(x);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if (i + 1 == o.n_gen) break;
            const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : x;
            E.put_tokens(&nx, 1);
            E.forward(1, 1);
            E.keep_rows({nx}, 1);
            E.host_picks(1, &x);
            if (ff) E.host_logits(0, lg);
        }
    }
    const double tg_ms = ms_since(t1);
    if (ff) std::fclose(ff);
    lamina::program::print_gen(gen);
    std::fprintf(stderr, "lamina: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.2f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), tg_ms,
                 gen.size() / (tg_ms / 1000.0));
    if (windows > 0)
        std::fprintf(stderr, "lamina: %lld windows, %lld drafts offered, %lld kept (%.1f%%), %.2f tokens a window\n",
                     (long long) windows, (long long) offered, (long long) kept,
                     offered ? 100.0 * (double) kept / (double) offered : 0.0, (double) gen.size() / (double) windows);
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    // where the layers go: the GPUs and each one's reserve (the first's --vram-reserve-mib, else the card's
    // reserve=), the layers each takes, the context and the prompt chunk the plan keeps room for
    Placement where;
    for (const std::string& d : o.stage_gpus) where.devs.push_back(std::atoi(d.c_str()));
    if (where.devs.empty()) {
        int dev = 0;
        CK(cudaGetDevice(&dev));
        where.devs = {dev};
    }
    CK(cudaSetDevice(where.devs[0]));
    for (size_t i = 0; i < where.devs.size(); ++i) {
        const std::string r = i < o.stage_reserve.size() ? o.stage_reserve[i] : "-";
        where.reserve.push_back(i == 0 && o.reserve      ? *o.reserve
                                : !r.empty() && r != "-" ? (uint64_t) std::max(0LL, std::atoll(r.c_str())) << 20
                                                         : lamina::core::gpu_default_reserve(where.devs[i]));
    }
    for (const std::string& c : o.layer_split) where.split.push_back(std::atoi(c.c_str()));
    where.ctx = o.max_ctx;
    where.chunk = o.prefill;
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (where.devs.size() > 1) lamina::core::PeerLinks::get().check(where.devs);
    std::error_code ec;
    const uint64_t draft_bytes = o.drafter.empty() ? 0 : (uint64_t) std::filesystem::file_size(o.drafter, ec);
    std::string err;
    Model m;
    if (!load(o.model, m, where, draft_bytes, err) || (!o.drafter.empty() && !load_drafter(o.drafter, m, err))) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (size_t s = 0; s < m.stage_dev.size(); ++s) reserve.push_back(where.reserve[s]);
    Engine E;
    E.use_graphs = o.graphs;
    E.vision = o.vision || !o.emb_file.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr,
                     "lamina: the model's vocabulary has no <|image|> token, so --vision has no cells to fill\n");
        return 2;
    }
    E.init(m, std::min<int64_t>(o.max_ctx, m.g.n_ctx), o.prefill, o.prefill_max, reserve);
    E.drafts = m.drafter.on ? o.drafts : 0;
    if (o.serve) {
        Serve sv(E, o.copt);
        return sv.run();
    }
    if (o.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    return generate(E, o);
}

}   // namespace lamina::gemma4

int lamina::gemma4::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::gemma4::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
