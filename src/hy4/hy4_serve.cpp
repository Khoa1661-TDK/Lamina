// src/hy4/hy4_serve.cpp - the Hy4-flash engine's protocol (--serve: Serve, its conversation cache) and its command
// line (run_engine: the parse, the setup, generate mode); lamina::hy4::run and check_args (lamina/hy4/engine.hpp).
#include "hy4_dfly_file.hpp"
#include "hy4_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"

using lamina::program::serve_print;

namespace lamina::hy4 {

// ------------------------------------------------------------------------------------------------ serve
/// lamina's engine protocol, one request at a time: GEN <max_new> [key=value ...] <ids>, or with --vision GENI
/// <max_new> [keys] <file> <ids> (the file lamina-vision's rows of the prompt's pictures) -> RESUME (the tokens the
/// state already held), PP lines while the prompt is read, a T line a token, DONE; STOP ends a request at its next
/// step, QUIT the loop.
/// --serve's conversation cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the live conversation's end or a few cells before it (kMaxT: its
/// rings keep them), one of its checkpoints, or a conversation another request replaced, parked in RAM or on the disk
/// tier with its sparse layers' cells and pooled keys.
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const lamina::core::CacheOptions& o) : SequenceCache(o, e.ckpt_bytes()), E(e) {}

protected:
    bool state_save(int64_t pos, void* host, bool filled) override {
        (void) pos;   // (at the live length: the state now, or a buffer the run filled there)
        return filled || E.state_out(static_cast<uint8_t*>(host));
    }
    bool state_load(int64_t pos, const void* host) override {
        return E.state_in(pos, static_cast<const uint8_t*>(host));
    }
    void state_zero() override { E.state_reset(); }
    bool state_rewind(int64_t pos) override {
        E.cut(pos);
        return true;
    }
    uint64_t kv_bytes(int64_t cells) const override { return E.cells_bytes(0, cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return E.cells_range(0, cells, held, host, to_host);
    }
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        return E.cells_range(lo, hi, held, host, to_host);
    }
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return E.cells_bytes(lo, held); }
    void kv_settle() override {   // (the device's sync, the warm-up paused: it would wait for the warm-up's rest)
        const Engine::WarmPause wp(E);
        SequenceCache::kv_settle();
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.cells_pack(lo, hi, copy, held, out);
    }
    int64_t kv_unit() const override { return E.m->g.idx_pool; }
};

struct Serve {
    Engine& E;
    int32_t eos = -1;
    lamina::program::ServeInput* in = nullptr;   // run()'s input lines, while it runs

    Serve(Engine& e, int32_t eos_id, int drafts_, const lamina::core::CacheOptions& co)
        : E(e), eos(eos_id), drafts(drafts_) {
        copt = co;
        if (copt.chain <= 0) {
            lamina::core::log_cache_off();
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->free_rewind = kMaxT;   // (the rings keep kMaxT cells to spare)
        cache->ensure_kv = [this](int64_t cells) {
            E.ensure(cells);
            return cells <= E.ctx;
        };
        cache->open(copt, ", one at each " + std::to_string(copt.every) + " cells of a read",
                    lamina::core::kib_a_token((double) E.cells_bytes(0, E.m->g.idx_pool) / E.m->g.idx_pool));
    }
    int drafts = 0;                     // the drafts a window (E.drafts_on)
    std::vector<int32_t> prev_prompt;   // the request before's prompt: where the next one leaves it
    lamina::core::CacheOptions copt;
    std::unique_ptr<Cache> cache;   // null: off
    /// The CACHE line (the server's conversation cache card): at READY, then after each request before its DONE.
    void print_cache() {
        if (cache) serve_print("%s\n", cache->cache_line().c_str());
    }

    // The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
    // server has it borrow (its "vision" section's "lend"): for a new picture it asks for memory of the main GPU,
    // mapped here from the chunks its last expert slots give up (and the free VRAM above the reserve), as the prompt
    // path's pass buffers are; given back, the slots grow again and the residents they displaced are queued back.
    std::unique_ptr<lamina::core::VmmRange> enc_vm;
    void enc_back() {
        if (!enc_vm) return;
        {
            const Engine::WarmPause wp(E);
            CK(cudaDeviceSynchronize());   // the encoder's last kernels
        }
        E.spare.unmap_from(*enc_vm, 0, enc_vm->chunks());
        enc_vm.reset();
        E.slots_back();
        const int q = E.queue_restore();
        std::fprintf(stderr,
                     "lamina: the image encoder's loan back to the main GPU's slots (%d residents queued back)\n", q);
    }
    void lend(const std::string& line, bool in_process) {
        long long dev = -1;
        unsigned long long bytes = 0;
        std::string why;
        const int s0 = E.gpus.empty() ? 0 : E.gpus[0].S;
        if (std::sscanf(line.c_str() + 5, "%lld %llu", &dev, &bytes) != 2 || bytes == 0) {
            why = "expected LEND <device> <bytes>";
        } else if (!in_process) {
            why = "a loan is memory of the engine's own process";
        } else if (enc_vm) {
            why = "a loan is out already";
        } else if (dev != E.main_dev) {
            why = "Hy4-flash's engine lends on its main GPU alone (GPU " + std::to_string(E.main_dev) + ")";
        } else if (!E.elastic) {
            why = "the main GPU's slots are not mapped in chunks (--no-kv-grow, or no VMM)";
        } else {
            auto vm = std::make_unique<lamina::core::VmmRange>();
            if (!vm->reserve(bytes)) {
                why = "no address range of " + std::to_string(bytes >> 20) + " MiB";
            } else if (!E.lend_chunks(vm->chunks())) {
                why = "the main GPU's slots cannot spare " + std::to_string(bytes >> 20) + " MiB";
            } else {
                auto take = [&] { return E.spare.take(); };
                if (vm->map_range(0, vm->chunks(), take)) {
                    enc_vm = std::move(vm);
                } else {
                    E.spare.unmap_from(*vm, 0, vm->chunks());
                    E.slots_back();
                    E.queue_restore();
                    why = "the main GPU has no " + std::to_string(bytes >> 20) + " MiB to map";
                }
            }
        }
        if (why.empty()) {
            const long long out = (long long) (s0 - E.gpus[0].S) * (long long) E.lent_layers();
            serve_print("LENT %llu %llu %lld %lld\n", (unsigned long long) (uintptr_t) enc_vm->base(),
                        (unsigned long long) enc_vm->chunks() * lamina::core::vmm_granularity(), out, out);
        } else {
            serve_print("ERR no loan: %s\n", why.c_str());
        }
    }

    /// A GEN or GENI request through its steps (request()): its line parsed, where the state continues from, what
    /// the read and the decode leave for the steps after them
    struct Request {
        bool geni = false;
        lamina::program::GenRequest rq;   // max_new, the sampler's keys, img_keys, GENI's file, the ids
        ImgReq ir;
        const float* bias = nullptr;   // its logit_bias row (Engine::logit_bias)
        size_t reuse = 0;
        std::vector<float> lg;
        int64_t fresh = 0;   // the prompt's tokens past `reuse`
        int64_t noted = 0;   // the cache has the tokens up to `noted`
        int last = 0;        // the logits row of the read's last token (host_logits)
        double prompt_ms = 0;
        int64_t landed0 = 0;      // the slots' copies landed before the answer
        int moved_at_start = 0;   // the slots' copies planned at its start
        long long hits0 = 0, lookups0 = 0;
        long long produced = 0;
        const char* finish = proto::kFinishLength;
        long long offered = 0, kept = 0;
        double decode_ms = 0;
    };

    void request(const std::string& line) {
        if (enc_vm) {   // a request while a loan is out: the chunks come back first
            std::fprintf(stderr, "lamina: a request came while the image encoder's loan was out: taken back\n");
            enc_back();
        }
        E.warm_up();     // a request after a pause: the cards brought up beside its first work
        struct Ended {   // the request's end, for the next one's pause
            Engine& e;
            ~Ended() {
                e.last_end = Clock::now();
                e.served = true;
            }
        } ended{E};
        Request r;
        if (!parse(line, r)) return;
        resume(r);
        if (!read(r)) return;
        decode(r);
        answer(r);
    }

    /// The line into `r` and its pictures: false, the ERR line sent, where the request does not run
    bool parse(const std::string& line, Request& r) {
        const auto& g = E.m->g;
        r.geni = proto::has_fields(line, proto::kGenI);
        std::string bad = lamina::program::parse_gen_line(line, r.geni, r.rq);
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, g.n_vocab, E.ctx - kMaxT);
        if (bad.empty()) (void) E.logit_bias.set(r.rq.smp.bias, g.n_vocab, r.bias, bad);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        std::vector<int32_t>& ids = r.rq.ids;
        const std::vector<uint64_t>& img_keys = r.rq.img_keys;
        const std::string& emb = r.rq.emb;
        if (r.geni) {
            if (!E.vision) {
                serve_print("ERR this engine was started without --vision\n");
                return false;
            }
            if (const std::string ve =
                    lamina::program::image_cells(emb, ids, {E.m->image_pad, E.m->video_pad}, g.n_embd, img_keys, r.ir);
                !ve.empty()) {
                serve_print("ERR %s\n", ve.c_str());
                return false;
            }
        }
        E.mrope_set(r.geni ? &r.ir : nullptr);
        in->start_request();
        return true;
    }

    /// The start's choice: with the cache the longest start of the prompt it holds, else the held sequence where
    /// the prompt extends it; the state set there (RESUME)
    void resume(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        // what the state continues from: with the cache the longest start of the prompt it holds (the live
        // conversation's end or a few cells before it, a checkpoint of it, a conversation parked in RAM or on the disk
        // tier), the engine's state set there; without it the held sequence where the prompt extends it
        const std::vector<int32_t> was = E.seq;   // (the suffix drafter's history follows the tokens kept)
        if (cache) {
            std::vector<lamina::core::ImgKey> keys;   // each picture's first cell, its key and its cells
            for (const auto& pc : r.ir.pictures) keys.push_back({pc.cell, lamina::core::picture_key(pc.key, pc.n)});
            const int64_t held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), keys);
            r.reuse = (size_t) std::max<int64_t>(0, held);
            if (r.reuse == ids.size() && !E.logits_held) {   // (a whole prompt without its logits: read again)
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                E.state_reset();
                r.reuse = 0;
            }
        } else {
            r.reuse = lamina::program::held_extends(E.seq, ids);
            if (r.reuse == 0) E.state_reset();
        }
        E.seq.assign(ids.begin(), ids.begin() + (ptrdiff_t) r.reuse);
        E.sfx_ok = std::min(E.sfx_ok, lamina::program::same_start(was, ids, r.reuse));
        if (r.reuse == ids.size()) r.lg = E.held_logits;   // the held prompt again: its checkpoint has the first pick's
        E.logits_held = false;
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
    }

    /// The prompt's tokens past the start through the engine, the read's checkpoints on the way and at its end:
    /// false, DONE sent, where a STOP ended it
    bool read(Request& r) {
        const auto& g = E.m->g;
        std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        int64_t done = 0;
        auto last_pp = Clock::now();
        // the read's checkpoints besides the multiples of snap_every, each at the last multiple of the indexer's pool
        // at or before its place (and `past` cells or more past the start it resumes from): behind the prompt's last
        // picture or video; where it leaves the request before (its pictures compared: their cells' ids are their
        // keys') and a few cells before the end of a last message the request before held 256 tokens or more of, a
        // message that grows between requests; before the last message, its turn's first token (a client that sends
        // that message again after each new turn leaves the prompt there); a place where the prompt leaves the request
        // before up to kNearStart cells into that message (a sibling's: its role, the words the two share) taken at the
        // message's start instead, which serves both
        Engine::Snaps snaps;
        {
            const int64_t n = (int64_t) ids.size();
            auto want = [&](int64_t place, int64_t past) {
                const int64_t at = place / g.idx_pool * g.idx_pool;
                if (cache && at > (int64_t) r.reuse + past && at < n && at % E.snap_every != 0 &&
                    !cache->has_checkpoint(at) && !snaps.wants(at))
                    snaps.wanted.push_back(at);
            };
            for (int64_t i = r.geni ? n : 0; i-- > 0;)
                if (r.ir.cell_row[(size_t) i] >= 0) {
                    want(i + 1, 0);
                    break;
                }
            const int64_t d =
                (int64_t) lamina::program::same_start(prev_prompt, ids, (size_t) std::max<int64_t>(0, n - 1));
            const Model& md = *E.m;
            const bool tags = md.turn_start >= 0 && md.turn_middle >= 0 && md.turn_end >= 0;
            int64_t q = n;   // the last message's turn (the answer's: the generation prompt)
            for (int64_t i = n - 1; tags && i > (int64_t) r.reuse; --i)
                if (ids[(size_t) i] == md.turn_start) {
                    q = i;
                    break;
                }
            // the message before it: its turn's first token (before its role), its text's first cell
            const lamina::core::LastMessage lm =
                tags ? lamina::core::last_message(
                           q, (int64_t) r.reuse, [&](int64_t i) { return ids[(size_t) i] == md.turn_end; },
                           [&](int64_t i) {
                               int64_t body = i;
                               while (body > 0 && ids[(size_t) body - 1] != md.turn_middle) --body;
                               int64_t open = body;
                               while (open > 0 && ids[(size_t) open] != md.turn_start) --open;
                               return std::pair<int64_t, int64_t>(open, body);
                           })
                     : lamina::core::LastMessage{};
            const lamina::core::MessageMarks mm = lamina::core::message_marks(lm, d, (int64_t) r.reuse, d, q < n);
            int64_t fork = d, last_msg = mm.last_msg;
            lamina::core::near_start(fork, last_msg);
            want(fork, lamina::core::kMarkReach);
            if (mm.msg_end > 0) want(mm.msg_end, lamina::core::kMarkReach);
            if (last_msg > 0) want(last_msg, lamina::core::kMarkReach);
            std::sort(snaps.wanted.begin(), snaps.wanted.end());
            prev_prompt = ids;
        }
        r.noted = (int64_t) r.reuse;
        auto note = [&](int64_t upto) {
            if (!cache || upto <= r.noted) return;
            cache->set(r.noted, ids.data() + r.noted, upto - r.noted);
            r.noted = upto;
        };
        if (cache) {
            snaps.take = [&](int64_t at, void* filled) {
                note(at);
                cache->checkpoint(at, filled);
            };
            snaps.buffer = [&] { return cache->prepare_more(); };
        }
        E.img = r.geni ? &r.ir : nullptr;
        E.dump_route(2, 0, 0, nullptr);
        r.last = E.feed(
            ids.data() + r.reuse, r.fresh,
            [&](int64_t d) {
                done = d;
                if (done == r.fresh || ms_since(last_pp) > 250) {
                    serve_print("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) r.fresh, ms_since(t0),
                                (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
                    last_pp = Clock::now();
                }
                return !in->stop.load();
            },
            cache ? &snaps : nullptr);
        E.img = nullptr;
        note((int64_t) r.reuse + done);
        E.trace_print("the prompt");
        const bool cancelled = r.last < 0;
        r.prompt_ms = ms_since(t0);
        if (cancelled) {
            if (cache) cache->shed();
            print_cache();
            lamina::program::print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) done);
            if (cache) cache->spare();
            return false;
        }
        if (r.fresh > 0) {
            E.host_logits(r.last, r.lg);
            if (cache && r.fresh > 1) {   // the prompt's end with its logits (not a stopped answer's one token going
                                          // on)
                E.end_logits = &r.lg;
                cache->checkpoint((int64_t) ids.size(), nullptr, true);
                E.end_logits = nullptr;
            }
        } else {   // (the checkpoint's logits: the first pick's, back on the device)
            E.logits_in(r.lg);
        }
        return true;
    }

    /// The answer's tokens (T lines), drafted where the engine drafts, to its end
    void decode(Request& r) {
        const long long max_new = r.rq.max_new;
        lamina::program::Sampling& smp = r.rq.smp;
        std::vector<int32_t>& ids = r.rq.ids;
        E.settle(false);
        r.landed0 = E.moves_landed;
        r.moved_at_start = E.move_at_start > 0 ? E.plan_moves(E.move_at_start, false) : 0;   // the slots toward
                                                                                             // the prompt's
                                                                                             // routing, beside
                                                                                             // the answer
        lamina::kernels::SamplerParams sp = lamina::program::sampler_params(smp);
        sp.logit_bias = r.bias;
        std::vector<int32_t> hist = lamina::program::penalty_history(ids);
        r.hits0 = E.hits;
        r.lookups0 = E.lookups;
        E.dump_route(3, 0, 0, nullptr);
        const auto d0 = Clock::now();
        std::vector<int32_t> rows;   // drafted: the tokens the MTP block has not caught up with
        // score=: the ids' log-probabilities from the logits the read left (or the checkpoint brought back)
        if (!r.rq.score.empty())
            lamina::program::print_logprobs(r.rq.score, r.lg.empty() ? nullptr : r.lg.data(), (int64_t) r.lg.size());
        // the next token: the prompt's last row's pick (the read's logits row, or row 0 for a snapshot's), then each
        // window's next
        int32_t nx = E.pick_next(sp, r.fresh > 0 ? r.last : 0, hist);
        // a token out: false when the answer ends there (finish set)
        auto emit = [&](int32_t t) {
            serve_print("T %d\n", t);
            ++r.produced;
            hist.push_back(t);
            if (const char* f = lamina::program::finish_of(
                    t == eos, in->stop.load(), r.produced >= max_new || E.pos() + kMaxT + 1 >= E.ctx - kMaxT)) {
                r.finish = f;
                return false;
            }
            return true;
        };
        while (true) {
            E.step_moves();
            if (nx < 0) {
                r.finish = proto::kFinishNonfinite;
                break;
            }
            if (!emit(nx)) break;
            const long long before = r.produced;
            if (E.drafts_on) {
                rows.push_back(nx);
                const int n = (int) std::min<long long>(drafts, max_new - r.produced);
                bool going = true;
                // (the window's history: the text before x, its first row's token)
                const Engine::Window w = E.drafted(rows, n, sp, hist.data(), (int64_t) hist.size() - 1,
                                                   [&](int32_t t, int) { return going = emit(t); });
                r.offered += (long long) w.drafts.size();
                r.kept += w.kept;
                if (!going) break;
                nx = w.next;
            } else {
                const int32_t one = nx;
                E.forward(&one, 1);
                nx = E.pick_next(sp, 0, hist);
            }
            if (r.produced / 128 != before / 128) E.plan_moves(E.move_budget, true);
            E.maybe_lend(r.produced);
        }
        if (std::strcmp(r.finish, proto::kFinishNonfinite) == 0) {   // the state holds the non-finite rows: not
                                                                     // continued
            E.state_reset();
            if (cache) cache->poison(0);   // (nor is anything else the cache holds: forgotten at the next request)
            lamina::program::log_nonfinite();
        } else {
            // the block caught up
            if (E.drafts_on && E.m->has_mtp && !rows.empty() && E.pos() >= (int64_t) rows.size())
                E.mtp_catch_up(rows.data(), (int64_t) rows.size(), E.pos() - (int64_t) rows.size());
            if (cache && E.pos() > r.noted)
                cache->set(r.noted, E.seq.data() + r.noted, E.pos() - r.noted);   // the answer's
        }
        r.decode_ms = ms_since(d0);
    }

    /// CACHE and DONE, then the work between requests: the slots' copies, the profile, the cache's spare
    void answer(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        E.trace_print("generation");
        const long long hits = E.hits - r.hits0, lookups = E.lookups - r.lookups0;
        if (cache) {
            cache->touch(0);
            cache->shed();
        }
        print_cache();
        lamina::program::print_done({r.produced, ids.size(), r.prompt_ms, r.decode_ms, r.finish, r.kept, r.offered,
                                     r.reuse, hits, lookups, (long long) r.fresh, 0});
        E.settle(false);
        const long long landed = (long long) (E.moves_landed - r.landed0);
        E.relax();
        const int queued = E.adapt ? E.plan_moves(512, true) : 0;
        E.save_profile(false);
        std::fprintf(stderr,
                     "lamina: expert copies: %d planned at the answer's start, %lld landed during it, %d planned "
                     "after it; MiB of VRAM free: %s\n",
                     r.moved_at_start, landed, queued, E.vram_free().c_str());
        lamina::program::print_request_line(ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                                            lamina::program::drafts_tail(r.kept, r.offered));
        if (cache) {
            cache->log_summary();
            cache->spare();
        }
    }

    int run() {
        serve_print("READY %lld stop\n", (long long) (E.ctx - kMaxT));
        print_cache();
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        // Ctrl+C in the console ends the engine as QUIT does, before any request queued (the running one stops at its
        // next token), then the exit work runs (the learned profile).  In-process the host handles it.
        lamina::program::ServeInput input(true);
        in = &input;
        for (;;) {
            std::string line;
            if (!in->next(line, [this] { return cache && cache->write_ahead(); })) return 0;
            if (line.empty()) continue;
            if (proto::has_fields(line, proto::kGen) || proto::has_fields(line, proto::kGenI)) {
                request(line);
            } else if (proto::has_fields(line, proto::kLend)) {
                lend(line, io.in_process);
            } else if (line == proto::kUnlend) {
                enc_back();
                serve_print("UNLENT\n");
            } else if (line == proto::kQuit) {
                in->quit();
            } else {
                serve_print("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> "
                            "<id,id,...>\n");
            }
        }
    }
};

/// The engine's command line (run_engine's parse: lamina-engine's flag names where they mean the same thing)
struct Args {
    std::string model, tokens, force, dump_full, emb_file;
    bool vision = false;
    int64_t max_ctx = 8192;
    int n_gen = 64, threads = 0;
    bool serve = false;
    double expert_vram = -1;
    std::string profile, profile_save;
    double save_every = 1.0;
    bool graphs = true;
    int prefill = 4096, prefill_min = 24, prefill_pass = 16384;
    double arena_pin = -1;             // --arena-pin: GiB pinned at most (-1: by the RAM, run())
    lamina::core::CacheOptions copt;   // the conversation cache's flags (the other paths')
    bool kv_grow = true;
    bool file_cache = true;   // the model file read through the OS file cache (--no-file-cache: past it)
    bool arena_place = false;
    bool ssd_keepalive = false;   // --ssd-keepalive: the Engram table's drive kept awake (PleReader::set_keepalive)
    std::string kv = "fp16";
    bool use_mtp = true;
    std::string dfly_path, dfly_flag = "--drafter";   // (the name the line gave it: --drafter or an earlier one)
    int drafts = 0;
    float spec_min_p = 0.f;
    int lookup = 16;
    int warm_ms = 500;
    int prefill_lend = 0;
    bool adapt = true;
    bool tier_doorbell = false;
    std::vector<int> tier_devs;
};

/// The command line into `o`, DFly's file read now (its config and the shard's header): 0, else the exit code
/// with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = 8192;   // (this path's read: a checkpoint at each multiple of 8,192 cells)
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
        else if (a == "--max-context") o.max_ctx = std::atoll(next());
        else if (a == "--tokens") o.tokens = next();
        else if (a == "--tokens-file") {   // (the last of --tokens and --tokens-file is the prompt)
            if (const std::string e = lamina::program::read_tokens_file(next(), o.tokens); !e.empty()) {
                std::fprintf(stderr, "lamina: %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--n") o.n_gen = std::atoi(next());
        else if (a == "--force") o.force = next();
        else if (a == "--dump-full-logits") o.dump_full = next();
        else if (a == "--cpu-threads" || a == "--pool-workers") o.threads = std::atoi(next());
        else if (a == "--serve") o.serve = true;
        else if (a == "--expert-vram") o.expert_vram = std::atof(next());
        else if (a == "--expert-profile") o.profile = next();
        else if (a == "--expert-profile-save") o.profile_save = next();
        else if (a == "--expert-profile-save-every") o.save_every = std::atof(next());
        else if (a == "--no-graph") o.graphs = false;
        else if (a == "--prefill") o.prefill = std::atoi(next());   // rows a prompt chunk (0: the decode's forwards)
        else if (a == "--prefill-min")
            o.prefill_min = std::atoi(next());                                // a shorter prompt part:
                                                                              // the decode's forwards
        else if (a == "--prefill-pass") o.prefill_pass = std::atoi(next());   // rows of a long part's chunks (0: none)
        else if (a == "--arena-pin") {   // GiB of the arena in pinned memory at most (auto: by the RAM)
            const std::string v = next();
            o.arena_pin = v == "auto" ? -1.0 : std::max(0.0, std::atof(v.c_str()));
        } else if (a == "--park-mib") o.copt.park_mib = std::max<int64_t>(0, std::atoll(next()));   // (its older name)
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else if (a == "--no-kv-grow") o.kv_grow = false;
        else if (a == "--file-cache") o.file_cache = true;
        else if (a == "--arena-place")
            o.arena_place = true;   // the pinned places timed, the CPU's experts in the fast ones
        else if (a == "--no-arena-place") o.arena_place = false;
        else if (a == "--no-file-cache") o.file_cache = false;
        else if (a == "--ssd-keepalive") o.ssd_keepalive = true;
        else if (a == "--no-ssd-keepalive") o.ssd_keepalive = false;
        else if (a == "--kv") o.kv = next();           // the sparse layers' K / V: fp16 or q8_0
        else if (a == "--no-mtp") o.use_mtp = false;   // the MTP block not loaded (no drafts)
        else if (a == "--drafter" || a == "--dfly" || a == "--mtp" || a == "--dspark") {
            // DFly2's drafts (the checkpoint's last shard) in place of the MTP block; --mtp N, a number, is the earlier
            // releases' --drafts-per-step, taken with a warning so their configs still start
            const std::string v = next();
            if (!lamina::is_drafter_flag(a, v)) {
                o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(v.c_str())));
                std::fprintf(stderr,
                             "lamina: --mtp %s is --drafts-per-step %s on this path (--drafter names a drafter "
                             "file)\n",
                             v.c_str(), v.c_str());
            } else {
                o.dfly_flag = a;
                o.dfly_path = v;
            }
        } else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (a == "--spec-min-p") o.spec_min_p = (float) std::atof(next());
        else if (a == "--spec-lookup") o.lookup = std::max(0, std::atoi(next()));   // prompt lookup's match (0: none)
        else if (a == "--warm-ms")
            o.warm_ms = std::max(0, std::atoi(next()));   // a request after a pause: the cards kept running
        else if (a == "--prefill-lend")
            o.prefill_lend = std::max(0, std::atoi(next()));   // the prompt buffers lent after N tokens
        else if (a == "--adapt-every")
            o.adapt = std::atoi(next()) != 0;                      // 0: the start's placement stays (Engine::adapt)
        else if (a == "--tier-doorbell") o.tier_doorbell = true;   // the tiers' shares queued behind doorbells
        else if (a == "--kv-grow") o.kv_grow = true;
        else if (a == "--vision") o.vision = true;    // pictures: GENI requests, --emb (the rows lamina-vision's)
        else if (a == "--emb") o.emb_file = next();   // generate mode: --tokens' pictures, a lamina-vision file
        else if (a == "--tier-gpus") {                // the expert tiers' GPUs (CUDA ordinals, the family switch's)
            for (const int32_t d : lamina::program::parse_ids(next())) o.tier_devs.push_back((int) d);
        } else {
            std::fprintf(stderr, "lamina: Hy4-flash's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "q8_0") {
        std::fprintf(stderr, "lamina: --kv takes fp16 or q8_0 on this path\n");
        return 2;
    }
    std::string err;
    if (!o.dfly_path.empty()) {   // DFly's file read now: its config and the shard's header
        if (const std::string e = lamina::drafter_mismatch(
                o.dfly_flag, o.dfly_path, lamina::DrafterKind::DFly2, "Hy4-flash",
                "DFly2, the tencent/Hy4-flash checkpoint's last shard with its config.json beside it (the model file's "
                "MTP block without one)");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
        lamina::hy4::DFlyConfig c;
        lamina::SafeTensors st;
        if (!lamina::hy4::read_dfly_config(std::filesystem::path(o.dfly_path).parent_path().string(), c, err) ||
            !st.open(o.dfly_path, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 2;
        }
    }
    return 0;
}

/// The engine's settings from the command line, then its buffers and caches (Engine::init): 0, else the exit
/// code with the reason on stderr
int configure(Engine& E, Model& m, const Args& o) {
    E.profile_path = o.profile;
    E.save_path = o.profile_save;
    E.save_every_min = o.save_every;
    E.use_graphs = o.graphs && E.trace < 3;
    E.elastic = o.kv_grow;
    E.kv_q8 = o.kv == "q8_0";
    E.drafts_on = (m.has_mtp || m.dfly.on) && o.drafts > 0;
    E.spec_min_p = o.spec_min_p;
    E.lookup_min = o.lookup;
    E.warm_ms = o.warm_ms;
    E.ssd_keepalive = o.ssd_keepalive;
    E.lend_after = o.prefill_lend;
    E.adapt = o.adapt;
    if (!o.adapt) E.move_at_start = E.move_budget = 0;
    E.tier_doorbell = o.tier_doorbell;
    if (o.lookup > 0)
        E.sfx =
            std::make_unique<lamina::spec::SuffixDrafter>(o.lookup, 32, (size_t) std::max<int64_t>(4096, o.max_ctx));
    E.vision = o.vision || !o.emb_file.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr,
                     "lamina: the model's vocabulary has no image pad token, so --vision has no cells to fill\n");
        return 2;
    }
    E.init(m, o.max_ctx, o.threads);
    E.snap_every = o.copt.every;
    return 0;
}

/// Generate mode: --tokens (with --emb's pictures) read, --n tokens greedy (--force's ids fed in their place),
/// the full logits (--dump-full-logits) and the run's numbers
int generate(Engine& E, const Model& m, Args& o) {
    if (o.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    std::vector<int32_t> prompt, forced;
    if (const std::string e =
            lamina::program::gen_inputs(o.tokens, o.force, m.g.n_vocab, E.ctx - kMaxT, prompt, forced, o.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    ImgReq ir;
    if (!o.emb_file.empty()) {
        if (const std::string ve =
                lamina::program::image_cells(o.emb_file, prompt, {m.image_pad, m.video_pad}, m.g.n_embd, {}, ir);
            !ve.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", ve.c_str());
            return 2;
        }
        E.img = &ir;
        E.mrope_set(&ir);
    }
    FILE* ff = o.dump_full.empty() ? nullptr : std::fopen(o.dump_full.c_str(), "wb");
    const auto t0 = Clock::now();
    const double tab_p = E.table_ms;
    const lamina::ngram::ReaderStats rs0 = E.reader.snapshot();
    E.dump_route(2, 0, 0, nullptr);
    const int last = E.feed(prompt.data(), (int64_t) prompt.size(), nullptr);
    E.img = nullptr;
    std::vector<float> lg;
    E.host_logits(last, lg);
    const double pp_ms = ms_since(t0);
    E.trace_print("the prompt");
    const double cpu0 = E.cpu_ms, tab0 = E.table_ms;
    {   // the Engram table's part of the prompt: its rows, those the row cache held, the drive's reads
        const lamina::ngram::ReaderStats rs = E.reader.snapshot();
        const uint64_t rows = rs.requests - rs0.requests, hits = rs.cache_hits - rs0.cache_hits;
        std::fprintf(stderr,
                     "lamina: the prompt's Engram table: %.1f ms, %llu rows (%.1f%% from the row cache), %llu reads "
                     "of the drive\n",
                     tab0 - tab_p, (unsigned long long) rows, rows ? 100.0 * (double) hits / (double) rows : 0.0,
                     (unsigned long long) (rs.reads - rs0.reads));
    }
    E.dump_route(3, 0, 0, nullptr);
    E.settle(false);
    if (E.move_at_start > 0) {
        const int q = E.plan_moves(E.move_at_start, false);
        std::fprintf(stderr, "lamina: %d expert copies queued at the answer's start\n", q);
    }
    const auto t1 = Clock::now();
    std::vector<int32_t> gen;
    int64_t offered = 0, kept = 0, windows = 0;
    if (E.drafts_on && forced.empty()) {   // drafted: windows of the token and the drafter's drafts, greedy
        const lamina::kernels::SamplerParams greedy = lamina::program::sampler_params({});
        std::vector<int32_t> rows;
        int32_t x = argmax_row(lg);
        while (true) {
            E.step_moves();
            if (x < 0) {
                std::fprintf(stderr, "lamina: non-finite logits after %zu tokens: generation ends\n", gen.size());
                break;
            }
            gen.push_back(x);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if ((int) gen.size() >= o.n_gen) break;
            rows.push_back(x);
            const int n = std::min(o.drafts, o.n_gen - (int) gen.size());
            const size_t before = gen.size();
            const Engine::Window w = E.drafted(rows, n, greedy, nullptr, 0, [&](int32_t t, int k) {
                gen.push_back(t);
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
            if (ff) E.host_logits(w.kept, lg);   // (the row x came from)
            if (gen.size() / 128 != before / 128) E.plan_moves(E.move_budget, true);
            E.maybe_lend((int64_t) gen.size());
        }
    } else {
        for (int i = 0; i < o.n_gen; ++i) {
            const int a = argmax_row(lg);
            gen.push_back(a);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if (i + 1 == o.n_gen) break;
            const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
            E.step_moves();
            E.forward(&nx, 1);
            E.host_logits(0, lg);
            if ((i + 1) % 128 == 0) E.plan_moves(E.move_budget, true);
        }
    }
    const double tg_ms = ms_since(t1);
    E.trace_print("generation");
    if (ff) std::fclose(ff);
    lamina::program::print_gen(gen);
    std::fprintf(stderr,
                 "lamina: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.2f tok/s); "
                 "the CPU's experts %.1f ms, the table %.1f ms while generating; VRAM hits %.1f%%\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), tg_ms,
                 gen.size() / (tg_ms / 1000.0), E.cpu_ms - cpu0, E.table_ms - tab0,
                 E.lookups ? 100.0 * (double) E.hits / (double) E.lookups : 0.0);
    for (const Engine::Gpu& gp : E.gpus)
        std::fprintf(stderr, "lamina: GPU %d, %s: %.1f%% of the routed entries\n", gp.dev, gp.name.c_str(),
                     E.lookups ? 100.0 * (double) gp.hits / (double) E.lookups : 0.0);
    std::fprintf(stderr, "lamina: MiB of VRAM free: %s\n", E.vram_free().c_str());
    if (windows > 0)
        std::fprintf(stderr,
                     "lamina: %lld windows (%lld looked up), %lld drafts offered, %lld kept (%.1f%%), %.2f tokens "
                     "a window\n",
                     (long long) windows, (long long) E.looked_windows, (long long) offered, (long long) kept,
                     offered ? 100.0 * (double) kept / (double) offered : 0.0, (double) gen.size() / (double) windows);
    E.save_profile(true);
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    std::string err;
    Model m;
    // --arena-pin auto: where a driver caps the pinned memory - Windows: WDDM gives each GPU half the RAM as shared
    // memory and cudaHostAlloc stops a few GiB short of it (~75 GiB of 159.56 here) - half the RAM less 7 GiB, in whole
    // GiB (72 here); elsewhere no cap (every block pinned)
    if (o.arena_pin < 0) {
#if defined(_WIN32)
        uint64_t total = 0;
        o.arena_pin = lamina::platform::total_ram(total)
                          ? std::max(0.0, std::floor((double) total / (double) (1ull << 30) / 2.0) - 7.0)
                          : 72.0;
#else
        o.arena_pin = 1e6;
#endif
    }
    // the tiers' peer copies with the main GPU, checked before the model fills them (a process of its own)
    if (!o.tier_devs.empty()) {
        std::vector<int> devs{0};
        (void) cudaGetDevice(&devs[0]);
        devs.insert(devs.end(), o.tier_devs.begin(), o.tier_devs.end());
        lamina::core::PeerLinks::get().check(devs);
    }
    if (!load(o.model, m, 8, o.arena_pin, o.use_mtp && o.dfly_path.empty(), o.file_cache, {o.profile_save, o.profile},
              o.serve, err) ||
        (!o.dfly_path.empty() && !load_dfly(o.dfly_path, m, err))) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    Engine E;
    if (const int rc = configure(E, m, o); rc != 0) return rc;
    Prompt P(E);   // its buffers before the slots take the GPUs' free memory
    // the MTP block kept up catches up over a chunk's rows at once: no passes past --prefill's
    const bool mtp_kept = E.drafts_on && m.has_mtp;
    size_t free0 = 0, free1 = 0, total = 0;
    CK(lamina::core::device_mem_info(&free0, &total));
    // Where the main GPU's VRAM past its reserve does not hold a chunk's buffers, fewer rows, down to 512, then none
    // (prompts through the decode's forwards): measured with the main GPU streaming the experts no GPU holds, 912 MiB
    // at 512 rows, 1,452 at 2,048, 2,166 at 4,096 (~0.35 MiB a row beside ~730)
    int prefill = o.prefill;
    {
        const auto need = [](int rows) { return ((size_t) 768 << 20) + (size_t) rows * ((size_t) 368 << 10); };
        const size_t room = free0 > E.kReserve ? free0 - E.kReserve : 0;
        while (prefill > 0 && need(prefill) > room) prefill = prefill > 512 ? prefill / 2 : 0;
        if (prefill != o.prefill)
            std::fprintf(
                stderr, "lamina: prompts %s: the main GPU has %.0f MiB past its reserve\n",
                prefill > 0
                    ? ("in chunks of " + std::to_string(prefill) + " rows, not " + std::to_string(o.prefill)).c_str()
                    : "through the decode's forwards",
                (double) room / (double) (1 << 20));
    }
    if (prefill > 0 && P.init(prefill, o.tier_devs, mtp_kept ? 0 : o.prefill_pass)) {
        E.prompt = &P;
        E.chunk_cap = P.cap;
        E.pass_cap = P.pass;
        E.chunk_min = std::max(1, o.prefill_min);
        CK(lamina::core::device_mem_info(&free1, &total));
        std::fprintf(stderr, "lamina: the prompt path's buffers take %.0f MiB of the main GPU\n",
                     (double) (free0 > free1 ? free0 - free1 : 0) / (double) (1 << 20));
    }
    E.place_slots(o.expert_vram, o.tier_devs);
    E.warm_streams();
    if (o.arena_place) {
        const char* dry = std::getenv("LAMINA_ARENA_PLACE_DRY");
        E.place_arena(dry != nullptr && std::atoi(dry) != 0);
    }
    if (o.serve) {
        Serve sv(E, m.eos, o.drafts, o.copt);
        const int rc = sv.run();
        E.save_profile(true);
        return rc;
    }
    return generate(E, m, o);
}

}   // namespace lamina::hy4

int lamina::hy4::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::hy4::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
