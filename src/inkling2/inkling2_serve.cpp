// src/inkling2/inkling2_serve.cpp - the Inkling 2 engine's drafts (Drafts, run_windows), its protocol (--serve: Serve,
// its conversation cache) and its command line (run_engine: the parse, the load, the setup, generate mode);
// lamina::inkling2::run and check_args (lamina/inkling2/engine.hpp).
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/spec/accept_drafts.hpp"

#include <algorithm>

using lamina::program::serve_print;

namespace lamina::inkling2 {

/// A comma list's entries (an empty list: none)
std::vector<std::string> split_list(const std::string& list) {
    std::vector<std::string> v;
    if (list.empty()) return v;
    size_t a = 0;
    for (;;) {
        const size_t c = list.find(',', a);
        v.push_back(list.substr(a, c == std::string::npos ? std::string::npos : c - a));
        if (c == std::string::npos) break;
        a = c + 1;
    }
    return v;
}
/// Entry `at` of a comma list, taken out of it ("" where the list is shorter)
std::string list_take(std::string& list, size_t at) {
    std::vector<std::string> v = split_list(list);
    std::string its;
    if (at < v.size()) {
        its = v[at];
        v.erase(v.begin() + (std::ptrdiff_t) at);
    }
    list.clear();
    for (size_t i = 0; i < v.size(); ++i) list += (i ? "," : "") + v[i];
    return its;
}

using lamina::program::argmax_row;

// ------------------------------------------------------------------------------------------------ drafts
/// A window's drafts: the tokens that may follow x, the token the state does not hold yet.  Prompt lookup
/// (--spec-lookup N, lamina/spec/suffix_drafter.hpp): where the text's last N tokens or more occurred before, the
/// tokens that followed them there.
struct Drafts {
    Engine* E = nullptr;   // with a drafter: its drafts where the lookup has none
    int per_step = 0;      // the drafter's drafts a window at most (--drafts-per-step)
    float min_p = 0.f;     // while their joint probability under its head stays at or above this (--spec-min-p)
    int lookup = 0;        // prompt lookup's shortest match (0: none)
    // LAMINA_INK_WINDOW=N (a test's): every window N drafts that are the token itself, so a window of N + 1 rows is
    // timed at any context (its drafts stay only where the text repeats a token)
    int fake = std::getenv("LAMINA_INK_WINDOW") ? std::max(0, std::atoi(std::getenv("LAMINA_INK_WINDOW"))) : 0;
    std::unique_ptr<lamina::spec::SuffixDrafter> sfx;
    size_t sfx_ok = 0;   // the lookup's history is the state's tokens, its first sfx_ok of them right
    // a run's count: windows, those with drafts, those from the lookup, the drafts offered and kept
    long long windows = 0, drafted = 0, looked = 0, offered = 0, kept = 0;
    bool spark = false;   // the last drafts are the drafter's
    bool on() const { return lookup > 0 || fake > 0 || (E != nullptr && per_step > 0); }
    void init(int lookup_min, int64_t ctx) {
        lookup = lookup_min;
        if (lookup > 0)
            sfx = std::make_unique<lamina::spec::SuffixDrafter>(lookup, 32, (size_t) std::max<int64_t>(4096, ctx));
    }
    long long blocks0 = 0;
    double ms0 = 0;
    void begin() {
        windows = drafted = looked = offered = kept = 0;
        if (E != nullptr) {
            blocks0 = E->sp_blocks;
            ms0 = E->sp_ms;
        }
    }
    /// Up to `n` drafts after x, which follows `seq` (the state's tokens)
    std::vector<int32_t> propose(const std::vector<int32_t>& seq, int32_t x, int n) {
        std::vector<int32_t> out;
        ++windows;
        spark = false;
        if (fake > 0) {
            out.assign((size_t) std::min(n, fake), x);
            offered += (long long) out.size();
            return out;
        }
        if (n <= 0) return out;
        if (sfx) {
            sfx->sync(seq.data(), seq.size(), sfx_ok);   // (seq's tokens before sfx_ok are the ones it was given)
            sfx->append(x);                              // not in the state yet: the next call takes it out
            out.resize((size_t) n);
            out.resize((size_t) std::max(0, sfx->propose(n, out.data())));
            if (!out.empty()) {
                ++drafted;
                ++looked;
                offered += (long long) out.size();
                return out;
            }
        }
        if (E != nullptr && per_step > 0) {
            out = E->spark_draft(x, std::min(n, per_step), min_p);
            if (!out.empty()) {
                ++drafted;
                offered += (long long) out.size();
                spark = true;
            }
        }
        return out;
    }
    /// The state's tokens are another text from `from` on (a request's start)
    void rewound(size_t from) { sfx_ok = std::min(sfx_ok, from); }
    std::string summary() const {
        if (!on() || windows == 0) return {};
        char b[300];
        int at = std::snprintf(b, sizeof b,
                               "; %lld windows, %lld with drafts (%lld from the prompt lookup), %lld of %lld "
                               "drafts kept",
                               windows, drafted, looked, kept, offered);
        if (E != nullptr && E->sp_blocks > blocks0)
            std::snprintf(b + at, sizeof b - (size_t) at, ", %lld blocks of the drafter at %.2f ms",
                          E->sp_blocks - blocks0, (E->sp_ms - ms0) / (double) (E->sp_blocks - blocks0));
        return b;
    }
};

/// A run of windows after a prompt's read: the first token from the logits the read left, then each window the last
/// token and its drafts, every row's token picked by the request's sampler and a draft kept while it is the token
/// picked.  `emit(token)` takes each token in order: false, and the token ends the run (it stays out of the state).
/// `seq`: the state's tokens, appended to as rows stay (`stays` is told each); `hist`: the penalties' history, the
/// prompt's text and every token emitted.  `fixed` (a test's): the run's tokens are these whatever the sampler picks,
/// so two settings' windows are timed along one text.  Returns "" where emit ended it, else why it ended: "nonfinite"
/// (the state holds the row), "length" (no cells left, or the fixed text's end).
template <class Emit>
const char* run_windows(Engine& E, Drafts& dr, std::vector<int32_t>& seq, std::vector<int32_t>& hist, long long max_new,
                        Emit&& emit, const std::function<void(int32_t)>& stays,
                        const std::vector<int32_t>* fixed = nullptr) {
    int32_t picks[kMaxT];
    long long produced = 0;
    auto the_text = [&](int rows) {   // row t's token is the text's token `produced + t`
        if (fixed == nullptr) return;
        for (int t = 0; t < rows; ++t)
            picks[t] = produced + t < (long long) fixed->size() ? (*fixed)[(size_t) (produced + t)] : -2;
    };
    E.pick(1, E.pos(), hist.data(), (int64_t) hist.size(), nullptr, picks);
    the_text(1);
    int32_t x = picks[0];
    for (;;) {
        if (x == -2) return proto::kFinishLength;
        if (x < 0) return proto::kFinishNonfinite;
        ++produced;
        hist.push_back(x);
        if (!emit(x)) return "";
        // the window: x and the drafts the run has room for
        const int room =
            (int) std::min<long long>({(long long) kMaxT - 1, max_new - produced, (long long) (E.ctx - E.pos() - 1)});
        std::vector<int32_t> win{x};
        const std::vector<int32_t> drafts = dr.on() ? dr.propose(seq, x, room) : std::vector<int32_t>();
        win.insert(win.end(), drafts.begin(), drafts.end());
        const int T = (int) win.size();
        const int64_t p0 = E.pos();
        if (!E.forward(win.data(), T, T, true)) return proto::kFinishLength;
        E.pick(T, p0 + 1, hist.data(), (int64_t) hist.size() - 1, win.data(), picks);   // (the tail: the text before x)
        the_text(T);
        seq.push_back(x);
        if (stays) stays(x);
        static FILE* dump = [] {   // (LAMINA_INK_DRAFT_DUMP: a test's - a sampled request's drafter drafts, one a line:
            // its step, its probability under the drafter, the row's draw, the temperature, whether the row picked it)
            const char* f = std::getenv("LAMINA_INK_DRAFT_DUMP");
            return f != nullptr ? std::fopen(f, "a") : nullptr;
        }();
        if (dump != nullptr && dr.spark && !E.smp.greedy && fixed == nullptr) {
            bool all = true;   // (every draft of the chain: whether it and those before it were picked)
            for (int k = 0; k < (int) drafts.size(); ++k) {
                const bool hit = all && picks[k] == drafts[(size_t) k];
                all = hit;
                std::fprintf(dump, "%d %.6g %.6g %.4g %d\n", k, E.sp_q[k],
                             lamina::kernels::philox_uniform(E.smp.seed, (uint64_t) (p0 + 1 + k)), E.smp.temperature,
                             hit ? 1 : 0);
            }
            std::fflush(dump);
        }
        // a draft that is its row's pick: emitted, and its row gives the next one (a non-finite row's -1 is next: the
        // run ends on it)
        const lamina::spec::Accepted a = lamina::spec::accept_drafts(picks, drafts, [&](int32_t t, int) {
            ++produced;
            hist.push_back(t);
            if (!emit(t)) return false;
            seq.push_back(t);
            if (stays) stays(t);
            return true;
        });
        dr.kept += a.kept;
        E.keep(1 + a.kept - (a.stopped ? 1 : 0));   // (x's row, and the kept drafts' but one that ended the answer)
        if (a.stopped) return "";
        x = a.next;
    }
}

// ------------------------------------------------------------------------------------------------ serve
/// --serve's prompt cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the conversation's end, one of its checkpoints, or a conversation
/// another request replaced, parked in RAM with the full visits' cells.
using CacheOpts = lamina::core::CacheOptions;   // (its tail_role unused: no turn checkpoint here)

/// The engine's state behind the cache's policy
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const CacheOpts& o) : SequenceCache(o, e.state_bytes()), E(e) {}
    ~Cache() override { E.snap_wait(); }   // (no copy still on its way to a buffer the cache frees)

protected:
    bool state_save(int64_t, void* host, bool filled) override {
        if (filled) return true;   // the engine's image is on its way (Engine::snap_state)
        E.snap_wait();             // (the buffer may be one an image's copy is still landing in)
        return E.state_copy(static_cast<uint8_t*>(host), true);
    }
    bool state_load(int64_t pos, const void* host) override {
        E.snap_wait();
        if (!E.live_cells(pos)) return false;   // (the live one, parked in its lot just now, goes on all the same)
        const auto t0 = Clock::now();
        const bool from_image = E.image_load(pos, static_cast<const uint8_t*>(host));
        if (!from_image && !E.state_copy(const_cast<uint8_t*>(static_cast<const uint8_t*>(host)), false)) return false;
        if (E.stage_log)
            std::fprintf(stderr, "lamina: the state at %lld from %s in %.1f ms\n", (long long) pos,
                         from_image ? "its lot's image" : "its buffer", ms_since(t0));
        E.cards_rewind(pos);
        E.n_pos = pos;
        return true;
    }
    void state_zero() override { E.reset(); }
    uint64_t kv_bytes(int64_t cells) const override { return E.kv_bytes(cells); }
    void kv_drop(const uint8_t* host) override { E.parked_drop(host); }
    void kv_take(const uint8_t* host) override { E.taking = host; }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return E.kv_copy(cells, held, host, to_host);
    }
    // the disk tier: the live sequence's cells a range at a time, from the cell cards and the layers' cards
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        E.snap_wait();
        return E.kv_range(lo, hi, held, host, to_host);
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.kv_pack(lo, hi, copy, held, out);
    }
    void kv_settle() override {
        E.snap_wait();   // (an image's copy into a checkpoint buffer)
        E.homes_sync();
    }
    bool kv_complete(const uint8_t* host) override {
        E.parked_settle(host);   // (a parked copy's cells still in its lot or on the cell cards)
        return true;
    }
    uint64_t kv_in_ram(const uint8_t* host, uint64_t bytes) const override { return E.parked_in_ram(host, bytes); }
};

/// lamina's engine protocol, one request at a time: GEN <max_new> [key=value ...] <ids> -> RESUME (the tokens the
/// state already held), PP lines while the prompt is read, a T line a token, CACHE (the cache's state), DONE; STOP ends
/// a request at its next step, QUIT the loop.
struct Serve {
    Engine& E;
    int32_t eos = -1;
    lamina::program::ServeInput* in = nullptr;   // run()'s input lines, while it runs
    CacheOpts copt;
    std::unique_ptr<Cache> cache;       // null: off
    std::vector<int32_t> live;          // the tokens the state holds
    std::vector<int32_t> prev_prompt;   // the last request's prompt: where the next one leaves it

    Drafts& dr;

    Serve(Engine& e, int32_t eos_id, const CacheOpts& co, Drafts& d) : E(e), eos(eos_id), copt(co), dr(d) {
        if (E.snap == nullptr) {
            std::fprintf(stderr,
                         "lamina serve: prompt cache: off (the held conversation continues when a request extends "
                         "it)\n");
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->keep_ends = true;      // (and a turn's end: it stays when the next prompt's comes)
        // (a conversation that comes back finds its memory in Engine::kv_copy: its own lot's, or the live lot's as it
        // is written - mapped here it would be the lot's the live sequence is in before the return)
        cache->ensure_kv = [this](int64_t cells) { return cells <= E.ctx; };
        char per_token[64];
        std::snprintf(per_token, sizeof per_token, " (%.1f KiB a token)", (double) E.kv_bytes(1) / 1024.0);
        cache->open(copt, "", per_token);
    }

    // The server's image encoder runs in this process and, where the server has it borrow (its "vision" section's
    // "lend"), holds no VRAM of its own between pictures: for a new picture it asks for memory of the engine's card,
    // mapped here from the spare chunks and the VRAM free above the reserve, else from the experts (those in RAM
    // give way, as to the cells); given back, the experts take it again.
    std::unique_ptr<lamina::core::VmmRange> enc_vm;
    void enc_back() {
        if (!enc_vm) return;
        CK(cudaDeviceSynchronize());   // the encoder's last kernels
        give_back(*enc_vm);
        enc_vm.reset();
    }
    /// A loan's chunks to the experts (in RAM: they take what they find), the rest to the driver
    void give_back(lamina::core::VmmRange& vm) {
        E.spare.unmap_from(vm, 0, vm.chunks());
        E.place();
        E.spare.release_all();
    }
    void lend(const std::string& line, bool in_process) {
        long long dev = -1;
        unsigned long long bytes = 0;
        std::string why;
        const int64_t before = E.n_held;
        if (std::sscanf(line.c_str() + 5, "%lld %llu", &dev, &bytes) != 2 || bytes == 0) {
            why = "expected LEND <device> <bytes>";
        } else if (!in_process) {
            why = "a loan is memory of the engine's own process";
        } else if (enc_vm) {
            why = "a loan is out already";
        } else if (dev != E.main_dev) {
            why = "Inkling 2's engine lends on its own GPU alone (GPU " + std::to_string(E.main_dev) + ")";
        } else if (!lamina::core::vmm_available()) {
            why = "this driver has no CUDA virtual memory";
        } else {
            CK(cudaStreamSynchronize(E.st));
            auto vm = std::make_unique<lamina::core::VmmRange>();
            if (!vm->reserve(bytes)) {
                why = "no address range of " + std::to_string(bytes >> 20) + " MiB";
            } else if (!E.chunks_room(vm->chunks())) {
                why = "the GPU cannot spare " + std::to_string(bytes >> 20) + " MiB";
            } else if (vm->map_range(0, vm->chunks(), [&] { return E.spare.take(); })) {
                enc_vm = std::move(vm);
            } else {
                give_back(*vm);
                why = "the GPU has no " + std::to_string(bytes >> 20) + " MiB to map";
            }
        }
        if (why.empty()) {
            const long long out = (long long) (before - E.n_held);
            serve_print("LENT %llu %llu %lld %lld\n", (unsigned long long) (uintptr_t) enc_vm->base(),
                        (unsigned long long) enc_vm->chunks() * lamina::core::vmm_granularity(), out, out);
        } else {
            serve_print("ERR no loan: %s\n", why.c_str());
        }
    }

    /// The CACHE line (the server's Conversation cache card): at READY, then after each request before its DONE.
    void print_cache() {
        if (!cache) return;
        serve_print("%s\n", cache->cache_line().c_str());
    }

    /// A GEN or GENI request through its steps (request()): what it asked (the ids, the sampler, the pictures' rows),
    /// where its state continues from, what the read leaves for the decode, the answer's counts
    struct Request {
        lamina::program::GenRequest rq;   // max_new, the sampler's keys, img_keys, GENI's file, the ids
        ImgReq ir;
        size_t reuse = 0;
        double begin_ms = 0.0;   // the cache's own work: a conversation parked or taken back (the prompt's time has it)
        int64_t fresh = 0;       // the prompt's tokens past `reuse`
        int64_t done = 0;        // of them read
        double prompt_ms = 0.0;
        long long produced = 0;
        const char* finish = proto::kFinishLength;
        double decode_ms = 0.0;
    };

    void request(const std::string& line, bool geni) {
        if (enc_vm) {   // a request while a loan is out: the chunks come back first
            std::fprintf(stderr, "lamina: a request came while the image encoder's loan was out: taken back\n");
            enc_back();
        }
        Request r;
        if (!parse(line, geni, r)) return;
        struct Pictures {   // the engine reads this request's rows until it ends
            Engine& e;
            ~Pictures() { e.img = nullptr; }
        } pictures{E};
        E.img = geni ? &r.ir : nullptr;
        in->start_request();
        // (cells on cards, a split's card, the first card's own lock: their clocks, where locked for a request, until
        // it ends - a cell card that holds none sleeps meanwhile: card_lock)
        if (E.lo > 0 || E.sat || E.main_locked) E.clocks.hold();
        struct Release {
            Engine& e;
            ~Release() { e.clocks.release_after(e.clocks_hold); }
        } release{E};
        resume(r);
        if (!read(r)) return;
        decode(r);
        answer(r);
    }

    /// The line into `r` and its pictures' rows: false, the ERR line sent, where the line or a picture is bad
    bool parse(const std::string& line, bool geni, Request& r) {
        const Geometry& g = E.m->g;
        std::string bad = lamina::program::parse_gen(line.c_str() + (geni ? 5 : 4), geni, r.rq);
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, g.n_vocab, E.ctx);
        if (bad.empty()) (void) E.sampling(r.rq.smp, bad);   // the request's chain (decode's)
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        std::vector<int32_t>& ids = r.rq.ids;
        const std::vector<uint64_t>& img_keys = r.rq.img_keys;
        const std::string& emb = r.rq.emb;
        if (geni) {
            if (!E.vision) {
                serve_print("ERR this engine was started without --vision\n");
                return false;
            }
            if (const std::string ve =
                    lamina::program::image_cells(emb, ids, {E.m->image_pad}, g.n_embd, img_keys, r.ir);
                !ve.empty()) {
                serve_print("ERR %s\n", ve.c_str());
                return false;
            }
        }
        return true;
    }

    /// What the state continues from: with the cache the longest start of the prompt it holds (the
    /// conversation's end, a checkpoint of it, a conversation parked in RAM), the engine's state set there; without
    /// it the held sequence where the prompt extends it (the windows' state cannot step back)
    void resume(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        if (cache) {
            const auto tb = Clock::now();
            E.snap_wait();   // (the last request's checkpoints are in their
                             // buffers before the cache moves or frees any)
            ++E.req_n;       // (a parked conversation's age: what it gives way to)
            const int64_t held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), {});
            r.reuse = (size_t) std::max<int64_t>(0, held);
            if (r.reuse == ids.size() && !E.logits_held) {   // (a whole prompt without its logits: read again)
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                E.reset();
                r.reuse = 0;
            }
            r.begin_ms = ms_since(tb);
        } else {
            size_t common = 0;
            while (common < live.size() && common < ids.size() && live[common] == ids[common]) ++common;
            if (common > 0 && common == live.size() && common < ids.size()) r.reuse = common;
            else E.reset();
        }
        {   // (the lookup's history follows the state's tokens: right as far as the last ones go on in these)
            size_t same = 0;
            while (same < live.size() && same < r.reuse && live[same] == ids[same]) ++same;
            dr.rewound(same);
            if (same != live.size() || r.reuse != live.size())
                E.spark_cut((int64_t) same);   // (else the state goes on as it is)
        }
        live.assign(ids.begin(), ids.begin() + (long) r.reuse);
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
    }

    /// The prompt past `r.reuse` with the cache's checkpoints (its marks, a long prompt's periodic ones, its end's):
    /// false where the read ended the request (a STOP, or no VRAM for the cells), DONE sent
    bool read(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        // The cache's checkpoints are taken as the read passes them: at its marks, and in a long prompt at a chunk's
        // end once --prompt-cache-every cells came since the last; the prompt's end is one with the logits its read
        // left. A mark is taken inside its chunk into a pinned buffer of its own (Engine::MarkTake: the visits write
        // their parts as the chunk passes it), else a chunk ends there and it is an image on the device as a chunk's
        // end is (sent to the cache's buffer behind the run) - but the one before the last message, which is left out
        // then: a chunk that ends there costs an appending client's ~2K-token turn ~80 ms.  The ones inside chunks go
        // into the cache in order as the read passes them.
        int64_t optional = 0;
        std::vector<int64_t> marks, part_marks;
        if (cache) marks = checkpoint_marks(*E.m, prev_prompt, ids, (int64_t) r.reuse, optional);
        if (E.stage_log) {
            std::string at;
            for (const int64_t mk : marks) at += " " + std::to_string(mk) + (mk == optional ? "?" : "");
            std::fprintf(stderr, "lamina: marks: %zu of a prompt of %zu tokens, %zu held:%s\n", marks.size(),
                         ids.size(), r.reuse, at.empty() ? " none" : at.c_str());
        }
        for (const int64_t at : marks) part_marks.push_back(at - (int64_t) r.reuse);
        const int64_t rows = E.prefill > 0 ? E.prefill : kMaxT;
        const int64_t every = std::max<int64_t>(1, copt.every / rows) * rows;
        int64_t noted = (int64_t) r.reuse, saved = (int64_t) r.reuse;   // the cache has the tokens up to `noted`
        auto note = [&](int64_t upto) {
            if (!cache || upto <= noted) return;
            cache->set(noted, ids.data() + noted, upto - noted);
            noted = upto;
        };
        struct Inside {   // a checkpoint inside a chunk: its place, its buffer
            int64_t pos;
            void* host;
        };
        std::vector<Inside> inside;   // those the cache does not hold yet
        std::vector<int64_t> off;     // the marks no chunk ends at: inside one, or left out
        const Engine::MarkTake take = [&](int64_t d, uint8_t*& host) {
            const int64_t here = (int64_t) r.reuse + d;
            void* const h = cache->prepare_more();
            if (h == nullptr && here != optional) return 0;
            off.push_back(here);
            if (h == nullptr) return -1;
            inside.push_back({here, h});
            host = static_cast<uint8_t*>(h);
            return 1;
        };
        auto take_inside = [&](int64_t upto) {   // the ones the read has passed, into the cache
            while (!inside.empty() && inside.front().pos <= upto) {
                const Inside k = inside.front();
                inside.erase(inside.begin());
                if (E.mark_lost(k.host)) continue;   // (its buffer goes back with prepare()'s)
                note(k.pos);
                saved = k.pos;
                cache->checkpoint(k.pos, k.host);
            }
        };
        auto checkpoint = [&](int64_t here, bool end) {   // of the state the queued work leaves
            note(here);
            saved = here;
            bool pageable = false;
            // (a pinned one beside those of the checkpoints inside chunks still to come: prepare() would take theirs)
            void* const h = inside.empty() ? cache->prepare(&pageable, end) : cache->prepare_more();
            if (h == nullptr) {
                if (!end) cache->checkpoint(here);   // (copied now; an end without a buffer keeps no logits: none)
            } else if (E.snap_state(static_cast<uint8_t*>(h), !pageable, end, here)) {
                cache->checkpoint(here, h, end);
            }
        };
        auto last_pp = Clock::now();
        // (a checkpoint follows the part's first d tokens at a chunk's end: at a mark no chunk takes, or `every` tokens
        // past the last one where no mark comes within a chunk)
        const std::function<bool(int64_t)> settles = [&](int64_t d) {
            if (!cache || d >= (int64_t) r.fresh) return false;
            const int64_t here = (int64_t) r.reuse + d;
            const auto next = std::lower_bound(marks.begin(), marks.end(), here);
            const bool mark =
                next != marks.end() && *next == here && std::find(off.begin(), off.end(), here) == off.end();
            return mark ||
                   (here - saved >= every && (next != marks.end() ? *next : (int64_t) ids.size()) - here >= rows);
        };
        const int fed = E.feed(
            ids.data() + r.reuse, r.fresh,
            [&](int64_t d) {
                r.done = d;
                if (cache) take_inside((int64_t) r.reuse + r.done);
                if (settles(r.done)) checkpoint((int64_t) r.reuse + r.done, false);
                if (r.done == r.fresh || ms_since(last_pp) > 250) {
                    serve_print("PP %lld %lld %.0f %.1f\n", (long long) r.done, (long long) r.fresh, ms_since(t0),
                                (double) r.done / std::max(1e-9, ms_since(t0) / 1000.0));
                    last_pp = Clock::now();
                }
                return !in->stop.load();
            },
            &part_marks, cache ? &take : nullptr, &settles);
        E.prof_print("the prompt");
        note((int64_t) r.reuse + r.done);
        live.insert(live.end(), ids.begin() + (long) r.reuse, ids.begin() + (long) r.reuse + (long) r.done);
        r.prompt_ms = r.begin_ms + ms_since(t0);
        if (fed < 0) {
            if (fed == -2)
                std::fprintf(stderr, "lamina: no VRAM for the prompt's cells past %lld tokens\n", (long long) E.pos());
            if (cache) {
                E.snap_wait();
                cache->shed();
            }
            print_cache();
            lamina::program::print_done({0, ids.size(), r.prompt_ms, 0.0,
                                         fed == -1 ? proto::kFinishCancel : proto::kFinishLength, 0, 0, r.reuse, 0, 0,
                                         (long long) r.done, 0});
            if (cache) cache->spare();
            E.relax();
            return false;
        }
        // the prompt's end, before the first decode step moves the state (not after a read of one token - a stopped
        // answer going on: the conversation keeps the end of the prompt it was asked with); its logits are the read's,
        // or the ones a prompt's end brought back
        if (cache && r.fresh > 1) checkpoint((int64_t) ids.size(), true);
        return true;
    }

    /// The answer's tokens (T lines) in windows of a token and its drafts, to its finish
    void decode(Request& r) {
        const long long max_new = r.rq.max_new;
        const std::vector<int32_t>& ids = r.rq.ids;
        dr.begin();
        std::vector<int32_t> hist;   // the penalties' history: the prompt's text (not a picture's cells)
        for (const int32_t t : ids)
            if (t >= 0) hist.push_back(t);
        if (!r.rq.score.empty()) {   // score=: the ids' log-probabilities from the logits the read left (row 0)
            std::vector<float> row;
            E.host_logits(0, row);
            lamina::program::print_logprobs(r.rq.score, row.data(), (int64_t) row.size());
        }
        const auto d0 = Clock::now();
        const char* const why = run_windows(
            E, dr, live, hist, max_new,
            [&](int32_t t) {
                serve_print("T %d\n", t);
                ++r.produced;
                if (const char* f = lamina::program::finish_of(t == eos, in->stop.load(), r.produced >= max_new)) {
                    r.finish = f;
                    return false;
                }
                return true;
            },
            [&](int32_t t) {
                if (cache) cache->append(0, t);
            });
        if (*why)
            r.finish = why;                                          // "nonfinite", or "length": the context's
                                                                     // end, or no VRAM for more cells
        if (std::strcmp(r.finish, proto::kFinishNonfinite) == 0) {   // the state holds the non-finite rows: not
                                                                     // continued
            live.clear();
            if (cache) cache->poison(0);   // (nor is anything else the cache holds: forgotten at the next request)
            std::fprintf(stderr,
                         "lamina serve: non-finite logits: the request ends, and the next one reads its prompt from "
                         "the start\n");
        }
        r.decode_ms = ms_since(d0);
        E.prof_print("generation");
    }

    /// CACHE and DONE, the request's line, the cache's summary
    void answer(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        if (cache) {
            cache->touch(0);
            E.snap_wait();   // (shed may free a buffer)
            cache->shed();
        }
        print_cache();
        lamina::program::print_done({r.produced, ids.size(), r.prompt_ms, r.decode_ms, r.finish, dr.kept, dr.offered,
                                     r.reuse, 0, 0, (long long) r.fresh, 0});
        lamina::program::print_request_line(ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                                            dr.summary() + E.ram_summary() + "; MiB of VRAM free: " + E.vram_free());
        if (cache) {
            std::fprintf(stderr, "lamina serve: prompt cache: %s\n", cache->summary().c_str());
            cache->spare();
        }
        E.relax();
    }

    int run() {
        print_cache();
        serve_print("READY %lld stop\n", (long long) E.ctx);
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        // Ctrl+C in the console ends the engine as QUIT does, before any request queued (the running one stops at its
        // next token).  In-process the host handles it.
        lamina::program::ServeInput input(true);
        in = &input;
        for (;;) {
            std::string line;
            if (!in->next(line, [this] { return cache && cache->write_ahead(); })) return 0;
            if (line.empty()) continue;
            if (proto::has_fields(line, proto::kGen)) {
                request(line, false);
            } else if (proto::has_fields(line, proto::kGenI)) {
                request(line, true);
            } else if (proto::has_fields(line, proto::kLend)) {
                lend(line, io.in_process);
            } else if (line == proto::kUnlend) {
                enc_back();
                serve_print("UNLENT\n");
            } else if (line == proto::kQuit) {
                in->quit();
            } else {
                serve_print(
                    "ERR expected: GEN <max_new> [key=value ...] <id,id,...>, or GENI <max_new> [key=value ...] "
                    "<file> <id,id,...>\n");
            }
        }
    }
};

/// The engine's command line (run_engine's parse: lamina-engine's flag names where they mean the same thing)
struct Args {
    std::string model, tokens, force, dump_full, emb_file, kv = "fp16";
    bool vision = false;
    int64_t max_ctx = 0;
    int n_gen = 64, threads = 8;
    bool serve = false, file_cache = true, kv_grow = true, graphs = true;
    int prefill = 1024, prefill_max = -1, park_vram = -1;
    std::optional<uint64_t> reserve;
    std::string cell_gpus, cell_clocks, cell_keep, layer_split, split_clocks, main_clocks;
    int expert_gpu = -1;
    int64_t split_keep = -1;
    double clocks_hold = 1.0;
    int64_t main_cells = 0, cell_spread = 0;
    int64_t split_back = 0;
    int lookup = 16, drafts = -1, cpu_threads = 0;
    uint64_t expert_vram = 0;
    std::string expert_profile, expert_save;
    double expert_save_every = 1.0;
    float spec_min_p = 0.5f;
    std::string dspark, dspark_flag = "--drafter";   // (the name the line gave it: --drafter or an earlier one)
    int64_t dspark_reach = -1;                       // (not set: 131,072 cells, 32,768 with
                                                     // experts in RAM, no more than a set context)
    lamina::program::Sampling gen_smp;               // generate mode's sampling (greedy)
    CacheOpts copt;
    int split_dev = -1, split_a = 0, split_b = -1;   // --layer-split DEV:A-B
};

/// The command line into `o`: 0, else the exit code with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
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
        else if (a == "--no-graph") o.graphs = false;   // every launch issued each forward
        else if (a == "--prefill")
            o.prefill = std::max(0, std::atoi(next()));   // rows a prompt chunk (0: the decode's forwards)
        else if (a == "--prefill-max")
            o.prefill_max = std::max(0, std::atoi(next()));   // rows it grows to while VRAM is free
        else if (a == "--park-vram")
            o.park_vram = std::atoi(next()) != 0;   // a parked conversation's cells left in place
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
        else if (a == "--serve") o.serve = true;
        else if (a == "--vision") o.vision = true;    // pictures: GENI requests (their rows the image encoder's)
        else if (a == "--emb") o.emb_file = next();   // generate mode: --tokens' pictures, a file of the encoder's rows
        else if (a == "--kv") o.kv = next();          // the cells: fp16 or q8_0
        else if (a == "--kv-grow") o.kv_grow = true;
        else if (a == "--no-kv-grow") o.kv_grow = false;   // the full visits' cells allocated whole at the start
        else if (a == "--file-cache") o.file_cache = true;
        else if (a == "--no-file-cache") o.file_cache = false;   // the model file read past the OS file cache
        else if (a == "--load-threads") o.threads = std::max(1, std::atoi(next()));
        else if (a == "--vram-reserve-mib") o.reserve = (uint64_t) std::max(0, std::atoi(next())) << 20;
        else if (a == "--cell-gpus") o.cell_gpus = next();   // cards for the full visits' cells (CUDA ordinals)
        else if (a == "--expert-gpu")
            o.expert_gpu = std::atoi(next());                    // a card for the RAM experts' entries (a CUDA ordinal)
        else if (a == "--layer-split") o.layer_split = next();   // DEV:A-B: the layers A .. B on card DEV
        else if (a == "--layer-split-back")
            o.split_back = std::max<int64_t>(0, std::atoll(next()));   // the loop's last applications here
        else if (a == "--layer-split-clocks")
            o.split_clocks = next();   // that card's clocks locked while a request runs
        else if (a == "--layer-split-reserve-mib")
            o.split_keep = std::max(0, std::atoi(next()));           // the VRAM it leaves free
        else if (a == "--main-gpu-clocks") o.main_clocks = next();   // this card's clocks locked while a request runs
        else if (a == "--cell-gpu-clocks") o.cell_clocks = next();   // their clocks locked while a request runs
        else if (a == "--cell-gpu-reserve-mib") o.cell_keep = next();   // the VRAM each leaves free ("-": by its use)
        else if (a == "--clocks-hold") {                                // a time with its unit (1s, 500ms)
            std::string e;
            if (!lamina::program::parse_seconds(next(), o.clocks_hold, e)) {
                std::fprintf(stderr, "lamina: --clocks-hold %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--main-cells")
            o.main_cells = std::max<int64_t>(0, std::atoll(next()));   // (tests: fewer on this card)
        else if (a == "--cell-spread") o.cell_spread = std::max<int64_t>(0, std::atoll(next()));
        else if (a == "--spec-lookup") o.lookup = std::max(0, std::atoi(next()));   // prompt lookup's match (0: none)
        else if (a == "--drafter" || a == "--dspark" || a == "--mtp" || a == "--dfly") {
            // the model's block drafter (dspark-*.gguf or mtp.safetensors)
            o.dspark_flag = a;
            o.dspark = next();
            if (!lamina::is_drafter_flag(a, o.dspark)) {   // --mtp N: another path's earlier draft count
                std::fprintf(stderr, "lamina: %s %s is no file: Inkling 2's drafts a window are --drafts-per-step N\n",
                             a.c_str(), o.dspark.c_str());
                return 2;
            }
        } else if (a == "--expert-vram")
            o.expert_vram = (uint64_t) (std::max(0.0, std::atof(next())) * kGiB);   // (in GiB, as the hy4 path's)
        else if (a == "--expert-cache") {                                           // the experts' VRAM at most:
                                                                                    // auto (what the card has),
                                                                                    // or a size (6G, 9500M)
            const std::string v = next();
            std::string e;
            if (v != "auto" && (!lamina::program::parse_size(v, o.expert_vram, e) || o.expert_vram == 0)) {
                std::fprintf(stderr, "lamina: --expert-cache takes auto or a size above 0 (6G, 9500M) on this path\n");
                return 2;
            }
        } else if (a == "--expert-profile") o.expert_profile = next();   // the ranking the experts are placed by
        else if (a == "--expert-profile-save") o.expert_save = next();   // what the routing made of it, written there
        else if (a == "--expert-profile-save-every")
            o.expert_save_every = std::max(0.0, std::atof(next()));   // minutes (0: at the end)
        else if (a == "--cpu-threads" || a == "--pool-workers") o.cpu_threads = std::max(0, std::atoi(next()));
        else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (a == "--spec-min-p") o.spec_min_p = (float) std::atof(next());
        else if (a == "--dspark-reach")
            o.dspark_reach = std::max<int64_t>(0, std::atoll(next()));   // context cells the
                                                                         // drafter's layer
                                                                         // without a window
                                                                         // keeps
        else if (a == "--temperature") o.gen_smp.temperature = (float) std::atof(next());
        else if (a == "--top-p") o.gen_smp.top_p = (float) std::atof(next());
        else if (a == "--top-k") o.gen_smp.top_k = std::atoi(next());
        else if (a == "--min-p") o.gen_smp.min_p = (float) std::atof(next());
        else if (a == "--seed") o.gen_smp.seed = std::strtoull(next(), nullptr, 10);
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {   // the prompt cache's flags
        } else {
            std::fprintf(stderr, "lamina: Inkling 2's path does not take %s\n", a.c_str());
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
    if (o.max_ctx < 0) {
        std::fprintf(stderr, "lamina: --max-context takes a number of tokens\n");
        return 2;
    }
    if (!o.dspark.empty() && o.drafts != 0)   // a file that is not there, or another model's drafter: said as that
        if (const std::string e =
                lamina::drafter_mismatch(o.dspark_flag, o.dspark, lamina::DrafterKind::DSpark, "Inkling 2",
                                         "DSpark, a dspark-*.gguf or the checkpoint's mtp.safetensors");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
    if (!o.layer_split.empty() && o.layer_split != "0" &&
        (std::sscanf(o.layer_split.c_str(), "%d:%d-%d", &o.split_dev, &o.split_a, &o.split_b) != 3 ||
         o.split_dev < 0)) {
        std::fprintf(stderr, "lamina: --layer-split takes DEV:A-B, a card's CUDA ordinal and its layers\n");
        return 2;
    }
    return 0;
}

/// What the load leaves the engine's setup: the loader's options (the split card's reserve among them), the VRAM
/// this card keeps free for the image encoder's loan, the drafter's reach
struct Loaded {
    LoadOpts lo;
    uint64_t loan = 0;
    int64_t reach = 0;
};

/// The cards' checks, the model's load over them (the cell cards a split may take one of) and the drafter's, where
/// this card has room for it: 0, else the exit code with the reason on stderr
int load_all(Args& o, Model& m, Spark& spark, Loaded& ld) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess) n_dev = 0;
    if (o.split_dev >= n_dev) {
        std::fprintf(stderr,
                     "lamina: --layer-split takes DEV:A-B, a card's CUDA ordinal (this PC has %d) and its layers\n",
                     n_dev);
        return 2;
    }
    if (o.expert_gpu >= n_dev) {
        std::fprintf(stderr, "lamina: --expert-gpu takes a card's CUDA ordinal (this PC has %d)\n", n_dev);
        return 2;
    }
    int main_dev = 0;
    CK(cudaGetDevice(&main_dev));
    if (!o.reserve)
        o.reserve = lamina::core::gpu_default_reserve(main_dev);   // (a card the desktop draws on keeps more free)
    std::string err;
    ld.lo.threads = o.threads;
    ld.lo.file_cache = o.file_cache;
    // (what the server's image encoder will borrow on this card for a picture: experts in RAM give way to it; a card
    // that holds every expert keeps it free of cells)
    for (;;) {   // (a card that runs the model's layers - this one, the split's - is no cell card of theirs)
        const std::vector<int32_t> ids = lamina::program::parse_ids(o.cell_gpus.c_str());
        const auto it =
            std::find_if(ids.begin(), ids.end(), [&](int32_t d) { return d == main_dev || d == o.split_dev; });
        if (it == ids.end()) break;
        std::fprintf(stderr, "lamina: --cell-gpus: GPU %d runs the model's layers: left out\n", (int) *it);
        const size_t at = (size_t) (it - ids.begin());
        list_take(o.cell_gpus, at);
        list_take(o.cell_keep, at);
        if (o.cell_clocks.find(',') != std::string::npos) list_take(o.cell_clocks, at);   // (one spec: every card's)
    }
    if (o.expert_gpu == main_dev) {
        std::fprintf(stderr, "lamina: --expert-gpu %d is the card that runs the model: left out\n", o.expert_gpu);
        o.expert_gpu = -1;
    }
    ld.loan = lamina::core::gpu_loan_asked(main_dev);
    ld.lo.reserve = (size_t) (*o.reserve + ld.loan);
    ld.lo.expert_vram = o.expert_vram;
    ld.lo.profile = o.expert_profile;
    ld.lo.max_ctx = o.max_ctx;
    ld.lo.q8 = o.kv == "q8_0";
    ld.lo.cache = o.serve && o.copt.chain > 0;
    ld.lo.cell_cards = !o.cell_gpus.empty();
    ld.lo.sat_back = o.split_back;
    if (o.layer_split.empty() && !o.cell_gpus.empty()) {
        // the next card: the loader's own split, where it comes to one (the card's clocks= and reserve= are then its)
        const std::vector<int32_t> ids = lamina::program::parse_ids(o.cell_gpus.c_str());
        if (!ids.empty()) ld.lo.split_try = ids.front();
        ld.lo.more_cards = ids.size() > 1;
        if (ids.size() > 1) {   // (the candidates in turn, the fastest link first: the split's crossings are its)
            const std::vector<int> devs(ids.begin(), ids.end());
            const std::vector<lamina::core::GpuProbe> pr = lamina::core::probe_gpus(devs, main_dev);
            std::vector<size_t> order(ids.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t a, size_t b) { return pr[a].h2d_gbps > pr[b].h2d_gbps; });
            const std::vector<std::string> keeps = split_list(o.cell_keep);
            for (const size_t i : order) {
                ld.lo.split_cands.push_back(ids[i]);
                const bool set = i < keeps.size() && !keeps[i].empty() && std::isdigit((unsigned char) keeps[i][0]);
                ld.lo.split_reserves.push_back(o.split_keep >= 0 ? (uint64_t) o.split_keep << 20
                                               : set             ? (uint64_t) std::atoll(keeps[i].c_str()) << 20
                                                                 : lamina::core::gpu_default_reserve(ids[i]));
            }
            std::string said;
            for (const size_t i : order)
                said +=
                    " GPU " + std::to_string(ids[i]) + " " + std::to_string((int) (pr[i].h2d_gbps + 0.5)) + " GB/s,";
            said.pop_back();
            std::fprintf(stderr, "lamina: a split's card by the links:%s\n", said.c_str());
        }
        if (o.split_keep < 0 && !o.cell_keep.empty() && std::isdigit((unsigned char) o.cell_keep[0]))
            o.split_keep = std::atoi(o.cell_keep.c_str());
    }
    if (o.split_dev >= 0) {
        ld.lo.sat_dev = o.split_dev;
        ld.lo.sat_lo = o.split_a;
        ld.lo.sat_hi = o.split_b;
        ld.lo.more_cards = !o.cell_gpus.empty();
    }
    if (const int card = ld.lo.sat_dev >= 0 ? ld.lo.sat_dev : ld.lo.split_try; card >= 0)
        ld.lo.sat_reserve = o.split_keep >= 0 ? (uint64_t) o.split_keep << 20 : lamina::core::gpu_default_reserve(card);
    ld.lo.prefill = o.prefill;
    ld.lo.ram_reserve = (uint64_t) o.copt.ram_reserve_mib << 20;
    const bool own_split = ld.lo.sat_dev < 0;
    // the split's card's and the cell cards' peer copies with this one, checked before the model fills them (a
    // process of its own)
    {
        std::vector<int> devs{main_dev};
        if (const int card = ld.lo.sat_dev >= 0 ? ld.lo.sat_dev : ld.lo.split_try; card >= 0 && card != main_dev)
            devs.push_back(card);
        for (const int32_t d : lamina::program::parse_ids(o.cell_gpus.c_str()))
            if (d >= 0 && std::find(devs.begin(), devs.end(), (int) d) == devs.end()) devs.push_back((int) d);
        if (devs.size() > 1) lamina::core::PeerLinks::get().check(devs);
    }
    if (!load(o.model, m, ld.lo, err)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    if (own_split && m.sat_dev >= 0) {
        // the loader's own split: that cell card runs layers (its clocks= and reserve= the split's), the others hold
        // cells as before
        const std::vector<int32_t> ids = lamina::program::parse_ids(o.cell_gpus.c_str());
        const size_t at = (size_t) (std::find(ids.begin(), ids.end(), m.sat_dev) - ids.begin());
        list_take(o.cell_gpus, at);
        list_take(o.cell_keep, at);
        if (o.cell_clocks.find(',') == std::string::npos) {   // (one lock for every card)
            if (o.split_clocks.empty()) o.split_clocks = o.cell_clocks;
        } else if (const std::string its = list_take(o.cell_clocks, at); o.split_clocks.empty()) {
            o.split_clocks = its;
        }
        if (m.sat_reserve > 0) ld.lo.sat_reserve = m.sat_reserve;
    }
    ld.reach = lamina::inkling2::drafter_reach(o.dspark_reach, m.in_ram, o.max_ctx);
    if (!o.dspark.empty() && o.drafts != 0) {
        // The drafter is VRAM the cells do not get (its file, its rings at that reach, ~0.16 GiB of its head's tables
        // and buffers): where this card alone holds the context and would hold under the floor with it, it is left out.
        bool room = true;
        if (o.cell_gpus.empty()) {
            size_t fr = 0, tot = 0;
            CK(lamina::core::device_mem_info(&fr, &tot));
            std::error_code ec;
            const std::filesystem::path ds(std::u8string(o.dspark.begin(), o.dspark.end()));
            const uint64_t file = (uint64_t) std::filesystem::file_size(ds, ec);
            const Geometry& g = m.g;
            const uint64_t cell = (uint64_t) g.cell_bytes(o.kv == "q8_0");
            const uint64_t ring = (uint64_t) (g.n_visits() - g.n_full_visits()) * 2 * cell * (uint64_t) ring_cells(g);
            const uint64_t want =
                (uint64_t) (o.max_ctx > 0 ? std::min<int64_t>(o.max_ctx, kContextFloor) : kContextFloor) *
                (uint64_t) g.n_full_visits() * 2 * cell;
            // (a chunk of 128 rows at least, the rings and the cache's image of them, the graphs)
            const uint64_t rest =
                ring * (o.serve && o.copt.chain > 0 ? 2 : 1) + (o.prefill > 0 ? 230ull << 20 : 0) + (64ull << 20);
            const uint64_t its =
                ec ? 0
                   : lamina::inkling2::drafter_weights_bytes(o.dspark, file) +
                         lamina::inkling2::drafter_file_rings_bytes(o.dspark, ld.reach, o.kv == "q8_0") +
                         (160ull << 20);
            room = ec || its + want + rest + *o.reserve <= fr;
            if (!room)
                std::fprintf(stderr,
                             "lamina: the drafter is left out: beside it this GPU's VRAM would hold a context under "
                             "%lld tokens\n",
                             (long long) (want / ((uint64_t) g.n_full_visits() * 2 * cell)));
        }
        if (room) {
            if (!load_spark(o.dspark, m, spark, err)) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr,
                         "lamina: the drafter (%d layers, a block of %d rows): %.2f GiB on the GPU, loaded in %.1f s\n",
                         spark.n_layer, spark.block, spark.gib, spark.load_s);
        }
    }
    return 0;
}

/// The engine's settings from the command line and the load, its start (init) and the drafts': 0, else the exit
/// code with the reason on stderr
int configure(const Args& o, const Model& m, Spark& spark, const Loaded& ld, Engine& E, Drafts& dr) {
    E.vision = o.vision || !o.emb_file.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr,
                     "lamina: the model's chat template names no token for a picture's rows, so --vision has no "
                     "cells to fill\n");
        return 2;
    }
    E.cpu_threads = o.cpu_threads;
    E.expert_gpu = m.in_ram ? o.expert_gpu : -1;
    E.profile_save = o.expert_save;
    E.profile_every = o.expert_save_every > 0 ? o.expert_save_every * 60.0 : 1e18;
    if (!spark.layers.empty()) E.sp = &spark;
    E.sp_reach = ld.reach;
    E.use_graphs = o.graphs;
    E.cache_on = o.serve && o.copt.chain > 0;
    for (const int d : lamina::program::parse_ids(o.cell_gpus.c_str())) E.cell_devs.push_back(d);
    E.main_limit = o.main_cells;
    E.spread = o.cell_spread;
    E.clocks_hold = o.clocks_hold;
    E.sat_clocks = o.split_clocks;
    E.main_clocks = o.main_clocks;
    E.sat_keep = ld.lo.sat_reserve;
    E.cell_clocks = split_list(o.cell_clocks);
    for (const std::string& v : split_list(o.cell_keep))
        E.cell_keep.push_back(v.empty() || v == "-" ? -1 : std::max<int64_t>(0, std::atoll(v.c_str())));
    E.prefill = o.prefill;
    if (o.prefill_max >= 0) E.prefill_max = o.prefill_max;
    if (o.park_vram >= 0) E.park_here = o.park_vram != 0;
    if (ld.loan > 0 && !m.in_ram)
        std::fprintf(stderr, "lamina: %llu MiB of this GPU stay free of cells for the image encoder's loan\n",
                     (unsigned long long) (ld.loan >> 20));
    E.init(m, o.max_ctx, o.kv == "q8_0", o.kv_grow, (size_t) (*o.reserve + (m.in_ram ? 0 : ld.loan)));
    std::vector<float>().swap(spark.w2);   // (a folded head's floats: on the card as bytes now)
    std::vector<float>().swap(spark.w2_bias);
    dr.init(o.lookup, E.ctx);
    if (E.sp != nullptr) {
        dr.E = &E;
        dr.per_step = o.drafts < 0 ? kMaxT - 1 : o.drafts;
        dr.min_p = o.spec_min_p;
    }
    return 0;
}

/// Generate mode: --tokens (with --emb's pictures), --n tokens greedy, sampled or drafted, --force's ids fed in
/// their place, --dump-full-logits
int generate(Engine& E, Drafts& dr, const Model& m, Args& o) {
    if (o.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    std::vector<int32_t> prompt, forced;
    if (const std::string e =
            lamina::program::gen_inputs(o.tokens, o.force, m.g.n_vocab, E.ctx, prompt, forced, o.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    ImgReq ir;
    if (!o.emb_file.empty()) {
        if (const std::string ve = lamina::program::image_cells(o.emb_file, prompt, {m.image_pad}, m.g.n_embd, {}, ir);
            !ve.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", ve.c_str());
            return 2;
        }
        E.img = &ir;
    }
    FILE* ff = o.dump_full.empty() ? nullptr : std::fopen(o.dump_full.c_str(), "wb");
    if (E.sat || E.main_locked) E.clocks.hold();   // (the run is one request)
    const auto t0 = Clock::now();
    if (E.feed(prompt.data(), (int64_t) prompt.size(), nullptr) != 0) {
        std::fprintf(stderr, "lamina: no VRAM for the prompt's cells\n");
        return 1;
    }
    CK(cudaStreamSynchronize(E.st));
    const double pp_ms = ms_since(t0);
    E.prof_print("the prompt");
    const auto t1 = Clock::now();
    std::vector<int32_t> gen;
    const bool along = !forced.empty() && ff == nullptr && dr.on();   // the windows timed along a fixed text
    if (!along && (ff != nullptr || !forced.empty())) {               // a reference's run: its tokens a row
                                                                      // at a time, each row's logits kept
        std::vector<float> lg;
        E.host_logits(0, lg);
        for (int i = 0; i < o.n_gen; ++i) {
            const int a = argmax_row(lg);
            gen.push_back(a);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if (i + 1 == o.n_gen) break;
            const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
            if (nx < 0) break;
            if (dr.fake > 0) {   // (a test's: the token as a window's first row, its drafts dropped)
                const std::vector<int32_t> win((size_t) std::min<int64_t>(dr.fake + 1, E.ctx - E.pos()), nx);
                if (win.empty() || !E.forward(win.data(), (int) win.size(), (int) win.size(), true)) break;
                E.host_logits(0, lg);
                E.keep(1);
                continue;
            }
            if (!E.forward(&nx, 1, 1)) break;
            E.host_logits(0, lg);
        }
    } else {   // as a request's: the sampler's tokens (greedy unless --temperature), windows of a token and its drafts
        if (std::string e; !E.sampling(o.gen_smp, e)) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 1;
        }
        dr.begin();
        std::vector<int32_t> seq = prompt, hist;   // (the penalties' history: the prompt's text, not a picture's cells)
        for (const int32_t t : prompt)
            if (t >= 0) hist.push_back(t);
        run_windows(
            E, dr, seq, hist, along ? (long long) forced.size() : o.n_gen,
            [&](int32_t t) {
                gen.push_back(t);
                return (int) gen.size() < (along ? (int) forced.size() : o.n_gen);
            },
            nullptr, along ? &forced : nullptr);
    }
    const double tg_ms = ms_since(t1);
    E.prof_print("generation");
    if (ff) std::fclose(ff);
    lamina::program::print_gen(gen);
    std::fprintf(stderr,
                 "lamina: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.2f tok/s)%s%s; MiB of "
                 "VRAM free: %s\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), tg_ms,
                 gen.size() / (tg_ms / 1000.0), dr.summary().c_str(), E.ram_summary().c_str(), E.vram_free().c_str());
    E.profile_write(true);
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    // (the cards' count is the run's: check_args makes no CUDA call, which would fix CUDA's cards before lamina
    // narrows them)
    if (check_only) return 0;
    Model m;
    Spark spark;
    Loaded ld;
    if (const int rc = load_all(o, m, spark, ld); rc != 0) return rc;
    Engine E;
    Drafts dr;
    if (const int rc = configure(o, m, spark, ld, E, dr); rc != 0) return rc;
    if (o.serve) {
        Serve sv(E, m.eos, o.copt, dr);
        const int rc = sv.run();
        E.profile_write(true);
        return rc;
    }
    return generate(E, dr, m, o);
}

}   // namespace lamina::inkling2

int lamina::inkling2::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::inkling2::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
