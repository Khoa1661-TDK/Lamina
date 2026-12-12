// src/qwen35/q36_serve.cpp - the qwen35 engine's protocol (--serve: Serve, its batch slots and its conversation
// cache, the pictures) and its command line (run_engine: the parse, the stages' setup, generate and bench modes);
// lamina::qwen35::run and check_args (lamina/qwen35/engine.hpp).
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/platform/env.hpp"
#include "q36_engine.hpp"

using lamina::program::serve_print;   // the --serve protocol's replies (serve_io.hpp)

namespace lamina::qwen35 {

// ------------------------------------------------------------------------------------------------ sampling
using lamina::program::parse_ids;
using lamina::program::plain_argmax;
using lamina::program::sampler_params;
using lamina::program::Sampling;

// ---------------------------------------------------------------------------------------------- the conversation cache
/// --serve's prompt cache (lamina/core/prompt_cache.hpp, Flash-Next's options): a request continues from the longest
/// start of its prompt the engine holds - a session's conversation, one of its checkpoints, or a conversation another
/// request replaced, parked in RAM with its K / V cells.  With batch slots every session holds a conversation, each
/// with checkpoints of its own, and the park takes the ones the sessions do not hold.
using CacheOpts = lamina::core::CacheOptions;
// (a session a batch row: each a bit of cache_begin's busy mask)
static_assert(Engine::kVerify <= lamina::core::kMaxSessions);

/// The engine's state behind the cache's policy: the current session's (Engine::state_copy, kv_copy), which the
/// policy selects for each request (session_select).
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const CacheOpts& o) : SequenceCache(o, e.state_bytes(), e.n_sess), E(e) {}
    ~Cache() override {   // (no copy still on its way to a buffer the cache frees)
        for (Engine* e = &E; e != nullptr; e = e->nxt) {
            if (e->split) (void) cudaSetDevice(e->dev);
            (void) cudaStreamSynchronize(e->st);
        }
        E.snap_wait();
    }

protected:
    bool state_save(int64_t, void* host, bool filled) override {
        if (filled) return true;   // the engine's image is on its way (Engine::snap_send)
        E.sync_all();
        E.snap_wait();   // (the buffer may be one an image's copy is still landing in)
        return E.state_copy(static_cast<uint8_t*>(host), true);
    }
    bool state_load(int64_t pos, const void* host) override {
        E.sync_all();
        E.snap_wait();
        if (!E.state_copy(const_cast<uint8_t*>(static_cast<const uint8_t*>(host)), false)) return false;
        E.set_cells(pos);
        return true;
    }
    void state_zero() override { E.reset(); }
    uint64_t kv_bytes(int64_t cells) const override { return E.kv_bytes(cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        E.sync_all();
        return E.kv_copy(cells, held, host, to_host);
    }
    void session_select(int s) override {
        E.sync_all();
        E.select(s);
    }
    bool kv_from(int from, int64_t cells) override {
        E.sync_all();
        return E.kv_from(from, cells);
    }
    // the disk tier: the current session's cells a range at a time, from every GPU of a split
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        E.sync_all();
        return E.kv_range(lo, hi, held, host, to_host);
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.kv_pack(lo, hi, copy, held, out);
    }
    void kv_settle() override {
        E.sync_all();
        E.snap_wait();   // (an image's copy into a checkpoint buffer)
    }
};

// ------------------------------------------------------------------------------------------------ pictures
/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a lamina-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order; or a list of such files: read_vision_records) and lays the pictures over the prompt's <|image_pad|> runs (a
/// video's groups over its <|video_pad|> runs, a record each).  Positions as mtmd's: text counts up by one; a picture's
/// cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or the
/// error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, const lamina::ChatTokens& chat, ImgReq& r) {
    lamina::program::ImageCells c;
    if (std::string ve = lamina::program::picture_cells(path, ids, {(int32_t) chat.image_pad, (int32_t) chat.video_pad},
                                                        n_embd, keys, c);
        !ve.empty())
        return ve;
    r.rows = std::move(c.rows);
    r.cell_row = std::move(c.cell_row);
    r.mrope = std::move(c.mrope);
    for (const auto& pic : c.pictures) r.imgs.push_back({pic.cell, pic.n, pic.key});
    r.delta = (int32_t) (c.next - (int64_t) ids.size());
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
/// s as the inside of a JSON string
std::string json_escape(const std::string& s) {
    std::string o;
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += (char) c;
        } else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else {
            o += (char) c;
        }
    }
    return o;
}

/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int sess = 0;   // the session it decodes in (the prompt cache's choice; without the cache its own number)
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    lamina::kernels::SamplerParams sp;   // the request's chain (plain_argmax: the window's greedy pick)
    std::vector<int32_t> hist;           // the penalties' history: the prompt's text, then each token emitted
    Clock::time_point t0;
    int32_t draft = 0;   // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
};

/// The engine protocol (lamina's).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into a session -
/// the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one window for
/// every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the control
/// lines.  A request's score=ID:ID:... (the server's /v1/choose) puts an LP line of those ids' log-probabilities
/// after the prompt before its first token.  A slot is the server's name for a request's stream.  Its session is the
/// prompt cache's choice: the one
/// that holds the request's conversation, else one for a new conversation (Serve::request); without the cache
/// (--prompt-cache 0) slot b decodes in session b.
struct Serve {
    Engine& E;
    bool is_eos(int t) const {
        return std::find(E.m->end_ids.begin(), E.m->end_ids.end(), (int64_t) t) != E.m->end_ids.end();
    }
    lamina::program::ServeInput* in = nullptr;   // run()'s input lines, while it runs
    std::vector<Slot> slots;
    int n_active = 0;
    // decode windows of the other slots between two chunks of a prompt read: LAMINA_Q36_READ_WINDOWS (default 1; a
    // chunk takes ~0.15 s at 512 tokens, a window ~0.012 s: more
    // windows give the decoding slots more of the time a read takes)
    int read_windows = 1;
    // the conversation cache (null: off)
    CacheOpts copt;
    std::unique_ptr<Cache> cache;
    std::vector<int32_t> prev_prompt;              // the last request's prompt: where the next one leaves it
    std::vector<lamina::core::ImgKey> prev_keys;   // and its pictures (cache_keys)
    std::vector<std::vector<float>> scale_sets;    // the adapters' scales requests came with: a conversation's tag
    // LAMINA_Q36_CKPT_CUT=1 (A/B): every checkpoint at a chunk's end, as where the cache has no buffer to give - a
    // turn's read is then two chunks - and none of a prompt's end: the same request again reads its last tokens
    const bool ckpt_cut =
        std::getenv("LAMINA_Q36_CKPT_CUT") != nullptr && std::string(std::getenv("LAMINA_Q36_CKPT_CUT")) != "0";
    // LAMINA_Q36_CKPT_VIA=1 (a test's): every checkpoint through the engine's pinned buffer, as into a pageable one
    const bool ckpt_via =
        std::getenv("LAMINA_Q36_CKPT_VIA") != nullptr && std::string(std::getenv("LAMINA_Q36_CKPT_VIA")) != "0";

    /// A buffer of the cache's for a checkpoint the engine brings there itself (`end`: a prompt's end), and whether it
    /// is pinned; null: none.
    void* checkpoint_buffer(bool& pinned, bool end = false) {
        bool pageable = false;
        void* const h = E.snap != nullptr ? cache->prepare(&pageable, end) : nullptr;
        pinned = !pageable && !ckpt_via;
        return h;
    }
    /// After a request's answer: what its checkpoints still owe a pageable buffer, and the cache's next pinned one.
    void cache_idle() {
        if (!cache) return;
        E.snap_flush();
        cache->spare();
    }

    Serve(Engine& e, const CacheOpts& co) : E(e), slots((size_t) e.n_sess), copt(co) {
        if (const char* v = std::getenv("LAMINA_Q36_READ_WINDOWS"))
            read_windows = std::max(0, std::min(64, std::atoi(v)));
        if (copt.chain <= 0) {
            if (E.n_sess > 1)
                std::fprintf(stderr,
                             "lamina serve: prompt cache: off (each slot keeps its conversation, which a request "
                             "continues when it extends it)\n");
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        for (int i = 0; i < 2 && E.snap != nullptr; ++i)
            CK(hmalloc(&E.snap_via[i], (size_t) E.state_bytes(), cudaHostAllocDefault));
        cache->whole_prompt = E.snap != nullptr && !ckpt_cut;   // (a prompt's end is a checkpoint with its output)
        cache->open(copt, E.n_sess > 1 ? ", one in each of the " + std::to_string(E.n_sess) + " sessions" : "");
    }

    /// The CACHE line (the server's Conversation cache card): at READY, then after each request before its DONE.
    void print_cache() {
        if (!cache) return;
        serve_print("%s\n", cache->cache_line().c_str());
    }
    /// Session `s` took token `t` (a decode step): its tokens, and the cache's record of them.
    void fed(int s, int32_t t) {
        E.sess[(size_t) s].live.push_back(t);
        if (cache) cache->append(s, t);
    }
    /// The slot decoding in session `s` ended.  `bad`: with non-finite logits - its state is not continued, nor is
    /// anything the cache holds (forgotten at the next request).
    void slot_ended(int s, bool bad) {
        Engine::Sess& ss = E.sess[(size_t) s];
        ss.active = false;
        --n_active;
        if (bad) {
            ss.live.clear();
            ss.imgs.clear();
        }
        if (!cache) return;
        if (bad) cache->poison(s);
        else cache->touch(s);
    }

    /// The cells a request's prompt continues from and the session it runs in, the engine's state set there: the end
    /// of the conversation a session holds, a checkpoint of it, a parked conversation taken back, or a start borrowed
    /// from another conversation (a session's, also one that decodes: copied from its K / V; or a parked one's); 0: an
    /// empty sequence.  A new conversation takes the session that holds nothing, else the one whose conversation is
    /// the smallest, which is parked.  -1: every session decodes.  A conversation is continued by requests with its
    /// adapters' scales only.
    int64_t cache_begin(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<float>& lora, int& session) {
        E.snap_wait();   // (the last request's checkpoints are in their buffers before the cache moves or frees any)
        uint64_t busy = 0;
        for (int i = 0; i < E.n_sess; ++i) busy |= (uint64_t) (E.sess[(size_t) i].active ? 1 : 0) << i;
        size_t tag = 0;
        while (tag < scale_sets.size() && scale_sets[tag] != lora) ++tag;
        if (tag == scale_sets.size()) scale_sets.push_back(lora);
        return cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), cache_keys(imgs), (uint64_t) tag, busy,
                            &session);
    }

    /// The pictures as the conversation cache compares them: a picture is its rows' hash and their count.
    static std::vector<lamina::core::ImgKey> cache_keys(const std::vector<ImgKey>& imgs) {
        std::vector<lamina::core::ImgKey> keys;
        for (const ImgKey& k : imgs) keys.push_back({k.cell, lamina::core::picture_key(k.hash, k.n)});
        return keys;
    }

    /// Where a prompt's read takes a checkpoint besides its chunks' ends, ascending, each in (reuse, n) with two cells
    /// or more to its neighbours and the ends (a read of one token goes through the decode graph, past the MTP block's
    /// K / V), none inside a picture.  The recurrent state cannot step back, so the places a later prompt may part from
    /// this one are saved as the read passes them: before the prompt's last <|im_start|> (the next turn's prompt
    /// re-renders what follows: the answer without its reasoning, or without the empty block a request with thinking
    /// off ends its prompt with), where this prompt leaves the one before (agents send one long start again with
    /// another tail; their pictures compared too), a few cells before the end of a last message that grows between
    /// requests (the request before held 256 tokens or more of it), behind the prompt's last picture or video (its
    /// <|vision_end|>: another question about it starts there).  And `optional`, before its last message 256 cells or
    /// more past the reuse (a client that sends that message again after each new turn leaves the prompt there, a
    /// sibling with another first message after one system prompt too), which the read drops where the cache has no
    /// buffer for it, where another one would end the chunk (0: none); a place where this prompt leaves the one before
    /// up to kNearStart cells into that message (the sibling's: its role, and the words the two share) is taken at the
    /// message's start instead, which serves both.  A long prompt's checkpoints every --prompt-cache-every cells are
    /// the read's own, at its chunks' ends, and the prompt's end is one with the engine's output (request): the same
    /// prompt again reads nothing.  (LAMINA_Q36_CKPT_CUT: none of the end, and one two cells before it where the turn's
    /// is not near.)  A message starts at an <|im_start|> right after the one before ends (its <|im_end|> and a
    /// newline), or at the prompt's first token: that token inside a message's text (code that quotes a chat template,
    /// which the server's tokenizer reads as the token) starts none.
    std::vector<int64_t> checkpoint_marks(const std::vector<int32_t>& ids, int64_t reuse,
                                          const std::vector<ImgKey>& imgs, int64_t& optional) {
        const int64_t n = (int64_t) ids.size();
        const lamina::ChatTokens& tk = E.m->chat;
        const auto opens = [&](int64_t i) {
            return ids[(size_t) i] == tk.im_start && (i == 0 || (i >= 2 && ids[(size_t) i - 2] == tk.im_end));
        };
        // (a trailing effort turn stays out of the checkpoint)
        const int64_t q = lamina::core::turn_mark(ids, reuse, opens, copt.tail_role);
        int64_t fork = 0, msg_end = 0, last_msg = 0;
        const std::vector<lamina::core::ImgKey> keys = cache_keys(imgs);
        {
            const int64_t d = lamina::core::shared_start(prev_prompt, prev_keys, ids, keys, n - 1);
            fork = lamina::core::fork_mark(d, reuse, n, q);
            const lamina::core::LastMessage lm = lamina::core::last_message(
                q > 0 ? q : n - 1, reuse, [&](int64_t i) { return ids[(size_t) i] == tk.im_end; },
                [&](int64_t i) {
                    int64_t start = i;   // the message's <|im_start|>; then its role and a newline
                    while (start > 0 && !opens(start)) --start;
                    return std::pair<int64_t, int64_t>(start, start + 3);
                });
            const lamina::core::MessageMarks mm = lamina::core::message_marks(lm, d, reuse, fork, q > 0);
            msg_end = mm.msg_end;
            last_msg = mm.last_msg;
        }
        prev_prompt = ids;
        prev_keys = keys;
        lamina::core::near_start(fork, last_msg);
        int64_t pic = 0;
        for (const ImgKey& k : imgs) pic = std::max(pic, k.cell + k.n + 1);
        std::vector<int64_t> want{q, fork, msg_end, pic};
        if (ckpt_cut && n - 2 - std::max(q, reuse) > kEndNear) want.push_back(n - 2);
        auto fits = [&](int64_t p) {
            if (p < reuse + 2 || p > n - 2) return false;
            for (const ImgKey& k : imgs)
                if (k.cell < p && p < k.cell + k.n) return false;
            return true;
        };
        std::vector<int64_t> marks = lamina::core::fit_marks(std::move(want), last_msg, fits, optional);
        if (ckpt_cut) optional = 0;   // (LAMINA_Q36_CKPT_CUT: at a chunk's end, as the others)
        return marks;
    }
    static constexpr int64_t kEndNear = 64;   // a turn's checkpoint this near the prompt's end serves as its end's too

    /// BSTOP lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        in->locked([&](auto& q) {
            for (auto it = q.lines.begin(); it != q.lines.end();) {
                if (proto::has_fields(it->text, proto::kBStop)) {
                    const int b = std::atoi(it->text.c_str() + proto::kBStop.size() + 1);
                    if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                    it = q.lines.erase(it);
                } else {
                    ++it;
                }
            }
        });
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to kVerify - S of
    /// the slots (in turn) also the proposal its MTP block made: the window verifies both at once.  A slot whose
    /// proposal the main model confirms (a sampled slot's: the token drawn) moves two tokens in the window.  The
    /// proposals for the next window come right after it, from the hidden states the window just produced (the first
    /// one of a slot from the state its prompt left).
    int mtp_turn = 0;
    void window_mtp() {
        poll_control();
        const int N = (int) E.m->g.n_embd;
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the slots in turn, as many as fit beside one row per slot
        const int room = Engine::kVerify - S;
        std::vector<char> cand((size_t) S, 0);
        for (int k = 0; k < S && k < room; ++k) cand[(size_t) ((mtp_turn + k) % S)] = 1;
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left
        std::vector<Engine::MtpRow> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[(size_t) i]];
            if (cand[(size_t) i] && !sl.draft_ready) {
                Engine::Sess& ss = E.sess[(size_t) sl.sess];
                first.push_back({sl.sess, sl.x, ss.pos, ss.hlast});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            E.mtp_rows(first.data(), (int) first.size());
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) first_of[k]]];
                sl.draft = E.mtp_pick[k];
                sl.draft_ready = true;
            }
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {sl.sess, cand[(size_t) i] ? 2 : 1, {sl.x, sl.draft}};
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        E.run_rows(gr.data(), S, true);
        // a sampled slot's rows by its chain on the GPU: row j's token at the position it takes (ss.pos + 1 + j), after
        // the slot's text and the window's tokens before it; a greedy slot's are the window's picks
        std::vector<int32_t> drawn((size_t) T, 0);
        bool any_drawn = false;
        const int V = (int) E.m->g.n_vocab;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            if (plain_argmax(sl.sp)) continue;
            const int32_t win[2] = {sl.x, sl.draft};
            E.sampler.queue(sl.sp, E.logits + (size_t) row0[(size_t) i] * (size_t) V, gr[(size_t) i].n, V,
                            E.sess[(size_t) sl.sess].pos + 1, sl.hist.data(), (int64_t) sl.hist.size() - 1, win, E.st,
                            row0[(size_t) i]);
            any_drawn = true;
        }
        if (any_drawn) E.sampler.take(T, drawn.data(), E.st);
        // the picks: emit, decide how many rows each slot keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) sl.sess];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            const int32_t* row_picks = plain_argmax(sl.sp) ? E.rows_pick : drawn.data();
            const int y0 = row_picks[r0];
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       ss.pos + 3 <= E.ctx;   // (ss.pos: the position of the slot's
                                              // next token: the window did not move it)
            if (n == 2) {
                ++sl.offered;
                if (two) ++sl.accepted;
            }
            const int rows_kept = two ? 2 : 1;
            keep[(size_t) i] = rows_kept;
            const int32_t row_tok[2] = {sl.x, sl.draft};
            bool done = false;
            int y = y0;
            for (int j = 0; j < rows_kept; ++j) {
                if (j == 1) y = row_picks[r0 + 1];
                if (y < 0) {   // no finite logit: the slot ends, and its state is not continued
                    serve_print("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms_since(sl.t0));
                    std::fprintf(stderr, "lamina batch: slot %d: non-finite logits: the request ends\n", b);
                    sl.active = false;
                    slot_ended(sl.sess, true);
                    done = true;
                    break;
                }
                fed(sl.sess, row_tok[j]);
                serve_print("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin =
                    lamina::program::finish_of(is_eos(y), sl.stop, sl.produced >= sl.max_new || ss.pos + j + 2 > E.ctx);
                if (fin) {
                    serve_print("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "lamina batch: slot %d: %lld of %lld MTP proposals accepted\n", b,
                                     sl.accepted, sl.offered);
                    sl.active = false;
                    slot_ended(sl.sess, false);
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr.data(), keep.data(), S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        std::vector<Engine::MtpRow> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[(size_t) i]];
            const int b = sl.sess;   // (the rows are the session's)
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i];
            CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) (r0 + keep[(size_t) i] - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToDevice, E.st));
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const int64_t p_new = ss.pos;   // commit_rows moved it: the cell of the token the next window feeds
            if (keep[(size_t) i] == 2) {
                nx.push_back({b, sl.draft, p_new - 1, E.hmain + (size_t) r0 * N});
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) (r0 + 1) * N});
                nx_last.push_back((int) nx.size() - 1);
            } else {
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) r0 * N});
                nx_last.push_back((int) nx.size() - 1);
            }
            nx_of.push_back(i);
        }
        if (!nx.empty()) {
            // (more rows than the window holds: the proposals come in two calls)
            for (size_t at = 0, k = 0; at < nx.size();) {
                size_t take = std::min<size_t>(nx.size() - at, Engine::kVerify);
                while (take > 0 && at + take < nx.size() && nx[at + take].slot == nx[at + take - 1].slot)
                    --take;   // a slot's rows together
                E.mtp_rows(nx.data() + at, (int) take);
                for (; k < nx_last.size() && (size_t) nx_last[k] < at + take; ++k) {
                    Slot& sl = slots[(size_t) act[(size_t) nx_of[k]]];
                    sl.draft = E.mtp_pick[(size_t) nx_last[k] - at];
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    /// One decode window over every active slot: one token each.
    void window() {
        poll_control();
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare
            int act = 0;
            for (const Slot& sl : slots) act += sl.active ? 1 : 0;
            if (act > 0 && Engine::kVerify - act > 0) {
                window_mtp();
                return;
            }
        }
        window_plain();
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        std::vector<Engine::Row> rows;
        std::vector<int> who;   // each row's slot
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) {
                rows.push_back({slots[(size_t) b].sess, slots[(size_t) b].x});
                who.push_back(b);
            }
        if (rows.empty()) return;
        E.step_rows(rows.data(), (int) rows.size());
        // a sampled slot's row by its chain on the GPU (its token at the position it takes: the window moved the
        // session there), a greedy slot's the window's pick
        std::vector<int32_t> drawn(rows.size(), 0);
        bool any_drawn = false;
        const int V = (int) E.m->g.n_vocab;
        for (size_t r = 0; r < rows.size(); ++r) {
            const Slot& sl = slots[(size_t) who[r]];
            if (plain_argmax(sl.sp)) continue;
            E.sampler.queue(sl.sp, E.logits + r * (size_t) V, 1, V, E.sess[(size_t) sl.sess].pos, sl.hist.data(),
                            (int64_t) sl.hist.size(), nullptr, E.st, (int) r);
            any_drawn = true;
        }
        if (any_drawn) E.sampler.take((int) rows.size(), drawn.data(), E.st);
        const size_t Nb = (size_t) E.m->g.n_embd * 4;
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = who[r];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) sl.sess];
            if (E.bmtp)   // (the hidden state a later first proposal starts from)
                CK(cudaMemcpyAsync(ss.hlast, E.hmain + r * (size_t) E.m->g.n_embd, Nb, cudaMemcpyDeviceToDevice, E.st));
            sl.draft_ready = false;
            const int y = plain_argmax(sl.sp) ? E.rows_pick[r] : drawn[r];
            if (y < 0) {   // no finite logit: the slot ends, and its state is not continued
                serve_print("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms_since(sl.t0));
                std::fprintf(stderr, "lamina batch: slot %d: non-finite logits: the request ends\n", b);
                sl.active = false;
                slot_ended(sl.sess, true);
                continue;
            }
            fed(sl.sess, sl.x);
            serve_print("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin =
                lamina::program::finish_of(is_eos(y), sl.stop, sl.produced >= sl.max_new || ss.pos + 1 > E.ctx);
            if (fin) {
                serve_print("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                slot_ended(sl.sess, false);
            } else {
                sl.x = y;
            }
        }
    }

    /// The length of session ss's held tokens when they are a proper start of `ids` with the same pictures, read with
    /// the same adapters' scales (`lora`), else 0.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                     const std::vector<float>& lora) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || ss.lora != lora || !std::equal(ss.live.begin(), ss.live.end(), ids.begin()))
            return 0;
        std::vector<ImgKey> in_live;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == ss.imgs ? L : 0;
    }

    /// The session a request alone takes: the one holding the longest start of its prompt, else an empty one, else the
    /// least recently used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                     const std::vector<float>& lora) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = match_len(ss, ids, imgs, lora);
            if (l > bl) {
                bl = l;
                best = i;
            }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    // The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
    // server has it borrow (its "vision" section's "lend"): for a new picture it asks for memory on its card, loads
    // its weights there, encodes and gives it back, all between two requests.  This engine has no expert cache to
    // lend from.  In the hybrid mode it lends the streamed prompt path's staging buffers, which hold nothing
    // between prompts (place_experts makes them one block, as large as the loan the server announced); else VRAM
    // allocated of what the card has free, which the planner left that large where the model let it (kVramReserve).
    // LEND <device> <bytes> -> LENT <address> <bytes> 0 0 <what it is> or ERR; UNLEND -> UNLENT.
    // Only a prompt's chunks use the staging buffers (Engine::streamed), so a loan is made wherever none is read:
    // between requests, between the batch slots' decode windows (run), and between the decode steps of the request
    // on the control lines (poll_loan) - the encoder works beside the requests that decode.  A request that comes
    // while a loan is out waits for it (await_unlend): its prompt is read once the buffers are back.
    void* enc_at = nullptr;                           // the loan that is out
    Engine* enc_on = nullptr;                         // the stage whose GPU it is on
    bool enc_staging = false;                         // that stage's staging buffers; else an allocation of its own
    bool in_process = false;                          // the server and the engine in one
                                                      // process (run): the only loan there is
    static constexpr double kLoanWaitMs = 300000.0;   // how long a request waits for a loan to come back
    enum : int { kLoanPollMs = 20 };                  // that wait's step with no slot decoding
    void enc_back() {
        if (enc_at == nullptr) return;
        enc_on->on();
        CK(cudaDeviceSynchronize());   // the encoder's last kernels
        if (enc_staging) {
            // as the start left them: a stream writes a layer's experts and no more, and MMQ reads a little past
            // them, where the bytes must be quants' (a float's bytes read as a block's scale can be a NaN)
            CK(cudaMemset(enc_on->stage[0], 0, enc_on->stage_bytes));
            CK(cudaDeviceSynchronize());
        } else {
            CK(dfree(enc_at));
        }
        enc_at = nullptr;
        enc_on = nullptr;
        enc_staging = false;
        E.on();
    }
    void lend(const std::string& line) {
        long long dev = -1;
        unsigned long long bytes = 0;
        std::string why, what;
        if (std::sscanf(line.c_str() + 5, "%lld %llu", &dev, &bytes) != 2 || bytes == 0) {
            why = "expected LEND <device> <bytes>";
        } else if (!in_process) {
            why = "a loan is memory of the engine's own process";
        } else if (enc_at != nullptr) {
            why = "a loan is out already";
        } else {
            Engine* S = nullptr;
            for (Engine* e = &E; e != nullptr && S == nullptr; e = e->nxt)
                if (e->dev == (int) dev) S = e;
            if (S == nullptr) {
                why = "the engine has no layers on GPU " + std::to_string(dev);
            } else {
                S->on();
                if (S->stage[0] != nullptr && S->stage_bytes >= bytes) {
                    CK(cudaStreamSynchronize(S->cst));   // nothing of a prompt still copies into them, or reads them
                    CK(cudaStreamSynchronize(S->st));
                    enc_at = S->stage[0];
                    enc_staging = true;
                    what = "the engine's staging buffers for a prompt's experts";
                } else {
                    // asked of the driver first: an allocation past the free memory does not fail under WDDM, it pages
                    size_t fr = 0, tot = 0;
                    CK(lamina::core::device_mem_info(&fr, &tot));
                    void* at = nullptr;
                    if (fr < bytes + kLoanFree) {
                        why = "GPU " + std::to_string(dev) + " has " + std::to_string(fr >> 20) +
                              " MiB of VRAM free beside "
                              "the model, " +
                              std::to_string((bytes + kLoanFree) >> 20) + " needed";
                    } else if (dmalloc(&at, (size_t) bytes) != cudaSuccess) {
                        (void) cudaGetLastError();
                        why = "GPU " + std::to_string(dev) + " gave no " + std::to_string(bytes >> 20) + " MiB";
                    } else {
                        enc_at = at;
                        enc_staging = false;
                        what = "VRAM the engine leaves free (" + std::to_string(fr >> 20) + " MiB now)";
                    }
                }
                if (enc_at != nullptr) enc_on = S;
                E.on();
            }
        }
        if (why.empty())
            serve_print("LENT %llu %llu 0 0 %s\n", (unsigned long long) (uintptr_t) enc_at, bytes, what.c_str());
        else serve_print("ERR no loan: %s\n", why.c_str());
    }
    void loan_line(const std::string& line) {   // LEND <device> <bytes>, or UNLEND
        if (line == proto::kUnlend) {
            enc_back();
            serve_print("UNLENT\n");
        } else {
            lend(line);
        }
    }
    /// The encoder's lines that are next among the queued ones (a slot's BSTOP apart), answered now: called
    /// between a request's decode steps, where no prompt is being read.
    void poll_loan() {
        for (;;) {
            std::string l;
            const bool got = in->locked([&](auto& q) {
                auto it = q.lines.begin();
                while (it != q.lines.end() && proto::has_fields(it->text, proto::kBStop)) ++it;
                if (it == q.lines.end() || !(it->text == proto::kUnlend || proto::has_fields(it->text, proto::kLend)))
                    return false;
                l = std::move(it->text);
                q.lines.erase(it);
                return true;
            });
            if (!got) return;
            loan_line(l);
        }
    }
    /// A request's line with a loan out: the loan comes back first (its UNLEND is a picture's encoding away), the
    /// slots decoding meanwhile.  One that does not come in kLoanWaitMs is taken back.
    void await_unlend() {
        if (enc_at == nullptr) return;
        const auto t0 = Clock::now();
        bool taken = false;
        while (enc_at != nullptr) {
            bool got = false, give_up = false;
            in->locked([&](auto& q) {
                const auto it = std::find_if(q.lines.begin(), q.lines.end(),
                                             [](const auto& x) { return x.text == proto::kUnlend; });
                if (it != q.lines.end()) {
                    q.lines.erase(it);
                    got = true;
                } else if (q.eof || ms_since(t0) > kLoanWaitMs) {
                    give_up = true;
                } else if (n_active == 0) {
                    q.wait_for(std::chrono::milliseconds(kLoanPollMs));
                }
            });
            if (got) {
                loan_line("UNLEND");
            } else if (give_up) {
                enc_back();
                taken = true;
            } else if (n_active > 0) {
                window();
            }
        }
        std::fprintf(stderr, "lamina serve: a request waited %.0f ms for the image encoder's loan%s\n", ms_since(t0),
                     taken ? ", which did not come back: taken back" : "");
    }

    /// A GEN, GENI or BGEN request through its steps (request()): its line parsed (BGEN's slot, the adapters'
    /// scales, the pictures), its session and where its state continues from, what the read and the first pick
    /// leave for the steps after them, the decode's counts
    struct Request {
        bool adm = false, geni = false;   // BGEN (a batch slot's request), a request with pictures
        int slot = -1;                    // BGEN's slot
        std::vector<float> lsc;           // the adapters' scales (lora=: the request's, in their order)
        lamina::program::GenRequest rq;   // max_new, the sampler's keys, img_keys, GENI's file, the ids
        ImgReq ir;
        int s = -1;   // its session
        size_t reuse = 0;
        double begin_ms = 0.0;   // the cache's own work: a conversation parked or taken back
        int64_t fresh = 0;       // the prompt's tokens past `reuse`
        double prompt_ms = 0;
        lamina::kernels::SamplerParams sp;
        const float* bias = nullptr;   // its logit_bias row (Engine::bias_row)
        bool drawn = false;            // a token by the request's chain on the GPU, else the greedy pick
        std::vector<int32_t> hist;     // the penalties' history
        Clock::time_point d0;          // the decode's start
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = proto::kFinishLength;
        int64_t looked0 = 0;   // the windows prompt lookup drafted before the request
        int nx = 0;            // the next token
        double decode_ms = 0;
    };

    void request(const std::string& line) {
        Request r;
        if (!parse(line, r)) return;
        if (!resume(r)) return;
        if (!read(r)) return;
        first_token(r);
        if (r.adm) {
            admit(r);
            return;
        }
        decode(r);
        answer(r);
    }

    /// The line into `r` (BGEN's slot, the adapters' scales) and its pictures: false, the ERR line sent, where the
    /// request does not run
    bool parse(const std::string& line, Request& r) {
        in->start_request();   // a STOP that came between requests is stale; one after the line is this request's
        await_unlend();        // (a loan that is out: the prompt is read once the staging buffers are back)
        r.adm = line[0] == 'B';
        r.geni = proto::has_fields(line, r.adm ? proto::kBGenI : proto::kGenI);
        if (!r.adm && !r.geni && !proto::has_fields(line, proto::kGen)) {
            serve_print(
                "ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            return false;
        }
        char* p = const_cast<char*>(line.c_str()) + (r.adm ? (r.geni ? 6 : 5) : (r.geni ? 5 : 4));
        if (r.adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            r.slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                serve_print("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                return false;
            }
        }
        r.lsc = E.lora_default;   // the adapters' scales (lora=: the request's, in their order)
        bool bad_lora = false;
        std::string bad = lamina::program::parse_gen(p, r.geni, r.rq, [&](const std::string& key, const char* v) {
            if (key != "lora")
                return;   // every adapter's scale, comma-separated in --lora's order (the ones left out: 0)
            r.lsc.assign((size_t) E.n_ad, 0.f);
            size_t k = 0;
            for (const char* q = v; *q;) {
                char* qe = nullptr;
                const float s_ = std::strtof(q, &qe);
                if (qe == q || k >= r.lsc.size() || !std::isfinite(s_)) {
                    bad_lora = true;
                    break;
                }
                r.lsc[k++] = s_;
                q = *qe == ',' ? qe + 1 : qe;
                if (*qe != ',' && *qe != '\0') {
                    bad_lora = true;
                    break;
                }
            }
        });
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, E.m->g.n_vocab, E.ctx);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        if (r.geni && !E.vision) {
            serve_print("ERR this engine was started without --vision\n");
            return false;
        }
        if (bad_lora) {
            serve_print("ERR lora=: a scale for each of the %d LoRA adapters at most, comma-separated\n", E.n_ad);
            return false;
        }
        // a window's slots are sampled together, one chain for all of them: a bias is a solo engine's alone
        if (!r.rq.smp.bias.empty() && E.n_sess > 1) {
            serve_print("ERR logit_bias: not with batch slots (--batch)\n");
            return false;
        }
        if (std::string why; !E.bias_row(r.rq.smp.bias, r.bias, why)) {
            serve_print("ERR %s\n", why.c_str());
            return false;
        }
        const std::vector<int32_t>& ids = r.rq.ids;
        const std::vector<uint64_t>& img_keys = r.rq.img_keys;
        const std::string& emb = r.rq.emb;
        if (r.geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, E.m->chat, r.ir);
            if (!ve.empty()) {
                serve_print("ERR %s\n", ve.c_str());
                return false;
            }
        }
        return true;
    }

    /// The session and where its state continues from: the held state where the request extends it, with the
    /// conversation cache a checkpoint or a parked conversation (the session the cache's choice); the pictures'
    /// rows.  False, ERR sent: every session decodes in a slot
    bool resume(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step
        // back); with the conversation cache also from a checkpoint of it, or from a conversation parked in RAM - and
        // the session is then the cache's choice, whichever slot the server named: the one that holds the conversation
        r.s = r.adm ? r.slot : -1;
        r.begin_ms = 0.0;   // the cache's own work: a conversation parked or taken back (the prompt's time has it)
        if (cache) {
            const auto tb = Clock::now();
            const int64_t held = cache_begin(ids, r.ir.imgs, r.lsc, r.s);
            r.begin_ms = ms_since(tb);
            if (held < 0) r.s = -1;
            else r.reuse = (size_t) held;
        } else if (!r.adm) {
            r.s = pick_session(ids, r.ir.imgs, r.lsc);
        }
        if (r.s < 0) {   // every session decodes in a slot: a request alone has none to run in
            serve_print("ERR every session is busy (batch slots decoding)\n");
            return false;
        }
        Engine::Sess& ss = E.sess[(size_t) r.s];
        if (cache) {
            ss.live.assign(ids.begin(), ids.begin() + (long) r.reuse);
            ss.imgs.clear();
        } else {
            r.reuse = match_len(ss, ids, r.ir.imgs, r.lsc);
        }
        if (r.adm && !cache) {   // another session holding more of this prompt (the
                                 // conversation was read alone): copy its state
            int src = -1;
            size_t best = r.reuse;
            for (int i = 0; i < E.n_sess; ++i) {
                if (i == r.s || E.sess[(size_t) i].active) continue;
                const size_t l = match_len(E.sess[(size_t) i], ids, r.ir.imgs, r.lsc);
                if (l > best) {
                    best = l;
                    src = i;
                }
            }
            if (src >= 0) {
                E.copy_session(src, r.s);
                r.reuse = best;
            }
        }
        E.select(r.s);
        if (r.reuse == 0 && !cache) {   // (the cache has set the state: an empty sequence where it found none)
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
        }
        ss.lora = r.lsc;   // the scales its state is read with from here (the same ones when it continues)
        if (r.geni) E.set_images(r.ir.rows, r.ir.cell_row, r.ir.mrope, (int64_t) ids.size(), r.ir.delta);
        else E.clear_images();
        return true;
    }

    /// The prompt's tokens past the start through the engine, the cache's checkpoints on the way and at its end:
    /// false, DONE sent, where a STOP ended it
    bool read(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        Engine::Sess& ss = E.sess[(size_t) r.s];
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        bool cancelled = false;
        // The cache's checkpoints are taken as the read passes them: at its marks, and in a long prompt at a chunk's
        // end once --prompt-cache-every cells came since the last (not where a mark follows within a chunk, nor inside
        // a picture).  A mark inside a chunk is the state after the rows before it, which the chunk writes as it
        // passes (Engine::Chunk: the first into the engine's image, copied to a buffer of the cache's once the chunk is
        // done, the later ones layer by layer through its ring), on a stream of its own: the turn's read stays one
        // chunk, however many marks it holds, and nothing waits for the copies.  Where the cache has no buffer to give,
        // the chunk ends at the mark and the state is copied as it leaves it, as a long prompt's are (the optional
        // one, checkpoint_marks, is dropped instead).
        std::vector<int64_t> marks;
        int64_t optional = 0;
        if (cache) marks = checkpoint_marks(ids, (int64_t) r.reuse, r.ir.imgs, optional);
        const int64_t every = std::max<int64_t>(1, copt.every / E.tmax) * E.tmax;
        int64_t noted = (int64_t) r.reuse, saved = (int64_t) r.reuse;   // the cache has the tokens up to `noted`
        auto note = [&](int64_t upto) {
            if (!cache || upto <= noted) return;
            cache->set(noted, ids.data() + noted, upto - noted);
            noted = upto;
        };
        auto checkpoint = [&](int64_t here) {   // of the state the queued chunk leaves
            note(here);
            saved = here;
            bool pinned = true;
            void* const h = checkpoint_buffer(pinned);
            if (h == nullptr) cache->checkpoint(here);
            else if (E.snap_state(static_cast<uint8_t*>(h), pinned)) cache->checkpoint(here, h);
        };
        // the checkpoints inside the chunks: the cache's once their chunk is queued with their copies, each one a copy
        // of which could not be queued left out (its buffer goes back with prepare()'s)
        std::vector<std::pair<int64_t, void*>> inside;
        auto settle_inside = [&](int64_t upto) {
            while (!inside.empty() && inside.front().first <= upto) {
                const auto [at, h] = inside.front();
                inside.erase(inside.begin());
                if (E.mark_lost(h)) continue;
                note(at);
                cache->checkpoint(at, h);
            }
        };
        const std::function<Engine::Chunk(int64_t, int)> plan = [&](int64_t i, int most) -> Engine::Chunk {
            const int64_t c0 = (int64_t) r.reuse + i;
            Engine::Chunk c;
            c.T = most;
            // the marks inside it (one at its end is the callback's): the first into the engine's image, the later
            // ones through its ring, into pinned buffers alone
            for (auto mark = std::upper_bound(marks.begin(), marks.end(), c0);
                 mark != marks.end() && *mark < c0 + c.T;) {
                bool pinned = true;
                void* const h = ckpt_cut                                                   ? nullptr
                                : c.snap == 0                                              ? checkpoint_buffer(pinned)
                                : ckpt_via || c.marks.size() == (size_t) Engine::kMaxMarks ? nullptr
                                                                                           : cache->prepare_more();
                if (h != nullptr) {
                    inside.emplace_back(*mark, h);   // (its buffer fills as the chunk runs)
                    saved = *mark;
                    if (c.snap == 0) {
                        c.snap = (int) (*mark - c0);
                        c.host = static_cast<uint8_t*>(h);
                        c.pinned = pinned;
                    } else {
                        c.marks.push_back({(int) (*mark - c0), static_cast<uint8_t*>(h)});
                    }
                    ++mark;
                } else if (*mark == optional) {
                    mark = marks.erase(mark);
                    optional = 0;
                } else {
                    c.T = (int) (*mark - c0);
                    break;
                }
            }
            return c;
        };
        // (a prompt whose end the cache held: nothing to read, the engine's output there is back with its state)
        const int64_t got =
            r.fresh == 0 ? 0
                         : E.process(
                               ids.data() + r.reuse, r.fresh,
                               [&](int64_t done) -> bool {
                                   if (cache) settle_inside((int64_t) r.reuse + done);
                                   if (cache && done < r.fresh) {
                                       const int64_t here = (int64_t) r.reuse + done;
                                       const auto next = std::lower_bound(marks.begin(), marks.end(), here);
                                       bool take = next != marks.end() && *next == here;
                                       if (!take && here - saved >= every &&
                                           (next != marks.end() ? *next : (int64_t) ids.size()) - here >= E.tmax) {
                                           take = true;
                                           for (const ImgKey& k : r.ir.imgs)
                                               take = take && !(k.cell < here && here < k.cell + k.n);
                                       }
                                       if (take) checkpoint(here);
                                   }
                                   serve_print("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) r.fresh,
                                               ms_since(t0), (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
                                   if (n_active > 0 && done < r.fresh) {
                                       poll_control();
                                       // the slots decoding go on between a read's chunks (the last chunk's
                                       for (int w = 0; w < read_windows && n_active > 0; ++w)
                                           window();   // logits must stay for the first token)
                                   } else {
                                       poll_control();
                                   }
                                   if (in->stop.load() && done < r.fresh) {
                                       cancelled = true;
                                       return false;
                                   }
                                   return true;
                               },
                               cache ? &plan : nullptr);
        if (cache) settle_inside((int64_t) r.reuse + got);
        inside.clear();
        note((int64_t) r.reuse + got);
        if (cache && cache->whole_prompt && r.fresh > 1 && got == r.fresh && !cancelled) {
            // the prompt's end: its state and the logits the read left, before the first decode step moves them (not
            // after a read of one token - a stopped answer going on, as the server hands a request to a slot and
            // back: the conversation keeps the end of the prompt it was asked with)
            bool pinned = true;
            void* const h = checkpoint_buffer(pinned, true);
            if (h != nullptr && E.snap_state(static_cast<uint8_t*>(h), pinned, true))
                cache->checkpoint((int64_t) ids.size(), h, true);
        }
        ss.live.insert(ss.live.end(), ids.begin() + (long) r.reuse, ids.begin() + (long) r.reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : r.ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
            if (cache) cache->set(0, static_cast<const int32_t*>(nullptr), 0);
        }
        r.prompt_ms = r.begin_ms + ms_since(t0);
        if (cancelled) {
            if (cache) {
                E.snap_wait();
                cache->shed();
            }
            print_cache();
            lamina::program::print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) got);
            if (r.adm) serve_print("BADM %d 0\n", r.slot);
            cache_idle();
            return false;
        }
        return true;
    }

    /// The sampler, the penalties' history, prompt lookup's start and the first token
    void first_token(Request& r) {
        const Sampling& smp = r.rq.smp;
        const std::vector<int32_t>& ids = r.rq.ids;
        r.sp = sampler_params(smp);
        r.sp.logit_bias = r.bias;
        r.drawn = !plain_argmax(r.sp);   // a token by the request's chain on the GPU, else the greedy pick
        // the penalties' history: the prompt's text (as llama.cpp's sampler counts it: no picture's cells), then each
        // token emitted
        if (r.ir.imgs.empty()) {
            r.hist = ids;
        } else {
            std::vector<char> pic(ids.size(), 0);
            for (const ImgKey& k : r.ir.imgs)
                std::fill(pic.begin() + k.cell, pic.begin() + std::min<int64_t>(k.cell + k.n, (int64_t) ids.size()),
                          (char) 1);
            for (size_t c = 0; c < ids.size(); ++c)
                if (!pic[c]) r.hist.push_back(ids[c]);
        }
        r.d0 = Clock::now();
        r.looked0 = E.looked;
        if (!r.adm) E.look_start(r.hist);
        E.note_text(r.hist);         // (the draft head's subset or the whole vocabulary)
        if (!r.rq.score.empty()) {   // score=: the ids' log-probabilities from the logits the prompt left
            std::vector<float> row;
            E.host_logits(row);
            lamina::program::print_logprobs(r.rq.score, row.data(), E.m->g.n_vocab);
        }
        r.nx = r.drawn ? E.sampled(r.sp, r.hist) : E.greedy();
    }

    /// A BGEN request's first token and its slot: the slot decodes beside the others from the next window (BADM)
    void admit(Request& r) {
        const long long max_new = r.rq.max_new;
        const std::vector<int32_t>& ids = r.rq.ids;
        Engine::Sess& ss = E.sess[(size_t) r.s];
        if (r.nx < 0) {   // no finite logit: the slot is not taken, and its state is not continued
            ss.live.clear();
            ss.imgs.clear();
            if (cache) cache->poison(r.s);   // (nor is anything else the cache holds: forgotten at the next request)
            std::fprintf(stderr, "lamina batch: slot %d: non-finite logits after the prompt: the request ends\n",
                         r.slot);
            lamina::program::print_done({0, ids.size(), r.prompt_ms, ms_since(r.d0), proto::kFinishNonfinite, 0, 0,
                                         r.reuse, 0, 0, (long long) r.fresh, 0});
            serve_print("BADM %d 0\n", r.slot);
            return;
        }
        serve_print("T %d\n", r.nx);
        ++r.produced;
        r.hist.push_back(r.nx);
        const char* fin =
            lamina::program::finish_of(is_eos(r.nx), in->stop.load(), max_new <= 1 || E.pos() + 1 > E.ctx);
        const bool cont = fin == nullptr;
        print_cache();
        lamina::program::print_done({r.produced, ids.size(), r.prompt_ms, ms_since(r.d0),
                                     cont ? proto::kFinishLength : fin, 0, 0, r.reuse, 0, 0, (long long) r.fresh, 0});
        if (cont) {
            Slot& sl = slots[(size_t) r.slot];
            sl = Slot{};
            sl.active = true;
            sl.sess = r.s;
            sl.x = r.nx;
            sl.produced = 1;
            sl.max_new = max_new;
            sl.sp = r.sp;
            sl.hist = r.hist;
            sl.t0 = Clock::now();
            ss.active = true;
            ++n_active;
        }
        serve_print("BADM %d %d\n", r.slot, cont ? 1 : 0);
        std::fprintf(stderr,
                     "lamina batch: slot %d (session %d) takes a prompt of %zu tokens = %zu reused + %lld read in "
                     "%.0f ms (%.1f tok/s)%s\n",
                     r.slot, r.s, ids.size(), r.reuse, (long long) r.fresh, r.prompt_ms,
                     r.prompt_ms > 0 ? 1000.0 * (double) r.fresh / r.prompt_ms : 0.0, cont ? "" : ", done at once");
        if (cache) cache->log_summary();
        cache_idle();
    }

    /// A request alone: its tokens (T lines), speculative steps where the MTP block or prompt lookup drafts, to its
    /// end; the state's tokens kept
    void decode(Request& r) {
        const long long max_new = r.rq.max_new;
        const std::vector<int32_t>& ids = r.rq.ids;
        Engine::Sess& ss = E.sess[(size_t) r.s];
        // a request alone with the MTP block: speculative steps of mtp_d drafts, verified (a greedy request's text is
        // the greedy text, a sampled one's the text its draws give: a draft passes only as the token drawn); requests
        // beside others, one token at a time
        const bool spec = E.mtp_d > 0 && !r.adm;
        std::vector<int32_t> fix, drafts, look;
        int32_t picks[16];
        for (;;) {
            poll_loan();               // (the encoder's loan beside this request's decoding: its prompt is read)
            auto emit = [&](int t) {   // false: the answer ends here
                if (t < 0) {
                    r.finish = proto::kFinishNonfinite;
                    return false;
                }   // no finite logit: nothing of the row goes out
                serve_print("T %d\n", t);
                ++r.produced;
                r.hist.push_back(t);
                if (const char* f = lamina::program::finish_of(is_eos(t), in->stop.load(), r.produced >= max_new)) {
                    r.finish = f;
                    return false;
                }
                return true;
            };
            if (!emit(r.nx)) break;
            if (n_active > 0) window();
            look.clear();
            if (!r.adm && n_active == 0) {   // prompt lookup: the text before x is hist's but its last token
                look = E.look_up(r.hist, r.hist.size() - 1, r.nx, E.mtp_d);
                if ((int64_t) look.size() > E.ctx - E.pos() - 1)
                    look.resize((size_t) std::max<int64_t>(0, E.ctx - E.pos() - 1));
            }
            if ((spec || !look.empty()) && n_active == 0 &&
                E.pos() + std::max<int>(E.mtp_d, (int) look.size()) + 1 <= E.ctx) {
                const int a = E.spec_step(r.nx, fix, E.mtp_d, drafts, picks, &in->stop, r.drawn ? &r.sp : nullptr,
                                          &r.hist, &look);
                r.offered += (long long) drafts.size();   // the drafts made (--spec-min-p can end them early)
                r.accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches
                // them (a prompt that has the same tokens next reuses the state, any other reads from the start) and
                // never reads a token twice
                ss.live.push_back(r.nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                r.nx = picks[a];
                continue;
            }
            if (E.pos() + 1 > E.ctx) break;
            const int32_t one = r.nx;
            E.process(&one, 1, [](int64_t) {});
            ss.live.push_back(r.nx);
            fix.clear();
            r.nx = r.drawn ? E.sampled(r.sp, r.hist) : E.greedy();
        }
        if (std::strcmp(r.finish, proto::kFinishNonfinite) == 0) {   // the state holds the non-finite rows: not
                                                                     // continued
            ss.live.clear();
            ss.imgs.clear();
            if (cache) cache->poison(r.s);   // (nor is anything else the cache holds: forgotten at the next request)
            lamina::program::log_nonfinite();
        } else if (cache && ss.live.size() > ids.size()) {   // the tokens the state took while it decoded
            cache->set((int64_t) ids.size(), ss.live.data() + ids.size(), (int64_t) (ss.live.size() - ids.size()));
        }
        r.decode_ms = ms_since(r.d0);
    }

    /// CACHE and DONE, the request's line, the cache's work between requests
    void answer(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        if (cache) {
            cache->touch(r.s);
            E.snap_wait();   // (shed may free a buffer)
            cache->shed();
        }
        print_cache();
        lamina::program::print_done({r.produced, ids.size(), r.prompt_ms, r.decode_ms, r.finish, r.accepted, r.offered,
                                     r.reuse, 0, 0, (long long) r.fresh, 0});
        lamina::program::print_request_line(ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                                            "; session " + std::to_string(r.s) + ", drafts accepted " +
                                                std::to_string(r.accepted) + " of " + std::to_string(r.offered) + ", " +
                                                std::to_string(E.looked - r.looked0) + " windows looked up");
        if (cache) cache->log_summary();
        cache_idle();
    }

    int run() {
        if (E.n_sess > 1) serve_print("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        for (size_t a = 0; a < E.m->loras.size(); ++a) {   // the adapters, for the server's /lora-adapters
            const LoraAdapter& ad = E.m->loras[a];
            serve_print("ADAPTER {\"id\":%zu,\"path\":\"%s\",\"scale\":%.9g,\"alpha\":%.9g,\"rank\":%d,\"pairs\":%d,"
                        "\"task_name\":\"%s\",\"prompt_prefix\":\"%s\"}\n",
                        a, json_escape(ad.path).c_str(), (double) E.lora_default[a], (double) ad.alpha, ad.rank_max,
                        ad.pairs, json_escape(ad.task_name).c_str(), json_escape(ad.prompt_prefix).c_str());
        }
        print_cache();
        // the context, STOP honoured, the tokens an answer ends with and a turn's first (the server's batch slots')
        std::string eos;
        for (const int64_t id : E.m->end_ids) eos += (eos.empty() ? "" : ",") + std::to_string(id);
        serve_print("READY %d stop eos=%s turn=%lld\n", E.ctx, eos.c_str(), (long long) E.m->chat.im_start);
        in_process = lamina::program::serve_io().in_process;
        lamina::program::ServeInput input(false);   // (no exit work: Ctrl+C ends the process)
        in = &input;
        for (;;) {
            std::string line;
            const auto ahead = [this] { return cache && cache->write_ahead(); };   // (between requests)
            if (!(n_active == 0 ? in->next(line, ahead) : in->poll(line))) {   // (slots decoding: a window, not a wait)
                if (n_active == 0) return 0;
                window();
                continue;
            }
            if (line.empty()) continue;
            if (proto::has_fields(line, proto::kBStop)) {
                const int b = std::atoi(line.c_str() + proto::kBStop.size() + 1);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (proto::is_line(line, proto::kGen) || proto::is_line(line, proto::kGenI) ||
                       proto::is_line(line, proto::kBGen) || proto::is_line(line, proto::kBGenI)) {
                request(line);
            } else if (proto::has_fields(line, proto::kLend) || line == proto::kUnlend) {
                loan_line(line);
            } else if (line == proto::kQuit) {   // as the input's end: the running requests finish (STOP ends them
                                                 // first)
                in->quit();
            } else {
                serve_print("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E, const CacheOpts& cache) {
    Serve sv(E, cache);
    return sv.run();
}

/// The engine's run, or with `check_only` its command line's parse alone (no CUDA call, nothing loaded).
/// The engine's command line (run_engine's parse: lamina-engine's flag names where they mean the same thing)
struct Args {
    std::string model, tokens, force, dump_full, emb_file, kv = "fp16";
    std::string follow;   // --spec-follow: generate mode's drafts judged against these ids (a file's text)
    int ctx = kCtxDefault, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0,
        hybrid_rows = 128;
    bool ctx_auto = false;   // --max-context auto: the trained context, or the longest the GPUs hold (plan_stages)
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = 0;
    float spec_min_p = 0.f;
    int spec_lookup = 16;                       // --spec-lookup: prompt lookup's match (0: none)
    std::vector<int> stage_gpus, layer_split;   // the layer split: the GPUs (the first
                                                // the main one) and their layer counts
    std::vector<std::string> stage_reserve;     // --stage-reserve-mib: each GPU's reserve= in MiB ("-": by its use)
    std::vector<LoraSpec> lora_specs;           // --lora / --lora-scaled, in their order
    bool lora_no_apply = false;                 // --lora-init-without-apply: every adapter at scale 0 to start
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    CacheOpts cache_opts;
};

/// The command line into `o`, the adapters' headers read now: 0, else the exit code with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
    auto int_list = [](const std::string& v) {
        std::vector<int> out;
        for (size_t i = 0; i < v.size();) {
            const size_t j = v.find(',', i);
            out.push_back(std::atoi(v.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
            if (j == std::string::npos) break;
            i = j + 1;
        }
        return out;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "lamina: %s needs a value\n", a.c_str());
                throw Fatal{2};
            }
            return argv[++i];
        };
        // lamina-engine's names where they mean the same thing (the family switch passes its command line on)
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--max-new") o.n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") o.graph = false;
        else if (a == "--pool-workers") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by lamina-engine before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {
        }   // --tokens decodes greedily here anyway
        else if (a == "--serve")
            o.serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") {
            const std::string v = next();
            o.ctx_auto = v == "auto";
            o.ctx = o.ctx_auto ? kCtxDefault : std::atoi(v.c_str());
        } else if (a == "--chunk" || a == "--prefill") {
            const std::string v = next();
            o.chunk = v == "auto" ? 0 : std::atoi(v.c_str());
        } else if (a == "--tokens") o.tokens = next();
        else if (a == "--tokens-file") {
            if (const std::string e = lamina::program::read_tokens_file(next(), o.tokens); !e.empty()) {
                std::fprintf(stderr, "lamina: %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--n") o.n_gen = std::atoi(next().c_str());
        else if (a == "--force") o.force = next();
        else if (a == "--spec-follow") {
            if (const std::string e = lamina::program::read_tokens_file(next(), o.follow); !e.empty()) {
                std::fprintf(stderr, "lamina: --spec-follow: %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--emb")
            o.emb_file = next();   // --tokens with pictures: a lamina-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") o.dump_full = next();
        else if (a == "--bench-pp") o.bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") o.bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") o.graph = false;
        else if (a == "--no-warmup") o.warm = false;
        else if (a == "--drafts-per-step") o.mtp_d = std::atoi(next().c_str());   // the GGUF's own MTP block's drafts
        else if (a == "--drafter" || a == "--mtp" || a == "--dspark" || a == "--dfly") {
            // a drafter file, which this family has no use for; --mtp N, a number, is the earlier releases'
            // --drafts-per-step, taken with a warning so their configs still start
            const std::string v = next();
            if (!lamina::is_drafter_flag(a, v)) {
                o.mtp_d = std::atoi(v.c_str());
                std::fprintf(stderr,
                             "lamina: --mtp %s is --drafts-per-step %s on this path (--drafter names a drafter "
                             "file)\n",
                             v.c_str(), v.c_str());
            } else {
                std::fprintf(stderr,
                             "lamina: ignoring %s %s (this family drafts with the GGUF's own MTP block: "
                             "--drafts-per-step N)\n",
                             a.c_str(), v.c_str());
            }
        } else if (a == "--draft-vocab")
            o.draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--kv") o.kv = next();             // the K / V cache's format: fp16 or q8_0
        else if (a == "--spec-min-p")
            o.spec_min_p = (float) std::atof(next().c_str());   // drafts while this sure (0: all of them)
        else if (a == "--spec-lookup")
            o.spec_lookup = std::max(0, std::atoi(next().c_str()));   // prompt lookup's match (0: none)
        else if (a == "--vision")
            o.vision = true;                                                              // pictures (GENI): the
                                                                                          // encoder is lamina-vision's
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") o.batch_mtp = true;   // ... each verifying an MTP proposal
        else if (a == "--expert-vram") o.expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") o.expert_slots = std::atoi(next().c_str());
        else if (a == "--stage-gpus")
            o.stage_gpus = int_list(next());   // CUDA ordinals: the family switch's --second-gpu
        else if (a == "--layer-split")
            o.layer_split = int_list(next());    // a layer count per GPU (default: fill the first)
        else if (a == "--stage-reserve-mib") {   // the cards' reserve=, in --stage-gpus' order
            o.stage_reserve.clear();
            const std::string v = next();
            for (size_t at = 0; at <= v.size();) {
                const size_t j = std::min(v.find(',', at), v.size());
                o.stage_reserve.push_back(v.substr(at, j - at));
                at = j + 1;
            }
        } else if (a == "--hybrid-rows") o.hybrid_rows = std::atoi(next().c_str());
        else if (a == "--lora" || a == "--lora-scaled") {
            // llama.cpp's: --lora F[,F] at scale 1, --lora-scaled F:S[,F:S] (the scale after the last ':', so that a
            // drive's colon stays the path's)
            const std::string v = next();
            for (size_t at = 0; at <= v.size();) {
                const size_t comma = std::min(v.find(',', at), v.size());
                const std::string item = v.substr(at, comma - at);
                at = comma + 1;
                if (item.empty()) continue;
                LoraSpec sp;
                sp.path = item;
                if (a == "--lora-scaled") {
                    const size_t c = item.rfind(':');
                    char* e = nullptr;
                    const float s_ = c == std::string::npos ? 0.f : std::strtof(item.c_str() + c + 1, &e);
                    if (c == std::string::npos || c == 0 || e == item.c_str() + c + 1 || *e != '\0' ||
                        !std::isfinite(s_)) {
                        std::fprintf(stderr, "lamina: --lora-scaled takes FNAME:SCALE[,FNAME:SCALE], not '%s'\n",
                                     item.c_str());
                        return 2;
                    }
                    sp.path = item.substr(0, c);
                    sp.scale = s_;
                }
                o.lora_specs.push_back(sp);
            }
        } else if (a == "--lora-init-without-apply")
            o.lora_no_apply = true;               // loaded at scale 0: a request names its own
        else if (o.cache_opts.parse(a, next)) {   // --serve's prompt cache (every path's flags)
        } else if (a.rfind("--control-vector", 0) == 0 || a.rfind("--cvec-", 0) == 0) {   // not a skip: it steers
            std::fprintf(stderr, "lamina: %s: control vectors run on Qwen3.8-Flash-Next's engine only\n", a.c_str());
            return 2;
        } else {   // under --serve too: a flag this path does not have is refused, not skipped
            std::fprintf(stderr, "lamina: unknown argument for Qwen3.6-35B-A3B and Qwen3.8-27B: %s\n", a.c_str());
            std::fprintf(stderr,
                         "usage: lamina-q36 --model GGUF [--max-context 32768|auto] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --model is required\n");
        return 2;
    }
    if (o.mtp_d < 0 || o.mtp_d > 7) {
        std::fprintf(stderr, "lamina: --drafts-per-step takes 0 .. 7\n");
        return 2;
    }
    if (o.chunk < 0 || o.chunk > 4096 || o.ctx < 256) {
        std::fprintf(stderr, "lamina: bad --chunk / --max-context\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "q8_0") {
        std::fprintf(stderr, "lamina: --kv takes fp16 or q8_0 on this path\n");
        return 2;
    }
    for (const LoraSpec& sp : o.lora_specs) {   // the adapters' headers now (no GPU yet): a wrong file fails a check
                                                // too
        try {
            const lamina::GgufFile f(sp.path);
            if (const std::string pe = lamina::core::lora_file_problem(f); !pe.empty()) {
                std::fprintf(stderr, "lamina: --lora %s: %s\n", sp.path.c_str(), pe.c_str());
                return 2;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "lamina: --lora %s: %s\n", sp.path.c_str(), ex.what());
            return 2;
        }
    }
    return 0;
}

/// The stages: the model's load over the GPUs, an engine a stage, the prompt chunk (--chunk auto: the largest that
/// fits), each stage's buffers and experts, the adapters' scales a request starts with: 0, else the exit code
/// with the reason on stderr
int setup(Args& o, Model& m, std::vector<std::unique_ptr<Engine>>& stages) {
    // every kernel loaded with the context, not in the first prompt
    lamina::platform::set_env("CUDA_MODULE_LOADING", "EAGER", false);
    if (o.stage_gpus.empty()) {
        int cur = 0;
        CK(cudaGetDevice(&cur));
        o.stage_gpus.push_back(cur);
    }
    for (size_t i = 0; i < o.stage_reserve.size() && i < o.stage_gpus.size(); ++i)
        if (const std::string& r = o.stage_reserve[i]; !r.empty() && r != "-")
            set_vram_reserve(o.stage_gpus[i], (size_t) std::max(0LL, std::atoll(r.c_str())) << 20);
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (o.stage_gpus.size() > 1) lamina::core::PeerLinks::get().check(o.stage_gpus);
    if (o.stage_gpus.size() > 1 && o.batch > 1) {
        std::fprintf(stderr, "lamina: the batch slots (\"parallel\" / --batch) run on one GPU: drop --second-gpu or "
                             "--batch\n");
        return 2;
    }
    m.kv_q8 = o.kv == "q8_0";
    std::string err;
    try {
        if (!load(o.model, m, err, o.mtp_d > 0, o.stage_gpus, o.layer_split, o.ctx, o.ctx_auto,
                  o.chunk > 0 ? o.chunk : 2048, o.lora_specs)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lamina: %s\n", e.what());
        return 1;
    }
    // a stage per GPU, chained; stage 0 drives them
    for (size_t i = 0; i < m.stage_dev.size(); ++i) stages.push_back(std::make_unique<Engine>());
    for (size_t i = 0; i < stages.size(); ++i) {
        Engine& S = *stages[i];
        S.dev = m.stage_dev[i];
        S.l0 = i == 0 ? 0 : m.stage_end[i - 1];
        S.l1 = m.stage_end[i];
        S.split = stages.size() > 1;
        S.nxt = i + 1 < stages.size() ? stages[i + 1].get() : nullptr;
        S.lst = stages.back().get();
        S.use_graph = o.graph;
    }
    Engine& E = *stages[0];
    if (E.split) {
        std::string where;
        for (size_t i = 0; i < stages.size(); ++i)
            where += std::string(i ? ", " : "") + "layers " + std::to_string(stages[i]->l0) + "-" +
                     std::to_string(stages[i]->l1 - 1) + " on GPU " + std::to_string(stages[i]->dev);
        std::fprintf(stderr, "lamina: the layer split: %s (the head%s on the last)\n", where.c_str(),
                     m.has_mtp ? " and the MTP block" : "");
        if (o.chunk == 0) o.chunk = 2048;   // every expert in VRAM: MMQ's rows at a 2048-token chunk
    }
    if (o.chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit
        // (a prompt chunk streams every layer's experts over PCIe
        // once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve,
        // and what the sessions' K / V take past 8K cells: per cell
        // a session's K / V and the decode attention's partials
        const double GiB = (double) (1ull << 30);
        const int ns = std::max(1, o.batch);
        int kv_layers = m.has_mtp ? 1 : 0;   // the attention layers' K / V and the MTP block's
        for (const Layer& L : m.layers) kv_layers += L.attn ? 1 : 0;
        const double kv_one = (double) kv_layers * (double) m.g.n_head_kv * (double) m.kv_row() * 2.0,
                     kv_shared = 512.0;
        const double sess_extra =
            std::max(0.0, (double) o.ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
        // (the main card's reserve past kVramReserve: the desktop's share, or its reserve=)
        const double past = (double) reserve_past(E.dev);
        const double want = std::max(0.0, (double) experts + 1.1 * GiB + sess_extra + past);
        const bool fits =
            o.expert_slots <= 0 && (o.expert_vram < 0 ? want <= (double) fr : (double) experts <= o.expert_vram * GiB);
        o.chunk = fits ? 512 : 2048;
        if (fits && o.expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512
            // 3390, 1024 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow
            // by about 0.5 MiB per token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches
            // by 50 KB per cell and session.  With several slots a long prompt would hold the other slots' windows for
            // a whole chunk: 1024 at most there. (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of
            // buffers + K / V; the free room after init must still hold every expert and the 0.77 GiB reserve, or
            // place_experts goes hybrid) (a loan asked of the card, kVramReserve: the chunk leaves it free as well)
            const int cap = ns > 1 ? 1024 : 4096;
            const double loan_room = (double) loan_keep(E.dev);
            for (int c : {4096, 2048, 1024})
                if (c <= cap &&
                    (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * kMiB + sess_extra + loan_room + past <=
                        (double) fr) {
                    o.chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the
            // chunk's buffers would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            o.chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (std::getenv("LAMINA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "lamina: chunk rule: free %.2f GiB, main experts %.2f GiB, chunk %d\n", fr / kGiB,
                         experts / kGiB, o.chunk);
    }
    for (auto& S : stages) {
        S->init(m, o.ctx, o.chunk, o.batch, o.vision, o.serve_mode && o.cache_opts.chain > 0);
        if (!place_experts(m, *S, o.expert_vram, o.cpu_threads, o.hybrid_rows, o.expert_slots, o.serve_mode, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        if (E.split && m.hybrid) {
            std::fprintf(stderr,
                         "lamina: the layers of GPU %d do not fit its VRAM beside their K / V: --layer-split moves "
                         "layers, a shorter --max-context frees VRAM\n",
                         S->dev);
            return 1;
        }
    }
    for (auto& S : stages)   // a loan the server's image encoder asked of a
                             // stage's card (kVramReserve): what it will be
        if (const size_t loan = (size_t) lamina::core::gpu_loan_asked(S->dev); loan > 0) {
            size_t fr = 0, tot = 0;
            S->on();
            CK(lamina::core::device_mem_info(&fr, &tot));
            if (S->stage_bytes >= loan)
                std::fprintf(stderr,
                             "lamina: the image encoder borrows GPU %d's staging buffers for a picture (%.2f GiB; "
                             "its %zu MiB fit)\n",
                             S->dev, (double) S->stage_bytes / (1 << 30), loan >> 20);
            else
                std::fprintf(stderr,
                             "lamina: the image encoder borrows %zu MiB of GPU %d's free VRAM for a picture: %zu "
                             "MiB are free now%s\n",
                             (loan + kLoanFree) >> 20, S->dev, fr >> 20,
                             fr >= loan + kLoanFree ? ""
                                                    : ", too little (the model's placement comes first): the server "
                                                      "encodes elsewhere");
        }
    // each stage's hand-off to the next (its x, by cudaMemcpyPeerAsync): the pair's peer access (core::PeerLinks)
    std::vector<std::pair<int, int>> crossings;
    for (size_t i = 0; i + 1 < stages.size(); ++i) crossings.emplace_back(stages[i]->dev, stages[i + 1]->dev);
    if (!crossings.empty()) lamina::core::PeerLinks::get().setup(crossings, "the layer split's hand-offs between them");
    E.on();
    // every tensor is in VRAM or the pinned arena: the file's mapping goes (its pages stay in the OS's file cache, out
    // of the process's working set)
    m.mtp.src_g = m.mtp.src_u = m.mtp.src_d = nullptr;
    for (Layer& L : m.layers) L.src_g = L.src_u = L.src_d = nullptr;
    m.file.reset();
    E.on();
    // the adapters' scales a request that names none takes (every session starts with them)
    E.lora_default.assign(o.lora_specs.size(), 0.f);
    for (size_t a = 0; a < o.lora_specs.size(); ++a) E.lora_default[a] = o.lora_no_apply ? 0.f : o.lora_specs[a].scale;
    for (Engine::Sess& ss : E.sess) ss.lora = E.lora_default;
    return 0;
}

/// The drafts' settings of every stage, prompt lookup, the batch's MTP proposals, the warm-up
void start(Args& o, const Model& m, std::vector<std::unique_ptr<Engine>>& stages) {
    Engine& E = *stages[0];
    E.reset();
    for (auto& S : stages) {
        S->mtp_d = m.has_mtp ? o.mtp_d : 0;
        S->draft_n = std::max(0, o.draft_vocab);
        S->draft_min_p = o.spec_min_p;
    }
    if (o.spec_lookup > 0)   // (the first stage's: its requests' loop drafts)
        E.sfx = std::make_unique<lamina::spec::SuffixDrafter>(o.spec_lookup, 32, (size_t) std::max(4096, o.ctx));
    E.bmtp = o.batch_mtp && E.n_sess > 1 && E.mtp_d > 0;
    if (o.batch_mtp && !E.bmtp)
        std::fprintf(stderr, "lamina: --batch-mtp needs --batch N (2 or more) and --drafts-per-step N: ignored\n");
    if (E.mtp_d > 0) stages.back()->draft_tail();   // (the head's stage: the special tokens' rows past draft_n)
    if (o.warm) E.warmup();
}

/// The bench mode (--bench-pp, --bench-tg: llama-bench's shapes) or generate mode (--tokens with --emb's
/// pictures, --n tokens greedy or drafted, --force's ids fed in their place, --dump-full-logits)
int generate(Engine& E, const Model& m, Args& o) {
    if (o.bench_pp > 0 || o.bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        if (o.bench_tg < 0 || (int64_t) std::max(o.bench_pp, 1) + o.bench_tg + 8 > E.ctx) {
            std::fprintf(stderr, "lamina: --bench-pp %d and --bench-tg %d exceed the context (%d)\n", o.bench_pp,
                         o.bench_tg, E.ctx);
            return 2;
        }
        std::vector<int32_t> toks((size_t) std::max(o.bench_pp, 1));
        std::mt19937 rng(1234);
        constexpr uint32_t kBenchIds = 200000;   // the bench's random ids: under every vocabulary of this path
        for (auto& t : toks) t = (int32_t) (rng() % kBenchIds);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            E.sync_all();
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < o.bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            serve_print("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), o.bench_tg,
                        o.bench_tg > 0 ? (double) o.bench_tg / (tg_ms / 1000.0) : 0.0);
        }
        return 0;
    }
    if (o.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens, --serve or --bench-pp is required\n");
        return 2;
    }
    std::vector<int32_t> prompt, forced;   // (as a request's: the vocabulary's ids, the context)
    if (const std::string e =
            lamina::program::gen_inputs(o.tokens, o.force, m.g.n_vocab, E.ctx - 8, prompt, forced, o.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    // --spec-follow: the text the drafted run emits (the model's picks left aside), the run as long as it at most
    std::vector<int32_t> follow;
    if (std::string e; !o.follow.empty() && (!lamina::program::parse_id_list(o.follow.c_str(), follow, e) ||
                                             follow.empty() || E.mtp_d <= 0 || !forced.empty())) {
        std::fprintf(stderr, "lamina: --spec-follow takes a list of ids, with --drafts-per-step and no --force%s%s\n",
                     e.empty() ? "" : ": ", e.c_str());
        return 2;
    }
    if (!follow.empty()) o.n_gen = std::min(o.n_gen, (int) follow.size());
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!o.emb_file.empty()) {
        if (!o.vision) {
            std::fprintf(stderr, "lamina: --emb needs --vision\n");
            return 2;
        }
        ImgReq ir;
        const std::string ve = build_images(o.emb_file, prompt, m.g.n_embd, {}, m.chat, ir);
        if (!ve.empty()) {
            std::fprintf(stderr, "lamina: %s\n", ve.c_str());
            return 2;
        }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "lamina: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    struct FileClose {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    std::unique_ptr<std::FILE, FileClose> ff;   // --dump-full-logits' file, closed at every return
    if (!o.dump_full.empty()) {
        ff.reset(std::fopen(o.dump_full.c_str(), "wb"));
        if (!ff) {
            std::fprintf(stderr, "lamina: --dump-full-logits: cannot write %s\n", o.dump_full.c_str());
            return 2;
        }
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts, text(prompt);   // (text: the prompt, then each token decided)
        int32_t picks[16];
        E.look_start(text);
        E.note_text(text);
        int nx = follow.empty() ? E.greedy() : follow[0];
        while ((int) gen.size() < o.n_gen) {
            gen.push_back(nx);
            text.push_back(nx);
            if ((int) gen.size() >= o.n_gen) break;
            // following: the window's rows take the text's tokens after x, as many drafts as it has tokens left
            const size_t k = gen.size();
            const int64_t left = follow.empty() ? INT64_MAX : (int64_t) (follow.size() - 1 - k);
            std::vector<int32_t> look = E.look_up(text, text.size() - 1, nx, E.mtp_d);
            const int64_t cap = std::min<int64_t>(E.ctx - E.pos() - 1, left);
            if ((int64_t) look.size() > cap) look.resize((size_t) std::max<int64_t>(0, cap));
            const int a = E.spec_step(nx, fix, (int) std::min<int64_t>(E.mtp_d, left), drafts, picks, nullptr, nullptr,
                                      nullptr, &look, follow.empty() ? nullptr : follow.data() + k);
            offered += (long long) drafts.size();
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < o.n_gen; ++i) {
                gen.push_back(drafts[(size_t) i]);
                text.push_back(drafts[(size_t) i]);
            }
            nx = picks[a];
        }
        gen.resize((size_t) o.n_gen);
        lamina::program::print_gen(gen);
        std::fprintf(stderr,
                     "lamina: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%), %lld windows looked up\n",
                     prompt.size(), pp_ms, gen.size(), ms_since(t1), gen.size() / (ms_since(t1) / 1000.0), E.mtp_d,
                     accepted, offered, offered ? 100.0 * accepted / offered : 0.0, (long long) E.looked);
        return 0;
    }
    for (int i = 0; i < o.n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff.get());
        }
        if (i + 1 == o.n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    ff.reset();
    lamina::program::print_gen(gen);
    std::fprintf(stderr, "lamina: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}

static int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    Model m;
    std::vector<std::unique_ptr<Engine>> stages;
    if (const int rc = setup(o, m, stages); rc != 0) return rc;
    Engine& E = *stages[0];
    struct Report {
        Engine& E;
        ~Report() {
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr,
                         "lamina: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n",
                         E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0, E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
        }
    } report{E};
    start(o, m, stages);
    if (o.serve_mode) return serve(E, o.cache_opts);
    return generate(E, m, o);
}

}   // namespace lamina::qwen35

int lamina::qwen35::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::qwen35::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
