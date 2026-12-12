// src/gemma4/gemma4_engine.hpp - the engine path of Gemma 4 (GGUF architecture gemma4: E2B to 31B), a driver
// of its own built from the engine's kernels and src/gemma4/gemma4_kernels.cuh:
//
//   * the model as lamina/gemma4/geometry.hpp reads it (llama.cpp's src/models/gemma4.cpp is the reference); every
//     weight in VRAM in its GGUF blocks: the products on the native MMVQ (a decode or verify window: q8_1
//     activations) and on llama.cpp's MMQ (a prompt chunk), F16 and BF16 matrices on float activations; the
//     26B-A4B's experts as native blobs, grouped per expert in a window, sorted by expert for MMQ in a prompt chunk;
//     E2B's and E4B's per-layer inputs' table in pinned RAM;
//   * a layer split: each GPU its stage's layers, their cells and buffers of its own (a Card), the rows handed from
//     one to the next by a peer copy; the last holds the embedding (its rows go to the first), the head and the
//     drafter;
//   * T rows at consecutive positions through every layer: q, k, v normed and rotated, the full layers' cells by
//     position over the context, the window layers' in rings of the window and a window's rows (E2B's and E4B's later
//     layers q alone, over the cells of the last layer of their kind that keeps its own); the attention
//     flash-decoding in a window, flash attention on the tensor cores in a prompt chunk (gemma4_fa.cuh); the GELU MLP
//     (and the experts beside it); the head the embedding, soft-capped;
//   * the drafter (gemma4-assistant, --drafter): its layers' queries over the model's last window and full layers'
//     cells, a draft at a time at the next position, verified in a window of the model's;
//   * generate mode: --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (parity runs against llama.cpp).
// The engine's methods: gemma4_engine.cu holds those that launch kernels (it alone includes the kernel header),
// gemma4_engine.cpp the host's; the model and its loading: gemma4_model.hpp, gemma4_load.cpp; the protocol and the
// command line: gemma4_serve.cpp.
#pragma once

#include "gemma4_model.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/gemma4/engine.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/accept_drafts.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lamina::gemma4 {

namespace MMQ = lamina::prefill::mmq;
namespace proto = lamina::program::proto;
using Clock = std::chrono::steady_clock;
using lamina::core::ms_since;
#define CK(x) LAMINA_CK(x)

/// A layer's K / V cells on the device (gemma4_kernels.cuh's Cells): a full layer's by position, a window layer's ring
struct LayerCells {
    __half* k = nullptr;
    __half* v = nullptr;
    int cap = 0;    // cells a KV head
    int ring = 0;   // > 0: a ring of that many cells (a window layer)
};

constexpr int kChunkCells = 256;     // the decode attention's cells a chunk in a full layer, the context's granularity
constexpr int kSwaChunkCells = 64;   // ... in a window layer (more blocks over its few cells)
constexpr int kNoImage = -1;         // Engine::pimg: no image of the input yet
constexpr int kQ81Image = -2;        // ... the MMVQ's q8_1 image in xq (MMQ's: its format's MMQ::ds_layout)
constexpr int kF16Image = -3;        // Engine::p16: x16 holds the input in F16
constexpr int kBF16Image = -4;       // ... in BF16

/// A matrix of 16-bit floats (F16, BF16): float activations, not the MMVQ's q8_1
inline bool float_matrix(const Mat& w) { return w.type == lamina::GgmlType::F16 || w.type == lamina::GgmlType::BF16; }

/// What a forward works with on one GPU: its stream, its rows' buffers, its products' and attention's scratch, the
/// graphs of its part of a window's forward.  One GPU: the engine's own; a layer split: a card a stage (Engine::cards),
/// the one the engine works on swapped into it (use_card).  The last card's alone: the logits, the picks, the drafter's
/// buffers and hlast.
struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;   // a layer split: the point a hand-off waits for

    // ---- buffers ([tmax] rows)
    float *x = nullptr, *h = nullptr, *h2 = nullptr, *ri = nullptr, *qp = nullptr, *kp = nullptr, *vp = nullptr,
          *qr = nullptr, *att = nullptr, *o = nullptr, *fg = nullptr, *fu = nullptr, *mlp = nullptr, *moe = nullptr,
          *erows = nullptr, *ewts = nullptr, *hfin = nullptr, *logits = nullptr;
    void *xq = nullptr, *escr = nullptr;   // q8_1 activations (the widest input), the experts' scratch
    void* xil = nullptr;                   // a window's q8_1 columns interleaved (native_quantize_q8_1_il)
    int32_t *tok_pos = nullptr, *tok = nullptr, *pos0 = nullptr, *pick = nullptr, *ids = nullptr;   // pos0, then tok
    // the per-layer inputs (E2B, E4B): the rows' [T][n_layers][n_ple], and the tokens whose table rows they read (a
    // picture's rows: token 0's, as llama.cpp reads them)
    float* ple_in = nullptr;
    int32_t* ple_tok = nullptr;
    int32_t* hpin = nullptr;   // pinned staging: [0] the position, [1..] the tokens
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    void* argmax_scratch = nullptr;
    // the decode attention's partials: [rows][heads][chunks] of the widest head
    float *pacc = nullptr, *pm = nullptr, *pl = nullptr;
    float* d_img = nullptr;     // the request's picture rows [n][n_embd] (the first card's)
    size_t img_cap = 0;         // floats
    int32_t* d_map = nullptr;   // [2 tmax] a forward's row -> picture row (-1: text), then the last position each row
                                // sees in a window layer (its own; a picture row's: its picture's last)
    int32_t* h_map = nullptr;   // pinned
    bool map_on = false;

    // ---- a prompt chunk's (T > kMaxT)
    std::unique_ptr<MMQ::Context> mctx;
    void* mq_x = nullptr;        // MMQ's image of a product's input (an expert entry's gathered rows too)
    const float* px = nullptr;   // the input quant() named last (a window's too), and the image xq or mq_x holds of it
    int pn = 0, pimg = kNoImage;
    uint16_t* x16 = nullptr;               // [tmax][widest input] the chunk's input in that matrix's 16-bit form
    int p16 = kNoImage;                    // the form x16 holds px in (kF16Image, kBF16Image)
    __half *sk = nullptr, *sv = nullptr;   // a window layer's own K and V [tmax][HKV][hd] until the chunk is done
    // the experts' entries sorted by expert (expert_groups.cuh's sort_entries), MMQ's row map, their products' rows
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int64_t ident_rows = 0;
    int32_t* hroute = nullptr;                                  // pinned: the most rows an expert has, then the bounds
    float *lg_r = nullptr, *mq_gu = nullptr, *mq_h = nullptr;   // (mq_gu, mq_h: the BF16 experts' in a window too)
    void* mq_hq = nullptr;
    uint16_t* ex16 = nullptr;   // the BF16 experts' rows in a prompt chunk, sorted by expert and rounded to BF16
    lamina::kernels::GemmScratch gscr;

    // ---- the drafter (Model::drafter)
    float *d_x = nullptr, *d_h = nullptr, *d_in = nullptr, *d_emb = nullptr, *d_hn = nullptr, *d_logits = nullptr;
    int32_t* d_pick = nullptr;
    int32_t* d_pos = nullptr;   // [0] the drafts' position (the next), [1] the cell before it (the last they see)
    /// the drafter's words from and to the host: d_pos' two, the first step's token (d_pick's), a step's pick back
    struct DraftWords {
        int32_t pos[2];
        int32_t tok, pick;
    };
    DraftWords* h_draft = nullptr;   // pinned
    float* hlast = nullptr;          // the last processed row's normed hidden (the drafter's seed)

    // ---- graphs: [T] its part of a forward of T rows (decode and verify windows), the drafter's step
    cudaGraphExec_t gx[kMaxT + 1] = {};
    cudaGraphExec_t gdraft = nullptr;
};

struct Engine : Card {
    const Model* m = nullptr;
    int64_t ctx = 0;            // the full layers' cells
    int64_t ring = 0;           // a window layer's ring: the window and a window's rows
    int tmax = kMaxT;           // rows a forward takes: a prompt chunk's (--prefill), at least a window's
    int64_t pos = 0;            // cells holding a processed token
    std::vector<int32_t> seq;   // the tokens in the state, in order
    bool use_graphs = true;
    bool use_mmq = false;        // a prompt chunk's products on MMQ (every matrix's format and width takes it, on every
                                 // card), else the MMVQ's pieces
    bool float_mats = false;     // a matrix is F16 or BF16 (float_matrix): a prompt chunk's input rounded into x16
    bool bf16_experts = false;   // a layer's experts are BF16 (float activations: experts_rows, experts_gemm)
    int drafts = 0;              // drafts a window (0: none)
    std::vector<LayerCells> cells;
    int chunks_full = 0, chunks_swa = 0;   // a full layer's chunks over the context, a window layer's
    // pictures (--vision): a forward's rows that take a picture's rows in place of the embedding's; in the window
    // layers a picture's rows see the whole picture, as mtmd decodes it (non-causal, its window kept)
    bool vision = false;
    const lamina::program::ImageCells* img = nullptr;   // the request's pictures (null: none)
    bool img_held = false;                              // d_img holds them (feed's first chunk uploads them)

    // ---- a layer split: each stage's card, the current one's slot empty (its card is the engine's); one GPU: none
    std::vector<Card> cards;
    int cur = 0;
    int n_cards() const { return std::max<int>(1, (int) cards.size()); }
    bool last_card() const { return cur + 1 == n_cards(); }
    /// Card s's state into the engine (the current one's back in its slot), its GPU current
    void use_card(int s);
    /// f() on each card in turn, the last current after
    template <class F> void each_card(F f) {
        for (int s = 0; s < n_cards(); ++s) {
            use_card(s);
            f(s);
        }
    }
    /// The current card's x rows [T][n_embd] to card `to`'s, its stream after them (and they after its earlier work)
    void hand(int to, int T);

    // ---- sampling (the last card's)
    lamina::program::HeadSampler sampler{kMaxT};
    lamina::program::BiasRow logit_bias;

    /// The buffers and cells on each card for `max_ctx` cells (0: what every card's free VRAM above its `reserve`, one
    /// a stage, holds, up to the trained context) and prompt chunks of `prefill` rows (kMaxT or fewer: the decode's
    /// forwards), doubled up to `prefill_max` while each card holds the whole context beside them
    void init(Model& model, int64_t max_ctx, int prefill, int prefill_max, const std::vector<uint64_t>& reserve);
    /// The VRAM a card's part of the engine takes beside its weights and cells, from the model's geometry: its rows'
    /// buffers at a prompt chunk of `rows` (MMQ's, `float_mats`: the F16 and BF16 matrices' input), the decode
    /// attention's partials over `ctx` cells and kCardSlack (gemma4_load.cpp's plan)
    static uint64_t card_bytes(const Model& m, int rows, int64_t ctx, bool float_mats, bool bf16_experts);
    /// The sizes row_buffers settles beside the buffers: the split sums' scratch bytes, MMQ's row map's rows
    struct RowSizes {
        size_t gemm_scratch = 0;
        int64_t ident_rows = 0;
    };
    /// The buffers a forward of T rows takes, each through take(buffer, count): CountBytes's bytes or AllocZero's
    /// allocation (gemma4_engine.cpp)
    template <class Take> RowSizes row_buffers(int T, Take& take);
    void reset();   // a fresh sequence
    /// Layer li has cells of its own (not a shared layer's, which reads an earlier layer's)
    bool own_cells(size_t li) const { return m->layers[li].kv_layer == (int) li; }

    /// The rows' tokens and position on the device (pinned staging)
    void put_tokens(const int32_t* toks, int T);
    /// A prompt chunk's rows from position pos: at most T, fewer where a picture of img would be split (a picture
    /// starts the next chunk)
    int chunk_rows(int T) const;
    /// img's rows for the T rows from position pos: d_img (the request's, once), d_map, map_on
    void stage_pictures(int T);
    /// T <= kMaxT rows (put_tokens' tokens) at the position `pos` through every layer; the last `heads` rows' logits
    /// (soft-capped) in `logits` and their greedy picks in `pick` (the last card's, current after).  The position does
    /// not move (advance()).
    void forward(int T, int heads);
    /// The current card's part of it: its layers (a graph's body in a window)
    void forward_part(int T, int heads);
    void part_body(int T, int heads);
    void advance(int T) { pos += T; }
    /// The tokens at the position, in forwards of up to tmax rows; the last row's logits stay.  on_chunk(done) after
    /// each forward, false: the read ends there (the tokens read are returned).
    int64_t feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk = nullptr);
    /// Logits row r (host)
    void host_logits(int r, std::vector<float>& out);
    /// The greedy picks of the last forward's head rows (host)
    void host_picks(int n, int32_t* out);
    /// The next token by a request's chain from logits row r
    int32_t pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist);
    /// One token at the position through the model: its logits in row 0
    void step(int32_t t);

    // ---- the forward's parts
    void layer(int li, int T);
    void attention(const Layer& L, int li, int T);
    void ffn(const Layer& L, int li, int T);
    /// The per-layer inputs of the forward's T rows (ple_in) from x, the scaled embedding: E2B's and E4B's
    void ple_inputs(int T);
    void experts(const Layer& L, int T);
    /// The experts of rows r0 .. r0 + T - 1 (T <= kMaxT): grouped by expert on the native kernels
    void experts_rows(const Layer& L, int r0, int T);
    /// A prompt chunk's router (its logits as one product), each row's picks, the entries sorted by expert (the most
    /// rows one has and the bounds in hroute)
    void route_sorted(const Layer& L, int T);
    /// A prompt chunk's experts on MMQ: gate+up and down a launch each
    void experts_mmq(const Layer& L, int T);
    /// A prompt chunk's BF16 experts: each expert's rows rounded to BF16 (as llama.cpp's cuBLAS path rounds them), its
    /// gate+up and down on the tensor cores
    void experts_gemm(const Layer& L, int T);
    /// The input of the products after it: T rows of n (a window's q8_1 image in xq at once, 2+ rows interleaved in
    /// xil too; a prompt chunk's made by mm() for its matrix's format, once for the formats of one image)
    void quant(const float* in, int n, int T);
    /// out [T][n_out] = W in (quant's input)
    void mm(const Mat& w, float* out, int T);
    /// mm for an F16 or BF16 matrix: a window's on llama.cpp's MMVF, a prompt chunk's on the tensor cores
    void mm_float(const Mat& w, float* out, int T);
    void head(const float* hn, int rows, float* lg, int32_t* pk);

    // ---- the drafter: drafts after token `tok` (decided, not processed: its position is pos) from the model's
    // normed hidden `hn` of the row before it; up to n, the greedy picks
    std::vector<int32_t> draft(int32_t tok, const float* hn, int n);
    void draft_step();   // one step: d_pick's token and the state d_h -> the next d_pick and d_h
    /// One drafted window after x, the token at `pos` (decided, not processed): up to n drafts, the window [x, drafts]
    /// through the model, row k's token by the request's chain `sp` at position pos + 1 + k (after tail[0..n_tail),
    /// the text before x, and the window's tokens before it) while it matches draft k, each kept one passed to `keep`
    /// (false: stop there).  The state then ends after x and the kept drafts; `next` is the token after them (the
    /// first pick that is no draft, -1 for a non-finite row, -2 where `keep` stopped).
    struct Window {
        std::vector<int32_t> drafts;
        int kept = 0;
        int32_t next = -1;
    };
    template <class Keep>
    Window drafted(int32_t x_tok, int n, const lamina::kernels::SamplerParams& sp, const int32_t* tail, int64_t n_tail,
                   Keep keep) {
        Window w;
        const int64_t P = pos;
        w.drafts = draft(x_tok, hlast, n);
        std::vector<int32_t> win{x_tok};
        win.insert(win.end(), w.drafts.begin(), w.drafts.end());
        const int T = (int) win.size();
        put_tokens(win.data(), T);
        forward(T, T);
        int32_t picks[kMaxT];
        sampler.pick(sp, logits, T, (int) m->g.n_vocab, P + 1, tail, n_tail, win.data(), st, picks);
        const lamina::spec::Accepted a = lamina::spec::accept_drafts(picks, w.drafts, keep);
        w.kept = a.kept;
        w.next = a.stopped ? -2 : a.next;
        keep_rows(win, w.kept + 1);
        return w;
    }
    /// After a window: the state takes its first n rows (the rest stay past the position, never read), the drafter's
    /// seed the last one's normed hidden
    void keep_rows(const std::vector<int32_t>& win, int n);

    /// An answer's tokens from x, the token after the prompt (decided, not processed), up to max_new: each appended to
    /// `hist` (the penalties' history, the drafts' tail) and passed to emit(t, row), its logits' row (false: the answer
    /// ends after it).  With n_drafts > 0 in drafted windows by the chain `sp`, else a forward a token (forced[i]
    /// through the model in the i-th token's place where given), the next token pick(); a non-finite pick ends it.
    struct Answered {
        long long windows = 0, offered = 0, kept = 0;
        bool nonfinite = false;
    };
    template <class Emit, class Pick>
    Answered answer(int32_t x, long long max_new, int n_drafts, const lamina::kernels::SamplerParams& sp,
                    std::vector<int32_t>& hist, const std::vector<int32_t>& forced, Emit emit, Pick pick) {
        Answered a;
        long long emitted = 0;
        int row = 0;   // x's logits row
        for (;;) {
            if (x < 0) {
                a.nonfinite = true;
                return a;
            }
            hist.push_back(x);
            ++emitted;
            if (!emit(x, row)) return a;
            if (n_drafts > 0) {
                const int n = (int) std::min<long long>(n_drafts, max_new - emitted);
                bool going = true;
                const Window w = drafted(x, n, sp, hist.data(), (int64_t) hist.size() - 1, [&](int32_t t, int k) {
                    hist.push_back(t);
                    ++emitted;
                    return going = emit(t, k);
                });
                ++a.windows;
                a.offered += (long long) w.drafts.size();
                a.kept += w.kept;
                if (!going) return a;
                x = w.next;
                row = w.kept;
            } else {
                const size_t i = (size_t) emitted - 1;
                step(i < forced.size() ? forced[i] : x);
                x = pick();
                row = 0;
            }
        }
    }

    // ---- the state the conversation cache keeps: the window layers' rings, the last row's normed hidden
    uint64_t state_bytes() const;
    bool state_out(uint8_t* host);
    bool state_in(int64_t p, const uint8_t* host);
    /// The rings (K then V) and hlast to or from `host` in state_bytes' layout, queued on each card's stream: the end
    /// of them in `host`
    uint8_t* rings_copy(uint8_t* host, bool to_host);
    uint64_t kv_bytes(int64_t cells) const;
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host);
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;
    /// Every card's stream done, the last card current after: false where one failed (said)
    bool sync_cards();
    const std::vector<float>* end_logits = nullptr;   // a prompt's end's logits, which its checkpoint keeps
    bool logits_held = false;                         // the state brought back held them ...
    std::vector<float> held_logits;                   // ... these
};

}   // namespace lamina::gemma4
