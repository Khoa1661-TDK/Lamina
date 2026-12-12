// src/qwen35/q36_engine.hpp - lamina-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe) and
// Qwen3.8-27B (qwen35: the same layers with a dense FFN in place of the experts).  A driver of its own beside
// Flash-Next's (generate/verify/prefill stay untouched, so Flash-Next's outputs cannot move), built from Lamina's
// kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, causal; a prompt chunk as FP16 GEMMs, a
//     decode window as flash-decoding over 256-cell chunks (a KV head's query heads and the window's rows read each
//     K / V tile once) with a log-sum-exp merge;
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (lamina's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS or --tokens-file F
// [--n N] [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
// The engine's class: q36_engine.cpp holds its host methods, q36_engine.cu the ones that launch kernels (it alone
// includes the kernel headers); the model and its loading: q36_model.hpp, q36_load.cpp; the protocol and the
// command line: q36_serve.cpp.
#pragma once

#include "q36_model.hpp"
#include "q36_types.hpp"

#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/cpu/miss_jobs.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/gemm.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/qwen35/engine.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace lamina::qwen35 {

namespace K = lamina::kernels;
namespace MMQ = lamina::prefill::mmq;
namespace proto = lamina::program::proto;
using lamina::GgmlType;
using lamina::kGiB;
using lamina::kMiB;
using lamina::kQ8_1Bytes;

#define CK(x) LAMINA_CK(x)
using lamina::core::dfree;
using lamina::core::dmalloc;
using lamina::core::dzero;
using lamina::core::event_new;
using lamina::core::Fatal;
using lamina::core::heap_new;
using lamina::core::hmalloc;
using lamina::core::soft;
using lamina::core::stream_new;

using Clock = std::chrono::steady_clock;
using lamina::core::ms_since;

// ------------------------------------------------------------------------------------------------ the engine

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    /// Cells holding a processed token: the current session's (sess[cur].pos, the one copy)
    int64_t& pos() { return sess[(size_t) cur].pos; }
    int64_t pos() const { return sess[(size_t) cur].pos; }
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts,
        *moe_out, *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    // a window's q8_1 rows of xq and q8 interleaved (native_mmvq_il, 2-8 rows), each flag whether its copy is the
    // buffer's rows; il_mode (LAMINA_Q36_IL): 0 native_mmvq, 1 the interleaved kernels (bitwise native_mmvq), 2 and
    // the tensor-core ones where their table takes the matrix (to float rounding); il_quant: quant() writes the copy
    // with the rows (the model has K-quant projections, which take it from 2 or 3 rows), else it is made on first use
    void *xq_il = nullptr, *q8_il = nullptr;
    bool xq_il_ok = false, q8_il_ok = false, il_quant = false;
    const int il_mode = !std::getenv("LAMINA_Q36_IL")                          ? 2
                        : std::string(std::getenv("LAMINA_Q36_IL")) == "exact" ? 1
                        : std::atoi(std::getenv("LAMINA_Q36_IL"))              ? 2
                                                                               : 0;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position,
                               // [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // the decode attention's partials: att_rows query rows x n_chunk chunks
    // the prompt attention's parts (q36a::parts_for): the blocks the device runs at once, and the scratch of their
    // outputs, a buffer the layer leaves free while its attention runs (the experts' rows, or the dense FFN's)
    int fa_slots = 0;
    float* fa_scratch = nullptr;
    size_t fa_scratch_n = 0;       // floats
    std::vector<float*> conv, S;   // per layer: the CURRENT session's (select)
    std::vector<__half*> kc, vc;   // per layer, FP16; the MTP block's K / V at index n_layers
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    lamina::program::HeadSampler sampler{kVerify};   // a sampled request's picks from the head's rows (the last
                                                     // stage's)
    lamina::program::BiasRow logit_bias;             // a request's logit_bias (the last stage's)
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, gm1 the MTP draft step (gm1w: its head over the whole
    // vocabulary)
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session, and one more for
    // the passes that apply an adapter, whose LoRA kernels read the rows' scales from the device)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr, gm1w = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur * 2 + (lora_live ? 1 : 0)]; }
    // ---- LoRA adapters (Model::loras): the pass's rows' scales on this stage's GPU, the A stage's partials and t
    int n_ad = 0;
    bool lora_live = false;                                      // a row of the pass uses an adapter
                                                                 // (the LoRA graphs, lora_site runs)
    float* d_lscale = nullptr;                                   // [kVerify][n_ad] each row's scale of each adapter
    std::vector<float> h_lscale;                                 // what d_lscale holds
    float *l_part = nullptr, *l_t = nullptr, *l_dab = nullptr;   // the A stage's partials, a
                                                                 // prompt GEMM's t, the GDN deltas
    std::vector<float> lora_default;                             // stage 0: a request's scales when it
                                                                 // names none (--lora's, --lora-scaled's)
    // ---- the prompt's products: the GEMMs and their scratch, the F32 projections' split-K partials, the MMQ
    // experts, a chunk's projection input; the graphs' switch
    lamina::prefill::Gemm gemm;
    lamina::kernels::GemmScratch gscratch;   // the prompt products' scratch (a K split's partial sums)
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;   // the split-K partials of the F32 projections: [kSplitK][tmax][the widest]
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int64_t ident_rows = 0;   // ident's entries: a chunk's rows and what a launch reads past them
    void *mq_x = nullptr, *mq_hq = nullptr;
    // a prompt chunk's projection input (prep), converted on first use (apply): to q8_1 for MMQ (mq_dx, for the weight
    // type pq; -1: not yet) or to FP16 for the GEMMs (x16, p16)
    const float* px = nullptr;
    int pn = 0, pq = -1;
    bool p16 = false;
    void* mq_dx = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    // ---- the layer split (--second-gpu): this stage runs layers [l0, l1) on GPU `dev`; nxt is the next stage (null:
    // this one ends the model - the head, the MTP block, the logits), lst the last; stage 0 drives them all
    int dev = 0;
    size_t l0 = 0, l1 = 0;
    Engine* nxt = nullptr;
    Engine* lst = this;
    bool split = false;
    cudaEvent_t ev_hand = nullptr;   // this stage's layers done: the next stage copies x
    // a later stage's two inputs of prompt chunks (pass_chunk): the stage before fills one while this one runs the
    // other; the stage before's ev_out: filled, this one's ev_free: copied into x (each recorded on its own GPU)
    float* x_in[2] = {nullptr, nullptr};
    cudaEvent_t ev_out[2] = {nullptr, nullptr}, ev_free[2] = {nullptr, nullptr};
    // A prompt's first chunk runs on the stages before the slowest one alone; where that one comes later, the first
    // chunks are small and grow, so it starts sooner and never waits: each chunk at most g times the one before (g: the
    // slowest stage's time over the slowest's before it), in whole tiles, up to tmax, from the smallest chunk that
    // grows by a tile (kRampFirst at least: a smaller first chunk was no faster).  ramp[i]: chunk i's rows (past its
    // end, and when empty: tmax) - plan_ramp, from the stages' times of the warm-up's second chunk (ev_tb, ev_te:
    // recorded while `timing`).
    static constexpr int kRampTile = 128;   // the prompt GEMMs' widest tile
    static constexpr int kRampFirst = 2 * kRampTile;
    std::vector<int> ramp;   // stage 0's
    cudaEvent_t ev_tb = nullptr, ev_te = nullptr;
    bool timing = false;                            // stage 0's
    void plan_ramp(const std::vector<float>& ms);   // from each stage's ms of one chunk, and its line on stderr
    // ---- the conversation cache's checkpoints: the state's image and the marks inside a chunk
    // The conversation cache's checkpoints leave through an image of the recurrent state on this stage's GPU (`snap`,
    // state_bytes_own: each GDN layer's conv history and state, then hlast): written as a chunk passes row snap_row
    // (layer(): the state after the chunk's first snap_row rows) or from the state a chunk leaves (snap_state), then
    // copied to the cache's pinned buffer on a stream of its own (st_snap), behind the chunk and its hand-off to the
    // next stage, so neither the prompt's next chunk nor the first decode steps wait for the copy.  The image is free
    // again when that copy has landed (ev_landed).  A prompt's end has an image of its own (snap_end): its checkpoint
    // comes right behind the turn's, whose copy is then on its way.
    // A buffer of the cache's that is not pinned takes the images through `snap_via`, a pinned one of the engine's
    // (stage 0's, state_bytes; [1]: the prompt's end): a copy to pageable memory would wait for the stage's stream
    // on the host.  snap_flush copies it over once the request has answered (or before the next image needs it).
    uint8_t* snap = nullptr;
    uint8_t* snap_end = nullptr;
    uint8_t* snap_via[2] = {nullptr, nullptr};   // stage 0's
    uint8_t* snap_to[2] = {nullptr, nullptr};    // the cache's buffer snap_via's contents belong in (null: none waits)
    std::vector<size_t> snap_at;                 // per layer: where its part of the image starts (the GDN layers')
    int snap_row = 0;                            // the chunk being queued takes a checkpoint
                                                 // after this many of its rows (0: none)
    cudaStream_t st_snap = nullptr;
    cudaEvent_t ev_snap = nullptr, ev_landed = nullptr, ev_landed_end = nullptr;
    // The checkpoints inside a chunk after the image's (`marks`, rows ascending): layer() copies each GDN layer's part
    // of every one - its conv history and state as the chunk passes that row - into the next of kRingSlots device
    // buffers (`ring`), which goes out to the checkpoint's pinned buffer on st_snap: the state changes on right after,
    // and nothing waits for the copy to the host but that device buffer's next use.  Once the chunk is done, mark_tails
    // sends the rest of each one - hlast's part, the hidden state of the row before (the last stage's), and the image's
    // word that says it holds no output (0 from the allocation on) - through `tail`.  So a chunk takes kMaxMarks more,
    // its arithmetic one launch's.  (The image takes the first: its copy waits for the chunk's end, where copies to
    // the host between the layers cost a turn of 23 tokens 1 ms more; a buffer's next use is a layer on.)
    static constexpr int kRingSlots = 2, kMaxMarks = 8;
    struct Mark {
        int row = 0;               // the state after the chunk's first `row` rows ...
        uint8_t* host = nullptr;   // ... into this pinned buffer of state_bytes() (`marks`: this stage's part of it)
        uint8_t* buf = nullptr;    // (`marks`: the buffer, the first stage's part)
    };
    std::vector<Mark> marks;                  // the chunk being queued's
    std::vector<const uint8_t*> marks_lost;   // the buffers of those a copy of whose parts could not be queued
    /// The checkpoint inside a chunk into `buf` lacks a part (a copy of one could not be queued): the caller keeps
    /// none
    bool mark_lost(const void* buf);
    uint8_t* ring = nullptr;
    uint8_t* tail = nullptr;   // kMaxMarks of tail_slot bytes: hlast's part, then the word
    size_t ring_slot = 0, tail_slot = 0;
    int ring_next = 0;
    bool ring_used[kRingSlots] = {}, tail_used = false;
    cudaEvent_t ev_ring_in = nullptr, ev_ring_free[kRingSlots] = {}, ev_tail_free = nullptr;
    // ---- a stage's GPU and positions, the rows a picture gives it
    void on() const;
    template <class F> void for_each(F f) {   // every stage on its GPU, then this one's GPU again
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->on();
            f(*e);
        }
        on();
    }
    void sync_all();
    /// every stage's position on its device (pos0)
    void put_pos(int64_t p);
    void advance(int64_t n);
    /// a picture's rows replace embeddings: the main model's on the first stage, the MTP block's on the last
    bool takes_rows() const { return l0 == 0 || (lst == this && m->has_mtp); }
    // ---- drafts: the MTP block's and prompt lookup's
    int mtp_d = 0;   // MTP drafts per speculative step (0: none)
    /// Prompt lookup (--spec-lookup N: a match of N tokens or more; null: off): where the text's last tokens occurred
    /// before, the tokens that followed there are a window's drafts when they outnumber the MTP block's
    std::unique_ptr<lamina::spec::SuffixDrafter> sfx;
    size_t sfx_ok = 0;    // the text's tokens the lookup's history holds
    int64_t looked = 0;   // windows of the lookup's drafts
    /// A request's text as the lookup's history from here on (what it shares with the last one's stays indexed)
    void look_start(const std::vector<int32_t>& text);
    /// The text's continuation after x_tok (the first n tokens of `text` the ones before it), when the lookup has at
    /// least as much of it as the MTP block's D drafts (as many: the window skips the block's chain); else none
    std::vector<int32_t> look_up(const std::vector<int32_t>& text, size_t n, int32_t x_tok, int D);

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kc / vc / hlast above are the CURRENT session's (select() swaps them); pos() is its position.
    struct Sess {
        std::vector<float*> conv, S;
        std::vector<__half*> kc, vc;
        float* hlast = nullptr;
        int64_t pos = 0;
        int32_t rdelta = 0;          // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;   // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;    // the pictures among them
        std::vector<float> lora;     // the adapters' scales its state was read with (its request's; stage 0's)
        bool active = false;         // a batch slot is decoding in it
        uint64_t used = 0;           // when it was last used (the LRU pick)
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr;
    __half **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows'
                                                                           // cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;            // groups of the rows being run
    int32_t* hrow = nullptr;   // pinned staging for the rows
    bool rows_mode = false;    // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;         // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;     // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;           // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;   // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;          // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;              // the request's picture rows [n][N]
    size_t img_cap = 0;                  // floats
    int32_t* d_map = nullptr;            // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;            // pinned
    bool map_on = false;                 // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;        // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;        // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
        lamina::kernels::cpu::NativeFmt fmt;
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const;
    std::unique_ptr<lamina::kernels::cpu::ExpertPool> pool;
    std::unique_ptr<lamina::kernels::cpu::HostPin> host_pin;   // the host loop on the core the pool's workers leave
    lamina::kernels::cpu::MissJobs miss;                       // the CPU pool's jobs a layer
    float *h_h = nullptr, *cpu_out = nullptr, *cpu_out_d = nullptr;   // (the CPU's rows, mapped: their device view)
    int32_t *h_ids = nullptr, *h_miss = nullptr, *h_miss_d = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};   // a streamed prompt's staging buffers: one block (stage_bytes), the second half way in
    size_t stage_bytes = 0;
    /// A batch of T rows streams its hybrid layers' experts through the staging buffers for MMQ: a prompt chunk past
    /// hybrid_t rows.  Every other batch - a decode step, a verify window, the batch slots' window (kVerify rows at
    /// most) - runs them from the VRAM slots and the CPU pool and leaves the staging buffers alone, which is what
    /// lets them be lent while requests decode (Serve::lend).
    bool streamed(int T) const;
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;                  // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n);
    void after_rows(int n);

    void alloc_session(Sess& ss) const;

    /// The current session: `i`'s state and cache become the engine's (conv / S / kc / vc / hlast), its position
    /// pos()'s.
    void select(int i);
    void select_own(int i);
    void load_cur();
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta_own(int32_t d);

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false,
              bool snapshots = false);

    /// init's activations of a prompt chunk's rows (tmax), their q8_1 and FP16 images, the split-K partials
    void make_activations();

    /// init's MMQ: the prompt's experts on it where every layer's types and widths take it (use_mmq), its context
    void setup_mmq();

    /// init's GEMMs: their scratch for the widest product, their workspace
    void make_gemm();

    /// init's routed entries' grouping, the tokens and positions, the argmax's partials, the pinned words
    void make_grouping();

    /// init's attention: its kernels' shared memory, the decode's split-K partials
    void make_attention();

    /// init's verify windows' GDN inputs (one set, whichever session runs)
    void make_verify_gdn();

    /// init's MTP block's buffers
    void make_mtp();

    /// init's sessions (each one's caches and recurrent state, checked against the VRAM first), the adapters'
    /// rows, the batch rows' tables
    void make_sessions();

    /// init's image of a checkpoint for the conversation cache (the session's that reads a prompt), its ring and
    /// tails
    void make_snapshots();

    /// The recurrent state and the cache to a fresh sequence.
    void reset();
    void reset_own();

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T);
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// an FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T);

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections on llama.cpp's MMQ where it has the weight
    /// type (int8 tensor cores, the activations rounded to q8_1, as llama.cpp's prompt path does: the Q8_0 matrices of
    /// unsloth's files), else as GEMMs (prefill::Gemm::native: the GGUF blocks dequantized to FP16, the activations
    /// FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* xq81);
    void apply(const Mat& w, const void* xq81, float* out, int T);
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x; xq's and
    /// q8's with their interleaved copy for 2-8 rows where il_quant.
    void quant(const float* xin, int n, int T, void* xq81);
    bool* il_ok(const void* p) { return p == xq ? &xq_il_ok : p == q8 ? &q8_il_ok : nullptr; }
    void* il_buf(const void* p) { return p == xq ? xq_il : p == q8 ? q8_il : nullptr; }
    /// A kernel wrote new q8_1 rows into xq or q8: the interleaved copy is not theirs (mmq makes it when it is read).
    void il_stale(const void* p);
    /// Whether a window of T rows takes a matrix of this format on native_mmvq_il: where that is the faster on the RTX
    /// 3090 (mmvq_il_parity --bench27, Qwen3.8-27B's shapes): Q6_K
    /// from 2 rows, Q4_K / Q5_K / IQ4_XS from 3, Q8_0 from 4.
    static bool il_pays(int type, int T);
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (tests/kernels/q36k_parity.cu)
    bool fast_k = std::getenv("LAMINA_Q36_OLD_KERNELS") == nullptr;
    /// the compiled shape whose GDN the model's is (core::gdn_shape): a prompt chunk's recurrence runs chunkwise on its
    /// kernel (prefill::gdn_scan); -1, a GDN of no compiled shape: column-split (k_gdn_seq_cols)
    int gdn_sh = -1;
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input
    // h is already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void prep_in(int T);
    void add_rms_post(const Layer& L, int T);
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start,
                   int32_t* o_ng, int32_t* o_dst, int32_t* o_tok);
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in
    /// logits_r. `slot_of`: the hybrid mode's slot table (null: every
    /// expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld);
    /// The routed entries of T rows grouped per expert (expert_groups.cuh: the rank or the serial form; with slot_of
    /// the hybrid mode's entries alone).
    void group_entries(const Layer& L, const int32_t* slot_of, int T);
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate_in, const float* wn, float* hout,
                 int sgs = 1);
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* xq81, float* out, int T);

    // ---- LoRA adapters
    /// The scales of the pass's rows on every stage: row r's are session rows[r]'s (its request's), every row's the
    /// current session's when `rows` is null; lora_live when a row uses an adapter.  Before the pass (a table that
    /// changed is an upload, not a graph's node).
    void lora_rows(const int* rows, int T);
    /// one product of a site: its pairs (null: none) and its output [T][ld] (its first n columns)
    struct LoraOut {
        const LoraMat* lm;
        float* y;
        int ld, n;
    };
    /// The adapters of a site - up to three products that read one input, x [T][ldx] of n_in (with u: SwiGLU(x, u), the
    /// down product's decode input) - added into the products' outputs, after them: a decode batch's launch pairs (the
    /// A stage, then the B stage), a prompt chunk's GEMMs.  `assign` (decode only): the outputs take the sum alone,
    /// zeros where no pair is (the GDN alpha / beta deltas).  Nothing without an adapter in the pass.
    void lora_site(const float* xin, const float* u, int ldx, int n_in, int T, std::initializer_list<LoraOut> outs,
                   bool assign = false);
    /// A prompt chunk's pairs as GEMMs (FP32 sums): t = A x per pair, then out += s B t; the scales of the table's
    /// first row (a prompt is one request's: every row holds them).
    void lora_gemms(const float* xin, int ldx, int n_in, int T, std::initializer_list<LoraOut> outs);

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout);
    /// The GDN mixer of a layer without attention: the projections with their LoRA sites, the convolution and the
    /// delta rule's state step (a batch's slots each on its own state), the gated norm and the output product
    /// (`verify`: a verify window's own buffers, the state read alone)
    void mixer_gdn(const Layer& L, size_t li, int T, bool verify);
    /// The attention of an attention layer: q, k and v with their LoRA sites, the rope and the cells' store, the
    /// scores over the cells (a prompt chunk's FP16 GEMMs, a decode window's flash-decoding), the output product
    void mixer_attention(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode);
    /// The routed experts and the shared expert after the mixer: the router (the shared expert's gate in its product
    /// where one takes both), the experts on the hybrid rows path, on MMQ for a prompt chunk or grouped on the device,
    /// the shared expert, then the combine with the residual add and the next norm (`wn`, `hout`)
    void ffn_moe(const Layer& L, size_t li, int T, const float* wn, float* hout);

    /// A qwen35 layer's dense FFN over h: x += down(silu(gate . h) * (up . h)), then h = rms(x) * wn (none: a stage's
    /// last layer hands x over).
    void dense_ffn(const Layer& L, int T, const float* wn, float* hout);

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify);
    /// The main model over every stage (one stage: its forward): each stage's layers - in the stage's graph that `gx`
    /// picks when `graph` - then the residual x copied to the next stage's GPU.
    template <class Gx> void pass(Gx gx, bool graph, int T, int64_t p0, int heads, bool verify) {
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->on();
            auto body = [&] { e->forward(T, p0, heads, graph && e->use_graph, verify); };
            if (graph) e->graph_run(gx(*e), body);
            else body();
            if (e->nxt != nullptr) {
                CK(cudaEventRecord(e->ev_hand, e->st));
                e->nxt->on();
                CK(cudaStreamWaitEvent(e->nxt->st, e->ev_hand, 0));
                CK(cudaMemcpyPeerAsync(e->nxt->x, e->nxt->dev, e->x, e->dev, (size_t) T * m->g.n_embd * 4, e->nxt->st));
            }
        }
        on();
    }
    /// A prompt chunk over every stage, nothing waited for on the host: each stage's layers, then the residual into the
    /// next stage's input `slot` (chunks alternate the two), which that stage copies into x before its layers - so a
    /// stage runs the next chunk while the one after it runs this one.
    void pass_chunk(int T, int64_t p0, int heads, int slot);
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk);

    /// The draft head: the MTP block's pick over a subset of the vocabulary - the first `draft_n` rows of the output
    /// matrix (the lowest token ids are the most frequent ones) and the special tokens past them (the chat's turns,
    /// thinking and tool-call tags, which an agent's answers write: dtail, their rows gathered) - while none of the
    /// text's last kWideSpan tokens lies outside it; else (a text in another script: Korean holds about half its tokens
    /// past 98,304), and with draft_n 0, over the whole vocabulary.  A draft only proposes: the verify window decides,
    /// so a token outside the subset is a rejected draft and nothing else - the answer is the plain greedy answer
    /// whatever the head drafts over.
    int draft_n = 0;
    Mat dtail;                      // the special tokens' rows past draft_n (the last stage's; d null: none)
    int32_t* dtail_ids = nullptr;   // their ids
    static constexpr int kWideSpan = 32;
    int since_out = kWideSpan;   // the text's tokens since the last one outside the subset (stage 0's)
    bool draft_wide = false;     // this step's drafts over the whole vocabulary (the last stage's)
    /// The subset's tail on the last stage: the model's special tokens past draft_n, their rows of the head gathered
    void draft_tail();
    /// Whether token t is in the draft head's subset
    bool in_drafts(int32_t t) const;
    /// Token t joins the text: the subset's window moves (stage 0)
    void note_token(int32_t t) { since_out = in_drafts(t) ? std::min(since_out + 1, kWideSpan) : 0; }
    /// A request's text, the window from its last tokens (stage 0)
    void note_text(const std::vector<int32_t>& text);
    // --spec-min-p: a draft whose probability under the draft head (p_draft, from head_draft) is below this ends the
    // step's drafts before it (0: every step makes --drafts-per-step drafts)
    float draft_min_p = 0.f;
    float* p_draft = nullptr;
    void head_draft(const float* hn);

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode);

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep);
    void commit_own(int n_keep);

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq);
    void stream_kick(int i);
    const uint8_t* stream_take(int li);
    void stream_done();

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T);
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T);

    /// The slots to the experts the routing used most: at most max_swaps replacements over all layers, the ones that
    /// gain the most first (a replacement's gain: its expert's count less the count of the one it replaces), then
    /// every layer's counts halved; between forwards (the copies are on the engine's stream).
    void rebalance(int max_swaps);

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) {
            body();
            return;
        }
        lamina::core::graph_launch(st, gx, body);
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order),
    // the cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the
    // prompt length take their rotary positions from the table, the text after it continues at cell + delta (what the
    // pictures did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                    const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta);
    void set_images_own(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                        const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta);
    void clear_images();
    void clear_images_own();
    /// every stage's pictures for a forward over [c0, c0 + T), and none after it
    void pictures(int64_t c0, int T);
    void pictures_off();
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T);

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done)
    /// runs after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    /// `plan` (the conversation cache's): asked once for the chunk that starts at each token, with the rows it may hold
    /// (tmax at most, or the split's ramp), it gives the chunk's rows (a chunk ends where a checkpoint is taken from
    /// its callback) and the checkpoints inside it (Chunk).
    struct Chunk {
        int T = 0;                 // its rows
        int snap = 0;              // > 0: the state after its first `snap` rows is a checkpoint ...
        uint8_t* host = nullptr;   // ... which goes into this buffer of state_bytes()
        bool pinned = true;        // (a pageable one: through the engine's pinned buffer)
        std::vector<Mark> marks;   // and those after it: rows ascending, 2 or more apart, under T; kMaxMarks at most
    };
    template <class F>
    int64_t process(const int32_t* toks, int64_t n, F on_chunk_,
                    const std::function<Chunk(int64_t, int)>* plan = nullptr) {
        return process_tokens(
            toks, n,
            [&](int64_t done) -> bool {   // a callback returning void never cancels
                if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                    on_chunk_(done);
                    return true;
                } else {
                    return on_chunk_(done);
                }
            },
            plan);
    }
    /// process() past its callback's adapter: on_chunk(done) false ends the read
    int64_t process_tokens(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk,
                           const std::function<Chunk(int64_t, int)>* plan);

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row {
        int slot;
        int32_t tok;
    };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an
    /// MTP proposal the window verifies).
    struct Group {
        int slot;
        int n;
        int32_t tok[2];
    };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body);

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows
    /// writes it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per
    /// row), every row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    void run_rows(const Group* gr, int G, bool verify);
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb);
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and
    /// the recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G);

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, n_embd floats); its draft - the block's greedy pick after that row - ends up in
    /// mtp_pick[r], and the block's K / V cells are written.
    struct MtpRow {
        int slot;
        int32_t tok;
        int64_t cell;
        const float* seed;
    };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T);

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells, the position, the
    /// pictures' offset (for a conversation read in one session that continues in another).
    void copy_session(int src, int dst);
    void copy_session_own(int src, int dst);

    // ---- the conversation cache's view of the current session (lamina/core/prompt_cache.hpp; stage 0 drives).  A
    // checkpoint is the recurrent state of each stage's layers and its hlast, stage after stage; a parked copy the
    // first cells of every attention layer's K and V (the MTP block's too), each KV head's cells back to back.  The
    // K / V cells are indexed by position, so the state of a checkpoint at `p` continues the sequence from there over
    // the cells it finds.  A copy that fails is said by its false (the cache drops what it was for): not fatal.
    /// The last stage's image ends with the engine's output at a prompt's end - the logits, the pick - and whether it
    /// holds one (two words): a checkpoint of a prompt's end serves the same prompt again with nothing to read.
    size_t out_bytes() const { return lst == this ? (size_t) m->g.n_vocab * 4 + 8 : 0; }
    uint64_t state_bytes_own() const;
    uint64_t state_bytes() const;
    bool state_copy_own(uint8_t* host, bool to_host);
    /// The current session's recurrent state into `host` (state_bytes), or from it (a prompt's end: with its output).
    bool state_copy(uint8_t* host, bool to_host);
    /// The ring's next device buffer, once its last copy to the host has landed (waited for on the stream).
    int ring_take();
    float* ring_part(int s) const { return reinterpret_cast<float*>(ring + (size_t) s * ring_slot); }
    /// The ring's device buffer `s`, its first `bytes`, to `host` (a part of the checkpoint `buf`'s) on the snapshot
    /// stream behind the stream's work.
    void ring_out(int s, uint8_t* host, size_t bytes, const uint8_t* buf);
    /// The chunk about to be queued takes a checkpoint after its first `r` rows (0: none; layer() writes every stage's
    /// image as the chunk passes that row).  An image whose copy of the checkpoint before is still on its way is
    /// waited for on the stage's stream, not on the host.
    void snap_rows(int r);
    /// And the checkpoints `ms` after it (Chunk::marks): layer() sends each GDN layer's part as the chunk passes their
    /// rows, mark_tails the rest once it is queued.
    void mark_rows(const std::vector<Mark>& ms);
    /// After a chunk with checkpoints inside it is queued: each one's hlast part (the last stage's: the hidden state of
    /// the row before) and the image's word that says it holds no output, through `tail` on the snapshot streams.
    void mark_tails();
    /// Every stage's image to `host`, the cache's buffer of state_bytes(): once the stage's stream has passed the work
    /// it holds now, on the stage's snapshot stream.  With `row` > 0 the images are a chunk's (snap_rows), and hlast's
    /// part is still to come: the hidden state of the row before, which the last stage has.  `end`: a prompt's end -
    /// the last stage's image takes the logits and the pick the read left.  A `host` that is not pinned gets the
    /// images through snap_via (snap_flush).
    bool snap_send(uint8_t* host, int row, bool pinned, bool end = false);
    /// A checkpoint of the state the queued work leaves (a chunk's end; `end`: the prompt's, with the engine's output):
    /// each stage's state into its image behind that work, then as snap_send.  Nothing is waited for: the stages go on
    /// with the prompt's next chunk, or the first decode step.
    bool snap_state(uint8_t* host, bool pinned, bool end = false);
    /// The images' copies have landed, a pageable buffer's contents are in it (before the cache reads, reuses or
    /// frees a buffer).
    void snap_wait();
    /// What snap_via holds for a pageable buffer goes there (after a request's answer; before the next image).
    void snap_flush();
    /// The current session holds `p` cells (after a state_copy from a checkpoint there).
    void set_cells(int64_t p);
    uint64_t kv_bytes(int64_t cells) const;
    /// The current session's first `cells` K / V cells between the GPUs and `host`, a copy of `held` >= cells cells.
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host);
    /// The current session's cells [lo, hi) between the GPUs and `host`, laid out as a copy of cells [lo, held)
    /// (kv_copy's for lo 0): each stage's attention layers, a layer's K then its V, a KV head's cells each.
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host);
    /// Cells [lo, hi) of a copy of `held` cells (kv_copy's layout) into `out`, laid out as kv_range lays them out.
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;
    /// The current session's first `cells` K / V cells from session `src`'s, which keeps them: the start a
    /// conversation lends another one in a session of its own (the cells below a position do not change while the
    /// lender decodes on).
    bool kv_from(int src, int64_t cells);
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    /// One speculative step with D MTP drafts (the draft head's greedy picks): `x` is the next token (decided, not
    /// processed); `fix` the tokens of the rows the block must redo first (the drafts the last window accepted, seeded
    /// by hmain rows 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the
    /// main model; returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after
    /// them).  The picks are the rows' greedy ones, or with `sp` a sampled request's: row t's token by its chain at
    /// the position it takes (pos + 1 + t), after `hist` (the text the state holds, x last) and the drafts before it,
    /// so a draft passes only as the token drawn and the text is the one a token at a time draws.
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a
    /// request stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them
    /// (the server's hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    /// `look` (non-empty): prompt lookup's drafts, in the MTP chain's place (the block's first call still fills its
    /// cache, without its head); without the MTP block (mtp_d 0) the window of x and those drafts alone.
    /// `follow` (generate mode's --spec-follow): the text's D + 1 tokens after x, the rows' picks in place of the
    /// window's, so that the drafts are judged against one text whatever the settings.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr, const lamina::kernels::SamplerParams* sp = nullptr,
                  const std::vector<int32_t>* hist = nullptr, const std::vector<int32_t>* look = nullptr,
                  const int32_t* follow = nullptr);

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup();

    int greedy();
    /// The token after the state's last one by a request's chain `sp`, from the last stage's logits row 0: drawn at the
    /// position it takes, after `hist` (the text the state holds, its last token last); -1 for a non-finite row
    int sampled(const lamina::kernels::SamplerParams& sp, const std::vector<int32_t>& hist);
    /// A request's logit_bias as the last stage's row (nullptr for none): false where its GPU refuses it (why in err)
    bool bias_row(const std::vector<lamina::program::TokenBias>& bias, const float*& row, std::string& err);
    void host_logits(std::vector<float>& out);
};

/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.  `serve`: --serve
/// (a warning that RAM is tight goes to the server's window too).
bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, bool serve,
                   std::string& err);

}   // namespace lamina::qwen35
