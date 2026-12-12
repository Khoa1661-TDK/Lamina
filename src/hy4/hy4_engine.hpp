// src/hy4/hy4_engine.hpp - the engine path of Hy4-flash (GGUF architecture hy_v4_flash), a driver of its own beside
// Flash-Next's and Qwen3.6's (no layer is theirs), built from the engine's kernels and src/hy4/hy4_kernels.cuh:
//
//   * the model as lamina/hy4/geometry.hpp reads it (llama.cpp's PR #32517 is the reference: done 2026-11-18 Hy4-flash
//     support assessed); dense weights on the main GPU in their GGUF blocks (Q8_0 through native_mmvq, the BF16 head
//     through the MMVF GEMV, F32 vectors and small matrices as they are); the routed experts in host memory as native
//     blobs [gate | up | down] for the CPU pool (ggml-cpu's arithmetic, llama.cpp's CPU backend's);
//   * T <= kMaxT rows at consecutive positions through every layer: the four iHC streams, Engram's rows (the table
//     read from the SSD by PleReader) before its layers, gated MLA with sinks over the window's ring of cells or, on
//     the sparse layers, over the cells the indexer picks, the dense FFN of layer 0, the latent MoE elsewhere; the
//     head after the streams' reduce;
//   * generate mode: --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (parity runs against llama.cpp).
// The engine's classes: hy4_engine.cpp holds their host methods (the expert slots': hy4_slots.cpp), hy4_engine.cu
// the ones that launch kernels (it alone includes the kernel headers); the model and its loading: hy4_model.hpp,
// hy4_load.cpp; the protocol and the command line: hy4_serve.cpp.
#pragma once

#include "hy4_model.hpp"
#include "hy4_types.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/arena_place.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/hy4/engine.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/cpu/miss_jobs.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/ngram/ple_reader.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/accept_drafts.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace lamina::hy4 {

namespace K = lamina::kernels;
namespace C = lamina::kernels::cpu;
namespace proto = lamina::program::proto;
using lamina::GgmlType;
using lamina::kMiB;
using lamina::kQ8_0Bytes;
using lamina::kQ8_1Bytes;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;

#define CK(x) LAMINA_CK(x)
using lamina::core::dalloc;
using lamina::core::dmalloc;
using lamina::core::event_new;
using lamina::core::Fatal;
using lamina::core::graph_capture;
using lamina::core::halloc;
using lamina::core::heap_new;
using lamina::core::hmapped;
using lamina::core::soft;
using lamina::core::stream_new;

constexpr int kTail = 16;                      // the indexer's per-cell value / gate rows kept (four groups of 4)
constexpr int kScoreBlocks = 128;              // the indexer scores' grid (a grid-stride loop over the groups)
constexpr float kEngramEps = 1.1920929e-07f;   // the reference's unset RMSNorm eps: FLT_EPSILON
using lamina::kWeightPad;                      // zero bytes after each dense weight

/// The 16 table rows of each Engram module for the token at `pos` of `seq` (llama.cpp's engram_hash): ids [modules]
/// [16], `valid` 0 for a token outside the map (an image position), else 1.
void engram_ids(const lamina::hy4::Geometry& g, const std::vector<int32_t>& seq, int64_t pos, uint32_t* ids,
                float& valid);

// ------------------------------------------------------------------------------------------------ pictures
using ImgReq = lamina::program::ImageCells;   // a request's pictures (--vision)

// ------------------------------------------------------------------------------------------------ the engine
/// A planned move: expert e into slot k of GPU gi's slots of layer li (its resident `out` leaving it, or none)
struct Planned {
    float gain;
    int li, gi, k;
    int32_t e, out;
};
/// A slot's copy from the arena: expert e into slot k of GPU gi's slots of layer li, recorded by `ev` on that GPU's
/// copy stream once `issued` (its queue's thread issues it)
struct SlotMove {
    int li = 0, gi = 0, k = 0;
    int32_t e = -1;
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    bool pinned = true;   // src in pinned memory, else staged through the queue's own pinned buffers
    cudaEvent_t ev = nullptr;
    std::atomic<bool> issued{false};
    std::atomic<bool> ok{true};
};
/// A GPU's slot copies, issued in order on its copy stream by a thread of its own: a copy from pageable memory holds
/// the thread that issues it until its bytes are staged, and the decode's thread must not wait for that
struct CopyQueue {
    int dev = 0;
    cudaStream_t st = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<SlotMove*> q;
    bool quit = false;
    // a copy from pageable memory staged here (the driver's own staging of one holds its API for the copy's time):
    // kStage buffers in turn, each reused once its last copy has gone
    static constexpr int kStage = 4;
    uint8_t* stage[kStage] = {};
    cudaEvent_t staged[kStage] = {};
    size_t stage_bytes = 0;
    int stage_at = 0;
    bool bounce = true;   // the staging buffers made
    // a copy in pieces: a small transfer of a forward (a tier's routed input) waits behind one piece, not an expert
    // (the edit text's tiers' rows 8.3 ms a forward after the CPU's at 512 KB, 2.6 at 128, 0.8-1.0 without copies)
    static constexpr size_t piece = (size_t) 256 << 10;
    /// dst <- src in pieces on the queue's stream
    bool copy(uint8_t* dst, const uint8_t* src, size_t n);
    std::thread th;
    CopyQueue(int d, cudaStream_t s, size_t blob);
    ~CopyQueue();
    void push(SlotMove* m);
    void run();
};

struct Prompt;

struct Engine {
    Model* m = nullptr;
    int64_t ctx = 0;    // cells of the sparse layers' caches
    int64_t ring = 0;   // cells of a window layer's ring
    cudaStream_t st = nullptr;
    std::unique_ptr<C::ExpertPool> pool;
    lamina::ngram::PleReader reader;
    /// --ssd-keepalive: while the table is in use, a page read whenever no read went out for 100 ms, until 30 s after
    /// the last (PleReader::set_keepalive), for a drive that stalls the first read after a short idle
    bool ssd_keepalive = false;
    std::vector<int32_t> seq;   // the tokens in the state, in order

    // buffers (kMaxT rows)
    float *X = nullptr, *xh = nullptr, *xn = nullptr, *y = nullptr, *sy = nullptr, *emb = nullptr, *post = nullptr,
          *hc_part = nullptr;
    uint8_t *xq = nullptr, *qrq = nullptr, *qnq = nullptr, *attq = nullptr, *oq = nullptr, *hq = nullptr,
            *moeq = nullptr, *erq = nullptr, *ikq = nullptr;
    float *qa = nullptr, *q = nullptr, *qnope = nullptr, *qabs = nullptr, *kva = nullptr, *gt = nullptr,
          *part = nullptr, *att = nullptr, *o = nullptr;
    float *fg = nullptr, *fu = nullptr, *fh = nullptr;
    float *logits_r = nullptr, *rin = nullptr, *sg = nullptr, *su = nullptr, *sh = nullptr, *parts = nullptr,
          *moe = nullptr, *wts = nullptr;
    int32_t* ids = nullptr;
    uint8_t* eraw = nullptr;
    float *erows = nullptr, *ekv = nullptr, *evalid = nullptr;
    float *iq = nullptr, *ik = nullptr, *ivg = nullptr, *iw = nullptr, *scores = nullptr;
    int32_t *cells_swa = nullptr, *n_swa = nullptr, *cells_sel = nullptr, *n_sel = nullptr;
    float* logits = nullptr;
    int32_t *tok_d = nullptr, *pos_d = nullptr;
    // host (pinned; h_out and h_miss mapped: the next segment reads the CPU's rows through the mapping)
    float *h_rin = nullptr, *h_out = nullptr, *h_out_d = nullptr, *h_valid = nullptr;
    int32_t *h_ids = nullptr, *h_tok = nullptr, *h_pos = nullptr;
    uint8_t* h_raw = nullptr;
    uint32_t* h_rows = nullptr;
    uint8_t* acts = nullptr;
    C::MissJobs miss;   // the CPU pool's jobs a layer
    cudaEvent_t ev = nullptr;
    // the GPU's share of the routed experts: the entries grouped by slot, their input as q8_1, the kernels' scratch
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    int32_t *h_miss = nullptr, *h_miss_d = nullptr;
    uint8_t *rinq = nullptr, *escr = nullptr;
    int64_t hits = 0, lookups = 0;
    std::string profile_path, save_path;   // the profile started from; where the learned one goes
    double save_every_min = 1.0;
    Clock::time_point last_save = Clock::now();
    // counters
    double cpu_ms = 0, table_ms = 0;
    int64_t forwards = 0;
    // LAMINA_HY4_TRACE=1: the host's time of the decode's forwards by part, printed by trace_print (2: the main GPU is
    // also waited for after each MoE layer's host part, which tells its own experts' tail from the next segment's work;
    // 3: no graphs, the main GPU waited for after each phase of a layer: its time by phase, the wall times no longer
    // the engine's)
    const int trace = [] {
        const char* v = std::getenv("LAMINA_HY4_TRACE");
        return v ? std::atoi(v) : 0;
    }();
    static constexpr int kPhases = 14;
    struct Trace {   // sums by a forward's rows
        struct Part {
            double ms = 0, table = 0, route = 0, scan = 0, tier_launch = 0, pool = 0, tier_wait = 0, main_tail = 0,
                   launch = 0;
            int64_t n = 0, layers = 0, pool_layers = 0, tier_layers = 0, cpu_experts = 0, cpu_entries = 0;
        } by[kMaxT + 1];
        double draft = 0, logits = 0;
        double phase[kMaxT + 1][kPhases] = {};
        int64_t l_ent[64] = {}, l_cpu[64] = {};   // by layer: the decode's routed entries, the CPU's of them
    } tr;
    // LAMINA_HY4_ROUTE_DUMP=FILE: the routing as int32 records (a placement policy replayed over a session's): kind,
    // layer, rows, then rows * top_k expert ids.  Kinds: 0 a decode forward's MoE layer, 1 a prompt chunk's, 2 a
    // request's start, 3 its generation's start, 4 a rebalance (its copy budget in place of the layer); 2-4 have no ids
    std::FILE* route_dump = [] {
        const char* v = std::getenv("LAMINA_HY4_ROUTE_DUMP");
        return v ? std::fopen(v, "wb") : nullptr;
    }();
    void dump_route(int32_t kind, int32_t layer, int32_t rows, const int32_t* ids_);
    static constexpr const char* kPhaseNames[kPhases] = {"the embedding",
                                                         "Engram",
                                                         "the streams' mixes and the FFN input",
                                                         "q_a, q_b, kv_a and the gate",
                                                         "k_b and the cell",
                                                         "the indexer",
                                                         "the attention",
                                                         "v_b, the gate and the output",
                                                         "the router, routed_down and the copies",
                                                         "its routed experts",
                                                         "the shared expert",
                                                         "the MoE's end",
                                                         "layer 0's FFN",
                                                         "the head"};
    Clock::time_point ph_t;
    int ph_rows = 0;   // the forward's rows (0: not a trunk forward, nothing is marked)
    /// trace level 3: the stream waited for, the time since the last mark added to phase k of this forward's rows
    void ph(int k);
    static double ms_between(Clock::time_point a, Clock::time_point b);
    /// The trace since the last print: a line for each row count's forwards (ms a forward by part) and one for all,
    /// then zeroed
    void trace_print(const char* what);

    int n_chunks_max() const;

    void init(Model& model, int64_t max_ctx, int threads);

    /// init's streams and events: the decode's, the MTP block's routing event, the branches' fork and joins
    void make_streams();

    /// init's buffers of a forward's kMaxT rows: on the device and in pinned host memory (the CPU's experts' input
    /// and output, Engram's rows), the pictures' (--vision), the routed entries' grouping
    void make_buffers();

    /// init's caches (the window layers' rings, the sparse layers' cells and pooled keys); their bytes
    size_t make_caches();

    /// The decode attention's shared memory: its kernels' limit raised
    void attention_smem();

    /// The drafters' buffers: DFly2's block, the trunk's hidden rows' ring, the MTP block's
    void drafter_buffers();

    int64_t pos() const { return (int64_t) seq.size(); }

    // ---- the K/V grown with the context: the sparse layers' cells mapped up to kv_mapped (a multiple of kKvStep), the
    // physical chunks taken from the free VRAM above kReserve, else from the main GPU's slots (shrink_main)
    bool elastic = true;
    bool kv_q8 = false;   // --kv q8_0: the sparse layers' cells in q8_0 rows (Layer::kv_q8)
    static constexpr int64_t kKvStep = 16384;
    // the main GPU's VRAM left free (the K/V's first cells, the prompt path's buffers, the slots and the K/V's growth
    // stop there), set by init: 1.5 GiB on a GPU a display or a graphics program uses (NVML; also when it cannot say),
    // 700 MiB on one without (a session's requests left 40 MiB of the 1.5 GiB used: graphs, the prompt path's first
    // run)
    size_t kReserve = (size_t) 1536 << 20;
    int64_t kv_mapped = 0;
    lamina::core::VmmPool spare;                     // chunks out of every range for now
    std::vector<std::reference_wrapper<Layer>> cl;   // the layers with caches: the trunk, then the MTP block
    // ---- the drafters' buffers: the MTP block's and DFly2's
    // the drafters' input: the trunk's normed final hidden rows of the last kHRing positions; the MTP block's buffers
    static constexpr int kHRing = 16;
    float *hring = nullptr, *mtp_cat = nullptr, *mtp_x = nullptr, *mtp_hs = nullptr, *mtp_h = nullptr,
          *mtp_lg = nullptr;
    uint8_t* mtp_catq = nullptr;
    int32_t *mtp_src = nullptr, *h_src = nullptr;
    bool drafts_on = false;   // drafted windows: the MTP block kept up with the trunk, or DFly's inputs kept (m->dfly)
    // DFly2: the trunk's picks of its target layers for the rows of the last pass (snap_rows of them from position
    // snap_base; -1: none), its block's cells, rows and buffers
    int dfly_ld = 0;   // a block row's cells: the trunk's top-k picks and the block, in whole attention chunks
    int32_t *snap_cells = nullptr, *snap_n = nullptr, *dfly_cells = nullptr, *dfly_n = nullptr;
    float *dfly_h = nullptr, *dfly_res = nullptr, *dfly_out = nullptr, *dfly_cat = nullptr, *dfly_d = nullptr,
          *dfly_lg = nullptr;
    uint8_t* dfly_catq = nullptr;
    int64_t snap_base = -1;
    int snap_rows = 0;
    /// The DFly snapshot slot of trunk layer il, or -1
    int dfly_slot(int il) const;
    float spec_min_p = 0.f;                           // a window's drafts while their joint probability
                                                      // under the drafter's head stays >= this
    cudaEvent_t ev_moe = nullptr, ev_mtp = nullptr;   // the MoE block's routing event: ev (the decode's), ev_mtp
    ~Engine();
    // ---- the K/V's growth: the chunks the sparse layers' ranges need, from free VRAM or the main GPU's slots
    int s_max = 0;   // the main GPU's slots at the start
    /// Chunks the sparse layers' ranges need mapped for `cells` cells that they do not have
    int64_t kv_need(int64_t cells) const;
    /// Room for `cells` cells (a step at a time): chunks from the free VRAM above the reserve, then the main GPU's
    /// slots'.  The GPU is idle first (its slots may be read).
    void ensure(int64_t cells);
    /// The main GPU's slots fewer by enough for `chunks` chunks: each MoE layer keeps its most used residents in the
    /// slots that stay (moved down there), the others go; the chunks past the slots that stay go to `spare`.
    void shrink_main(int64_t chunks);
    /// the layers whose experts the main GPU's slots hold (a slot a layer given up is this many slots)
    int lent_layers() const;
    /// n chunks for a buffer the prompt path maps for a while: the spare ones, the free VRAM above kReserve (new
    /// chunks), the rest from the main GPU's last slots (shrink_main puts theirs in spare)
    bool lend_chunks(int64_t n);
    /// The main GPU's residents before a lend (lend_chunks), and the copies that put the ones it displaced back into
    /// the slots that came back (queue_restore), served by pump ahead of the plan's
    std::vector<std::vector<int32_t>> lent_from;
    std::vector<Planned> restore;
    size_t restore_next = 0;
    /// The residents a lend displaced, queued back into the main GPU's empty slots (the most used first): the state the
    /// answer had before the prompt, not the prompt's routing's
    int queue_restore();
    /// The chunks the main GPU's slots of every layer lack for n slots a layer
    int64_t slot_chunks_lacking(int n) const;
    /// The main GPU's slots up to s2 a layer, their chunks the spare ones first, else new: they come back empty, the
    /// mover's next plan fills them.  A map that fails leaves every layer at the count it had (what it mapped stays,
    /// for a later growth).
    void grow_slots(int s2);
    /// The main GPU's slots back toward s_max from the spare chunks and the free VRAM above kReserve (after the prompt
    /// path's lent buffers went)
    void slots_back();
    /// After a request: the K/V's chunks past what the state needs (two steps of room) go back to the main GPU's slots,
    /// which come back empty (the rebalance fills them); chunks no slot takes are freed.
    void relax();

    // ---- a prompt part: chunks through the prompt path (`prompt`, when it is set up and the part has chunk_min
    // tokens or more: pieces as even as chunk_cap allows), else forwards of kMaxT rows
    Prompt* prompt = nullptr;
    int64_t chunk_cap = 0, chunk_min = 0;
    // --prefill-pass: a part of two chunks or more in chunks of up to pass_cap rows while the prompt path has their
    // buffers (Prompt::pass_begin; pass_end after the part gives them back)
    int64_t pass_cap = 0;
    /// A read's checkpoints (the conversation cache's, Serve): at each multiple of snap_every it passes and at the
    /// places in `wanted` (ascending); take(p, filled) hands one over - `filled` the buffer a snapshot inside a chunk
    /// went to (Prompt::run, add_snapshot), null: the state now, at p == pos(); buffer() a pinned checkpoint buffer
    /// for a snapshot inside a chunk (null: none)
    struct Snaps {
        std::vector<int64_t> wanted;
        std::function<void(int64_t, void*)> take;
        std::function<void*()> buffer;
        bool wants(int64_t p) const { return std::find(wanted.begin(), wanted.end(), p) != wanted.end(); }
    };
    int64_t snap_every = 8192;          // --prompt-cache-every (this path's default)
    std::vector<int64_t> chunk_snaps;   // the snapshots inside the next chunk: the multiples of snap_every, `wanted`'s
    std::vector<std::pair<int64_t, void*>> inside;   // the chunk's snapshots taken and their buffers, until it ends
    /// n tokens into the state; `on(done)` after each piece (false: stop there); `snaps`: the read's checkpoints
    /// (null: none taken).  Returns the logits row of the last token (host_logits), -1 when stopped first.
    int feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on, const Snaps* snaps = nullptr);
    /// A snapshot taken inside a chunk at `p` (Prompt::run) into `buf`, Snaps::buffer()'s, laid out as state_out lays
    /// a checkpoint out: for Snaps::take once the chunk has run
    void add_snapshot(int64_t p, void* buf) { inside.emplace_back(p, buf); }

    // ---- the state the conversation cache keeps (Cache, Serve).  The sparse layers' cells and the pooled keys are by
    // position: what a shorter state keeps is already right, and a parked conversation keeps a copy of them
    // (cells_range).  The window layers' rings and the indexer's tail hold the last cells only: going back up to kMaxT
    // tokens leaves them whole (the ring has kMaxT cells to spare, the tail 16: cut(), the cache's free rewind);
    // further back takes a checkpoint of both taken at or before the point - its bytes (state_out), with a prompt end's
    // logits.
    size_t snap_bytes() const;
    /// A checkpoint's buffer: the snapshot's bytes, a 16-byte header (whether its logits follow), the logits
    size_t ckpt_bytes() const { return snap_bytes() + lamina::core::end_logits_bytes(m->g.n_vocab); }
    const std::vector<float>* end_logits = nullptr;   // a prompt end's logits, for the checkpoint state_out writes then
    std::vector<float> held_logits;                   // a prompt end's, back from its checkpoint (state_in)
    bool logits_held = false;
    /// The state now into `host` (a ckpt_bytes() buffer): the rings, tails and the drafter's ring, then a header
    /// (whether logits follow) and end_logits where they are set
    bool state_out(uint8_t* host);
    /// The state `host` holds, at `p`: the rings, tails and the drafter's ring on the device, its logits where it has
    /// them (held_logits)
    bool state_in(int64_t p, const uint8_t* host);
    /// An empty sequence
    void state_reset();
    /// The state back to its first `keep` tokens, kMaxT or fewer before its end: the cells and the rings as they are
    void cut(int64_t keep);
    /// The sparse layers' cells [lo, hi) and their pooled keys between the device and `host`, laid out as a copy of
    /// cells [lo, held) (a parked conversation's for lo 0: a layer's K/V rows, then its pooled keys); lo a whole number
    /// of pools
    bool cells_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host);
    uint64_t cells_bytes(int64_t lo, int64_t held) const;
    /// Cells [lo, hi) of a parked copy of `held` cells into `out`, laid out as cells_range lays them out
    void cells_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;

    void quant(const float* x, int64_t rows, int64_t n, uint8_t* out, cudaStream_t s_ = nullptr);
    // the decode's branches: sb1 and sb2 forked from st at a layer's points and joined (fork(): the branch streams wait
    // for st; join(): st waits for them), events made at the start and used again by every layer and capture
    bool branches = [] {
        const char* v = std::getenv("LAMINA_HY4_BRANCHES");
        return v == nullptr || std::atoi(v) != 0;
    }();
    cudaStream_t sb1 = nullptr, sb2 = nullptr;
    // the decode's chain with fewer kernels (quantizations in the kernel before them, the MoE's end and the post norm
    // with iHC's post each one kernel): the same bytes (LAMINA_HY4_FUSE=0: the kernels apart)
    bool fuse = [] {
        const char* v = std::getenv("LAMINA_HY4_FUSE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // the pre-mix's second pass quantizing xn too: its one block a row made it slower (an A/B, off)
    bool fuse_pre = std::getenv("LAMINA_HY4_FUSE_PRE") != nullptr;
    cudaEvent_t ev_fork = nullptr, ev_j1 = nullptr, ev_j2 = nullptr, ev_q = nullptr;
    bool br_on() const { return branches && sb1 != nullptr && trace < 3; }
    void fork(cudaStream_t a, cudaStream_t b = nullptr);
    void join(cudaStream_t a, cudaStream_t b = nullptr);
    void mmvq(const Mat& w, const uint8_t* xq_, float* y_, int T, cudaStream_t s_);
    void mmvq(const Mat& w, const uint8_t* xq_, float* y_, int T);
    unsigned blocks(int64_t n) const { return (unsigned) ((n + hy4k::kThreads - 1) / hy4k::kThreads); }

    // ---- a forward.  Its GPU work runs in segments between the CPU's parts: segment 0 is the embedding and the layers
    // up to the first MoE layer's routing; segment s > 0 the s-th MoE layer's end (the CPU's rows merged, the weighted
    // sum, routed_up, the FFN's norm and iHC post) and the layers after it up to the next MoE layer's routing, the last
    // one the head.  Each (segment, rows) pair is captured once as a CUDA graph: what changes from one forward to the
    // next is in device memory (the tokens, the positions, the Engram rows, the slots' table) or in mapped host memory
    // (the CPU's rows), and every decision a row's position makes (its cells, its group's pooling, the indexer's pick)
    // is the GPU's.
    std::vector<int> moe_layers;
    std::map<int, cudaGraphExec_t> graphs;
    bool use_graphs = true;
    // pictures (--vision): the request's (feed's) rows; a forward's image cells staged for its first segment
    bool vision = false;
    const ImgReq* img = nullptr;
    float *img_rows_d = nullptr, *h_img = nullptr;
    int32_t *img_slot_d = nullptr, *h_slot = nullptr;
    // the cells' M-RoPE positions (--vision: every rope reads them; a CUDA graph keeps the table's address, its
    // contents change): a request's with pictures, else each cell's index (mrope_identity)
    hy4k::MRope mr;
    int32_t* mrope_d = nullptr;
    std::vector<int32_t> mrope_h;
    bool mrope_identity = false;

    /// The table for a request (`ir`: its pictures' cells and positions, the cells after its prompt counting on from
    /// ir->next; null: the identity, written only where a request with pictures left another).
    void mrope_set(const ImgReq* ir);

    /// T rows (tokens toks, at positions pos() ..) through the model; logits of every row into `logits`.
    void forward(const int32_t* toks, int T);

    void run_segment(int s, int T);

    void enqueue_segment(int s, int T);

    /// Engram, the attention, and the FFN's input (xn, its q8_1 rows in xq; iHC's post weights in `post`)
    void front(Layer& l, int T);

    /// A layer's attention over T rows: its input normed in xn, its output (wo, the post-attention norm) in y
    /// `xq_made`: xn's q8_1 rows are in xq already; `post_fused`: y left before the post-attention norm (the caller's
    /// k_rms_post does it with iHC's post)
    void attend(Layer& l, int T, bool xq_made = false, bool post_fused = false);

    /// The sparse layer's indexer: the rows' index keys into the tail, the groups they complete pooled, and each row's
    /// cells: every cell while its visible groups (those before its own) are within the reach, else the top groups'.
    void indexer(Layer& l, int T, cudaStream_t is);

    void dense_ffn(Layer& l, int T);

    /// The MoE layer's GPU work before the CPU's: the routing, the routed input to the host (an event when it is
    /// there), the experts with a VRAM slot, the shared expert.
    void moe_front(Layer& l, int T);

    /// The host's part of an MoE layer, between two segments: each entry to its holder (the main GPU's slots, which the
    /// segment before ran; a tier's, whose share runs now on that GPU; else the CPU pool), the tiers' and the CPU's
    /// rows into mapped memory (h_out, with h_miss), which the next segment merges.
    void cpu_part(Layer& l, int T);

    /// The MoE layer's end: the CPU's rows merged (read through the mapping), the weighted sum, routed_up, the shared
    /// expert added, the FFN's norm, iHC's post.
    void moe_end(Layer& l, int T);
    /// iHC's pre-mix of the decode's T rows from X into xh (and xn with `wn`), `m_mix` mixes (2 hc for a layer: post
    /// weights into `post_out`; hc for the head), over many blocks
    /// With `with_q`, xn's q8_1 rows into xq as well (true: made; else the caller quantizes)
    bool hc_pre(const float* fn, const float* scale, const float* base, int m_mix, float mag, float* post_out,
                const float* wn, int T, bool with_q = false);
    /// The entries the slots hold grouped by expert (expert_groups.cuh's scan form, or the serial one for more)
    static void group_slots(const int32_t* ids_, int n_ent, int K_, int E_, const int32_t* slot_of,
                            const uint8_t* slots, size_t stride, unsigned long long* gptr, int32_t* gstart,
                            int32_t* ngroups, int32_t* edst, int32_t* etok, cudaStream_t s_);
    /// iHC's post of the decode's T rows: X += y * post, a thread a column of every stream
    void hc_post(int T);
    /// The MoE layer's output in y: the CPU's rows merged, the weighted sum, routed_up, the shared expert added, the
    /// norm `post_fused`: y left as routed_up's (the caller adds the shared expert's and norms it with iHC's post)
    void moe_out(Layer& l, int T, bool post_fused = false);

    // ---- the MTP block (blk.<n_layers>): row t takes token toks[t] at position p0 + t and the state src[t] (the
    // ring's slot of the position before, -1 - k for row k of the block's own last output, kNoState for zeros); eh_proj
    // of [enorm(embedding) | hnorm(state)] is its residual, a sparse layer's attention and latent MoE on it (no iHC),
    // the shared head's norm, the trunk's head.  Its attention runs over every row (their K/V, pooled keys and tail);
    // the FFN and the head over the last row alone (`head`: its logits into mtp_lg, its output state into mtp_h row 0).
    void mtp_forward(const int32_t* toks, const int32_t* src, int T, int64_t p0, bool head);
    /// DFly2's greedy drafts after `bonus`, the token at `anchor` (the state's end): one pass of its layers over
    /// the block [bonus, masks] at anchor .., row 0 fused with the trunk's state of anchor - 1, each layer's cells the
    /// trunk layer's picks of that row and the block's own (its K/V written into the trunk layer's cells past the
    /// state); then draft k from row k + 1's state corrected with the embedding of draft k - 1 (the bonus token's for
    /// the first), through the trunk's head.  None when the last pass did not end at anchor - 1 (a restored state),
    /// fewer than n past --spec-min-p.
    // the block pass's window values on the device ([0] the source row, [1] the anchor, [2] the ring's row), the
    // trunk's state row copied out of the ring, the pass's graphs by block size (LAMINA_HY4_DFLY_GRAPH=0: none)
    int32_t *dfly_prm_d = nullptr, *h_dfly_prm = nullptr;
    float* dfly_ring = nullptr;
    std::map<int, cudaGraphExec_t> dfly_graphs;
    bool dfly_graph_on = [] {
        const char* v = std::getenv("LAMINA_HY4_DFLY_GRAPH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    /// The block's W rows through DFly's layers into dfly_out: the cells, the embeddings fused with the trunk's state
    /// (row 0), the layers, the final norm; the window's values from dfly_prm_d.  `dump`: the embeddings to the host
    /// (not under capture)
    void dfly_block(int W, bool dump);

    std::vector<int32_t> dfly_draft(int32_t bonus, int64_t anchor, int n);
    // LAMINA_HY4_DFLY_DUMP=FILE: DFly's first pass written for a check against a reference from the BF16 weights: the
    // sizes, the trunk's state, the block's embeddings, each layer's picks and its trunk layer's K/V rows
    // up to the block's end (the block's own written by the pass), the block's final states, the first draft's state
    const char* dfly_dump_path = std::getenv("LAMINA_HY4_DFLY_DUMP");
    std::vector<float> dfly_dump_emb;
    void dfly_dump(int64_t anchor, int32_t bonus, int W, int64_t src);

    /// The state source of position p's MTP row: the ring's slot of p - 1, zeros at 0
    static int32_t ring_src(int64_t p) { return p == 0 ? hy4k::kNoState : (int32_t) ((p - 1) % kHRing); }
    /// The MTP block caught up with the trunk over n tokens at
    /// positions p0 .. (their states in the ring): its attention
    void mtp_catch_up(const int32_t* toks, int64_t n, int64_t p0);
    /// One drafted window after x, the token at pos() (`rows`: the tokens the MTP block has not caught up with, x
    /// last): up to n drafts (the MTP block's or DFly's), the window [x, drafts] through the trunk, row k's target
    /// token from `pick` (its logits; the history of the tokens kept so far) while it matches draft k; the state then
    /// ends after the kept drafts.
    /// `rows` becomes the window's kept tokens (x and the drafts kept), `next` the token after them (the first row's
    /// pick that is no draft, or the last row's; -1 where that row's logits hold a non-finite one), and `kept` the
    /// drafts kept, each passed to `keep` with its row first (false: stop there, the state up to it; next -2).
    struct Window {
        std::vector<int32_t> drafts;
        int kept = 0;
        int32_t next = -1;
        bool looked = false;   // the drafts the context's own continuation (prompt lookup)
    };
    // prompt lookup (--spec-lookup N): when the text's last N tokens or more occurred before and the tokens that
    // followed there outnumber the drafter's drafts, the window takes up to kMaxT - 1 of them instead; the drafter's
    // history is the state's tokens, its first sfx_ok of them right (rewind and unpark lower it)
    int lookup_min = 16;
    std::unique_ptr<lamina::spec::SuffixDrafter> sfx;
    size_t sfx_ok = 0;
    int64_t looked_windows = 0;
    /// The context's continuation after x (the token at pos()) when it is longer than n tokens, else none
    std::vector<int32_t> look_up(int32_t x, int n);
    /// The rows' tokens by a request's chain (lamina/program/head_sampler.hpp): row k's at position at + k, after
    /// tail[0..n_tail) and win[0..k] (win null: one row, the tail's last token its win[0]); -1 for a non-finite row
    lamina::program::HeadSampler sampler{kMaxT};
    lamina::program::BiasRow logit_bias;   // a request's logit_bias, the row sampler's picks add
    void pick_rows(const lamina::kernels::SamplerParams& sp, int row0, int rows, int64_t at, const int32_t* tail,
                   int64_t n_tail, const int32_t* win, int32_t* out);
    /// The token after the state's last one from the last forward's logits row `row`: at position pos(), after `hist`
    /// (the text before it, its last token last)
    int32_t pick_next(const lamina::kernels::SamplerParams& sp, int row, const std::vector<int32_t>& hist);
    /// A row of logits the host holds (a snapshot's) back into the logits' row 0, for pick_next
    void logits_in(const std::vector<float>& lg);
    /// `sp`: the request's chain; tail[0..n_tail): the text before x (the penalties' history, x not in it)
    template <class Keep>
    Window drafted(std::vector<int32_t>& rows, int n, const lamina::kernels::SamplerParams& sp, const int32_t* tail,
                   int64_t n_tail, Keep keep) {
        Window w;
        const int64_t P = pos();
        const auto td = Clock::now();
        w.drafts = look_up(rows.back(), n);
        if (!w.drafts.empty()) {   // the drafter's pass skipped; the MTP block over the rows before x (x comes later)
            w.looked = true;
            ++looked_windows;
            if (!m->dfly.on && m->has_mtp && rows.size() > 1)
                mtp_catch_up(rows.data(), (int64_t) rows.size() - 1, P - (int64_t) rows.size() + 1);
        } else {
            w.drafts = m->dfly.on ? dfly_draft(rows.back(), P, n) : draft(rows, P - (int64_t) rows.size() + 1, n);
        }
        if (trace) tr.draft += ms_since(td);
        std::vector<int32_t> win{rows.back()};
        win.insert(win.end(), w.drafts.begin(), w.drafts.end());
        forward(win.data(), (int) win.size());
        // row k's token at position P + 1 + k, after the text and the window's tokens before it: a draft passes only as
        // the token the request's chain picks there, so the text is the one a token at a time gives
        int32_t picks[kMaxT];
        pick_rows(sp, 0, (int) win.size(), P + 1, tail, n_tail, win.data(), picks);
        const lamina::spec::Accepted a = lamina::spec::accept_drafts(picks, w.drafts, keep);
        w.kept = a.kept;
        w.next = a.stopped ? -2 : a.next;
        cut(P + w.kept + 1);   // the window's rows after the kept drafts out (fewer than kMaxT: no checkpoint)
        rows.assign(win.begin(), win.begin() + 1 + w.kept);
        return w;
    }

    /// Greedy drafts after `rows` (tokens at positions p0 .., the last the token they follow, every row's state in the
    /// ring): one pass for the rows and the first draft, then each next draft from the last one's output state.
    /// A draft from a row of the drafter's logits on the device: its argmax and its probability under them
    /// (1 / sum exp(l - max)) by k_pick, 8 bytes to the host; -1 once the drafts' joint probability falls below
    /// --spec-min-p (`joint` the product so far)
    int32_t pick_draft(const float* lg_d, double& joint);
    int32_t *pick_d = nullptr, *h_pick = nullptr;
    std::vector<int32_t> draft(const std::vector<int32_t>& rows, int64_t p0, int n);

    // ---- the routed experts in VRAM: the main GPU's slots (holder 0) and the expert tiers' (the other GPUs, holders
    // 1..), every MoE layer the same count a GPU.  One ranking of a layer's experts by its routing counts places them:
    // the most used on the main GPU, the next on the first tier and so on, the rest on the CPU; an expert is held by
    // one GPU at most.
    struct Gpu {
        int dev = 0;
        std::string name;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        int S = 0;   // slots a layer
        // a tier's own buffers on its GPU: the routing and the routed input, its entries grouped, their rows
        int32_t* ids_d = nullptr;
        float* rin_d = nullptr;
        uint8_t *rinq_d = nullptr, *escr = nullptr;
        unsigned long long* grp_ptr = nullptr;
        int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
        float* rows_d = nullptr;
        float** out_d = nullptr;       // h_out's address (the mapping's, the same on every GPU), or with peer_rows
                                       // the main GPU's `parts`
        bool peer_rows = false;        // its rows stored into the main GPU's `parts` by its kernel (its context
                                       // reaches that memory: core::PeerLinks), none merged from h_out
        uint32_t** flag_d = nullptr;   // null: native_expert_rows_out raises no flag
        unsigned* counter_d = nullptr;
        std::map<int, cudaGraphExec_t> graphs;   // layer * 16 + rows
        // --tier-doorbell: the doorbells (mapped, a segment each), the shares' events, the forward's graphs by rows
        uint32_t *door = nullptr, *door_d = nullptr;
        std::vector<cudaEvent_t> door_ev;
        std::map<int, cudaGraphExec_t> door_graphs;
        int64_t hits = 0;
        // the slots' copies from the arena: their stream, the copies in flight in order, their events, the queue
        cudaStream_t cst = nullptr;
        std::deque<SlotMove> moves;
        std::vector<cudaEvent_t> free_ev;
        std::unique_ptr<CopyQueue> mover;
        double h2d_gbps = 6.0;          // its copies from the arena (the slots'
                                        // first fill), for the copies kept in flight
        std::vector<Planned> backlog;   // the last plan's moves for it, the largest
                                        // gain first; `next` the first not started
        size_t next = 0;
    };
    std::vector<Gpu> gpus;                    // [0]: the main GPU
    static constexpr int32_t kPending = -2;   // slot_expert of a slot whose copy is in flight
    // the moves: when an answer starts, the slots toward the ranking with the prompt's routing counted, every copy it
    // takes (LAMINA_HY4_ANSWER_MOVE=0: none); every 128 generated tokens up to move_budget copies
    int move_at_start = [] {
        const char* v = std::getenv("LAMINA_HY4_ANSWER_MOVE");
        return v ? std::max(0, std::atoi(v)) : 512;
    }();
    int move_budget = [] {
        const char* v = std::getenv("LAMINA_HY4_MOVE_BUDGET");
        return v ? std::max(0, std::atoi(v)) : 32;
    }();
    // --adapt-every 0: the start's placement stays - no moves planned (at an answer's start, during it, after it), the
    // residents a lend displaced back before the next forward - so every process writes the same output
    bool adapt = true;
    int main_dev = 0;
    std::vector<char> tier_used;   // a forward's layer: the tiers given entries

    /// The main GPU's slots (as many a layer as `main_gib` GiB hold; negative: its free VRAM less a reserve) and each
    /// of `tier_devs`' (its free VRAM less a reserve), filled by the profile's ranking (else experts in order).
    void place_slots(double main_gib, const std::vector<int>& tier_devs);
    /// --arena-place: the pinned places of each layer's experts timed (every core reading one at a time); within a
    /// layer the experts the CPU reads (on no GPU), the most used first, take its fast places, swapped with the slow
    /// places' experts (those on a GPU, then the CPU's least used).  `dry`: timed and reported only.
    void place_arena(bool dry);
    /// A layer's experts, the most used first (ties by id)
    std::vector<int32_t> ranking(const Layer& l) const;
    void upload_table(Layer& l, int gi);
    /// Expert e into GPU gi's slot k (its blob from the RAM arena), out of any other GPU's slot
    void put_slot(Layer& l, int gi, int k, int32_t e);
    /// The GPUs' slots toward the ranking: in each layer the experts the GPUs hold together should be the most used, as
    /// many as they have slots; each of those on the CPU takes an empty slot, else the slot of the least used resident
    /// outside them while that one is used less (by 1.25x).  Which GPU holds an expert is left as it is (a tier's rows
    /// come beside the CPU's).  The moves, the largest gain first, at most `max_copies` (and no fewer than the moves
    /// still waiting from the last plan), replace those: pump() copies them a GPU's link at a time, a resident leaving
    /// its slot when its copy starts, an expert switched in when its copy has landed (settle).  With `halve` the counts
    /// are halved after.
    int plan_moves(int max_copies, bool halve);
    /// The planned moves started while each GPU's copies in flight are under about a window's worth of its link
    /// (`kMoveWindowMs`), each checked against the slots as they are now: its resident out of the slot first.  Between
    /// forwards only (the slots it empties are not being read).
    static constexpr double kMoveWindowMs = 100.0;
    int pump();
    /// Between forwards: the copies that have landed switched in, more started
    void step_moves();
    bool moves_waiting() const;
    /// Every copy queued landed and switched in (adapt off: the placement as the requests leave it, not as the copies'
    /// timing does).  Between forwards only.
    void drain();
    /// Expert e's copy into slot k (empty) of GPU gi's slots of layer li, queued on that GPU's copy thread
    void issue(int li, int gi, int k, int32_t e);
    /// The slot copies that have landed (`wait`: all of them, waited for) switched into their GPUs' tables: the expert
    /// into its new slot and out of a slot it had on another GPU.  Between forwards only.  Returns the copies switched.
    int64_t moves_landed = 0;   // copies switched in since the start
    int settle(bool wait);
    /// Each GPU's free VRAM, for the log ("GPU 1 812, GPU 0 1210, ..." MiB)
    std::string vram_free();
    /// A tier's share of an MoE layer, on its GPU (current): the routing and the routed input from the host, its
    /// entries grouped and run, their rows into the mapped h_out (the next segment merges them as the CPU's)
    void tier_enqueue(Gpu& gp, int gi, Layer& l, int T, cudaEvent_t done = nullptr);
    // --tier-doorbell: the forward's segment whose MoE layer the host's part serves (-1: none, or the MTP block's)
    bool tier_doorbell = false;
    int door_seg = -1;
    /// Every tier's shares of a forward of T rows queued (a graph a tier and a row count), each behind its doorbell
    void door_launch(int n_seg, int T);
    void tier_launch(int gi, Layer& l, int T);
    // a profile: 'HY4P', n_layers, n_expert, then each MoE layer's shares of its routing (float, summing to 1)
    bool profile_loaded = false;
    std::string profile_from;
    /// The start: the learned profile when it holds this model's shape, else --expert-profile's.  Its shares rank the
    /// experts and count as 1,000 entries a layer of routing until the rebalances halve them.
    void load_profile();
    /// The learned profile: each layer's share of the run's routing and the start's share at equal weight (the run's
    /// alone without a start); written once `save_every_min` minutes passed since the last (`force`: now)
    void save_profile(bool force);

    // --prefill-lend: an answer that has run lend_after tokens lends the prompt path's buffers (lend_bytes) to the main
    // GPU's slots, which may then grow lend_slots past s_max; the next prompt part takes them back (Prompt::base_give,
    // base_take)
    int64_t lend_after = 0;
    size_t lend_bytes = 0;
    int lend_slots = 0;
    bool base_lent = false;
    void maybe_lend(int64_t produced);
    // --warm-ms: a request after a pause keeps every GPU running that long from its start (warm_up), a kernel on a
    // stream a GPU.  A device sync would wait for the kernel's rest: it runs under a WarmPause, which stops the
    // kernels (their mapped flag) and starts them again for the warm-up's rest
    int warm_ms = 500;
    std::vector<cudaStream_t> warm_st;
    std::vector<int*> warm_flag_d;   // the flag as each GPU reads it
    int* warm_flag = nullptr;        // mapped host memory: nonzero stops the kernels
    int warm_paused = 0;             // the WarmPauses alive
    Clock::time_point warm_until{};
    Clock::time_point last_end{};
    bool served = false;
    /// The warm-up's streams (the lowest priority, a GPU) and its flag, made at the start: a request does not pay for
    /// them
    void warm_streams();
    void warm_up();
    /// The warm-up's kernels launched for its rest (none once it has passed)
    void warm_launch();
    /// The warm-up stopped while one lives, started again for its rest after the last
    struct WarmPause {
        Engine& e;
        explicit WarmPause(Engine& en);
        ~WarmPause();
        WarmPause(const WarmPause&) = delete;
        WarmPause& operator=(const WarmPause&) = delete;
    };
    /// row r's logits on the host
    void host_logits(int r, std::vector<float>& out);
};

using lamina::program::argmax_row;

// ------------------------------------------------------------------------------------------------ the prompt path
namespace MMQ = lamina::prefill::mmq;
constexpr size_t kQ8Block = 144;   // bytes of a q8_1 block of MMQ's layout (128 values)

/// A GPU's share of a prompt chunk's routed experts: the entries of the experts in its slots and, on the streaming GPU,
/// of the experts no GPU holds (copied from the arena into two staging buffers in turn); their rows summed per token
/// into `acc`, which a tier hands to the main GPU through pinned memory.
struct MoeDev {
    int gi = 0, dev = 0;
    cudaStream_t st = nullptr, cst = nullptr;
    cudaEvent_t done = nullptr, copied[2] = {}, used[2] = {};
    std::unique_ptr<MMQ::Context> mmq;
    uint8_t *tq = nullptr, *eq = nullptr, *hq = nullptr;
    float *gu = nullptr, *h = nullptr, *rows = nullptr, *acc = nullptr;
    int32_t *ident = nullptr, *plan = nullptr, *plan_h = nullptr;
    int64_t ident_rows = 0;
    float* acc_h = nullptr;
    __half* acc16 = nullptr;   // a tier's sums as halves (Prompt::sum_f16)
    // the second half's (Prompt::run's halves): its plan's host copy, its sums' end on a tier
    int32_t* plan_h2 = nullptr;
    cudaEvent_t done2 = nullptr;
    uint8_t* stage[2] = {};
};

/// The prompt path: a chunk of up to `cap` rows a forward.  The main GPU runs the projections on llama.cpp's MMQ (the
/// Q8_0 weights read once a chunk), the attention a head group of 32 at a time on the tensor cores (the window layers
/// over their cells in position order, the sparse ones over the indexer's pick, its scores on the tensor cores), the
/// router and the shared expert; the routed experts run on every GPU that holds some (MMQ over its slots), the ones no
/// GPU holds on the GPU with the fastest link, copied there from the arena.  The state it leaves is the decode's.
struct Prompt {
    Engine& E;
    Model* m = nullptr;
    int cap = 0;    // rows a chunk's dense steps take at once (a sub-chunk of a pass)
    int pass = 0;   // rows the MoE takes at once (--prefill-pass; cap when off): a chunk's rows
    // a sub-chunk's views of the pass's buffers (front, attend, indexer, dense_ffn): its streams, post weights,
    // positions, Engram rows (eng_T the pass's rows: a module's stride) and their valid flags
    float *Xc = nullptr, *postc = nullptr, *evalidc = nullptr;
    int32_t* posc = nullptr;
    uint8_t* erawc = nullptr;
    int eng_T = 0, hids_T = -1;
    // the main GPU's buffers a chunk's MoE and streams take whole: --prefill's rows (base, kept), the pass's (lent:
    // allocated by pass_begin for a part, freed by pass_end); the running set in the members below
    struct Bufs {
        float *X = nullptr, *y = nullptr, *sy = nullptr, *post = nullptr, *evalid = nullptr, *wts = nullptr,
              *rin = nullptr, *tmp = nullptr, *acc = nullptr;
        uint8_t *eraw = nullptr, *mq = nullptr, *tq = nullptr;
        int32_t *ids = nullptr, *tok_d = nullptr, *pos_d = nullptr;
    };
    Bufs base, lent;
    // fr: the prompt path's own buffers on the main GPU, one VMM range (lend_base: --prefill-lend), planned by lalloc
    // while init runs, made by base_commit; base_give lends its
    // chunks to the main GPU's slots, base_take maps them back
    bool lend_base = false;
    std::vector<std::pair<void**, size_t>> lend_plan;
    std::unique_ptr<lamina::core::VmmRange> base_vm;
    bool base_mapped = true;
    template <class T> void lalloc(T*& p, size_t n) {
        if (!lend_base) {
            p = dalloc<T>(n);
            return;
        }
        lend_plan.emplace_back(reinterpret_cast<void**>(&p), (std::max<size_t>(n * sizeof(T), 256) + 511) / 512 * 512);
    }
    void base_commit();
    /// Between prompts (an answer N tokens long): the buffers' chunks to the main GPU's slots, which grow into them
    void base_give();
    /// A prompt part: the buffers mapped again, the slots past what is left giving way
    void base_take();
    bool lent_live = false;
    int rows_now = 0;                         // the running set's rows
    int64_t pass_p0 = 0;                      // the running pass's first position
    int min_rows = 32;                        // a shorter part goes through the decode's forwards
    static constexpr int kG = hy4p::kQRows;   // heads a pass
    static constexpr int kEmax = 4096;        // a group's entries at most
    static constexpr int kStage = 32;         // experts a staging buffer
    static constexpr int kSub = 512;          // rows a pass of Engram's and the dense FFN's products
    int R = 0;                                // the indexer's rows a pass
    int streamer = 0;                         // the devs index that runs the experts no GPU holds
    uint8_t* gsc = nullptr;                   // the router product's scratch (a K split's partial
                                              // sums: few rows fill the card that way, and a chunk's
                                              // thousands split in three run ~11% sooner)
    size_t gsc_bytes = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t routed = nullptr, routed2 = nullptr;   // a half's routing on the host (routed2: the second half's)
    // the main GPU's rows
    float *X = nullptr, *xh = nullptr, *xn = nullptr, *y = nullptr, *sy = nullptr, *emb = nullptr, *post = nullptr;
    uint8_t *xq = nullptr, *qrq = nullptr, *hdq = nullptr, *oq = nullptr, *ikq = nullptr, *subq = nullptr,
            *fhq = nullptr, *shq = nullptr, *mq = nullptr, *eraw = nullptr;
    float *qa = nullptr, *kva = nullptr, *qg = nullptr, *ql = nullptr, *gt = nullptr;
    float *iq = nullptr, *ik = nullptr, *iv = nullptr, *ig = nullptr, *iw = nullptr, *scores = nullptr;
    float *erows = nullptr, *ekv = nullptr, *evalid = nullptr, *fg = nullptr, *fu = nullptr, *fh = nullptr;
    float *logits_r = nullptr, *wts = nullptr, *rin = nullptr, *sg = nullptr, *su = nullptr, *sh = nullptr,
          *tmp = nullptr;
    // the tiers' sums cross the links as halves (LAMINA_HY4_SUM_F16=0: floats): half the bytes, an error well under
    // the q8_1 rounding of routed_up's input
    bool sum_f16 = true;
    // a chunk of two sub-chunks or more in two halves overlapped (LAMINA_HY4_HALVES=0: its MoE in one piece)
    bool halves_on = true;
    int32_t *ids = nullptr, *cells = nullptr, *ncells = nullptr, *hids = nullptr, *hb = nullptr, *tok_d = nullptr,
            *pos_d = nullptr;
    int64_t hids_rows = 0;
    __half* lin = nullptr;
    // the host's (pinned)
    int32_t *h_ids = nullptr, *h_tok = nullptr, *h_pos = nullptr;
    float *h_wts = nullptr, *h_valid = nullptr;
    uint8_t *tq_h = nullptr, *tq_h2 = nullptr, *h_raw = nullptr;   // tq_h2: the second half's tiers' input
    uint32_t* h_rows = nullptr;
    std::vector<MoeDev> devs;   // [0] the main GPU, then the tiers in Engine::gpus' order
    // the snapshots inside a chunk (Engine::chunk_snaps, one buffer each): their bytes on the main GPU as state_out()
    // lays them out, each window layer's ring at ring_off[il], each indexer layer's tail at tail_off[il] (of the cache
    // layers, the MTP block's at [n_layers]), the drafters' ring at hring_off
    std::vector<uint8_t*> snap_devs;
    bool snap_dev_failed = false;   // (more_snap_dev's note given)
    std::vector<size_t> ring_off, tail_off;
    size_t hring_off = 0, snap_size = 0;
    size_t stage_bytes = 0;
    bool ok = false;
    double ms_moe = 0, ms_copy = 0;
    // LAMINA_HY4_PP_TRACE=1: every GPU waited for after each phase, the phases' sums printed after a chunk
    const bool trace = std::getenv("LAMINA_HY4_PP_TRACE") != nullptr;
    double ph[6] = {};
    Clock::time_point ph_t;
    void mark(int k);

    explicit Prompt(Engine& e) : E(e), m(e.m) {}

    /// The buffers of a chunk of `rows` on the main GPU and on each of `tier_devs` (before their slots take the rest);
    /// false (with a note) where MMQ cannot run one of the model's products.
    bool init(int rows, const std::vector<int>& tier_devs, int pass_rows = 0);

    /// init's check of every product a chunk runs: MMQ takes its type and rows (false, said: it does not)
    bool products_fit() const;

    /// init's buffers of a chunk's rows (a pass's where the stream's buffers and the MoE pass take it): on the
    /// main GPU and in pinned host memory
    void make_buffers();

    /// init's snapshot of the state inside a chunk: its parts' places (the engine's checkpoint's layout; false,
    /// said, where it differs) and a buffer for each multiple of snap_every a chunk can hold
    bool snapshot_layout();

    /// init's GPUs' shares of the routed experts: the main GPU's, then each tier's (streams, events, MMQ, buffers)
    void make_devs(const std::vector<int>& tier_devs);

    /// The GPU that streams the experts no GPU holds (the one whose link copies fastest) with its staging buffers,
    /// every GPU's work done; the link's rate (0: one GPU)
    double place_streamer();

    /// The prompt attention's shared memory: its kernels' limit raised
    void attention_smem();
    int main_dev = 0;
    std::unique_ptr<lamina::core::VmmRange> lent_vm;   // the lent set's addresses (mapped while a part runs in passes)
    double lend_ms = 0;

    Bufs take() const;
    void use(const Bufs& b, int rows);
    /// The lent set's buffers' bytes, in Bufs' order (each rounded to 512 in the allocation)
    std::vector<size_t> lent_sizes() const;
    size_t lent_total() const;
    /// The pass's buffers for a part, mapped from the chunks the main GPU's last slots give up (Engine::lend_chunks)
    /// and its free VRAM; false: no VMM or too few slots (the part runs in --prefill's chunks)
    bool pass_begin();
    /// The pass's buffers' chunks back to the main GPU's slots
    /// after a part (they come back empty, the mover fills them)
    void pass_end();

    unsigned blocks(int64_t n) const { return (unsigned) ((n + hy4k::kThreads - 1) / hy4k::kThreads); }
    void dense(const Mat& w, const uint8_t* x, int T, float* out, int64_t rows = 0, size_t row0 = 0, int64_t ld = 0);
    void q8(const float* x, int64_t rows, int64_t cols, uint8_t* out, int type = GgmlType::Q8_0,
            const int32_t* map = nullptr, int64_t ld = 0);

    /// A chunk that holds wanted snapshots beside its multiples of snap_every: their buffers more, of the VRAM the
    /// slots leave (the GPU's plan stays as it is; a buffer kept for the chunks after); one with no buffer is not taken
    void more_snap_devs();

    /// T rows (tokens toks at positions pos() ..) through the model; the last row's logits into the engine's logits
    /// row 0; the snapshots inside the chunk (Engine::chunk_snaps) into `snaps`' buffers.
    void run(const int32_t* toks, int T, const Engine::Snaps* snaps);

    /// The MTP block caught up over the chunk (its attention: K/V, pooled keys, tail), every row's state the trunk's
    /// normed final hidden of the row before (y; the ring's for the first), then the ring the chunk's last rows
    void mtp_catch_up(int T, int64_t p0);

    /// Engram, the attention, and the FFN's input (xn, its q8_1 rows in xq; iHC's post weights in `post`)
    void front(Layer& l, int T, int64_t p0);

    /// A layer's attention over a chunk: its input normed in xn, its output (wo, the post-attention norm) in y
    void attend(Layer& l, int T, int64_t p0);

    /// The sparse layer's indexer over a chunk: its rows' keys pooled into the groups they complete (the tail's cells
    /// before the chunk), the tail's last cells, each row's cells (every position while its visible groups are within
    /// the reach, else the top groups' by the tensor-core scores, R rows a pass).
    void indexer(Layer& l, int T, int64_t p0);

    void dense_ffn(Layer& l, int T);

    // ---- the routed experts.  The host takes each layer's routing, hands every entry to a GPU (its expert's slot,
    // else the streamer, which copies the expert from the arena) and plans each GPU's groups: experts of consecutive
    // blobs whose entries (up to kEmax) run as one MMQ product, their rows summed into the tokens' sums in pick order.
    struct Group {
        const uint8_t* w = nullptr;   // the first expert's blob on its GPU
        int n = 0, n_ent = 0, max_rows = 0, n_runs = 0;
        int o_bounds = 0, o_tok = 0, o_rtok = 0, o_rstart = 0, o_rent = 0, o_rw = 0;   // into the plan (int32)
    };
    struct Batch {   // the streamer's experts copied into one staging buffer, and its groups
        std::vector<int32_t> experts;
        int g0 = 0, g1 = 0;
    };
    struct DevPlan {
        std::vector<int32_t> P;
        std::vector<Group> groups;   // the batches' groups first, then the slots'
        std::vector<Batch> batches;
        int n_slot_groups = 0;
    };
    struct PlanSet {   // a half's plans: each GPU's groups, its entries by slot, the entries no GPU holds by expert
        std::vector<DevPlan> plans;
        std::vector<std::vector<std::vector<int32_t>>> slot_ents;   // [dev][slot]: entries
        std::vector<std::vector<int32_t>> free_ents;                // [expert]: entries no GPU holds
    };
    PlanSet ps[2];

    /// Groups over (blob index, entries) in ascending blob order from `base` (`stride` apart), split at kEmax entries
    void add_groups(DevPlan& dp, const uint8_t* blob0, size_t stride,
                    const std::vector<std::pair<int, const std::vector<int32_t>*>>& seq, const float* wts_h);

    /// The plan of T rows' routing (ids_h, wts_h: the host's copies from the rows' first) into half hf's PlanSet
    void plan_layer(Layer& l, int T, int hf, const int32_t* ids_h, const float* wts_h);

    void run_group(MoeDev& d, Layer& l, int T, const Group& gr, float* acc);

    /// GPU d's share of half hf's experts (T rows from row r0 of the chunk): its plan, its input (a tier's from the
    /// host), its groups (the streamer's batches copied from the arena between), a tier's sums out to the host
    void enqueue(MoeDev& d, Layer& l, int T, int hf, int r0);

    /// A sub-chunk's part of an MoE layer (its ts rows at r0 of the pass): the router's picks, routed_down's input, and
    /// with several sub-chunks the shared expert (its input the sub-chunk's xq)
    void moe_a(Layer& l, int ts, int r0, bool shared);
    void shared_expert(Layer& l, int ts, float* out);
    /// Half hf's routing out (T rows from row r0): routed_down's input as q8_1 rows (the main GPU's experts read them,
    /// the tiers a host copy), the picks and weights to the host; `routed` (routed2) marks them
    void route_out(Layer& l, int T, int r0, int hf);
    /// The host's wait for half hf's routing, its plan, every GPU's experts queued (the streamer's last)
    void start_moe(Layer& l, int T, int r0, int hf);
    /// Half hf's end of an MoE layer: the tiers' sums added in their order, routed_up, the shared expert's rows, the
    /// norm, iHC's post (T rows from row r0)
    void finish_moe(Layer& l, int T, int r0, int hf);
    /// The chunk's MoE over its T rows in one piece: the plan, every GPU's experts (the ones no GPU holds streamed
    /// once), the sums, routed_up, the shared expert's rows added, the norm, iHC's post.  `shared_done`: the sub-chunks
    /// made the shared expert's rows; else (one sub-chunk) it runs here, beside the experts.
    void moe_b(Layer& l, int T, bool shared_done);
};

}   // namespace lamina::hy4
