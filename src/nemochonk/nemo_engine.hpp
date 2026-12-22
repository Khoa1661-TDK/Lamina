// src/nemochonk/nemo_engine.hpp - Model storage, 3-tier placement (GPU0 + Peer GPU1 + CPU AVX2), and Engine.
#pragma once

#include "nemo_types.hpp"

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/weight_arena.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include "lamina/kernels/sampler.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lamina::nemochonk {

enum class Tier : uint8_t { Gpu0 = 0, Gpu1 = 1, Cpu = 2 };

struct ExpertLayer {
    int up_type = -1;
    int down_type = -1;
    int up_act_cpu = -1;
    int down_act_cpu = -1;
    size_t up_row = 0;
    size_t down_row = 0;
    size_t up_bytes = 0;
    size_t down_off = 0;
    size_t down_bytes = 0;
    size_t blob_bytes = 0;

    std::vector<Tier> home;            // [kExperts]
    std::vector<const uint8_t*> ptr;   // [kExperts] pointer on home's device/host
};

struct NemoModel {
    HParams hp;
    lamina::core::WeightArena arena0;
    int gpu0 = 0;
    int gpu1 = -1;   // peer GPU ordinal (-1 = none)

    QMat embedding;
    QMat head;
    Read readout;
    Block blocks[kNBlocks];
    MtpWeights mtp;

    ExpertLayer moe[kMoeLayers];
    uint8_t* gpu0_experts = nullptr;
    uint8_t* gpu1_experts = nullptr;
    lamina::core::HostAlloc pinned_experts; // direct DMA source when host memory permits
    std::vector<uint8_t> cpu_experts;       // host RAM for cold experts
    lamina::core::HostAlloc pinned_mtp;
    std::vector<uint8_t> mtp_experts_host;  // host RAM for blk.40 MTP experts (keeps GPU 0 VRAM free for hot main experts)
    int n_gpu0_experts = 0;
    int n_gpu1_experts = 0;
    int n_cpu_experts = 0;
    bool gpu_experts_soa = false;
    std::vector<void*> extra_dev_allocs;   // padded SOA buffers (e.g. ssm_alpha/beta)
    size_t dense_bytes = 0;

    ~NemoModel();
};

bool load_model(const std::string& path, NemoModel& m, int gpu0, int gpu1,
                double max_ctx, bool fp8_kv, bool want_mtp,
                double expert_vram_gib, const std::string& profile_path,
                std::string& err);

// Persistent low-latency thread pool for CPU AVX2/ggml-cpu cold expert evaluation.
class CpuPool {
public:
    explicit CpuPool(int threads);
    ~CpuPool();
    int size() const { return n_threads_; }
    void parallel_for(int n_tasks, const std::function<void(int task_id, int tid)>& fn,
                      const std::function<void()>& launch = {});

private:
    void drain(int tid);
    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::function<void(int, int)> fn_;
    int n_tasks_ = 0;
    // Keep the shared job cursor off the worker wake-up and completion lines.
    alignas(64) std::atomic<int> unclaimed_{0};
    alignas(64) std::atomic<int> epoch_{0};
    alignas(64) std::atomic<int> done_count_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
};

struct TcMoeMeta {
    static constexpr int max_rows = kPromptChunk * kTopK;
    static constexpr int max_tiles = max_rows / 32 + kExperts;
    lamina::kernels::NemoTcMoETile up[max_tiles];
    lamina::kernels::NemoTcMoETile down[max_tiles];
    int32_t toks[max_rows];
    int32_t dsts[max_rows];
};

struct PeerBuffers {
    static constexpr int tc_max_hid_rows = 6144;
    int dev = -1;
    cudaStream_t stream = nullptr;
    lamina::core::Event done;
    float* d1_latent = nullptr;    // [kPromptChunk * kExpertLatent]
    float* d1_x_gather = nullptr;  // [8 * kExpertLatent]
    int* d1_gather_idx = nullptr;  // [8]
    uint8_t* d1_q8_1 = nullptr;    // [max(768,4096)/32 * 36 * 8]
    uint8_t* d1_lat_q8 = nullptr;  // [768/32 * 36 * kPromptChunk] pre-quantized latent
    uint8_t* d1_lat_tc = nullptr;  // [768/32 * 36 * kPromptChunk] TC-packed latent
    uint8_t* d1_moe_hq8 = nullptr; // [kNemoPromptRows * (4096/32) * 36] grouped hidden Q8_1
    uint8_t* d1_tc_hid = nullptr;  // [tc_max_hid_rows * (4096/32) * 36] TC-packed hidden
    TcMoeMeta* d1_tc_meta = nullptr;
    TcMoeMeta* h1_tc_meta = nullptr;
    float* d1_mid = nullptr;       // [kNemoPromptRows * kExpertHidden]
    float* d1_out = nullptr;       // [kPromptChunk * kTopK * kExpertLatent]
    uint16_t* d1_out_f16 = nullptr; // [kPromptChunk * kTopK * kExpertLatent] FP16 D2H buffer for prefill
    void init(int device);
    void release();
    ~PeerBuffers() { release(); }
};

class NemoEngine {
public:
    std::unique_ptr<NemoModel> m;
    int max_ctx = 32768;
    bool fp8_kv = false;
    bool use_mtp = false;
    bool use_graphs = true;
    bool peer_fp4_ = false;
    int drafts = 3;
    int64_t pos = 0;
    int64_t lookups = 0;
    int64_t hits_gpu0 = 0;
    int64_t hits_gpu1 = 0;
    int64_t hits_cpu = 0;

    void init(std::unique_ptr<NemoModel> model, int ctx, bool fp8, bool mtp, int n_drafts, int cpu_threads);
    // Opt-in startup preallocation (LAMINA_NEMO_PREALLOC=1) for dual-GPU layered MXFP4 serve mode.
    void preallocate();
    ~NemoEngine();

    void reset();
    void remember_prompt_hidden(int row);
    // Process n tokens starting at current `pos`, advance `pos += n`.
    // Computes logits for the last `n_logits` rows (1..n) in d_logits_.
    void forward(const int32_t* tokens, int n, int n_logits = 1, bool save_snapshots = false);

    // Layer-by-layer (super-chunk) prefill for prompts with many tokens:
    // processes up to `super_chunk` tokens per MoE pass so cold expert weights
    // are read from DRAM once per super-chunk instead of once per 1024 tokens.
    // Returns false if disabled or unsupported (caller falls back to chunked forward()).
    struct LayerCkpt {
        int rel_end = 0;        // offset in (0..n] within tokens[0..n)
        bool is_end = false;    // copy d_logits_ when true
        void* host = nullptr;   // sizeof(Recurrent) + (kWidth + kVocab) * sizeof(float)
    };
    bool forward_prompt_layered(const int32_t* tokens, int n, bool want_logits, bool fill_mtp_cache,
                                int super_chunk = 0, const LayerCkpt* ckpts = nullptr, int n_ckpts = 0);

    // Sample token from d_logits_ row `row` (0..n_logits-1).
    int32_t sample(const lamina::kernels::SamplerParams& sp, int row, const std::vector<int32_t>& hist);

    // Run 1 MTP draft step from (token, hidden_row) and update MTP KV cache at `mtp_pos`.
    // Returns greedy drafted token id. If out_margin != nullptr, also writes top-2 logit margin.
    int32_t mtp_draft_one(int32_t token, const float* d_h_in, int mtp_pos, float* d_h_out,
                          float* out_margin = nullptr);
    float mtp_gate_ = 1.25f;   // margin threshold for 2nd adaptive MTP draft (LAMINA_MTP_GATE)

    // Populate MTP KV cache for positions [start_pos .. start_pos + n - 1].
    void mtp_prefill_cache(const int32_t* tokens, const float* d_h_rows, int start_pos, int n);

    // Verify `1 + n_drafts` tokens in one batched forward pass.
    // `drafts_in` has `n_drafts` proposed tokens; `anchor` is the verified token at `pos`.
    // Appends accepted tokens (at least 1: the bonus/correction token) to `out_tokens`.
    // Returns count of accepted drafts (0..n_drafts).
    int verify_drafts(int32_t anchor, const std::vector<int32_t>& drafts_in,
                      const lamina::kernels::SamplerParams& sp, std::vector<int32_t>& hist,
                      std::vector<int32_t>& out_tokens);

    // Copy last computed logits row to host (for --dump-full-logits / diagnostics).
    void read_logits(std::vector<float>& out, int row = 0);

    // Pointer to last target hidden state (on GPU 0) after forward().
    const float* last_hidden_dev(int row = 0) const { return d_last_h_ + size_t(row) * kWidth; }

    // Synchronize and copy last token's hidden state into `d_mtp_h_` for MTP drafting.
    void sync_stream();

    // Update MTP hidden buffer after committing `kept` tokens from a verify window.
    void commit_prefix(int kept, int total_rows);

    float* d_mtp_h() const { return d_mtp_h_; }
    float* d_mtp_h_tmp() const { return d_mtp_h_tmp_; }

private:
    friend class NemoCache;
    cudaStream_t stream_ = nullptr;
    cudaStream_t scatter_stream_ = nullptr;
    cudaEvent_t route_ready_ = nullptr;
    cudaEvent_t lat_tc_ready_ = nullptr;
    cudaEvent_t scatter_done_ = nullptr;
    Work* w_ = nullptr;
    Recurrent* state_ = nullptr;
    Recurrent* snapshots_ = nullptr;   // [kMaxVerify - 1]
    uint16_t* kv_[kKvLayers] = {};
    uint16_t* mtp_kv_ = nullptr;
    void* attn_scratch_ = nullptr;
    float* d_emb_buf_ = nullptr;       // [kPromptChunk * kWidth]
    float* d_logits_ = nullptr;        // [kMaxVerify * kVocab]
    float* d_last_h_ = nullptr;        // [kPromptChunk * kWidth]
    float* d_mtp_h_ = nullptr;         // [kWidth]
    float* d_mtp_h_tmp_ = nullptr;     // [kWidth]
    int* d_tokens_ = nullptr;          // [kPromptChunk]
    int* d_pick_ = nullptr;            // [kMaxVerify]
    float* d_margin_ = nullptr;        // [1] top-2 logit margin for adaptive MTP gating
    int* d_hist_ = nullptr;            // [kMaxVerify * 256]
    std::string dump_profile_path_;
    std::vector<uint64_t> expert_counts_;   // [kMoeLayers * kExperts] when LAMINA_DUMP_PROFILE is set
    void* sampler_scratch_ = nullptr;
    void* argmax_scratch_ = nullptr;

    // GPU 0 MoE staging
    float* d0_x_gather_ = nullptr;     // [8 * kExpertLatent]
    int* d0_gather_idx_ = nullptr;     // [8]
    uint8_t* d0_lat_q8_ = nullptr;     // [768/32 * 36 * kPromptChunk] pre-quantized latent
    uint8_t* d0_lat_tc_ = nullptr;     // [768/32 * 36 * kPromptChunk] TC-packed latent
    uint8_t* d0_moe_hq8_ = nullptr;    // [kNemoPromptRows * (4096/32) * 36] grouped hidden Q8_1
    TcMoeMeta* d0_tc_meta_ = nullptr;
    TcMoeMeta* h0_tc_meta_ = nullptr;
    float* d0_mid_tmp_ = nullptr;      // [8 * kExpertHidden]
    float* d0_out_tmp_ = nullptr;      // [8 * kExpertLatent]
    float* d0_scatter_src_ = nullptr;  // [kPromptChunk * kTopK * kExpertLatent]
    int* d0_scatter_idx_ = nullptr;    // [kPromptChunk * kTopK]

    // Preallocated CPU scratch for zero-alloc n==1 MoE decode
    struct CpuBatch {
        const uint8_t* weights;
        int rows;
        int tokens[4];
        int first;
    };
    std::vector<uint8_t> cpu_inputs_, cpu_hidden_;
    std::vector<CpuBatch> cpu_batches_;
    void cpu_experts(const ExpertLayer& el, int n, int dst_offset, const std::function<void()>& launch = {});

    // Pinned host buffers for fast D2H/H2D MoE dispatch
    int* h_ids_ = nullptr;             // [kPromptChunk * kTopK]
    float* h_latent_ = nullptr;        // [kPromptChunk * kExpertLatent]
    float* mapped_scatter_ = nullptr; // main GPU view of the pinned results for decode
    float* h_scatter_src_ = nullptr;   // [kPromptChunk * kTopK * kExpertLatent]
    uint16_t* h_scatter_f16_ = nullptr; // [kPromptChunk * kTopK * kExpertLatent] FP16 pinned prefill scatter
    int* h_scatter_idx_ = nullptr;     // [kPromptChunk * kTopK]

    struct Group {
        int expert = 0;
        std::vector<int> toks;
        std::vector<int> slots;
    };

    struct StagedRows {
        int rows = 0;
        int tiles = 0;
    };
    StagedRows start_staged_experts(const ExpertLayer& el, int n, std::vector<Group>& groups);
    void finish_staged_experts(const ExpertLayer& el, StagedRows staged);

    // A bounded GPU-only prompt staging area for cold IQ3_XXS experts.
    // Its stream DMAs cold weights and runs fused INT8 TC up+down directly into w_->partial.
    struct ColdStage {
        static constexpr int max_experts = 96;
        static constexpr int max_rows = 4096;
        static constexpr int max_tiles = max_rows / 32 + max_experts;
        lamina::core::Stream stream, compute;
        lamina::core::Event done;
        lamina::core::DeviceBuffer device;
        lamina::core::HostAlloc host;
        int cap_experts = 0;
        bool attempted = false;
        bool init(size_t blob_bytes, bool direct, int cap);
    } cold_;
    // Peer-GPU (RTX 5060 Ti) cold-expert staging area: absorbs cold IQ3_XXS experts
    // in parallel with GPU 1 compute (and overflows >64 cold experts to GPU 1's cold_).
    struct PeerColdStage {
        static constexpr int max_experts = 64;
        static constexpr int max_rows = 4096;
        static constexpr int max_tiles = max_rows / 32 + max_experts;
        int dev = -1;
        int cap_experts = 0;
        size_t blob_capacity_bytes = 0;
        cudaStream_t stream = nullptr;
        lamina::core::Event dma_done;
        lamina::core::Event compute_done;
        lamina::core::Event half_done;
        uint8_t* dev_blobs = nullptr;
        uint8_t* dev_meta = nullptr;
        uint8_t* host_meta = nullptr;
        uint8_t* host_stage = nullptr;
        bool in_use = false;
        bool attempted = false;
        bool init(int peer_dev, size_t blob_bytes, bool direct);
        void release();
        ~PeerColdStage() { release(); }
    } peer_cold_;
    PeerBuffers peer_;
    // Dynamic LRU cache on peer GPU for hot blk.40 MTP experts (MXFP4)
    struct MtpPeerCache {
        int dev = -1;
        int cap = 0;
        int owned_cap = 0;
        size_t expert_bytes = 0;
        uint8_t* dev_buf = nullptr;
        uint8_t* extra_buf = nullptr;   // non-owning borrow from peer_cold_.dev_blobs
        int slot_of[kExperts];
        std::vector<int> exp_of;
        std::vector<uint64_t> last_used;
        uint64_t tick = 0;
        bool attempted = false;
        bool reuse_logged = false;
        uint8_t* slot_ptr(int slot) const {
            return slot < owned_cap ? dev_buf + size_t(slot) * expert_bytes
                                    : extra_buf + size_t(slot - owned_cap) * expert_bytes;
        }
        bool init(int peer_dev, size_t exp_bytes, bool peer_cold_attempted = false);
        void release();
        ~MtpPeerCache() { release(); }
    } mtp_cache_;
    std::unique_ptr<CpuPool> pool_;

    void qmat_linear(const QMat& mat, const float* x, float* out, int n, uint8_t* q8_1, cudaStream_t st);
    void qmat_linear_preq(const QMat& mat, const float* x, const uint8_t* q8_1, float* out, int n, cudaStream_t st);
    void embed_tokens(const int* d_toks, float* d_out, int n, cudaStream_t st);
    struct BlockGraph {
        lamina::core::GraphExec exec;
        int bucket = -1;
    };
    BlockGraph graphs_[kMaxVerify][kNBlocks];
    void return_mtp_cache_borrow();
    void sync_mtp_cache_borrow(const ExpertLayer& el);
    void run_moe_layer(int moe_idx, int n);
    void run_mixer(const Block& b, int bucket, int n, bool save_snapshots,
                   bool skip_mixer_read = false, const Block* next_blk = nullptr, bool fuse_readout = false);
    void run_mtp_moe(const Block& b);
    void run_block(int bi, int bucket, int n, bool save_snapshots);

    struct LayerPrefillBufs {
        int cap_tok = 0;
        bool capped = false;
        float* h_streams = nullptr;     // [cap_tok * 3 * kWidth] pinned FP32
        float* h_latent = nullptr;      // [cap_tok * kExpertLatent] pinned FP32
        int32_t* h_ids = nullptr;       // [cap_tok * kTopK] pinned
        float* h_routing = nullptr;     // [cap_tok * kTopK] pinned
        float* h_mix_peer = nullptr;    // [cap_tok * kExpertLatent] pinned
        float* h_mix_cpu = nullptr;     // [cap_tok * kExpertLatent] host
        uint8_t* d0_lat_tc = nullptr;   // [cap_tok * (768/32) * 36]
        float* d0_routing = nullptr;    // [cap_tok * kTopK]
        float* d0_mix = nullptr;        // [cap_tok * kExpertLatent]
        float* d0_str_in = nullptr;     // [kPromptChunk * 3 * kWidth] full-duplex H2D staging
        float* d0_str_out = nullptr;    // [kPromptChunk * 3 * kWidth] full-duplex D2H staging
        lamina::core::Stream h2d_st, d2h_st;
        lamina::core::Event e_in_ready, e_in_free, e_out_ready, e_out_free;
        lamina::core::Event e_lat_ready, e_lat_free;
        int32_t* h0_slots[2] = {};      // [4096] each pinned
        int32_t* d0_slots[2] = {};      // [4096] each
        TcMoeMeta* h0_meta[2] = {};
        TcMoeMeta* d0_meta[2] = {};
        lamina::core::Event e0_meta[2], e0_dma[2], e0_done[2];
        int peer_dev = -1;
        uint8_t* d1_lat_tc = nullptr;   // [cap_tok * (768/32) * 36]
        uint8_t* d1_lat_fp4 = nullptr;  // [cap_tok * (768/32) * 34] FP4x2 SOA on sm_120a peer
        float* d1_routing = nullptr;    // [cap_tok * kTopK]
        float* d1_mix = nullptr;        // [cap_tok * kExpertLatent]
        uint16_t* d1_mix_f16 = nullptr; // [cap_tok * kExpertLatent] FP16 D2H staging for d1_mix
        int32_t* h1_slots[2] = {};      // [6144] each pinned
        int32_t* d1_slots[2] = {};      // [6144] each
        TcMoeMeta* h1_meta[2] = {};
        TcMoeMeta* d1_meta[2] = {};
        cudaEvent_t e1_meta[2] = {};
        cudaEvent_t e1_dma[2] = {};
        cudaEvent_t e1_done[2] = {};
        bool ensure(int gpu0, int gpu1, int want_tok, size_t gpu0_reserve, size_t gpu1_reserve);
        void release(int gpu0);
    } layer_bufs_;
};

}   // namespace lamina::nemochonk
