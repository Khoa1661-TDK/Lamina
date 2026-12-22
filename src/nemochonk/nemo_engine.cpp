// src/nemochonk/nemo_engine.cpp - Forward pass, 3-way concurrent MoE (GPU0 + Peer GPU1 + CPU AVX2),
// and 3-token MTP speculative decoding for NemoChonk Nano in Lamina.
#include "nemo_engine.hpp"
#include "lamina/core/graph_capture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/iq_avx2.hpp"
#include "lamina/kernels/cpu/iq_avx512.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/memory.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lamina::nemochonk {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk engine (") + what + "): " + cudaGetErrorString(e));
}

inline float cpu_clamped_relu2(float v) {
    if (v <= 0.f) return 0.f;
    const float a = 16.f * std::tanh(v / 16.f);
    return a * a;
}

void cpu_quant_row(int act_type, const float* x, int n, uint8_t* dst) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = lamina::kernels::cpu::cpu_avx2_ok();
    if (has_avx2 && act_type == lamina::GgmlType::Q8_K) {
        lamina::kernels::cpu::q8k_quant_avx2(x, dst, n);
        return;
    }
#endif
    const auto* tr = ggml_get_type_traits_cpu((ggml_type) act_type);
    tr->from_float(x, dst, n);
}

bool fast_cpu_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("LAMINA_NEMO_FAST_CPU");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

bool fine_stripes_enabled() {
    const char* v = std::getenv("LAMINA_NEMO_FINE_STRIPES");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

void cpu_dot_rows(int w_type, const uint8_t* w, size_t row_bytes, int n_in,
                  const void* const* acts, int nt, float* const* outs, int r0, int r1,
                  bool fast_cpu = false, bool prefill_avx2 = false) {
    static const bool has_avx512 = lamina::kernels::cpu::cpu_avx512_ok();
    static const bool has_avx2 = lamina::kernels::cpu::cpu_avx2_ok();
#if defined(__x86_64__) || defined(_M_X64)
    if (has_avx2 && !has_avx512 && w_type == GgmlType::MXFP4 &&
        (n_in == 768 || n_in == 4096) && nt >= 1 && nt <= 4) {
        if (fast_cpu) {
            lamina::kernels::cpu::mxfp4_rows_avx2_fast(w, row_bytes, n_in, acts, nt, outs, r0, r1);
        } else if (prefill_avx2) {
            lamina::kernels::cpu::mxfp4_rows_avx2_prefill(w, row_bytes, n_in, acts, nt, outs, r0, r1);
        } else {
            lamina::kernels::cpu::mxfp4_rows_avx2(w, row_bytes, n_in, acts, nt, outs, r0, r1);
        }
        return;
    }
#endif
    if (has_avx512 && lamina::kernels::cpu::iq512_supported(w_type)) {
        lamina::kernels::cpu::iq512_rows(w_type, w, row_bytes, n_in, acts, nt, outs, r0, r1);
        return;
    }
    if (has_avx2 && lamina::kernels::cpu::iq256_supported(w_type)) {
        lamina::kernels::cpu::iq256_rows(w_type, w, row_bytes, n_in, acts, nt, outs, r0, r1);
        return;
    }
    const auto* tr = ggml_get_type_traits_cpu((ggml_type) w_type);
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            float v = 0.f;
            tr->vec_dot(n_in, &v, 0, w + size_t(r) * row_bytes, 0, acts[t], 0, 1);
            outs[t][r] = v;
        }
    }
}

// Weight unpacking pays off for large token batches only. Smaller
// verify and decode products retain the existing vector kernels.
constexpr int mma_min_rows = 48;

bool packed_iq(const QMat& mat) {
    return mat.type == GgmlType::IQ3_XXS || mat.type == GgmlType::IQ2_S || mat.type == GgmlType::IQ3_S;
}

}   // namespace

// ---- CpuPool ----

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

CpuPool::CpuPool(int threads) : n_threads_(std::max(1, threads)) {
    workers_.reserve(n_threads_ - 1);
    for (int tid = 1; tid < n_threads_; ++tid) {
        workers_.emplace_back([this, tid] {
            int my_epoch = 0;
            for (;;) {
                int ep = epoch_.load(std::memory_order_acquire);
                if (ep == my_epoch) {
                    for (int s = 0; s < 60000; ++s) {
                        cpu_relax();
                        ep = epoch_.load(std::memory_order_acquire);
                        if (ep != my_epoch || stop_.load(std::memory_order_relaxed)) break;
                    }
                }
                if (ep == my_epoch && !stop_.load(std::memory_order_relaxed)) {
                    sleepers_.fetch_add(1, std::memory_order_seq_cst);
                    if (epoch_.load(std::memory_order_seq_cst) == my_epoch &&
                        !stop_.load(std::memory_order_relaxed)) {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_start_.wait(lk, [&] {
                            return stop_.load(std::memory_order_relaxed) ||
                                   epoch_.load(std::memory_order_acquire) != my_epoch;
                        });
                    }
                    sleepers_.fetch_sub(1, std::memory_order_relaxed);
                    ep = epoch_.load(std::memory_order_acquire);
                }
                if (stop_.load(std::memory_order_relaxed)) return;
                my_epoch = ep;
                drain(tid);
            }
        });
    }
}

// Claiming a positive ticket acquires the current callback. A worker
// delayed across a phase boundary either claims new work or returns without
// touching the callback. Publish the completed batch only after its last use.
void CpuPool::drain(int tid) {
    int finished = 0;
    for (;;) {
        const int ticket = unclaimed_.fetch_sub(1, std::memory_order_acquire);
        if (ticket <= 0) break;
        fn_(n_tasks_ - ticket, tid);
        ++finished;
    }
    if (finished) done_count_.fetch_add(finished, std::memory_order_release);
}

CpuPool::~CpuPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
    }
    cv_start_.notify_all();
    for (auto& w : workers_)
        if (w.joinable()) w.join();
}

void CpuPool::parallel_for(int n_tasks, const std::function<void(int task_id, int tid)>& fn,
                           const std::function<void()>& launch) {
    if (n_tasks <= 0) {
        if (launch) launch();
        return;
    }
    if (n_threads_ == 1 || n_tasks == 1) {
        if (launch) launch();
        for (int i = 0; i < n_tasks; ++i) fn(i, 0);
        return;
    }
    fn_ = fn;
    n_tasks_ = n_tasks;
    done_count_.store(0, std::memory_order_relaxed);
    unclaimed_.store(n_tasks, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_start_.notify_all();
    }
    // Keep CUDA submission on the calling thread. All callbacks must finish
    // before callback captures and the caller's expert batches can expire.
    if (launch) {
        try {
            launch();
        } catch (...) {
            drain(0);
            while (done_count_.load(std::memory_order_acquire) < n_tasks) cpu_relax();
            throw;
        }
    }
    drain(0);
    // Wait for work, including every callback in flight, without waiting for
    // preempted workers that never acquired a ticket.
    while (done_count_.load(std::memory_order_acquire) < n_tasks) cpu_relax();
}

// ---- PeerBuffers ----

void PeerBuffers::init(int device) {
    dev = device;
    if (dev < 0) return;
    ck(cudaSetDevice(dev), "peer set dev");
    if (!done.create(cudaEventDisableTiming)) ck(done.refusal(), "peer event");
    int least_prio = 0, high_prio = 0;
    ck(cudaDeviceGetStreamPriorityRange(&least_prio, &high_prio), "peer prio");
    ck(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, high_prio), "peer stream");
    ck(cudaMalloc(&d1_latent, size_t(kPromptChunk) * kExpertLatent * sizeof(float)), "d1_latent");
    ck(cudaMalloc(&d1_x_gather, size_t(8) * kExpertLatent * sizeof(float)), "d1_x_gather");
    ck(cudaMalloc(&d1_gather_idx, size_t(8) * sizeof(int)), "d1_gather_idx");
    ck(cudaMalloc(&d1_q8_1, size_t(kExpertHidden / 32) * 36 * 8), "d1_q8_1");
    ck(cudaMalloc(&d1_lat_q8, size_t(kExpertLatent / 32) * 36 * kPromptChunk), "d1_lat_q8");
    ck(cudaMalloc(&d1_lat_tc, size_t(kExpertLatent / 32) * 36 * kPromptChunk), "d1_lat_tc");
    ck(cudaMalloc(&d1_moe_hq8, size_t(lamina::kernels::kNemoPromptRows) * (kExpertHidden / 32) * 36), "d1_moe_hq8");
    ck(cudaMalloc(&d1_tc_hid, size_t(tc_max_hid_rows) * (kExpertHidden / 32) * 36), "d1_tc_hid");
    ck(cudaMalloc(&d1_tc_meta, sizeof(TcMoeMeta)), "d1_tc_meta");
    ck(cudaHostAlloc(&h1_tc_meta, sizeof(TcMoeMeta), cudaHostAllocPortable), "h1_tc_meta");
    ck(cudaMalloc(&d1_mid, size_t(lamina::kernels::kNemoPromptRows) * kExpertHidden * sizeof(float)), "d1_mid");
    ck(cudaMalloc(&d1_out, size_t(kPromptChunk) * kTopK * kExpertLatent * sizeof(float)), "d1_out");
    ck(cudaMalloc(&d1_out_f16, size_t(kPromptChunk) * kTopK * kExpertLatent * sizeof(uint16_t)), "d1_out_f16");
}

void PeerBuffers::release() {
    if (dev < 0) return;
    cudaSetDevice(dev);
    if (stream) cudaStreamSynchronize(stream);
    if (d1_latent) cudaFree(d1_latent);
    if (d1_x_gather) cudaFree(d1_x_gather);
    if (d1_gather_idx) cudaFree(d1_gather_idx);
    if (d1_q8_1) cudaFree(d1_q8_1);
    if (d1_lat_q8) cudaFree(d1_lat_q8);
    if (d1_lat_tc) cudaFree(d1_lat_tc);
    if (d1_moe_hq8) cudaFree(d1_moe_hq8);
    if (d1_tc_hid) cudaFree(d1_tc_hid);
    if (d1_tc_meta) cudaFree(d1_tc_meta);
    if (h1_tc_meta) cudaFreeHost(h1_tc_meta);
    if (d1_mid) cudaFree(d1_mid);
    if (d1_out) cudaFree(d1_out);
    if (d1_out_f16) cudaFree(d1_out_f16);
    done.reset();
    if (stream) cudaStreamDestroy(stream);
    d1_latent = d1_x_gather = d1_mid = d1_out = nullptr;
    d1_out_f16 = nullptr;
    d1_gather_idx = nullptr;
    d1_q8_1 = d1_lat_q8 = d1_lat_tc = d1_moe_hq8 = d1_tc_hid = nullptr;
    d1_tc_meta = h1_tc_meta = nullptr;
    stream = nullptr;
    dev = -1;
}

// ---- NemoEngine ----

void NemoEngine::init(std::unique_ptr<NemoModel> model, int ctx, bool fp8, bool mtp, int n_drafts, int cpu_threads) {
    m = std::move(model);
    max_ctx = std::max(64, std::min(ctx, m->hp.context_length));
    fp8_kv = fp8;
    use_mtp = mtp && m->mtp.present && n_drafts > 0;
    drafts = use_mtp ? std::max(1, std::min(n_drafts, kMaxVerify - 1)) : 0;

    ck(cudaSetDevice(m->gpu0), "engine set gpu0");
    int least_prio = 0, high_prio = 0;
    ck(cudaDeviceGetStreamPriorityRange(&least_prio, &high_prio), "engine prio");
    ck(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, high_prio), "engine stream");
    ck(cudaStreamCreateWithFlags(&scatter_stream_, cudaStreamNonBlocking), "scatter stream");
    ck(cudaEventCreateWithFlags(&route_ready_, cudaEventDisableTiming), "route event");
    ck(cudaEventCreateWithFlags(&lat_tc_ready_, cudaEventDisableTiming), "lat tc event");
    ck(cudaEventCreateWithFlags(&scatter_done_, cudaEventDisableTiming), "scatter done event");
    ck(cudaMalloc(&w_, sizeof(Work)), "Work");
    ck(cudaMalloc(&state_, sizeof(Recurrent)), "Recurrent");
    ck(cudaMalloc(&snapshots_, size_t(kMaxVerify - 1) * sizeof(Recurrent)), "snapshots");

    const size_t kv_row_bytes = fp8_kv ? kFp8RowBytes : (2 * 256 + 128) * 2;
    for (int i = 0; i < kKvLayers; ++i)
        ck(cudaMalloc(&kv_[i], size_t(max_ctx) * kv_row_bytes), "kv");
    if (use_mtp)
        ck(cudaMalloc(&mtp_kv_, size_t(max_ctx) * kv_row_bytes), "mtp_kv");

    ck(cudaMalloc(&attn_scratch_, attention_scratch_bytes(max_ctx)), "attn_scratch");
    ck(cudaMalloc(&d_emb_buf_, size_t(kPromptChunk) * kWidth * sizeof(float)), "d_emb_buf");
    ck(cudaMalloc(&d_logits_, size_t(kMaxVerify) * m->hp.n_vocab * sizeof(float)), "d_logits");
    // The first intermediate checkpoint can precede the first LM head.
    ck(cudaMemset(d_logits_, 0, size_t(kVocab) * sizeof(float)), "init checkpoint logits");
    ck(cudaMalloc(&d_last_h_, size_t(kPromptChunk) * kWidth * sizeof(float)), "d_last_h");
    ck(cudaMalloc(&d_mtp_h_, size_t(kWidth) * sizeof(float)), "d_mtp_h");
    ck(cudaMalloc(&d_mtp_h_tmp_, size_t(kWidth) * sizeof(float)), "d_mtp_h_tmp");
    ck(cudaMalloc(&d_tokens_, size_t(kPromptChunk) * sizeof(int)), "d_tokens");
    ck(cudaMalloc(&d_pick_, size_t(kMaxVerify) * sizeof(int)), "d_pick");
    ck(cudaMalloc(&d_margin_, sizeof(float)), "d_margin");
    ck(cudaMalloc(&d_hist_, size_t(kMaxVerify) * 256 * sizeof(int)), "d_hist");

    const size_t ss_bytes = lamina::kernels::sample_tokens_scratch_bytes(kMaxVerify, m->hp.n_vocab);
    if (ss_bytes > 0) ck(cudaMalloc(&sampler_scratch_, ss_bytes), "sampler_scratch");
    const size_t am_bytes = lamina::kernels::argmax_rows_scratch_bytes(kMaxVerify);
    if (am_bytes > 0) {
        ck(cudaMalloc(&argmax_scratch_, am_bytes), "argmax_scratch");
        ck(cudaMemset(argmax_scratch_, 0, am_bytes), "argmax_scratch zero");
    }

    ck(cudaMalloc(&d0_x_gather_, size_t(8) * kExpertLatent * sizeof(float)), "d0_x_gather");
    ck(cudaMalloc(&d0_gather_idx_, size_t(8) * sizeof(int)), "d0_gather_idx");
    ck(cudaMalloc(&d0_lat_q8_, size_t(kExpertLatent / 32) * 36 * kPromptChunk), "d0_lat_q8");
    ck(cudaMalloc(&d0_lat_tc_, size_t(kExpertLatent / 32) * 36 * kPromptChunk), "d0_lat_tc");
    ck(cudaMalloc(&d0_moe_hq8_, size_t(lamina::kernels::kNemoPromptRows) * (kExpertHidden / 32) * 36), "d0_moe_hq8");
    ck(cudaMalloc(&d0_tc_meta_, sizeof(TcMoeMeta)), "d0_tc_meta");
    ck(cudaHostAlloc(&h0_tc_meta_, sizeof(TcMoeMeta), cudaHostAllocPortable), "h0_tc_meta");
    ck(cudaMalloc(&d0_mid_tmp_, size_t(8) * kExpertHidden * sizeof(float)), "d0_mid_tmp");
    ck(cudaMalloc(&d0_out_tmp_, size_t(8) * kExpertLatent * sizeof(float)), "d0_out_tmp");
    ck(cudaMalloc(&d0_scatter_src_, size_t(kPromptChunk) * kTopK * kExpertLatent * sizeof(float)), "d0_scatter_src");
    ck(cudaMalloc(&d0_scatter_idx_, size_t(kPromptChunk) * kTopK * sizeof(int)), "d0_scatter_idx");

    ck(cudaHostAlloc(&h_ids_, size_t(kPromptChunk) * kTopK * sizeof(int), cudaHostAllocPortable), "h_ids");
    ck(cudaHostAlloc(&h_latent_, size_t(kPromptChunk) * kExpertLatent * sizeof(float), cudaHostAllocPortable), "h_latent");
    ck(cudaHostAlloc(&h_scatter_src_, size_t(kPromptChunk) * kTopK * kExpertLatent * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "h_scatter_src");
    ck(cudaHostAlloc(&h_scatter_f16_, size_t(kPromptChunk) * kTopK * kExpertLatent * sizeof(uint16_t), cudaHostAllocPortable), "h_scatter_f16");
    if (cudaHostGetDevicePointer(&mapped_scatter_, h_scatter_src_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        mapped_scatter_ = nullptr;
    }
    ck(cudaHostAlloc(&h_scatter_idx_, size_t(kPromptChunk) * kTopK * sizeof(int), cudaHostAllocPortable), "h_scatter_idx");

    if (m->gpu1 >= 0 && m->n_gpu1_experts > 0) {
        peer_.init(m->gpu1);
        ck(cudaSetDevice(m->gpu0), "restore gpu0");
    }
    if (const char* pf = std::getenv("LAMINA_NEMO_PEER_FP4"); pf && std::strcmp(pf, "1") == 0) {
        const bool mxfp4_model = (m->moe[0].up_type == GgmlType::MXFP4 && m->moe[0].down_type == GgmlType::MXFP4);
        if (peer_.dev >= 0 && m->gpu_experts_soa && mxfp4_model) {
            ck(cudaSetDevice(peer_.dev), "peer fp4 probe set dev");
            peer_fp4_ = lamina::kernels::nemo_mxfp4_fp4_available();
            ck(cudaSetDevice(m->gpu0), "peer fp4 probe restore dev");
            std::fprintf(stderr, "lamina nemochonk: peer GPU %d MXFP4 FP4 tensor cores: %s\n",
                         peer_.dev,
                         peer_fp4_ ? "enabled (LAMINA_NEMO_PEER_FP4=1)"
                                   : "unavailable (no sm_120a FP4 kernel image), falling back to SOA DP4A");
        } else {
            std::fprintf(stderr,
                         "lamina nemochonk: LAMINA_NEMO_PEER_FP4=1 ignored (peer=%d soa=%d mxfp4=%d), "
                         "using fallback\n",
                         peer_.dev, int(m->gpu_experts_soa), int(mxfp4_model));
        }
    }

    const int threads = cpu_threads > 0 ? cpu_threads : std::max(1, int(std::thread::hardware_concurrency() / 2));
    cpu_batches_.reserve(kTopK * kPromptChunk);
    cpu_inputs_.reserve(kPromptChunk * 1024);
    cpu_hidden_.reserve(kTopK * kMaxVerify * 4608);
    pool_ = std::make_unique<CpuPool>(threads);
    if (const char* dp = std::getenv("LAMINA_DUMP_PROFILE"); dp && *dp) {
        dump_profile_path_ = dp;
        expert_counts_.assign(size_t(kMoeLayers) * kExperts, 0);
    }
    if (const char* g = std::getenv("LAMINA_MTP_GATE"); g && *g) {
        mtp_gate_ = std::strtof(g, nullptr);
    }
    reset();
}

NemoEngine::~NemoEngine() {
    if (!m) return;
    if (!dump_profile_path_.empty() && expert_counts_.size() == size_t(kMoeLayers) * kExperts) {
        std::vector<std::pair<uint64_t, uint32_t>> ranked;
        ranked.reserve(expert_counts_.size());
        for (int l = 0; l < kMoeLayers; ++l)
            for (int e = 0; e < kExperts; ++e)
                ranked.emplace_back(expert_counts_[size_t(l) * kExperts + e], (uint32_t(l) << 16) | uint32_t(e));
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        if (FILE* f = std::fopen(dump_profile_path_.c_str(), "wb")) {
            const uint32_t n_ranked = uint32_t(ranked.size());
            const uint32_t hdr[5] = {1u, uint32_t(kMoeLayers), uint32_t(kExperts), n_ranked, n_ranked};
            std::fwrite(hdr, 4, 5, f);
            for (const auto& [cnt, le] : ranked) {
                const uint16_t pair[2] = {uint16_t(le >> 16), uint16_t(le & 0xFFFFu)};
                std::fwrite(pair, 2, 2, f);
            }
            std::fclose(f);
            std::fprintf(stderr, "lamina nemochonk: wrote %u expert ranks to %s\n",
                         n_ranked, dump_profile_path_.c_str());
        }
    }
    cudaSetDevice(m->gpu0);
    if (stream_) cudaStreamSynchronize(stream_);
    if (scatter_stream_) cudaStreamSynchronize(scatter_stream_);
    if (cold_.stream) cudaStreamSynchronize(cold_.stream);
    if (cold_.compute) cudaStreamSynchronize(cold_.compute);
    for (auto& row : graphs_)
        for (auto& g : row) g.exec.reset();
    mtp_cache_.release();
    layer_bufs_.release(m->gpu0);
    peer_cold_.release();
    peer_.release();
    cudaSetDevice(m->gpu0);
    if (route_ready_) cudaEventDestroy(route_ready_);
    if (lat_tc_ready_) cudaEventDestroy(lat_tc_ready_);
    if (scatter_done_) cudaEventDestroy(scatter_done_);
    cudaFree(w_);
    cudaFree(state_);
    cudaFree(snapshots_);
    for (int i = 0; i < kKvLayers; ++i) cudaFree(kv_[i]);
    if (mtp_kv_) cudaFree(mtp_kv_);
    cudaFree(attn_scratch_);
    cudaFree(d_emb_buf_);
    cudaFree(d_logits_);
    cudaFree(d_last_h_);
    cudaFree(d_mtp_h_);
    cudaFree(d_mtp_h_tmp_);
    cudaFree(d_tokens_);
    cudaFree(d_pick_);
    if (d_margin_) cudaFree(d_margin_);
    cudaFree(d_hist_);
    if (sampler_scratch_) cudaFree(sampler_scratch_);
    if (argmax_scratch_) cudaFree(argmax_scratch_);
    cudaFree(d0_x_gather_);
    cudaFree(d0_gather_idx_);
    cudaFree(d0_lat_q8_);
    cudaFree(d0_lat_tc_);
    cudaFree(d0_moe_hq8_);
    if (d0_tc_meta_) cudaFree(d0_tc_meta_);
    if (h0_tc_meta_) cudaFreeHost(h0_tc_meta_);
    cudaFree(d0_mid_tmp_);
    cudaFree(d0_out_tmp_);
    cudaFree(d0_scatter_src_);
    cudaFree(d0_scatter_idx_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_latent_) cudaFreeHost(h_latent_);
    if (h_scatter_src_) cudaFreeHost(h_scatter_src_);
    if (h_scatter_f16_) cudaFreeHost(h_scatter_f16_);
    if (h_scatter_idx_) cudaFreeHost(h_scatter_idx_);
    if (stream_) cudaStreamDestroy(stream_);
    if (scatter_stream_) cudaStreamDestroy(scatter_stream_);
}

void NemoEngine::reset() {
    pos = 0;
    ck(cudaMemsetAsync(state_, 0, sizeof(Recurrent), stream_), "reset state");
    ck(cudaMemsetAsync(d_mtp_h_, 0, size_t(kWidth) * sizeof(float), stream_), "reset mtp_h");
    ck(cudaStreamSynchronize(stream_), "reset sync");
}

void NemoEngine::remember_prompt_hidden(int row) {
    ck(cudaMemcpyAsync(d_mtp_h_, last_hidden_dev(row), kWidth * sizeof(float),
                       cudaMemcpyDeviceToDevice, stream_), "prompt hidden");
}

void NemoEngine::qmat_linear(const QMat& mat, const float* x, float* out, int n, uint8_t* q8_1, cudaStream_t st) {
    if (mat.type == lamina::GgmlType::F32) {
        f32_gemv_rows(x, static_cast<const float*>(mat.data), out, mat.n_in, mat.n_out, n, st);
        return;
    }
    if (mat.type == lamina::GgmlType::BF16) {
        bf16_gemv_rows(x, static_cast<const uint16_t*>(mat.data), out, mat.n_in, mat.n_out, n, st);
        return;
    }
    if (mat.type == lamina::GgmlType::F16) {
        f16_gemv_rows(x, static_cast<const uint16_t*>(mat.data), out, mat.n_in, mat.n_out, n, st);
        return;
    }
    const bool use_native = lamina::kernels::native_mmvq_supported(mat.type);
    if (n == 2 && st == stream_ && (packed_iq(mat) || (mat.soa && mat.type == GgmlType::Q8_0)) &&
        (mat.n_in <= 4096 || mat.type == GgmlType::IQ3_S || (mat.type == GgmlType::Q8_0 && mat.n_in <= 12288))) {
        lamina::kernels::nemo_pack_pair(x, q8_1, mat.n_in, nullptr, false, st);
        lamina::kernels::nemo_pair_dense(mat.type, mat.data, q8_1, out, mat.n_in, mat.n_out, st, mat.soa);
        return;
    }
    int off = 0;
    // On the main stream dense projections complete before the next
    // mixture uses mid. Reuse mid for packed INT8 TC activations with zero weight scratch.
    const bool tc_ok = (packed_iq(mat) && mat.n_in % 256 == 0) ||
                       (mat.type == GgmlType::Q8_0 && mat.n_in % 32 == 0);
    if (n >= mma_min_rows && st == stream_ && mat.n_in <= 12288 && tc_ok) {
        lamina::kernels::nemo_tc_pack_act(x, w_->mid, mat.n_in, n, false, st);
        lamina::kernels::nemo_tc_dense(mat.type, mat.data, w_->mid, out, mat.n_in, mat.n_out, n, st, mat.soa);
        return;
    }
    // Expert mid scratch is idle during dense projections. Keep the leftover
    // columns on their normal path, including the one-row LM head.
    const bool packed_q80 = mat.type == GgmlType::Q8_0 && lamina::kernels::native_mmvq_multi_exact();
    if (!mat.soa && n >= 8 && st == stream_ && (packed_iq(mat) || packed_q80) && mat.n_in <= 12288) {
        off = n / 8 * 8;
        lamina::kernels::nemo_pack_prompt(x, w_->mid, mat.n_in, off, st);
        if (packed_q80)
            lamina::kernels::nemo_q80_prompt(mat.data, w_->mid, out, mat.n_in, mat.n_out, off, st);
        else
            lamina::kernels::nemo_dense_prompt(mat.type, mat.data, w_->mid, out, mat.n_in, mat.n_out, off, st);
    }
    for (; off < n; off += 8) {
        const int cur = std::min(8, n - off);
        lamina::kernels::native_quantize_q8_1(x + size_t(off) * mat.n_in, q8_1, mat.n_in, cur, st);
        if (mat.soa)
            lamina::kernels::nemo_iq_mmvq_soa(mat.type, mat.data, q8_1, out + size_t(off) * mat.n_out, mat.n_in, mat.n_out, cur, st);
        else if (use_native)
            lamina::kernels::native_mmvq(mat.type, mat.data, q8_1, out + size_t(off) * mat.n_out, mat.n_in, mat.n_out, cur, st);
        else
            lamina::kernels::iq_mmvq(mat.type, mat.data, q8_1, out + size_t(off) * mat.n_out, mat.n_in, mat.n_out, cur, st);
    }
}

void NemoEngine::qmat_linear_preq(const QMat& mat, const float* x, const uint8_t* q8_1, float* out, int n, cudaStream_t st) {
    if (mat.type == lamina::GgmlType::F32) {
        f32_gemv_rows(x, static_cast<const float*>(mat.data), out, mat.n_in, mat.n_out, n, st);
        return;
    }
    if (mat.type == lamina::GgmlType::BF16) {
        bf16_gemv_rows(x, static_cast<const uint16_t*>(mat.data), out, mat.n_in, mat.n_out, n, st);
        return;
    }
    if (mat.type == lamina::GgmlType::F16) {
        f16_gemv_rows(x, static_cast<const uint16_t*>(mat.data), out, mat.n_in, mat.n_out, n, st);
        return;
    }
    if (mat.soa)
        lamina::kernels::nemo_iq_mmvq_soa(mat.type, mat.data, q8_1, out, mat.n_in, mat.n_out, n, st);
    else if (lamina::kernels::native_mmvq_supported(mat.type))
        lamina::kernels::native_mmvq(mat.type, mat.data, q8_1, out, mat.n_in, mat.n_out, n, st);
    else
        lamina::kernels::iq_mmvq(mat.type, mat.data, q8_1, out, mat.n_in, mat.n_out, n, st);
}

void NemoEngine::embed_tokens(const int* d_toks, float* d_out, int n, cudaStream_t st) {
    const QMat& em = m->embedding;
    if (em.type == lamina::GgmlType::F32) {
        embed_f32_rows(static_cast<const float*>(em.data), d_toks, d_out, n, st);
    } else if (em.type == lamina::GgmlType::BF16) {
        embed_bf16_rows(static_cast<const uint16_t*>(em.data), d_toks, d_out, n, st);
    } else if (em.type == lamina::GgmlType::F16) {
        embed_f16_rows(static_cast<const uint16_t*>(em.data), d_toks, d_out, n, st);
    } else {
        lamina::kernels::iq_embed_rows(em.type, em.data, em.row_bytes, m->hp.n_vocab, d_toks, n, kWidth, d_out, st);
    }
}

// The AVX2 row kernels share one weight decode across up to four tokens.
// Split long runs of a popular cold expert so one worker need not finish the
// entire run while the others idle. Short batches split by aligned row ranges.
void NemoEngine::cpu_experts(const ExpertLayer& el, int n, int dst_offset, const std::function<void()>& launch) {
    if (cpu_batches_.empty()) {
        if (launch) launch();
        return;
    }
    const size_t in_bytes = ggml_row_size(ggml_type(el.up_act_cpu), kExpertLatent);
    const size_t hid_bytes = ggml_row_size(ggml_type(el.down_act_cpu), kExpertHidden);
    const auto& last = cpu_batches_.back();
    cpu_inputs_.resize(n * in_bytes);
    cpu_hidden_.resize((last.first + last.rows) * hid_bytes);
    bool ready[kPromptChunk]{};
    for (const auto& batch : cpu_batches_) {
        for (int i = 0; i < batch.rows; ++i) {
            const int tok = batch.tokens[i];
            if (ready[tok]) continue;
            cpu_quant_row(el.up_act_cpu, h_latent_ + tok * kExpertLatent, kExpertLatent,
                          cpu_inputs_.data() + tok * in_bytes);
            ready[tok] = true;
        }
    }

    bool mxfp4_fast_cpu = false;
    bool mxfp4_prefill_avx2 = false;
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx512 = lamina::kernels::cpu::cpu_avx512_ok();
    static const bool has_avx2 = lamina::kernels::cpu::cpu_avx2_ok();
    mxfp4_fast_cpu = fast_cpu_enabled() && has_avx2 && !has_avx512 &&
                     n <= 4 && el.up_type == GgmlType::MXFP4 && el.down_type == GgmlType::MXFP4;
    if (has_avx2 && !has_avx512 && n > 4 &&
        el.up_type == GgmlType::MXFP4 && el.down_type == GgmlType::MXFP4) {
        const char* v = std::getenv("LAMINA_NEMO_PREFILL_AVX2");
        mxfp4_prefill_avx2 = v != nullptr && std::strcmp(v, "1") == 0;
    }
    if (mxfp4_fast_cpu) {
        static const bool logged = [] {
            std::fprintf(stderr, "nemochonk: LAMINA_NEMO_FAST_CPU=1 active (AVX2 MXFP4 fast kernel)\n");
            return true;
        }();
        (void) logged;
    }
#endif
    // Each stripe owns whole Q8_K / Q8_0 blocks, so activation quantization can
    // finish on the worker that produced the values, before a single barrier.
    const int jobs = int(cpu_batches_.size());
    int stripes = 1;
    // A decode miss is on the critical path. Give each worker multiple
    // stripes to balance the tail, but keep large prefill jobs independent.
    const int mult = mxfp4_fast_cpu ? 16 : 8;
    const int tasks = (n <= kMaxVerify && pool_->size() > 1 ? mult : 1) * pool_->size();
    while (stripes < 16 && stripes * jobs < tasks) stripes *= 2;
    int stripes_up = stripes;
    int stripes_down = stripes;
    if (mxfp4_fast_cpu && n <= 4 && pool_->size() > 1 &&
        el.down_act_cpu == int(GgmlType::Q8_0) &&
        kExpertHidden % (32 * 32) == 0 && hid_bytes % size_t(32) == 0 &&
        kExpertLatent % 64 == 0 && fine_stripes_enabled()) {
        stripes_up = 32;
        stripes_down = 64;
        static const bool logged_fine = [] {
            std::fprintf(stderr, "nemochonk: LAMINA_NEMO_FINE_STRIPES=1 active (32 up / 64 down stripes)\n");
            return true;
        }();
        (void) logged_fine;
    }
    auto up = [&](int task, int) {
        const auto& batch = cpu_batches_[task / stripes_up];
        const int step = kExpertHidden / stripes_up;
        const int r0 = (task % stripes_up) * step;
        float mid[4][kExpertHidden];
        const void* acts[4]{};
        float* mids[4]{};
        for (int i = 0; i < batch.rows; ++i) {
            acts[i] = cpu_inputs_.data() + batch.tokens[i] * in_bytes;
            mids[i] = mid[i];
        }
        cpu_dot_rows(el.up_type, batch.weights, el.up_row, kExpertLatent, acts, batch.rows, mids, r0, r0 + step,
                     mxfp4_fast_cpu, mxfp4_prefill_avx2);
        for (int i = 0; i < batch.rows; ++i) {
            float* x = mid[i] + r0;
            for (int j = 0; j < step; ++j) x[j] = cpu_clamped_relu2(x[j]);
            cpu_quant_row(el.down_act_cpu, x, step,
                          cpu_hidden_.data() + (batch.first + i) * hid_bytes +
                              size_t(task % stripes_up) * (hid_bytes / stripes_up));
        }
    };
    auto down = [&](int task, int) {
        const auto& batch = cpu_batches_[task / stripes_down];
        const int step = kExpertLatent / stripes_down;
        const int r0 = (task % stripes_down) * step;
        const void* hqs[4]{};
        float* outs[4]{};
        for (int i = 0; i < batch.rows; ++i) {
            hqs[i] = cpu_hidden_.data() + (batch.first + i) * hid_bytes;
            outs[i] = h_scatter_src_ + (dst_offset + batch.first + i) * kExpertLatent;
        }
        cpu_dot_rows(el.down_type, batch.weights + el.down_off, el.down_row, kExpertHidden,
                     hqs, batch.rows, outs, r0, r0 + step, mxfp4_fast_cpu, mxfp4_prefill_avx2);
    };
    if (stripes_up == 1 && stripes_down == 1) {
        pool_->parallel_for(jobs, [&](int task, int tid) {
            up(task, tid);
            down(task, tid);
        }, launch);
    } else {
        pool_->parallel_for(jobs * stripes_up, up, launch);
        pool_->parallel_for(jobs * stripes_down, down);
    }
}

namespace {
// GPU-only INT8 TC staging area for cold IQ3_XXS experts.
// Transfers only raw expert blobs + tiny tile metadata over PCIe and runs
// fused up+relu2 and down+scatter directly on GPU 0 with zero CPU stall.
template <int Rows, int Tiles>
struct ColdTcWork {
    lamina::kernels::NemoTcMoETile up[Tiles];
    lamina::kernels::NemoTcMoETile down[Tiles];
    int32_t toks[Rows];
    int32_t slots[Rows];
};

bool is_iq3_pair(const ExpertLayer& el) {
    return el.up_type == GgmlType::IQ3_XXS && el.down_type == GgmlType::IQ3_XXS;
}

bool is_mxfp4_pair(const ExpertLayer& el) {
    return el.up_type == GgmlType::MXFP4 && el.down_type == GgmlType::MXFP4;
}

bool cold_supported(const ExpertLayer& el) {
    return is_iq3_pair(el) || is_mxfp4_pair(el);
}

bool mtp_reuse_enabled() {
    const char* v = std::getenv("LAMINA_NEMO_MTP_REUSE");
    return v && std::strcmp(v, "1") == 0;
}

int configured_super_chunk() {
    int want_sc = 12288;
    if (const char* sc = std::getenv("LAMINA_NEMO_SUPER_CHUNK"); sc && *sc) {
        const int v = std::atoi(sc);
        if (v >= 2048) want_sc = v;
    }
    return want_sc;
}
}  // namespace

bool NemoEngine::ColdStage::init(size_t blob_bytes, bool direct, int cap) {
    if (attempted) return device.get() != nullptr;
    attempted = true;
    using Stage = ColdTcWork<max_rows, max_tiles>;
    constexpr size_t hid_bytes = size_t(max_rows) * (kExpertHidden / 32) * 36;
    constexpr size_t meta_aligned = (sizeof(Stage) + 255) & ~size_t(255);
    constexpr size_t blobs_off = meta_aligned + ((hid_bytes + 255) & ~size_t(255));
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "cold stage memory");
    while (cap >= 32 && free < blobs_off + size_t(cap) * blob_bytes + (288ull << 20)) cap -= 16;
    if (cap < 32) return false;
    const size_t dev_bytes = blobs_off + size_t(cap) * blob_bytes;
    const size_t host_bytes = direct ? meta_aligned : (meta_aligned + size_t(cap) * blob_bytes);
    if (!stream.create(cudaStreamNonBlocking) || !done.create(cudaEventDisableTiming) ||
        !device.alloc(dev_bytes) || !host.alloc(host_bytes, cudaHostAllocDefault)) {
        device.reset();
        done.reset();
        stream.reset();
        return false;
    }
    cap_experts = cap;
    std::fprintf(stderr, "lamina nemochonk: main GPU cold stage enabled (%d experts, %.1f MiB)\n",
                 cap, double(size_t(cap) * blob_bytes) / (1024.0 * 1024.0));
    return true;
}

NemoEngine::StagedRows NemoEngine::start_staged_experts(const ExpertLayer& el, int n, std::vector<Group>& gcpu) {
    using Stage = ColdTcWork<ColdStage::max_rows, ColdStage::max_tiles>;
    constexpr size_t hid_bytes = size_t(ColdStage::max_rows) * (kExpertHidden / 32) * 36;
    constexpr size_t meta_aligned = (sizeof(Stage) + 255) & ~size_t(255);
    constexpr size_t blobs_off = meta_aligned + ((hid_bytes + 255) & ~size_t(255));
    int cold_rows = 0, tiles = 0;
    if (n < 64 || gcpu.empty() || !cold_supported(el)) return {};
    std::sort(gcpu.begin(), gcpu.end(), [](const Group& a, const Group& b) {
        return a.slots.size() > b.slots.size();
    });
    // With a second GPU, leave enough work for its independent PCIe link.
    const bool split = is_mxfp4_pair(el) && peer_.dev >= 0 && m->gpu_experts_soa;
    const int min_rows = split ? 10 : 8;
    const int cap = split ? 32 : ColdStage::max_experts;
    if (int(gcpu.front().slots.size()) < min_rows ||
        !cold_.init(el.blob_bytes, m->pinned_experts.get() != nullptr, cap)) return {};

    auto* host = cold_.host.as<Stage>();
    auto* dev = cold_.device.as<Stage>();
    auto* dev_base = static_cast<uint8_t*>(cold_.device.get());
    auto* dev_hid = dev_base + meta_aligned;
    auto* dw = dev_base + blobs_off;
    auto* hw = static_cast<uint8_t*>(cold_.host.get()) + meta_aligned;

    int count = 0;
    int tile_end[ColdStage::max_experts];
    for (const Group& group : gcpu) {
        const int rows = int(group.slots.size());
        if (rows < min_rows || count == cold_.cap_experts || cold_rows + rows > ColdStage::max_rows) break;
        const auto* w = dw + size_t(count) * el.blob_bytes;
        for (int i = 0; i < rows; i += 32) {
            const int cnt = std::min(rows - i, 32);
            host->up[tiles] = {w, cold_rows + i, cnt};
            host->down[tiles++] = {w + el.down_off, cold_rows + i, cnt};
        }
        for (int i = 0; i < rows; ++i) {
            const int s = group.slots[i];
            host->toks[cold_rows + i] = s / kTopK;
            host->slots[cold_rows + i] = s;
        }
        cold_rows += rows;
        tile_end[count++] = tiles;
    }
    if (!count) return {};
    const auto st = cold_.stream.get();
    ck(cudaMemcpyAsync(dev->up, host->up, size_t(tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                       cudaMemcpyHostToDevice, st), "cold up tiles");
    ck(cudaMemcpyAsync(dev->down, host->down, size_t(tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                       cudaMemcpyHostToDevice, st), "cold dn tiles");
    ck(cudaMemcpyAsync(dev->toks, host->toks, size_t(cold_rows) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, st), "cold toks");
    ck(cudaMemcpyAsync(dev->slots, host->slots, size_t(cold_rows) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, st), "cold slots");
    // Each group owns disjoint weight slots, hidden rows and output rows.
    // Overlap DMA for the next eight blobs with repack and TC on the previous
    // eight. A single stream remains sufficient for short or pageable batches.
    const bool direct = m->pinned_experts.get() != nullptr;
    const bool pipeline = direct && is_mxfp4_pair(el) && count >= 12 &&
                          (cold_.compute || cold_.compute.create(cudaStreamNonBlocking));
    const auto compute = pipeline ? cold_.compute.get() : st;
    if (pipeline) ck(cudaStreamWaitEvent(compute, lat_tc_ready_, 0), "cold wait lat_tc");
    const int step = pipeline ? 8 : count;
    int tile = 0;
    for (int first = 0; first < count; first += step) {
        const int end = std::min(first + step, count);
        const size_t off = size_t(first) * el.blob_bytes;
        if (direct) {
            for (int i = first; i < end; ++i)
                ck(cudaMemcpyAsync(dw + size_t(i) * el.blob_bytes, el.ptr[gcpu[i].expert], el.blob_bytes,
                                   cudaMemcpyHostToDevice, st), "stage direct");
        } else {
            for (int i = first; i < end; i += 8) {
                const int batch = std::min(8, end - i);
                pool_->parallel_for(batch, [&](int j, int) {
                    std::memcpy(hw + size_t(i + j) * el.blob_bytes, el.ptr[gcpu[i + j].expert], el.blob_bytes);
                });
                const size_t pos = size_t(i) * el.blob_bytes;
                ck(cudaMemcpyAsync(dw + pos, hw + pos, size_t(batch) * el.blob_bytes, cudaMemcpyHostToDevice, st),
                   "stage experts");
            }
        }
        if (pipeline) {
            // Wait captures this recording even when done is reused below.
            ck(cudaEventRecord(cold_.done, st), "stage DMA ready");
            ck(cudaStreamWaitEvent(compute, cold_.done, 0), "stage wait DMA");
        }
        if (is_mxfp4_pair(el))
            lamina::kernels::nemo_repack_mxfp4_experts_inplace(dw + off, end - first, el.down_off, el.blob_bytes, compute);
        else
            lamina::kernels::nemo_repack_iq3_experts_inplace(dw, count, el.down_off, el.blob_bytes, compute);
        if (!pipeline) ck(cudaStreamWaitEvent(compute, lat_tc_ready_, 0), "cold wait lat_tc");
        if (is_mxfp4_pair(el)) {
            const int nt = tile_end[end - 1] - tile;
            lamina::kernels::nemo_tc_moe_up_mxfp4(dev->up + tile, nt, dev->toks, d0_lat_tc_, n,
                                                  dev_hid, cold_rows, compute, true);
            lamina::kernels::nemo_tc_moe_down_mxfp4(dev->down + tile, nt, dev->slots, dev_hid, cold_rows,
                                                    w_->partial, compute, true);
            tile += nt;
        } else {
            lamina::kernels::nemo_tc_moe_up_iq3_xxs(dev->up, tiles, dev->toks, d0_lat_tc_, n, dev_hid, cold_rows, st, true);
            lamina::kernels::nemo_tc_moe_down_iq3_xxs(dev->down, tiles, dev->slots, dev_hid, cold_rows, w_->partial, st, true);
        }
    }
    ck(cudaEventRecord(cold_.done, compute), "record cold done");
    gcpu.erase(gcpu.begin(), gcpu.begin() + count);
    return {cold_rows, tiles};
}

void NemoEngine::finish_staged_experts(const ExpertLayer& /*el*/, StagedRows /*staged*/) {
    ck(cudaStreamWaitEvent(stream_, cold_.done, 0), "wait cold stage");
}

bool NemoEngine::PeerColdStage::init(int peer_dev, size_t blob_bytes, bool direct) {
    if (attempted) return dev_blobs != nullptr;
    attempted = true;
    if (peer_dev < 0 || blob_bytes == 0) return false;
    using Stage = ColdTcWork<max_rows, max_tiles>;
    constexpr size_t meta_aligned = (sizeof(Stage) + 255) & ~size_t(255);
    int prev = 0;
    ck(cudaGetDevice(&prev), "peer cold get dev");
    ck(cudaSetDevice(peer_dev), "peer cold set dev");
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "peer cold meminfo");
    int cap = max_experts;
    const size_t min_headroom = 288ull << 20;
    while (cap >= 16 && free < meta_aligned + size_t(cap) * blob_bytes + min_headroom) cap -= 16;
    if (cap < 16) {
        ck(cudaSetDevice(prev), "peer cold restore");
        return false;
    }
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        !dma_done.create(cudaEventDisableTiming) || !compute_done.create(cudaEventDisableTiming) ||
        !half_done.create(cudaEventDisableTiming) ||
        cudaMalloc(&dev_blobs, size_t(cap) * blob_bytes) != cudaSuccess ||
        cudaMalloc(&dev_meta, meta_aligned) != cudaSuccess ||
        cudaHostAlloc(&host_meta, meta_aligned, cudaHostAllocPortable) != cudaSuccess ||
        (!direct && cudaHostAlloc(&host_stage, size_t(cap) * blob_bytes, cudaHostAllocPortable) != cudaSuccess)) {
        (void) cudaGetLastError();
        dev = peer_dev;
        release();
        ck(cudaSetDevice(prev), "peer cold restore err");
        return false;
    }
    dev = peer_dev;
    cap_experts = cap;
    blob_capacity_bytes = size_t(cap) * blob_bytes;
    std::fprintf(stderr, "lamina nemochonk: peer GPU %d cold stage enabled (%d experts, %.1f MiB)\n",
                 peer_dev, cap, double(size_t(cap) * blob_bytes) / (1024.0 * 1024.0));
    ck(cudaSetDevice(prev), "peer cold restore");
    return true;
}

void NemoEngine::PeerColdStage::release() {
    if (dev < 0) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev);
    if (dev_blobs) cudaFree(dev_blobs);
    if (dev_meta) cudaFree(dev_meta);
    if (host_meta) cudaFreeHost(host_meta);
    if (host_stage) cudaFreeHost(host_stage);
    dma_done.reset();
    compute_done.reset();
    half_done.reset();
    if (stream) cudaStreamDestroy(stream);
    dev_blobs = nullptr;
    dev_meta = nullptr;
    host_meta = nullptr;
    host_stage = nullptr;
    stream = nullptr;
    cap_experts = 0;
    blob_capacity_bytes = 0;
    in_use = false;
    dev = -1;
    cudaSetDevice(prev);
}

void NemoEngine::run_moe_layer(int moe_idx, int n) {
    const ExpertLayer& el = m->moe[moe_idx];
    const int total_slots = n * kTopK;

    ck(cudaEventSynchronize(route_ready_), "moe route ready");

    // Fused grouped fast path for decode (n == 1) and MTP verify (n = 2..4)
    if (n <= 4 && lamina::kernels::nemo_grouped_supported(el.up_type, el.down_type)) {
        const bool mxfp4_soa = is_mxfp4_pair(el) && m->gpu_experts_soa;
        const bool use_dedup = (n == 2 && (is_iq3_pair(el) || mxfp4_soa));
        lamina::kernels::NemoExpertBatch b0{}, b1{};
        lamina::kernels::NemoDedupBatch d0{}, d1{};
        int d0_exp[lamina::kernels::kNemoMaxDedup];
        int d1_exp[lamina::kernels::kNemoMaxDedup];
        int hq0_next = 0, hq1_next = 0;
        int g1_count = 0;
        int g1_slot[lamina::kernels::kNemoMaxGrouped];
        // Group CPU misses by expert so repeated hits across MTP verify rows share weight loads
        int gc_exp[lamina::kernels::kNemoMaxGrouped];
        int gc_toks[lamina::kernels::kNemoMaxGrouped][4];
        int gc_slots[lamina::kernels::kNemoMaxGrouped][4];
        int gc_cnt[lamina::kernels::kNemoMaxGrouped];
        int gc_groups = 0;
        int gc_total = 0;

        for (int s = 0; s < total_slots; ++s) {
            const int e = h_ids_[s];
            const int tok = s / kTopK;
            const Tier t = el.home[e];
            if (!expert_counts_.empty()) ++expert_counts_[size_t(moe_idx) * kExperts + e];
            ++lookups;
            if (t == Tier::Gpu0) {
                ++hits_gpu0;
                const uint8_t* blob = el.ptr[e];
                if (use_dedup) {
                    int ki = -1;
                    for (int j = 0; j < d0.count; ++j) {
                        if (d0_exp[j] == e) {
                            ki = j;
                            break;
                        }
                    }
                    if (ki >= 0) {
                        d0.tok1[ki] = tok;
                        d0.dst1[ki] = s;
                        d0.hq1[ki] = hq0_next++;
                    } else {
                        const int k = d0.count++;
                        d0_exp[k] = e;
                        d0.up[k] = blob;
                        d0.dn[k] = blob + el.down_off;
                        d0.tok0[k] = tok;
                        d0.tok1[k] = -1;
                        d0.dst0[k] = s;
                        d0.dst1[k] = -1;
                        d0.hq0[k] = hq0_next++;
                        d0.hq1[k] = -1;
                    }
                } else {
                    const int k = b0.count++;
                    b0.up[k] = blob;
                    b0.dn[k] = blob + el.down_off;
                    b0.tok[k] = tok;
                    b0.dst[k] = s;
                }
            } else if (t == Tier::Gpu1) {
                ++hits_gpu1;
                const uint8_t* blob = el.ptr[e];
                const int out_row = g1_count++;
                g1_slot[out_row] = s;
                if (use_dedup) {
                    int ki = -1;
                    for (int j = 0; j < d1.count; ++j) {
                        if (d1_exp[j] == e) {
                            ki = j;
                            break;
                        }
                    }
                    if (ki >= 0) {
                        d1.tok1[ki] = tok;
                        d1.dst1[ki] = out_row;
                        d1.hq1[ki] = hq1_next++;
                    } else {
                        const int k = d1.count++;
                        d1_exp[k] = e;
                        d1.up[k] = blob;
                        d1.dn[k] = blob + el.down_off;
                        d1.tok0[k] = tok;
                        d1.tok1[k] = -1;
                        d1.dst0[k] = out_row;
                        d1.dst1[k] = -1;
                        d1.hq0[k] = hq1_next++;
                        d1.hq1[k] = -1;
                    }
                } else {
                    const int k = b1.count++;
                    b1.up[k] = blob;
                    b1.dn[k] = blob + el.down_off;
                    b1.tok[k] = tok;
                    b1.dst[k] = out_row;
                }
            } else {
                ++hits_cpu;
                int gi = -1;
                for (int j = 0; j < gc_groups; ++j) {
                    if (gc_exp[j] == e) {
                        gi = j;
                        break;
                    }
                }
                if (gi < 0) {
                    gi = gc_groups++;
                    gc_exp[gi] = e;
                    gc_cnt[gi] = 0;
                }
                const int c = gc_cnt[gi]++;
                gc_toks[gi][c] = tok;
                gc_slots[gi][c] = s;
                ++gc_total;
            }
        }

        cpu_batches_.clear();
        int cur_off = 0;
        for (int gi = 0; gi < gc_groups; ++gi) {
            CpuBatch batch{el.ptr[gc_exp[gi]], gc_cnt[gi], {}, cur_off};
            for (int i = 0; i < batch.rows; ++i) {
                batch.tokens[i] = gc_toks[gi][i];
                h_scatter_idx_[g1_count + cur_off++] = gc_slots[gi][i];
            }
            cpu_batches_.push_back(batch);
        }
        // The CPU up projection uses the same read-only latent rows as the
        // peer. The peer owns the first g1_count rows of the pinned output.
        cpu_experts(el, n, g1_count, [&] {
            if (g1_count > 0) {
                ck(cudaSetDevice(peer_.dev), "moe set peer");
                ck(cudaMemcpyAsync(peer_.d1_latent, h_latent_, size_t(n) * kExpertLatent * sizeof(float),
                                   cudaMemcpyHostToDevice, peer_.stream), "peer lat h2d");
                lamina::kernels::native_quantize_q8_1(peer_.d1_latent, peer_.d1_lat_q8, kExpertLatent, n, peer_.stream);
                if (use_dedup) {
                    if (mxfp4_soa) {
                        if (peer_fp4_)
                            lamina::kernels::nemo_grouped_mxfp4_dedup_fp4(
                                el.up_row, el.down_row, kExpertLatent, kExpertHidden, d1, peer_.d1_lat_q8,
                                peer_.d1_moe_hq8, peer_.d1_out, peer_.stream, true);
                        else
                            lamina::kernels::nemo_grouped_mxfp4_dedup(
                                el.up_row, el.down_row, kExpertLatent, kExpertHidden, d1, peer_.d1_lat_q8,
                                peer_.d1_moe_hq8, peer_.d1_out, peer_.stream, true);
                    } else
                        lamina::kernels::nemo_grouped_iq3_xxs_dedup(el.up_row, el.down_row, kExpertLatent, kExpertHidden,
                                                                    d1, peer_.d1_lat_q8, peer_.d1_moe_hq8, peer_.d1_out,
                                                                    peer_.stream, m->gpu_experts_soa);
                } else {
                    if (mxfp4_soa && peer_fp4_)
                        lamina::kernels::nemo_grouped_mxfp4_fp4(el.up_row, el.down_row, kExpertLatent, kExpertHidden,
                                                                b1, peer_.d1_lat_q8, peer_.d1_moe_hq8, peer_.d1_out,
                                                                peer_.stream, true);
                    else
                        lamina::kernels::nemo_grouped_moe(el.up_type, el.down_type, el.up_row, el.down_row,
                                                          kExpertLatent, kExpertHidden, b1,
                                                          peer_.d1_lat_q8, peer_.d1_moe_hq8, peer_.d1_out, peer_.stream,
                                                          m->gpu_experts_soa);
                }
                ck(cudaMemcpyAsync(h_scatter_src_, peer_.d1_out, size_t(g1_count) * kExpertLatent * sizeof(float),
                                   cudaMemcpyDeviceToHost, peer_.stream), "peer out d2h");
                ck(cudaEventRecord(peer_.done, peer_.stream), "record peer result");
                ck(cudaSetDevice(m->gpu0), "moe restore gpu0");
            }

            // Queue main GPU experts behind the shared FFN on the main stream.
            const bool has_g0 = use_dedup ? (d0.count > 0) : (b0.count > 0);
            if (has_g0) {
                lamina::kernels::native_quantize_q8_1(w_->latent, d0_lat_q8_, kExpertLatent, n, stream_);
                if (use_dedup) {
                    if (mxfp4_soa)
                        lamina::kernels::nemo_grouped_mxfp4_dedup(el.up_row, el.down_row, kExpertLatent, kExpertHidden,
                                                                  d0, d0_lat_q8_, d0_moe_hq8_, w_->partial, stream_, true);
                    else
                        lamina::kernels::nemo_grouped_iq3_xxs_dedup(el.up_row, el.down_row, kExpertLatent, kExpertHidden,
                                                                    d0, d0_lat_q8_, d0_moe_hq8_, w_->partial, stream_,
                                                                    m->gpu_experts_soa);
                } else
                    lamina::kernels::nemo_grouped_moe(el.up_type, el.down_type, el.up_row, el.down_row,
                                                      kExpertLatent, kExpertHidden, b0,
                                                      d0_lat_q8_, d0_moe_hq8_, w_->partial, stream_,
                                                      m->gpu_experts_soa);
            }
        });

        // A single cross-device dependency joins the peer's pinned result,
        // even on PCIe links without P2P. The next route_ready_ fences reuse.
        // Collect peer and CPU results in the original top-k order.
        if (g1_count > 0) ck(cudaStreamWaitEvent(stream_, peer_.done, 0), "wait for peer result");

        const int n_scatter = g1_count + gc_total;
        if (n_scatter > 0) {
            DecodeRows rows;
            for (int i = 0; i < g1_count; ++i) rows.remote[g1_slot[i]] = i + 1;
            for (int i = g1_count; i < n_scatter; ++i) rows.remote[h_scatter_idx_[i]] = i + 1;
            // The next route_ready_ also fences reuse of the host rows.
            if (!mapped_scatter_)
                ck(cudaMemcpyAsync(d0_scatter_src_, h_scatter_src_, size_t(n_scatter) * kExpertLatent * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_), "decode rows h2d");
            mix_decode(w_->routing, w_->partial, mapped_scatter_ ? mapped_scatter_ : d0_scatter_src_,
                       rows, w_->mixture, n, stream_);
            return;
        }
        mix_partials(w_->routing, w_->partial, w_->mixture, n, stream_);
        return;
    }


    // Multi-token path (prefill): group active slots by (tier, expert_id)
    std::vector<Group> g0, g1, gcpu;
    int map_idx[kExperts];
    std::memset(map_idx, -1, sizeof(map_idx));
    for (int s = 0; s < total_slots; ++s) {
        const int e = h_ids_[s];
        const int tok = s / kTopK;
        const Tier t = el.home[e];
        if (!expert_counts_.empty()) ++expert_counts_[size_t(moe_idx) * kExperts + e];
        ++lookups;
        if (t == Tier::Gpu0) ++hits_gpu0;
        else if (t == Tier::Gpu1) ++hits_gpu1;
        else ++hits_cpu;

        auto& vec = (t == Tier::Gpu0) ? g0 : (t == Tier::Gpu1 ? g1 : gcpu);
        int gi = map_idx[e];
        if (gi < 0) {
            gi = int(vec.size());
            map_idx[e] = gi;
            vec.push_back({e, {}, {}});
        }
        vec[gi].toks.push_back(tok);
        vec[gi].slots.push_back(s);
    }

    const bool q_up = (el.up_type != lamina::GgmlType::F32 &&
                       el.up_type != lamina::GgmlType::BF16 &&
                       el.up_type != lamina::GgmlType::F16);
    const size_t lat_q8_row = size_t(kExpertLatent / 32) * 36;
    const bool preq_multi = q_up && n <= 8;

    // Batch experts with >= 4 tokens through grouped INT8 TC (128x32 tiles, fused relu2);
    // route tiny 1..3-token tails through nemo_prompt_{iq3_xxs,mxfp4}.
    const bool mxfp4_soa = is_mxfp4_pair(el) && m->gpu_experts_soa;
    const bool grouped = is_iq3_pair(el) || mxfp4_soa;
    const bool exp_soa = grouped && m->gpu_experts_soa;
    const bool use_tc_moe = grouped && (n >= 32 || (exp_soa && n >= 8));
    auto launch_groups = [&](const std::vector<Group>& groups, const float* latent,
                             uint8_t* xq, uint8_t* xtc, bool lat_tc_already_packed,
                             uint8_t* hq, void* tc_hid, int max_hid_rows,
                             TcMoeMeta* hmeta, TcMoeMeta* dmeta,
                             float* mid, float* dst, cudaStream_t st,
                             std::vector<int>* slots) {
        using namespace lamina::kernels;
        if (use_tc_moe) {
            if (!lat_tc_already_packed) nemo_tc_pack_act(latent, xtc, kExpertLatent, n, false, st);
            struct BatchSpan {
                int tile_off, tile_cnt, row_off, row_cnt;
            };
            std::vector<BatchSpan> spans;
            int total_tiles = 0, total_rows = 0;
            int cur_tile_off = 0, cur_row_off = 0, cur_rows = 0;
            bool has_small = false;

            auto close_span = [&] {
                if (cur_rows > 0) {
                    spans.push_back({cur_tile_off, total_tiles - cur_tile_off, cur_row_off, cur_rows});
                    cur_tile_off = total_tiles;
                    cur_row_off = total_rows;
                    cur_rows = 0;
                }
            };

            const int tc_min = (slots && !exp_soa) ? 8 : 4;
            for (const auto& group : groups) {
                const int rows = int(group.slots.size());
                if (rows < tc_min) {
                    has_small = true;
                    continue;
                }
                const uint8_t* blob = el.ptr[group.expert];
                for (int off = 0; off < rows; off += 32) {
                    const int cnt = std::min(32, rows - off);
                    if (cur_rows + cnt > max_hid_rows) close_span();
                    hmeta->up[total_tiles] = {blob, cur_rows, cnt};
                    hmeta->down[total_tiles++] = {blob + el.down_off, cur_rows, cnt};
                    for (int j = 0; j < cnt; ++j) {
                        const int s = group.slots[off + j];
                        hmeta->toks[total_rows] = s / kTopK;
                        hmeta->dsts[total_rows++] = slots ? int(slots->size()) : s;
                        if (slots) slots->push_back(s);
                    }
                    cur_rows += cnt;
                }
            }
            close_span();

            if (total_rows > 0) {
                ck(cudaMemcpyAsync(dmeta->up, hmeta->up, size_t(total_tiles) * sizeof(NemoTcMoETile),
                                   cudaMemcpyHostToDevice, st), "tc moe up tiles");
                ck(cudaMemcpyAsync(dmeta->down, hmeta->down, size_t(total_tiles) * sizeof(NemoTcMoETile),
                                   cudaMemcpyHostToDevice, st), "tc moe dn tiles");
                ck(cudaMemcpyAsync(dmeta->toks, hmeta->toks, size_t(total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st), "tc moe toks");
                ck(cudaMemcpyAsync(dmeta->dsts, hmeta->dsts, size_t(total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st), "tc moe dsts");
                for (const auto& sp : spans) {
                    if (mxfp4_soa) {
                        nemo_tc_moe_up_mxfp4(dmeta->up + sp.tile_off, sp.tile_cnt, dmeta->toks + sp.row_off,
                                             xtc, n, tc_hid, sp.row_cnt, st, true);
                        nemo_tc_moe_down_mxfp4(dmeta->down + sp.tile_off, sp.tile_cnt, dmeta->dsts + sp.row_off,
                                               tc_hid, sp.row_cnt, dst, st, true);
                    } else {
                        nemo_tc_moe_up_iq3_xxs(dmeta->up + sp.tile_off, sp.tile_cnt, dmeta->toks + sp.row_off,
                                               xtc, n, tc_hid, sp.row_cnt, st, exp_soa);
                        nemo_tc_moe_down_iq3_xxs(dmeta->down + sp.tile_off, sp.tile_cnt, dmeta->dsts + sp.row_off,
                                                 tc_hid, sp.row_cnt, dst, st, exp_soa);
                    }
                }
            }

            if (has_small) {
                native_quantize_q8_1(latent, xq, kExpertLatent * n, 1, st);
                NemoExpertBatch batches[3]{};
                auto flush = [&](int bucket) {
                    auto& batch = batches[bucket];
                    if (!batch.count) return;
                    if (mxfp4_soa) {
                        nemo_prompt_mxfp4(batch, 1 << bucket, true, xq, mid, st, true);
                        prompt_relu2_q8(mid, hq, batch.count, st);
                        nemo_prompt_mxfp4(batch, 1 << bucket, false, hq, dst, st, true);
                    } else {
                        nemo_prompt_iq3_xxs(batch, 1 << bucket, true, xq, mid, st, exp_soa);
                        prompt_relu2_q8(mid, hq, batch.count, st);
                        nemo_prompt_iq3_xxs(batch, 1 << bucket, false, hq, dst, st, exp_soa);
                    }
                    batch.count = 0;
                };
                for (const auto& group : groups) {
                    const int rows = int(group.slots.size());
                    if (rows >= tc_min) continue;
                    const uint8_t* blob = el.ptr[group.expert];
                    int off = 0;
                    for (int bucket = 2; bucket >= 0; --bucket) {
                        auto& batch = batches[bucket];
                        const int cols = 1 << bucket;
                        while (off + cols <= rows) {
                            const int i = batch.count;
                            batch.up[i] = blob;
                            batch.dn[i] = blob + el.down_off;
                            for (int j = 0; j < cols; ++j) {
                                const int slot = group.slots[off++];
                                batch.tok[i + j] = slot / kTopK;
                                batch.dst[i + j] = slots ? int(slots->size()) : slot;
                                if (slots) slots->push_back(slot);
                            }
                            batch.count += cols;
                            if (batch.count == kNemoMaxGrouped) flush(bucket);
                        }
                    }
                }
                flush(2);
                flush(1);
                flush(0);
            }
            return;
        }

        // Quantization operates independently on each aligned block of 32.
        native_quantize_q8_1(latent, xq, kExpertLatent * n, 1, st);
        static_assert(sizeof(Work::mid) >= kNemoPromptRows * kExpertHidden * sizeof(float));
        static_assert(kNemoPromptRows % 8 == 0 && kNemoPromptRows >= kNemoMaxGrouped);
        NemoPromptBatch tiles{};
        auto project = [&] {
            if (!tiles.count) return;
            // Both directions reuse the larger hidden Q8 buffer, in stream order.
            nemo_gather_latent(tiles, xq, hq, st);
            nemo_prompt_tiles(tiles, true, hq, mid, st);
            prompt_relu2_tiles(mid, hq, tiles.count, st);
            nemo_prompt_tiles(tiles, false, hq, dst, st);
            tiles.count = 0;
        };
        NemoExpertBatch batches[4]{};
        auto flush = [&](int bucket) {
            auto& batch = batches[bucket];
            if (!batch.count) return;
            if (mxfp4_soa) {
                nemo_prompt_mxfp4(batch, 1 << bucket, true, xq, mid, st, true);
                prompt_relu2_q8(mid, hq, batch.count, st);
                nemo_prompt_mxfp4(batch, 1 << bucket, false, hq, dst, st, true);
            } else {
                nemo_prompt_iq3_xxs(batch, 1 << bucket, true, xq, mid, st, exp_soa);
                prompt_relu2_q8(mid, hq, batch.count, st);
                nemo_prompt_iq3_xxs(batch, 1 << bucket, false, hq, dst, st, exp_soa);
            }
            batch.count = 0;
        };
        static_assert(kNemoMaxGrouped % 8 == 0);
        for (const auto& group : groups) {
            const uint8_t* blob = el.ptr[group.expert];
            int off = 0;
            if (!exp_soa) {
                while (off + 8 <= int(group.slots.size())) {
                    const int tile = tiles.count / 8;
                    tiles.up[tile] = blob;
                    tiles.dn[tile] = blob + el.down_off;
                    for (int j = 0; j < 8; ++j) {
                        const int slot = group.slots[off++];
                        tiles.tok[tiles.count] = slot / kTopK;
                        tiles.dst[tiles.count++] = slots ? int(slots->size()) : slot;
                        if (slots) slots->push_back(slot);
                    }
                    if (tiles.count == kNemoPromptRows) project();
                }
            }
            for (int bucket = exp_soa ? 3 : 2; bucket >= 0; --bucket) {
                auto& batch = batches[bucket];
                const int cols = 1 << bucket;
                while (off + cols <= int(group.slots.size())) {
                    const int i = batch.count;
                    batch.up[i] = blob;
                    batch.dn[i] = blob + el.down_off;
                    for (int j = 0; j < cols; ++j) {
                        const int slot = group.slots[off++];
                        batch.tok[i + j] = slot / kTopK;
                        batch.dst[i + j] = slots ? int(slots->size()) : slot;
                        if (slots) slots->push_back(slot);
                    }
                    batch.count += cols;
                    if (batch.count == kNemoMaxGrouped) flush(bucket);
                }
            }
        }
        if (!exp_soa) project();
        for (int i = 0; i < 4; ++i) flush(i);
    };

    if (use_tc_moe) {
        lamina::kernels::nemo_tc_pack_act(w_->latent, d0_lat_tc_, kExpertLatent, n, false, stream_);
        ck(cudaEventRecord(lat_tc_ready_, stream_), "record lat_tc_ready");
    }

    const bool use_f16_scatter = (n >= 32);

    // Stage the busiest cold experts on the main GPU first.
    // Mixed-format models can have MXFP4 layers without repacked resident experts.
    // The cold kernels need the packed activations and readiness event produced above.
    const auto staged = use_tc_moe ? start_staged_experts(el, n, gcpu) : StagedRows{};

    // The peer handles eligible groups beyond the main stage capacity.
    using PeerColdWork = ColdTcWork<PeerColdStage::max_rows, PeerColdStage::max_tiles>;
    int pc_rows = 0, pc_tiles = 0, pcount = 0;
    std::vector<int> pc_global_slots;
    if (use_f16_scatter && n >= 64 && exp_soa && peer_.dev >= 0 && !gcpu.empty() && cold_supported(el)) {
        const int min_rows = is_mxfp4_pair(el) ? 10 : 8;
        if (int(gcpu.front().slots.size()) >= min_rows &&
            peer_cold_.init(peer_.dev, el.blob_bytes, m->pinned_experts.get() != nullptr)) {
            auto* hmeta = reinterpret_cast<PeerColdWork*>(peer_cold_.host_meta);
            for (const Group& grp : gcpu) {
                const int rows = int(grp.slots.size());
                if (rows < min_rows || pcount == peer_cold_.cap_experts || pc_rows + rows > PeerColdStage::max_rows) break;
                const uint8_t* dw = peer_cold_.dev_blobs + size_t(pcount) * el.blob_bytes;
                for (int i = 0; i < rows; i += 32) {
                    const int cnt = std::min(rows - i, 32);
                    hmeta->up[pc_tiles] = {dw, pc_rows + i, cnt};
                    hmeta->down[pc_tiles++] = {dw + el.down_off, pc_rows + i, cnt};
                }
                for (int i = 0; i < rows; ++i) {
                    const int s = grp.slots[i];
                    hmeta->toks[pc_rows + i] = s / kTopK;
                    hmeta->slots[pc_rows + i] = pc_rows + i;   // local index into peer_.d1_out + g1_rows
                    pc_global_slots.push_back(s);
                }
                pc_rows += rows;
                ++pcount;
            }
        }
    }

    // Launch peer experts (and peer-staged cold experts) before the resident main-GPU groups.
    std::vector<int> peer_slots;
    if (!g1.empty() || pc_rows > 0) {
        peer_slots.reserve(total_slots);
        ck(cudaSetDevice(peer_.dev), "moe set peer");
        ck(cudaMemcpyAsync(peer_.d1_latent, h_latent_, size_t(n) * kExpertLatent * sizeof(float),
                           cudaMemcpyHostToDevice, peer_.stream), "peer lat h2d");
        if (!g1.empty()) {
            if (grouped) {
                launch_groups(g1, peer_.d1_latent, peer_.d1_lat_q8, peer_.d1_lat_tc, false,
                              peer_.d1_moe_hq8, peer_.d1_tc_hid, PeerBuffers::tc_max_hid_rows,
                              peer_.h1_tc_meta, peer_.d1_tc_meta, peer_.d1_mid,
                              peer_.d1_out, peer_.stream, &peer_slots);
            } else if (preq_multi) {
                lamina::kernels::native_quantize_q8_1(peer_.d1_latent, peer_.d1_lat_q8, kExpertLatent, n, peer_.stream);
            }
        } else if (pc_rows > 0) {
            lamina::kernels::nemo_tc_pack_act(peer_.d1_latent, peer_.d1_lat_tc, kExpertLatent, n, false, peer_.stream);
        }
        int out_pos = int(peer_slots.size());
        if (!grouped) {
            for (const Group& grp : g1) {
                const uint8_t* blob = el.ptr[grp.expert];
                const QMat up_m{blob, el.up_type, kExpertLatent, kExpertHidden, el.up_row};
                const QMat dn_m{blob + el.down_off, el.down_type, kExpertHidden, kExpertLatent, el.down_row};
                const int cnt = int(grp.slots.size());
                for (int off = 0; off < cnt; off += 8) {
                    const int cur = std::min(8, cnt - off);
                    if (cur == 1) {
                        const int tok = grp.toks[off];
                        const float* x_in = peer_.d1_latent + size_t(tok) * kExpertLatent;
                        if (preq_multi)
                            qmat_linear_preq(up_m, x_in, peer_.d1_lat_q8 + size_t(tok) * lat_q8_row, peer_.d1_mid, 1, peer_.stream);
                        else
                            qmat_linear(up_m, x_in, peer_.d1_mid, 1, peer_.d1_q8_1, peer_.stream);
                    } else {
                        ck(cudaMemcpyAsync(peer_.d1_gather_idx, grp.toks.data() + off, size_t(cur) * sizeof(int),
                                           cudaMemcpyHostToDevice, peer_.stream), "peer gidx");
                        gather_rows_f32(peer_.d1_latent, peer_.d1_gather_idx, peer_.d1_x_gather, kExpertLatent, cur, peer_.stream);
                        qmat_linear(up_m, peer_.d1_x_gather, peer_.d1_mid, cur, peer_.d1_q8_1, peer_.stream);
                    }
                    clamped_relu2(peer_.d1_mid, cur * kExpertHidden, peer_.stream);
                    qmat_linear(dn_m, peer_.d1_mid, peer_.d1_out + size_t(out_pos) * kExpertLatent, cur, peer_.d1_q8_1, peer_.stream);
                    for (int k = 0; k < cur; ++k) peer_slots.push_back(grp.slots[off + k]);
                    out_pos += cur;
                }
            }
        }
        // Submit resident projections first so their inputs do not queue behind cold weights.
        if (pcount > 0) {
            return_mtp_cache_borrow();
            auto* hmeta = reinterpret_cast<PeerColdWork*>(peer_cold_.host_meta);
            auto* dmeta = reinterpret_cast<PeerColdWork*>(peer_cold_.dev_meta);
            if (peer_cold_.in_use)
                ck(cudaStreamWaitEvent(peer_cold_.stream, peer_cold_.compute_done, 0), "peer cold wait prev");
            if (m->pinned_experts.get()) {
                for (int i = 0; i < pcount; ++i)
                    ck(cudaMemcpyAsync(peer_cold_.dev_blobs + size_t(i) * el.blob_bytes,
                                       el.ptr[gcpu[i].expert], el.blob_bytes,
                                       cudaMemcpyHostToDevice, peer_cold_.stream), "peer cold direct");
            } else {
                for (int i = 0; i < pcount; ++i) {
                    std::memcpy(peer_cold_.host_stage + size_t(i) * el.blob_bytes,
                                el.ptr[gcpu[i].expert], el.blob_bytes);
                    ck(cudaMemcpyAsync(peer_cold_.dev_blobs + size_t(i) * el.blob_bytes,
                                       peer_cold_.host_stage + size_t(i) * el.blob_bytes, el.blob_bytes,
                                       cudaMemcpyHostToDevice, peer_cold_.stream), "peer cold staged");
                }
            }
            if (is_mxfp4_pair(el))
                lamina::kernels::nemo_repack_mxfp4_experts_inplace(
                    peer_cold_.dev_blobs, pcount, el.down_off, el.blob_bytes, peer_cold_.stream);
            else
                lamina::kernels::nemo_repack_iq3_experts_inplace(
                    peer_cold_.dev_blobs, pcount, el.down_off, el.blob_bytes, peer_cold_.stream);
            ck(cudaMemcpyAsync(dmeta->up, hmeta->up, size_t(pc_tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                               cudaMemcpyHostToDevice, peer_cold_.stream), "peer cold up tiles");
            ck(cudaMemcpyAsync(dmeta->down, hmeta->down, size_t(pc_tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                               cudaMemcpyHostToDevice, peer_cold_.stream), "peer cold dn tiles");
            ck(cudaMemcpyAsync(dmeta->toks, hmeta->toks, size_t(pc_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, peer_cold_.stream), "peer cold toks");
            ck(cudaMemcpyAsync(dmeta->slots, hmeta->slots, size_t(pc_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, peer_cold_.stream), "peer cold slots");
            ck(cudaEventRecord(peer_cold_.dma_done, peer_cold_.stream), "peer cold dma done");
            gcpu.erase(gcpu.begin(), gcpu.begin() + pcount);
        }
        const int g1_rows = out_pos;
        const bool two_stage_scatter = (use_f16_scatter && g1_rows > 0 && pc_rows > 0);
        if (two_stage_scatter) {
            f32_to_f16_rows(peer_.d1_out, peer_.d1_out_f16, g1_rows * kExpertLatent, peer_.stream);
            ck(cudaMemcpyAsync(h_scatter_f16_, peer_.d1_out_f16, size_t(g1_rows) * kExpertLatent * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, peer_.stream), "peer g1 f16 d2h");
            ck(cudaEventRecord(peer_cold_.half_done, peer_.stream), "peer g1 half done");
        }
        if (pc_rows > 0) {
            auto* dmeta = reinterpret_cast<PeerColdWork*>(peer_cold_.dev_meta);
            ck(cudaStreamWaitEvent(peer_.stream, peer_cold_.dma_done, 0), "peer wait cold dma");
            if (is_mxfp4_pair(el)) {
                lamina::kernels::nemo_tc_moe_up_mxfp4(dmeta->up, pc_tiles, dmeta->toks,
                                                      peer_.d1_lat_tc, n, peer_.d1_tc_hid, pc_rows, peer_.stream, true);
                lamina::kernels::nemo_tc_moe_down_mxfp4(dmeta->down, pc_tiles, dmeta->slots,
                                                        peer_.d1_tc_hid, pc_rows,
                                                        peer_.d1_out + size_t(g1_rows) * kExpertLatent,
                                                        peer_.stream, true);
            } else {
                lamina::kernels::nemo_tc_moe_up_iq3_xxs(dmeta->up, pc_tiles, dmeta->toks,
                                                        peer_.d1_lat_tc, n, peer_.d1_tc_hid, pc_rows, peer_.stream, true);
                lamina::kernels::nemo_tc_moe_down_iq3_xxs(dmeta->down, pc_tiles, dmeta->slots,
                                                          peer_.d1_tc_hid, pc_rows,
                                                          peer_.d1_out + size_t(g1_rows) * kExpertLatent,
                                                          peer_.stream, true);
            }
            ck(cudaEventRecord(peer_cold_.compute_done, peer_.stream), "peer cold compute done");
            peer_cold_.in_use = true;
            f32_to_f16_rows(peer_.d1_out + size_t(g1_rows) * kExpertLatent,
                            peer_.d1_out_f16 + size_t(g1_rows) * kExpertLatent,
                            pc_rows * kExpertLatent, peer_.stream);
            ck(cudaMemcpyAsync(h_scatter_f16_ + size_t(g1_rows) * kExpertLatent,
                               peer_.d1_out_f16 + size_t(g1_rows) * kExpertLatent,
                               size_t(pc_rows) * kExpertLatent * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, peer_.stream), "peer cold f16 d2h");
            peer_slots.insert(peer_slots.end(), pc_global_slots.begin(), pc_global_slots.end());
            out_pos += pc_rows;
        } else if (use_f16_scatter && g1_rows > 0) {
            f32_to_f16_rows(peer_.d1_out, peer_.d1_out_f16, g1_rows * kExpertLatent, peer_.stream);
            ck(cudaMemcpyAsync(h_scatter_f16_, peer_.d1_out_f16, size_t(g1_rows) * kExpertLatent * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, peer_.stream), "peer out f16 d2h");
        } else if (g1_rows > 0) {
            ck(cudaMemcpyAsync(h_scatter_src_, peer_.d1_out, size_t(g1_rows) * kExpertLatent * sizeof(float),
                               cudaMemcpyDeviceToHost, peer_.stream), "peer out d2h");
        }
        ck(cudaEventRecord(peer_.done, peer_.stream), "record peer result");
        ck(cudaSetDevice(m->gpu0), "moe restore gpu0");
        // Immediately queue async H2D + scatter of peer rows on scatter_stream_ so it overlaps
        // with g0 resident experts and CPU cold experts!
        if (use_f16_scatter && !peer_slots.empty()) {
            std::copy(peer_slots.begin(), peer_slots.end(), h_scatter_idx_);
            auto* d0_f16 = reinterpret_cast<uint16_t*>(d0_scatter_src_);
            if (two_stage_scatter) {
                ck(cudaStreamWaitEvent(scatter_stream_, peer_cold_.half_done, 0), "scatter wait peer half");
                ck(cudaMemcpyAsync(d0_scatter_idx_, h_scatter_idx_, size_t(g1_rows) * sizeof(int),
                                   cudaMemcpyHostToDevice, scatter_stream_), "peer g1 idx h2d");
                ck(cudaMemcpyAsync(d0_f16, h_scatter_f16_, size_t(g1_rows) * kExpertLatent * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, scatter_stream_), "peer g1 f16 h2d");
                if (use_tc_moe) ck(cudaStreamWaitEvent(scatter_stream_, lat_tc_ready_, 0), "scatter wait mixer");
                scatter_rows_f16(d0_f16, d0_scatter_idx_, w_->partial, kExpertLatent, g1_rows, scatter_stream_);

                ck(cudaStreamWaitEvent(scatter_stream_, peer_.done, 0), "scatter wait peer cold");
                ck(cudaMemcpyAsync(d0_scatter_idx_ + g1_rows, h_scatter_idx_ + g1_rows, size_t(pc_rows) * sizeof(int),
                                   cudaMemcpyHostToDevice, scatter_stream_), "peer cold idx h2d");
                ck(cudaMemcpyAsync(d0_f16 + size_t(g1_rows) * kExpertLatent,
                                   h_scatter_f16_ + size_t(g1_rows) * kExpertLatent,
                                   size_t(pc_rows) * kExpertLatent * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, scatter_stream_), "peer cold f16 h2d");
                scatter_rows_f16(d0_f16 + size_t(g1_rows) * kExpertLatent,
                                 d0_scatter_idx_ + g1_rows, w_->partial, kExpertLatent, pc_rows, scatter_stream_);
            } else {
                ck(cudaStreamWaitEvent(scatter_stream_, peer_.done, 0), "scatter wait peer");
                ck(cudaMemcpyAsync(d0_scatter_idx_, h_scatter_idx_, peer_slots.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, scatter_stream_), "peer idx h2d");
                ck(cudaMemcpyAsync(d0_f16, h_scatter_f16_, peer_slots.size() * kExpertLatent * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, scatter_stream_), "peer f16 h2d");
                // Wait for mixer (which uses w_->partial for attention scores/GDP history) before scattering!
                if (use_tc_moe) ck(cudaStreamWaitEvent(scatter_stream_, lat_tc_ready_, 0), "scatter wait mixer");
                scatter_rows_f16(d0_f16, d0_scatter_idx_, w_->partial, kExpertLatent, int(peer_slots.size()), scatter_stream_);
            }
            ck(cudaEventRecord(scatter_done_, scatter_stream_), "record peer scatter done");
        }
    }

    // Main GPU experts follow the mixer on the same stream.
    constexpr int kMainTcMaxHidRows = int(sizeof(Work::mid) / ((kExpertHidden / 32) * 36));
    if (!g0.empty() && grouped)
        launch_groups(g0, w_->latent, d0_lat_q8_, d0_lat_tc_, use_tc_moe,
                      d0_moe_hq8_, w_->mid, kMainTcMaxHidRows,
                      h0_tc_meta_, d0_tc_meta_, w_->mid, w_->partial, stream_, nullptr);
    else if (!g0.empty() && preq_multi)
        lamina::kernels::native_quantize_q8_1(w_->latent, d0_lat_q8_, kExpertLatent, n, stream_);
    if (!grouped) {
        for (const Group& grp : g0) {
            const uint8_t* blob = el.ptr[grp.expert];
            const QMat up_m{blob, el.up_type, kExpertLatent, kExpertHidden, el.up_row};
            const QMat dn_m{blob + el.down_off, el.down_type, kExpertHidden, kExpertLatent, el.down_row};
            const int cnt = int(grp.slots.size());
            for (int off = 0; off < cnt; off += 8) {
                const int cur = std::min(8, cnt - off);
                if (cur == 1) {
                    const int tok = grp.toks[off];
                    const float* x_in = w_->latent + size_t(tok) * kExpertLatent;
                    float* dst = w_->partial + size_t(grp.slots[off]) * kExpertLatent;
                    if (preq_multi)
                        qmat_linear_preq(up_m, x_in, d0_lat_q8_ + size_t(tok) * lat_q8_row, d0_mid_tmp_, 1, stream_);
                    else
                        qmat_linear(up_m, x_in, d0_mid_tmp_, 1, w_->q8_1, stream_);
                    clamped_relu2(d0_mid_tmp_, kExpertHidden, stream_);
                    qmat_linear(dn_m, d0_mid_tmp_, dst, 1, w_->q8_1, stream_);
                } else {
                    ck(cudaMemcpyAsync(d0_gather_idx_, grp.toks.data() + off, size_t(cur) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_), "g0 gidx");
                    gather_rows_f32(w_->latent, d0_gather_idx_, d0_x_gather_, kExpertLatent, cur, stream_);
                    qmat_linear(up_m, d0_x_gather_, d0_mid_tmp_, cur, w_->q8_1, stream_);
                    clamped_relu2(d0_mid_tmp_, cur * kExpertHidden, stream_);
                    qmat_linear(dn_m, d0_mid_tmp_, d0_out_tmp_, cur, w_->q8_1, stream_);
                    ck(cudaMemcpyAsync(d0_gather_idx_, grp.slots.data() + off, size_t(cur) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_), "g0 sidx");
                    scatter_rows_f32(d0_out_tmp_, d0_gather_idx_, w_->partial, kExpertLatent, cur, stream_);
                }
            }
        }
    }

    // Peer DMA and CPU rows write disjoint portions of the pinned buffer.
    if (!use_f16_scatter) std::copy(peer_slots.begin(), peer_slots.end(), h_scatter_idx_);
    cpu_batches_.clear();
    int cpu_out_count = 0;
    for (const Group& grp : gcpu) {
        for (int off = 0; off < int(grp.slots.size()); off += 4) {
            const int count = std::min(4, int(grp.slots.size()) - off);
            CpuBatch batch{el.ptr[grp.expert], count, {}, cpu_out_count};
            for (int i = 0; i < count; ++i) {
                batch.tokens[i] = grp.toks[off + i];
                h_scatter_idx_[peer_slots.size() + cpu_out_count++] = grp.slots[off + i];
            }
            cpu_batches_.push_back(batch);
        }
    }
    cpu_experts(el, n, use_f16_scatter ? 0 : int(peer_slots.size()));
    if (use_f16_scatter && cpu_out_count > 0) {
        pool_->parallel_for(cpu_out_count, [&](int r, int) {
            ggml_fp32_to_fp16_row(h_scatter_src_ + size_t(r) * kExpertLatent,
                                  h_scatter_f16_ + size_t(peer_slots.size() + r) * kExpertLatent,
                                  kExpertLatent);
        });
    }

    if (staged.rows) finish_staged_experts(el, staged);

    // Collect peer and CPU results in the original top-k order.
    if (use_f16_scatter) {
        if (!peer_slots.empty()) ck(cudaStreamWaitEvent(stream_, scatter_done_, 0), "wait peer scatter");
        if (cpu_out_count > 0) {
            const size_t p_off = peer_slots.size();
            auto* d0_f16 = reinterpret_cast<uint16_t*>(d0_scatter_src_) + p_off * kExpertLatent;
            int* d0_idx = d0_scatter_idx_ + p_off;
            ck(cudaMemcpyAsync(d0_idx, h_scatter_idx_ + p_off, size_t(cpu_out_count) * sizeof(int),
                               cudaMemcpyHostToDevice, stream_), "cpu idx h2d");
            ck(cudaMemcpyAsync(d0_f16, h_scatter_f16_ + p_off * kExpertLatent,
                               size_t(cpu_out_count) * kExpertLatent * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_), "cpu f16 h2d");
            scatter_rows_f16(d0_f16, d0_idx, w_->partial, kExpertLatent, cpu_out_count, stream_);
        }
    } else {
        if (!peer_slots.empty()) ck(cudaStreamWaitEvent(stream_, peer_.done, 0), "wait for peer result");
        const int n_scatter = int(peer_slots.size()) + cpu_out_count;
        if (n_scatter > 0) {
            ck(cudaMemcpyAsync(d0_scatter_idx_, h_scatter_idx_, size_t(n_scatter) * sizeof(int),
                               cudaMemcpyHostToDevice, stream_), "scatter idx h2d");
            ck(cudaMemcpyAsync(d0_scatter_src_, h_scatter_src_, size_t(n_scatter) * kExpertLatent * sizeof(float),
                               cudaMemcpyHostToDevice, stream_), "scatter src h2d");
            scatter_rows_f32(d0_scatter_src_, d0_scatter_idx_, w_->partial, kExpertLatent, n_scatter, stream_);
        }
    }

    mix_partials(w_->routing, w_->partial, w_->mixture, n, stream_);
}

bool NemoEngine::MtpPeerCache::init(int peer_dev, size_t exp_bytes, bool peer_cold_attempted) {
    if (attempted) return dev_buf != nullptr;
    attempted = true;
    if (peer_dev < 0 || exp_bytes == 0) return false;
    int prev = 0;
    ck(cudaGetDevice(&prev), "mtp cache get dev");
    ck(cudaSetDevice(peer_dev), "mtp cache set peer");
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "mtp cache meminfo");
    const char* env = std::getenv("LAMINA_NEMO_MTP_CACHE");
    const bool want_64 = env && std::strcmp(env, "64") == 0;
    int c = 0;
    if (want_64) {
        const size_t reserve_64 = (384ull << 20) + (peer_cold_attempted ? 0 : (208ull << 20));
        if (free >= size_t(64) * exp_bytes + reserve_64) {
            if (cudaMalloc(&dev_buf, size_t(64) * exp_bytes) == cudaSuccess) {
                c = 64;
            } else {
                (void) cudaGetLastError();
                dev_buf = nullptr;
            }
        }
    }
    if (c == 0) {
        constexpr int c32 = 32;
        if (free < size_t(c32) * exp_bytes + (288ull << 20)) {
            ck(cudaSetDevice(prev), "mtp cache restore");
            return false;
        }
        if (cudaMalloc(&dev_buf, size_t(c32) * exp_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            dev_buf = nullptr;
            ck(cudaSetDevice(prev), "mtp cache restore");
            return false;
        }
        c = c32;
    }
    dev = peer_dev;
    cap = c;
    owned_cap = c;
    expert_bytes = exp_bytes;
    extra_buf = nullptr;
    std::fill(std::begin(slot_of), std::end(slot_of), -1);
    exp_of.assign(cap, -1);
    last_used.assign(cap, 0);
    std::fprintf(stderr, "lamina nemochonk: MTP peer GPU %d LRU cache enabled (%d/%d experts, %.1f MiB)\n",
                 peer_dev, cap, kExperts, double(size_t(cap) * exp_bytes) / (1024.0 * 1024.0));
    ck(cudaSetDevice(prev), "mtp cache restore");
    return true;
}

void NemoEngine::MtpPeerCache::release() {
    if (dev < 0) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev);
    if (dev_buf) cudaFree(dev_buf);
    dev_buf = nullptr;
    extra_buf = nullptr;
    cap = 0;
    owned_cap = 0;
    expert_bytes = 0;
    dev = -1;
    reuse_logged = false;
    cudaSetDevice(prev);
}

void NemoEngine::return_mtp_cache_borrow() {
    if (!mtp_cache_.extra_buf) return;
    if (peer_.dev >= 0 && peer_.stream) {
        int prev = -1;
        ck(cudaGetDevice(&prev), "mtp reuse get dev");
        if (prev != peer_.dev) ck(cudaSetDevice(peer_.dev), "mtp reuse set peer");
        const cudaError_t sync_err = cudaStreamSynchronize(peer_.stream);
        if (prev != peer_.dev) {
            const cudaError_t restore_err = cudaSetDevice(prev);
            ck(sync_err, "mtp reuse sync peer");
            ck(restore_err, "mtp reuse restore dev");
        } else {
            ck(sync_err, "mtp reuse sync peer");
        }
    }
    const int owned = mtp_cache_.owned_cap;
    for (int s = owned; s < int(mtp_cache_.exp_of.size()); ++s) {
        const int old_e = mtp_cache_.exp_of[s];
        if (old_e >= 0 && old_e < kExperts && mtp_cache_.slot_of[old_e] == s)
            mtp_cache_.slot_of[old_e] = -1;
    }
    if (int(mtp_cache_.exp_of.size()) > owned) mtp_cache_.exp_of.resize(owned);
    if (int(mtp_cache_.last_used.size()) > owned) mtp_cache_.last_used.resize(owned);
    mtp_cache_.cap = owned;
    mtp_cache_.extra_buf = nullptr;
}

void NemoEngine::sync_mtp_cache_borrow(const ExpertLayer& el) {
    if (!mtp_reuse_enabled()) {
        return_mtp_cache_borrow();
        return;
    }
    if (mtp_cache_.extra_buf) return;
    if (!mtp_cache_.dev_buf || mtp_cache_.owned_cap <= 0 || mtp_cache_.owned_cap >= kExperts) return;
    if (!is_mxfp4_pair(el)) return;
    if (!peer_cold_.dev_blobs || peer_cold_.cap_experts <= 0 || peer_cold_.blob_capacity_bytes == 0) return;
    if (peer_.dev < 0 || peer_cold_.dev != peer_.dev || mtp_cache_.dev != peer_.dev) return;
    const size_t exp_bytes = mtp_cache_.expert_bytes;
    if (exp_bytes == 0 || (exp_bytes % 256) != 0) return;
    if ((reinterpret_cast<uintptr_t>(peer_cold_.dev_blobs) % 256) != 0) return;
    if (el.down_off >= exp_bytes || (el.down_off % 256) != 0) return;
    const size_t fit = peer_cold_.blob_capacity_bytes / exp_bytes;
    const size_t max_extra = size_t(std::min(64, kExperts - mtp_cache_.owned_cap));
    const int extra = int(std::min(fit, max_extra));
    if (extra <= 0 || size_t(extra) * exp_bytes > peer_cold_.blob_capacity_bytes) return;

    if (peer_cold_.in_use && peer_.stream && peer_cold_.compute_done) {
        int prev = -1;
        ck(cudaGetDevice(&prev), "mtp reuse get dev");
        if (prev != peer_.dev) ck(cudaSetDevice(peer_.dev), "mtp reuse set peer");
        const cudaError_t wait_err = cudaStreamWaitEvent(peer_.stream, peer_cold_.compute_done, 0);
        if (prev != peer_.dev) {
            const cudaError_t restore_err = cudaSetDevice(prev);
            ck(wait_err, "mtp reuse wait cold compute");
            ck(restore_err, "mtp reuse restore dev");
        } else {
            ck(wait_err, "mtp reuse wait cold compute");
        }
    }

    const int owned = mtp_cache_.owned_cap;
    mtp_cache_.exp_of.resize(owned + extra, -1);
    mtp_cache_.last_used.resize(owned + extra, 0);
    mtp_cache_.cap = owned + extra;
    mtp_cache_.extra_buf = peer_cold_.dev_blobs;
    if (!mtp_cache_.reuse_logged) {
        mtp_cache_.reuse_logged = true;
        std::fprintf(stderr,
                     "lamina nemochonk: INFO MTP peer GPU %d cache borrowing %d idle cold-stage slots "
                     "(owned=%d borrowed=%d total=%d/%d experts, %.1f MiB)\n",
                     peer_.dev, extra, owned, extra, mtp_cache_.cap, kExperts,
                     double(size_t(extra) * exp_bytes) / (1024.0 * 1024.0));
    }
}

void NemoEngine::run_mtp_moe(const Block& /*b*/) {
    const MtpWeights& mtp = m->mtp;
    const size_t down_off = (mtp.up_bytes + 255) & ~size_t(255);
    const size_t up_row = ggml_row_size((ggml_type) mtp.up_type, kExpertLatent);
    const size_t dn_row = ggml_row_size((ggml_type) mtp.down_type, kExpertHidden);

    ck(cudaEventSynchronize(route_ready_), "mtp route ready");
    if (mtp.experts_host) {
        ExpertLayer el;
        el.up_type = mtp.up_type;
        el.down_type = mtp.down_type;
        el.up_act_cpu = mtp.up_act_cpu;
        el.down_act_cpu = mtp.down_act_cpu;
        el.up_row = up_row;
        el.down_row = dn_row;
        el.down_off = down_off;

        const bool peer_ok = m->pinned_mtp.get() && peer_.dev >= 0 &&
                             lamina::kernels::nemo_grouped_supported(mtp.up_type, mtp.down_type) &&
                             mtp_cache_.init(peer_.dev, mtp.expert_bytes, peer_cold_.attempted);
        if (peer_ok) {
            sync_mtp_cache_borrow(el);
            ++mtp_cache_.tick;
            lamina::kernels::NemoExpertBatch b1{};
            int g1_slot[kTopK];
            int miss_exps[kTopK];
            int miss_cnt = 0;
            cpu_batches_.clear();
            int cpu_idx = 0;

            for (int slot = 0; slot < kTopK; ++slot) {
                const int e = h_ids_[slot];
                const int cslot = mtp_cache_.slot_of[e];
                if (cslot >= 0) {
                    mtp_cache_.last_used[cslot] = mtp_cache_.tick;
                    const uint8_t* blob = mtp_cache_.slot_ptr(cslot);
                    const int k = b1.count++;
                    b1.up[k] = blob;
                    b1.dn[k] = blob + down_off;
                    b1.tok[k] = 0;
                    b1.dst[k] = k;
                    g1_slot[k] = slot;
                } else {
                    const auto* blob = mtp.experts_host + size_t(e) * mtp.expert_bytes;
                    cpu_batches_.push_back({blob, 1, {0}, cpu_idx});
                    h_scatter_idx_[kTopK + cpu_idx++] = slot;   // temporary store in second half
                    miss_exps[miss_cnt++] = e;
                }
            }

            // Pick LRU victim slots for misses (never evicting an expert active in this step!)
            int fill_slots[kTopK];
            int fill_exps[kTopK];
            int fill_cnt = 0;
            for (int m_i = 0; m_i < miss_cnt; ++m_i) {
                const int e = miss_exps[m_i];
                if (mtp_cache_.slot_of[e] >= 0) continue;
                int victim = -1;
                uint64_t oldest = UINT64_MAX;
                for (int s = 0; s < mtp_cache_.cap; ++s) {
                    if (mtp_cache_.exp_of[s] < 0) {
                        oldest = 0;
                        victim = s;
                        break;
                    }
                    if (mtp_cache_.last_used[s] < oldest) {
                        oldest = mtp_cache_.last_used[s];
                        victim = s;
                    }
                }
                if (victim >= 0 && oldest < mtp_cache_.tick) {
                    const int old_e = mtp_cache_.exp_of[victim];
                    if (old_e >= 0) mtp_cache_.slot_of[old_e] = -1;
                    mtp_cache_.exp_of[victim] = e;
                    mtp_cache_.slot_of[e] = victim;
                    mtp_cache_.last_used[victim] = mtp_cache_.tick;
                    fill_slots[fill_cnt] = victim;
                    fill_exps[fill_cnt++] = e;
                }
            }

            cpu_experts(el, 1, b1.count, [&] {
                if (b1.count > 0) {
                    ck(cudaSetDevice(peer_.dev), "mtp set peer");
                    ck(cudaMemcpyAsync(peer_.d1_latent, h_latent_, size_t(kExpertLatent) * sizeof(float),
                                       cudaMemcpyHostToDevice, peer_.stream), "mtp peer lat h2d");
                    lamina::kernels::native_quantize_q8_1(peer_.d1_latent, peer_.d1_lat_q8, kExpertLatent, 1, peer_.stream);
                    lamina::kernels::nemo_grouped_moe(mtp.up_type, mtp.down_type, up_row, dn_row,
                                                      kExpertLatent, kExpertHidden, b1,
                                                      peer_.d1_lat_q8, peer_.d1_moe_hq8, peer_.d1_out, peer_.stream);
                    ck(cudaMemcpyAsync(h_scatter_src_, peer_.d1_out, size_t(b1.count) * kExpertLatent * sizeof(float),
                                       cudaMemcpyDeviceToHost, peer_.stream), "mtp peer out d2h");
                    ck(cudaEventRecord(peer_.done, peer_.stream), "mtp record peer");
                    ck(cudaSetDevice(m->gpu0), "mtp restore gpu0");
                }
            });

            // Wait for peer compute result BEFORE async-uploading newly cached experts to peer!
            if (b1.count > 0) ck(cudaStreamWaitEvent(stream_, peer_.done, 0), "mtp wait peer");

            DecodeRows rows;
            for (int i = 0; i < b1.count; ++i) rows.remote[g1_slot[i]] = i + 1;
            for (int i = 0; i < cpu_idx; ++i) rows.remote[h_scatter_idx_[kTopK + i]] = b1.count + i + 1;
            if (!mapped_scatter_)
                ck(cudaMemcpyAsync(d0_scatter_src_, h_scatter_src_, size_t(kTopK) * kExpertLatent * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_), "mtp scatter h2d");
            mix_decode(w_->routing, w_->partial, mapped_scatter_ ? mapped_scatter_ : d0_scatter_src_,
                       rows, w_->mixture, 1, stream_);

            // The immutable pinned source outlives the peer stream. Later
            // lookups run on this same stream, after the fills have completed.
            if (fill_cnt > 0) {
                ck(cudaSetDevice(peer_.dev), "mtp fill set peer");
                for (int i = 0; i < fill_cnt; ++i)
                    ck(cudaMemcpyAsync(mtp_cache_.slot_ptr(fill_slots[i]),
                                       mtp.experts_host + size_t(fill_exps[i]) * mtp.expert_bytes,
                                       mtp.expert_bytes, cudaMemcpyHostToDevice, peer_.stream), "mtp fill h2d");
                ck(cudaSetDevice(m->gpu0), "mtp fill restore gpu0");
            }
            return;
        }

        cpu_batches_.clear();
        for (int slot = 0; slot < kTopK; ++slot) {
            const auto* blob = mtp.experts_host + size_t(h_ids_[slot]) * mtp.expert_bytes;
            cpu_batches_.push_back({blob, 1, {0}, slot});
        }
        cpu_experts(el, 1, 0);
        ck(cudaMemcpyAsync(w_->partial, h_scatter_src_, size_t(kTopK) * kExpertLatent * sizeof(float),
                           cudaMemcpyHostToDevice, stream_), "mtp partial h2d");
        mix_partials(w_->routing, w_->partial, w_->mixture, 1, stream_);
        return;
    }

    const bool q_up = (mtp.up_type != lamina::GgmlType::F32 &&
                       mtp.up_type != lamina::GgmlType::BF16 &&
                       mtp.up_type != lamina::GgmlType::F16);
    if (q_up)
        lamina::kernels::native_quantize_q8_1(w_->latent, d0_lat_q8_, kExpertLatent, 1, stream_);
    for (int s = 0; s < kTopK; ++s) {
        const int e = h_ids_[s];
        const uint8_t* blob = mtp.experts_dev + size_t(e) * mtp.expert_bytes;
        const QMat up_m{blob, mtp.up_type, kExpertLatent, kExpertHidden, up_row};
        const QMat dn_m{blob + down_off, mtp.down_type, kExpertHidden, kExpertLatent, dn_row};
        qmat_linear_preq(up_m, w_->latent, d0_lat_q8_, d0_mid_tmp_, 1, stream_);
        clamped_relu2(d0_mid_tmp_, kExpertHidden, stream_);
        qmat_linear(dn_m, d0_mid_tmp_, w_->partial + size_t(s) * kExpertLatent, 1, w_->q8_1, stream_);
    }
    mix_partials(w_->routing, w_->partial, w_->mixture, 1, stream_);
}

void NemoEngine::run_block(int bi, int bucket, int n, bool save_snapshots) {
    const Block& b = m->blocks[bi];
    auto* streams = &w_->streams[0][0];
    const bool fuse_cross = (n > kMaxVerify);
    const Block* next_blk = (fuse_cross && bi + 1 < kNBlocks) ? &m->blocks[bi + 1] : nullptr;
    const bool fuse_readout = (fuse_cross && bi + 1 == kNBlocks);
    if (b.is_moe) {
        // Routing reads the pre-mixer shortcut. Queue its copies first so the host and
        // peer can start as soon as they finish, while the mixer runs on this stream.
        if (!(fuse_cross && bi > 0))
            read_wide_pair(streams, b.shortcut, b.mixer, w_->skip, w_->x, n, m->hp.rms_eps, stream_);
        qmat_linear(b.router, w_->skip, w_->scores, n, w_->q8_1, stream_);
        route_topk(w_->scores, b.bias, w_->ids, w_->routing, n,
                   m->hp.expert_weights_scale, m->hp.expert_weights_norm, m->hp.router_bias_on_logits, stream_);
        qmat_linear(b.down, w_->skip, w_->latent, n, w_->q8_1, stream_);
        ck(cudaMemcpyAsync(h_ids_, w_->ids, size_t(n * kTopK) * sizeof(int), cudaMemcpyDeviceToHost, stream_), "moe ids d2h");
        ck(cudaMemcpyAsync(h_latent_, w_->latent, size_t(n) * kExpertLatent * sizeof(float), cudaMemcpyDeviceToHost, stream_), "moe lat d2h");
        ck(cudaEventRecord(route_ready_, stream_), "record route");
    }

    // Only capture the static region. Positions, recurrent state and KV live
    // at stable device addresses. Routing, host synchronization and varying
    // expert pointers stay outside capture. Verify graphs include snapshots.
    bool replay = false;
    if (use_graphs && (n == 1 || (save_snapshots && n <= kMaxVerify))) {
        auto& g = graphs_[n - 1][bi];
        const int key = b.is_gdp ? 0 : bucket;
        if (g.bucket != key) {
            std::string err;
            if (lamina::core::capture_graph(stream_, g.exec, "NemoChonk mixer", err, [&] {
                    run_mixer(b, bucket, n, save_snapshots, false, nullptr, false);
                    return true;
                })) {
                g.bucket = key;
            } else {
                std::fprintf(stderr, "lamina: %s, disabling mixer graphs\n", err.c_str());
                use_graphs = false;
            }
        }
        if (g.bucket == key) {
            ck(cudaGraphLaunch(g.exec.get(), stream_), "mixer graph");
            replay = true;
        }
    }
    if (!replay) run_mixer(b, bucket, n, save_snapshots, fuse_cross && bi > 0, next_blk, fuse_readout);
    if (b.is_moe) {
        run_moe_layer(b.moe_idx, n);
        rms_norm_rows(w_->mixture, b.latent_norm, n, kExpertLatent, m->hp.rms_eps, w_->normed, stream_);
        qmat_linear(b.up, w_->normed, w_->routed, n, w_->q8_1, stream_);
        if (next_blk && next_blk->is_moe) {
            write_read_wide_pair(streams, b.ffn_write, w_->update, w_->routed,
                                 next_blk->shortcut, next_blk->mixer, w_->skip, w_->x, n, m->hp.rms_eps, stream_);
        } else if (next_blk) {
            write_read_wide(streams, b.ffn_write, w_->update, w_->routed,
                            next_blk->mixer, w_->x, n, m->hp.rms_eps, stream_);
        } else if (fuse_readout) {
            write_read_wide(streams, b.ffn_write, w_->update, w_->routed,
                            m->readout, d_last_h_, n, m->hp.rms_eps, stream_);
        } else {
            write_wide(streams, b.ffn_write, w_->update, w_->routed, n, stream_);
        }
    }
}

void NemoEngine::run_mixer(const Block& b, int bucket, int n, bool save_snapshots,
                           bool skip_mixer_read, const Block* next_blk, bool fuse_readout) {
    auto* streams = &w_->streams[0][0];
    uint8_t* packed_pair = w_->q8_1 + 65536;
    auto proj_pair = [&](const QMat& mat, const float* x, float* out) {
        if (packed_iq(mat) || (mat.soa && mat.type == GgmlType::Q8_0))
            lamina::kernels::nemo_pair_dense(mat.type, mat.data, packed_pair, out, mat.n_in, mat.n_out, stream_, mat.soa);
        else
            qmat_linear_preq(mat, x, w_->q8_1, out, 2, stream_);
    };
    auto tc_ok = [](const QMat& mat) {
        return (packed_iq(mat) && mat.n_in % 256 == 0) ||
               (mat.type == GgmlType::Q8_0 && mat.n_in % 32 == 0);
    };
    auto proj_tc = [&](const QMat& mat, const float* x, float* out) {
        if (tc_ok(mat))
            lamina::kernels::nemo_tc_dense(mat.type, mat.data, w_->mid, out, mat.n_in, mat.n_out, n, stream_, mat.soa);
        else
            qmat_linear(mat, x, out, n, w_->q8_1, stream_);
    };
    if (!b.is_moe && !skip_mixer_read) read_wide(streams, b.mixer, w_->x, n, m->hp.rms_eps, stream_);
    if (b.is_gdp) {
        DeltaWork* d = &w_->delta;
        if (n == 2) {
            lamina::kernels::nemo_pack_pair(w_->x, packed_pair, kWidth, w_->q8_1, false, stream_);
            proj_pair(b.q, w_->x, d->q);
            proj_pair(b.k, w_->x, d->k);
            proj_pair(b.v, w_->x, d->v);
            proj_pair(b.delta.gate, w_->x, d->gate);
            proj_pair(b.delta.beta, w_->x, d->beta);
            proj_pair(b.delta.decay, w_->x, d->decay);
        } else if (n <= 8) {
            lamina::kernels::native_quantize_q8_1(w_->x, w_->q8_1, kWidth, n, stream_);
            qmat_linear_preq(b.q, w_->x, w_->q8_1, d->q, n, stream_);
            qmat_linear_preq(b.k, w_->x, w_->q8_1, d->k, n, stream_);
            qmat_linear_preq(b.v, w_->x, w_->q8_1, d->v, n, stream_);
            qmat_linear_preq(b.delta.gate, w_->x, w_->q8_1, d->gate, n, stream_);
            qmat_linear_preq(b.delta.beta, w_->x, w_->q8_1, d->beta, n, stream_);
            qmat_linear_preq(b.delta.decay, w_->x, w_->q8_1, d->decay, n, stream_);
        } else if (n >= mma_min_rows) {
            lamina::kernels::nemo_tc_pack_act(w_->x, w_->mid, kWidth, n, false, stream_);
            proj_tc(b.q, w_->x, d->q);
            proj_tc(b.k, w_->x, d->k);
            proj_tc(b.v, w_->x, d->v);
            proj_tc(b.delta.gate, w_->x, d->gate);
            const char* mf = std::getenv("LAMINA_NEMO_MIXER_FAST");
            if (mf && std::strcmp(mf, "1") == 0 &&
                n >= 128 && n % 32 == 0 &&
                b.delta.beta.type == GgmlType::Q8_0 && !b.delta.beta.soa &&
                b.delta.decay.type == GgmlType::Q8_0 && !b.delta.decay.soa &&
                b.delta.beta.n_in == 3072 && b.delta.beta.n_out == 72 &&
                b.delta.decay.n_in == 3072 && b.delta.decay.n_out == 24) {
                q80_grouped_beta_decay_tc(b.delta.beta.data, b.delta.decay.data, w_->mid,
                                          d->beta, d->decay, 3072, 72, 24, n, stream_);
            } else {
                proj_tc(b.delta.beta, w_->x, d->beta);
                proj_tc(b.delta.decay, w_->x, d->decay);
            }
        } else if (n % 8 == 0 && !b.q.soa && !b.k.soa && !b.v.soa &&
                   !b.delta.gate.soa && !b.delta.beta.soa && !b.delta.decay.soa &&
                   packed_iq(b.q) && packed_iq(b.k) && packed_iq(b.v) &&
                   packed_iq(b.delta.gate) && packed_iq(b.delta.beta) && packed_iq(b.delta.decay)) {
            lamina::kernels::nemo_pack_prompt(w_->x, w_->mid, kWidth, n, stream_);
            auto project = [&](const QMat& mat, float* out) {
                lamina::kernels::nemo_dense_prompt(mat.type, mat.data, w_->mid, out, kWidth, mat.n_out, n, stream_);
            };
            project(b.q, d->q);
            project(b.k, d->k);
            project(b.v, d->v);
            project(b.delta.gate, d->gate);
            project(b.delta.beta, d->beta);
            project(b.delta.decay, d->decay);
        } else {
            qmat_linear(b.q, w_->x, d->q, n, w_->q8_1, stream_);
            qmat_linear(b.k, w_->x, d->k, n, w_->q8_1, stream_);
            qmat_linear(b.v, w_->x, d->v, n, w_->q8_1, stream_);
            qmat_linear(b.delta.gate, w_->x, d->gate, n, w_->q8_1, stream_);
            qmat_linear(b.delta.beta, w_->x, d->beta, n, w_->q8_1, stream_);
            qmat_linear(b.delta.decay, w_->x, d->decay, n, w_->q8_1, stream_);
        }
        const Verification save{save_snapshots ? snapshots_ : nullptr, b.gdp_idx};
        delta_product(b.delta, w_, &state_->layers[b.gdp_idx], n, m->hp.ssm_decay_min, m->hp.rms_eps, stream_, save);
        qmat_linear(b.o, d->y, w_->update, n, w_->q8_1, stream_);
    } else {
        AttentionWork* a = &w_->mqa;
        if (n == 2) {
            lamina::kernels::nemo_pack_pair(w_->x, packed_pair, kWidth, w_->q8_1, false, stream_);
            proj_pair(b.q, w_->x, a->q);
            proj_pair(b.k, w_->x, a->k);
            proj_pair(b.v, w_->x, a->v);
            proj_pair(b.index.k, w_->x, a->tmp);
            layernorm_affine_rows(a->tmp, b.index.k_norm, b.index.k_bias, n, 128, m->hp.ln_eps, a->ik, stream_);
            if (bucket > 2048) {
                proj_pair(b.index.weights, w_->x, a->iw);
                layernorm_affine_rows(w_->x, b.index.q_norm, b.index.q_bias, n, kWidth, m->hp.ln_eps, a->tmp, stream_);
                qmat_linear(b.index.q, a->tmp, a->iq, n, w_->q8_1, stream_);
            }
        } else if (n <= 8) {
            lamina::kernels::native_quantize_q8_1(w_->x, w_->q8_1, kWidth, n, stream_);
            qmat_linear_preq(b.q, w_->x, w_->q8_1, a->q, n, stream_);
            qmat_linear_preq(b.k, w_->x, w_->q8_1, a->k, n, stream_);
            qmat_linear_preq(b.v, w_->x, w_->q8_1, a->v, n, stream_);
            qmat_linear_preq(b.index.k, w_->x, w_->q8_1, a->tmp, n, stream_);
            layernorm_affine_rows(a->tmp, b.index.k_norm, b.index.k_bias, n, 128, m->hp.ln_eps, a->ik, stream_);
            if (bucket > 2048) {
                qmat_linear_preq(b.index.weights, w_->x, w_->q8_1, a->iw, n, stream_);
                layernorm_affine_rows(w_->x, b.index.q_norm, b.index.q_bias, n, kWidth, m->hp.ln_eps, a->tmp, stream_);
                qmat_linear(b.index.q, a->tmp, a->iq, n, w_->q8_1, stream_);
            }
        } else if (n >= mma_min_rows) {
            lamina::kernels::nemo_tc_pack_act(w_->x, w_->mid, kWidth, n, false, stream_);
            proj_tc(b.q, w_->x, a->q);
            proj_tc(b.k, w_->x, a->k);
            proj_tc(b.v, w_->x, a->v);
            proj_tc(b.index.k, w_->x, a->tmp);
            layernorm_affine_rows(a->tmp, b.index.k_norm, b.index.k_bias, n, 128, m->hp.ln_eps, a->ik, stream_);
            if (bucket > 2048) {
                proj_tc(b.index.weights, w_->x, a->iw);
                layernorm_affine_rows(w_->x, b.index.q_norm, b.index.q_bias, n, kWidth, m->hp.ln_eps, a->tmp, stream_);
                qmat_linear(b.index.q, a->tmp, a->iq, n, w_->q8_1, stream_);
            }
        } else {
            qmat_linear(b.q, w_->x, a->q, n, w_->q8_1, stream_);
            qmat_linear(b.k, w_->x, a->k, n, w_->q8_1, stream_);
            qmat_linear(b.v, w_->x, a->v, n, w_->q8_1, stream_);
            qmat_linear(b.index.k, w_->x, a->tmp, n, w_->q8_1, stream_);
            layernorm_affine_rows(a->tmp, b.index.k_norm, b.index.k_bias, n, 128, m->hp.ln_eps, a->ik, stream_);
            if (bucket > 2048) {
                layernorm_affine_rows(w_->x, b.index.q_norm, b.index.q_bias, n, kWidth, m->hp.ln_eps, a->tmp, stream_);
                qmat_linear(b.index.q, a->tmp, a->iq, n, w_->q8_1, stream_);
                qmat_linear(b.index.weights, w_->x, a->iw, n, w_->q8_1, stream_);
            }
        }
        attention(w_->pos, max_ctx, bucket, a->q, a->k, a->v, a->iq, a->ik, a->iw,
                  kv_[b.kv_idx], attn_scratch_, a->y, stream_, n, fp8_kv, w_);
        qmat_linear(b.o, a->y, w_->update, n, w_->q8_1, stream_);
    }
    // Both dense and shared FFNs consume the post-mixer wide residual: fuse write_wide + read_wide!
    if (b.has_ffn) {
        const int width = b.is_moe ? kExpertHidden : 12288;
        write_read_wide(streams, b.mixer_write, w_->update, nullptr, b.ffn, w_->x, n, m->hp.rms_eps, stream_);
        qmat_linear(b.w1, w_->x, w_->hidden, n, w_->q8_1, stream_);
        const bool q_w2 = (b.w2.type != lamina::GgmlType::F32 &&
                           b.w2.type != lamina::GgmlType::BF16 &&
                           b.w2.type != lamina::GgmlType::F16);
        if (n == 2 && ((packed_iq(b.w2) && (width <= 4096 || b.w2.type == GgmlType::IQ3_S)) ||
                       (b.w2.soa && b.w2.type == GgmlType::Q8_0))) {
            lamina::kernels::nemo_pack_pair(w_->hidden, packed_pair, width, nullptr, true, stream_);
            lamina::kernels::nemo_pair_dense(b.w2.type, b.w2.data, packed_pair, w_->update, width, kWidth, stream_, b.w2.soa);
        } else if (n <= 8 && q_w2) {
            lamina::kernels::nemo_clamped_relu2_q8_1(w_->hidden, int64_t(width) * n, w_->q8_1, stream_);
            qmat_linear_preq(b.w2, w_->hidden, w_->q8_1, w_->update, n, stream_);
        } else if (n >= mma_min_rows && tc_ok(b.w2)) {
            lamina::kernels::nemo_tc_pack_act(w_->hidden, w_->mid, width, n, true, stream_);
            lamina::kernels::nemo_tc_dense(b.w2.type, b.w2.data, w_->mid, w_->update, width, kWidth, n, stream_, b.w2.soa);
        } else {
            clamped_relu2(w_->hidden, width * n, stream_);
            qmat_linear(b.w2, w_->hidden, w_->update, n, w_->q8_1, stream_);
        }
        if (!b.is_moe) {
            if (next_blk && next_blk->is_moe) {
                write_read_wide_pair(streams, b.ffn_write, w_->update, nullptr,
                                     next_blk->shortcut, next_blk->mixer, w_->skip, w_->x, n, m->hp.rms_eps, stream_);
            } else if (next_blk) {
                write_read_wide(streams, b.ffn_write, w_->update, nullptr,
                                next_blk->mixer, w_->x, n, m->hp.rms_eps, stream_);
            } else if (fuse_readout) {
                write_read_wide(streams, b.ffn_write, w_->update, nullptr,
                                m->readout, d_last_h_, n, m->hp.rms_eps, stream_);
            } else {
                write_wide(streams, b.ffn_write, w_->update, nullptr, n, stream_);
            }
        }
    } else {
        if (next_blk && next_blk->is_moe) {
            write_read_wide_pair(streams, b.mixer_write, w_->update, nullptr,
                                 next_blk->shortcut, next_blk->mixer, w_->skip, w_->x, n, m->hp.rms_eps, stream_);
        } else if (next_blk) {
            write_read_wide(streams, b.mixer_write, w_->update, nullptr,
                            next_blk->mixer, w_->x, n, m->hp.rms_eps, stream_);
        } else if (fuse_readout) {
            write_read_wide(streams, b.mixer_write, w_->update, nullptr,
                            m->readout, d_last_h_, n, m->hp.rms_eps, stream_);
        } else {
            write_wide(streams, b.mixer_write, w_->update, nullptr, n, stream_);
        }
    }
}

void NemoEngine::forward(const int32_t* tokens, int n, int n_logits, bool save_snapshots) {
    if (n < 1 || n > kPromptChunk || pos + n > max_ctx || (save_snapshots && n > kMaxVerify))
        throw std::runtime_error("nemochonk: invalid forward range");
    int h_pos[kPromptChunk];
    for (int i = 0; i < n; ++i) h_pos[i] = int(pos) + i;
    ck(cudaMemcpyAsync(w_->pos, h_pos, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, stream_), "pos h2d");
    ck(cudaMemcpyAsync(d_tokens_, tokens, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, stream_), "tok h2d");

    embed_tokens(d_tokens_, d_emb_buf_, n, stream_);
    embed_copy_to_streams(d_emb_buf_, w_, n, stream_);

    int bkt = 2048;
    while (bkt < int(pos) + n) bkt *= 2;
    // Only the captured decode path needs power-of-two buckets.
    if (n > 8) bkt = (int(pos) + n + 255) & ~255;
    const int bucket = std::min(bkt, max_ctx);

    for (int bi = 0; bi < kNBlocks; ++bi) run_block(bi, bucket, n, save_snapshots && n > 1);

    // Readout hidden states for all n rows (already fused into block 39 for n > kMaxVerify).
    if (n <= kMaxVerify)
        read_wide(&w_->streams[0][0], m->readout, d_last_h_, n, m->hp.rms_eps, stream_);
    if (n_logits > 0) {
        const int first = n - n_logits;
        qmat_linear(m->head, d_last_h_ + size_t(first) * kWidth, d_logits_, n_logits, w_->q8_1, stream_);
    }
    pos += n;
}

int32_t NemoEngine::sample(const lamina::kernels::SamplerParams& sp, int row, const std::vector<int32_t>& hist) {
    const int hlen = sp.penalty_last_n > 0 ? std::min<int>(256, std::min<int>(sp.penalty_last_n, int(hist.size()))) : 0;
    const bool plain_greedy = (sp.greedy || sp.temperature <= 0.f) && hlen == 0;
    if (plain_greedy && argmax_scratch_) {
        lamina::kernels::argmax_rows(d_logits_ + size_t(row) * m->hp.n_vocab, 1, m->hp.n_vocab,
                                     argmax_scratch_, d_pick_, stream_);
    } else {
        if (hlen > 0) {
            ck(cudaMemcpyAsync(d_hist_, hist.data() + (hist.size() - hlen), size_t(hlen) * sizeof(int),
                               cudaMemcpyHostToDevice, stream_), "hist h2d");
        }
        lamina::kernels::sample_tokens(d_logits_ + size_t(row) * m->hp.n_vocab, 1, m->hp.n_vocab,
                                       hlen > 0 ? d_hist_ : nullptr, hlen, sp, d_pick_, stream_, sampler_scratch_);
    }
    int32_t tok = 0;
    ck(cudaMemcpyAsync(&tok, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "pick d2h");
    ck(cudaStreamSynchronize(stream_), "sample sync");
    return tok;
}

void NemoEngine::mtp_prefill_cache(const int32_t* tokens, const float* d_h_rows, int start_pos, int n) {
    if (!use_mtp || n <= 0) return;
    const MtpWeights& mtp = m->mtp;
    const Block& b = mtp.block;
    AttentionWork& a = w_->mqa;
    for (int off = 0; off < n; off += kPromptChunk) {
        const int cur = std::min(kPromptChunk, n - off);
        int h_pos[kPromptChunk];
        for (int i = 0; i < cur; ++i) h_pos[i] = start_pos + off + i;
        ck(cudaMemcpyAsync(w_->pos, h_pos, size_t(cur) * sizeof(int), cudaMemcpyHostToDevice, stream_), "mtp pos");
        ck(cudaMemcpyAsync(d_tokens_, tokens + off, size_t(cur) * sizeof(int), cudaMemcpyHostToDevice, stream_), "mtp tok");
        embed_tokens(d_tokens_, d_emb_buf_, cur, stream_);
        mtp_pair_norm(d_emb_buf_, d_h_rows + size_t(off) * kWidth, mtp.enorm, mtp.hnorm, w_->hidden, cur, m->hp.rms_eps, stream_);
        qmat_linear(mtp.eh_proj, w_->hidden, w_->update, cur, w_->q8_1, stream_);
        rms_norm_rows(w_->update, b.mixer.norm, cur, kWidth, m->hp.rms_eps, w_->routed, stream_);
        auto mtp_tc_ok = [](const QMat& mat) {
            return (packed_iq(mat) && mat.n_in % 256 == 0) ||
                   (mat.type == GgmlType::Q8_0 && mat.n_in % 32 == 0);
        };
        if (cur >= mma_min_rows && (mtp_tc_ok(b.k) || mtp_tc_ok(b.v) || mtp_tc_ok(b.index.k))) {
            lamina::kernels::nemo_tc_pack_act(w_->routed, w_->mid, kWidth, cur, false, stream_);
            auto run_p = [&](const QMat& mat, float* out) {
                if (mtp_tc_ok(mat)) lamina::kernels::nemo_tc_dense(mat.type, mat.data, w_->mid, out, kWidth, mat.n_out, cur, stream_, mat.soa);
                else qmat_linear(mat, w_->routed, out, cur, w_->q8_1, stream_);
            };
            run_p(b.k, a.k);
            run_p(b.v, a.v);
            run_p(b.index.k, a.tmp);
        } else {
            qmat_linear(b.k, w_->routed, a.k, cur, w_->q8_1, stream_);
            qmat_linear(b.v, w_->routed, a.v, cur, w_->q8_1, stream_);
            qmat_linear(b.index.k, w_->routed, a.tmp, cur, w_->q8_1, stream_);
        }
        layernorm_affine_rows(a.tmp, b.index.k_norm, b.index.k_bias, cur, 128, m->hp.ln_eps, a.ik, stream_);
        attention_store(w_->pos, a.k, a.v, a.ik, mtp_kv_, cur, stream_, fp8_kv);
    }
}

int32_t NemoEngine::mtp_draft_one(int32_t token, const float* d_h_in, int mtp_pos, float* d_h_out,
                                  float* out_margin) {
    const MtpWeights& mtp = m->mtp;
    const Block& b = mtp.block;
    AttentionWork& a = w_->mqa;

    ck(cudaMemcpyAsync(w_->pos, &mtp_pos, sizeof(int), cudaMemcpyHostToDevice, stream_), "mtp step pos");
    ck(cudaMemcpyAsync(d_tokens_, &token, sizeof(int), cudaMemcpyHostToDevice, stream_), "mtp step tok");
    embed_tokens(d_tokens_, d_emb_buf_, 1, stream_);
    mtp_pair_norm(d_emb_buf_, d_h_in, mtp.enorm, mtp.hnorm, w_->hidden, 1, m->hp.rms_eps, stream_);
    qmat_linear(mtp.eh_proj, w_->hidden, w_->update, 1, w_->q8_1, stream_);
    // Dispatch the MTP experts from the pre-attention shortcut too.
    rms_norm_rows(w_->update, b.shortcut.norm, 1, kWidth, m->hp.rms_eps, w_->skip, stream_);
    qmat_linear(b.router, w_->skip, w_->scores, 1, w_->q8_1, stream_);
    route_topk(w_->scores, b.bias, w_->ids, w_->routing, 1,
               m->hp.expert_weights_scale, m->hp.expert_weights_norm, m->hp.router_bias_on_logits, stream_);
    qmat_linear(b.down, w_->skip, w_->latent, 1, w_->q8_1, stream_);
    ck(cudaMemcpyAsync(h_ids_, w_->ids, size_t(kTopK) * sizeof(int), cudaMemcpyDeviceToHost, stream_), "mtp ids");
    if (mtp.experts_host)
        ck(cudaMemcpyAsync(h_latent_, w_->latent, kExpertLatent * sizeof(float), cudaMemcpyDeviceToHost, stream_), "mtp lat");
    ck(cudaEventRecord(route_ready_, stream_), "mtp record route");

    rms_norm_rows(w_->update, b.mixer.norm, 1, kWidth, m->hp.rms_eps, w_->routed, stream_);
    lamina::kernels::native_quantize_q8_1(w_->routed, w_->q8_1, kWidth, 1, stream_);
    qmat_linear_preq(b.q, w_->routed, w_->q8_1, a.q, 1, stream_);
    qmat_linear_preq(b.k, w_->routed, w_->q8_1, a.k, 1, stream_);
    qmat_linear_preq(b.v, w_->routed, w_->q8_1, a.v, 1, stream_);
    qmat_linear_preq(b.index.k, w_->routed, w_->q8_1, a.tmp, 1, stream_);
    layernorm_affine_rows(a.tmp, b.index.k_norm, b.index.k_bias, 1, 128, m->hp.ln_eps, a.ik, stream_);

    int bkt = 2048;
    while (bkt <= mtp_pos) bkt *= 2;
    const int bucket = std::min(bkt, max_ctx);
    if (bucket > 2048) {
        qmat_linear_preq(b.index.weights, w_->routed, w_->q8_1, a.iw, 1, stream_);
        layernorm_affine_rows(w_->routed, b.index.q_norm, b.index.q_bias, 1, kWidth, m->hp.ln_eps, a.tmp, stream_);
        qmat_linear(b.index.q, a.tmp, a.iq, 1, w_->q8_1, stream_);
    }
    attention(w_->pos, max_ctx, bucket, a.q, a.k, a.v, a.iq, a.ik, a.iw, mtp_kv_, attn_scratch_, a.y, stream_, 1, fp8_kv);

    qmat_linear(b.o, a.y, w_->skip, 1, w_->q8_1, stream_);
    add_inplace(w_->skip, w_->update, kWidth, stream_);
    rms_norm_rows(w_->skip, b.ffn.norm, 1, kWidth, m->hp.rms_eps, w_->x, stream_);

    // Finish the shared expert while the CPU processes the routed experts.
    qmat_linear(b.w1, w_->x, w_->hidden, 1, w_->q8_1, stream_);
    if (b.w2.type != lamina::GgmlType::F32 && b.w2.type != lamina::GgmlType::BF16 && b.w2.type != lamina::GgmlType::F16) {
        lamina::kernels::nemo_clamped_relu2_q8_1(w_->hidden, kExpertHidden, w_->q8_1, stream_);
        qmat_linear_preq(b.w2, w_->hidden, w_->q8_1, w_->update, 1, stream_);
    } else {
        clamped_relu2(w_->hidden, kExpertHidden, stream_);
        qmat_linear(b.w2, w_->hidden, w_->update, 1, w_->q8_1, stream_);
    }
    run_mtp_moe(b);
    rms_norm_rows(w_->mixture, b.latent_norm, 1, kExpertLatent, m->hp.rms_eps, w_->normed, stream_);
    qmat_linear(b.up, w_->normed, w_->routed, 1, w_->q8_1, stream_);

    add_inplace(w_->update, w_->routed, kWidth, stream_);
    add_inplace(w_->update, w_->skip, kWidth, stream_);
    rms_norm_rows(w_->update, mtp.shared_head_norm, 1, kWidth, m->hp.rms_eps, d_h_out, stream_);

    // Greedy pick from MTP logits (plus optional top-2 margin for adaptive draft gating)
    qmat_linear(m->head, d_h_out, d_logits_, 1, w_->q8_1, stream_);
    if (out_margin && d_margin_) {
        lamina::kernels::nemo_argmax_margin(d_logits_, m->hp.n_vocab, d_pick_, d_margin_, stream_);
    } else if (argmax_scratch_) {
        lamina::kernels::argmax_rows(d_logits_, 1, m->hp.n_vocab, argmax_scratch_, d_pick_, stream_);
    } else {
        lamina::kernels::SamplerParams greedy{};
        greedy.greedy = true;
        greedy.temperature = 0.f;
        lamina::kernels::sample_tokens(d_logits_, 1, m->hp.n_vocab, nullptr, 0, greedy, d_pick_, stream_, sampler_scratch_);
    }
    int32_t tok = 0;
    float margin = 0.0f;
    ck(cudaMemcpyAsync(&tok, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "mtp pick");
    if (out_margin && d_margin_)
        ck(cudaMemcpyAsync(&margin, d_margin_, sizeof(float), cudaMemcpyDeviceToHost, stream_), "mtp margin");
    ck(cudaStreamSynchronize(stream_), "mtp sync");
    if (out_margin) *out_margin = margin;
    return tok;
}

void NemoEngine::commit_prefix(int kept, int total_rows) {
    if (kept < total_rows) {
        ck(cudaMemcpyAsync(state_, snapshots_ + (kept - 1), sizeof(Recurrent), cudaMemcpyDeviceToDevice, stream_), "commit state");
        pos -= (total_rows - kept);
    }
    ck(cudaMemcpyAsync(d_mtp_h_, d_last_h_ + size_t(kept - 1) * kWidth, size_t(kWidth) * sizeof(float),
                       cudaMemcpyDeviceToDevice, stream_), "commit mtp_h");
}

int NemoEngine::verify_drafts(int32_t anchor, const std::vector<int32_t>& drafts_in,
                              const lamina::kernels::SamplerParams& sp, std::vector<int32_t>& hist,
                              std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (drafts_in.size() >= kMaxVerify) throw std::runtime_error("nemochonk: too many verify drafts");
    const int n_d = int(drafts_in.size());
    const int n = 1 + n_d;
    int32_t win[kMaxVerify];
    win[0] = anchor;
    for (int i = 0; i < n_d; ++i) win[1 + i] = drafts_in[i];

    const int64_t start_pos = pos;
    forward(win, n, n, true);

    int kept = 1;
    // Penalties see at most the last 256 tokens, even on a very long prompt.
    const int tail = std::clamp(sp.penalty_last_n, 0, std::min(256, int(hist.size())));
    const bool plain_greedy = (sp.greedy || sp.temperature <= 0.f) && tail == 0;
    if (plain_greedy && argmax_scratch_) {
        int32_t picks[kMaxVerify];
        lamina::kernels::argmax_rows(d_logits_, n, m->hp.n_vocab, argmax_scratch_, d_pick_, stream_);
        ck(cudaMemcpyAsync(picks, d_pick_, size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "verify picks d2h");
        ck(cudaStreamSynchronize(stream_), "verify picks sync");
        for (int i = 0; i < n; ++i) {
            const int32_t picked = picks[i];
            out_tokens.push_back(picked);
            if (i < n_d && picked == drafts_in[i]) {
                kept = i + 2;
            } else {
                break;
            }
        }
    } else {
        std::vector<int32_t> cur_hist(hist.end() - tail, hist.end());
        for (int i = 0; i < n; ++i) {
            lamina::kernels::SamplerParams row_sp = sp;
            row_sp.counter = sp.counter + uint64_t(i);
            const int32_t picked = sample(row_sp, i, cur_hist);
            out_tokens.push_back(picked);
            cur_hist.push_back(picked);
            if (i < n_d && picked == drafts_in[i]) {
                kept = i + 2;
            } else {
                break;
            }
        }
    }

    // Refresh MTP KV cache for accepted drafts 1..(kept-1) with true target hidden states
    if (use_mtp && kept >= 2) {
        mtp_prefill_cache(win + 1, d_last_h_, int(start_pos), kept - 1);
    }
    commit_prefix(kept, n);
    return kept - 1;
}

void NemoEngine::read_logits(std::vector<float>& out, int row) {
    out.resize(m->hp.n_vocab);
    ck(cudaMemcpyAsync(out.data(), d_logits_ + size_t(row) * m->hp.n_vocab,
                       size_t(m->hp.n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_), "read logits");
    ck(cudaStreamSynchronize(stream_), "read logits sync");
}

void NemoEngine::sync_stream() {
    ck(cudaStreamSynchronize(stream_), "sync_stream");
}

bool NemoEngine::LayerPrefillBufs::ensure(int gpu0, int gpu1, int want_tok,
                                          size_t gpu0_reserve, size_t gpu1_reserve) {
    if (want_tok <= 0) return false;
    want_tok = ((want_tok + 255) / 256) * 256;
    const bool valid = (cap_tok > 0 && peer_dev == gpu1 && d0_mix && d1_mix && h_streams);
    if (valid && (cap_tok >= want_tok || capped)) return true;

    const size_t per_tok_0 = size_t(kExpertLatent / 32) * 36 +
                             size_t(kTopK) * sizeof(float) +
                             size_t(kExpertLatent) * sizeof(float);
    const size_t per_tok_1 = size_t(kExpertLatent / 32) * 36 +
                             size_t(kExpertLatent / 32) * 34 +
                             size_t(kTopK) * sizeof(float) +
                             size_t(kExpertLatent) * sizeof(float);
    const size_t per_tok_host = size_t(3) * kWidth * sizeof(float) +
                                size_t(kExpertLatent) * sizeof(float) +
                                size_t(kTopK) * sizeof(int32_t) +
                                size_t(kTopK) * sizeof(float) +
                                size_t(2) * kExpertLatent * sizeof(float);
    constexpr int mix_f16_cap = 8192;
    const size_t mix_f16_bytes = size_t(mix_f16_cap) * kExpertLatent * sizeof(uint16_t);
    const size_t str_stage_bytes = size_t(kPromptChunk) * 3 * kWidth * sizeof(float);
    const size_t fixed0 = size_t(2) * 4096 * sizeof(int32_t) + size_t(2) * sizeof(TcMoeMeta) + size_t(2) * str_stage_bytes;
    const size_t fixed1 = size_t(2) * 6144 * sizeof(int32_t) + size_t(2) * sizeof(TcMoeMeta) + mix_f16_bytes;
    const size_t fixed_host = size_t(2) * 4096 * sizeof(int32_t) + size_t(2) * sizeof(TcMoeMeta) +
                              size_t(2) * 6144 * sizeof(int32_t) + size_t(2) * sizeof(TcMoeMeta);
    constexpr size_t host_reserve = 2ULL << 30;

    int prev_dev = gpu0;
    ck(cudaGetDevice(&prev_dev), "lp ensure get dev");
    struct DevRestore {
        int dev;
        ~DevRestore() { (void) cudaSetDevice(dev); }
    } dev_restore{prev_dev};

    ck(cudaSetDevice(gpu0), "lp ensure set gpu0");
    size_t free0 = 0, total0 = 0;
    ck(cudaMemGetInfo(&free0, &total0), "lp meminfo0");
    ck(cudaSetDevice(gpu1), "lp ensure set gpu1");
    size_t free1 = 0, total1 = 0;
    ck(cudaMemGetInfo(&free1, &total1), "lp meminfo1");
    ck(cudaSetDevice(gpu0), "lp ensure restore0");

    const size_t held0 = valid ? (fixed0 + size_t(cap_tok) * per_tok_0) : 0;
    const size_t held1 = valid ? (fixed1 + size_t(cap_tok) * per_tok_1) : 0;
    const size_t held_host = valid ? (fixed_host + size_t(cap_tok) * per_tok_host) : 0;

    const size_t eff_free0 = free0 + held0;
    const size_t eff_free1 = free1 + held1;
    const size_t usable0 = eff_free0 > (gpu0_reserve + fixed0) ? (eff_free0 - gpu0_reserve - fixed0) : 0;
    const size_t usable1 = eff_free1 > (gpu1_reserve + fixed1) ? (eff_free1 - gpu1_reserve - fixed1) : 0;
    size_t max_tok = std::min(usable0 / per_tok_0, usable1 / per_tok_1);

    uint64_t avail_ram = 0;
    if (lamina::platform::available_ram(avail_ram)) {
        const size_t eff_ram = size_t(avail_ram) + held_host;
        const size_t usable_host = eff_ram > (host_reserve + fixed_host) ? (eff_ram - host_reserve - fixed_host) : 0;
        max_tok = std::min(max_tok, usable_host / per_tok_host);
    }

    const int cap = int(std::min<size_t>(size_t(want_tok), (max_tok / 1024) * 1024));
    if (valid && cap <= cap_tok) {
        capped = true;
        return true;
    }

    release(gpu0);
    if (cap < 2048) {
        std::fprintf(stderr, "lamina nemochonk: layer prefill skipped (free0=%.1fMiB free1=%.1fMiB cap=%d)\n",
                     double(eff_free0) / (1024.0 * 1024.0), double(eff_free1) / (1024.0 * 1024.0), cap);
        return false;
    }

    auto alloc_all = [&](int try_cap) -> bool {
        if (cudaHostAlloc(&h_streams, size_t(try_cap) * 3 * kWidth * sizeof(float), cudaHostAllocPortable) != cudaSuccess) return false;
        if (cudaHostAlloc(&h_latent, size_t(try_cap) * kExpertLatent * sizeof(float), cudaHostAllocPortable) != cudaSuccess) return false;
        if (cudaHostAlloc(&h_ids, size_t(try_cap) * kTopK * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) return false;
        if (cudaHostAlloc(&h_routing, size_t(try_cap) * kTopK * sizeof(float), cudaHostAllocPortable) != cudaSuccess) return false;
        if (cudaHostAlloc(&h_mix_peer, size_t(try_cap) * kExpertLatent * sizeof(float), cudaHostAllocPortable) != cudaSuccess) return false;
        h_mix_cpu = static_cast<float*>(std::malloc(size_t(try_cap) * kExpertLatent * sizeof(float)));
        if (!h_mix_cpu) return false;

        if (cudaSetDevice(gpu0) != cudaSuccess) return false;
        if (cudaMalloc(&d0_lat_tc, size_t(try_cap) * (kExpertLatent / 32) * 36) != cudaSuccess) return false;
        if (cudaMalloc(&d0_routing, size_t(try_cap) * kTopK * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d0_mix, size_t(try_cap) * kExpertLatent * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d0_str_in, str_stage_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&d0_str_out, str_stage_bytes) != cudaSuccess) return false;
        if (!h2d_st.create(cudaStreamNonBlocking) || !d2h_st.create(cudaStreamNonBlocking)) return false;
        if (!e_in_ready.create(cudaEventDisableTiming) || !e_in_free.create(cudaEventDisableTiming) ||
            !e_out_ready.create(cudaEventDisableTiming) || !e_out_free.create(cudaEventDisableTiming) ||
            !e_lat_ready.create(cudaEventDisableTiming) || !e_lat_free.create(cudaEventDisableTiming)) return false;
        for (int r = 0; r < 2; ++r) {
            if (cudaHostAlloc(&h0_slots[r], size_t(4096) * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) return false;
            if (cudaMalloc(&d0_slots[r], size_t(4096) * sizeof(int32_t)) != cudaSuccess) return false;
            if (cudaHostAlloc(&h0_meta[r], sizeof(TcMoeMeta), cudaHostAllocPortable) != cudaSuccess) return false;
            if (cudaMalloc(&d0_meta[r], sizeof(TcMoeMeta)) != cudaSuccess) return false;
            if (!e0_meta[r].create(cudaEventDisableTiming) ||
                !e0_dma[r].create(cudaEventDisableTiming) ||
                !e0_done[r].create(cudaEventDisableTiming)) return false;
        }

        peer_dev = gpu1;
        if (cudaSetDevice(gpu1) != cudaSuccess) return false;
        if (cudaMalloc(&d1_lat_tc, size_t(try_cap) * (kExpertLatent / 32) * 36) != cudaSuccess) return false;
        if (cudaMalloc(&d1_lat_fp4, size_t(try_cap) * (kExpertLatent / 32) * 34) != cudaSuccess) return false;
        if (cudaMalloc(&d1_routing, size_t(try_cap) * kTopK * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d1_mix, size_t(try_cap) * kExpertLatent * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d1_mix_f16, mix_f16_bytes) != cudaSuccess) return false;
        for (int r = 0; r < 2; ++r) {
            if (cudaHostAlloc(&h1_slots[r], size_t(6144) * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) return false;
            if (cudaMalloc(&d1_slots[r], size_t(6144) * sizeof(int32_t)) != cudaSuccess) return false;
            if (cudaHostAlloc(&h1_meta[r], sizeof(TcMoeMeta), cudaHostAllocPortable) != cudaSuccess) return false;
            if (cudaMalloc(&d1_meta[r], sizeof(TcMoeMeta)) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&e1_meta[r], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&e1_dma[r], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&e1_done[r], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaSetDevice(gpu0);
        return true;
    };

    int try_cap = cap;
    bool ok = false;
    while (try_cap >= 2048) {
        if (alloc_all(try_cap)) {
            ok = true;
            break;
        }
        (void) cudaGetLastError();
        release(gpu0);
        if (try_cap <= 2048) break;
        const int half = ((try_cap / 2) / 1024) * 1024;
        try_cap = std::max(2048, half);
    }
    if (!ok) return false;

    cap_tok = try_cap;
    capped = (cap_tok < want_tok);
    std::fprintf(stderr,
                 "lamina nemochonk: layer prefill enabled (super_chunk=%d%s, h_streams=%.1fMiB, dev0=%.1fMiB, dev1=%.1fMiB)\n",
                 cap_tok, capped ? ", capped" : "",
                 double(size_t(cap_tok) * 3 * kWidth * sizeof(float)) / (1024.0 * 1024.0),
                 double(size_t(cap_tok) * per_tok_0) / (1024.0 * 1024.0),
                 double(size_t(cap_tok) * per_tok_1 + mix_f16_bytes) / (1024.0 * 1024.0));
    return true;
}

void NemoEngine::LayerPrefillBufs::release(int gpu0) {
    if (h_streams) cudaFreeHost(h_streams);
    if (h_latent) cudaFreeHost(h_latent);
    if (h_ids) cudaFreeHost(h_ids);
    if (h_routing) cudaFreeHost(h_routing);
    if (h_mix_peer) cudaFreeHost(h_mix_peer);
    if (h_mix_cpu) std::free(h_mix_cpu);
    h_streams = h_latent = h_routing = h_mix_peer = h_mix_cpu = nullptr;
    h_ids = nullptr;

    cudaSetDevice(gpu0);
    if (d0_lat_tc) cudaFree(d0_lat_tc);
    if (d0_routing) cudaFree(d0_routing);
    if (d0_mix) cudaFree(d0_mix);
    if (d0_str_in) cudaFree(d0_str_in);
    if (d0_str_out) cudaFree(d0_str_out);
    d0_lat_tc = nullptr; d0_routing = nullptr; d0_mix = nullptr;
    d0_str_in = nullptr; d0_str_out = nullptr;
    h2d_st.reset(); d2h_st.reset();
    e_in_ready.reset(); e_in_free.reset(); e_out_ready.reset(); e_out_free.reset();
    e_lat_ready.reset(); e_lat_free.reset();
    for (int r = 0; r < 2; ++r) {
        if (h0_slots[r]) cudaFreeHost(h0_slots[r]);
        if (d0_slots[r]) cudaFree(d0_slots[r]);
        if (h0_meta[r]) cudaFreeHost(h0_meta[r]);
        if (d0_meta[r]) cudaFree(d0_meta[r]);
        h0_slots[r] = d0_slots[r] = nullptr;
        h0_meta[r] = d0_meta[r] = nullptr;
        e0_meta[r].reset(); e0_dma[r].reset(); e0_done[r].reset();
    }

    if (peer_dev >= 0) {
        cudaSetDevice(peer_dev);
        if (d1_lat_tc) cudaFree(d1_lat_tc);
        if (d1_lat_fp4) cudaFree(d1_lat_fp4);
        if (d1_routing) cudaFree(d1_routing);
        if (d1_mix) cudaFree(d1_mix);
        if (d1_mix_f16) cudaFree(d1_mix_f16);
        for (int r = 0; r < 2; ++r) {
            if (h1_slots[r]) cudaFreeHost(h1_slots[r]);
            if (d1_slots[r]) cudaFree(d1_slots[r]);
            if (h1_meta[r]) cudaFreeHost(h1_meta[r]);
            if (d1_meta[r]) cudaFree(d1_meta[r]);
            if (e1_meta[r]) cudaEventDestroy(e1_meta[r]);
            if (e1_dma[r]) cudaEventDestroy(e1_dma[r]);
            if (e1_done[r]) cudaEventDestroy(e1_done[r]);
            h1_slots[r] = d1_slots[r] = nullptr;
            h1_meta[r] = d1_meta[r] = nullptr;
            e1_meta[r] = e1_dma[r] = e1_done[r] = nullptr;
        }
        d1_lat_tc = nullptr; d1_lat_fp4 = nullptr; d1_routing = nullptr; d1_mix = nullptr; d1_mix_f16 = nullptr;
        peer_dev = -1;
    }
    cudaSetDevice(gpu0);
    cap_tok = 0;
    capped = false;
}

void NemoEngine::preallocate() {
    const char* pa = std::getenv("LAMINA_NEMO_PREALLOC");
    if (!pa || std::strcmp(pa, "1") != 0) return;
    const char* lp = std::getenv("LAMINA_NEMO_LAYER_PREFILL");
    if (!lp || std::strcmp(lp, "1") != 0) return;
    if (!m || peer_.dev < 0 || !m->gpu_experts_soa || !m->pinned_experts.get()) return;
    for (int i = 0; i < kMoeLayers; ++i)
        if (!is_mxfp4_pair(m->moe[i])) return;

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    int prev_dev = m->gpu0;
    ck(cudaGetDevice(&prev_dev), "prealloc get dev");
    struct DevRestore {
        int dev;
        ~DevRestore() { (void) cudaSetDevice(dev); }
    } dev_restore{prev_dev};

    ck(cudaSetDevice(m->gpu0), "prealloc set gpu0");

    // Reserve cold stages before peer MTP cache so MTP cache cannot starve peer_cold_.
    bool cold_ok = cold_.init(m->moe[0].blob_bytes, true, 32);
    if (cold_ok && !cold_.compute) cold_ok = cold_.compute.create(cudaStreamNonBlocking);
    const bool peer_cold_ok = peer_cold_.init(peer_.dev, m->moe[0].blob_bytes, true);

    // Reserve peer MTP cache only when supported like production; keep borrow deferred until normal use.
    const MtpWeights& mtp = m->mtp;
    if (use_mtp && mtp.present && mtp.experts_host && m->pinned_mtp.get() && mtp.expert_bytes > 0 &&
        lamina::kernels::nemo_grouped_supported(mtp.up_type, mtp.down_type)) {
        (void) mtp_cache_.init(peer_.dev, mtp.expert_bytes, peer_cold_.attempted);
    }

    const int want_cap = std::min({configured_super_chunk(), 32768, max_ctx});
    if (cold_ok && peer_cold_ok && want_cap > kPromptChunk) {
        (void) layer_bufs_.ensure(m->gpu0, peer_.dev, want_cap, 96ull << 20, 64ull << 20);
    }

    ck(cudaSetDevice(prev_dev), "prealloc restore dev");
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::fprintf(stderr,
                 "lamina nemochonk: prealloc done in %.1f ms "
                 "(cold0=%d cold1=%d mtp_cache=%d super_chunk=%d/%d%s)\n",
                 ms,
                 cold_ok ? cold_.cap_experts : 0,
                 peer_cold_ok ? peer_cold_.cap_experts : 0,
                 mtp_cache_.dev_buf ? mtp_cache_.owned_cap : 0,
                 layer_bufs_.cap_tok, want_cap,
                 layer_bufs_.capped ? " capped" : "");
}

bool NemoEngine::forward_prompt_layered(const int32_t* tokens, int n, bool want_logits, bool fill_mtp_cache,
                                        int super_chunk, const LayerCkpt* ckpts, int n_ckpts) {
    const char* en = std::getenv("LAMINA_NEMO_LAYER_PREFILL");
    if (!en || std::strcmp(en, "1") != 0) return false;
    if (n <= kPromptChunk || pos + n > max_ctx) return false;
    if (peer_.dev < 0 || !m->gpu_experts_soa || !m->pinned_experts.get()) return false;
    for (int i = 0; i < kMoeLayers; ++i)
        if (!is_mxfp4_pair(m->moe[i])) return false;

    int want_sc = super_chunk > 0 ? super_chunk : configured_super_chunk();
    want_sc = std::min(want_sc, ((n + 255) / 256) * 256);

    const bool prof = [] {
        const char* p = std::getenv("LAMINA_NEMO_LAYER_PROF");
        return p && std::strcmp(p, "1") == 0;
    }();
    int min_rows = 1;
    if (const char* mr = std::getenv("LAMINA_NEMO_LAYER_MIN_ROWS"); mr && *mr)
        min_rows = std::max(1, std::atoi(mr));
    int gpu0_pct = 50;
    if (const char* gp = std::getenv("LAMINA_NEMO_LAYER_GPU0_PCT"); gp && *gp)
        gpu0_pct = std::clamp(std::atoi(gp), 0, 100);
    const bool use_cpu_tail = (min_rows > 1);

    // Ensure cold stages exist before measuring headroom for LayerPrefillBufs.
    ck(cudaSetDevice(m->gpu0), "lp set gpu0");
    if (!cold_.init(m->moe[0].blob_bytes, true, 32)) return false;
    if (!cold_.compute && !cold_.compute.create(cudaStreamNonBlocking)) return false;
    if (!peer_cold_.init(peer_.dev, m->moe[0].blob_bytes, true)) return false;
    return_mtp_cache_borrow();
    if (peer_cold_.in_use) {
        ck(cudaSetDevice(peer_.dev), "lp wait peer cold");
        ck(cudaStreamWaitEvent(peer_.stream, peer_cold_.compute_done, 0), "lp peer cold wait");
        peer_cold_.in_use = false;
        ck(cudaSetDevice(m->gpu0), "lp restore gpu0");
    }

    const int want_cap = std::min(want_sc, std::max(2048, ((n + 1023) / 1024) * 1024));
    if (!layer_bufs_.ensure(m->gpu0, peer_.dev, want_cap, 96ull << 20, 64ull << 20)) return false;
    const int sc_cap = std::min(layer_bufs_.cap_tok, want_sc);
    bool use_fp4_pf = false;
    if (const char* fp = std::getenv("LAMINA_NEMO_FP4_PREFILL"); fp && std::strcmp(fp, "1") == 0 && peer_fp4_) {
        ck(cudaSetDevice(peer_.dev), "lp fp4pf probe");
        use_fp4_pf = lamina::kernels::nemo_mxf4_fp4x2_available() && layer_bufs_.d1_lat_fp4 != nullptr;
        ck(cudaSetDevice(m->gpu0), "lp fp4pf restore");
    }
    int peer_overlap_p = 0;
    if (const char* po = std::getenv("LAMINA_NEMO_PEER_OVERLAP"); po && *po)
        peer_overlap_p = std::max(0, std::atoi(po));
    const bool peer_overlap_verify = [] {
        const char* pv = std::getenv("LAMINA_NEMO_PEER_VERIFY");
        return pv && std::strcmp(pv, "1") == 0;
    }();
    lamina::core::Event e_peer_panel[2];
    if (peer_overlap_p > 0 && use_fp4_pf) {
        if (!e_peer_panel[0].create(cudaEventDisableTiming) ||
            !e_peer_panel[1].create(cudaEventDisableTiming)) {
            peer_overlap_p = 0;
        }
    }

    // Locate all MoE block indices once.
    int moe_blocks[kMoeLayers];
    int n_moe_blk = 0;
    for (int bi = 0; bi < kNBlocks; ++bi)
        if (m->blocks[bi].is_moe) moe_blocks[n_moe_blk++] = bi;
    if (n_moe_blk != kMoeLayers) return false;

    int g0_half_cap = std::min(8, cold_.cap_experts / 2);
    int g1_half_cap = std::min(8, peer_cold_.cap_experts / 2);
    if (const char* v = std::getenv("LAMINA_NEMO_LAYER_G0_CAP"); v && *v)
        g0_half_cap = std::clamp(std::atoi(v), 1, cold_.cap_experts / 2);
    if (const char* v = std::getenv("LAMINA_NEMO_LAYER_G1_CAP"); v && *v)
        g1_half_cap = std::clamp(std::atoi(v), 1, peer_cold_.cap_experts / 2);
    if (g0_half_cap < 1 || g1_half_cap < 1) return false;

    int g0_max_rows = 1536;
    int g1_max_rows = 1536;
    if (const char* v = std::getenv("LAMINA_NEMO_LAYER_G0_ROWS"); v && *v)
        g0_max_rows = std::clamp((std::atoi(v) / 32) * 32, 256, 2048);
    if (const char* v = std::getenv("LAMINA_NEMO_LAYER_G1_ROWS"); v && *v)
        g1_max_rows = std::clamp((std::atoi(v) / 32) * 32, 256, 3072);
    constexpr int g0_half_rows = 2048;
    constexpr int g1_half_rows = 3072;
    const int g0_blob_stride = cold_.cap_experts / 2;
    const int g1_blob_stride = peer_cold_.cap_experts / 2;
    constexpr size_t g0_hid_bytes_half = size_t(g0_half_rows) * (kExpertHidden / 32) * 36;
    constexpr size_t meta_aligned_cold = (sizeof(ColdTcWork<ColdStage::max_rows, ColdStage::max_tiles>) + 255) & ~size_t(255);
    constexpr size_t hid_bytes_cold = size_t(ColdStage::max_rows) * (kExpertHidden / 32) * 36;
    constexpr size_t blobs_off_cold = meta_aligned_cold + ((hid_bytes_cold + 255) & ~size_t(255));
    uint8_t* g0_dev_base = static_cast<uint8_t*>(cold_.device.get());
    uint8_t* g0_hid_base = g0_dev_base + meta_aligned_cold;
    uint8_t* g0_blobs_base = g0_dev_base + blobs_off_cold;
    float* g0_out_base = d0_scatter_src_;   // 10240 * 768 floats >= 2 * 2048 * 768 floats

    using Clock = std::chrono::steady_clock;
    double ms_pro = 0.0, ms_moe = 0.0, ms_epi = 0.0, ms_pack = 0.0, ms_reduce = 0.0, ms_cpu = 0.0;
    double ms_w0 = 0.0, ms_w1 = 0.0, ms_launch = 0.0;
    double ms_d2h_sync = 0.0, ms_pro_kern = 0.0;
    double ms_pe_up = 0.0, ms_pe_inw = 0.0, ms_pe_add = 0.0, ms_pe_nm = 0.0, ms_pe_rt = 0.0, ms_pe_mx = 0.0, ms_pe_outw = 0.0, ms_pe_d2h = 0.0;
    cudaEvent_t pe[9]{};
    if (prof) {
        ck(cudaSetDevice(m->gpu0), "lp pe set");
        for (int i = 0; i < 9; ++i) ck(cudaEventCreate(&pe[i]), "lp pe create");
    }
    auto pe_dt = [](cudaEvent_t a, cudaEvent_t b) -> double {
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        return double(ms);
    };
    long long tot_g0_exp = 0, tot_g1_exp = 0, tot_c0_exp = 0, tot_c1_exp = 0, tot_cpu_exp = 0, tot_cpu_rows = 0;
    double tot_stream_gb = 0.0;

    auto ms_diff = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // Reusable flat counting-sort buffers for expert grouping (avoids 512x vector churn per layer).
    std::vector<int32_t> flat_slots(size_t(sc_cap) * kTopK);
    std::vector<int32_t> flat_toks(size_t(sc_cap) * kTopK);

    for (int sp = 0; sp < n; sp += sc_cap) {
        const int S = std::min(sc_cap, n - sp);
        const int64_t base_pos = pos;
        std::vector<int> sub_off, sub_len, sub_ckpt;
        int ck_cur = 0;
        while (ck_cur < n_ckpts && ckpts[ck_cur].rel_end <= sp) ++ck_cur;
        for (int o = 0; o < S; ) {
            int cur = std::min(kPromptChunk, S - o);
            int hit_ckpt = -1;
            if (ck_cur < n_ckpts && ckpts[ck_cur].rel_end <= sp + o + cur) {
                cur = ckpts[ck_cur].rel_end - (sp + o);
                hit_ckpt = ck_cur++;
            }
            sub_off.push_back(o);
            sub_len.push_back(cur);
            sub_ckpt.push_back(hit_ckpt);
            o += cur;
        }
        const int K = int(sub_off.size());

        auto save_gdp_ckpt = [&](int bi, int s) {
            const int ci = sub_ckpt[s];
            if (ci < 0 || !ckpts || !ckpts[ci].host) return;
            const Block& b = m->blocks[bi];
            if (!b.is_gdp) return;
            auto* rec = static_cast<Recurrent*>(ckpts[ci].host);
            ck(cudaMemcpyAsync(&rec->layers[b.gdp_idx], &state_->layers[b.gdp_idx],
                               sizeof(DeltaState), cudaMemcpyDeviceToHost, stream_), "lp ckpt gdp");
        };

        auto upload_sub_pos = [&](int s) {
            const int len = sub_len[s];
            const int64_t ps = base_pos + sub_off[s];
            int h_pos[kPromptChunk];
            for (int i = 0; i < len; ++i) h_pos[i] = int(ps) + i;
            ck(cudaMemcpyAsync(w_->pos, h_pos, size_t(len) * sizeof(int), cudaMemcpyHostToDevice, stream_), "lp pos");
            int bkt = (int(ps) + len + 255) & ~255;
            return std::min(bkt, max_ctx);
        };

        auto run_moe_prologue = [&](int bi, int s, int bucket, bool overlap_d2h) {
            const Block& b = m->blocks[bi];
            const int len = sub_len[s];
            const int off = sub_off[s];
            if (prof) cudaEventRecord(pe[3], stream_);
            if (overlap_d2h && s > 0)
                ck(cudaStreamWaitEvent(stream_, layer_bufs_.e_lat_free.get(), 0), "lp wait lat free");
            read_wide_pair(&w_->streams[0][0], b.shortcut, b.mixer, w_->skip, w_->x, len, m->hp.rms_eps, stream_);
            qmat_linear(b.router, w_->skip, w_->scores, len, w_->q8_1, stream_);
            route_topk(w_->scores, b.bias, w_->ids, w_->routing, len,
                       m->hp.expert_weights_scale, m->hp.expert_weights_norm, m->hp.router_bias_on_logits, stream_);
            qmat_linear(b.down, w_->skip, w_->latent, len, w_->q8_1, stream_);
            lamina::kernels::nemo_tc_pack_act_slice(w_->latent, layer_bufs_.d0_lat_tc,
                                                    kExpertLatent, len, off, S, false, stream_);
            if (overlap_d2h) {
                // Offload ids/routing/latent D2H to d2h_st so stream_ starts run_mixer immediately.
                ck(cudaEventRecord(layer_bufs_.e_lat_ready.get(), stream_), "lp lat ready");
                ck(cudaStreamWaitEvent(layer_bufs_.d2h_st.get(), layer_bufs_.e_lat_ready.get(), 0), "lp d2h wait lat");
                ck(cudaMemcpyAsync(layer_bufs_.h_ids + size_t(off) * kTopK, w_->ids,
                                   size_t(len) * kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, layer_bufs_.d2h_st.get()), "lp ids d2h");
                ck(cudaMemcpyAsync(layer_bufs_.h_routing + size_t(off) * kTopK, w_->routing,
                                   size_t(len) * kTopK * sizeof(float), cudaMemcpyDeviceToHost, layer_bufs_.d2h_st.get()), "lp rtg d2h");
                ck(cudaMemcpyAsync(layer_bufs_.h_latent + size_t(off) * kExpertLatent, w_->latent,
                                   size_t(len) * kExpertLatent * sizeof(float), cudaMemcpyDeviceToHost, layer_bufs_.d2h_st.get()), "lp lat d2h");
                ck(cudaEventRecord(layer_bufs_.e_lat_free.get(), layer_bufs_.d2h_st.get()), "lp lat free");
            } else {
                ck(cudaMemcpyAsync(layer_bufs_.h_ids + size_t(off) * kTopK, w_->ids,
                                   size_t(len) * kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "lp ids d2h");
                ck(cudaMemcpyAsync(layer_bufs_.h_routing + size_t(off) * kTopK, w_->routing,
                                   size_t(len) * kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_), "lp rtg d2h");
                ck(cudaMemcpyAsync(layer_bufs_.h_latent + size_t(off) * kExpertLatent, w_->latent,
                                   size_t(len) * kExpertLatent * sizeof(float), cudaMemcpyDeviceToHost, stream_), "lp lat d2h");
            }
            if (prof) cudaEventRecord(pe[4], stream_);
            run_mixer(b, bucket, len, false, /*skip_mixer_read=*/true, nullptr, false);
            write_wide(&w_->streams[0][0], b.ffn_write, w_->update, nullptr, len, stream_);
            if (prof) cudaEventRecord(pe[5], stream_);
            const size_t str_bytes = size_t(len) * 3 * kWidth * sizeof(float);
            if (overlap_d2h) {
                if (s > 0) ck(cudaStreamWaitEvent(stream_, layer_bufs_.e_out_free.get(), 0), "lp wait out free");
                if (prof) cudaEventRecord(pe[6], stream_);
                ck(cudaMemcpyAsync(layer_bufs_.d0_str_out, w_->streams, str_bytes,
                                   cudaMemcpyDeviceToDevice, stream_), "lp str out d2d");
                ck(cudaEventRecord(layer_bufs_.e_out_ready.get(), stream_), "lp out ready");
                ck(cudaStreamWaitEvent(layer_bufs_.d2h_st.get(), layer_bufs_.e_out_ready.get(), 0), "lp d2h wait");
                ck(cudaMemcpyAsync(layer_bufs_.h_streams + size_t(off) * 3 * kWidth, layer_bufs_.d0_str_out,
                                   str_bytes, cudaMemcpyDeviceToHost, layer_bufs_.d2h_st.get()), "lp str d2h");
                ck(cudaEventRecord(layer_bufs_.e_out_free.get(), layer_bufs_.d2h_st.get()), "lp out free");
            } else {
                if (prof) cudaEventRecord(pe[6], stream_);
                ck(cudaMemcpyAsync(layer_bufs_.h_streams + size_t(off) * 3 * kWidth, w_->streams,
                                   str_bytes, cudaMemcpyDeviceToHost, stream_), "lp str d2h");
            }
            if (prof) cudaEventRecord(pe[7], stream_);
            tot_stream_gb += double(str_bytes) / 1e9;
        };

        auto run_moe_epilogue = [&](int bi, int s, bool overlap_h2d) {
            const Block& b = m->blocks[bi];
            const int len = sub_len[s];
            const int off = sub_off[s];
            const size_t str_bytes = size_t(len) * 3 * kWidth * sizeof(float);
            if (prof) cudaEventRecord(pe[0], stream_);
            // Compute b.up while H2D for sub-chunk s completes on h2d_st.
            rms_norm_rows(layer_bufs_.d0_mix + size_t(off) * kExpertLatent, b.latent_norm,
                          len, kExpertLatent, m->hp.rms_eps, w_->normed, stream_);
            qmat_linear(b.up, w_->normed, w_->routed, len, w_->q8_1, stream_);
            if (prof) cudaEventRecord(pe[1], stream_);
            if (overlap_h2d) {
                ck(cudaStreamWaitEvent(stream_, layer_bufs_.e_in_ready.get(), 0), "lp wait in ready");
                if (prof) cudaEventRecord(pe[2], stream_);
                ck(cudaMemcpyAsync(w_->streams, layer_bufs_.d0_str_in, str_bytes,
                                   cudaMemcpyDeviceToDevice, stream_), "lp str in d2d");
                ck(cudaEventRecord(layer_bufs_.e_in_free.get(), stream_), "lp in free");
                if (s + 1 < K) {
                    const size_t nbytes = size_t(sub_len[s + 1]) * 3 * kWidth * sizeof(float);
                    ck(cudaStreamWaitEvent(layer_bufs_.h2d_st.get(), layer_bufs_.e_in_free.get(), 0), "lp h2d wait");
                    ck(cudaMemcpyAsync(layer_bufs_.d0_str_in,
                                       layer_bufs_.h_streams + size_t(sub_off[s + 1]) * 3 * kWidth,
                                       nbytes, cudaMemcpyHostToDevice, layer_bufs_.h2d_st.get()), "lp str h2d next");
                    ck(cudaEventRecord(layer_bufs_.e_in_ready.get(), layer_bufs_.h2d_st.get()), "lp in ready next");
                }
            } else {
                if (prof) cudaEventRecord(pe[2], stream_);
                ck(cudaMemcpyAsync(w_->streams, layer_bufs_.h_streams + size_t(off) * 3 * kWidth,
                                   str_bytes, cudaMemcpyHostToDevice, stream_), "lp str h2d");
            }
            tot_stream_gb += double(str_bytes) / 1e9;
            add_wide_routed(&w_->streams[0][0], b.ffn_write.w, w_->routed, len, stream_);
        };

        auto prefetch_first_stream = [&] {
            const size_t b0 = size_t(sub_len[0]) * 3 * kWidth * sizeof(float);
            ck(cudaMemcpyAsync(layer_bufs_.d0_str_in, layer_bufs_.h_streams,
                               b0, cudaMemcpyHostToDevice, layer_bufs_.h2d_st.get()), "lp str h2d 0");
            ck(cudaEventRecord(layer_bufs_.e_in_ready.get(), layer_bufs_.h2d_st.get()), "lp in ready 0");
        };

        const bool use_peer_overlap = (peer_overlap_p > 0 && use_fp4_pf && K > peer_overlap_p);
        for (int mi = 0; mi < n_moe_blk; ++mi) {
            const int cur_bi = moe_blocks[mi];
            const int prev_end = (mi == 0) ? 0 : (moe_blocks[mi - 1] + 1);
            const ExpertLayer& el = m->moe[mi];
            bool u1[2] = {false, false};
            int s1 = 0;
            struct FlatGrp {
                int expert;
                int begin;
                int count;
            };
            struct BatchJob {
                bool is_cold;
                int exp_cnt;
                int n_tiles;
                int n_rows;
                std::vector<const uint8_t*> blobs;
                struct TEntry {
                    const uint8_t* w;
                    int row_off;
                    int count;
                };
                std::vector<TEntry> tiles;
                std::vector<int32_t> toks;
                std::vector<int32_t> slots;
            };

            auto build_jobs = [&](const std::vector<FlatGrp>& groups, bool is_cold, int max_exp, int max_rows) {
                std::vector<BatchJob> jobs;
                BatchJob cur{};
                cur.is_cold = is_cold;
                auto flush = [&] {
                    if (cur.n_rows > 0) {
                        jobs.push_back(std::move(cur));
                        cur = BatchJob{};
                        cur.is_cold = is_cold;
                    }
                };
                for (const auto& grp : groups) {
                    const int rows = grp.count;
                    const int32_t* gslots = flat_slots.data() + grp.begin;
                    const int32_t* gtoks = flat_toks.data() + grp.begin;
                    if (!is_cold) {
                        const uint8_t* wptr = el.ptr[grp.expert];
                        for (int off = 0; off < rows; off += 32) {
                            const int cnt = std::min(32, rows - off);
                            if (cur.n_rows + cnt > max_rows || cur.n_tiles + 1 > TcMoeMeta::max_tiles) flush();
                            cur.tiles.push_back({wptr, cur.n_rows, cnt});
                            cur.toks.insert(cur.toks.end(), gtoks + off, gtoks + off + cnt);
                            cur.slots.insert(cur.slots.end(), gslots + off, gslots + off + cnt);
                            cur.n_rows += cnt;
                            ++cur.n_tiles;
                        }
                    } else {
                        int off = 0;
                        while (off < rows) {
                            const int avail_rows = max_rows - cur.n_rows;
                            if (avail_rows < 32 || cur.exp_cnt >= max_exp ||
                                cur.n_tiles + 1 > TcMoeMeta::max_tiles) {
                                flush();
                            }
                            const int take = std::min(rows - off, ((max_rows - cur.n_rows) / 32) * 32);
                            const int blob_idx = int(cur.blobs.size());
                            cur.blobs.push_back(el.ptr[grp.expert]);
                            for (int j0 = 0; j0 < take; j0 += 32) {
                                const int cnt = std::min(32, take - j0);
                                cur.tiles.push_back({reinterpret_cast<const uint8_t*>(size_t(blob_idx)), cur.n_rows, cnt});
                                cur.toks.insert(cur.toks.end(), gtoks + off + j0, gtoks + off + j0 + cnt);
                                cur.slots.insert(cur.slots.end(), gslots + off + j0, gslots + off + j0 + cnt);
                                cur.n_rows += cnt;
                                ++cur.n_tiles;
                            }
                            ++cur.exp_cnt;
                            off += take;
                            if (off < rows) flush();
                        }
                    }
                }
                flush();
                return jobs;
            };

            auto launch_g1 = [&](const BatchJob& jb) {
                const int r = s1;
                s1 ^= 1;
                ck(cudaSetDevice(peer_.dev), "lp lg1 set");
                if (u1[r]) ck(cudaEventSynchronize(layer_bufs_.e1_meta[r]), "lp lg1 meta sync");
                TcMoeMeta* hm = layer_bufs_.h1_meta[r];
                TcMoeMeta* dm = layer_bufs_.d1_meta[r];
                uint8_t* dw_slot = peer_cold_.dev_blobs + size_t(r) * g1_blob_stride * el.blob_bytes;
                constexpr size_t g1_hid_bytes_half = size_t(g1_half_rows) * (kExpertHidden / 32) * 36;
                uint8_t* dhid = peer_.d1_tc_hid + size_t(r) * g1_hid_bytes_half;
                float* dout = peer_.d1_out + size_t(r) * g1_half_rows * kExpertLatent;
                int nt_use = 0;
                for (int i = 0; i < jb.n_tiles; ++i) {
                    const uint8_t* wptr = jb.is_cold
                        ? (dw_slot + reinterpret_cast<size_t>(jb.tiles[i].w) * el.blob_bytes)
                        : jb.tiles[i].w;
                    if (use_fp4_pf && nt_use > 0 && hm->up[nt_use - 1].w == wptr &&
                        hm->up[nt_use - 1].count == 32 && jb.tiles[i].count <= 32 &&
                        hm->up[nt_use - 1].row_off + 32 == jb.tiles[i].row_off) {
                        hm->up[nt_use - 1].count += jb.tiles[i].count;
                        hm->down[nt_use - 1].count += jb.tiles[i].count;
                    } else {
                        hm->up[nt_use] = {wptr, jb.tiles[i].row_off, jb.tiles[i].count};
                        hm->down[nt_use] = {wptr + el.down_off, jb.tiles[i].row_off, jb.tiles[i].count};
                        ++nt_use;
                    }
                }
                std::memcpy(hm->toks, jb.toks.data(), size_t(jb.n_rows) * sizeof(int32_t));
                for (int i = 0; i < jb.n_rows; ++i) hm->dsts[i] = i;
                std::memcpy(layer_bufs_.h1_slots[r], jb.slots.data(), size_t(jb.n_rows) * sizeof(int32_t));

                cudaStream_t dma_st = peer_cold_.stream;
                cudaStream_t cmp_st = peer_.stream;
                if (u1[r]) ck(cudaStreamWaitEvent(dma_st, layer_bufs_.e1_done[r], 0), "lp lg1 wait done");
                ck(cudaMemcpyAsync(dm->up, hm->up, size_t(nt_use) * sizeof(lamina::kernels::NemoTcMoETile),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg1 up");
                ck(cudaMemcpyAsync(dm->down, hm->down, size_t(nt_use) * sizeof(lamina::kernels::NemoTcMoETile),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg1 dn");
                ck(cudaMemcpyAsync(dm->toks, hm->toks, size_t(jb.n_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg1 tok");
                ck(cudaMemcpyAsync(dm->dsts, hm->dsts, size_t(jb.n_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg1 dst");
                ck(cudaMemcpyAsync(layer_bufs_.d1_slots[r], layer_bufs_.h1_slots[r],
                                   size_t(jb.n_rows) * sizeof(int32_t), cudaMemcpyHostToDevice, dma_st), "lp lg1 slot");
                ck(cudaEventRecord(layer_bufs_.e1_meta[r], dma_st), "lp lg1 emeta");
                if (jb.is_cold) {
                    for (int i = 0; i < jb.exp_cnt; ++i)
                        ck(cudaMemcpyAsync(dw_slot + size_t(i) * el.blob_bytes, jb.blobs[i], el.blob_bytes,
                                           cudaMemcpyHostToDevice, dma_st), "lp lg1 blob");
                }
                ck(cudaEventRecord(layer_bufs_.e1_dma[r], dma_st), "lp lg1 edma");
                ck(cudaStreamWaitEvent(cmp_st, layer_bufs_.e1_dma[r], 0), "lp lg1 cmp wait");
                if (jb.is_cold)
                    lamina::kernels::nemo_repack_mxfp4_experts_inplace(dw_slot, jb.exp_cnt, el.down_off, el.blob_bytes, cmp_st);
                if (use_fp4_pf) {
                    lamina::kernels::nemo_tc_moe_up_mxfp4_fp4x2(dm->up, nt_use, dm->toks, layer_bufs_.d1_lat_fp4, S,
                                                                dhid, jb.n_rows, cmp_st);
                    lamina::kernels::nemo_tc_moe_down_mxfp4_fp4x2(dm->down, nt_use, dm->dsts, dhid, jb.n_rows,
                                                                  dout, cmp_st);
                } else {
                    lamina::kernels::nemo_tc_moe_up_mxfp4(dm->up, nt_use, dm->toks, layer_bufs_.d1_lat_tc, S,
                                                          dhid, jb.n_rows, cmp_st, true);
                    lamina::kernels::nemo_tc_moe_down_mxfp4(dm->down, nt_use, dm->dsts, dhid, jb.n_rows,
                                                            dout, cmp_st, true);
                }
                accum_weighted_rows_f32(dout, layer_bufs_.d1_slots[r], layer_bufs_.d1_routing,
                                        layer_bufs_.d1_mix, kExpertLatent, jb.n_rows, cmp_st);
                ck(cudaEventRecord(layer_bufs_.e1_done[r], cmp_st), "lp lg1 edone");
                u1[r] = true;
            };

            std::vector<int> peer_ver_seen;
            std::vector<int> peer_ver_exp;
            if (use_peer_overlap && peer_overlap_verify) {
                peer_ver_seen.assign(size_t(S) * kTopK, 0);
                peer_ver_exp.assign(size_t(S) * kTopK, -1);
            }
            auto dispatch_peer_panel = [&](int p_s0, int p_s1) {
                const int p_tok_off = sub_off[p_s0];
                const int p_tok_end = sub_off[p_s1 - 1] + sub_len[p_s1 - 1];
                const int p_slot_off = p_tok_off * kTopK;
                const int p_slot_end = p_tok_end * kTopK;
                int p_cnt[kExperts]{};
                for (int slot = p_slot_off; slot < p_slot_end; ++slot) {
                    const int e = layer_bufs_.h_ids[slot];
                    if (el.home[e] == Tier::Gpu1) ++p_cnt[e];
                }
                int p_off[kExperts + 1];
                p_off[0] = 0;
                for (int e = 0; e < kExperts; ++e) p_off[e + 1] = p_off[e] + p_cnt[e];
                int p_wr[kExperts];
                std::memcpy(p_wr, p_off, sizeof(p_wr));
                for (int slot = p_slot_off; slot < p_slot_end; ++slot) {
                    const int e = layer_bufs_.h_ids[slot];
                    if (el.home[e] == Tier::Gpu1) {
                        const int dst = p_wr[e]++;
                        flat_slots[dst] = slot;
                        flat_toks[dst] = slot / kTopK;
                    }
                }
                std::vector<FlatGrp> p_g1;
                p_g1.reserve(kExperts);
                for (int e = 0; e < kExperts; ++e) {
                    if (p_cnt[e] > 0) p_g1.push_back({e, p_off[e], p_cnt[e]});
                }
                if (peer_overlap_verify) {
                    for (const auto& grp : p_g1) {
                        for (int k = grp.begin; k < grp.begin + grp.count; ++k) {
                            const int sl = flat_slots[k];
                            const int tk = flat_toks[k];
                            if (sl < p_slot_off || sl >= p_slot_end || tk != sl / kTopK ||
                                layer_bufs_.h_ids[sl] != grp.expert || el.home[grp.expert] != Tier::Gpu1) {
                                throw std::runtime_error("nemo peer overlap verify: invalid panel group entry");
                            }
                            if (++peer_ver_seen[sl] != 1) {
                                throw std::runtime_error("nemo peer overlap verify: duplicate panel slot dispatch");
                            }
                            peer_ver_exp[sl] = grp.expert;
                        }
                    }
                }
                ck(cudaSetDevice(peer_.dev), "lp po set peer");
                ck(cudaMemcpyAsync(layer_bufs_.d1_routing + size_t(p_slot_off),
                                   layer_bufs_.h_routing + size_t(p_slot_off),
                                   size_t(p_slot_end - p_slot_off) * sizeof(float),
                                   cudaMemcpyHostToDevice, peer_.stream), "lp po d1 rtg");
                for (int ps = p_s0; ps < p_s1; ++ps) {
                    const int len = sub_len[ps];
                    const int off = sub_off[ps];
                    ck(cudaMemcpyAsync(peer_.d1_latent, layer_bufs_.h_latent + size_t(off) * kExpertLatent,
                                       size_t(len) * kExpertLatent * sizeof(float), cudaMemcpyHostToDevice, peer_.stream), "lp po d1 lat");
                    lamina::kernels::nemo_tc_pack_act_slice(peer_.d1_latent, layer_bufs_.d1_lat_tc,
                                                            kExpertLatent, len, off, S, false, peer_.stream);
                }
                lamina::kernels::nemo_q8_1_soa_to_fp4x2(layer_bufs_.d1_lat_tc, S, kExpertLatent / 32,
                                                        layer_bufs_.d1_lat_fp4, peer_.stream);
                auto p_jobs = build_jobs(p_g1, false, 0, g1_half_rows);
                for (const auto& jb : p_jobs) {
                    launch_g1(jb);
                }
                ck(cudaSetDevice(m->gpu0), "lp po restore gpu0");
            };
            auto t0 = Clock::now();
            ck(cudaSetDevice(m->gpu0), "lp layer gpu0");
            if (use_peer_overlap) {
                ck(cudaSetDevice(peer_.dev), "lp po init peer");
                ck(cudaMemsetAsync(layer_bufs_.d1_mix, 0, size_t(S) * kExpertLatent * sizeof(float), peer_.stream), "lp po d1 mix0");
                ck(cudaMemsetAsync(layer_bufs_.d1_lat_tc, 0, size_t(S) * (kExpertLatent / 32) * 36, peer_.stream), "lp po d1 lat0");
                ck(cudaSetDevice(m->gpu0), "lp po init restore gpu0");
            }
            int po_cur_s0 = 0;
            bool po_has_pend = false;
            int po_pend_s0 = 0, po_pend_s1 = 0, po_pend_ev = 0;
            int po_next_ev = 0;
            if (mi > 0) {
                ck(cudaStreamSynchronize(layer_bufs_.d2h_st.get()), "lp prev d2h sync");
                prefetch_first_stream();
            }
            for (int s = 0; s < K; ++s) {
                const int len = sub_len[s];
                const int off = sub_off[s];
                const int bucket = upload_sub_pos(s);
                if (mi == 0) {
                    ck(cudaMemcpyAsync(d_tokens_, tokens + sp + off, size_t(len) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_), "lp tok h2d");
                    embed_tokens(d_tokens_, d_emb_buf_, len, stream_);
                    embed_copy_to_streams(d_emb_buf_, w_, len, stream_);
                } else {
                    run_moe_epilogue(moe_blocks[mi - 1], s, true);
                }
                if (prof) cudaEventRecord(pe[8], stream_);
                for (int bi = prev_end; bi < cur_bi; ++bi) {
                    run_mixer(m->blocks[bi], bucket, len, false, /*skip_mixer_read=*/false, nullptr, false);
                    save_gdp_ckpt(bi, s);
                }
                run_moe_prologue(cur_bi, s, bucket, true);
                save_gdp_ckpt(cur_bi, s);
                if (use_peer_overlap) {
                    if (po_has_pend) {
                        ck(cudaEventSynchronize(e_peer_panel[po_pend_ev].get()), "lp po panel sync");
                        dispatch_peer_panel(po_pend_s0, po_pend_s1);
                        po_has_pend = false;
                    }
                    if (((s + 1) % peer_overlap_p == 0) || (s == K - 1)) {
                        ck(cudaEventRecord(e_peer_panel[po_next_ev].get(), layer_bufs_.d2h_st.get()), "lp po panel rec");
                        po_pend_s0 = po_cur_s0;
                        po_pend_s1 = s + 1;
                        po_pend_ev = po_next_ev;
                        po_has_pend = true;
                        po_cur_s0 = s + 1;
                        po_next_ev ^= 1;
                    }
                }
                if (prof && mi > 0) {
                    ck(cudaEventSynchronize(pe[7]), "lp pe sync");
                    ms_pe_up += pe_dt(pe[0], pe[1]);
                    ms_pe_inw += pe_dt(pe[1], pe[2]);
                    ms_pe_add += pe_dt(pe[2], pe[8]);
                    ms_pe_nm += pe_dt(pe[8], pe[3]);
                    ms_pe_rt += pe_dt(pe[3], pe[4]);
                    ms_pe_mx += pe_dt(pe[4], pe[5]);
                    ms_pe_outw += pe_dt(pe[5], pe[6]);
                    ms_pe_d2h += pe_dt(pe[6], pe[7]);
                }
            }
            if (use_peer_overlap && po_has_pend) {
                // Final panel only needs router + latent D2H; e_lat_free signals this without waiting for residual D2H.
                ck(cudaEventSynchronize(layer_bufs_.e_lat_free.get()), "lp po last panel sync");
                dispatch_peer_panel(po_pend_s0, po_pend_s1);
                po_has_pend = false;
            }
            ck(cudaStreamSynchronize(stream_), "lp pro sync");
            auto t1a = Clock::now();
            // Only ids/routing/latent are needed by moe; the final 36 MiB h_streams D2H drains during moe.
            ck(cudaEventSynchronize(layer_bufs_.e_lat_free.get()), "lp pro lat sync");
            auto t1 = Clock::now();
            ms_pro_kern += ms_diff(t0, t1a);
            ms_d2h_sync += ms_diff(t1a, t1);
            ms_pro += ms_diff(t0, t1);

            // ---- Unified MoE phase across all S tokens for layer mi (flat counting sort) ----
            const int total_slots = S * kTopK;
            int exp_cnt[kExperts]{};
            for (int slot = 0; slot < total_slots; ++slot) {
                const int e = layer_bufs_.h_ids[slot];
                ++exp_cnt[e];
                if (!expert_counts_.empty()) ++expert_counts_[size_t(mi) * kExperts + e];
                ++lookups;
                const Tier tier = el.home[e];
                if (tier == Tier::Gpu0) ++hits_gpu0;
                else if (tier == Tier::Gpu1) ++hits_gpu1;
                else ++hits_cpu;
            }
            int exp_off[kExperts + 1];
            exp_off[0] = 0;
            for (int e = 0; e < kExperts; ++e) exp_off[e + 1] = exp_off[e] + exp_cnt[e];
            int exp_wr[kExperts];
            std::memcpy(exp_wr, exp_off, sizeof(exp_wr));
            for (int slot = 0; slot < total_slots; ++slot) {
                const int e = layer_bufs_.h_ids[slot];
                const int dst = exp_wr[e]++;
                flat_slots[dst] = slot;
                flat_toks[dst] = slot / kTopK;
            }

            std::vector<FlatGrp> g0, g1, c_all, ccpu;
            g0.reserve(kExperts);
            g1.reserve(kExperts);
            c_all.reserve(kExperts);
            for (int e = 0; e < kExperts; ++e) {
                const int cnt = exp_cnt[e];
                if (cnt == 0) continue;
                const Tier tier = el.home[e];
                if (tier == Tier::Gpu0) g0.push_back({e, exp_off[e], cnt});
                else if (tier == Tier::Gpu1) g1.push_back({e, exp_off[e], cnt});
                else if (use_cpu_tail && cnt < min_rows) ccpu.push_back({e, exp_off[e], cnt});
                else c_all.push_back({e, exp_off[e], cnt});
            }
            std::sort(c_all.begin(), c_all.end(), [](const FlatGrp& a, const FlatGrp& b) {
                return a.count > b.count;
            });
            (void) gpu0_pct;
            tot_g0_exp += int64_t(g0.size());
            tot_g1_exp += int64_t(g1.size());
            tot_cpu_exp += int64_t(ccpu.size());

            // Upload routing & zero mixture accumulators, pack latent on peer GPU 1.
            auto tp0 = Clock::now();
            ck(cudaSetDevice(m->gpu0), "lp moe set gpu0");
            ck(cudaMemcpyAsync(layer_bufs_.d0_routing, layer_bufs_.h_routing,
                               size_t(total_slots) * sizeof(float), cudaMemcpyHostToDevice, cold_.compute.get()), "lp d0 rtg");
            ck(cudaMemsetAsync(layer_bufs_.d0_mix, 0, size_t(S) * kExpertLatent * sizeof(float), cold_.compute.get()), "lp d0 mix0");

            if (!use_peer_overlap) {
                ck(cudaSetDevice(peer_.dev), "lp moe set peer");
                ck(cudaMemcpyAsync(layer_bufs_.d1_routing, layer_bufs_.h_routing,
                                   size_t(total_slots) * sizeof(float), cudaMemcpyHostToDevice, peer_.stream), "lp d1 rtg");
                ck(cudaMemsetAsync(layer_bufs_.d1_mix, 0, size_t(S) * kExpertLatent * sizeof(float), peer_.stream), "lp d1 mix0");
                for (int s = 0; s < K; ++s) {
                    const int len = sub_len[s];
                    const int off = sub_off[s];
                    ck(cudaMemcpyAsync(peer_.d1_latent, layer_bufs_.h_latent + size_t(off) * kExpertLatent,
                                       size_t(len) * kExpertLatent * sizeof(float), cudaMemcpyHostToDevice, peer_.stream), "lp d1 lat");
                    lamina::kernels::nemo_tc_pack_act_slice(peer_.d1_latent, layer_bufs_.d1_lat_tc,
                                                            kExpertLatent, len, off, S, false, peer_.stream);
                }
                if (use_fp4_pf) {
                    lamina::kernels::nemo_q8_1_soa_to_fp4x2(layer_bufs_.d1_lat_tc, S, kExpertLatent / 32,
                                                            layer_bufs_.d1_lat_fp4, peer_.stream);
                }
            } else if (peer_overlap_verify) {
                size_t g1_slots = 0;
                for (const auto& grp : g1) {
                    for (int k = grp.begin; k < grp.begin + grp.count; ++k) {
                        const int sl = flat_slots[k];
                        if (peer_ver_seen[sl] != 1 || peer_ver_exp[sl] != grp.expert) {
                            throw std::runtime_error("nemo peer overlap verify: resident slot coverage/group mismatch");
                        }
                        ++g1_slots;
                    }
                }
                size_t total_seen = 0;
                for (int v : peer_ver_seen) {
                    if (v != 0 && v != 1) {
                        throw std::runtime_error("nemo peer overlap verify: unexpected slot visit count");
                    }
                    total_seen += size_t(v);
                }
                if (total_seen != g1_slots) {
                    throw std::runtime_error("nemo peer overlap verify: total seen slots != resident g1 slots");
                }
                if (mi == 0) {
                    ck(cudaSetDevice(peer_.dev), "lp po ver set peer");
                    ck(cudaStreamSynchronize(peer_.stream), "lp po ver sync");
                    const size_t fp4_bytes = size_t(S) * (kExpertLatent / 32) * 34;
                    std::vector<uint8_t> h_fp4_panel(fp4_bytes);
                    std::vector<uint8_t> h_fp4_ref(fp4_bytes);
                    ck(cudaMemcpy(h_fp4_panel.data(), layer_bufs_.d1_lat_fp4, fp4_bytes, cudaMemcpyDeviceToHost), "lp po ver d2h panel");
                    for (int s = 0; s < K; ++s) {
                        const int len = sub_len[s];
                        const int off = sub_off[s];
                        ck(cudaMemcpyAsync(peer_.d1_latent, layer_bufs_.h_latent + size_t(off) * kExpertLatent,
                                           size_t(len) * kExpertLatent * sizeof(float), cudaMemcpyHostToDevice, peer_.stream), "lp po ver lat");
                        lamina::kernels::nemo_tc_pack_act_slice(peer_.d1_latent, layer_bufs_.d1_lat_tc,
                                                                kExpertLatent, len, off, S, false, peer_.stream);
                    }
                    lamina::kernels::nemo_q8_1_soa_to_fp4x2(layer_bufs_.d1_lat_tc, S, kExpertLatent / 32,
                                                            layer_bufs_.d1_lat_fp4, peer_.stream);
                    ck(cudaStreamSynchronize(peer_.stream), "lp po ver ref sync");
                    ck(cudaMemcpy(h_fp4_ref.data(), layer_bufs_.d1_lat_fp4, fp4_bytes, cudaMemcpyDeviceToHost), "lp po ver d2h ref");
                    if (std::memcmp(h_fp4_panel.data(), h_fp4_ref.data(), fp4_bytes) != 0) {
                        size_t diff_i = 0;
                        while (diff_i < fp4_bytes && h_fp4_panel[diff_i] == h_fp4_ref[diff_i]) ++diff_i;
                        throw std::runtime_error("nemo peer overlap verify: fp4 byte mismatch at offset " + std::to_string(diff_i));
                    }
                    std::fprintf(stderr, "[nemo-peer-verify] layer=%d sp=%d S=%d K=%d P=%d slots=%zu fp4_bytes=%zu OK\n",
                                 mi, sp, S, K, peer_overlap_p, g1_slots, fp4_bytes);
                    ck(cudaSetDevice(m->gpu0), "lp po ver restore gpu0");
                }
            }
            auto tp1 = Clock::now();
            ms_pack += ms_diff(tp0, tp1);

            auto jobs0_res = build_jobs(g0, false, 0, g0_half_rows);
            auto jobs1_res = use_peer_overlap ? std::vector<BatchJob>{} : build_jobs(g1, false, 0, g1_half_rows);
            size_t c_idx = 0;
            int c_row_off = 0;
    bool use_fp16_mix = true;
    if (const char* fm = std::getenv("LAMINA_NEMO_FP16_MIX"); fm && std::strcmp(fm, "0") == 0)
        use_fp16_mix = false;
    use_fp16_mix = use_fp16_mix && layer_bufs_.d1_mix_f16 != nullptr;
    bool use_tail_taper = true;
    if (const char* tt = std::getenv("LAMINA_NEMO_TAIL_TAPER"); tt && std::strcmp(tt, "0") == 0)
        use_tail_taper = false;
    auto pop_cold_job = [&](int max_exp, int max_rows, long long& exp_counter) -> BatchJob {
                BatchJob cur{};
                cur.is_cold = true;
                int eff_max_exp = max_exp;
                int eff_max_rows = max_rows;
                if (use_tail_taper) {
                    const int rem_exps = int(c_all.size() - c_idx);
                    if (rem_exps > 0 && rem_exps <= 2 * max_exp) {
                        eff_max_exp = std::max(1, std::min(max_exp, (rem_exps + 1) / 2));
                        if (rem_exps <= 8) eff_max_rows = std::min(max_rows, 512);
                    }
                }
                while (c_idx < c_all.size()) {
                    const auto& grp = c_all[c_idx];
                    const int rows = grp.count;
                    const int32_t* gslots = flat_slots.data() + grp.begin;
                    const int32_t* gtoks = flat_toks.data() + grp.begin;
                    const int rem = rows - c_row_off;
                    const int avail_rows = eff_max_rows - cur.n_rows;
                    if (cur.exp_cnt >= eff_max_exp || avail_rows < 32 || cur.n_tiles + 1 > TcMoeMeta::max_tiles) break;
                    const int take = std::min(rem, (avail_rows / 32) * 32);
                    if (take < rem && cur.n_rows > 0) break;
                    const int blob_idx = int(cur.blobs.size());
                    cur.blobs.push_back(el.ptr[grp.expert]);
                    for (int j0 = 0; j0 < take; j0 += 32) {
                        const int cnt = std::min(32, take - j0);
                        cur.tiles.push_back({reinterpret_cast<const uint8_t*>(size_t(blob_idx)), cur.n_rows, cnt});
                        cur.toks.insert(cur.toks.end(), gtoks + c_row_off + j0, gtoks + c_row_off + j0 + cnt);
                        cur.slots.insert(cur.slots.end(), gslots + c_row_off + j0, gslots + c_row_off + j0 + cnt);
                        cur.n_rows += cnt;
                        ++cur.n_tiles;
                    }
                    ++cur.exp_cnt;
                    ++exp_counter;
                    c_row_off += take;
                    if (c_row_off >= rows) {
                        ++c_idx;
                        c_row_off = 0;
                    } else {
                        break;
                    }
                }
                return cur;
            };

            // Launch helper for one GPU's 2-slot double-buffered ring.
            bool u0[2] = {false, false};
            int s0 = 0;

            auto launch_g0 = [&](const BatchJob& jb) {
                const int r = s0;
                s0 ^= 1;
                ck(cudaSetDevice(m->gpu0), "lp lg0 set");
                if (u0[r]) ck(cudaEventSynchronize(layer_bufs_.e0_meta[r].get()), "lp lg0 meta sync");
                TcMoeMeta* hm = layer_bufs_.h0_meta[r];
                TcMoeMeta* dm = layer_bufs_.d0_meta[r];
                uint8_t* dw_slot = g0_blobs_base + size_t(r) * g0_blob_stride * el.blob_bytes;
                uint8_t* dhid = g0_hid_base + size_t(r) * g0_hid_bytes_half;
                float* dout = g0_out_base + size_t(r) * g0_half_rows * kExpertLatent;
                for (int i = 0; i < jb.n_tiles; ++i) {
                    const uint8_t* wptr = jb.is_cold
                        ? (dw_slot + reinterpret_cast<size_t>(jb.tiles[i].w) * el.blob_bytes)
                        : jb.tiles[i].w;
                    hm->up[i] = {wptr, jb.tiles[i].row_off, jb.tiles[i].count};
                    hm->down[i] = {wptr + el.down_off, jb.tiles[i].row_off, jb.tiles[i].count};
                }
                std::memcpy(hm->toks, jb.toks.data(), size_t(jb.n_rows) * sizeof(int32_t));
                for (int i = 0; i < jb.n_rows; ++i) hm->dsts[i] = i;
                std::memcpy(layer_bufs_.h0_slots[r], jb.slots.data(), size_t(jb.n_rows) * sizeof(int32_t));

                cudaStream_t dma_st = cold_.stream.get();
                cudaStream_t cmp_st = cold_.compute.get();
                if (u0[r]) ck(cudaStreamWaitEvent(dma_st, layer_bufs_.e0_done[r].get(), 0), "lp lg0 wait done");
                ck(cudaMemcpyAsync(dm->up, hm->up, size_t(jb.n_tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg0 up");
                ck(cudaMemcpyAsync(dm->down, hm->down, size_t(jb.n_tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg0 dn");
                ck(cudaMemcpyAsync(dm->toks, hm->toks, size_t(jb.n_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg0 tok");
                ck(cudaMemcpyAsync(dm->dsts, hm->dsts, size_t(jb.n_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, dma_st), "lp lg0 dst");
                ck(cudaMemcpyAsync(layer_bufs_.d0_slots[r], layer_bufs_.h0_slots[r],
                                   size_t(jb.n_rows) * sizeof(int32_t), cudaMemcpyHostToDevice, dma_st), "lp lg0 slot");
                ck(cudaEventRecord(layer_bufs_.e0_meta[r].get(), dma_st), "lp lg0 emeta");
                if (jb.is_cold) {
                    for (int i = 0; i < jb.exp_cnt; ++i)
                        ck(cudaMemcpyAsync(dw_slot + size_t(i) * el.blob_bytes, jb.blobs[i], el.blob_bytes,
                                           cudaMemcpyHostToDevice, dma_st), "lp lg0 blob");
                }
                ck(cudaEventRecord(layer_bufs_.e0_dma[r].get(), dma_st), "lp lg0 edma");
                ck(cudaStreamWaitEvent(cmp_st, layer_bufs_.e0_dma[r].get(), 0), "lp lg0 cmp wait");
                if (jb.is_cold)
                    lamina::kernels::nemo_repack_mxfp4_experts_inplace(dw_slot, jb.exp_cnt, el.down_off, el.blob_bytes, cmp_st);
                lamina::kernels::nemo_tc_moe_up_mxfp4(dm->up, jb.n_tiles, dm->toks, layer_bufs_.d0_lat_tc, S,
                                                      dhid, jb.n_rows, cmp_st, true);
                lamina::kernels::nemo_tc_moe_down_mxfp4(dm->down, jb.n_tiles, dm->dsts, dhid, jb.n_rows,
                                                        dout, cmp_st, true);
                accum_weighted_rows_f32(dout, layer_bufs_.d0_slots[r], layer_bufs_.d0_routing,
                                        layer_bufs_.d0_mix, kExpertLatent, jb.n_rows, cmp_st);
                ck(cudaEventRecord(layer_bufs_.e0_done[r].get(), cmp_st), "lp lg0 edone");
                u0[r] = true;
            };

            // Overlap tiny CPU tail (experts with < min_rows) across worker threads while thread 0
            // feeds GPU 0 and GPU 1's dynamic cold queues via non-blocking cudaEventQuery polling.
            auto tl0 = Clock::now();
            auto feed_gpus = [&] {
                size_t i0 = 0, i1 = 0;
                while (i0 < jobs0_res.size() || i1 < jobs1_res.size() || c_idx < c_all.size()) {
                    const bool need0 = (i0 < jobs0_res.size() || c_idx < c_all.size());
                    const bool need1 = (i1 < jobs1_res.size() || c_idx < c_all.size());
                    bool rdy0 = false, rdy1 = false;
                    if (need0) {
                        ck(cudaSetDevice(m->gpu0), "lp q0 set");
                        rdy0 = !u0[s0] || (cudaEventQuery(layer_bufs_.e0_meta[s0].get()) == cudaSuccess);
                    }
                    if (need1) {
                        ck(cudaSetDevice(peer_.dev), "lp q1 set");
                        rdy1 = !u1[s1] || (cudaEventQuery(layer_bufs_.e1_meta[s1]) == cudaSuccess);
                    }
                    if (rdy0) {
                        if (i0 < jobs0_res.size()) {
                            launch_g0(jobs0_res[i0++]);
                        } else if (c_idx < c_all.size()) {
                            BatchJob jb = pop_cold_job(g0_half_cap, g0_max_rows, tot_c0_exp);
                            if (jb.n_rows > 0) launch_g0(jb);
                        }
                    }
                    if (rdy1) {
                        if (i1 < jobs1_res.size()) {
                            launch_g1(jobs1_res[i1++]);
                        } else if (c_idx < c_all.size()) {
                            BatchJob jb = pop_cold_job(g1_half_cap, g1_max_rows, tot_c1_exp);
                            if (jb.n_rows > 0) launch_g1(jb);
                        }
                    }
                }
            };

            bool has_cpu_out = false;
            std::vector<CpuBatch> cbatches;
            std::vector<int> cslots;
            std::vector<float> c_out;
            int out_idx = 0;
            if (!ccpu.empty()) {
                cbatches.reserve(ccpu.size());
                const size_t in_bytes = ggml_row_size(ggml_type(el.up_act_cpu), kExpertLatent);
                const size_t hid_bytes = ggml_row_size(ggml_type(el.down_act_cpu), kExpertHidden);
                cpu_inputs_.resize(size_t(S) * in_bytes);
                std::vector<uint8_t> tok_ready(S, 0);
                for (const auto& grp : ccpu) {
                    const int32_t* gslots = flat_slots.data() + grp.begin;
                    const int32_t* gtoks = flat_toks.data() + grp.begin;
                    for (int off = 0; off < grp.count; off += 4) {
                        const int cnt = std::min(4, grp.count - off);
                        CpuBatch cb{el.ptr[grp.expert], cnt, {}, out_idx};
                        for (int k = 0; k < cnt; ++k) {
                            const int tok = gtoks[off + k];
                            cb.tokens[k] = tok;
                            cslots.push_back(gslots[off + k]);
                            if (!tok_ready[tok]) {
                                cpu_quant_row(el.up_act_cpu, layer_bufs_.h_latent + size_t(tok) * kExpertLatent,
                                              kExpertLatent, cpu_inputs_.data() + size_t(tok) * in_bytes);
                                tok_ready[tok] = 1;
                            }
                        }
                        cbatches.push_back(cb);
                        out_idx += cnt;
                    }
                }
                tot_cpu_rows += out_idx;
                c_out.resize(size_t(out_idx) * kExpertLatent);
                bool prefill_avx2 = false;
#if defined(__x86_64__) || defined(_M_X64)
                static const bool has_avx512 = lamina::kernels::cpu::cpu_avx512_ok();
                static const bool has_avx2 = lamina::kernels::cpu::cpu_avx2_ok();
                if (has_avx2 && !has_avx512) {
                    const char* v = std::getenv("LAMINA_NEMO_PREFILL_AVX2");
                    prefill_avx2 = v && std::strcmp(v, "1") == 0;
                }
#endif
                pool_->parallel_for(int(cbatches.size()), [&](int bi, int) {
                    const CpuBatch& cb = cbatches[bi];
                    float mid[4][kExpertHidden];
                    uint8_t hq_buf[4 * 4608];
                    const void* acts[4]{};
                    float* mids[4]{};
                    const void* hqs[4]{};
                    float* outs[4]{};
                    for (int k = 0; k < cb.rows; ++k) {
                        acts[k] = cpu_inputs_.data() + size_t(cb.tokens[k]) * in_bytes;
                        mids[k] = mid[k];
                    }
                    cpu_dot_rows(el.up_type, cb.weights, el.up_row, kExpertLatent, acts, cb.rows, mids, 0, kExpertHidden,
                                 false, prefill_avx2);
                    for (int k = 0; k < cb.rows; ++k) {
                        for (int j = 0; j < kExpertHidden; ++j) mid[k][j] = cpu_clamped_relu2(mid[k][j]);
                        cpu_quant_row(el.down_act_cpu, mid[k], kExpertHidden, hq_buf + size_t(k) * hid_bytes);
                        hqs[k] = hq_buf + size_t(k) * hid_bytes;
                        outs[k] = c_out.data() + size_t(cb.first + k) * kExpertLatent;
                    }
                    cpu_dot_rows(el.down_type, cb.weights + el.down_off, el.down_row, kExpertHidden,
                                 hqs, cb.rows, outs, 0, kExpertLatent, false, prefill_avx2);
                }, feed_gpus);
                has_cpu_out = true;
            } else {
                feed_gpus();
            }
            auto tl1 = Clock::now();
            ms_launch += ms_diff(tl0, tl1);

            // Reduce GPU1 (+ CPU) mixture into GPU0's d0_mix.
            auto tr0 = Clock::now();
            ck(cudaSetDevice(peer_.dev), "lp red peer");
            if (use_fp16_mix) {
                constexpr int mix_f16_cap = 8192;
                auto* h16 = reinterpret_cast<uint16_t*>(layer_bufs_.h_mix_peer);
                for (int off = 0; off < S; off += mix_f16_cap) {
                    const int cur = std::min(mix_f16_cap, S - off);
                    f32_to_f16_rows(layer_bufs_.d1_mix + size_t(off) * kExpertLatent,
                                    layer_bufs_.d1_mix_f16, cur * kExpertLatent, peer_.stream);
                    ck(cudaMemcpyAsync(h16 + size_t(off) * kExpertLatent, layer_bufs_.d1_mix_f16,
                                       size_t(cur) * kExpertLatent * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, peer_.stream),
                       "lp d1 mix f16 d2h");
                }
            } else {
                ck(cudaMemcpyAsync(layer_bufs_.h_mix_peer, layer_bufs_.d1_mix,
                                   size_t(S) * kExpertLatent * sizeof(float), cudaMemcpyDeviceToHost, peer_.stream),
                   "lp d1 mix d2h");
            }
            ck(cudaStreamSynchronize(peer_.stream), "lp red peer sync");
            auto tw1 = Clock::now();
            ms_w1 += ms_diff(tr0, tw1);
            auto tc0 = Clock::now();
            if (has_cpu_out && !use_fp16_mix) {
                for (int r = 0; r < out_idx; ++r) {
                    const int sl = cslots[r];
                    const int tok = sl / kTopK;
                    const float w = layer_bufs_.h_routing[sl];
                    float* dst = layer_bufs_.h_mix_peer + size_t(tok) * kExpertLatent;
                    const float* src = c_out.data() + size_t(r) * kExpertLatent;
                    for (int c = 0; c < kExpertLatent; ++c) dst[c] += w * src[c];
                }
            }
            auto tc1 = Clock::now();
            ms_cpu += ms_diff(tc0, tc1);
            auto tw0a = Clock::now();
            ck(cudaSetDevice(m->gpu0), "lp red gpu0");
            ck(cudaStreamSynchronize(cold_.compute.get()), "lp red cmp0 sync");
            auto tw0b = Clock::now();
            ms_w0 += ms_diff(tw0a, tw0b);
            // Reuse w_->partial (10240 * 768 floats) as staging for adding peer(+cpu) into d0_mix.
            constexpr int stage_rows = kPromptChunk * kTopK;
            if (use_fp16_mix) {
                const auto* h16 = reinterpret_cast<const uint16_t*>(layer_bufs_.h_mix_peer);
                auto* d16 = reinterpret_cast<uint16_t*>(w_->partial);
                for (int off = 0; off < S; off += stage_rows) {
                    const int cur = std::min(stage_rows, S - off);
                    ck(cudaMemcpyAsync(d16, h16 + size_t(off) * kExpertLatent,
                                       size_t(cur) * kExpertLatent * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_),
                       "lp mix f16 h2d");
                    add_f16_to_f32_inplace(layer_bufs_.d0_mix + size_t(off) * kExpertLatent, d16,
                                           cur * kExpertLatent, stream_);
                }
                if (has_cpu_out && out_idx > 0) {
                    // Sparse CPU tail rows (~45 rows/layer): accumulate directly into d0_mix in FP32.
                    const int chunk_max = std::min(out_idx, 4096);
                    for (int r0 = 0; r0 < out_idx; r0 += chunk_max) {
                        const int cur = std::min(chunk_max, out_idx - r0);
                        std::memcpy(layer_bufs_.h0_slots[0], cslots.data() + r0, size_t(cur) * sizeof(int32_t));
                        ck(cudaMemcpyAsync(layer_bufs_.d0_slots[0], layer_bufs_.h0_slots[0],
                                           size_t(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "lp cpu slots");
                        ck(cudaMemcpyAsync(w_->partial, c_out.data() + size_t(r0) * kExpertLatent,
                                           size_t(cur) * kExpertLatent * sizeof(float), cudaMemcpyHostToDevice, stream_), "lp cpu out");
                        accum_weighted_rows_f32(w_->partial, layer_bufs_.d0_slots[0], layer_bufs_.d0_routing,
                                                layer_bufs_.d0_mix, kExpertLatent, cur, stream_);
                        ck(cudaStreamSynchronize(stream_), "lp cpu tail sync");
                    }
                }
            } else {
                for (int off = 0; off < S; off += stage_rows) {
                    const int cur = std::min(stage_rows, S - off);
                    ck(cudaMemcpyAsync(w_->partial, layer_bufs_.h_mix_peer + size_t(off) * kExpertLatent,
                                       size_t(cur) * kExpertLatent * sizeof(float), cudaMemcpyHostToDevice, stream_), "lp mix h2d");
                    add_inplace(layer_bufs_.d0_mix + size_t(off) * kExpertLatent, w_->partial,
                                cur * kExpertLatent, stream_);
                }
            }
            auto tr1 = Clock::now();
            ms_reduce += ms_diff(tr0, tr1);
            ms_moe += ms_diff(t1, tr1);
        }

        // ---- Final epilogue: last MoE epilogue + trailing dense blocks + readout + head + MTP ----
        auto te0 = Clock::now();
        ck(cudaSetDevice(m->gpu0), "lp epi set gpu0");
        const int last_moe = moe_blocks[n_moe_blk - 1];
        ck(cudaStreamSynchronize(layer_bufs_.d2h_st.get()), "lp epi d2h sync");
        prefetch_first_stream();
        for (int s = 0; s < K; ++s) {
            const int len = sub_len[s];
            const int off = sub_off[s];
            const int bucket = upload_sub_pos(s);
            run_moe_epilogue(last_moe, s, true);
            for (int bi = last_moe + 1; bi < kNBlocks; ++bi) {
                const bool fuse_ro = (bi == kNBlocks - 1);
                run_mixer(m->blocks[bi], bucket, len, false, /*skip_mixer_read=*/false, nullptr, fuse_ro);
                save_gdp_ckpt(bi, s);
            }
            const bool is_last_sub = (sp + off + len == n);
            if (is_last_sub && want_logits) {
                qmat_linear(m->head, d_last_h_ + size_t(len - 1) * kWidth, d_logits_, 1, w_->q8_1, stream_);
            }
            const int ci = sub_ckpt[s];
            if (ci >= 0 && ckpts && ckpts[ci].host) {
                uint8_t* dst = static_cast<uint8_t*>(ckpts[ci].host) + sizeof(Recurrent);
                if (use_mtp)
                    ck(cudaMemcpyAsync(dst, d_last_h_ + size_t(len - 1) * kWidth,
                                       size_t(kWidth) * sizeof(float), cudaMemcpyDeviceToHost, stream_), "lp ckpt h");
                if (ckpts[ci].is_end)
                    ck(cudaMemcpyAsync(dst + size_t(kWidth) * sizeof(float), d_logits_,
                                       size_t(kVocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_), "lp ckpt lg");
            }
            if (fill_mtp_cache && use_mtp) {
                const int pairs = is_last_sub ? (len - 1) : len;
                if (pairs > 0)
                    mtp_prefill_cache(tokens + sp + off + 1, d_last_h_, int(base_pos + off), pairs);
                if (is_last_sub) remember_prompt_hidden(len - 1);
            }
        }
        ck(cudaStreamSynchronize(stream_), "lp epi sync");
        pos = base_pos + S;
        auto te1 = Clock::now();
        ms_epi += ms_diff(te0, te1);
    }

    if (prof) {
        std::fprintf(stderr,
                     "[LAYER_PROF] n=%d sc=%d pro=%.1fms(st=%.1f,d2h=%.1f) moe=%.1fms(pack=%.1f,launch=%.1f,cpu=%.1f,w1=%.1f,w0=%.1f,red=%.1f) epi=%.1fms "
                     "exp(g0=%lld,g1=%lld,c0=%lld,c1=%lld,cpu=%lld,cpu_r=%lld) str_gb=%.2f\n"
                     "[PRO_BREAK] up=%.1f inw=%.1f add=%.1f nm=%.1f rt=%.1f mx=%.1f outw=%.1f d2d=%.1f\n",
                     n, sc_cap, ms_pro, ms_pro_kern, ms_d2h_sync, ms_moe, ms_pack, ms_launch, ms_cpu, ms_w1, ms_w0, ms_reduce, ms_epi,
                     tot_g0_exp, tot_g1_exp, tot_c0_exp, tot_c1_exp, tot_cpu_exp, tot_cpu_rows,
                     tot_stream_gb,
                     ms_pe_up, ms_pe_inw, ms_pe_add, ms_pe_nm, ms_pe_rt, ms_pe_mx, ms_pe_outw, ms_pe_d2h);
        ck(cudaSetDevice(m->gpu0), "lp pe destroy set");
        for (int i = 0; i < 9; ++i) cudaEventDestroy(pe[i]);
    }
    return true;
}

}   // namespace lamina::nemochonk
