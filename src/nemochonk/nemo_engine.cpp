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

#include "ggml-cpu.h"
#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

void cpu_dot_rows(int w_type, const uint8_t* w, size_t row_bytes, int n_in,
                  const void* const* acts, int nt, float* const* outs, int r0, int r1) {
    static const bool has_avx512 = lamina::kernels::cpu::cpu_avx512_ok();
    static const bool has_avx2 = lamina::kernels::cpu::cpu_avx2_ok();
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
    for (auto& row : graphs_)
        for (auto& g : row) g.exec.reset();
    mtp_cache_.release();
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
        (mat.n_in <= 4096 || mat.type == GgmlType::IQ3_S)) {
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

    // Each stripe owns whole Q8_K blocks, so activation quantization can
    // finish on the worker that produced the values, before a single barrier.
    const int jobs = int(cpu_batches_.size());
    int stripes = 1;
    // A decode miss is on the critical path. Give each worker multiple
    // stripes to balance the tail, but keep large prefill jobs independent.
    const int tasks = (n <= kMaxVerify && pool_->size() > 1 ? 8 : 1) * pool_->size();
    while (stripes < 16 && stripes * jobs < tasks) stripes *= 2;
    auto up = [&](int task, int) {
        const auto& batch = cpu_batches_[task / stripes];
        const int step = kExpertHidden / stripes;
        const int r0 = (task % stripes) * step;
        float mid[4][kExpertHidden];
        const void* acts[4]{};
        float* mids[4]{};
        for (int i = 0; i < batch.rows; ++i) {
            acts[i] = cpu_inputs_.data() + batch.tokens[i] * in_bytes;
            mids[i] = mid[i];
        }
        cpu_dot_rows(el.up_type, batch.weights, el.up_row, kExpertLatent, acts, batch.rows, mids, r0, r0 + step);
        for (int i = 0; i < batch.rows; ++i) {
            float* x = mid[i] + r0;
            for (int j = 0; j < step; ++j) x[j] = cpu_clamped_relu2(x[j]);
            cpu_quant_row(el.down_act_cpu, x, step,
                          cpu_hidden_.data() + (batch.first + i) * hid_bytes + (task % stripes) * (hid_bytes / stripes));
        }
    };
    auto down = [&](int task, int) {
        const auto& batch = cpu_batches_[task / stripes];
        const int step = kExpertLatent / stripes;
        const int r0 = (task % stripes) * step;
        const void* hqs[4]{};
        float* outs[4]{};
        for (int i = 0; i < batch.rows; ++i) {
            hqs[i] = cpu_hidden_.data() + (batch.first + i) * hid_bytes;
            outs[i] = h_scatter_src_ + (dst_offset + batch.first + i) * kExpertLatent;
        }
        cpu_dot_rows(el.down_type, batch.weights + el.down_off, el.down_row, kExpertHidden,
                     hqs, batch.rows, outs, r0, r0 + step);
    };
    if (stripes == 1) {
        pool_->parallel_for(jobs, [&](int task, int tid) {
            up(task, tid);
            down(task, tid);
        }, launch);
    } else {
        pool_->parallel_for(jobs * stripes, up, launch);
        pool_->parallel_for(jobs * stripes, down);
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

bool cold_supported(const ExpertLayer& el) {
    return el.up_type == GgmlType::IQ3_XXS && el.down_type == GgmlType::IQ3_XXS;
}
}  // namespace

bool NemoEngine::ColdStage::init(size_t blob_bytes, bool direct) {
    if (attempted) return device.get() != nullptr;
    attempted = true;
    using Stage = ColdTcWork<max_rows, max_tiles>;
    constexpr size_t hid_bytes = size_t(max_rows) * (kExpertHidden / 32) * 36;
    constexpr size_t meta_aligned = (sizeof(Stage) + 255) & ~size_t(255);
    constexpr size_t blobs_off = meta_aligned + ((hid_bytes + 255) & ~size_t(255));
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "cold stage memory");
    int cap = max_experts;
    while (cap >= 32 && free < blobs_off + size_t(cap) * blob_bytes + (160ull << 20)) cap -= 16;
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
    if (gcpu.front().slots.size() < 8 || !cold_.init(el.blob_bytes, m->pinned_experts.get() != nullptr)) return {};

    auto* host = cold_.host.as<Stage>();
    auto* dev = cold_.device.as<Stage>();
    auto* dev_base = static_cast<uint8_t*>(cold_.device.get());
    auto* dev_hid = dev_base + meta_aligned;
    auto* dw = dev_base + blobs_off;
    auto* hw = static_cast<uint8_t*>(cold_.host.get()) + meta_aligned;

    int count = 0;
    for (const Group& group : gcpu) {
        const int rows = int(group.slots.size());
        if (rows < 8 || count == cold_.cap_experts || cold_rows + rows > ColdStage::max_rows) break;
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
        ++count;
    }
    if (!count) return {};
    const auto st = cold_.stream.get();
    if (m->pinned_experts.get()) {
        for (int i = 0; i < count; ++i)
            ck(cudaMemcpyAsync(dw + size_t(i) * el.blob_bytes, el.ptr[gcpu[i].expert], el.blob_bytes,
                               cudaMemcpyHostToDevice, st), "stage direct");
    } else {
        constexpr int step = 8;
        for (int first = 0; first < count; first += step) {
            const int batch = std::min(step, count - first);
            pool_->parallel_for(batch, [&](int j, int) {
                const int i = first + j;
                std::memcpy(hw + size_t(i) * el.blob_bytes, el.ptr[gcpu[i].expert], el.blob_bytes);
            });
            const size_t off = size_t(first) * el.blob_bytes;
            ck(cudaMemcpyAsync(dw + off, hw + off, size_t(batch) * el.blob_bytes, cudaMemcpyHostToDevice, st),
               "stage experts");
        }
    }
    // Repack staged cold experts in-place into Iq3Tile32 SOA on cold_.stream (3x faster TC compute!).
    lamina::kernels::nemo_repack_iq3_experts_inplace(dw, count, el.down_off, el.blob_bytes, st);
    ck(cudaMemcpyAsync(dev->up, host->up, size_t(tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                       cudaMemcpyHostToDevice, st), "cold up tiles");
    ck(cudaMemcpyAsync(dev->down, host->down, size_t(tiles) * sizeof(lamina::kernels::NemoTcMoETile),
                       cudaMemcpyHostToDevice, st), "cold dn tiles");
    ck(cudaMemcpyAsync(dev->toks, host->toks, size_t(cold_rows) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, st), "cold toks");
    ck(cudaMemcpyAsync(dev->slots, host->slots, size_t(cold_rows) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, st), "cold slots");
    ck(cudaStreamWaitEvent(st, lat_tc_ready_, 0), "cold wait lat_tc");
    lamina::kernels::nemo_tc_moe_up_iq3_xxs(dev->up, tiles, dev->toks, d0_lat_tc_, n, dev_hid, cold_rows, st, true);
    lamina::kernels::nemo_tc_moe_down_iq3_xxs(dev->down, tiles, dev->slots, dev_hid, cold_rows, w_->partial, st, true);
    ck(cudaEventRecord(cold_.done, st), "record cold done");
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
    // Leave >= 240 MiB free if MtpPeerCache hasn't initialized yet, or >= 96 MiB if it already has.
    const size_t min_headroom = 112ull << 20;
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
        const bool use_dedup = (n == 2 && el.up_type == GgmlType::IQ3_XXS && el.down_type == GgmlType::IQ3_XXS);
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
                if (use_dedup)
                    lamina::kernels::nemo_grouped_iq3_xxs_dedup(el.up_row, el.down_row, kExpertLatent, kExpertHidden,
                                                                d1, peer_.d1_lat_q8, peer_.d1_moe_hq8, peer_.d1_out,
                                                                peer_.stream, m->gpu_experts_soa);
                else
                    lamina::kernels::nemo_grouped_moe(el.up_type, el.down_type, el.up_row, el.down_row,
                                                      kExpertLatent, kExpertHidden, b1,
                                                      peer_.d1_lat_q8, peer_.d1_moe_hq8, peer_.d1_out, peer_.stream,
                                                      m->gpu_experts_soa);
                ck(cudaMemcpyAsync(h_scatter_src_, peer_.d1_out, size_t(g1_count) * kExpertLatent * sizeof(float),
                                   cudaMemcpyDeviceToHost, peer_.stream), "peer out d2h");
                ck(cudaEventRecord(peer_.done, peer_.stream), "record peer result");
                ck(cudaSetDevice(m->gpu0), "moe restore gpu0");
            }

            // Queue main GPU experts behind the shared FFN on the main stream.
            const bool has_g0 = use_dedup ? (d0.count > 0) : (b0.count > 0);
            if (has_g0) {
                lamina::kernels::native_quantize_q8_1(w_->latent, d0_lat_q8_, kExpertLatent, n, stream_);
                if (use_dedup)
                    lamina::kernels::nemo_grouped_iq3_xxs_dedup(el.up_row, el.down_row, kExpertLatent, kExpertHidden,
                                                                d0, d0_lat_q8_, d0_moe_hq8_, w_->partial, stream_,
                                                                m->gpu_experts_soa);
                else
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
    // route tiny 1..3-token tails through nemo_prompt_iq3_xxs.
    const bool grouped = el.up_type == GgmlType::IQ3_XXS && el.down_type == GgmlType::IQ3_XXS;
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
                    nemo_tc_moe_up_iq3_xxs(dmeta->up + sp.tile_off, sp.tile_cnt, dmeta->toks + sp.row_off,
                                           xtc, n, tc_hid, sp.row_cnt, st, exp_soa);
                    nemo_tc_moe_down_iq3_xxs(dmeta->down + sp.tile_off, sp.tile_cnt, dmeta->dsts + sp.row_off,
                                             tc_hid, sp.row_cnt, dst, st, exp_soa);
                }
            }

            if (has_small) {
                native_quantize_q8_1(latent, xq, kExpertLatent * n, 1, st);
                NemoExpertBatch batches[3]{};
                auto flush = [&](int bucket) {
                    auto& batch = batches[bucket];
                    if (!batch.count) return;
                    nemo_prompt_iq3_xxs(batch, 1 << bucket, true, xq, mid, st, exp_soa);
                    prompt_relu2_q8(mid, hq, batch.count, st);
                    nemo_prompt_iq3_xxs(batch, 1 << bucket, false, hq, dst, st, exp_soa);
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
            nemo_prompt_iq3_xxs(batch, 1 << bucket, true, xq, mid, st, exp_soa);
            prompt_relu2_q8(mid, hq, batch.count, st);
            nemo_prompt_iq3_xxs(batch, 1 << bucket, false, hq, dst, st, exp_soa);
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

    // GPU 1 ColdStage takes the first 96 cold experts (zero D2H/H2D round-trip, SOA TC on 3080 Ti).
    const auto staged = start_staged_experts(el, n, gcpu);

    // Overflow cold experts (>96, e.g. on code/multi prompts) spill onto GPU 0 PeerColdStage
    // so they run on RTX 5060 Ti instead of stalling CPU AVX2!
    using PeerColdWork = ColdTcWork<PeerColdStage::max_rows, PeerColdStage::max_tiles>;
    int pc_rows = 0, pc_tiles = 0;
    std::vector<int> pc_global_slots;
    if (use_f16_scatter && n >= 64 && exp_soa && peer_.dev >= 0 && !gcpu.empty() && cold_supported(el)) {
        if (gcpu.front().slots.size() >= 8 &&
            peer_cold_.init(peer_.dev, el.blob_bytes, m->pinned_experts.get() != nullptr)) {
            auto* hmeta = reinterpret_cast<PeerColdWork*>(peer_cold_.host_meta);
            auto* dmeta = reinterpret_cast<PeerColdWork*>(peer_cold_.dev_meta);
            int pcount = 0;
            for (const Group& grp : gcpu) {
                const int rows = int(grp.slots.size());
                if (rows < 8 || pcount == peer_cold_.cap_experts || pc_rows + rows > PeerColdStage::max_rows) break;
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
            if (pcount > 0) {
                ck(cudaSetDevice(peer_.dev), "peer cold set dev");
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
                ck(cudaSetDevice(m->gpu0), "peer cold restore gpu0");
                gcpu.erase(gcpu.begin(), gcpu.begin() + pcount);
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
            lamina::kernels::nemo_tc_moe_up_iq3_xxs(dmeta->up, pc_tiles, dmeta->toks,
                                                    peer_.d1_lat_tc, n, peer_.d1_tc_hid, pc_rows, peer_.stream, true);
            lamina::kernels::nemo_tc_moe_down_iq3_xxs(dmeta->down, pc_tiles, dmeta->slots,
                                                      peer_.d1_tc_hid, pc_rows,
                                                      peer_.d1_out + size_t(g1_rows) * kExpertLatent,
                                                      peer_.stream, true);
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

bool NemoEngine::MtpPeerCache::init(int peer_dev, size_t exp_bytes) {
    if (attempted) return dev_buf != nullptr;
    attempted = true;
    if (peer_dev < 0 || exp_bytes == 0) return false;
    int prev = 0;
    ck(cudaGetDevice(&prev), "mtp cache get dev");
    ck(cudaSetDevice(peer_dev), "mtp cache set peer");
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "mtp cache meminfo");
    int c = 112;
    while (c >= 32 && free < size_t(c) * exp_bytes + (264ull << 20)) c -= 16;
    if (c < 32) {
        ck(cudaSetDevice(prev), "mtp cache restore");
        return false;
    }
    if (!fill_done.create(cudaEventDisableTiming)) {
        ck(cudaSetDevice(prev), "mtp cache restore");
        return false;
    }
    if (cudaMalloc(&dev_buf, size_t(c) * exp_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        dev_buf = nullptr;
        ck(cudaSetDevice(prev), "mtp cache restore");
        return false;
    }
    if (cudaHostAlloc(&host_stage, size_t(kTopK) * exp_bytes, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(dev_buf);
        dev_buf = nullptr;
        host_stage = nullptr;
        ck(cudaSetDevice(prev), "mtp cache restore");
        return false;
    }
    dev = peer_dev;
    cap = c;
    expert_bytes = exp_bytes;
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
    if (host_stage) cudaFreeHost(host_stage);
    fill_done.reset();
    fill_pending = false;
    dev_buf = nullptr;
    host_stage = nullptr;
    cap = 0;
    dev = -1;
    cudaSetDevice(prev);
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

        const bool peer_ok = peer_.dev >= 0 &&
                             lamina::kernels::nemo_grouped_supported(mtp.up_type, mtp.down_type) &&
                             mtp_cache_.init(peer_.dev, mtp.expert_bytes);
        if (peer_ok) {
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
                    const uint8_t* blob = mtp_cache_.dev_buf + size_t(cslot) * mtp.expert_bytes;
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

            // Queue async cache fill on peer stream (overlapped with main verify step!)
            if (fill_cnt > 0) {
                if (mtp_cache_.fill_pending) {
                    ck(cudaEventSynchronize(mtp_cache_.fill_done), "mtp fill sync");
                    mtp_cache_.fill_pending = false;
                }
                ck(cudaSetDevice(peer_.dev), "mtp fill set peer");
                for (int i = 0; i < fill_cnt; ++i) {
                    std::memcpy(mtp_cache_.host_stage + size_t(i) * mtp.expert_bytes,
                                mtp.experts_host + size_t(fill_exps[i]) * mtp.expert_bytes,
                                mtp.expert_bytes);
                    ck(cudaMemcpyAsync(mtp_cache_.dev_buf + size_t(fill_slots[i]) * mtp.expert_bytes,
                                       mtp_cache_.host_stage + size_t(i) * mtp.expert_bytes,
                                       mtp.expert_bytes, cudaMemcpyHostToDevice, peer_.stream), "mtp fill h2d");
                }
                ck(cudaEventRecord(mtp_cache_.fill_done, peer_.stream), "mtp fill record");
                mtp_cache_.fill_pending = true;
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
        if (packed_iq(mat))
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
            proj_tc(b.delta.beta, w_->x, d->beta);
            proj_tc(b.delta.decay, w_->x, d->decay);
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
        if (n == 2 && packed_iq(b.w2) && (width <= 4096 || b.w2.type == GgmlType::IQ3_S)) {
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
    if (n < 1 || n > kPromptChunk || pos + n > max_ctx || (save_snapshots && n > drafts + 1))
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

}   // namespace lamina::nemochonk
