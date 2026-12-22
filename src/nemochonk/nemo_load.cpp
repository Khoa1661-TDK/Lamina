// src/nemochonk/nemo_load.cpp - GGUF loader for NemoChonk Nano (any quant: IQ3_XXS, IQ2_S/M, Q3_K, MXFP4, etc.)
// with 3-tier expert placement across GPU 0 (main), GPU 1 (peer), and CPU RAM.
#include "nemo_engine.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lamina::nemochonk {
namespace {

using Clock = std::chrono::steady_clock;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk load (") + what + "): " + cudaGetErrorString(e));
}

// Read Basalt/Lamina binary expert profile: version, n_layers, n_expert, slots, n_ranked, then (u16 layer, u16 expert) pairs.
bool read_profile(const std::string& path, int n_layers, int n_expert,
                  std::vector<std::pair<int, int>>& ranked) {
    ranked.clear();
    if (path.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[5] = {};
    if (std::fread(hdr, 4, 5, f) != 5 || hdr[1] != uint32_t(n_layers) || hdr[2] != uint32_t(n_expert)) {
        std::fclose(f);
        return false;
    }
    const uint32_t n_ranked = hdr[4];
    std::vector<uint16_t> pairs(size_t(n_ranked) * 2);
    if (std::fread(pairs.data(), 2, pairs.size(), f) != pairs.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    ranked.reserve(n_ranked);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int l = pairs[2 * i];
        const int e = pairs[2 * i + 1];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) ranked.emplace_back(l, e);
    }
    return !ranked.empty();
}

std::string find_default_profile(const std::string& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    const char* candidates[] = {
        "data/expert-profiles/nemochonk-nano-mix50.prof",
        "../data/expert-profiles/nemochonk-nano-mix50.prof",
        "lamina-v0.5.1/data/expert-profiles/nemochonk-nano-mix50.prof",
        "data/profiles/nemochonk-mix50.prof",
        "data/profiles/nemochonk-72x512.prof",
    };
    for (const char* p : candidates) {
        if (std::filesystem::exists(p)) return p;
    }
    return {};
}

}   // namespace

NemoModel::~NemoModel() {
    if (!extra_dev_allocs.empty()) {
        cudaSetDevice(gpu0);
        for (void* p : extra_dev_allocs) cudaFree(p);
    }
    if (gpu0_experts) {
        cudaSetDevice(gpu0);
        cudaFree(gpu0_experts);
    }
    if (gpu1_experts && gpu1 >= 0) {
        cudaSetDevice(gpu1);
        cudaFree(gpu1_experts);
        cudaSetDevice(gpu0);
    }
}

bool load_model(const std::string& path, NemoModel& m, int gpu0, int gpu1,
                double max_ctx, bool fp8_kv, bool want_mtp,
                double expert_vram_gib, const std::string& profile_path,
                std::string& err) {
    try {
        const auto t0 = Clock::now();
        ggml_cpu_init();
        m.gpu0 = gpu0;
        m.gpu1 = gpu1;
        ck(cudaSetDevice(gpu0), "set gpu0");

        const lamina::GgufModel gm = lamina::GgufModel::open(path);
        const lamina::GgufFile& meta = gm.meta();

        auto get_u32 = [&](const char* k, uint32_t def) -> uint32_t {
            if (const auto* v = meta.get(k)) return uint32_t(v->u);
            return def;
        };
        auto get_f32 = [&](const char* k, float def) -> float {
            if (const auto* v = meta.get(k)) return float(v->f);
            return def;
        };

        m.hp.n_vocab = int(get_u32("nemochonk.vocab_size", kVocab));
        m.hp.n_embd = int(get_u32("nemochonk.embedding_length", kWidth));
        m.hp.n_expert = int(get_u32("nemochonk.expert_count", kExperts));
        m.hp.n_expert_used = int(get_u32("nemochonk.expert_used_count", kTopK));
        m.hp.moe_latent = int(get_u32("nemochonk.moe_latent_size", kExpertLatent));
        m.hp.context_length = int(get_u32("nemochonk.context_length", 1 << 20));
        m.hp.rms_eps = get_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        m.hp.ln_eps = get_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        m.hp.expert_weights_scale = get_f32("nemochonk.expert_weights_scale", 3.16f);
        m.hp.ssm_decay_min = get_f32("nemochonk.ssm.decay_min", 0.0f);
        if (const auto* v = meta.get("nemochonk.expert_weights_norm")) m.hp.expert_weights_norm = (v->u != 0);
        if (const auto* v = meta.get("nemochonk.router.bias_space")) m.hp.router_bias_on_logits = (v->s == "logit");
        if (const auto* v = meta.get("tokenizer.ggml.eos_token_id")) m.hp.eos_id = int32_t(v->u);
        if (const auto* v = meta.get("tokenizer.ggml.bos_token_id")) m.hp.bos_id = int32_t(v->u);

        const int total_blocks = int(get_u32("nemochonk.block_count", kNBlocks));
        const int nextn = int(get_u32("nemochonk.nextn_predict_layers", 0));
        const int trunk_blocks = total_blocks - nextn;
        if (trunk_blocks != kNBlocks || m.hp.n_embd != kWidth || m.hp.n_expert != kExperts || m.hp.moe_latent != kExpertLatent) {
            err = "nemochonk: only NemoChonk Nano (40 blocks, embd=3072, 512 experts, latent=768) is supported";
            return false;
        }
        m.hp.n_blocks = trunk_blocks;

        lamina::core::GgufLoader ld(gm, m.arena0);
        std::vector<lamina::core::Upload> jobs;
        size_t dense_bytes = 0;

        auto load_mat = [&](const std::string& name) -> QMat {
            const lamina::TensorInfo* ti = nullptr;
            uint8_t* dev = ld.device_room(name, jobs, &ti);
            QMat q;
            q.data = dev;
            q.type = int(ti->type);
            q.n_in = int(ti->shape[0]);
            uint64_t rows = 1;
            for (size_t i = 1; i < ti->shape.size(); ++i) rows *= ti->shape[i];
            q.n_out = int(rows);
            q.row_bytes = ggml_row_size((ggml_type) q.type, q.n_in);
            dense_bytes += lamina::tensor_payload_bytes(*ti);
            return q;
        };

        auto load_vec = [&](const std::string& name) -> const float* {
            return ld.f32(name);
        };

        m.embedding = load_mat("token_embd.weight");
        m.head = load_mat("output.weight");
        m.readout = {load_vec("hc_head_read.weight"), load_vec("output_norm.weight")};

        int gdp_idx = 0, kv_idx = 0, moe_idx = 0;
        std::vector<int> moe_blk_id;
        for (int i = 0; i < trunk_blocks; ++i) {
            Block& b = m.blocks[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            b.mixer = {load_vec(p + "hc_attn_read.weight"), load_vec(p + "attn_norm.weight")};
            b.mixer_write = {load_vec(p + "hc_attn_write.weight"), load_vec(p + "hc_attn_mix.weight")};
            b.q = load_mat(p + "attn_q.weight");
            b.k = load_mat(p + "attn_k.weight");
            b.v = load_mat(p + "attn_v.weight");
            b.o = load_mat(p + "attn_output.weight");

            b.is_gdp = ld.has(p + "ssm_conv1d.weight");
            if (b.is_gdp) {
                b.gdp_idx = gdp_idx++;
                b.delta.gate = load_mat(p + "attn_gate.weight");
                b.delta.beta = load_mat(p + "ssm_beta.weight");
                b.delta.decay = load_mat(p + "ssm_alpha.weight");
                const float* conv_all = load_vec(p + "ssm_conv1d.weight");
                b.delta.conv_q = conv_all;
                b.delta.conv_k = conv_all + 3072 * 4;
                b.delta.conv_v = conv_all + (3072 + 9216) * 4;
                b.delta.ssm_a = load_vec(p + "ssm_a.weight");
                b.delta.dt_bias = load_vec(p + "ssm_dt.bias");
                b.delta.o_norm = load_vec(p + "ssm_norm.weight");
            } else {
                b.kv_idx = kv_idx++;
                b.index.q = load_mat(p + "indexer.attn_q_b.weight");
                b.index.k = load_mat(p + "indexer.attn_k.weight");
                b.index.weights = load_mat(p + "indexer.proj.weight");
                b.index.q_norm = load_vec(p + "indexer.q_norm.weight");
                b.index.q_bias = load_vec(p + "indexer.q_norm.bias");
                b.index.k_norm = load_vec(p + "indexer.k_norm.weight");
                b.index.k_bias = load_vec(p + "indexer.k_norm.bias");
            }

            if (ld.has(p + "ffn_norm.weight")) {
                b.has_ffn = true;
                b.ffn = {load_vec(p + "hc_ffn_read.weight"), load_vec(p + "ffn_norm.weight")};
                b.ffn_write = {load_vec(p + "hc_ffn_write.weight"), load_vec(p + "hc_ffn_mix.weight")};
                if (ld.has(p + "ffn_up_exps.weight")) {
                    b.is_moe = true;
                    b.moe_idx = moe_idx++;
                    moe_blk_id.push_back(i);
                    b.w1 = load_mat(p + "ffn_up_shexp.weight");
                    b.w2 = load_mat(p + "ffn_down_shexp.weight");
                    b.shortcut = {load_vec(p + "hc_moe_read.weight"), load_vec(p + "ffn_pre_exp_norm.weight")};
                    b.router = load_mat(p + "ffn_gate_inp.weight");
                    b.down = load_mat(p + "ffn_latent_down.weight");
                    b.up = load_mat(p + "ffn_latent_up.weight");
                    b.bias = load_vec(p + "exp_probs_b.bias");
                    b.latent_norm = load_vec(p + "ffn_routed_norm.weight");
                } else {
                    b.w1 = load_mat(p + "ffn_up.weight");
                    b.w2 = load_mat(p + "ffn_down.weight");
                }
            }
        }
        if (gdp_idx != kGdpLayers || kv_idx != kKvLayers || moe_idx != kMoeLayers) {
            err = "nemochonk: unexpected layer counts (gdp=" + std::to_string(gdp_idx) +
                  " kv=" + std::to_string(kv_idx) + " moe=" + std::to_string(moe_idx) + ")";
            return false;
        }

        const size_t trunk_bytes = dense_bytes;
        // Only the dense matrices of the optional draft block go to the main GPU.
        if (want_mtp && nextn == 1 && ld.has("blk.40.nextn.eh_proj.weight")) {
            const std::string p = "blk.40.";
            m.mtp.present = true;
            m.mtp.eh_proj = load_mat(p + "nextn.eh_proj.weight");
            m.mtp.enorm = load_vec(p + "nextn.enorm.weight");
            m.mtp.hnorm = load_vec(p + "nextn.hnorm.weight");
            m.mtp.shared_head_norm = load_vec(p + "nextn.shared_head_norm.weight");
            Block& mb = m.mtp.block;
            mb.is_gdp = false;
            mb.has_ffn = true;
            mb.is_moe = true;
            mb.mixer.norm = load_vec(p + "attn_norm.weight");
            mb.q = load_mat(p + "attn_q.weight");
            mb.k = load_mat(p + "attn_k.weight");
            mb.v = load_mat(p + "attn_v.weight");
            mb.o = load_mat(p + "attn_output.weight");
            mb.index.q = load_mat(p + "indexer.attn_q_b.weight");
            mb.index.k = load_mat(p + "indexer.attn_k.weight");
            mb.index.weights = load_mat(p + "indexer.proj.weight");
            mb.index.q_norm = load_vec(p + "indexer.q_norm.weight");
            mb.index.q_bias = load_vec(p + "indexer.q_norm.bias");
            mb.index.k_norm = load_vec(p + "indexer.k_norm.weight");
            mb.index.k_bias = load_vec(p + "indexer.k_norm.bias");
            mb.ffn.norm = load_vec(p + "ffn_norm.weight");
            mb.shortcut.norm = ld.has(p + "ffn_pre_exp_norm.weight") ? load_vec(p + "ffn_pre_exp_norm.weight") : mb.ffn.norm;
            mb.w1 = load_mat(p + "ffn_up_shexp.weight");
            mb.w2 = load_mat(p + "ffn_down_shexp.weight");
            mb.router = load_mat(p + "ffn_gate_inp.weight");
            mb.down = load_mat(p + "ffn_latent_down.weight");
            mb.up = load_mat(p + "ffn_latent_up.weight");
            mb.bias = load_vec(p + "exp_probs_b.bias");
            mb.latent_norm = load_vec(p + "ffn_routed_norm.weight");

            const lamina::TensorInfo* tu = ld.find(p + "ffn_up_exps.weight");
            const lamina::TensorInfo* td = ld.find(p + "ffn_down_exps.weight");
            m.mtp.up_type = int(tu->type);
            m.mtp.down_type = int(td->type);
            const auto* t_up_cpu = ggml_get_type_traits_cpu((ggml_type) m.mtp.up_type);
            const auto* t_dn_cpu = ggml_get_type_traits_cpu((ggml_type) m.mtp.down_type);
            m.mtp.up_act_cpu = t_up_cpu ? int(t_up_cpu->vec_dot_type) : -1;
            m.mtp.down_act_cpu = t_dn_cpu ? int(t_dn_cpu->vec_dot_type) : -1;
            m.mtp.up_bytes = size_t(kExpertHidden) * ggml_row_size((ggml_type) m.mtp.up_type, kExpertLatent);
            m.mtp.down_bytes = size_t(kExpertLatent) * ggml_row_size((ggml_type) m.mtp.down_type, kExpertHidden);
            const size_t down_off = (m.mtp.up_bytes + 255) & ~size_t(255);
            m.mtp.expert_bytes = (down_off + m.mtp.down_bytes + 255) & ~size_t(255);
        }

        std::fprintf(stderr, "lamina nemochonk: uploading %.2f GiB trunk matrices to GPU %d",
                     double(trunk_bytes) / (1ULL << 30), gpu0);
        if (m.mtp.present)
            std::fprintf(stderr, " + %.1f MiB MTP matrices (%zu MiB MTP experts in host RAM)",
                         double(dense_bytes - trunk_bytes) / (1ULL << 20), (size_t(kExperts) * m.mtp.expert_bytes) >> 20);
        std::fprintf(stderr, "...\n");
        if (!lamina::core::upload_parallel(jobs, "nemochonk dense", err)) return false;
        m.dense_bytes = dense_bytes;

        // Zero-extra-VRAM load-time SOA repack of dense IQ3_XXS / IQ2_S / IQ3_S / Q8_0 weights
        // (excluding embedding/head). Matrices whose n_out isn't a multiple of 32 (ssm_alpha=24,
        // ssm_beta=72) are zero-padded up to the next multiple of 32 (~1.2 MiB total).
        {
            std::vector<QMat*> mats;
            auto add_soa = [&](QMat& q) {
                if (!q.data || q.n_in <= 0 || q.n_out <= 0) return;
                const bool is_iq = (q.type == GgmlType::IQ3_XXS || q.type == GgmlType::IQ2_S || q.type == GgmlType::IQ3_S);
                const bool is_q8 = (q.type == GgmlType::Q8_0);
                if (is_iq && (q.n_in % 256) == 0) mats.push_back(&q);
                else if (is_q8 && (q.n_in % 32) == 0 && (q.n_out % 32) == 0) mats.push_back(&q);
            };
            for (int i = 0; i < trunk_blocks; ++i) {
                Block& b = m.blocks[i];
                add_soa(b.q); add_soa(b.k); add_soa(b.v); add_soa(b.o);
                if (b.is_gdp) { add_soa(b.delta.gate); add_soa(b.delta.beta); add_soa(b.delta.decay); }
                else { add_soa(b.index.q); add_soa(b.index.k); add_soa(b.index.weights); }
                if (b.has_ffn) {
                    add_soa(b.w1); add_soa(b.w2);
                    if (b.is_moe) { add_soa(b.router); add_soa(b.down); add_soa(b.up); }
                }
            }
            if (m.mtp.present) {
                add_soa(m.mtp.eh_proj);
                Block& mb = m.mtp.block;
                add_soa(mb.q); add_soa(mb.k); add_soa(mb.v); add_soa(mb.o);
                add_soa(mb.index.q); add_soa(mb.index.k); add_soa(mb.index.weights);
                add_soa(mb.w1); add_soa(mb.w2);
                add_soa(mb.router); add_soa(mb.down); add_soa(mb.up);
            }
            size_t max_bytes = 0;
            for (QMat* q : mats) {
                const int pad_out = (q->n_out + 31) & ~31;
                max_bytes = std::max(max_bytes, size_t(pad_out) * q->row_bytes);
            }
            if (max_bytes > 0) {
                void* tmp = nullptr;
                ck(cudaMalloc(&tmp, max_bytes), "malloc dense soa tmp");
                for (QMat* q : mats) {
                    const int pad_out = (q->n_out + 31) & ~31;
                    const size_t pad_bytes = size_t(pad_out) * q->row_bytes;
                    if (pad_out == q->n_out) {
                        lamina::kernels::nemo_repack_iq_soa(q->type, q->data, tmp, q->n_in, pad_out, nullptr, q->n_out);
                        ck(cudaMemcpy(const_cast<void*>(q->data), tmp, pad_bytes, cudaMemcpyDeviceToDevice), "copy dense soa");
                    } else {
                        void* pbuf = nullptr;
                        ck(cudaMalloc(&pbuf, pad_bytes), "malloc padded dense soa");
                        lamina::kernels::nemo_repack_iq_soa(q->type, q->data, pbuf, q->n_in, pad_out, nullptr, q->n_out);
                        m.extra_dev_allocs.push_back(pbuf);
                        q->data = pbuf;
                    }
                    q->soa = true;
                }
                ck(cudaDeviceSynchronize(), "sync dense soa");
                cudaFree(tmp);
            }
        }

        // Inspect all 28 MoE layers' expert tensor geometry
        size_t total_expert_bytes = 0;
        for (int ml = 0; ml < kMoeLayers; ++ml) {
            const std::string p = "blk." + std::to_string(moe_blk_id[ml]) + ".";
            const lamina::TensorInfo* tu = ld.find(p + "ffn_up_exps.weight");
            const lamina::TensorInfo* td = ld.find(p + "ffn_down_exps.weight");
            ExpertLayer& el = m.moe[ml];
            el.up_type = int(tu->type);
            el.down_type = int(td->type);
            const auto* t_up_cpu = ggml_get_type_traits_cpu((ggml_type) el.up_type);
            const auto* t_dn_cpu = ggml_get_type_traits_cpu((ggml_type) el.down_type);
            if (!t_up_cpu || !t_up_cpu->vec_dot || !t_dn_cpu || !t_dn_cpu->vec_dot) {
                err = "nemochonk: unsupported expert quant type";
                return false;
            }
            el.up_act_cpu = int(t_up_cpu->vec_dot_type);
            el.down_act_cpu = int(t_dn_cpu->vec_dot_type);
            el.up_row = ggml_row_size((ggml_type) el.up_type, kExpertLatent);
            el.down_row = ggml_row_size((ggml_type) el.down_type, kExpertHidden);
            el.up_bytes = size_t(kExpertHidden) * el.up_row;
            el.down_bytes = size_t(kExpertLatent) * el.down_row;
            el.down_off = (el.up_bytes + 255) & ~size_t(255);
            el.blob_bytes = (el.down_off + el.down_bytes + 255) & ~size_t(255);
            el.home.assign(kExperts, Tier::Cpu);
            el.ptr.assign(kExperts, nullptr);
            total_expert_bytes += size_t(kExperts) * el.blob_bytes;
        }

        // Compute VRAM budgets for GPU 0 and optional GPU 1
        size_t free0 = 0, tot0 = 0;
        ck(cudaMemGetInfo(&free0, &tot0), "meminfo gpu0");
        const size_t kv_row_bytes = fp8_kv ? kFp8RowBytes : (2 * 256 + 128) * 2;
        const size_t kv_total = size_t(kKvLayers + (m.mtp.present ? 1 : 0)) * size_t(max_ctx) * kv_row_bytes;
        // The wider prompt buffers use part of the former 768 MiB margin. Keep
        // the same resident experts, with space for per-row staging and graphs.
        const size_t stage = size_t(kPromptChunk) * (2 * kWidth + kTopK * kExpertLatent) * sizeof(float);
        constexpr size_t prior_reserve = (768ULL << 20) + 27076096;  // original 64-row Work and margin
        const size_t work_reserve = std::max<size_t>(sizeof(Work) + stage + (384ULL << 20), prior_reserve) +
                                    sizeof(Recurrent) * kMaxVerify +
                                    attention_scratch_bytes(int(max_ctx)) +
                                    size_t(kMaxVerify) * kVocab * 4;
        size_t avail0 = free0 > (kv_total + work_reserve) ? (free0 - kv_total - work_reserve) : 0;
        if (expert_vram_gib >= 0.0) {
            const size_t cap0 = size_t(expert_vram_gib * 1024.0 * 1024.0 * 1024.0);
            avail0 = std::min(avail0, cap0);
        }

        size_t avail1 = 0;
        if (gpu1 >= 0 && gpu1 != gpu0) {
            ck(cudaSetDevice(gpu1), "set gpu1");
            size_t free1 = 0, tot1 = 0;
            ck(cudaMemGetInfo(&free1, &tot1), "meminfo gpu1");
            // The display GPU needs room for desktop fluctuations after the
            // 64-slot MXFP4 stage and 32-slot MTP cache have both filled.
            const size_t peer_reserve = (m.moe[0].up_type == GgmlType::MXFP4 ? 928ULL : 720ULL) << 20;
            avail1 = free1 > peer_reserve ? (free1 - peer_reserve) : 0;
            ck(cudaSetDevice(gpu0), "restore gpu0");
        }

        // Build expert ranking (profile if available, else interleaved round-robin)
        std::vector<std::pair<int, int>> order;
        const std::string prof = find_default_profile(profile_path);
        if (read_profile(prof, kMoeLayers, kExperts, order)) {
            std::fprintf(stderr, "lamina nemochonk: loaded %zu expert ranks from %s\n", order.size(), prof.c_str());
        }
        std::vector<uint8_t> seen(kMoeLayers * kExperts, 0);
        std::vector<std::pair<int, int>> full_order;
        full_order.reserve(kMoeLayers * kExperts);
        for (auto [l, e] : order) {
            if (!seen[l * kExperts + e]) {
                seen[l * kExperts + e] = 1;
                full_order.emplace_back(l, e);
            }
        }
        for (int e = 0; e < kExperts; ++e)
            for (int l = 0; l < kMoeLayers; ++l)
                if (!seen[l * kExperts + e]) full_order.emplace_back(l, e);

        // Optional cap on peer (GPU 1) experts for deterministic benchmark placement.
        size_t peer_expert_cap = size_t(kMoeLayers * kExperts);
        if (const char* s = std::getenv("LAMINA_NEMO_PEER_EXPERT_CAP")) {
            if (*s != '\0') {
                size_t v = 0;
                const char* end = s + std::strlen(s);
                const auto [ptr, ec] = std::from_chars(s, end, v);
                if (ec == std::errc{} && ptr == end && v >= 1 && v <= size_t(kMoeLayers * kExperts)) {
                    peer_expert_cap = v;
                } else {
                    std::fprintf(stderr, "lamina nemochonk: ignoring invalid LAMINA_NEMO_PEER_EXPERT_CAP=%s (expected 1..%d)\n",
                                 s, kMoeLayers * kExperts);
                }
            }
        }

        // Assign hottest experts to GPU 0, next hottest to GPU 1, rest to CPU RAM
        size_t used0 = 0, used1 = 0, used_cpu = 0;
        std::vector<std::pair<int, int>> list0, list1, list_cpu;
        for (auto [l, e] : full_order) {
            const size_t sz = m.moe[l].blob_bytes;
            if (used0 + sz <= avail0) {
                m.moe[l].home[e] = Tier::Gpu0;
                used0 += sz;
                list0.emplace_back(l, e);
            } else if (list1.size() < peer_expert_cap && used1 + sz <= avail1) {
                m.moe[l].home[e] = Tier::Gpu1;
                used1 += sz;
                list1.emplace_back(l, e);
            } else {
                m.moe[l].home[e] = Tier::Cpu;
                used_cpu += sz;
                list_cpu.emplace_back(l, e);
            }
        }
        // The main GPU (sm_86, 80 SMs, 912 GB/s, 3x faster COAL MoE) also runs dense
        // layers and staged CPU experts. Keep ~60% of the hottest ranks on the fast main
        // GPU (swapping ~40% to the peer) so neither GPU stalls during prefill and decode
        // hits stay mostly local with zero PCIe hop.
        if (!order.empty() && !list1.empty()) {
            const size_t denom = 5, numer = 2;   // swap 40% of hottest ranks to peer
            size_t credit = denom / 2, tail = list1.size();
            for (auto& hot : list0) {
                credit += numer;
                if (credit < denom) continue;
                credit -= denom;
                if (tail == 0) break;
                auto& other = list1[--tail];
                const auto& a = m.moe[hot.first];
                const auto& b = m.moe[other.first];
                if (a.blob_bytes != b.blob_bytes ||
                    (a.up_type != GgmlType::IQ3_XXS && a.up_type != GgmlType::MXFP4) ||
                    a.down_type != a.up_type || b.up_type != a.up_type || b.down_type != a.up_type) continue;
                m.moe[hot.first].home[hot.second] = Tier::Gpu1;
                m.moe[other.first].home[other.second] = Tier::Gpu0;
                std::swap(hot, other);
            }
        }
        const bool stream_layers = m.moe[0].up_type == GgmlType::MXFP4;
        if (stream_layers) {
            // The dense matrices have their own storage now. Release
            // their file pages before pinning the main expert pool.
            for (size_t i = 0; i < gm.size(); ++i)
                for (const auto& t : gm.shard(i).tensors())
                    if (t.name.find("_exps.") == std::string::npos)
                        gm.shard(i).discard_pages(t);
        }
        m.n_gpu0_experts = int(list0.size());
        m.n_gpu1_experts = int(list1.size());
        m.n_cpu_experts = int(list_cpu.size());

        std::fprintf(stderr,
                     "lamina nemochonk: experts (%.2f GiB total): %d on GPU %d (%.2f GiB), %d on GPU %d (%.2f GiB), %d on CPU RAM (%.2f GiB)\n",
                     double(total_expert_bytes) / (1024.0 * 1024.0 * 1024.0),
                     m.n_gpu0_experts, gpu0, double(used0) / (1024.0 * 1024.0 * 1024.0),
                     m.n_gpu1_experts, gpu1, double(used1) / (1024.0 * 1024.0 * 1024.0),
                     m.n_cpu_experts, double(used_cpu) / (1024.0 * 1024.0 * 1024.0));

        // Allocate the 3 expert pools
        if (used0 > 0) ck(cudaMalloc(&m.gpu0_experts, used0), "malloc gpu0 experts");
        if (used1 > 0 && gpu1 >= 0) {
            ck(cudaSetDevice(gpu1), "set gpu1 alloc");
            ck(cudaMalloc(&m.gpu1_experts, used1), "malloc gpu1 experts");
            ck(cudaSetDevice(gpu0), "restore gpu0 alloc");
        }
        // Cold prompt weights can transfer directly from their permanent
        // host copy. Bound the non-pageable allocation and fall back to the
        // small staging pool on machines with less RAM or a driver limit.
        uint8_t* host_pool = nullptr;
        if (used_cpu > 0) {
#if defined(__x86_64__) || defined(_M_X64)
            uint64_t total = 0, available = 0;
            const bool is_iq3 = (m.moe[0].up_type == GgmlType::IQ3_XXS && m.moe[0].down_type == GgmlType::IQ3_XXS);
            const bool is_mxfp4 = (m.moe[0].up_type == GgmlType::MXFP4 && m.moe[0].down_type == GgmlType::MXFP4);
            const bool ram_ok =
                lamina::platform::total_ram(total) && lamina::platform::available_ram(available) &&
                (is_iq3
                     ? (used_cpu <= total / 4 && used_cpu <= available / 2)
                     : (is_mxfp4 && used_cpu <= total / 2 && available > (10ULL << 30) &&
                        used_cpu <= available - (10ULL << 30)));
            if ((is_iq3 || is_mxfp4) &&
                lamina::kernels::cpu::cpu_avx2_ok() && !lamina::kernels::cpu::cpu_avx512_ok() &&
                ram_ok && m.pinned_experts.alloc(used_cpu, cudaHostAllocDefault)) {
                host_pool = m.pinned_experts.as<uint8_t>();
                std::fprintf(stderr, "lamina nemochonk: direct host transfers for %.2f GiB of cold experts\n",
                             double(used_cpu) / (1024.0 * 1024.0 * 1024.0));
            }
#endif
            if (!host_pool) {
                m.cpu_experts.resize(used_cpu);
                host_pool = m.cpu_experts.data();
            }
        }

        auto discard_experts = [&](int block) {
            const std::string p = "blk." + std::to_string(block) + ".";
            for (const char* suffix : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                size_t shard = 0;
                if (const auto* t = gm.find(p + suffix, &shard)) gm.shard(shard).discard_pages(*t);
            }
        };
        // Interleave draft experts on the host. Pin them only within the same
        // memory budget as the trunk. The peer can then fill its cache directly.
        if (m.mtp.present) {
            const size_t bytes = size_t(kExperts) * m.mtp.expert_bytes;
            const size_t down_off = (m.mtp.up_bytes + 255) & ~size_t(255);
            uint64_t total = 0, available = 0;
            if (stream_layers && m.pinned_experts.get() && gpu1 >= 0 &&
                lamina::platform::total_ram(total) && lamina::platform::available_ram(available) &&
                used_cpu + bytes <= total / 2 && available >= bytes + (10ULL << 30))
                m.pinned_mtp.alloc(bytes, cudaHostAllocPortable);
            if (!m.pinned_mtp.get()) m.mtp_experts_host.resize(bytes);
            auto* dst = m.pinned_mtp.get() ? m.pinned_mtp.as<uint8_t>() : m.mtp_experts_host.data();
            m.mtp.experts_host = dst;
            const auto* up = ld.host("blk.40.ffn_up_exps.weight");
            const auto* dn = ld.host("blk.40.ffn_down_exps.weight");
            for (int e = 0; e < kExperts; ++e, dst += m.mtp.expert_bytes) {
                std::memcpy(dst, up + size_t(e) * m.mtp.up_bytes, m.mtp.up_bytes);
                std::memcpy(dst + down_off, dn + size_t(e) * m.mtp.down_bytes, m.mtp.down_bytes);
            }
            if (stream_layers) discard_experts(40);
        }

        // Keep the pools contiguous for in-place repacking. For MXFP4, finish
        // both uploads and the host copy one layer at a time so we read each
        // shard once even when the file cache cannot hold the full model.
        const int batches = stream_layers ? kMoeLayers : 1;
        std::vector<std::vector<lamina::core::Upload>> main_jobs(batches), peer_jobs(batches), cpu_jobs(batches);
        std::vector<const uint8_t*> host_up(kMoeLayers), host_dn(kMoeLayers);
        for (int l = 0; l < kMoeLayers; ++l) {
            const std::string p = "blk." + std::to_string(moe_blk_id[l]) + ".";
            host_up[l] = ld.host(p + "ffn_up_exps.weight");
            host_dn[l] = ld.host(p + "ffn_down_exps.weight");
        }
        auto queue = [&](auto& list, uint8_t* base, auto& uploads) {
            if (stream_layers) std::sort(list.begin(), list.end());
            size_t off = 0;
            for (auto [l, e] : list) {
                auto& el = m.moe[l];
                auto& batch = uploads[stream_layers ? l : 0];
                auto* dst = base + off;
                el.ptr[e] = dst;
                batch.push_back({dst, host_up[l] + size_t(e) * el.up_bytes, el.up_bytes});
                batch.push_back({dst + el.down_off, host_dn[l] + size_t(e) * el.down_bytes, el.down_bytes});
                off += el.blob_bytes;
            }
        };
        queue(list0, m.gpu0_experts, main_jobs);
        queue(list1, m.gpu1_experts, peer_jobs);
        queue(list_cpu, host_pool, cpu_jobs);
        CpuPool copy_pool(used_cpu ? 8 : 1);
        for (int i = 0; i < batches; ++i) {
            if (!lamina::core::upload_parallel(main_jobs[i], "nemochonk gpu0 experts", err)) return false;
            if (!peer_jobs[i].empty()) {
                ck(cudaSetDevice(gpu1), "set gpu1 upload");
                const bool ok = lamina::core::upload_parallel(peer_jobs[i], "nemochonk gpu1 experts", err);
                ck(cudaSetDevice(gpu0), "restore gpu0 upload");
                if (!ok) return false;
            }
            copy_pool.parallel_for(int(cpu_jobs[i].size()), [&](int idx, int) {
                const auto& job = cpu_jobs[i][idx];
                std::memcpy(job.dev, job.src, job.bytes);
            });
            if (stream_layers) discard_experts(moe_blk_id[i]);
        }

        // In-place zero-extra-VRAM SOA repack of all GPU-resident IQ3_XXS or MXFP4 experts on GPU 0 and GPU 1.
        const int ref_type = m.moe[0].up_type;
        const size_t ref_down_off = m.moe[0].down_off;
        const size_t ref_blob_bytes = m.moe[0].blob_bytes;
        bool all_soa_uniform = (ref_type == GgmlType::IQ3_XXS || ref_type == GgmlType::MXFP4);
        for (int ml = 0; ml < kMoeLayers && all_soa_uniform; ++ml) {
            if (m.moe[ml].up_type != ref_type || m.moe[ml].down_type != ref_type ||
                m.moe[ml].down_off != ref_down_off || m.moe[ml].blob_bytes != ref_blob_bytes) {
                all_soa_uniform = false;
            }
        }
        if (all_soa_uniform) {
            auto repack = [&](uint8_t* base, int count, void* st) {
                if (ref_type == GgmlType::MXFP4)
                    lamina::kernels::nemo_repack_mxfp4_experts_inplace(base, count, ref_down_off, ref_blob_bytes, st);
                else
                    lamina::kernels::nemo_repack_iq3_experts_inplace(base, count, ref_down_off, ref_blob_bytes, st);
            };
            if (m.n_gpu0_experts > 0) {
                repack(m.gpu0_experts, m.n_gpu0_experts, nullptr);
                ck(cudaDeviceSynchronize(), "sync gpu0 expert soa");
            }
            if (m.n_gpu1_experts > 0 && gpu1 >= 0) {
                ck(cudaSetDevice(gpu1), "set gpu1 expert soa");
                repack(m.gpu1_experts, m.n_gpu1_experts, nullptr);
                ck(cudaDeviceSynchronize(), "sync gpu1 expert soa");
                ck(cudaSetDevice(gpu0), "restore gpu0 expert soa");
            }
            m.gpu_experts_soa = true;
            std::fprintf(stderr, "lamina nemochonk: repacked %d GPU experts (%s) in-place to SOA\n",
                         m.n_gpu0_experts + m.n_gpu1_experts,
                         ref_type == GgmlType::MXFP4 ? "MXFP4" : "IQ3_XXS");
        }

        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        std::fprintf(stderr, "lamina nemochonk: loaded in %.1fs\n", sec);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}   // namespace lamina::nemochonk
