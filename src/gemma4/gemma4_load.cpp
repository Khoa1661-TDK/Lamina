// src/gemma4/gemma4_load.cpp - Gemma 4's model and drafter read from their files (gemma4_model.hpp): every matrix on
// the main GPU in its GGUF blocks, the norms as floats, the 26B-A4B's experts as native blobs; E2B's and E4B's
// per-layer inputs' table in pinned RAM.
#include "gemma4_model.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace lamina::gemma4 {

using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

namespace {

/// The shared loader with this path's matrices: a tensor's GGUF blocks on the current device (with the arena's zeroed
/// tail), their uploads queued for the load's end
struct Loader : lamina::core::GgufLoader {
    std::vector<lamina::core::Upload> jobs;
    uint64_t bytes = 0;
    using GgufLoader::GgufLoader;
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        Mat w;
        w.d = device_room(name, jobs, &t);
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        bytes += lamina::tensor_payload_bytes(*t);
        return w;
    }
    const float* vec(const std::string& name) {
        bytes += find(name)->elements() * 4;
        return f32(name);
    }
    /// A one-value tensor's value on the host (layer_output_scale), 1 where the file has none
    float scalar(const std::string& name) const {
        if (!has(name)) return 1.f;
        const std::vector<float> v = floats(name);
        return v.empty() ? 1.f : v[0];
    }
    bool send(std::string& err) {
        const bool ok = lamina::core::upload_parallel(jobs, "Gemma 4's weights", err);
        jobs.clear();
        return ok;
    }
};

/// The attention part both files share: a layer's heads, its RoPE, its norms and the query and output projections
void attention(Loader& L, const Heads& h, int64_t l, Layer& y) {
    const std::string p = "blk." + std::to_string(l) + ".";
    y.full = h.full(l);
    y.hd = (int) h.head_dim(l);
    y.n_head = (int) h.n_head;
    y.n_kv = (int) h.kv_heads(l);
    y.n_rot = (int) h.n_rot(l);
    y.theta_scale = std::pow((float) h.rope_base(l), -2.0f / (float) y.n_rot);
    y.attn_norm = L.vec(p + "attn_norm.weight");
    y.q_norm = L.vec(p + "attn_q_norm.weight");
    y.post_attn = L.vec(p + "post_attention_norm.weight");
    y.ffn_norm = L.vec(p + "ffn_norm.weight");
    y.post_ffw = L.vec(p + "post_ffw_norm.weight");
    y.out_scale = L.scalar(p + "layer_output_scale.weight");
    y.wq = L.mat(p + "attn_q.weight");
    y.wo = L.mat(p + "attn_output.weight");
    y.gate = L.mat(p + "ffn_gate.weight");
    y.up = L.mat(p + "ffn_up.weight");
    y.down = L.mat(p + "ffn_down.weight");
}

/// The 26B-A4B's routed experts of layer l as native blobs [gate | up | down] (the fused gate/up tensor's rows are the
/// gate's, then the up's), uploaded as they are filled; the router and its norms
bool experts(Loader& L, const Geometry& g, int64_t l, Layer& y, std::string& err) {
    const std::string p = "blk." + std::to_string(l) + ".";
    y.router = L.vec(p + "ffn_gate_inp.weight");
    y.router_scale = L.vec(p + "ffn_gate_inp.scale");
    y.pre_ffw2 = L.vec(p + "pre_ffw_norm_2.weight");
    y.post_ffw1 = L.vec(p + "post_ffw_norm_1.weight");
    y.post_ffw2 = L.vec(p + "post_ffw_norm_2.weight");
    if (L.has(p + "ffn_down_exps.scale")) y.down_scale = L.vec(p + "ffn_down_exps.scale");
    const lamina::TensorInfo* tg = L.find(p + "ffn_gate_up_exps.weight");
    const lamina::TensorInfo* td = L.find(p + "ffn_down_exps.weight");
    y.gl = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff_exp);
    y.gl.act = 2;   // GELU(gate) * up
    y.stride = lamina::core::expert_stride(y.gl.gu_type, y.gl.d_type, y.gl.bytes, 256);
    const uint8_t* gu = L.host(p + "ffn_gate_up_exps.weight");
    const uint8_t* dn = L.host(p + "ffn_down_exps.weight");
    const size_t gu_bytes = y.gl.down_off, dn_bytes = y.gl.bytes - y.gl.down_off;
    // (MMQ's k loop reads past the last expert's down rows: zeros there, as after every weight)
    y.experts = L.arena.take((uint64_t) g.n_expert * y.stride + lamina::kWeightPad);
    CK(cudaMemset(y.experts + (size_t) g.n_expert * y.stride, 0, lamina::kWeightPad));
    L.bytes += (uint64_t) g.n_expert * y.stride;
    return lamina::core::upload_filled(
        y.experts, (size_t) g.n_expert, y.stride,
        [&](size_t e, uint8_t* stage, std::string&) {
            std::memcpy(stage, gu + e * gu_bytes, gu_bytes);
            std::memcpy(stage + gu_bytes, dn + e * dn_bytes, dn_bytes);
            std::memset(stage + y.gl.bytes, 0, y.stride - y.gl.bytes);
            return true;
        },
        "Gemma 4's experts", err);
}

/// E2B's and E4B's per-layer inputs' table in pinned RAM the GPU maps: a forward reads a row a token (5-6 KiB) across
/// the bus, and the 1.3-1.6 GiB stay off the card, as llama.cpp keeps them; false where the host does not pin that
/// much (WSL2's budget), the table then the card's
bool ple_table(Loader& L, Model& m) {
    const lamina::TensorInfo* t = nullptr;
    const uint8_t* src = L.host("per_layer_token_embd.weight", &t);
    const size_t bytes = lamina::tensor_payload_bytes(*t);
    if (!m.ple_host.alloc(bytes, cudaHostAllocMapped | cudaHostAllocPortable)) {
        std::fprintf(stderr, "lamina: %.2f GiB of pinned RAM refused: the per-layer inputs' table in VRAM\n",
                     (double) bytes / (double) lamina::kGiB);
        return false;
    }
    std::memcpy(m.ple_host.h, src, bytes);
    m.ple.d = m.ple_host.d;
    m.ple.type = (int) t->type;
    m.ple.n_in = (int) t->shape[0];
    m.ple.n_out = (int) t->shape[1];
    return true;
}

/// The tokens an answer ends with: the file's end ids, <eos>, <turn|>, and <|tool_response> (a turn that calls a tool
/// ends there, the tool's answer coming in its place)
std::vector<int32_t> end_ids(const lamina::GgufFile& f) {
    std::set<int32_t> ids;
    for (const int64_t id : f.end_ids()) ids.insert((int32_t) id);
    for (const char* text : {"<eos>", "<turn|>", "<|tool_response>"})
        if (const int64_t id = f.token_id(text); id >= 0) ids.insert((int32_t) id);
    return {ids.begin(), ids.end()};
}

}   // namespace

bool load(const std::string& path, Model& m, std::string& err) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *m.file;
    if (err = lamina::core::gemma4_file_problem(gm); !err.empty()) return false;
    if (err = read_geometry(gm.meta(), m.g); !err.empty()) return false;
    const Geometry& g = m.g;
    Loader L(gm, m.weights);
    if (!L.read_ahead([](const std::string& n) { return n.find("_exps.weight") == std::string::npos; }, 8, false, err))
        return false;
    m.embd = L.mat("token_embd.weight");
    m.embd_row = K::iq_row_bytes(m.embd.type, g.n_embd);
    m.out_norm = L.vec("output_norm.weight");
    m.rope_ff = L.vec("rope_freqs.weight");
    if (g.n_ple > 0 && !ple_table(L, m)) m.ple = L.mat("per_layer_token_embd.weight");
    if (g.n_ple > 0) {
        m.ple_row = K::iq_row_bytes(m.ple.type, g.n_ple * g.n_layers);
        m.ple_model = L.mat("per_layer_model_proj.weight");
        m.ple_model_norm = L.vec("per_layer_proj_norm.weight");
    }
    m.layers.resize((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        Layer& y = m.layers[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        attention(L, g, l, y);
        y.kv_layer = (int) g.kv_layer(l);
        if (y.kv_layer == l) {
            y.k_norm = L.vec(p + "attn_k_norm.weight");
            y.wk = L.mat(p + "attn_k.weight");
            if (L.has(p + "attn_v.weight")) y.wv = L.mat(p + "attn_v.weight");
        }
        if (g.n_ple > 0) {
            y.ple_gate = L.mat(p + "inp_gate.weight");
            y.ple_proj = L.mat(p + "proj.weight");
            y.ple_norm = L.vec(p + "post_norm.weight");
        }
    }
    std::vector<int> last_reader((size_t) g.n_layers);
    for (int l = 0; l < (int) g.n_layers; ++l) last_reader[(size_t) m.layers[(size_t) l].kv_layer] = l;
    for (int l = 0; l < (int) g.n_layers; ++l)
        m.layers[(size_t) l].last_on_cells = last_reader[(size_t) m.layers[(size_t) l].kv_layer] == l;
    if (!L.send(err)) return false;
    L.drop_ahead();
    for (int64_t l = 0; g.moe() && l < g.n_layers; ++l) {   // a layer's experts in host memory at a time
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!L.read_ahead([&](const std::string& n) { return n.starts_with(p) && n.ends_with("_exps.weight"); }, 8,
                          false, err) ||
            !experts(L, g, l, m.layers[(size_t) l], err) || !L.send(err))
            return false;
        L.drop_ahead();
    }
    m.end_ids = end_ids(gm.meta());
    m.image_pad = (int32_t) gm.meta().token_id("<|image|>");
    m.gib = (double) L.bytes / (double) lamina::kGiB;
    std::fprintf(stderr, "lamina: %s: %.2f GiB on the GPU in %.1f s\n", path.c_str(), m.gib, ms_since(t0) / 1000.0);
    if (m.ple_host.h != nullptr)
        std::fprintf(stderr, "lamina: the per-layer inputs' table in pinned RAM, %.2f GiB\n",
                     (double) m.ple.n_out * (double) m.ple_row / (double) lamina::kGiB);
    return true;
}

bool load_drafter(const std::string& path, Model& m, std::string& err) {
    auto file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *file;
    Drafter& d = m.drafter;
    if (err = read_draft_geometry(gm.meta(), d.g); !err.empty()) return false;
    if (err = draft_fits(d.g, m.g); !err.empty()) {
        err = path + ": " + err;
        return false;
    }
    std::vector<TensorWant> want = draft_tensors(d.g);
    if (err = check_tensor_table(gm, want, "Gemma 4's drafter", true); !err.empty()) return false;
    Loader L(gm, m.weights);
    d.pre = L.mat("nextn.pre_projection.weight");
    d.post = L.mat("nextn.post_projection.weight");
    d.head = L.mat("token_embd.weight");
    d.out_norm = L.vec("output_norm.weight");
    for (const Mat* w : {&d.pre, &d.post, &d.head})
        if (!K::native_mmvq_supported(w->type)) {
            err = path + ": a matrix of type " + std::to_string(w->type) + ", which the native MMVQ does not take";
            return false;
        }
    d.layers.resize((size_t) d.g.n_layers);
    for (int64_t l = 0; l < d.g.n_layers; ++l) {
        attention(L, d.g, l, d.layers[(size_t) l]);
        d.src.push_back((int) m.g.kv_layer(d.g.full(l) ? m.g.last_full() : m.g.last_swa()));
    }
    if (!L.send(err)) return false;
    d.on = true;
    m.gib += (double) L.bytes / (double) lamina::kGiB;
    std::fprintf(stderr, "lamina: %s: the drafter, %lld layers, %.2f GiB on the GPU\n", path.c_str(),
                 (long long) d.g.n_layers, (double) L.bytes / (double) lamina::kGiB);
    return true;
}

}   // namespace lamina::gemma4
