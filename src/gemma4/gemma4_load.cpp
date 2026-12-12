// src/gemma4/gemma4_load.cpp - Gemma 4's model and drafter read from their files (gemma4_model.hpp): the layer split's
// plan, every matrix in VRAM in its GGUF blocks (a layer's on its stage's GPU), the norms as floats, the 26B-A4B's
// experts as native blobs; E2B's and E4B's per-layer inputs' table in pinned RAM.
#include "gemma4_engine.hpp"
#include "gemma4_model.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/gemma4/split.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <vector>

namespace lamina::gemma4 {

using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

namespace {

int current_device() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    return dev;
}

/// The shared loader with this path's matrices: a tensor's GGUF blocks on the current device (with the arena's zeroed
/// tail), their uploads queued for the load's end, a list a device
struct Loader : lamina::core::GgufLoader {
    std::map<int, std::vector<lamina::core::Upload>> jobs;
    uint64_t bytes = 0;
    using GgufLoader::GgufLoader;
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        Mat w;
        w.d = device_room(name, jobs[current_device()], &t);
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
    bool send(std::string& err) {   // (each device's from it, the current one current again after)
        const int here = current_device();
        bool ok = true;
        for (auto& [dev, list] : jobs) {
            CK(cudaSetDevice(dev));
            ok = ok && lamina::core::upload_parallel(list, "Gemma 4's weights", err);
        }
        jobs.clear();
        CK(cudaSetDevice(here));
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

constexpr int64_t kPlanCells = 32768;   // the context a split's plan keeps room for where --max-context names none

/// The layer split (m.stage_dev, m.stage_end) by `where`: its layer counts, else the fewest of its GPUs that hold the
/// model, each its share by its room (split_stages): its free VRAM less its reserve and the engine's buffers there
/// (Engine::card_bytes at a prompt chunk of where.chunk rows and where.ctx cells, kPlanCells where it names none), a
/// layer's weights and its cells, the last GPU the embedding and the drafter too.  E2B and E4B stay on one GPU (their
/// per-layer inputs and shared cells cross every layer).
bool plan_stages(const lamina::GgufModel& gm, Model& m, const Placement& where, uint64_t draft_bytes,
                 std::string& err) {
    const Geometry& g = m.g;
    const int nl = (int) g.n_layers;
    const std::vector<int> devs = where.devs.empty() ? std::vector<int>{current_device()} : where.devs;
    const bool one_only = g.n_ple > 0 || g.n_kv_layers < g.n_layers;
    if (one_only && !where.split.empty()) {
        err = "--layer-split: Gemma 4 E2B's and E4B's layers stay on one GPU";
        return false;
    }
    m.stage_dev = {devs[0]};
    m.stage_end = {nl};
    if (devs.size() == 1 || one_only) return true;
    // the drafter reads the last window and full layers' cells: the last GPU takes them
    const int last_from = draft_bytes > 0 ? (int) std::min(g.last_full(), g.last_swa()) : nl - 1;
    std::vector<int> ends;
    if (!where.split.empty()) {
        if (where.split.size() != devs.size()) {
            err = "--layer-split takes a layer count for every GPU (" + std::to_string(devs.size()) + ")";
            return false;
        }
        int end = 0;
        for (const int c : where.split) {
            if (c < 1) {
                err = "--layer-split: every GPU takes at least one layer";
                return false;
            }
            ends.push_back(end += c);
        }
        if (end != nl || ends.size() < 2 || ends[ends.size() - 2] > last_from) {
            err = end != nl ? "--layer-split: the counts add up to " + std::to_string(end) + " layers, the model has " +
                                  std::to_string(nl)
                            : "--layer-split: the last GPU takes the layers from " + std::to_string(last_from) +
                                  " on (the drafter reads their cells)";
            return false;
        }
    } else {
        const int64_t cells = where.ctx > 0 ? where.ctx : std::min<int64_t>(g.n_ctx, kPlanCells);
        const int64_t ring = g.n_swa + kMaxT;
        std::vector<uint64_t> cost((size_t) nl, 0);
        uint64_t last = draft_bytes + (uint64_t) kMaxT * g.n_vocab * 4;   // (the logits too)
        bool floats = false, bf16_experts = false;
        for (size_t si = 0; si < gm.size(); ++si)
            for (const lamina::TensorInfo& t : gm.shard(si).tensors()) {
                const uint64_t b = lamina::tensor_payload_bytes(t);
                const bool f16 = t.type == lamina::GgmlType::F16 || t.type == lamina::GgmlType::BF16,
                           exps = t.name.find("_exps") != std::string::npos;
                floats = floats || (f16 && t.shape.size() == 2 && !exps);
                bf16_experts = bf16_experts || (f16 && exps);
                if (const int64_t l = lamina::block_layer(t.name); l >= 0 && l < nl) cost[(size_t) l] += b;
                else last += b;
            }
        for (int l = 0; l < nl; ++l)
            cost[(size_t) l] += 2ull * g.kv_width(l) * sizeof(__half) * (uint64_t) (g.full(l) ? cells : ring);
        std::vector<uint64_t> room;
        for (size_t i = 0; i < devs.size(); ++i) {
            CK(cudaSetDevice(devs[i]));
            size_t fr = 0, tot = 0;
            CK(lamina::core::device_mem_info(&fr, &tot));
            const uint64_t keep =
                (i < where.reserve.size() ? where.reserve[i] : lamina::core::gpu_default_reserve(devs[i])) +
                Engine::card_bytes(m, std::max(kMaxT, where.chunk), cells, floats, bf16_experts);
            room.push_back(fr > keep ? fr - keep : 0);
        }
        CK(cudaSetDevice(devs[0]));
        ends = split_stages(cost, room, last, last_from);
        if (ends.empty()) {
            err = "the GPUs do not hold the model at a context of " + std::to_string(cells) +
                  " cells: --max-context sets a shorter one, --layer-split the layers each takes, or another GPU";
            return false;
        }
    }
    m.stage_dev.assign(devs.begin(), devs.begin() + (std::ptrdiff_t) ends.size());
    m.stage_end = ends;
    for (size_t i = ends.size(); i < devs.size(); ++i) lamina::core::gpu_reset_unused(devs[i]);   // (the plan's query)
    CK(cudaSetDevice(devs[0]));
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

bool load(const std::string& path, Model& m, const Placement& where, uint64_t draft_bytes, std::string& err) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *m.file;
    if (err = lamina::core::gemma4_file_problem(gm); !err.empty()) return false;
    if (err = read_geometry(gm.meta(), m.g); !err.empty()) return false;
    if (!plan_stages(gm, m, where, draft_bytes, err)) return false;
    const Geometry& g = m.g;
    const int S = (int) m.stage_dev.size();
    Loader L(gm, m.weights);
    if (!L.read_ahead([](const std::string& n) { return n.find("_exps.weight") == std::string::npos; }, 8, false, err))
        return false;
    std::vector<uint64_t> stage_bytes((size_t) S, 0);
    m.layers.resize((size_t) g.n_layers);
    for (int s = 0; s < S; ++s) {   // each stage's layers on its GPU, the last's the embedding and the final norm
        CK(cudaSetDevice(m.stage_dev[(size_t) s]));
        const uint64_t before = L.bytes;
        const float* rope_ff = L.vec("rope_freqs.weight");
        if (s == 0 && g.n_ple > 0) {
            if (!ple_table(L, m)) m.ple = L.mat("per_layer_token_embd.weight");
            m.ple_row = K::iq_row_bytes(m.ple.type, g.n_ple * g.n_layers);
            m.ple_model = L.mat("per_layer_model_proj.weight");
            m.ple_model_norm = L.vec("per_layer_proj_norm.weight");
        }
        for (int64_t l = m.stage_begin(s); l < m.stage_end[(size_t) s]; ++l) {
            Layer& y = m.layers[(size_t) l];
            const std::string p = "blk." + std::to_string(l) + ".";
            attention(L, g, l, y);
            if (y.full) y.rope_ff = rope_ff;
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
        if (s + 1 == S) {
            m.embd = L.mat("token_embd.weight");
            m.embd_row = K::iq_row_bytes(m.embd.type, g.n_embd);
            m.out_norm = L.vec("output_norm.weight");
            m.rope_ff = rope_ff;
        }
        stage_bytes[(size_t) s] += L.bytes - before;
    }
    std::vector<int> last_reader((size_t) g.n_layers);
    for (int l = 0; l < (int) g.n_layers; ++l) last_reader[(size_t) m.layers[(size_t) l].kv_layer] = l;
    for (int l = 0; l < (int) g.n_layers; ++l)
        m.layers[(size_t) l].last_on_cells = last_reader[(size_t) m.layers[(size_t) l].kv_layer] == l;
    if (!L.send(err)) return false;
    L.drop_ahead();
    for (int64_t l = 0; g.moe() && l < g.n_layers; ++l) {   // a layer's experts in host memory at a time
        const std::string p = "blk." + std::to_string(l) + ".";
        const int s = m.stage_of(l);
        CK(cudaSetDevice(m.stage_dev[(size_t) s]));
        const uint64_t before = L.bytes;
        if (!L.read_ahead([&](const std::string& n) { return n.starts_with(p) && n.ends_with("_exps.weight"); }, 8,
                          false, err) ||
            !experts(L, g, l, m.layers[(size_t) l], err) || !L.send(err))
            return false;
        stage_bytes[(size_t) s] += L.bytes - before;
        L.drop_ahead();
    }
    CK(cudaSetDevice(m.stage_dev.back()));
    m.end_ids = end_ids(gm.meta());
    m.image_pad = (int32_t) gm.meta().token_id("<|image|>");
    m.gib = (double) L.bytes / (double) lamina::kGiB;
    std::fprintf(stderr, "lamina: %s: %.2f GiB on the GPU%s in %.1f s\n", path.c_str(), m.gib, S > 1 ? "s" : "",
                 ms_since(t0) / 1000.0);
    for (int s = 0; S > 1 && s < S; ++s)
        std::fprintf(stderr, "lamina: layers %d-%d on GPU %d, %.2f GiB%s\n", m.stage_begin(s),
                     m.stage_end[(size_t) s] - 1, m.stage_dev[(size_t) s],
                     (double) stage_bytes[(size_t) s] / (double) lamina::kGiB,
                     s + 1 == S ? " with the embedding (the head's)" : "");
    if (m.ple_host.h != nullptr)
        std::fprintf(stderr, "lamina: the per-layer inputs' table in pinned RAM, %.2f GiB\n",
                     (double) m.ple.n_out * (double) m.ple_row / (double) lamina::kGiB);
    return true;
}

bool load_drafter(const std::string& path, Model& m, std::string& err) {
    CK(cudaSetDevice(m.stage_dev.back()));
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
        if (!lamina::core::gemma4_matrix_type(w->type)) {
            err = path + ": a matrix of type " + std::to_string(w->type) + ", which Gemma 4's products do not take";
            return false;
        }
    d.layers.resize((size_t) d.g.n_layers);
    for (int64_t l = 0; l < d.g.n_layers; ++l) {
        Layer& y = d.layers[(size_t) l];
        attention(L, d.g, l, y);
        if (y.full) y.rope_ff = m.rope_ff;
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
