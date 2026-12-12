// include/lamina/gemma4/geometry.hpp - Gemma 4 (GGUF architecture gemma4: Google's Gemma 4 E2B, E4B, 12B, 26B-A4B
// and 31B) and its drafter (gemma4-assistant: the model's MTP drafter, a file of its own): the geometry read from a
// file's metadata and the layout tables (every tensor by name and GGUF shape) checked against the file's directory.
//
// The model as llama.cpp computes it (src/models/gemma4.cpp): `n_layers` layers, each a sliding-window layer (its last
// `n_swa` positions, the query's own among them) or a full one (every position), by sliding_window_pattern.  A window
// layer's heads are key_length_swa wide with RoPE over rope.dimension_count_swa at freq_base_swa; a full layer's
// key_length wide over rope.dimension_count at freq_base, its frequencies divided by rope_freqs (proportional RoPE).
// q and k are RMS-normed a head with weights, v without; the scores are not scaled (q's norm does it).  A full layer
// may have no attn_v: v is k's projection then.  Each layer's FFN is a GELU-gated MLP; a 26B-A4B layer adds 128
// routed experts of which 8 run, the router reading the attention's output.  The embedding is scaled by sqrt(n_embd)
// and is the head too; the logits are soft-capped.
//
// E2B and E4B add per-layer inputs (embedding_length_per_layer_input P): a token's row of per_layer_token_embd (P a
// layer, scaled by sqrt(P)) beside per_layer_model_proj of the scaled embedding (over sqrt(n_embd), RMS-normed a
// layer's P with per_layer_proj_norm), their sum over sqrt(2).  After a layer's MLP and its residual, x +=
// rms(proj(gelu(inp_gate x) * the layer's input)) * post_norm, before the layer's output scale.  Their last
// attention.shared_kv_layers layers have no K/V of their own: a window layer reads the cells of the K/V layers' last
// window layer (the second last of them), a full layer those of the last (llama.cpp's reuse, src/llama-model.cpp).
//
// The drafter (src/models/gemma4-assistant.cpp, unsloth's mtp-*.gguf beside the model) has no K/V of its own: its
// window layers attend the cells the model's last window layer reads, its full layer those of the last full layer.
// Its input is the model's embedding of a token (scaled) beside the model's final normed state (or the drafter's own
// projected back), through `nextn.pre_projection`; its head is its own embedding (`embedding_length` wide);
// `nextn.post_projection` gives the state of its next step.  Header-only and GPU-free.
#pragma once

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lamina::gemma4 {

inline constexpr const char* kArch = "gemma4";
inline constexpr const char* kDraftArch = "gemma4-assistant";
/// --drafts-per-step's default with a drafter: the fastest of 2, 3 and 4 on the 12B, 26B-A4B and 31B
inline constexpr int kDraftsPerStep = 3;

/// The per-layer facts both files have: a window layer or a full one, and their two head geometries
struct Heads {
    int64_t n_head = 0;                   ///< attention.head_count: query heads, every layer
    std::vector<int64_t> n_head_kv;       ///< attention.head_count_kv, a layer each
    std::vector<uint8_t> swa;             ///< attention.sliding_window_pattern: a window layer
    int64_t dim_full = 0, dim_swa = 0;    ///< attention.key_length (= value_length), key_length_swa
    int64_t rot_full = 0, rot_swa = 0;    ///< rope.dimension_count, rope.dimension_count_swa
    double base_full = 0, base_swa = 0;   ///< rope.freq_base, rope.freq_base_swa
    int64_t n_swa = 0;                    ///< attention.sliding_window: a window layer's positions
    float eps = 1e-6f;                    ///< attention.layer_norm_rms_epsilon

    bool full(int64_t l) const { return !swa[(size_t) l]; }
    int64_t head_dim(int64_t l) const { return full(l) ? dim_full : dim_swa; }
    int64_t n_rot(int64_t l) const { return full(l) ? rot_full : rot_swa; }
    double rope_base(int64_t l) const { return full(l) ? base_full : base_swa; }
    int64_t kv_heads(int64_t l) const { return n_head_kv[(size_t) l]; }
    int64_t q_width(int64_t l) const { return n_head * head_dim(l); }
    int64_t kv_width(int64_t l) const { return kv_heads(l) * head_dim(l); }
};

struct Geometry : Heads {
    int64_t n_layers = 0;        ///< block_count
    int64_t n_embd = 0;          ///< embedding_length
    int64_t n_vocab = 0;         ///< the tokenizer's tokens: the embedding's rows
    int64_t n_ctx = 0;           ///< context_length: the trained context
    std::vector<int64_t> n_ff;   ///< feed_forward_length, a layer each: the dense MLP's width
    float softcap = 0;           ///< final_logit_softcapping, 0: none
    int64_t n_ple = 0;           ///< embedding_length_per_layer_input: a layer's input width (E2B, E4B; 0: none)
    int64_t n_kv_layers = 0;   ///< the layers with K/V of their own, the first ones (block_count less shared_kv_layers)
    // the routed experts (26B-A4B; none: n_expert 0)
    int64_t n_expert = 0, top_k = 0, n_ff_exp = 0;
    bool moe() const { return n_expert > 0; }
    int64_t last_swa() const {   ///< the last window layer (the drafter's window layers read its cells), or -1
        for (int64_t l = n_layers - 1; l >= 0; --l)
            if (!full(l)) return l;
        return -1;
    }
    int64_t last_full() const {   ///< the last full layer (the drafter's full layer reads its cells), or -1
        for (int64_t l = n_layers - 1; l >= 0; --l)
            if (full(l)) return l;
        return -1;
    }
    /// A picture's rows see the whole picture in the window layers (mtmd's non-causal decode); mtmd decodes E2B's and
    /// E4B's pictures causally, the sizes with per-layer inputs
    bool pictures_see_ahead() const { return n_ple == 0; }
    /// The layer whose cells layer l reads: its own, or a shared layer's (a window layer the second last K/V layer, a
    /// full one the last)
    int64_t kv_layer(int64_t l) const { return l < n_kv_layers ? l : n_kv_layers - (full(l) ? 1 : 2); }
};

struct DraftGeometry : Heads {
    int64_t n_layers = 0;   ///< block_count (nextn_predict_layers)
    int64_t n_embd = 0;     ///< embedding_length: its own width
    int64_t n_target = 0;   ///< embedding_length_out: the model's width it reads and writes
    int64_t n_ff = 0;       ///< feed_forward_length
    int64_t n_vocab = 0;    ///< its head's rows
};

namespace detail {
/// A key of one value a layer: an array of `n`, or a single number for all
inline std::string per_layer(const GgufFile& f, const std::string& key, size_t n, std::vector<int64_t>& out) {
    std::vector<uint64_t> raw;
    if (const MetaValue* v = f.get(key); v && v->is_num()) raw.assign(n, v->u);
    else if (!f.numbers(key, &raw)) return f.path() + ": " + key + " is missing, or not a number or numbers";
    if (raw.size() != n)
        return f.path() + ": " + key + " has " + std::to_string(raw.size()) + " values for " + std::to_string(n) +
               " layers";
    out.assign(raw.begin(), raw.end());
    return {};
}

/// The keys both files share, under `p` (the architecture and a dot), for `n` layers
inline std::string read_heads(const GgufFile& f, const std::string& p, size_t n, Heads& h) {
    MetaNumbers M{f, p, {}};
    int64_t value = 0, value_swa = 0;
    M.i64("attention.head_count", h.n_head);
    M.i64("attention.key_length", h.dim_full);
    M.i64("attention.value_length", value);
    M.i64("attention.key_length_swa", h.dim_swa);
    M.i64("attention.value_length_swa", value_swa);
    M.i64("rope.dimension_count", h.rot_full);
    M.i64("rope.dimension_count_swa", h.rot_swa);
    M.real("rope.freq_base", h.base_full);
    M.real("rope.freq_base_swa", h.base_swa);
    M.i64("attention.sliding_window", h.n_swa);
    M.real("attention.layer_norm_rms_epsilon", h.eps);
    if (!M.err.empty()) return M.err;
    if (value != h.dim_full || value_swa != h.dim_swa)
        return f.path() + ": the K and V head sizes differ, which Gemma 4 does not have";
    std::vector<int64_t> swa;
    if (std::string e = per_layer(f, p + "attention.head_count_kv", n, h.n_head_kv); !e.empty()) return e;
    if (std::string e = per_layer(f, p + "attention.sliding_window_pattern", n, swa); !e.empty()) return e;
    h.swa.clear();
    for (const int64_t s : swa) h.swa.push_back(s ? 1 : 0);
    for (size_t l = 0; l < n; ++l)
        if (h.n_head_kv[l] <= 0 || h.n_head % h.n_head_kv[l]) return f.path() + ": a layer's K/V heads do not divide";
    if (h.n_head <= 0 || h.dim_full <= 0 || h.dim_full % 64 || h.dim_swa <= 0 || h.dim_swa % 64 || h.rot_full <= 0 ||
        h.rot_full > h.dim_full || h.rot_full % 2 || h.rot_swa <= 0 || h.rot_swa > h.dim_swa || h.rot_swa % 2 ||
        !(h.base_full > 0) || !(h.base_swa > 0) || h.n_swa <= 0 || !(h.eps > 0))
        return f.path() + ": an attention key is zero or out of range";
    return {};
}
}   // namespace detail

/// Fills `g` from the model's metadata; "" or the first problem
inline std::string read_geometry(const GgufFile& f, Geometry& g) {
    g = Geometry{};
    const MetaValue* a = f.get("general.architecture");
    if (a == nullptr || a->s != kArch) return f.path() + ": not a Gemma 4 model (architecture gemma4)";
    const std::string p = std::string(kArch) + ".";
    MetaNumbers M{f, p, {}};
    int64_t shared = 0;
    M.i64("block_count", g.n_layers);
    M.i64("embedding_length", g.n_embd);
    M.i64("context_length", g.n_ctx);
    M.real("final_logit_softcapping", g.softcap, false);
    M.i64("embedding_length_per_layer_input", g.n_ple, false);
    M.i64("attention.shared_kv_layers", shared, false);
    M.i64("expert_count", g.n_expert, false);
    M.i64("expert_used_count", g.top_k, false);
    M.i64("expert_feed_forward_length", g.n_ff_exp, false);
    if (!M.err.empty()) return M.err;
    if (g.n_layers <= 0 || g.n_layers > 4096) return f.path() + ": block_count out of range";
    if (std::string e = detail::read_heads(f, p, (size_t) g.n_layers, g); !e.empty()) return e;
    if (std::string e = detail::per_layer(f, p + "feed_forward_length", (size_t) g.n_layers, g.n_ff); !e.empty())
        return e;
    if (g.n_ple < 0 || g.n_ple % 32 || shared < 0 || shared > g.n_layers - 2)
        return f.path() + ": embedding_length_per_layer_input or attention.shared_kv_layers out of range";
    g.n_kv_layers = g.n_layers - shared;
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens"); v && v->type == MetaType::ARRAY)
        g.n_vocab = (int64_t) v->count;
    for (const int64_t ff : g.n_ff)
        if (ff <= 0 || ff % 32) return f.path() + ": a feed_forward_length is zero or not whole blocks of 32";
    if (g.moe() && (g.top_k <= 0 || g.top_k > g.n_expert || g.n_ff_exp <= 0 || g.n_ff_exp % 32))
        return f.path() + ": the experts' keys are out of range";
    if (g.n_embd <= 0 || g.n_embd % 256 || g.n_vocab <= 0 || g.n_ctx <= 0 || g.softcap < 0)
        return f.path() + ": a geometry key is zero or out of range";
    if (g.last_full() < 0 || g.last_swa() < 0) return f.path() + ": no full layer, or no window layer";
    if (shared > 0) {   // the K/V layers end with a window layer and a full one, whose heads the shared layers take
        const int64_t w = g.n_kv_layers - 2, fl = g.n_kv_layers - 1;
        if (g.full(w) || !g.full(fl)) return f.path() + ": the K/V layers do not end with a window and a full layer";
        for (int64_t l = g.n_kv_layers; l < g.n_layers; ++l)
            if (g.kv_heads(l) != g.kv_heads(g.kv_layer(l)))
                return f.path() + ": a shared layer's K/V heads are not those of the layer it reads";
    }
    return {};
}

/// Fills `d` from a drafter's metadata; "" or the first problem.
inline std::string read_draft_geometry(const GgufFile& f, DraftGeometry& d) {
    d = DraftGeometry{};
    const MetaValue* a = f.get("general.architecture");
    if (a == nullptr || a->s != kDraftArch) return f.path() + ": not a Gemma 4 drafter (architecture gemma4-assistant)";
    const std::string p = std::string(kDraftArch) + ".";
    MetaNumbers M{f, p, {}};
    M.i64("block_count", d.n_layers);
    M.i64("embedding_length", d.n_embd);
    M.i64("embedding_length_out", d.n_target);
    M.i64("feed_forward_length", d.n_ff);
    if (!M.err.empty()) return M.err;
    if (d.n_layers <= 0 || d.n_layers > 64) return f.path() + ": block_count out of range";
    if (std::string e = detail::read_heads(f, p, (size_t) d.n_layers, d); !e.empty()) return e;
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens"); v && v->type == MetaType::ARRAY)
        d.n_vocab = (int64_t) v->count;
    if (d.n_embd <= 0 || d.n_embd % 256 || d.n_target <= 0 || d.n_target % 256 || d.n_ff <= 0 || d.n_ff % 32 ||
        d.n_vocab <= 0)
        return f.path() + ": a geometry key is zero or out of range";
    return {};
}

/// Whether drafter `d` runs on model `g`: it reads the model's width and its last window and full layers' cells with
/// its own heads; "" or why not
inline std::string draft_fits(const DraftGeometry& d, const Geometry& g) {
    if (d.n_target != g.n_embd)
        return "the drafter reads a width of " + std::to_string(d.n_target) + ", the model's is " +
               std::to_string(g.n_embd) + ": another model's drafter";
    if (d.n_vocab != g.n_vocab) return "the drafter's vocabulary is not the model's";
    if (d.dim_full != g.dim_full || d.dim_swa != g.dim_swa || d.n_swa != g.n_swa)
        return "the drafter's heads are not the model's: another model's drafter";
    for (int64_t l = 0; l < d.n_layers; ++l) {
        const int64_t src = g.kv_layer(d.full(l) ? g.last_full() : g.last_swa());
        if (d.kv_heads(l) != g.kv_heads(src))
            return "the drafter's layer " + std::to_string(l) + " reads " + std::to_string(d.kv_heads(l)) +
                   " K/V heads, the model's layer " + std::to_string(src) + " has " + std::to_string(g.kv_heads(src));
    }
    return {};
}

using lamina::TensorWant;

/// Every tensor of layer l: GGUF names, GGUF shapes.  A layer's attn_v may be missing (v is then k's projection); a
/// shared layer's K/V projections are not read.
inline std::vector<TensorWant> layer_tensors(const Geometry& g, int64_t l) {
    const int64_t N = g.n_embd, Q = g.q_width(l), KV = g.kv_width(l), HD = g.head_dim(l), F = g.n_ff[(size_t) l];
    const std::string b = block_prefix(l);
    const bool shared = g.kv_layer(l) != l;
    std::vector<TensorWant> t = {
        {b + "attn_norm.weight", {N}},
        {b + "attn_q.weight", {N, Q}},
        {b + "attn_k.weight", {N, KV}, shared},
        {b + "attn_v.weight", {N, KV}, true},
        {b + "attn_output.weight", {Q, N}},
        {b + "attn_q_norm.weight", {HD}},
        {b + "attn_k_norm.weight", {HD}, shared},
        {b + "post_attention_norm.weight", {N}},
        {b + "layer_output_scale.weight", {1}, true},
        {b + "ffn_norm.weight", {N}},
        {b + "ffn_gate.weight", {N, F}},
        {b + "ffn_up.weight", {N, F}},
        {b + "ffn_down.weight", {F, N}},
        {b + "post_ffw_norm.weight", {N}},
    };
    if (g.moe()) {
        const int64_t E = g.n_expert, FE = g.n_ff_exp;
        t.push_back({b + "ffn_gate_inp.weight", {N, E}});
        t.push_back({b + "ffn_gate_inp.scale", {N}});
        t.push_back({b + "pre_ffw_norm_2.weight", {N}});
        t.push_back({b + "post_ffw_norm_1.weight", {N}});
        t.push_back({b + "post_ffw_norm_2.weight", {N}});
        t.push_back({b + "ffn_gate_up_exps.weight", {N, 2 * FE, E}});
        t.push_back({b + "ffn_down_exps.weight", {FE, N, E}});
        t.push_back({b + "ffn_down_exps.scale", {E}, true});
    }
    if (g.n_ple > 0) {
        t.push_back({b + "inp_gate.weight", {N, g.n_ple}});
        t.push_back({b + "proj.weight", {g.n_ple, N}});
        t.push_back({b + "post_norm.weight", {N}});
    }
    return t;
}

inline std::vector<TensorWant> global_tensors(const Geometry& g) {
    std::vector<TensorWant> t = {{"token_embd.weight", {g.n_embd, g.n_vocab}},
                                 {"output_norm.weight", {g.n_embd}},
                                 {"rope_freqs.weight", {g.dim_full / 2}}};
    if (g.n_ple > 0) {
        const int64_t PL = g.n_ple * g.n_layers;
        t.push_back({"per_layer_token_embd.weight", {PL, g.n_vocab}});
        t.push_back({"per_layer_model_proj.weight", {g.n_embd, PL}});
        t.push_back({"per_layer_proj_norm.weight", {g.n_ple}});
    }
    return t;
}

/// Every table entry present with its shape, inside its file, of a type with a known block size, and no tensor the
/// table does not name; `checked` counts them
inline std::string check_layout(const GgufModel& m, const Geometry& g, size_t* checked = nullptr) {
    std::vector<TensorWant> want = global_tensors(g);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (TensorWant& w : layer_tensors(g, l)) want.push_back(std::move(w));
    return check_tensor_table(m, want, "Gemma 4's layout", true, checked);
}

/// The drafter's tensors
inline std::vector<TensorWant> draft_tensors(const DraftGeometry& d) {
    const int64_t N = d.n_embd, NT = d.n_target, F = d.n_ff;
    std::vector<TensorWant> t = {{"token_embd.weight", {N, d.n_vocab}},
                                 {"output_norm.weight", {N}},
                                 {"rope_freqs.weight", {d.dim_full / 2}},
                                 {"nextn.pre_projection.weight", {2 * NT, N}},
                                 {"nextn.post_projection.weight", {N, NT}}};
    for (int64_t l = 0; l < d.n_layers; ++l) {
        const std::string b = block_prefix(l);
        const int64_t Q = d.q_width(l), HD = d.head_dim(l);
        for (TensorWant w : std::vector<TensorWant>{{b + "attn_norm.weight", {N}},
                                                    {b + "attn_q.weight", {N, Q}},
                                                    {b + "attn_q_norm.weight", {HD}},
                                                    {b + "attn_output.weight", {Q, N}},
                                                    {b + "post_attention_norm.weight", {N}},
                                                    {b + "layer_output_scale.weight", {1}},
                                                    {b + "ffn_norm.weight", {N}},
                                                    {b + "ffn_gate.weight", {N, F}},
                                                    {b + "ffn_up.weight", {N, F}},
                                                    {b + "ffn_down.weight", {F, N}},
                                                    {b + "post_ffw_norm.weight", {N}}})
            t.push_back(std::move(w));
    }
    return t;
}

}   // namespace lamina::gemma4
