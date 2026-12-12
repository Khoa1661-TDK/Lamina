// src/gemma4/gemma4_model.hpp - Gemma 4's model as the engine path holds it (Model): every weight in VRAM in its GGUF
// blocks (the matrices for the native MMVQ and llama.cpp's MMQ, F16 and BF16 ones for float activations, the norms as
// floats, the 26B-A4B's routed experts as native blobs [gate | up | down]), on one GPU or its layers split over
// several; E2B's and E4B's per-layer inputs' table in pinned RAM the GPU reads (a row a token), and the drafter's
// (gemma4-assistant) beside them.  gemma4_load.cpp reads them from the files.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/weight_arena.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/kernel_sizes.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamina::gemma4 {

namespace K = lamina::kernels;
using lamina::core::Mat;

using sizes::kMaxT;

/// A layer's weights: the model's, or the drafter's (no K/V projections: it reads the model's cells)
struct Layer {
    bool full = false;   // a full attention layer (else a window layer)
    int hd = 0, n_head = 0, n_kv = 0, n_rot = 0;
    // the model's: the layer whose cells it reads (itself, or a shared layer's K/V layer; no K/V projections then),
    // and whether no later layer reads them (a prompt chunk's rows go into a window layer's ring after it)
    int kv_layer = 0;
    bool last_on_cells = true;
    float theta_scale = 0;            // RoPE: base^(-2 / n_rot)
    const float* rope_ff = nullptr;   // a full layer's frequency divisors (Model::rope_ff's copy on its GPU)
    float out_scale = 1.f;            // layer_output_scale (1 where the file has none)
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr,
                *post_ffw = nullptr;
    Mat wq, wk, wv, wo;   // wv.d null: v is k's projection
    Mat gate, up, down;   // the GELU MLP
    // the routed experts (MoE layers): the router reads rms(x) / sqrt(n_embd) * router_scale
    const float *router = nullptr, *router_scale = nullptr, *pre_ffw2 = nullptr, *post_ffw1 = nullptr,
                *post_ffw2 = nullptr;
    const float* down_scale = nullptr;   // [n_expert] each expert's output scale (null: 1)
    K::NativeExpertLayout gl;
    uint8_t* experts = nullptr;   // n_expert blobs, `stride` bytes apart
    size_t stride = 0;
    // the per-layer input (E2B, E4B): x += rms(ple_proj(gelu(ple_gate x) * the layer's input)) * ple_norm
    Mat ple_gate, ple_proj;
    const float* ple_norm = nullptr;
    /// its dense matrices (the experts aside); a missing one's d null
    std::array<const Mat*, 9> mats() const { return {&wq, &wk, &wv, &wo, &gate, &up, &down, &ple_gate, &ple_proj}; }
};

/// The drafter (gemma4-assistant: the model's MTP drafter): its layers attend the model's cells
struct Drafter {
    bool on = false;
    DraftGeometry g;
    std::vector<Layer> layers;
    std::vector<int> src;   // each layer's model layer, whose cells it reads
    Mat pre, post;          // nextn.pre_projection [2 n_target -> n_embd], nextn.post_projection [n_embd -> n_target]
    Mat head;               // its own embedding as its head [n_vocab][n_embd]
    const float* out_norm = nullptr;
};

/// Where the model's layers go: the GPUs a layer split may take, in order (the first the current one), the layers each
/// takes (empty: the fewest that hold the model, each filled in turn), the VRAM each leaves free (one a GPU), and the
/// context's cells and a prompt chunk's rows the plan keeps room for
struct Placement {
    std::vector<int> devs;
    std::vector<int> split;
    std::vector<uint64_t> reserve;
    int64_t ctx = 0;
    int chunk = 0;
};

struct Model {
    /// its weights on the GPUs, a range each: the first member, the last to go
    lamina::core::WeightArena weights;
    std::shared_ptr<lamina::GgufModel> file;
    Geometry g;
    std::vector<Layer> layers;
    Mat embd;              // token_embd [n_vocab][n_embd]: the embedding and the head
    size_t embd_row = 0;   // a row's bytes
    const float* out_norm = nullptr;
    const float* rope_ff = nullptr;   // the full layers' frequency divisors [dim_full / 2], on the last stage's GPU
    // the per-layer inputs (E2B, E4B; ple.d null: none): per_layer_token_embd [n_vocab][n_ple n_layers] (ple_row bytes
    // a row; in ple_host, pinned RAM mapped for the GPU, or in VRAM where the host does not pin it),
    // per_layer_model_proj [n_embd -> n_ple n_layers] and its norm [n_ple]
    Mat ple, ple_model;
    lamina::core::Mapped<uint8_t> ple_host;
    size_t ple_row = 0;
    const float* ple_model_norm = nullptr;
    Drafter drafter;
    std::vector<int32_t> end_ids;   // the tokens an answer ends with (eos, <turn|>, the file's end ids)
    int32_t image_pad = -1;         // <|image|>: a picture's cells in a prompt (the server writes one a row)
    double gib = 0;                 // the weights' GiB on the GPUs
    // the layer split: each stage's GPU and the layer after its last, in order (one GPU: one stage); the last holds
    // the embedding (the head's too), the final norm and the drafter
    std::vector<int> stage_dev;
    std::vector<int> stage_end;
    int stage_of(int64_t l) const {
        int s = 0;
        while (l >= stage_end[(size_t) s]) ++s;
        return s;
    }
    int stage_begin(int s) const { return s == 0 ? 0 : stage_end[(size_t) s - 1]; }
};

/// The model's file at `path` into `m`, its layers on `where`'s GPUs (`draft_bytes`: the drafter's file, which the
/// last one takes too): false, with the reason in `err`
bool load(const std::string& path, Model& m, const Placement& where, uint64_t draft_bytes, std::string& err);
/// The drafter's file at `path` (gemma4-assistant) into m.drafter on the last stage's GPU, checked against the model:
/// false, the reason in err
bool load_drafter(const std::string& path, Model& m, std::string& err);

}   // namespace lamina::gemma4
