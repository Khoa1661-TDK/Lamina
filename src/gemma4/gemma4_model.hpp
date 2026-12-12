// src/gemma4/gemma4_model.hpp - Gemma 4's model as the engine path holds it (Model): every weight on the main GPU in
// its GGUF blocks (the matrices for the native MMVQ and llama.cpp's MMQ, the norms as floats, the 26B-A4B's routed
// experts as native blobs [gate | up | down]), and the drafter's (gemma4-assistant) beside them.  gemma4_load.cpp reads
// them from the files.
#pragma once

#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/weight_arena.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamina::gemma4 {

namespace K = lamina::kernels;
using lamina::core::Mat;

constexpr int kMaxT = K::kMmvqMaxCols;   // rows a decode or verify forward takes at most

/// A layer's weights: the model's, or the drafter's (no K/V projections: it reads the model's cells)
struct Layer {
    bool full = false;   // a full attention layer (else a window layer)
    int hd = 0, n_head = 0, n_kv = 0, n_rot = 0;
    float theta_scale = 0;   // RoPE: base^(-2 / n_rot)
    float out_scale = 1.f;   // layer_output_scale (1 where the file has none)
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

struct Model {
    /// its weights on the GPU in one range: the first member, the last to go
    lamina::core::WeightArena weights;
    std::shared_ptr<lamina::GgufModel> file;
    Geometry g;
    std::vector<Layer> layers;
    Mat embd;              // token_embd [n_vocab][n_embd]: the embedding and the head
    size_t embd_row = 0;   // a row's bytes
    const float* out_norm = nullptr;
    const float* rope_ff = nullptr;   // the full layers' frequency divisors [dim_full / 2]
    Drafter drafter;
    std::vector<int32_t> end_ids;   // the tokens an answer ends with (eos, <turn|>, the file's end ids)
    int32_t image_pad = -1;         // <|image|>: a picture's cells in a prompt (the server writes one a row)
    double gib = 0;                 // the weights' GiB on the GPU
};

/// The model's file at `path` into `m`, every weight on the current GPU: false, with the reason in `err`
bool load(const std::string& path, Model& m, std::string& err);
/// The drafter's file at `path` (gemma4-assistant) into m.drafter, checked against the model: false, the reason in err
bool load_drafter(const std::string& path, Model& m, std::string& err);

}   // namespace lamina::gemma4
