// src/server/model_config.hpp - the run config -m builds from a model's GGUF: the preset its header picks
// (examples/*.json, built in), with this PC's GPUs and the files beside the model.  lamina write-config writes it;
// lamina check says what a model needs against what this PC has.
#pragma once

#include "config.hpp"
#include "json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lamina {

/// What a GGUF file that is no model is, by its header, and whether Lamina reads it
struct GgufRole {
    /// "" for a model; else "projector", "drafter", "LoRA", "adapter", "control vector", "engram", "shard", "imatrix",
    /// "other"
    std::string kind;
    std::string what;      ///< what it is ("MTP head, qwen4exp's next-token layers alone", "for qwen4exp, 47 layers")
    std::string use;       ///< how Lamina reads it, where it does ("beside its model (--drafter)", "--lora")
    std::string problem;   ///< why Lamina does not read it ("" where it does: a projector's and a LoRA's model aside)
};
/// `path`'s role (any of its shards names it; a split model's first shard is a model's)
GgufRole gguf_role(const std::string& path);
/// "a LoRA adapter, not a model: ..." (`r` a role of a kind)
std::string role_refusal(const GgufRole& r);

/// A model file's header, as a config is built from it: its first shard's keys, every shard's tensors.
struct ModelFacts {
    std::string path;                  ///< the first shard, absolute
    std::vector<std::string> shards;   ///< every shard, the first first
    uint64_t split_count = 1;          ///< the shards the split names (more than `shards`: its PLE table's left out)
    std::string arch, name, quantized_by;
    int64_t n_embd = 0;          ///< <arch>.embedding_length: a projector made for it has that projection_dim
    int64_t mtp_layers = 0;      ///< <arch>.nextn_predict_layers: the MTP blocks the file holds (0: none)
    int64_t context = 0;         ///< <arch>.context_length: the context it was trained for (0: the file names none)
    uint64_t bytes = 0;          ///< the shards' size
    uint64_t expert_bytes = 0;   ///< its routed experts' tensors (blk.N.ffn_{gate,up,down,gate_up}_exps)
    /// Inkling 2: a layer's tensors (blk.N.*), the full-attention applications it makes a token (0: a window layer;
    /// a looped layer one a pass), an application's K and V a token in FP16, and the looped layers [first, last]
    std::vector<uint64_t> layer_bytes;
    std::vector<int> layer_full;
    uint64_t cell_pair_bytes = 0;
    /// Qwen3.6, Qwen3.8-27B: a cell's K and V in FP16, of every attention layer and the MTP block; Gemma 4: of its
    /// full layers, and its window layers' K and V over their window (`ring_bytes`) and its query heads' width there
    uint64_t cell_bytes_fp16 = 0;
    uint64_t ring_bytes = 0, full_query_width = 0;
    uint64_t host_bytes = 0;   ///< Gemma 4 E2B and E4B: their per-layer inputs' table, which the engine keeps in RAM
    /// Gemma 4 (`layer_bytes` too): a layer's own K and V a cell (a full layer's) or over its ring (a window layer's),
    /// the first layer whose cells its drafter reads (a layer split's last card takes it and those after it), and
    /// whether its layers stay on one GPU (E2B, E4B: gemma4::one_card)
    std::vector<uint64_t> layer_cell_bytes, layer_ring_bytes;
    int64_t draft_from = -1;
    bool one_card = false;
    int loop_first = -1, loop_last = -1;
    std::string unsupported;   ///< why the engine refuses the file ("" when it reads it)
};
/// `path`'s model (any of its shards names it); std::runtime_error when it is not a readable GGUF or a shard is missing
/// (with `table_apart`, one that held its PLE table alone, which --ple-gguf names, is left out: gguf_split_paths)
ModelFacts read_model(const std::string& path, bool table_apart = false);

/// The preset a model's config is built from (examples/<name>.json, built in), by the header's family (family_key) and
/// quantizer: ISTA-DASLab's Qwen3.8-Flash-Next files take iq3_s, the family's others ud-q4_k_xl, Qwen4-35B-A3B's
/// qwen4-35b-a3b-ud-q4_k_xl, Qwen3.6-35B-A3B's qwen36-ud-q4_k_xl, Qwen3.8-27B's qwen38-27b-ud-q6_k_m, Hy4-flash's
/// hy4-flash-q4_k_m, Inkling 2's inkling2-mini-ud-iq4_xs, Gemma 4's gemma4-qat; "" for another architecture.
std::string preset_name(const std::string& family, const std::string& quantized_by);
/// that preset's config; std::runtime_error when the build holds no such file
json preset(const std::string& name);

/// The image encoder's GPU when the vision section asks for one and names none: of the cards of compute capability
/// 8.0 or newer besides the engine's main one (`main`, its nvidia-smi index, -1 unknown), the one with the least VRAM
/// (where the encoder's ~1.3 GB matter least) among those that drive no display, else among all of them, the higher
/// number on a tie; else the main card itself.  Its nvidia-smi index; -1 when there is none.
int pick_vision_gpu(const std::vector<GpuInfo>& gpus, int main);
/// how a config names `g`: by its name when no other card has
/// it, else by its UUID (a number moves when a card is added)
std::string gpu_spec(const GpuInfo& g, const std::vector<GpuInfo>& gpus);

/// "" when the image encoder reads the projector `path` (a GGUF with a vision encoder of a type it reads, its header as
/// the encoder's load reads it: projector_refusal), else why not; `width`: its clip.vision.projection_dim, the width of
/// the model it is made for
std::string projector_check(const std::string& path, int64_t* width = nullptr);
/// "" when `path` is an image projector made for `m` (projector_check, and its width m's), else why not
std::string projector_problem(const std::string& path, const ModelFacts& m);
/// A file name an image projector may have: a GGUF whose name holds "mmproj", any case (unsloth's mmproj-F16.gguf,
/// Google's gemma-4-31B-it-mmproj.gguf), as llama.cpp finds one
bool projector_name(const std::string& name);
/// The projectors made for `m` in its folder (projector_name), the smallest first: the CPU encodes a Q8_0 one sooner
/// than an F16 one, and that one sooner than F32
std::vector<std::string> projectors_beside(const ModelFacts& m);

/// What lamina's command line says about -m's config
struct ModelOptions {
    std::string model;               ///< -m: any shard of the model
    std::string mmproj;              ///< --mmproj ("": the projector beside the model, if any)
    bool no_mmproj = false;          ///< --no-mmproj
    std::string written;             ///< the config file that describes the run (write-config's, else --config's):
                                     ///< the log and the learned profile go beside it, else beside the program
    std::vector<int> allowed_gpus;   ///< --gpu: the cards the engine sees
    bool table_apart = false;        ///< --ple-gguf named: the model's PLE table shard may be missing (read_model)
};
/// A config built from a model, and what the server's window says about it
struct ModelConfig {
    json cfg;
    ModelFacts model;
    std::string preset;
    std::vector<std::string> preset_keys;   ///< the preset's keys: a config written over an earlier one renews them
    std::vector<std::string> notes;         ///< "[lamina] ..." lines: the model and its
                                            ///< preset, the GPU, the pictures
};
/// The config for `opts.model`: its preset's, the model's own paths in place of the preset's (--native, the
/// projector, the log, the learned profile), the main GPU pick_main_gpu() chooses, and none of the preset's files the
/// server finds itself (the draft layer: resolve_draft_layer; the expert profile: the engine's built-in one).  Pictures
/// are on with a projector (--mmproj, else the one projectors_beside() lists first) in a build with the image encoder.
/// ConfigError for a model no preset is for, or a --mmproj that is not its projector or has no encoder to run it.
ModelConfig config_from_model(const ModelOptions& opts, const std::vector<GpuInfo>& gpus);

/// `cfg` written to `path` as the Settings view writes it (two-space JSON, LF).  An earlier file is kept as <path>.bak,
/// and its keys the new config lacks are carried over (an api_key, an "images" section), but for those in `renewed`
/// (the preset's: a "vision" section that --no-mmproj leaves out stays out): their names, in its order.  ConfigError
/// when it cannot be written.
std::vector<std::string> write_config(const std::string& path, json cfg, const std::vector<std::string>& renewed = {});

/// lamina check, said in the window: given a config (built from -m or read), its model's summary - the file, where it
/// runs, what it takes, its drafter and pictures - and the verdict, why not where it would not start (this PC's own
/// reasons among them); without one, this PC (its CPU, RAM and GPUs).
/// `model_error`: why -m's model gave no config; `ready` the last
/// line where it would start.  False when the model would not start.
bool check_report(const json* cfg, const std::vector<GpuInfo>& gpus, const std::string& model_error = "",
                  const std::string& ready = "It can start.");

/// Why no model would start on this PC; `show`: its lines said too (its CPU, RAM and GPUs)
std::vector<std::string> check_pc(const std::vector<GpuInfo>& gpus, bool show = true);
/// What lamina check finds of a config's model
struct ModelCheck {
    std::string refused;              ///< why the engine refuses the model's file ("" where it reads it)
    std::vector<std::string> stops;   ///< why it would not start here as the config runs it (`refused` among them)
};
/// lamina check's summary of a config's model (said): the file and whether the engine's load reads it
/// (core::model_file_problem, with the config's engine options), where it runs, what it takes of this PC, its drafter
/// and its pictures
ModelCheck check_model(const json& cfg, const std::vector<GpuInfo>& gpus);
/// check_model's summary past the file's checks: where the start puts the model, what it takes of the cards and the
/// RAM, its drafts and its pictures (said), and why it would not start (in `stops`). `ram_free`: the RAM available
/// (nullopt: this PC's)
void report_model(const json& cfg, const std::vector<GpuInfo>& gpus, const ModelFacts& m,
                  std::vector<std::string>& stops, std::optional<uint64_t> ram_free = std::nullopt);

}   // namespace lamina
