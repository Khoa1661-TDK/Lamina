// include/lamina/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// This engine was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  Hy4-flash (`hy_v4_flash`) shares no layer with them: its
// geometry and layout are lamina/hy4/geometry.hpp's; nor does Inkling 2 (`inkling2`, `inkling2_loop`:
// lamina/inkling2/geometry.hpp).  Each family runs on an engine path of its own, which `lamina-engine` switches to
// by the file's family (src/program/family_switch.cpp; every CUDA build holds each path).
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace lamina {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Qwen35,      ///< Qwen3.8-27B: Qwen3.6's layers with a dense FFN in place of the experts (Unsloth's GGUFs)
    HyV4Flash,   ///< Tencent's Hy4-flash: gated MLA, sparse and window
                 ///< layers, iHC, Engram, latent experts (AngelSlim's GGUFs)
    Inkling2,    ///< Thinking Machines Lab's Inkling 2 Mini: looped layers,
                 ///< a distance bias, NVFP4 experts (unsloth's GGUFs)
    Gemma4,      ///< Google's Gemma 4 E2B, E4B, 12B, 26B-A4B and 31B: window and full attention layers, GELU MLPs,
                 ///< the 26B's experts beside its MLP, E2B's and E4B's per-layer inputs (unsloth's GGUFs)
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "qwen35") return ModelFamily::Qwen35;
    if (arch == "hy_v4_flash") return ModelFamily::HyV4Flash;
    // two layouts of the same tensors: unsloth's files and mainline llama.cpp's (lamina/inkling2/geometry.hpp)
    if (arch == "inkling2" || arch == "inkling2_loop") return ModelFamily::Inkling2;
    if (arch == "gemma4") return ModelFamily::Gemma4;
    return ModelFamily::Unknown;
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
        case ModelFamily::Qwen4Exp: return "Qwen3.8-Flash-Next";
        case ModelFamily::Qwen35Moe: return "Qwen3.6-35B-A3B";
        case ModelFamily::Qwen35: return "Qwen3.8-27B";
        case ModelFamily::HyV4Flash: return "Hy4-flash";
        case ModelFamily::Inkling2: return "Inkling 2 Mini";
        case ModelFamily::Gemma4: return "Gemma 4";
        default: return "an unknown model";
    }
}

}   // namespace lamina
