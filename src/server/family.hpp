// src/server/family.hpp - what the server knows of each model family, in one table: the name it serves under, the
// preset -m builds from, the model card's sampling, where its engine lends VRAM to the image encoder, where its drafts
// come from. A family is a file's architecture, but for qwen4exp's two models: Qwen3.8-Flash-Next and Qwen4-35B-A3B
// ("qwen4", told apart by their width) run the same engine path under facts of their own, and Gemma 4's three sizes
// are served under names of their own.
#pragma once

#include "json.hpp"
#include "lamina/artifact/model_family.hpp"

#include <string>

namespace lamina {

/// where a family's drafts come from
enum class DraftSource {
    kNone,         ///< none the server knows of (a family it does not know)
    kDraftLayer,   ///< Qwen3.8-Flash-Next: its draft layer's file, beside the model (resolve_draft_layer)
    kMtpBlock,     ///< Qwen3.6, Qwen3.8-27B, Qwen4-35B-A3B: the file's MTP block
    kDSpark,       ///< Inkling 2: a DSpark drafter beside the model, asked for by default (resolve_drafter)
    kDFly2,        ///< Hy4-flash: DFly2 beside the model, else the file's MTP block, where drafts are asked for
    kAssistant,    ///< Gemma 4: its gemma4-assistant drafter beside the model, asked for by default (resolve_drafter)
};

struct FamilyFacts {
    const char* served_name;       ///< the model's name where the config gives none
    const char* preset;            ///< the built-in preset -m builds from (preset_name: Flash-Next's by its quantizer)
    json sampling_thinking;        ///< the model card's sampling while thinking (an empty object: none)
    json sampling_plain;           ///< and without thinking
    const char* lends_main_only;   ///< its engine lends the image encoder VRAM on its main GPU alone: why it lends on
                                   ///< no other ("": on any of its cards)
    DraftSource drafts;
    bool expert_tiers;             ///< its cards after the first hold the experts used most (lamina check's words)
    const char* lends_none = "";   ///< its engine lends the image encoder no VRAM: why ("": it lends)
};

/// Qwen4-35B-A3B's key in the table (family_key)
inline constexpr const char* kQwen4Family = "qwen4";
/// a model file's key in the table: its general.architecture, kQwen4Family for a qwen4exp file of Qwen4-35B-A3B's
/// width (`n_embd`, <arch>.embedding_length), gemma4 and its size (kGemma4Sizes) for a Gemma 4 file of a known width
std::string family_key(const std::string& arch, int64_t n_embd);

/// a family's facts; a family the server does not know has Qwen3.8-Flash-Next's name and no preset, sampling or drafts
const FamilyFacts& family_facts(ModelFamily family);
/// a key's facts (family_key's, or an architecture: qwen4exp's are Qwen3.8-Flash-Next's)
const FamilyFacts& family_facts(const std::string& key);

}   // namespace lamina
