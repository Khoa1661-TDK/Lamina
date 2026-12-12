// src/server/family.cpp - each model family's facts (family.hpp).
#include "family.hpp"

#include "lamina/core/geometry.hpp"
#include "lamina/kernels/sampler.hpp"

#include <iterator>
#include <vector>

namespace lamina {

namespace {

/// Gemma 4's sizes by their width: a key's suffix and the name served
struct Gemma4Size {
    int64_t n_embd;
    const char* key;
    const char* served_name;
};
constexpr Gemma4Size kGemma4Sizes[] = {{1536, "gemma4-e2b", "gemma-4-e2b"},
                                       {2560, "gemma4-e4b", "gemma-4-e4b"},
                                       {3840, "gemma4-12b", "gemma-4-12b"},
                                       {2816, "gemma4-26b-a4b", "gemma-4-26b-a4b"},
                                       {5376, "gemma4-31b", "gemma-4-31b"}};

/// the model card's sampling (the files' general.sampling), the preset and the drafter of every size
FamilyFacts gemma4_facts(const char* served_name) {
    static const json card = {{"temperature", 1.0}, {"top_p", 0.95}, {"top_k", 64}};
    return {.served_name = served_name,
            .preset = "gemma4-qat",
            .sampling_thinking = card,
            .sampling_plain = card,
            .lends_main_only = "",
            .drafts = DraftSource::kAssistant,
            .expert_tiers = false,
            .lends_none = "Gemma 4's engine lends no VRAM: the encoder keeps its own, taken before the engine sizes "
                          "its context"};
}

}   // namespace

std::string family_key(const std::string& arch, int64_t n_embd) {
    const ModelFamily family = model_family_from_arch(arch);
    if (family == ModelFamily::Qwen4Exp && core::shape_of_width(n_embd) == core::kShapeQwen4A3B) return kQwen4Family;
    if (family == ModelFamily::Gemma4)
        for (const Gemma4Size& s : kGemma4Sizes)
            if (s.n_embd == n_embd) return s.key;
    return arch;
}

const FamilyFacts& family_facts(const std::string& key) {
    static const std::vector<FamilyFacts> gemma4_sizes = [] {
        std::vector<FamilyFacts> v;
        for (const Gemma4Size& s : kGemma4Sizes) v.push_back(gemma4_facts(s.served_name));
        return v;
    }();
    for (size_t i = 0; i < std::size(kGemma4Sizes); ++i)
        if (key == kGemma4Sizes[i].key) return gemma4_sizes[i];
    // Qwen4-35B-A3B: Flash-Next's engine path, the file's MTP block drafting; its sampling the file's
    // general.sampling (its only set: the model card's thinking mode)
    static const json qwen4_card = {{"temperature", 1.0}, {"top_p", 0.95}, {"top_k", 20}};
    static const FamilyFacts qwen4{.served_name = "qwen4-35b-a3b",
                                   .preset = "qwen4-35b-a3b-ud-q4_k_xl",
                                   .sampling_thinking = qwen4_card,
                                   .sampling_plain = qwen4_card,
                                   .lends_main_only = "",
                                   .drafts = DraftSource::kMtpBlock,
                                   .expert_tiers = true};
    return key == kQwen4Family ? qwen4 : family_facts(model_family_from_arch(key));
}

const FamilyFacts& family_facts(ModelFamily family) {
    // the model cards' sets: Qwen3.8-Flash-Next's and Qwen3.8-27B's; Qwen3.6-35B-A3B's general-task sets; Inkling 2
    // Mini's, the plain distribution (of the 64 likeliest here)
    static const json qwen_thinking = {{"temperature", 1.0}, {"top_p", 0.95}, {"top_k", 20}};
    static const json qwen_plain = {{"temperature", 0.7}, {"top_p", 0.8}, {"top_k", 20}, {"presence_penalty", 1.5}};
    static const json qwen36_thinking = {
        {"temperature", 1.0}, {"top_p", 0.95}, {"top_k", 20}, {"presence_penalty", 1.5}};
    static const json inkling_card = {{"temperature", 1.0}, {"top_p", 1.0}, {"top_k", kernels::kTopKMax}};
    static const json none = json::object();
    static const FamilyFacts flash{.served_name = "qwen3.8-flash-next",
                                   .preset = "ud-q4_k_xl",
                                   .sampling_thinking = qwen_thinking,
                                   .sampling_plain = qwen_plain,
                                   .lends_main_only = "",
                                   .drafts = DraftSource::kDraftLayer,
                                   .expert_tiers = true};
    static const FamilyFacts qwen36{.served_name = "qwen3.6-35b-a3b",
                                    .preset = "qwen36-ud-q4_k_xl",
                                    .sampling_thinking = qwen36_thinking,
                                    .sampling_plain = qwen_plain,
                                    .lends_main_only = "",
                                    .drafts = DraftSource::kMtpBlock,
                                    .expert_tiers = false};
    static const FamilyFacts qwen38{.served_name = "qwen3.8-27b",
                                    .preset = "qwen38-27b-ud-q6_k_m",
                                    .sampling_thinking = qwen_thinking,
                                    .sampling_plain = qwen_plain,
                                    .lends_main_only = "",
                                    .drafts = DraftSource::kMtpBlock,
                                    .expert_tiers = false};
    static const FamilyFacts hy4{.served_name = "hy4-flash",
                                 .preset = "hy4-flash-q4_k_m",
                                 .sampling_thinking = none,
                                 .sampling_plain = none,
                                 .lends_main_only = "Hy4-flash's engine lends on its main GPU alone",
                                 .drafts = DraftSource::kDFly2,
                                 .expert_tiers = true};
    static const FamilyFacts inkling2{.served_name = "inkling-2-mini",
                                      .preset = "inkling2-mini-ud-iq4_xs",
                                      .sampling_thinking = inkling_card,
                                      .sampling_plain = inkling_card,
                                      .lends_main_only = "Inkling 2's engine lends on its own GPU alone",
                                      .drafts = DraftSource::kDSpark,
                                      .expert_tiers = false};
    static const FamilyFacts gemma4 = gemma4_facts("gemma-4");
    static const FamilyFacts unknown{.served_name = "qwen3.8-flash-next",
                                     .preset = "",
                                     .sampling_thinking = none,
                                     .sampling_plain = none,
                                     .lends_main_only = "",
                                     .drafts = DraftSource::kNone,
                                     .expert_tiers = false};
    switch (family) {
        case ModelFamily::Qwen4Exp: return flash;
        case ModelFamily::Qwen35Moe: return qwen36;
        case ModelFamily::Qwen35: return qwen38;
        case ModelFamily::HyV4Flash: return hy4;
        case ModelFamily::Inkling2: return inkling2;
        case ModelFamily::Gemma4: return gemma4;
        case ModelFamily::Unknown: break;
    }
    return unknown;
}

}   // namespace lamina
