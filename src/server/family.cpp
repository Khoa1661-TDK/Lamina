// src/server/family.cpp - each model family's facts (family.hpp).
#include "family.hpp"

#include "lamina/core/geometry.hpp"
#include "lamina/kernels/sampler.hpp"

namespace lamina {

std::string family_key(const std::string& arch, int64_t n_embd) {
    const bool qwen4 =
        model_family_from_arch(arch) == ModelFamily::Qwen4Exp && core::shape_of_width(n_embd) == core::kShapeQwen4A3B;
    return qwen4 ? kQwen4Family : arch;
}

const FamilyFacts& family_facts(const std::string& key) {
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
    static const json nemo_card = {{"temperature", 1.0}, {"top_p", 1.0}, {"min_p", 0.005}};
    static const FamilyFacts nemochonk{.served_name = "nemochonk-nano",
                                       .preset = "nemochonk-nano-iq3_xxs",
                                       .sampling_thinking = nemo_card,
                                       .sampling_plain = nemo_card,
                                       .lends_main_only = "NemoChonk's engine lends on its main GPU alone",
                                       .drafts = DraftSource::kMtpBlock,
                                       .expert_tiers = true};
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
        case ModelFamily::NemoChonk: return nemochonk;
        case ModelFamily::Unknown: break;
    }
    return unknown;
}

}   // namespace lamina
