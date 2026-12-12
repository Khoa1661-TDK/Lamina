// src/core/model_check.cpp - the model files the engine takes, decided from their headers alone (model_check.hpp).
// Each rule is a load's own, in its words; the load's place is named beside it.
#include "lamina/core/model_check.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/artifact/model_family.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/lora_limits.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/core/pack_image.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/kernel_limits.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/hy4/kernel_limits.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/inkling2/kernel_limits.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include "ggml.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

// GgmlType's ids are ggml.h's, for every type ggml has
#define LAMINA_GGML_ID(T) static_assert(lamina::GgmlType::T == (int) GGML_TYPE_##T);
LAMINA_GGML_ID(F32)
LAMINA_GGML_ID(F16)
LAMINA_GGML_ID(Q4_0)
LAMINA_GGML_ID(Q4_1)
LAMINA_GGML_ID(Q5_0)
LAMINA_GGML_ID(Q5_1)
LAMINA_GGML_ID(Q8_0)
LAMINA_GGML_ID(Q8_1)
LAMINA_GGML_ID(Q2_K)
LAMINA_GGML_ID(Q3_K)
LAMINA_GGML_ID(Q4_K)
LAMINA_GGML_ID(Q5_K)
LAMINA_GGML_ID(Q6_K)
LAMINA_GGML_ID(Q8_K)
LAMINA_GGML_ID(IQ2_XXS)
LAMINA_GGML_ID(IQ2_XS)
LAMINA_GGML_ID(IQ3_XXS)
LAMINA_GGML_ID(IQ1_S)
LAMINA_GGML_ID(IQ4_NL)
LAMINA_GGML_ID(IQ3_S)
LAMINA_GGML_ID(IQ2_S)
LAMINA_GGML_ID(IQ4_XS)
LAMINA_GGML_ID(I8)
LAMINA_GGML_ID(I16)
LAMINA_GGML_ID(I32)
LAMINA_GGML_ID(I64)
LAMINA_GGML_ID(F64)
LAMINA_GGML_ID(IQ1_M)
LAMINA_GGML_ID(BF16)
LAMINA_GGML_ID(TQ1_0)
LAMINA_GGML_ID(TQ2_0)
LAMINA_GGML_ID(MXFP4)
LAMINA_GGML_ID(NVFP4)
LAMINA_GGML_ID(Q1_0)
LAMINA_GGML_ID(Q2_0)
LAMINA_GGML_ID(F8_E4M3)
#undef LAMINA_GGML_ID
static_assert(GGML_TYPE_COUNT == lamina::GgmlType::F8_E4M3 + 1, "a GgmlType id for each of ggml's types");

namespace lamina::core {
namespace {

namespace K = lamina::kernels;
namespace C = lamina::kernels::cpu;

/// A check's first problem: once one is kept, every lookup after it passes (each family's rules in its own order)
class FirstProblem {
public:
    explicit FirstProblem(const GgufModel& m) : m_(m) {}
    /// `name`'s tensor; null when a problem came before, or it is missing ("missing NAME" then the problem)
    const TensorInfo* find(const std::string& name) {
        const TensorInfo* t = m_.find(name);
        if (t == nullptr && bad_.empty()) bad_ = "missing " + name;
        return bad_.empty() ? t : nullptr;
    }
    /// `name`'s tensor read by a reader whose `why(name, tensor)` says what it does not take ("": all)
    template <class Why> void need(const std::string& name, Why why) {
        if (const TensorInfo* t = find(name)) bad_ = why(name, *t);
    }
    bool ok() const { return bad_.empty(); }
    const std::string& problem() const { return bad_; }

private:
    const GgufModel& m_;
    std::string bad_;
};

/// GgufLoader::f32's types
std::string floats_problem(const std::string& name, const TensorInfo& t) {
    return tensor_floats_reads(t) ? std::string() : name + " is " + t.type_name() + ", expected F32, BF16, F16 or Q8_0";
}
/// the native MMVQ's types
std::string mmvq_problem(const std::string& name, const TensorInfo& t) {
    return K::native_mmvq_supported((int) t.type)
               ? std::string()
               : name + " is " + t.type_name() + ", which the native MMVQ does not take";
}
/// a type the engine dequantizes
std::string dequant_problem(const std::string& name, const TensorInfo& t) {
    return floats_readable(t.type) ? std::string() : name + " is " + t.type_name() + ", which has no dequantizer here";
}

// the experts as the run reads them: the pack (every tensor of a form or kernels, the routers and experts, the
// rotation: PackImage::build, in `pack`), the layout for the CPU pool and the GPUs, each layer's kernels, the count
// and widths the arena and the kernels take
std::string flash_experts_problem(const std::vector<std::string>& shards, const ModelGeometry& g,
                                  const FileCheckOptions& o, PackImage& pack) {
    // the exact kernels sum as ggml's x86-64 dots do (native_expert.hpp); an arm64 pool runs ggml's ARM dots
    if (o.expert_exact && !LAMINA_X86)
        return "--expert-math exact reproduces the CPU arithmetic of x86-64 builds, and this build's CPU experts run "
               "ggml's arm64 dot products: use --expert-math fast";
    std::string err;
    if (!PackImage::build(shards, pack, err)) return err;
    C::ExpertLayout lay;
    if (!C::expert_layout_of(pack.experts(), g.n_layers, pack.hadamard(), lay, err)) return err;
    const int q5k_mins = C::ggml_q5_K_mins_rounding();
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        const C::NativeFmt& f = lay.fmt[(size_t) l];
        if (!K::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
            return "layer " + std::to_string(l) + "'s experts (GGML types " + std::to_string(f.gu_type) + " / " +
                   std::to_string(f.d_type) + ") have no GPU kernels";
        if (o.expert_exact && (!K::native_expert_exact_supported(f.gu_type, f.d_type, f.gu_act, f.d_act) ||
                               ((f.gu_type == GgmlType::Q5_K || f.d_type == GgmlType::Q5_K) && q5k_mins < 0)))
            return "--expert-math exact has no bit-exact GPU kernels for layer " + std::to_string(l) +
                   "'s experts (GGML types " + std::to_string(f.gu_type) + " / " + std::to_string(f.d_type) +
                   ", activations " + std::to_string(f.gu_act) + " / " + std::to_string(f.d_act) +
                   "; Q5_K needs this build's ggml rounding known); use --expert-math fast";
    }
    // the arena takes the metadata's expert count (ArenaExpertSource::open)
    if (lay.n_expert != g.n_expert)
        return "the model's routers take " + std::to_string(lay.n_expert) + " experts a layer, its expert_count is " +
               std::to_string(g.n_expert) +
               " (ArenaExpertSource: the expert layout was loaded for a different geometry)";
    // the experts' widths, the layout's against the metadata's (the kernels are the shape's)
    if (lay.fmt[0].n_embd != g.n_embd || lay.fmt[0].n_ff != g.n_ff)
        return "the experts are " + std::to_string(lay.fmt[0].n_embd) + " x " + std::to_string(lay.fmt[0].n_ff) +
               ", the metadata's widths " + std::to_string(g.n_embd) + " x " + std::to_string(g.n_ff);
    return {};
}

// the token embedding (NativeEmbed::load: its rows dequantized on the GPU), the dense matrices served in their GGUF
// form (NativeDense::load), every shard's directory checked, the hyper-connection matrices in 8 bits (HcQ8::load)
std::string flash_dense_problem(const GgufModel& m, const ModelGeometry& g, const FileCheckOptions& o) {
    if (std::string e = NativeEmbed::problem(m, g.n_embd, g.n_vocab); !e.empty()) return e;
    if (std::string e = dense_spans_problem(m); !e.empty()) return e;
    bool any = false;
    for (size_t s = 0; s < m.size(); ++s)
        for (const TensorInfo& t : m.shard(s).tensors()) {
            if (!native_dense_served(t.name, t.type, true, g.n_layers)) continue;
            if (t.shape.size() != 2 || t.shape[0] > INT_MAX || t.shape[1] > INT_MAX ||
                (t.type == GgmlType::BF16 && t.shape[0] % 2 != 0))
                return "native dense: incompatible matrix " + t.name;
            any = true;
        }
    if (!any) return "native dense: no supported GDN/QSA matrices in supplied shards";
    if (o.hc_q8)
        for (size_t s = 0; s < m.size(); ++s)
            for (const TensorInfo& t : m.shard(s).tensors()) {
                if (!hc_q8_name(t.name, g.n_layers) || !hc_q8_type(t.type)) continue;
                if (t.shape.size() != 2 || t.shape[0] % 32 != 0)
                    return "hc q8: " + t.name + " has another shape (" + t.type_name() + ")";
            }
    return {};
}

// the PLE table (PleTable::open: its shape, its row format, its span in the file) and the PLE's weights
std::string flash_ple_problem(const GgufModel& m, const ModelGeometry& g, const std::vector<std::string>& shards,
                              const FileCheckOptions& o) {
    if (std::string e = ple_table_problem(o.ple_gguf.empty() ? K::ple_table_shard(shards) : o.ple_gguf); !e.empty())
        return e;
    for (const char* n : {"ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight",
                          "ple_norm_conv.weight", "ple_conv1d.weight"})
        if (m.find(block_name(g.ple_layer, n)) == nullptr)
            return "the pack has no " + block_name(g.ple_layer, "ple_*") +
                   " tensors, so the PLE cannot be wired - and running without it is a DIFFERENT MODEL";
    return {};
}

// what the verify window and the prompt path read of each layer (layout.hpp's FlashLayer, which both bind): every
// tensor there, the projections served natively (an MMVQ type); then the final mixer's and the head (NativeHead::load)
std::string flash_layers_problem(const GgufModel& m, const ModelGeometry& g) {
    for (int64_t l = 0; l < g.n_layers; ++l) {
        std::string bad;
        const FlashLayer names;
        for_each_flash_tensor(names, is_qsa_layer(g, l), [&](const char* n, const WeightRef* const&) {
            const std::string name = block_name(l, n);
            const TensorInfo* t = m.find(name);
            if (!bad.empty()) return;
            if (t == nullptr) bad = name + " is missing";
            else if (native_dense_name(name, true, g.n_layers) &&
                     !(native_dense_served(t->name, t->type, true, g.n_layers) && t->shape.size() == 2))
                bad = "verify: " + name + " is not served natively (" + t->type_name() +
                      ", a type the engine has no kernels for)";
        });
        if (!bad.empty()) return bad;
    }
    for (const char* n : {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"})
        if (m.find(n) == nullptr) return std::string("verify: ") + n + " is missing";
    return NativeHead::problem(m, g.n_embd);
}

// the model's own MTP block, its drafter where no file is named (MtpDrafter::load_nextn): what it reads
std::string flash_mtp_problem(const GgufModel& m, const ModelGeometry& g) {
    if (std::string e = mtp_fold_problem(m.meta(), g.n_layers); !e.empty()) return e + " (--no-mtp leaves it out)";
    for (const char* n : {"nextn.eh_proj.weight",
                          "nextn.enorm.weight",
                          "nextn.hnorm.weight",
                          "nextn.hc_head_norm.weight",
                          "nextn.hc_head_down.weight",
                          "nextn.hc_head_up.weight",
                          "attn_q.weight",
                          "attn_k.weight",
                          "attn_v.weight",
                          "attn_output.weight",
                          "attn_q_norm.weight",
                          "attn_k_norm.weight",
                          "hc_attn_norm.weight",
                          "hc_attn_down.weight",
                          "hc_attn_up.weight",
                          "hc_attn_inject.weight",
                          "hc_ffn_norm.weight",
                          "hc_ffn_down.weight",
                          "hc_ffn_up.weight",
                          "hc_ffn_inject.weight",
                          "ffn_gate_inp.weight",
                          "ffn_gate_inp_shexp.weight",
                          "ffn_gate_shexp.weight",
                          "ffn_up_shexp.weight",
                          "ffn_down_shexp.weight",
                          "ffn_gate_exps.weight",
                          "ffn_up_exps.weight",
                          "ffn_down_exps.weight"})
        if (m.find(block_name(g.n_layers, n)) == nullptr)
            return "the model's MTP block: " + block_name(g.n_layers, n) + " is missing (--no-mtp leaves it out)";
    const TensorInfo* tg = m.find(block_name(g.n_layers, "ffn_gate_exps.weight"));
    const TensorInfo* td = m.find(block_name(g.n_layers, "ffn_down_exps.weight"));
    if (std::string e = mtp_experts_problem(tg->type, td->type, g.n_embd, g.n_ff); !e.empty())
        return e + " (--no-mtp leaves it out)";
    return {};
}

}   // namespace

FileCheckOptions file_check_options(const std::vector<std::string>& args) {
    FileCheckOptions o;
    for (size_t i = 0; i < args.size(); ++i) {
        std::string a = args[i], v;
        const size_t eq = a.find('=');
        const bool joined = a.rfind("--", 0) == 0 && eq != std::string::npos;
        if (joined) {
            v = a.substr(eq + 1);
            a.resize(eq);
        }
        auto value = [&]() -> std::string {
            if (joined) return v;
            return i + 1 < args.size() ? args[++i] : std::string();
        };
        if (a == "--ple-gguf") o.ple_gguf = value();
        else if (a == "--hc-q8") o.hc_q8 = true;
        else if (a == "--no-hc-q8") o.hc_q8 = false;
        else if (a == "--expert-math") o.expert_exact = value() == "exact";
        else if (a == "--no-mtp") o.mtp = false;
        else if (a == "--vision") o.vision = true;
        else if (a == "--no-vision") o.vision = false;
        else if (a == "--emb") o.vision = !value().empty();
        else if (std::find(drafter_flags().begin(), drafter_flags().end(), a) != drafter_flags().end()) {
            // a drafter file leaves the block out; --mtp N, a number, is a draft count (Hy4-flash's start keeps it)
            const std::string f = value();
            if (!f.empty() && is_drafter_flag(a, f)) o.mtp = false;
        }
    }
    return o;
}

std::string flash_file_problem(const std::vector<std::string>& shards, const FileCheckOptions& o, PackImage* out) {
    if (shards.empty()) return "--native MODEL.gguf is required";
    // the PLE table's file (generate.cpp, before the pack)
    if (o.ple_gguf.empty() && K::ple_table_shard(shards).empty())
        return "no shard of the --native model holds per_layer_token_embd; name the file with --ple-gguf";
    // the architecture and the geometry the kernels are built for (NativeDense / NativeHead: check_architecture), the
    // file's geometry as the run reads it (FlashEngine::read_model)
    ModelGeometry g;
    try {
        const GgufFile first(shards.front());
        if (std::string e = check_architecture(first); !e.empty()) return e;
        if (std::string e = read_geometry(first, g); !e.empty()) return e;
    } catch (const std::exception& e) {
        return e.what();
    }
    PackImage pack;
    if (std::string e = flash_experts_problem(shards, g, o, pack); !e.empty()) return e;
    try {
        const GgufModel m(shards);
        if (std::string e = flash_dense_problem(m, g, o); !e.empty()) return e;
        if (std::string e = flash_ple_problem(m, g, shards, o); !e.empty()) return e;
        if (std::string e = flash_layers_problem(m, g); !e.empty()) return e;
        // every tensor of the trunk and the head at the geometry's shape (family_layout.hpp's table): the run's buffers
        // and the verify window's widths are the geometry's, the prompt path's products the weight's (a matrix of more
        // rows writes past its buffer)
        if (std::string e; !check_gguf_layout(m, g, e)) return e;
        if (o.mtp && g.n_mtp_layers > 0)
            if (std::string e = flash_mtp_problem(m, g); !e.empty()) return e;
    } catch (const std::exception& e) {
        return e.what();
    }
    if (out != nullptr) *out = std::move(pack);
    return {};
}

std::string qwen35_file_problem(const GgufModel& m, ModelGeometry* g_out, int64_t* top_k_out, size_t* checked) {
    ModelGeometry g;
    std::string err;
    if (!geometry_from_gguf(m.meta(), g, err)) return err;
    if (g.family != ModelFamily::Qwen35Moe && g.family != ModelFamily::Qwen35)
        return "this path runs Qwen3.6-35B-A3B (qwen35moe) and Qwen3.8-27B (qwen35) files";
    const bool moe = g.family == ModelFamily::Qwen35Moe;
    size_t n_checked = 0;
    if (!check_gguf_layout(m, g, err, &n_checked)) return err;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_head_kv < 1 ||
        g.n_head % g.n_head_kv != 0 || g.n_head / g.n_head_kv > 8)
        return "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 8 query heads a KV head)";
    if (moe && !lamina::kernels::native_router_topk_supported(g.n_expert, g.n_expert_used))
        return "qwen35moe.expert_count = " + std::to_string(g.n_expert) +
               " at expert_used_count = " + std::to_string(g.n_expert_used) + ", the router kernels are compiled for " +
               std::to_string(lamina::kernels::kRouteExperts) + " and " +
               std::to_string(lamina::kernels::kRoutePrunedExperts) + " at " +
               std::to_string(lamina::kernels::kRoutePicks) + " and " +
               std::to_string(lamina::kernels::kRouteA3BExperts) + " at " +
               std::to_string(lamina::kernels::kRouteA3BPicks);
    // each tensor's type as load() reads it (q36_load.cpp): f32 (upload_f32), mat (the native MMVQ), the experts
    FirstProblem fp(m);
    auto f32 = [&](const std::string& name) { fp.need(name, floats_problem); };
    auto mat = [&](const std::string& name) { fp.need(name, mmvq_problem); };
    const bool has_mtp = g.n_mtp_layers > 0;
    for (int64_t l = 0; l < g.n_layers + (has_mtp ? 1 : 0) && fp.ok(); ++l) {
        const bool attn = l == g.n_layers || is_qsa_layer(g, l);
        f32(block_name(l, "attn_norm.weight"));
        f32(block_name(l, "post_attention_norm.weight"));
        if (!attn) {
            mat(block_name(l, "attn_qkv.weight"));
            mat(block_name(l, "attn_gate.weight"));
            mat(block_name(l, "ssm_out.weight"));
            for (const char* n : {"ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight",
                                  "ssm_norm.weight"})
                f32(block_name(l, n));
        } else {
            for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"})
                mat(block_name(l, n));
            f32(block_name(l, "attn_q_norm.weight"));
            f32(block_name(l, "attn_k_norm.weight"));
        }
        if (!moe) {
            for (const char* n : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) mat(block_name(l, n));
            continue;
        }
        f32(block_name(l, "ffn_gate_inp.weight"));
        for (const char* n : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
            mat(block_name(l, n));
        f32(block_name(l, "ffn_gate_inp_shexp.weight"));
        if (!fp.ok()) break;
        const TensorInfo* tg = m.find(block_name(l, "ffn_gate_exps.weight"));
        const TensorInfo* tu = m.find(block_name(l, "ffn_up_exps.weight"));
        const TensorInfo* td = m.find(block_name(l, "ffn_down_exps.weight"));
        if (!tg || !tu || !td)
            return "missing " + block_name(l, !tg   ? "ffn_gate_exps.weight"
                                              : !tu ? "ffn_up_exps.weight"
                                                    : "ffn_down_exps.weight");
        if (tg->type != tu->type) return block_name(l, "ffn_gate_exps / ffn_up_exps differ in type");
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff))
            return block_name(l, "experts are ") + tg->type_name() + "/" + td->type_name() +
                   ", which the native expert kernels do not take";
    }
    if (has_mtp && fp.ok()) {
        mat(block_name(g.n_layers, "nextn.eh_proj.weight"));
        for (const char* n : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"})
            f32(block_name(g.n_layers, n));
    }
    f32("output_norm.weight");
    mat("output.weight");
    if (!fp.ok()) return fp.problem();
    const TensorInfo* t = m.find("token_embd.weight");
    if (t == nullptr) return "missing token_embd.weight";
    if (!K::iq_embed_supported((int) t->type, (int64_t) t->shape[0]))
        return std::string("token_embd.weight is ") + t->type_name() + ", which the GPU embedding does not take";
    if (g_out) *g_out = g;
    if (top_k_out) *top_k_out = g.n_expert_used;
    if (checked) *checked = n_checked;
    return {};
}

std::string hy4_file_problem(const GgufModel& m, const FileCheckOptions& o) {
    hy4::Geometry g;
    if (std::string e = hy4::read_geometry(m.meta(), g); !e.empty()) return e;
    if (std::string e = hy4::check_layout(m, g); !e.empty()) return e;
    if (std::string e = hy4::kernel_limits(g); !e.empty()) return e;
    // each tensor's type as load() reads it (hy4_load.cpp): the Loader's f32 and mat, and the named ones
    FirstProblem fp(m);
    auto find = [&](const std::string& name) { return fp.find(name); };
    auto f32 = [&](const std::string& name) { fp.need(name, floats_problem); };   // (GgufLoader::f32 reads them)
    auto mat = [&](const std::string& name) { fp.need(name, hy4::dense_matrix_problem); };
    if (const TensorInfo* t = find("per_layer_token_embd.weight"); t && t->type != GgmlType::F8_E4M3)
        return "per_layer_token_embd.weight is " + std::string(t->type_name()) + ", expected F8_E4M3";
    if (const TensorInfo* t = find("token_embd.weight"); t && !K::iq_embed_supported((int) t->type, g.n_embd))
        return std::string("token_embd.weight is ") + t->type_name() + " with rows of " + std::to_string(g.n_embd) +
               " values, which iq_embed_rows does not read";
    for (const char* n :
         {"output_norm.weight", "output_hc_fn.weight", "output_hc_base.weight", "output_hc_scale.weight"})
        f32(n);
    if (const TensorInfo* t = find("output.weight"); t && t->type != GgmlType::BF16)
        return std::string("output.weight is ") + t->type_name() + ", expected BF16";
    if (!fp.ok()) return fp.problem();
    const bool has_mtp = o.mtp && g.n_mtp > 0;
    for (int64_t l = 0; l < g.n_layers + (has_mtp ? 1 : 0) && fp.ok(); ++l) {
        const bool mtp = l >= g.n_layers;
        const std::string at = "blk." + std::to_string(l), p = at + ".";
        const bool swa = g.swa[(size_t) l] != 0, has_idx = g.has_indexer(l), dense = !mtp && l < g.n_dense;
        const int eng = mtp ? -1 : g.engram_index(l);
        if (!swa && !has_idx) return at + ": a sparse layer without an indexer, which this path does not run";
        for (const char* n : {"attn_norm.weight", "attn_sinks.weight", "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
                              "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"})
            f32(p + n);
        for (const char* n : {"attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_k_b.weight",
                              "attn_v_b.weight", "attn_output.weight", "attn_gate.weight"})
            mat(p + n);
        if (mtp) {
            mat(p + "nextn.eh_proj.weight");
            for (const char* n : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"})
                f32(p + n);
        } else {
            for (const char* n : {"hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
                                  "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight"})
                f32(p + n);
        }
        if (has_idx) {
            for (const char* n : {"indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer_compressor_value.weight",
                                  "indexer_compressor_gate.weight"})
                mat(p + n);
            for (const char* n : {"indexer.k_norm.weight", "indexer_compressor_ape.weight",
                                  "indexer_compressor_norm.weight", "indexer.proj.weight"})
                f32(p + n);
        }
        if (eng >= 0) {
            mat(p + "engram_kv.weight");
            for (const char* n : {"engram_kv_b.weight", "engram_gate.weight", "engram_lookup_norm.weight",
                                  "engram_pre_gamma.weight", "engram_hc_scale.weight"})
                f32(p + n);
        }
        if (dense) {
            for (const char* n : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) mat(p + n);
            continue;
        }
        f32(p + "ffn_gate_inp.weight");
        f32(p + "exp_probs_b.bias");
        for (const char* n : {"ffn_routed_down.weight", "ffn_routed_up.weight", "ffn_gate_shexp.weight",
                              "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
            mat(p + n);
        if (!fp.ok()) break;
        // the routed experts (load()'s blobs): gate and up of one type, the CPU and GPU kernels' format, their layout
        const TensorInfo *tg = find(p + "ffn_gate_exps.weight"), *tu = find(p + "ffn_up_exps.weight"),
                         *td = find(p + "ffn_down_exps.weight");
        if (!fp.ok()) break;
        if (tg->type != tu->type) return p + "ffn_gate_exps and ffn_up_exps differ in type";
        const hy4::ExpertTypes et = hy4::expert_types(tg->type, td->type);
        C::NativeFmt fmt;
        std::string err;
        if (!C::native_fmt(et.gate_up, et.down, g.n_latent, g.n_ff_exp, fmt, err)) return p + "routed experts: " + err;
        const size_t gsz = (size_t) (tensor_payload_bytes(*tg) / (uint64_t) g.n_expert);
        const size_t dsz = (size_t) (tensor_payload_bytes(*td) / (uint64_t) g.n_expert);
        if (!et.bf16 && (gsz != fmt.up_off || 2 * gsz + dsz != fmt.bytes))
            return p + "routed experts: unexpected blob layout";
    }
    if (!fp.ok()) return fp.problem();
    // pictures: the vocabulary's token for a picture's rows (run_engine)
    if (o.vision && m.meta().find_string("tokenizer.ggml.tokens", lamina::hy4::kImagePadToken) < 0)
        return "the model's vocabulary has no image pad token, so --vision has no cells to fill";
    return {};
}

namespace {
/// Whether Gemma 4's path multiplies by a dense matrix of `type`: the native MMVQ's formats (q8_1 activations), F16
/// and BF16 (float activations)
bool gemma4_matrix_type(int type) {
    return K::native_mmvq_supported(type) || type == GgmlType::F16 || type == GgmlType::BF16;
}

/// Gemma 4's dense matrices (gemma4_matrix_type)
std::string gemma4_matrix_problem(const std::string& name, const TensorInfo& t) {
    return gemma4_matrix_type((int) t.type) ? std::string()
                                            : name + " is " + t.type_name() + ", which Gemma 4's products do not take";
}
}   // namespace

std::string gemma4_file_problem(const GgufModel& m) {
    gemma4::Geometry g;
    if (std::string e = gemma4::read_geometry(m.meta(), g); !e.empty()) return e;
    if (std::string e = gemma4::check_layout(m, g); !e.empty()) return e;
    if (std::string e = gemma4::kernel_limits(g); !e.empty()) return e;
    // each tensor as load() reads it (gemma4_load.cpp): floats, the native MMVQ's matrices, the embedding's rows (the
    // head's too), the experts' blobs
    FirstProblem fp(m);
    auto f32 = [&](const std::string& name) { fp.need(name, floats_problem); };
    auto mat = [&](const std::string& name) { fp.need(name, gemma4_matrix_problem); };
    if (const TensorInfo* t = fp.find("token_embd.weight");
        t && (!K::iq_embed_supported((int) t->type, g.n_embd) || !gemma4_matrix_type((int) t->type)))
        return std::string("token_embd.weight is ") + t->type_name() + " with rows of " + std::to_string(g.n_embd) +
               " values, which the embedding and the head do not read";
    f32("output_norm.weight");
    f32("rope_freqs.weight");
    if (g.n_ple > 0) {   // the per-layer inputs' table (its rows gathered as the embedding's) and their projection
        if (const TensorInfo* t = fp.find("per_layer_token_embd.weight");
            t && !K::iq_embed_supported((int) t->type, g.n_ple * g.n_layers))
            return std::string("per_layer_token_embd.weight is ") + t->type_name() +
                   ", whose rows the engine does not read";
        mat("per_layer_model_proj.weight");
        f32("per_layer_proj_norm.weight");
    }
    for (int64_t l = 0; l < g.n_layers && fp.ok(); ++l) {
        const std::string at = "blk." + std::to_string(l), p = at + ".";
        const bool own_kv = g.kv_layer(l) == l;
        for (const char* n : {"attn_norm.weight", "attn_q_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                              "post_ffw_norm.weight"})
            f32(p + n);
        for (const char* n :
             {"attn_q.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
            mat(p + n);
        if (own_kv) {
            f32(p + "attn_k_norm.weight");
            mat(p + "attn_k.weight");
            if (m.find(p + "attn_v.weight") != nullptr) mat(p + "attn_v.weight");
        }
        if (m.find(p + "layer_output_scale.weight") != nullptr) f32(p + "layer_output_scale.weight");
        if (g.n_ple > 0) {
            mat(p + "inp_gate.weight");
            mat(p + "proj.weight");
            f32(p + "post_norm.weight");
        }
        if (!g.moe() || !fp.ok()) continue;
        for (const char* n : {"ffn_gate_inp.weight", "ffn_gate_inp.scale", "pre_ffw_norm_2.weight",
                              "post_ffw_norm_1.weight", "post_ffw_norm_2.weight"})
            f32(p + n);
        if (m.find(p + "ffn_down_exps.scale") != nullptr) f32(p + "ffn_down_exps.scale");
        const TensorInfo* tg = fp.find(p + "ffn_gate_up_exps.weight");
        const TensorInfo* td = fp.find(p + "ffn_down_exps.weight");
        if (!tg || !td) break;
        // (MXFP4 too, whose FP4 tensor-core activations need no row scales, not NVFP4, which needs them; BF16 gate/up
        // and down both, on float activations)
        const bool nvfp4 = tg->type == GgmlType::NVFP4 || td->type == GgmlType::NVFP4,
                   bf16 = tg->type == GgmlType::BF16 && td->type == GgmlType::BF16,
                   some_bf16 = tg->type == GgmlType::BF16 || td->type == GgmlType::BF16;
        if (!bf16 && (nvfp4 || some_bf16 ||
                      !K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff_exp, true)))
            return at + ": experts of " + tg->type_name() + " gate/up and " + td->type_name() +
                   " down rows, which the expert kernels do not read at this geometry";
    }
    return fp.ok() ? std::string() : fp.problem();
}

std::string gemma4_drafter_problem(const GgufModel& d, const gemma4::Geometry& g) {
    gemma4::DraftGeometry dg;
    if (std::string e = gemma4::read_draft_geometry(d.meta(), dg); !e.empty()) return e;
    std::string e = gemma4::draft_fits(dg, g);
    if (e.empty()) e = gemma4::head_limits(dg);
    if (!e.empty()) return d.meta().path() + ": " + e;
    // each matrix as load_drafter reads it (gemma4_load.cpp)
    FirstProblem fp(d);
    auto mat = [&](const std::string& name) { fp.need(name, gemma4_matrix_problem); };
    for (const char* n : {"nextn.pre_projection.weight", "nextn.post_projection.weight", "token_embd.weight"}) mat(n);
    for (int64_t l = 0; l < dg.n_layers && fp.ok(); ++l)
        for (const char* n :
             {"attn_q.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
            mat(block_name(l, n));
    return fp.ok() ? std::string() : d.meta().path() + ": " + fp.problem();
}

std::string inkling2_file_problem(const GgufModel& m, const FileCheckOptions& o) {
    inkling2::Geometry g;
    if (std::string e = inkling2::read_geometry(m.meta(), g); !e.empty()) return e;
    if (std::string e = inkling2::check_layout(m, g); !e.empty()) return e;
    if (std::string e = inkling2::kernel_limits(g); !e.empty()) return e;
    const int64_t N = g.n_embd, E = g.n_expert;
    // the experts (load(): the kernels' formats at this geometry, E blobs of the layout's rows)
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string at = "blk." + std::to_string(l), p = at + ".";
        const TensorInfo* tg = m.find(p + "ffn_gate_up_exps.weight");
        const TensorInfo* td = m.find(p + "ffn_down_exps.weight");
        if (!tg || !td) return "missing " + p + (tg ? "ffn_down_exps.weight" : "ffn_gate_up_exps.weight");
        if (!K::native_expert_supported((int) tg->type, (int) td->type, N, g.n_ff, true))
            return at + ": experts of " + tg->type_name() + " gate/up and " + td->type_name() +
                   " down rows, which the "
                   "expert kernels do not read at this geometry";
        const K::NativeExpertLayout gl = K::native_expert_layout((int) tg->type, (int) td->type, N, g.n_ff);
        if (tensor_payload_bytes(*tg) != (uint64_t) E * gl.down_off ||
            tensor_payload_bytes(*td) != (uint64_t) E * (gl.bytes - gl.down_off))
            return at + ": the experts' tensors are not " + std::to_string(E) + " blobs of the layout's rows";
    }
    // each dense tensor as load() reads it (inkling2_load.cpp): floats (F32, or a type ggml dequantizes), mat
    FirstProblem fp(m);
    auto floats = [&](const std::string& name) { fp.need(name, dequant_problem); };
    auto mat = [&](const std::string& name) { fp.need(name, inkling2::matrix_problem); };
    if (const TensorInfo* t = fp.find("token_embd.weight"); t && !floats_readable(t->type))
        return dequant_problem("token_embd.weight", *t);
    floats("token_embd_norm.weight");
    floats("output_norm.weight");
    floats("output_res_query.weight");
    mat("output.weight");
    for (int64_t l = 0; l < g.n_layers && fp.ok(); ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_rel.weight", "attn_gate.weight",
                              "attn_output.weight"})
            mat(p + n);
        for (const char* n :
             {"attn_sink_proj.weight", "attn_q_clip.weight", "attn_rel_clip.weight", "attn_rel_bias.weight",
              "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight", "ffn_post_conv.weight"})
            floats(p + n);
        if (g.full(l)) {
            for (const char* n : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
                                  "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"})
                floats(p + n);
        } else {
            floats(p + "attn_norm.weight");
        }
        if (l > 0) floats(p + "attn_res_query.weight");
        for (const char* n : {"ffn_res_query.weight", "ffn_norm.weight", "ffn_gate_inp.weight"}) floats(p + n);
        // the optional ones where the file has them: the routing's bias, the experts' scales (load(): floats)
        for (const char* n : {"exp_probs_b.bias", "ffn_gate_up_exps.scale", "ffn_down_exps.scale"})
            if (m.find(p + n) != nullptr) floats(p + n);
        if (g.looped(l))
            for (int c = 0; c < inkling2::kCtrlCount; ++c) {
                floats(inkling2::msg_query_at(g, l, c).first);
                for (const char* part : {"down", "gain", "forget"}) floats(inkling2::ctrl_name(g, l, c, part));
            }
    }
    if (!fp.ok()) return fp.problem();
    // pictures: the token the chat template names for a picture's rows (run_engine)
    if (o.vision && inkling2::image_pad_token(m.meta()) < 0)
        return "the model's chat template names no token for a picture's rows, so --vision has no cells to fill";
    return {};
}

namespace {

/// An adapter's pair of rank-r matrices for one of the model's
struct AdapterPair {
    const TensorInfo *a = nullptr, *b = nullptr;
};
/// The pairs by the name of the matrix they adapt
using AdapterPairs = std::map<std::string, AdapterPair>;

/// The adapter's own keys (q36_load.cpp's lora_read) and its architecture: the model's (`g` its geometry), without a
/// model one of the families that take adapters.  "" or the refusal.
std::string lora_header_problem(const GgufFile& f, const GgufModel* m, ModelGeometry& g) {
    const std::string type = meta_string(f, "general.type"), kind = meta_string(f, "adapter.type"),
                      arch = meta_string(f, "general.architecture");
    if (type != "adapter") return "general.type is '" + type + "', not 'adapter' (a LoRA adapter's GGUF)";
    if (kind != "lora") return "adapter.type is '" + kind + "', not 'lora'";
    if (m != nullptr) {
        std::string err;
        if (!geometry_from_gguf(m->meta(), g, err)) return "the model: " + err;
        if (arch != architecture(m->meta()))
            return "an adapter of " + arch + ", the model is " + architecture(m->meta());
    } else if (const ModelFamily fam = model_family_from_arch(arch);
               fam != ModelFamily::Qwen35 && fam != ModelFamily::Qwen35Moe) {
        return "an adapter of " + (arch.empty() ? std::string("no architecture") : arch) +
               ": Lamina takes LoRA adapters on Qwen3.6-35B-A3B and Qwen3.8-27B (qwen35moe, qwen35)";
    }
    if (f.get("adapter.alora.invocation_tokens") != nullptr)
        return "an activated LoRA (aLoRA), which this path does not run";
    return {};
}

/// The adapter's tensors as `pairs` (its norms' vectors aside), each pair whole, its two matrices of one rank, of a
/// type the load reads and inside the file.  "" or the refusal.
std::string lora_pairs_problem(const GgufFile& f, AdapterPairs& pairs) {
    constexpr std::string_view kA = ".lora_a", kB = ".lora_b";
    for (const TensorInfo& t : f.tensors()) {
        const std::string& n = t.name;
        auto ends = [&](std::string_view s) {
            return n.size() > s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0;
        };
        if (ends(kA)) pairs[n.substr(0, n.size() - kA.size())].a = &t;
        else if (ends(kB)) pairs[n.substr(0, n.size() - kB.size())].b = &t;
        else if (!ends("_norm.weight")) return "the tensor " + n + " has an unexpected suffix";
    }
    for (const auto& [name, p] : pairs) {
        if (p.a == nullptr || p.b == nullptr)
            return "the pair of " + name + " lacks its " + (p.a ? "lora_b" : "lora_a");
        if (p.a->shape.size() != 2 || p.b->shape.size() != 2 || p.a->shape[1] != p.b->shape[0] || p.a->shape[1] == 0)
            return name + ": lora_a and lora_b do not pair (an adapter of llama.cpp's old finetune example?)";
        for (const TensorInfo* t : {p.a, p.b}) {
            if (!tensor_floats_reads(*t))   // (the load reads them through tensor_floats)
                return t->name + " is " + t->type_name() + ": F32, F16, BF16 or Q8_0 pairs only";
            // the load reads each pair from the mapped file (q36_load.cpp's load_loras): a truncated one, or a rank
            // no file holds, is refused here
            if (!f.in_bounds(*t)) return t->name + " (" + t->type_name() + ") has no known size inside the file";
        }
    }
    return pairs.empty() ? "no LoRA pairs" : std::string();
}

/// The pair of `name` against the model `m` of geometry `g`: a matrix the path computes (lora_target, load_loras), of
/// the pair's widths.  "" or the refusal.
std::string lora_target_problem(const std::string& name, const AdapterPair& p, const GgufModel& m,
                                const ModelGeometry& g) {
    static const std::set<std::string> mats = {
        "attn_qkv.weight",       "attn_gate.weight",    "ssm_out.weight",       "attn_q.weight", "attn_k.weight",
        "attn_v.weight",         "attn_output.weight",  "ffn_gate.weight",      "ffn_up.weight", "ffn_down.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
    int64_t n_in = 0, n_out = 0;
    std::string why;
    std::string_view rest;
    const int64_t l = lamina::block_layer(name, &rest);
    const std::string s(rest);
    const TensorInfo* t = m.find(name);
    auto take = [&] {
        if (t == nullptr || t->shape.size() < 2) {
            why = "the model has no such tensor";
            return;
        }
        n_in = (int64_t) t->shape[0];
        n_out = (int64_t) t->shape[1];
    };
    if (name == "output.weight") take();
    else if (name == "token_embd.weight") why = "this path takes no pair for the embedding";
    else if (l < 0 || l > g.n_layers || (l == g.n_layers && g.n_mtp_layers == 0)) why = "the model has no such tensor";
    else if (mats.count(s) != 0 || (s == "nextn.eh_proj.weight" && l == g.n_layers)) take();
    else if ((s == "ssm_alpha.weight" || s == "ssm_beta.weight") && t != nullptr && l < g.n_layers &&
             !is_qsa_layer(g, l)) {
        n_in = g.n_embd;
        n_out = g.ssm_v_heads;
    } else if (s.find("_exps.") != std::string::npos) why = "this path takes no pair for the routed experts";
    else if (s.rfind("ffn_gate_inp", 0) == 0)
        why = "this path takes no pair for the router or the shared expert's gate";
    else why = "the model has no such tensor";
    if (!why.empty()) return name + ": " + why;
    return lora_pair_problem(name, n_in, n_out, (int64_t) p.a->shape[0], (int64_t) p.b->shape[1],
                             (int64_t) p.a->shape[1]);
}

}   // namespace

std::string lora_file_problem(const GgufFile& f, const GgufModel* m) {
    ModelGeometry g;
    AdapterPairs pairs;
    if (std::string e = lora_header_problem(f, m, g); !e.empty()) return e;
    if (std::string e = lora_pairs_problem(f, pairs); !e.empty() || m == nullptr) return e;
    for (const auto& [name, p] : pairs)
        if (std::string e = lora_target_problem(name, p, *m, g); !e.empty()) return e;
    return {};
}

std::string ple_table_problem(const std::string& path) {
    K::PleTable table;
    K::PleIoOptions io;
    io.mode = K::PleIo::Mmap;   // (the header's checks alone: nothing of the table is read)
    std::string err;
    if (!table.open(path, err, io)) return err;
    return {};
}

std::string model_file_problem(const std::string& path, const FileCheckOptions& o) {
    try {
        const std::vector<std::string> shards = gguf_split_paths(path, !o.ple_gguf.empty());
        ModelFamily family = ModelFamily::Unknown;
        {
            const GgufFile first(shards.front());
            if (std::string e = check_architecture(first); !e.empty()) return e;
            family = model_family(first);
        }
        switch (family) {
            case ModelFamily::Qwen35Moe:
            case ModelFamily::Qwen35: return qwen35_file_problem(GgufModel(shards));
            case ModelFamily::HyV4Flash: return hy4_file_problem(GgufModel(shards), o);
            case ModelFamily::Inkling2: return inkling2_file_problem(GgufModel(shards), o);
            case ModelFamily::Gemma4: return gemma4_file_problem(GgufModel(shards));
            default: return flash_file_problem(shards, o);
        }
    } catch (const std::exception& e) {
        return e.what();
    }
}

}   // namespace lamina::core
