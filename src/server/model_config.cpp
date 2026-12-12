// src/server/model_config.cpp - the config -m builds, write-config and check (model_config.hpp).
#include "model_config.hpp"

#include "family.hpp"
#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cache_options.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/embedded.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/split.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "log.hpp"
#include "process.hpp"
#include "runconfig.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <thread>
#include <utility>

namespace lamina {
namespace fs = std::filesystem;
namespace {

std::string fixed(double v, int digits = 1) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}
std::string gib(double bytes) { return fixed(bytes / kGiB) + " GiB"; }
std::string gb(double bytes) { return fixed(bytes / 1e9) + " GB"; }

int64_t meta_int(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    return v != nullptr && v->is_int() ? (int64_t) v->u : 0;
}

/// a routed expert tensor: blk.N.ffn_gate_exps, ffn_up_exps, ffn_down_exps or ffn_gate_up_exps
bool expert_tensor(const std::string& name) {
    static const std::regex re(R"(^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight$)");
    return std::regex_match(name, re);
}

/// the name clients see: the first shard's file name without its shard suffix and .gguf, in lower case
std::string model_name(const std::string& first_shard) {
    std::string n = u8_str(u8_path(first_shard).filename());
    if (ends_with(lower(n), ".gguf")) n.resize(n.size() - 5);
    static const std::regex shard(R"(-\d{5}-of-\d{5}$)");
    return lower(std::regex_replace(n, shard, ""));
}

std::string absolute_path(const std::string& p) {
    std::error_code ec;
    return u8_str(fs::absolute(u8_path(p), ec).lexically_normal());
}

std::string str_of(const json& v) { return v.is_string() ? v.get<std::string>() : py_dumps(v); }

const GpuInfo* gpu_by_index(const std::vector<GpuInfo>& gpus, int index) {
    for (const GpuInfo& g : gpus)
        if (g.index == index) return &g;
    return nullptr;
}

std::string gpu_line(const GpuInfo& g) { return "GPU " + std::to_string(g.index) + " (" + g.name + ")"; }

}   // namespace

GgufRole gguf_role(const std::string& path) {
    GgufRole r;
    try {
        const GgufFile g(path);
        const std::string arch = meta_string(g, "general.architecture"), type = meta_string(g, "general.type");
        const MetaValue* no = g.get("split.no");
        const MetaValue* count = g.get("split.count");
        if (arch == "clip") {
            r.kind = "projector";
            r.what = "an image projector of the type " + projector_type(path);
            r.use = "for pictures, beside its model";
            r.problem = projector_check(path);
        } else if (const GgufDrafter d = gguf_drafter(path); !d.what.empty()) {
            r.kind = "drafter";
            r.what = d.what;
            if (d.read) r.use = "beside its model (--drafter)";
            else r.problem = "a drafter of another engine";
        } else if (type == "adapter") {
            const std::string at = meta_string(g, "adapter.type");
            r.kind = at == "lora" ? "LoRA" : "adapter";
            const MetaValue* alpha = g.get("adapter.lora.alpha");
            r.what = (at == "lora" ? "a LoRA adapter of " : "an adapter (" + at + ") of ") + arch +
                     (alpha != nullptr && alpha->is_num() ? ", alpha " + fixed(alpha->num(), 0) : "");
            r.problem = at == "lora" ? core::lora_file_problem(g) : "an adapter of a type Lamina does not read";
            if (r.problem.empty()) r.use = "--lora, on Qwen3.6-35B-A3B and Qwen3.8-27B";
        } else if (arch == "controlvector") {
            const std::string hint = meta_string(g, "controlvector.model_hint");
            r.kind = "control vector";
            r.what = "a control vector for " + (hint.empty() ? std::string("a model it does not name") : hint) + ", " +
                     std::to_string(g.tensors().size()) + " layers";
            if (const int shape = core::control_vector_shape(g, r.problem); shape >= 0)
                r.use = std::string("--control-vector, on ") + core::kShapeTitles[shape];
        } else if (g.tensors().size() == 1 && g.tensors().front().name == "per_layer_token_embd.weight") {
            // an Engram (per-layer embedding) table alone, a model's own shard or a table to swap in
            const TensorInfo& t = g.tensors().front();
            r.kind = "engram";
            r.what =
                std::string("an Engram table of ") + t.type_name() + " rows of " +
                std::to_string(t.shape.empty() ? 0 : t.shape[0]) + " values" +
                (no != nullptr && count != nullptr && count->u > 1
                     ? ", shard " + std::to_string(no->u + 1) + " of " + std::to_string(count->u) + " of a split model"
                     : "");
            r.problem = core::ple_table_problem(path);
            if (r.problem.empty()) r.use = "--ple-gguf, Qwen3.8-Flash-Next's PLE table";
        } else if (type == "imatrix" || g.get("imatrix.chunk_count") != nullptr) {
            r.kind = "imatrix";
            r.what = "an importance matrix (quantizers read it)";
            r.problem = "no model";
        } else if (arch.empty() && no != nullptr && count != nullptr && no->u > 0) {
            r.kind = "shard";
            r.what = "shard " + std::to_string(no->u + 1) + " of " + std::to_string(count->u) + " of a split model";
            r.problem = "a model's later shard, read with its first";
        } else if (arch.empty()) {
            r.kind = "other";
            r.what = "a GGUF that names no architecture";
            r.problem = "no model";
        }
    } catch (const std::exception&) {   // (no GGUF the reader takes: the model's own check says what it is)
    }
    return r;
}

std::string role_refusal(const GgufRole& r) {
    static const std::map<std::string, std::string> noun = {{"projector", "an image projector"},
                                                            {"drafter", "a drafter"},
                                                            {"LoRA", "a LoRA adapter"},
                                                            {"adapter", "an adapter"},
                                                            {"control vector", "a control vector"},
                                                            {"engram", "an Engram table"},
                                                            {"shard", "a split model's later shard"},
                                                            {"imatrix", "an importance matrix"},
                                                            {"other", "a GGUF"}};
    const auto it = noun.find(r.kind);
    return (it != noun.end() ? it->second : "a " + r.kind) + ", not a model: " + r.what +
           (!r.problem.empty() ? "; Lamina does not read it (" + r.problem + ")"
            : !r.use.empty()   ? "; Lamina reads it " + r.use
                               : "");
}

ModelFacts read_model(const std::string& path, bool table_apart) {
    ModelFacts m;
    std::optional<inkling2::Geometry> ink;   // (Inkling 2's, read from the first shard)
    for (const std::string& s : gguf_split_paths(path, table_apart))
        m.shards.push_back(absolute_path(s));   // a missing shard throws
    m.path = m.shards.front();
    for (const std::string& s : m.shards) {
        const GgufFile f(s);
        if (s == m.path) {
            if (const MetaValue* n = f.get("split.count"); n != nullptr && n->is_int() && n->u > 1)
                m.split_count = n->u;
            m.arch = meta_string(f, "general.architecture");
            m.name = meta_string(f, "general.name");
            m.quantized_by = meta_string(f, "general.quantized_by");
            m.n_embd = meta_int(f, m.arch + ".embedding_length");
            m.mtp_layers = meta_int(f, m.arch + ".nextn_predict_layers");
            m.context = meta_int(f, m.arch + ".context_length");
            if (const GgufRole role = gguf_role(s); !role.kind.empty())   // (a drafter, an adapter ...: no model)
                m.unsupported = role_refusal(role);
            else m.unsupported = check_architecture(f);
        }
        m.bytes += f.file_size();
        for (const TensorInfo& t : f.tensors()) {
            if (expert_tensor(t.name)) m.expert_bytes += tensor_payload_bytes(t);
            if (const int64_t found = block_layer(t.name); found >= 0) {
                const size_t l = (size_t) found;
                if (l < 4096) {
                    if (m.layer_bytes.size() <= l) m.layer_bytes.resize(l + 1);
                    m.layer_bytes[l] += tensor_payload_bytes(t);
                }
            }
        }
        if (gemma4::Geometry g; s == m.path && model_family_from_arch(m.arch) == ModelFamily::Gemma4 &&
                                gemma4::read_geometry(f, g).empty()) {
            m.layer_cell_bytes.assign((size_t) g.n_layers, 0);
            m.layer_ring_bytes.assign((size_t) g.n_layers, 0);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const uint64_t b = gemma4::cell_bytes(g, l);
                (g.full(l) ? m.layer_cell_bytes : m.layer_ring_bytes)[(size_t) l] = b;
                (g.full(l) ? m.cell_bytes_fp16 : m.ring_bytes) += b;
            }
            m.draft_from = gemma4::last_card_from(g, true);
            m.one_card = gemma4::one_card(g);
            m.full_query_width = (uint64_t) g.q_width(g.last_full());
            if (const TensorInfo* t = f.find("per_layer_token_embd.weight")) m.host_bytes = tensor_payload_bytes(*t);
        }
        if (s == m.path && model_family_from_arch(m.arch) == ModelFamily::Inkling2) {
            inkling2::Geometry g;
            if (inkling2::read_geometry(f, g).empty()) ink = g;
        }
        if (const ModelFamily fam = model_family_from_arch(m.arch);
            s == m.path && (fam == ModelFamily::Qwen35 || fam == ModelFamily::Qwen35Moe)) {
            core::ModelGeometry g;
            std::string why;
            if (core::geometry_from_gguf(f, g, why) && g.qsa_interval > 0) {
                int64_t attn = g.n_mtp_layers > 0 ? 1 : 0;
                for (int64_t l = 0; l < g.n_layers; ++l) attn += core::is_qsa_layer(g, l) ? 1 : 0;
                m.cell_bytes_fp16 = (uint64_t) (attn * g.n_head_kv * g.head_dim * 2 * 2);
            }
        }
    }
    if (ink && (size_t) ink->n_layers == m.layer_bytes.size()) {
        const inkling2::Geometry& g = *ink;
        for (int64_t l = 0; l < g.n_layers; ++l)
            m.layer_full.push_back(!g.full(l) ? 0 : l >= g.loop_start && l < g.loop_end ? (int) g.n_pass : 1);
        m.cell_pair_bytes = (uint64_t) g.kv_width() * 4;   // K and V, a half a value
        if (g.n_pass > 1) {
            m.loop_first = (int) g.loop_start;
            m.loop_last = (int) g.loop_end - 1;
        }
    }
    if (m.layer_full.empty() && m.layer_cell_bytes.size() != m.layer_bytes.size()) m.layer_bytes.clear();
    return m;
}

std::string preset_name(const std::string& family, const std::string& quantized_by) {
    // (ISTA-DASLab's Qwen3.8-Flash-Next files take a preset of their own)
    if (model_family_from_arch(family) == ModelFamily::Qwen4Exp && quantized_by == "ISTA DASLab") return "iq3_s";
    return family_facts(family).preset;
}

json preset(const std::string& name) {
    const EmbeddedFile* f = preset_file(name + ".json");
    json cfg;
    if (f == nullptr || !py_loads(f->data, cfg) || !cfg.is_object())
        throw std::runtime_error("this build holds no preset " + name + " (examples/" + name + ".json)");
    args_to_list(cfg);
    return cfg;
}

int pick_vision_gpu(const std::vector<GpuInfo>& gpus, int main) {
    const GpuInfo* best = nullptr;
    for (const bool any : {false, true}) {   // the cards that drive no display first
        for (const GpuInfo& g : gpus) {
            if (g.index == main || (g.cc != 0 && g.cc < 80) || (!any && g.display)) continue;
            if (best != nullptr &&
                (g.memory_mib > best->memory_mib || (g.memory_mib == best->memory_mib && g.index < best->index)))
                continue;
            best = &g;
        }
        if (best != nullptr) return best->index;
    }
    for (const GpuInfo& g : gpus)
        if (g.index == main) return main;
    return -1;
}

std::string gpu_spec(const GpuInfo& g, const std::vector<GpuInfo>& gpus) {
    const auto same = std::count_if(gpus.begin(), gpus.end(), [&](const GpuInfo& x) { return x.name == g.name; });
    return same == 1 ? g.name : g.uuid;
}

std::string projector_check(const std::string& path, int64_t* width) {
    try {
        const GgufFile g(path);
        const MetaValue* enc = g.get("clip.has_vision_encoder");
        if (meta_string(g, "general.architecture") != "clip" || enc == nullptr || enc->u == 0)
            return "not an image projector (a GGUF of the architecture clip with a vision encoder)";
        if (width != nullptr) *width = meta_int(g, "clip.vision.projection_dim");
        if (const std::string type = projector_type(path); vision::projector_type_named(type) == nullptr)
            return (type.empty() ? std::string("it names no type") : "its type is " + type) +
                   ", and the image encoder reads " + vision::projector_types_text();
        return projector_refusal(path);   // (the encoder's own: its tower, the tensors it reads)
    } catch (const std::exception& e) {
        return e.what();
    }
}

std::string projector_problem(const std::string& path, const ModelFacts& m) {
    int64_t dim = 0;
    if (std::string why = projector_check(path, &dim); !why.empty()) return why;
    if (m.n_embd > 0 && dim != m.n_embd)
        return "the projector of a model " + std::to_string(dim) + " wide, and this one is " + std::to_string(m.n_embd);
    return "";
}

bool projector_name(const std::string& name) {
    const std::string n = lower(name);
    return n.find("mmproj") != std::string::npos && ends_with(n, ".gguf");
}

std::vector<std::string> projectors_beside(const ModelFacts& m) {
    std::vector<std::pair<uintmax_t, std::string>> found;
    std::error_code ec;
    for (fs::directory_iterator it(u8_path(m.path).parent_path(), ec), end; !ec && it != end; it.increment(ec)) {
        if (!projector_name(u8_str(it->path().filename())) || !it->is_regular_file(ec)) continue;
        const std::string p = u8_str(it->path().lexically_normal());
        if (projector_problem(p, m).empty()) found.emplace_back(it->file_size(ec), p);
    }
    std::sort(found.begin(), found.end());
    std::vector<std::string> out;
    for (auto& f : found) out.push_back(std::move(f.second));
    return out;
}

ModelConfig config_from_model(const ModelOptions& o, const std::vector<GpuInfo>& gpus) {
    ModelConfig mc;
    try {
        mc.model = read_model(o.model, o.table_apart);
    } catch (const std::exception& e) {
        throw ConfigError(o.model + ": " + e.what());
    }
    const ModelFacts& m = mc.model;
    if (const GgufRole role = gguf_role(m.path); !role.kind.empty())
        throw ConfigError(m.path + ": " + role_refusal(role));
    mc.preset = preset_name(family_key(m.arch, m.n_embd), m.quantized_by);
    if (mc.preset.empty())
        throw ConfigError(
            m.path + ": not a model Lamina runs: its architecture is " + (m.arch.empty() ? "not named" : m.arch) +
            ", and Lamina runs Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, "
            "Inkling 2 Mini and Gemma 4");
    if (!m.unsupported.empty()) throw ConfigError(m.path + ": " + m.unsupported);
    json p;
    try {
        p = preset(mc.preset);
    } catch (const std::exception& e) {
        throw ConfigError(e.what());
    }
    const std::string name = model_name(m.path);
    mc.notes.push_back("[lamina] model: " + m.path + " (" + (m.name.empty() ? m.arch : m.name) +
                       (m.quantized_by.empty() ? "" : ", quantized by " + m.quantized_by) + "), preset " + mc.preset);

    const int main_gpu = pick_main_gpu(gpus, o.allowed_gpus);
    if (main_gpu < 0)
        mc.notes.push_back(gpus.empty()
                               ? "[lamina] nvidia-smi lists no GPU: the engine picks its own"
                               : "[lamina] no GPU of compute capability 8.0 or newer: the engine starts on its "
                                 "GPU 0");

    // pictures: the projector (named, else the one beside the model), in a build with the image encoder
    std::string mmproj, why_not;
    if (o.no_mmproj) {
        why_not = "--no-mmproj";
    } else if (!o.mmproj.empty()) {
        mmproj = absolute_path(o.mmproj);
        if (const std::string why = projector_problem(mmproj, m); !why.empty())
            throw ConfigError("--mmproj " + o.mmproj + ": " + why);
        if (!vision_built()) throw ConfigError("--mmproj " + o.mmproj + ": " + vision_not_built());
    } else if (const std::vector<std::string> found = projectors_beside(m); found.empty()) {
        why_not = "no image projector made for it (a GGUF named *mmproj*) beside the model; --mmproj names one";
    } else if (!vision_built()) {
        why_not = vision_not_built();
    } else {
        mmproj = found.front();
    }
    if (mmproj.empty() || !jget(p, "vision").is_object()) {
        mmproj.clear();
        mc.notes.push_back("[lamina] no pictures: " + (why_not.empty() ? "its preset reads none" : why_not));
    } else {
        mc.notes.push_back("[lamina] pictures: " + mmproj + " (--no-mmproj: none)");
    }

    // the files a run writes: beside the written config, else beside the program
    std::error_code ec;
    fs::path dir = u8_path(self_dir());
    std::string stem = name;
    if (!o.written.empty()) {
        const fs::path w = fs::absolute(u8_path(o.written), ec).lexically_normal();
        dir = w.parent_path();
        stem = u8_str(w.stem());
    }

    json args = json::array();
    const json& pa = jget(p, "args");
    const std::optional<std::vector<std::string>> preset_cards = gpu_cards(p);
    bool main_named = preset_cards.has_value();   // the cards name it (below)
    for (size_t i = 0; pa.is_array() && i < pa.size(); ++i) {
        const std::string a = str_of(pa[i]), v = i + 1 < pa.size() ? str_of(pa[i + 1]) : std::string();
        if (a == "--native" && i + 1 < pa.size()) {
            args.push_back(a);
            args.push_back(m.path);
            ++i;
        } else if ((a == "--expert-profile" || is_drafter_flag(a, v)) && i + 1 < pa.size()) {
            // the preset's drafter (--drafter, or an earlier name of it) is found beside the model
            // (resolve_draft_layer, resolve_drafter), its profile is the engine's own
            ++i;
        } else if (a == "--main-gpu" && i + 1 < pa.size()) {
            if (main_gpu >= 0) {
                args.push_back(a);
                args.push_back(gpu_spec(gpus[(size_t) main_gpu], gpus));
                main_named = true;
            }
            ++i;
        } else if (a == "--vision") {
            if (!mmproj.empty()) args.push_back(a);
        } else {
            args.push_back(pa[i]);
        }
    }
    if (main_gpu >= 0 && !main_named) {
        args.push_back("--main-gpu");
        args.push_back(gpu_spec(gpus[(size_t) main_gpu], gpus));
    }
    // the preset's cards: the first the main GPU picked here (its settings kept), the others the preset's, or with
    // "gpu" numbers given (the cards it may use) the others of those, in their order
    json cards = json::array();
    if (preset_cards && !preset_cards->empty()) {
        const std::string& first = preset_cards->front();
        const size_t comma = first.find(',');
        // (none picked: the engine picks its own, as the note says)
        cards.push_back((main_gpu >= 0 ? gpu_spec(gpus[(size_t) main_gpu], gpus) : std::string("0")) +
                        (comma == std::string::npos ? "" : first.substr(comma)));
        if (!o.allowed_gpus.empty()) {
            for (const int g : o.allowed_gpus)
                if (main_gpu < 0 || g != gpus[(size_t) main_gpu].index)
                    for (const GpuInfo& gi : gpus)
                        if (gi.index == g) cards.push_back(gpu_spec(gi, gpus));
        } else {
            for (size_t i = 1; i < preset_cards->size(); ++i) cards.push_back((*preset_cards)[i]);
        }
    }

    json& cfg = mc.cfg;
    cfg = json::object();
    for (auto it = p.begin(); it != p.end(); ++it) {
        const std::string& k = it.key();
        mc.preset_keys.push_back(k);
        if (k == "args") {
            cfg[k] = args;
        } else if (k == "model") {
            cfg[k] = m.path;
        } else if (k == "gpu" && preset_cards) {
            cfg[k] = cards;
        } else if (k == "cwd" || k == "lib_dirs") {   // the paths are absolute; the release loads no library of its own
        } else if (k == "model_name") {
            cfg[k] = name;
        } else if (k == "log") {
            cfg[k] = u8_str(dir / (stem + ".log"));
        } else if (k == "expert_profile_save") {
            cfg[k] = u8_str(dir / (stem + "-learned.bin"));
        } else if (k == "vision") {
            if (mmproj.empty()) continue;
            json v = json::object();
            // the preset's encoder ("gpu", "lend": on the engine's main GPU, its VRAM borrowed from the engine for
            // each new picture) on this PC's cards (no "cuda_device"), its CPU threads the encoder's default for
            // the pictures that find no VRAM there (a physical core each, at most 16)
            for (auto vt = it->begin(); vt != it->end(); ++vt) {
                const std::string& vk = vt.key();
                if (vk == "exe" || vk == "cuda_device" || vk == "threads") continue;
                v[vk] = vk == "mmproj" ? json(mmproj) : vk == "model" ? json(m.path) : *vt;
            }
            for (const char* need : {"mmproj", "model"})
                if (!v.contains(need)) v[need] = std::string(need) == "mmproj" ? mmproj : m.path;
            cfg[k] = std::move(v);
        } else {
            cfg[k] = *it;
        }
    }
    return mc;
}

std::vector<std::string> write_config(const std::string& path, json cfg, const std::vector<std::string>& renewed) {
    std::vector<std::string> kept;
    std::error_code ec;
    try {
        if (fs::exists(u8_path(path), ec)) {   // written again: the earlier file's own keys stay
            const json old = runconfig::load(path);
            for (auto it = old.begin(); it != old.end(); ++it)
                if (!cfg.contains(it.key()) && std::find(renewed.begin(), renewed.end(), it.key()) == renewed.end()) {
                    cfg[it.key()] = *it;
                    kept.push_back(it.key());
                }
            runconfig::save(path, cfg);   // the earlier file kept as <name>.bak
            return kept;
        }
    } catch (const std::exception& e) {
        throw ConfigError(path + ": " + e.what());
    }
    std::ofstream f(u8_path(path), std::ios::binary);
    f << py_dumps(cfg, true, false, 2) << "\n";
    f.close();
    if (!f) throw ConfigError(path + " cannot be written");
    return kept;
}

std::vector<std::string> check_pc(const std::vector<GpuInfo>& gpus, bool show) {
    std::vector<std::string> stops;   // why no model would start
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    auto say = [show](const std::string& line) {
        if (show) lamina::say(line);
    };
    say("Lamina " LAMINA_VERSION " in " + self_dir());
#if defined(__aarch64__) || defined(_M_ARM64)
    say("CPU: arm64, " + std::to_string(cores) + " logical cores");
#else
    const bool avx512 = kernels::cpu::cpu_avx512_ok(), avx2 = kernels::cpu::cpu_avx2_ok();
    say(std::string("CPU: ") +
        (avx512 ? "AVX-512"
         : avx2 ? "AVX2 (no AVX-512)"
                : "no AVX2") +
        ", " + std::to_string(cores) + " logical cores");
    if (const char* missing = kernels::cpu::cpu_floor_missing())   // the start refuses before this (cpu_floor.cpp)
        stops.push_back(std::string("the CPU has no ") + missing + ", which the engine's CPU kernels need");
#endif
    uint64_t total = 0, avail = 0;
    if (platform::total_ram(total) && platform::available_ram(avail))
        say("RAM: " + gib((double) total) + ", " + gib((double) avail) + " available");
    if (gpus.empty()) {
        say("GPUs: neither nvidia-smi nor CUDA lists one (no NVIDIA driver)");
        stops.push_back("no NVIDIA GPU");
    } else {
        say(gpus.front().driver.empty() ? std::string("GPUs (CUDA's: nvidia-smi lists none):")
                                        : "GPUs (NVIDIA driver " + gpus.front().driver + "):");
        for (const GpuInfo& g : gpus)
            say("  " + std::to_string(g.index) + "  " + g.name + ", " +
                (g.memory_mib < 0 ? std::string("its memory not said") : gib((double) g.memory_mib * kMiB)) +
                (g.cc ? ", compute capability " + std::to_string(g.cc / 10) + "." + std::to_string(g.cc % 10) : "") +
                (g.display ? ", drives a display" : "") +
                (g.cc != 0 && g.cc < 80 ? " (older than the RTX 30 series: the engine leaves it out)" : ""));
        if (pick_main_gpu(gpus, {}) < 0)
            stops.push_back("no GPU of compute capability 8.0 or newer (the RTX 30 series)");
        // the cards' peer access as the engine's "p2p": "auto" finds it, checked in a process of its own (not with a
        // stand-in nvidia-smi: tests)
        std::vector<std::string> buses, names;
        for (const GpuInfo& g : gpus)
            if ((g.cc == 0 || g.cc >= 80) && !g.bus_id.empty()) {
                buses.push_back(g.bus_id);
                names.push_back("GPU " + std::to_string(g.index));
            }
        if (show && buses.size() >= 2 && std::getenv("LAMINA_NVIDIA_SMI") == nullptr) {
            say("Peer access between them (\"p2p\": \"auto\", the copies checked in a process of its own):");
            for (const std::string& l : lamina::core::PeerLinks::get().describe(buses, names)) say("  " + l);
        }
    }
    return stops;
}

namespace {
// ---- lamina check's estimate for Inkling 2: what its engine's start keeps on a card beside the model's weights and
// the context's cells (the start measures them; these are a little above)
constexpr double kInkBesideModelGiB = 1.5;   // beside the whole model on its card: the window layers' cells, a prompt
                                             // chunk's buffers, the graphs
constexpr double kInkOtherCardGiB = 1.0;     // on a card after it: its own buffers and the reserve
constexpr double kInkSplitFirstGiB = 2.3;    // beside a layer split's first share: a second set of a prompt chunk's
                                             // rows with the rest
constexpr double kInkSplitSecondGiB = 1.9;   // beside its second share
constexpr double kInkSplitPromptGiB = 2.6;   // of the fuller card's room past the shared cells: longer prompts' chunks
// a card that draws the desktop and has a reserve=: kept beside the desktop's own
constexpr double kInkDesktopReserveGiB = 0.5;
// beside the dense weights with the experts in RAM: on a card that draws the desktop, on one that does not
constexpr double kInkDenseDesktopGiB = 3.0, kInkDenseHeadlessGiB = 2.2;
constexpr double kInkDrafterGiB = 0.16;         // the drafter's buffers beside its weights and rings
constexpr double kKvKibFp16 = 32.0;             // a token's K and V of the full-attention applications, KiB, in FP16
constexpr double kKvKibQ8 = 17.0;               // and in q8_0 ("kv": "q8_0")
constexpr double kLeastCellsAlone = 32768.0;    // the least context of a card alone (the engine's start: its floor)
constexpr double kLeastCellsShared = 16384.0;   // and where cards after it take cells
// Qwen3.6 / Qwen3.8-27B: what the engine keeps on a GPU beside its layers (1.5 GiB, a prompt chunk's buffers, the CUDA
// context, a split's layer that did not fit: two RTX 3090s at reserve=8G held the 27B at 122,880 cells), the reserve
// of its own (a card's reserve= past it stays free), the context without a "max-context"
constexpr double kQwenBesideGiB = 3.8;
constexpr double kQwenReserve = 768.0 * 1024 * 1024;
constexpr double kQwenDefaultCtx = 32768.0;
constexpr double kMoveBelowShare = 0.8;     // the start moves the looped layers where the first card would keep
                                            // under this share of the experts
constexpr double kEncoderSlackMiB = 64.0;   // beside the image encoder's projector on its card
// Gemma 4: what its engine keeps on its card beside the weights, the drafter, the cells and their partial sums: a
// prompt chunk's buffers and the CUDA context (its start held the 31B with the Q4_0 drafter at 55,552 cells on a
// 24 GiB card at the 700 MiB reserve: 1.82 GiB beside them); the decode attention's partial sums, a float each of a
// verify window's 8 rows' query values, and two, a 256-cell chunk
constexpr double kGemma4BesideGiB = 1.9;
constexpr double kGemma4PartsPerCell = 8.0 / 256.0;

/// "1,048,576"
std::string with_commas(int64_t n) {
    std::string d = std::to_string(n);
    for (int at = (int) d.size() - 3; at > 0; at -= 3) d.insert((size_t) at, ",");
    return d;
}

/// lamina check's summary of a model whose file the engine reads: where the start puts it, what it takes of this PC,
/// its drafts and its pictures (said), and why it would not start (`stops`)
class ModelReport {
public:
    ModelReport(const json& c, const std::vector<GpuInfo>& gpus, const ModelFacts& m, std::vector<std::string>& stops,
                std::optional<uint64_t> ram_free)
        : c(c), gpus(gpus), m(m), stops(stops), ram_free(ram_free), family(model_family_from_arch(m.arch)) {}
    void say_all() {
        where();
        if (family == ModelFamily::Qwen4Exp) flash();
        else if (family == ModelFamily::Inkling2) inkling();
        else if (family == ModelFamily::Gemma4) gemma4();
        else layered();
        pictures();
    }

private:
    void where();
    void flash();
    void inkling();
    void gemma4();
    /// Gemma 4's plan: its cards, their rooms, the layers' costs and the stages over them
    struct G4Plan {
        std::string drafter, set;   // the drafter as the start finds it, --max-context
        double draft_bytes = 0, part = 0, plan_cells = 0, on_card = 0;
        std::vector<const GpuInfo*> cards;
        std::vector<uint64_t> rooms, cost;
        uint64_t last = 0;
        std::vector<int> ends;
    };
    void g4_plan(G4Plan& p) const;
    void g4_none(const G4Plan& p);
    void g4_one_card(const G4Plan& p);
    void g4_split(const G4Plan& p);
    /// Gemma 4's context line, or its stop (`stop`: none fits): `fits` cells, --max-context's `set`
    void g4_context(double fits, const std::string& set, const std::string& stop);
    void g4_drafts(const json& probe, const G4Plan& p);
    void ink_split();
    void ink_in_ram();
    void ink_whole();
    void layered();
    bool qwen_room();
    void read_kept();
    void read_encoder(bool lends);
    void hy4_drafts();
    void mtp_drafts();
    void pictures();
    // a card's reserve, the image encoder's bytes on it; Inkling 2's figures
    double keeps(const GpuInfo& g) const;
    double beside_it(const GpuInfo& g) const { return g.index == enc_gpu ? enc : 0.0; }
    double drafter_at(bool in_ram) const;
    std::string on_others() const;
    void context(double tokens, const std::string& where, const std::string& tail) const;
    std::string kv_q8_hint(double tokens) const;
    bool shares(int lo, int hi, double& w2, double& kv1, double& kv2) const;
    static std::string kt(double tokens);
    static std::string no(const GpuInfo& g) { return "GPU " + std::to_string(g.index); }

    const json& c;
    const std::vector<GpuInfo>& gpus;
    const ModelFacts& m;
    std::vector<std::string>& stops;
    const std::optional<uint64_t> ram_free;   // (nullopt: this PC's)
    const ModelFamily family;
    std::vector<int> on;   // the engine's cards, its main one first
    const GpuInfo* main = nullptr;
    // (Inkling 2, as its switch reads the cards after the first: one with layers=A-B runs those layers, one with
    // cache= holds the RAM experts' copies, the others the context's cells)
    int split_gpu = -1, split_lo = -1, split_hi = -1, xgpu = -1;
    std::string split_layers;
    const GpuInfo* split_card = nullptr;
    const GpuInfo* x_card = nullptr;
    // Inkling 2's: its K/V cache, a token's bytes of it, the drafter, each card's reserve= by its name in the config,
    // the image encoder where it stays on a card, the room for K and V on the first card and on the others
    bool q8 = false;
    double per = 0;
    std::string drafter_named;
    int64_t reach_set = -1, ctx_set = 0;
    double drafter = 0;
    std::vector<std::pair<std::string, double>> kept;
    double enc = 0;
    int enc_gpu = -1;
    double room = 0, others = 0;
    std::vector<std::pair<const GpuInfo*, double>> rooms;
    double whole = 0;   // the model's context, tokens
};

void ModelReport::where() {
    std::string gpu_why;
    on = engine_gpus(c, gpus, &gpu_why);
    if (!gpu_why.empty() && !gpus.empty()) stops.push_back(gpu_why);   // none listed: said above
    main = on.empty() ? nullptr : gpu_by_index(gpus, on.front());
    if (family == ModelFamily::Inkling2) {
        const std::vector<std::string> cards = engine_cards(c);
        for (size_t i = 1; i < cards.size(); ++i) {
            program::GpuCard gc;
            std::string e;
            if (!program::parse_gpu_card(cards[i].c_str(), gc, e) || gc.name == "auto") continue;
            if (gc.layers) {
                split_gpu = find_gpu(gc.name, gpus);
                split_lo = (int) gc.layers->first;
                split_hi = (int) gc.layers->second;
            } else if (gc.has_cache()) {
                xgpu = find_gpu(gc.name, gpus);
            }
        }
    }
    split_layers = std::to_string(split_lo) + "-" + std::to_string(split_hi);
    split_card = split_gpu < 0 ? nullptr : gpu_by_index(gpus, split_gpu);
    x_card = xgpu < 0 ? nullptr : gpu_by_index(gpus, xgpu);
    std::vector<std::string> others_on;   // (the cards after the first but those named above)
    for (size_t i = 1; i < on.size(); ++i)
        if (const GpuInfo* g = gpu_by_index(gpus, on[i]); g != nullptr && g->index != xgpu && g->index != split_gpu)
            others_on.push_back(gpu_line(*g));
    std::string more;   // "A", "A and B", "A, B and C"
    for (size_t i = 0; i < others_on.size(); ++i)
        more += (i == 0 ? "" : i + 1 == others_on.size() ? " and " : ", ") + others_on[i];
    const bool tiers = family_facts(family).expert_tiers;
    if (main != nullptr)
        say("  runs on " + gpu_line(*main) +
            (split_card != nullptr ? ", layers " + split_layers + " on " + gpu_line(*split_card) : "") +
            (more.empty() ? ""
             : tiers      ? ", the experts used most also on " + more
             : family == ModelFamily::Inkling2
                 ? ", the context also on " + more
                 : ", its layers also on " + more + " where one card does not hold them") +
            (x_card != nullptr ? ", copies of the experts in RAM on " + gpu_line(*x_card) : ""));
}

void ModelReport::flash() {
    // Qwen3.8-Flash-Next and Qwen4-35B-A3B: their experts pinned in RAM; Flash-Next's draft layer, the other's MTP
    // block or a DFlash2 drafter
    const platform::RamFit ram = platform::ram_fit(m.expert_bytes);
    say("  RAM: its experts take " + gib((double) m.expert_bytes) + ", pinned");
    if (ram.too_much()) stops.push_back(ram.say("the model's experts", "a smaller quant of the model takes less"));
    else if (ram.tight())
        say("  note: " + ram.say("the model's experts", "close other programs, or use a smaller quant"));
    json probe = c;   // the draft layer as the start finds it
    const std::string line = resolve_draft_layer(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const std::string layer = drafter_arg(pa);   // (--drafter, or an earlier name of it)
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    else if (!layer.empty())
        say((drafter_kind(config_path(c, layer)) == DrafterKind::DFlash2 ? "  drafts: the DFlash2 drafter "
                                                                         : "  draft layer: ") +
            layer);
    else if (m.mtp_layers > 0)
        say(EngineArgs(pa).has("--no-mtp") ? "  drafts: none (--no-mtp)" : "  drafts: the file's MTP block");
}

// ---- Inkling 2: the whole file and its buffers on the first card, K and V of the full-attention layer applications
// in what is left of it and on the other cards; a layer split's two shares; a card smaller than the model keeps its
// dense weights and the experts used most, the others in RAM
double ModelReport::keeps(const GpuInfo& g) const {
    // (a card's reserve= in place of the VRAM it leaves free by its use, as the engine's gpu_default_reserve)
    for (const auto& [name, bytes] : kept)
        if (name != "auto" && find_gpu(name, gpus) == g.index) return bytes;
    return (double) (g.display || !g.display_known ? core::kReserveDesktop : core::kReserveHeadless);
}

double ModelReport::drafter_at(bool in_ram) const {
    // the drafter's file, its rings at its reach (131,072 cells, 32,768 with experts in RAM, no more than a set
    // context) and its buffers
    if (drafter_named.empty()) return 0.0;
    const std::string file = config_path(c, drafter_named);   // (a relative name from the config's folder)
    std::error_code ec;
    const auto size = std::filesystem::file_size(u8_path(file), ec);
    if (ec) return 0.0;
    const int64_t reach = inkling2::drafter_reach(reach_set, in_ram, ctx_set);
    uint64_t rings = 0;
    try {
        rings = inkling2::drafter_file_rings_bytes(file, reach, q8);
    } catch (const std::exception&) {}
    // (the checkpoint's mtp.safetensors: its matrices as the engine makes them, Q8_0)
    return (double) inkling2::drafter_weights_bytes(file, size) + (double) rings + kInkDrafterGiB * kGiB;
}

std::string ModelReport::kt(double tokens) {   // "1,762K"
    return with_commas((long long) (std::max(0.0, tokens) / 1000.0)) + "K";
}

std::string ModelReport::on_others() const {   // "439K on GPU 0, 730K on GPU 2"
    std::string s;
    for (const auto& [g, bytes] : rooms) s += (s.empty() ? "" : ", ") + kt(bytes / per) + " on " + no(*g);
    return s;
}

void ModelReport::context(double tokens, const std::string& where, const std::string& tail) const {
    // the context said plainly: how many of the model's tokens the cards have room for, in thousands, and where; `tail`
    // after it where they are fewer
    if (tokens >= whole) {
        say("  context: the model's whole context, " + with_commas((int64_t) whole) + " tokens, fits" +
            (where.empty() ? "" : " (room for " + kt(tokens) + ": " + where + ")"));
        return;
    }
    say("  context: about " + kt(tokens) + " of the model's " + with_commas((int64_t) whole) + " tokens fit" +
        (where.empty() ? "" : " (" + where + ")") + tail);
}

std::string ModelReport::kv_q8_hint(double tokens) const {
    // "kv": "q8_0" stores a token in 17 KiB where FP16 takes 32 (its room: 32/17 more)
    if (q8) return "";
    const double more = tokens * kKvKibFp16 / kKvKibQ8;
    return "; with \"kv\": \"q8_0\", which stores a token in about half the memory, " +
           (more >= whole ? std::string("all of them") : "about " + kt(more));
}

bool ModelReport::shares(int lo, int hi, double& w2, double& kv1, double& kv2) const {
    // a layer split's two shares: the layers' weights (the file's other tensors with the first card's) and their
    // full-attention applications' K and V a token
    w2 = kv1 = kv2 = 0;
    if (lo < 0 || hi < lo || (size_t) hi >= m.layer_bytes.size()) return false;
    const double pair = (double) m.cell_pair_bytes * (q8 ? kKvKibQ8 / kKvKibFp16 : 1.0);
    for (size_t l = 0; l < m.layer_bytes.size(); ++l) {
        const bool there = (int) l >= lo && (int) l <= hi;
        if (there) w2 += (double) m.layer_bytes[l];
        (there ? kv2 : kv1) += pair * m.layer_full[l];
    }
    return kv1 > 0 && kv2 > 0;
}

void ModelReport::inkling() {
    json probe = c;   // the drafter as the start finds it
    const std::string line = resolve_drafter(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const EngineArgs ea(pa);
    auto arg = [&](const char* flag) { return ea.value(flag).value_or(""); };
    q8 = arg("--kv") == "q8_0";
    per = (q8 ? kKvKibQ8 : kKvKibFp16) * 1024.0;
    reach_set = arg("--dspark-reach").empty() ? -1 : std::atoll(arg("--dspark-reach").c_str());
    ctx_set = std::atoll(arg("--max-context").c_str());
    drafter_named = drafter_arg(pa);   // (--drafter, or an earlier name of it)
    drafter = drafter_at(false);
    whole = (double) (m.context > 0 ? m.context : inkling2::kTrainedContext);
    auto bare = [](const std::string& l) { return std::string(after_prefix(l, kLogPrefix).value_or(l)); };
    if (!drafter_named.empty()) say(!line.empty() ? "  " + bare(line) : "  drafter: " + drafter_named);
    else if (!line.empty()) say("  " + bare(line));
    read_kept();
    read_encoder(true);
    if (main != nullptr)
        room = (double) main->memory_mib * kMiB - (double) m.bytes - drafter - kInkBesideModelGiB * kGiB -
               beside_it(*main) - keeps(*main);
    for (size_t i = 1; i < on.size(); ++i)
        if (const GpuInfo* g = gpu_by_index(gpus, on[i]); g != nullptr && g->index != split_gpu && g->index != xgpu) {
            rooms.emplace_back(
                g, std::max(0.0, (double) g->memory_mib * kMiB - kInkOtherCardGiB * kGiB - beside_it(*g) - keeps(*g)));
            others += rooms.back().second;
        }
    if (split_card != nullptr) ink_split();
    else if (main != nullptr && room < (on.size() > 1 ? kLeastCellsShared : kLeastCellsAlone) * per) ink_in_ram();
    else if (main != nullptr) ink_whole();
}

void ModelReport::ink_split() {
    // A layer split: the model's weights are over the two cards, each with its layers' cells.  The two hold the cells
    // of as many tokens as the fuller one has room for; the other holds older cells of every application in what it
    // has free (less the room a longer prompt's chunks take), and the cards after them hold more.
    const GpuInfo* g = split_card;
    double w2 = 0, kv1 = 0, kv2 = 0;
    if (main != nullptr && shares(split_lo, split_hi, w2, kv1, kv2)) {
        const double r1 = (double) main->memory_mib * kMiB - ((double) m.bytes - w2) - drafter -
                          kInkSplitFirstGiB * kGiB - beside_it(*main) - keeps(*main);
        // (a card that draws the desktop and has a reserve= keeps that free beside the desktop's own)
        bool reserved = false;
        for (const auto& [name, bytes] : kept)
            reserved = reserved || (name != "auto" && find_gpu(name, gpus) == g->index);
        const double r2 = (double) g->memory_mib * kMiB - w2 - kInkSplitSecondGiB * kGiB - beside_it(*g) - keeps(*g) -
                          (g->display && reserved ? kInkDesktopReserveGiB * kGiB : 0.0);
        const double near_ = std::max(0.0, std::min(r1 / kv1, r2 / kv2));
        const bool first_spare = r1 - near_ * kv1 >= r2 - near_ * kv2;
        const double spare =
            std::max(0.0, (first_spare ? r1 - near_ * kv1 : r2 - near_ * kv2) - kInkSplitPromptGiB * kGiB) / per;
        say("  VRAM: layers " + split_layers + " on " + no(*g) + " (" + gib(w2) + "), the other layers on " +
            no(*main) + " (" + gib((double) m.bytes - w2) + "), each card with the context of its own layers");
        const double tokens = near_ + spare + others / per;
        context(tokens, "", kv_q8_hint(tokens));
    } else {
        say("  VRAM: layers " + split_layers + " on " + no(*g) + ", the other layers on " +
            (main != nullptr ? no(*main) : std::string("the first card")) +
            ", each card with the context of its own layers");
        say("  context: what the cards hold between them, which the engine's start says");
    }
}

void ModelReport::ink_in_ram() {
    // A card smaller than the model and the least context: the experts in RAM, the card's VRAM for those used most
    // (fewer as the context grows); the ones RAM has no room for stay on the card.
    const double experts = (double) m.expert_bytes, dense = (double) m.bytes - experts;
    const double beside = (double) main->memory_mib * kMiB - dense - drafter_at(true) -
                          (main->display ? kInkDenseDesktopGiB : kInkDenseHeadlessGiB) * kGiB;
    const int64_t reserve_mib = core::CacheOptions{}.ram_reserve_mib;   // (--ram-reserve-mib's default)
    uint64_t avail = ram_free.value_or(0);
    const double ram = ram_free || platform::available_ram(avail)
                           ? std::max(0.0, (double) avail - (double) (reserve_mib >> 10) * kGiB)
                           : experts;
    const double alone = std::max(0.0, experts - ram);
    const double first =
        std::max(0.0, std::min(experts, beside - (on.size() > 1 ? kLeastCellsShared : kLeastCellsAlone) * per));
    say("  VRAM: the model does not fit " + no(*main) + " beside a context, so the card keeps its dense weights (" +
        gib(dense) + ") and the experts used most: about " + gib(first) + " of the " + gib(experts) +
        " of experts with a short context, fewer as the context grows");
    say("  RAM: " +
        (alone > 0 ? gib(ram) + " of the experts (no more is free above the " + std::to_string(reserve_mib >> 10) +
                         " GiB left to the system: \"ram-reserve-mib\"), the other " + gib(alone) + " on " + no(*main) +
                         " alone"
                   : "all " + gib(experts) + " of experts, pinned") +
        "; the CPU computes the experts a token needs that the GPU does not hold");
    const double tokens = (std::max(0.0, beside - alone) + others) / per;
    context(tokens,
            (rooms.empty() ? std::string() : on_others() + ", ") + "up to " + kt(std::max(0.0, beside - alone) / per) +
                " on " + no(*main) + " in place of experts",
            kv_q8_hint(tokens));
    // (the start's own split: the looped layers on a card after it - the fastest link of those that hold their
    // share - where the first would keep under four fifths of the experts and both cards hold their shares of the
    // fewest cells: 32,768 tokens', a few units' where cards after them take cells)
    double w2 = 0, kv1 = 0, kv2 = 0;
    const GpuInfo* next = on.size() > 1 ? gpu_by_index(gpus, on[1]) : nullptr;
    const double least = on.size() > 2 ? kLeastCellsShared : kLeastCellsAlone;
    if (next != nullptr && first < kMoveBelowShare * experts && shares(m.loop_first, m.loop_last, w2, kv1, kv2) &&
        (double) next->memory_mib * kMiB - w2 - kInkSplitSecondGiB * kGiB - keeps(*next) > least * kv2 &&
        (double) main->memory_mib * kMiB - ((double) m.bytes - w2) - drafter - kInkSplitFirstGiB * kGiB - keeps(*main) >
            least * kv1)
        say("  note: with about " + std::to_string((long long) (100.0 * first / std::max(1.0, experts))) +
            "% of the experts on " + no(*main) + " (under " + std::to_string(std::lround(kMoveBelowShare * 100)) +
            "%), the engine's start moves layers " + std::to_string(m.loop_first) + "-" + std::to_string(m.loop_last) +
            " (" + gib(w2) + ") to " + gpu_line(*next) +
            " instead and keeps every expert on a GPU; its start says which it chose "
            "(\"layer-split\": 0 keeps the experts in RAM)");
    if (alone > first)
        stops.push_back("the model's " + gib(experts) + " of experts fit neither " + gpu_line(*main) +
                        " nor the RAM that is free: a smaller quant of the model");
}

void ModelReport::ink_whole() {
    say("  VRAM: the whole model on " + no(*main) + " (" +
        gib((double) m.bytes + drafter + kInkBesideModelGiB * kGiB + beside_it(*main)) + " with its buffers" +
        (drafter > 0 ? " and the drafter" : "") + "), the rest of the card's " + gib((double) main->memory_mib * kMiB) +
        " for the context");
    const double tokens = (std::max(0.0, room) + others) / per;
    context(tokens, kt(room / per) + " on " + no(*main) + (rooms.empty() ? "" : ", " + on_others()),
            kv_q8_hint(tokens));
}

void ModelReport::layered() {
    // Hy4-flash, Qwen3.6, Qwen3.8-27B: the layers over the GPUs, the experts they cannot hold in RAM
    const bool hy4 = family == ModelFamily::HyV4Flash;
    double vram = 0;
    for (const int i : on)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) vram += (double) g->memory_mib * kMiB;
    bool fits = (double) m.bytes <= vram;
    const std::string lead = main != nullptr ? "GPU " + std::to_string(main->index) : std::string("its first GPU");
    if (hy4)
        say("  VRAM: " + lead +
            " holds the dense weights and the context, the GPUs' other memory the experts used most (the model is " +
            gib((double) m.bytes) + ", its GPUs " + gib(vram) + " in all)");
    else fits = qwen_room();
    if (m.expert_bytes > 0 && !fits) {
        const platform::RamFit ram = platform::ram_fit(m.expert_bytes);
        say("  RAM: up to " + gib((double) m.expert_bytes) + " of experts, those the GPUs do not hold");
        if (ram.too_much()) stops.push_back(ram.say("the model's experts", "a smaller quant of the model takes less"));
    }
    if (hy4) hy4_drafts();
    else mtp_drafts();
}

bool ModelReport::qwen_room() {
    // Qwen3.6, Qwen3.8-27B: the model and its context's K and V against the GPUs' room, each GPU's VRAM less what the
    // engine keeps beside its layers (kQwenBesideGiB) and the reserve past its own 768 MiB (the card's reserve=, else
    // the desktop's share); --max-context auto: the longest context that fits, in 4,096-cell steps (none: a model
    // with experts in the CPU's mode at 32,768 cells); true: every weight in VRAM
    const EngineArgs ea(engine_args(c));
    q8 = ea.value("--kv").value_or("") == "q8_0";
    whole = (double) (m.context > 0 ? m.context : kQwenDefaultCtx);
    const std::string set = ea.value("--max-context").value_or(ea.value("--ctx").value_or(""));
    const bool fit_auto = set == "auto";
    double ctx = fit_auto ? whole : set.empty() ? kQwenDefaultCtx : (double) std::atoll(set.c_str());
    read_kept();
    double gpu_room = 0, vram = 0;
    for (const int i : on)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) {
            vram += (double) g->memory_mib * kMiB;
            double past =
                g->display || !g->display_known ? (double) (core::kReserveDesktop - core::kReserveHeadless) : 0.0;
            for (const auto& [name, bytes] : kept)
                if (name != "auto" && find_gpu(name, gpus) == g->index) past = std::max(0.0, bytes - kQwenReserve);
            gpu_room += std::max(0.0, (double) g->memory_mib * kMiB - kQwenBesideGiB * kGiB - past);
        }
    const double cell = (double) m.cell_bytes_fp16 * (q8 ? kKvKibQ8 / kKvKibFp16 : 1.0);
    const double longest = cell > 0 ? std::floor((gpu_room - (double) m.bytes) / cell / 4096.0) * 4096.0 : whole;
    bool fits = (double) m.bytes + ctx * cell <= gpu_room;
    if (!fits && fit_auto && longest >= 4096.0) {
        ctx = std::min(longest, whole);
        fits = true;
    } else if (!fits && fit_auto && m.expert_bytes > 0) {
        ctx = std::min(whole, kQwenDefaultCtx);
    }
    say("  VRAM: the model (" + gib((double) m.bytes) + ") and K and V at " + with_commas((int64_t) ctx) + " cells (" +
        gib(ctx * cell) + (fits ? ") fit its GPUs' room (" : ") are more than its GPUs' room (") + gib(gpu_room) +
        " of their " + gib(vram) + ")" +
        (fits                 ? ": its layers go to as few of them as hold them"
         : m.expert_bytes > 0 ? ": the experts they cannot hold stay in RAM"
                              : ""));
    if (fits && fit_auto) context(ctx, "", kv_q8_hint(ctx));
    if (!fits && m.expert_bytes == 0)
        stops.push_back("its GPUs do not hold the model at " +
                        (fit_auto ? std::string("any context") : with_commas((int64_t) ctx) + " cells") +
                        (longest >= 4096.0
                             ? ": \"max-context\": \"auto\" takes the longest they hold, about " + kt(longest)
                             : ": another GPU, or a smaller quant of the model"));
    return fits;
}

void ModelReport::read_kept() {
    kept.clear();
    for (const std::string& card : engine_cards(c)) {
        program::GpuCard gc;
        std::string e;
        if (program::parse_gpu_card(card.c_str(), gc, e) && gc.reserve)
            kept.emplace_back(gc.name, (double) *gc.reserve);
    }
}

void ModelReport::read_encoder(bool lends) {
    // the pictures' encoder on a GPU: its projector and buffers on its card, where the engine does not lend it its own
    // (`lends`: the config's "lend" asks it)
    const json& v = jget(c, "vision");
    if (!v.is_object() || !truthy(jget(v, "gpu")) || (lends && truthy(jget(v, "lend"))) ||
        jget(v, "cuda_device").is_null())
        return;
    std::error_code ec;
    const auto size = std::filesystem::file_size(u8_path(config_path(c, jstr(v, "mmproj"))), ec);
    enc_gpu = find_gpu(str_of(v["cuda_device"]), gpus);
    enc = ec ? 0.0 : (double) size + kEncoderSlackMiB * kMiB;
}

void ModelReport::gemma4() {
    // Gemma 4: the whole model, its drafter and the context's cells on its card, or its layers split over the fewest
    // of its cards that hold them at --max-context's cells, else gemma4::kPlanCells (the engine's plan,
    // lamina/gemma4/split.hpp; E2B and E4B on one card); without --max-context the start takes what the cards' room
    // above their reserves holds, up to the trained context
    json probe = c;   // the drafter as the start finds it
    const std::string line = resolve_drafter(probe, m.arch);
    G4Plan p;
    p.drafter = drafter_arg(engine_args(probe));
    std::error_code ec;
    const auto draft_size = p.drafter.empty() ? 0 : fs::file_size(u8_path(config_path(c, p.drafter)), ec);
    p.draft_bytes = p.drafter.empty() || ec ? 0.0 : (double) draft_size;
    whole = (double) (m.context > 0 ? m.context : kQwenDefaultCtx);
    p.set = EngineArgs(engine_args(c)).value("--max-context").value_or("");
    if (main == nullptr) return;
    read_kept();
    read_encoder(false);   // (its card's VRAM the start finds taken: Gemma 4's engine lends none)
    g4_plan(p);
    if (p.ends.empty() && p.cards.size() > 1) g4_none(p);
    else if (p.ends.size() == 1 || p.cards.size() == 1) g4_one_card(p);
    else g4_split(p);
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    g4_drafts(probe, p);
}

void ModelReport::g4_plan(G4Plan& p) const {
    // the split's candidates, the main card first, each card's room past its reserve, the engine's buffers and a
    // cell's partial sums at the plan's cells, a layer's bytes with its cells, and the stages over them
    for (const int i : on)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) p.cards.push_back(g);
    if (m.one_card || m.layer_cell_bytes.size() != m.layer_bytes.size()) p.cards.resize(1);   // (or its layers unread)
    p.part = (double) m.full_query_width * 4 * kGemma4PartsPerCell;
    p.plan_cells = p.set.empty() ? std::min(whole, (double) gemma4::kPlanCells) : std::atof(p.set.c_str());
    const std::optional<std::string> main_reserve = EngineArgs(engine_args(c)).value("--vram-reserve-mib");
    for (size_t i = 0; i < p.cards.size(); ++i) {
        const double reserve =
            i == 0 && main_reserve ? (double) std::atoll(main_reserve->c_str()) * kMiB : keeps(*p.cards[i]);
        p.rooms.push_back((uint64_t) std::max(0.0, (double) p.cards[i]->memory_mib * kMiB - reserve -
                                                       kGemma4BesideGiB * kGiB - p.part * p.plan_cells -
                                                       beside_it(*p.cards[i])));
    }
    uint64_t layers = 0;
    for (size_t l = 0; l < m.layer_bytes.size(); ++l) {
        layers += m.layer_bytes[l];
        p.cost.push_back(m.layer_bytes[l] + m.layer_ring_bytes[l] +
                         (uint64_t) ((double) m.layer_cell_bytes[l] * p.plan_cells));
    }
    p.on_card = (double) (m.bytes - m.host_bytes);
    p.last = m.bytes - m.host_bytes - layers + (uint64_t) p.draft_bytes;   // (the embedding, the drafter)
    const int last_from = p.drafter.empty() ? (int) p.cost.size() - 1 : (int) m.draft_from;   // (last_card_from)
    if (!p.cost.empty()) p.ends = gemma4::split_stages(p.cost, p.rooms, p.last, last_from);
}

void ModelReport::g4_none(const G4Plan& p) {   // no split over its cards holds it
    std::string names;
    for (size_t i = 0; i < p.cards.size(); ++i)
        names += (i == 0 ? "" : i + 1 == p.cards.size() ? " and " : ", ") + no(*p.cards[i]);
    say("  VRAM: the model (" + gib(p.on_card) + ")" + (p.drafter.empty() ? "" : ", its drafter") +
        " and K and V for " + with_commas((int64_t) p.plan_cells) + " tokens are more than " + names + " hold");
    stops.push_back("its GPUs do not hold the model at " + with_commas((int64_t) p.plan_cells) +
                    " cells: another GPU, or a smaller quant of the model");
}

void ModelReport::g4_one_card(const G4Plan& p) {   // the model on its card, the context what its room holds
    const double cell = (double) m.cell_bytes_fp16 + p.part;
    const double free_room =
        (double) p.rooms[0] + p.part * p.plan_cells - p.on_card - p.draft_bytes - (double) m.ring_bytes;
    const double fits = cell > 0 ? std::max(0.0, std::floor(free_room / cell)) : 0.0;
    if (m.host_bytes > 0) say("  RAM: the per-layer inputs' table, " + gib((double) m.host_bytes) + ", pinned");
    say("  VRAM: " + no(*main) + " holds the model (" + gib(p.on_card) + ")" +
        (p.drafter.empty() ? "" : ", its drafter") + " and K and V for about " + kt(std::min(fits, whole)) +
        " tokens (" + std::to_string(m.cell_bytes_fp16 >> 10) + " KiB a token)");
    g4_context(fits, p.set,
               no(*main) + " does not hold the model with room for its context: a larger GPU, or another beside it "
                           "in its config's \"gpu\"");
}

void ModelReport::g4_split(const G4Plan& p) {   // each card its layers, their cells and its share of the partial sums
    std::string where;
    double fits = whole;
    for (size_t i = 0; i < p.ends.size(); ++i) {
        const int lo = i == 0 ? 0 : p.ends[i - 1], hi = p.ends[i];
        double weights = i + 1 == p.ends.size() ? (double) p.last : 0.0, rings = 0.0, cell = p.part;
        for (int l = lo; l < hi; ++l) {
            weights += (double) m.layer_bytes[(size_t) l];
            rings += (double) m.layer_ring_bytes[(size_t) l];
            cell += (double) m.layer_cell_bytes[(size_t) l];
        }
        fits = std::min(fits, std::floor(((double) p.rooms[i] + p.part * p.plan_cells - weights - rings) / cell));
        where += (i == 0                   ? ""
                  : i + 1 == p.ends.size() ? " and "
                                           : ", ") +
                 std::string("layers ") + std::to_string(lo) + "-" + std::to_string(hi - 1) + " on " + no(*p.cards[i]) +
                 " (" + gib(weights) + ")";
    }
    say("  VRAM: " + where + ", the last with the embedding" + (p.drafter.empty() ? "" : " and the drafter") +
        "; K and V for about " + kt(std::min(std::max(0.0, fits), whole)) + " tokens (" +
        std::to_string(m.cell_bytes_fp16 >> 10) + " KiB a token)");
    g4_context(fits, p.set, "its GPUs do not hold the model's context");
}

void ModelReport::g4_context(double fits, const std::string& set, const std::string& stop) {
    if (fits < 1.0) stops.push_back(stop);
    else if (!set.empty() && std::atof(set.c_str()) > fits)
        stops.push_back("--max-context " + set + " is past the about " + kt(fits) +
                        " tokens its GPUs hold K and V for");
    else if (set.empty()) context(fits, "", fits >= whole ? "" : " (--max-context N sets fewer)");
}

void ModelReport::g4_drafts(const json& probe, const G4Plan& p) {
    const std::string per_step =
        EngineArgs(engine_args(probe)).value("--drafts-per-step").value_or(std::to_string(gemma4::kDraftsPerStep));
    if (per_step == "0") say("  drafts: none (--drafts-per-step 0)");
    else if (p.drafter.empty())
        say(std::string("  drafts: none (no ") + gemma4::kDraftArch +
            " drafter, unsloth's mtp-*.gguf, beside the model)");
    else say("  drafts: up to " + per_step + " a window");
}

void ModelReport::hy4_drafts() {
    // its drafts as the start takes them: DFly2 named or found beside the model, else its MTP block
    json probe = c;
    const std::string line = resolve_drafter(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const EngineArgs ea(pa);
    const std::string per_step = ea.value("--drafts-per-step").value_or("");
    const std::string dfly = drafter_arg(pa);
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    if (per_step.empty() || per_step == "0") say("  drafts: none (--drafts-per-step N: up to N a window)");
    else if (!dfly.empty())
        say("  drafts: DFly2 (" + dfly + "), up to " + per_step +
            " a window, in place of the file's MTP block (its 3.6 GiB of RAM not loaded; ~0.8 GiB of the first GPU)");
    else if (ea.has("--no-mtp")) say("  drafts: none (--no-mtp, and no DFly2 beside the model)");
    else
        say("  drafts: the file's MTP block, up to " + per_step +
            " a window (no DFly2 beside the model: its shard and config.json there, or in a folder inside the model's, "
            "draft in its place)");
}

void ModelReport::mtp_drafts() {
    // Qwen3.6 / Qwen3.8-27B: the file's MTP block drafts, where it holds one
    const std::string per_step = EngineArgs(engine_args(c)).value("--drafts-per-step").value_or("");
    if (m.mtp_layers <= 0)
        say("  drafts: none (the file holds no MTP block, as a model converted without it: one token a step)");
    else if (per_step.empty() || per_step == "0")
        say("  drafts: none (--drafts-per-step N: up to N a window from the file's MTP block)");
    else say("  drafts: the file's MTP block, up to " + per_step + " a window");
}

void ModelReport::pictures() {
    const json& v = jget(c, "vision");
    if (!v.is_object()) {
        // why: none asked for, none built, or the projectors beside the model (projector_name) and why each is none the
        // start would take
        std::string why;
        if (v.is_boolean() && !v.get<bool>()) {
            why = "--no-mmproj";
        } else if (!vision_built()) {
            why = vision_not_built();
        } else {
            std::error_code ec;
            bool usable = false;
            for (fs::directory_iterator it(u8_path(m.path).parent_path(), ec), end; !ec && it != end;
                 it.increment(ec)) {
                const std::string name = u8_str(it->path().filename());
                if (!projector_name(name) || !it->is_regular_file(ec)) continue;
                if (const std::string p = projector_problem(u8_str(it->path()), m); p.empty()) usable = true;
                else why += (why.empty() ? "" : "; ") + name + ": " + p;
            }
            if (usable) why = "the config names no projector; --mmproj names one";
            else if (why.empty()) why = "no image projector made for the model (a GGUF named *mmproj*) beside it";
        }
        say("  pictures: off (" + why + ")");
        return;
    }
    const std::string mmproj = jstr(v, "mmproj");
    const std::string why = projector_problem(mmproj, m);
    if (!why.empty()) stops.push_back("the vision section's projector " + mmproj + ": " + why);
    if (!vision_built()) stops.push_back(std::string("the config has a \"vision\" section, and ") + vision_not_built());
    // (the encoder's card by its number and name, as the line that says where the model runs names them)
    std::string card = jget(v, "cuda_device").is_null() ? std::string("a GPU") : str_of(v["cuda_device"]);
    if (const int i = jget(v, "cuda_device").is_null() ? -1 : find_gpu(card, gpus); i >= 0)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) card = gpu_line(*g);
    say("  pictures: " + mmproj + ", encoded " +
        (truthy(jget(v, "gpu"))
             ? "on " + card +
                   (truthy(jget(v, "lend"))
                        ? ", in VRAM borrowed from the engine for each new picture where it can lend"
                        : "")
             : "on the CPU (" + (jget(v, "threads").is_null() ? std::string("its default") : str_of(v["threads"])) +
                   " threads)"));
}
}   // namespace

ModelCheck check_model(const json& c, const std::vector<GpuInfo>& gpus) {
    ModelCheck out;
    const std::string path = model_file(c);
    ModelFacts m;
    try {
        m = read_model(path, !core::file_check_options(engine_args(c)).ple_gguf.empty());
    } catch (const std::exception& e) {
        out.refused = e.what();
        out.stops.push_back(path + ": " + e.what());
    }
    if (m.path.empty()) return out;
    say("Model: " + m.path);
    say("  " + (m.name.empty() ? std::string("(no name)") : m.name) + ", architecture " + m.arch +
        (m.quantized_by.empty() ? "" : ", quantized by " + m.quantized_by) + ": " +
        (m.split_count > m.shards.size()
             ? std::to_string(m.shards.size()) + " of " + std::to_string(m.split_count) +
                   " shards (the PLE table's from --ple-gguf), "
             : std::to_string(m.shards.size()) + (m.shards.size() == 1 ? " file, " : " shards, ")) +
        gb((double) m.bytes));
    if (m.unsupported.empty()) {
        // what the engine's load refuses of the file, read from its headers as it reads them: the options the start
        // would give it, the drafter found beside the model among them
        json probe = c;
        (void) resolve_draft_layer(probe, m.arch);
        (void) resolve_drafter(probe, m.arch);
        m.unsupported = core::model_file_problem(m.path, core::file_check_options(engine_args(probe)));
    }
    if (!m.unsupported.empty()) {   // (where it would run and what it would take: moot)
        out.refused = m.unsupported;
        out.stops.push_back("the engine does not read this file: " + m.unsupported);
        return out;
    }
    try {
        (void) Tokenizer::from_gguf(m.path);
    } catch (const std::exception& e) {
        out.stops.push_back(std::string("its tokenizer: ") + e.what());
    }
    report_model(c, gpus, m, out.stops);
    return out;
}

void report_model(const json& cfg, const std::vector<GpuInfo>& gpus, const ModelFacts& m,
                  std::vector<std::string>& stops, std::optional<uint64_t> ram_free) {
    ModelReport(cfg, gpus, m, stops, ram_free).say_all();
}

bool check_report(const json* cfg, const std::vector<GpuInfo>& gpus, const std::string& model_error,
                  const std::string& ready) {
    std::vector<std::string> stops;   // why the model would not start
    if (!model_error.empty()) stops.push_back(model_error);
    // this PC's lines where no model is asked about; a model's report is its summary and verdict (this PC's own
    // reasons not to start among them)
    for (std::string& s : check_pc(gpus, cfg == nullptr && model_error.empty())) stops.push_back(std::move(s));
    if (cfg != nullptr)
        for (std::string& s : check_model(*cfg, gpus).stops) stops.push_back(std::move(s));
    if (stops.empty()) {
        say(cfg != nullptr ? ready : "This PC runs Lamina; -m MODEL.gguf or --config FILE checks a model.");
        return true;
    }
    say("It would not start:");
    for (const std::string& s : stops) say("  - " + s);
    return false;
}

}   // namespace lamina
