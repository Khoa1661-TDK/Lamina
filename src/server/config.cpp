// src/server/config.cpp - the run config as the server reads it (config.hpp).
#include "config.hpp"

#include "family.hpp"
#include "lamina/artifact/draft_layer.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/options.hpp"
#include "log.hpp"
#include "params.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <tuple>

namespace lamina {
namespace {

constexpr int kParallelMax = lamina::kernels::kVerifyMaxT;   // the rows the engine's batch window holds at most

using platform::set_env;

std::string arg_str(const json& a) { return a.is_string() ? a.get<std::string>() : py_dumps(a); }

std::vector<std::string> args_of(const json& cfg) {
    std::vector<std::string> out;
    for (const auto& a : args_as_list(jget(cfg, "args"))) out.push_back(arg_str(a));
    return out;
}

/// an expert profile's (layers, experts per layer) from its header (tools/make_profile.py's format)
std::optional<std::pair<uint32_t, uint32_t>> profile_shape(const std::string& path) {
    std::string bytes;
    if (!lamina::platform::read_whole_file(u8_path(path), bytes)) return std::nullopt;
    const std::streamoff size = (std::streamoff) bytes.size();
    unsigned char head[24];
    if (bytes.size() < sizeof head || std::memcmp(bytes.data(), "STRP", 4) != 0) return std::nullopt;
    std::memcpy(head, bytes.data(), sizeof head);
    auto u32 = [&](int i) {
        return (uint32_t) head[4 + 4 * i] | (uint32_t) head[5 + 4 * i] << 8 | (uint32_t) head[6 + 4 * i] << 16 |
               (uint32_t) head[7 + 4 * i] << 24;
    };
    const uint32_t nl = u32(1), ne = u32(2), n = u32(4);
    if (size < 24 + 4 * (std::streamoff) n) return std::nullopt;
    return std::make_pair(nl, ne);
}

std::string here_path(const json& cfg, const std::string& p) { return config_path(cfg, p); }

std::filesystem::path& config_origin() {
    static std::filesystem::path origin;
    return origin;
}

}   // namespace

void set_config_origin(const std::filesystem::path& folder) { config_origin() = folder; }

std::filesystem::path config_base(const json& cfg) {
    std::error_code ec;
    const std::filesystem::path origin = config_origin().empty() ? std::filesystem::current_path(ec) : config_origin();
    const std::string cwd = jstr(cfg, "cwd");
    // (an absolute "cwd" stands alone: the operator / of an absolute path is that path)
    return std::filesystem::absolute(cwd.empty() ? origin : origin / u8_path(cwd), ec).lexically_normal();
}

std::string config_path(const json& cfg, const std::string& p) {
    if (p.empty() || p == core::kBuiltinExpertProfile || u8_path(p).is_absolute()) return p;
    return u8_str((config_base(cfg) / u8_path(p)).lexically_normal());
}

json read_config(const std::string& path) {
    std::string text;
    if (!lamina::platform::read_whole_file(u8_path(path), text)) throw ConfigError(path + " cannot be read");
    if (starts_with(text, "\xEF\xBB\xBF")) text.erase(0, 3);   // Notepad adds a BOM
    json cfg;
    std::string err;
    if (!py_loads(text, cfg, &err))
        throw ConfigError(
            path + " is not valid JSON: " + err +
            ". Check the commas between the entries of \"args\" (each "
            "option and each value is its own quoted entry, e.g. \"--ple-io\", \"mmap\",) and that no entry is "
            "followed by a comma at the end of a list.");
    if (!cfg.is_object()) throw ConfigError(path + " is not a JSON object");
    args_to_list(cfg);
    return cfg;
}

json args_as_list(const json& args) {
    json out = json::array();
    if (args.is_array()) return args;
    if (!args.is_object()) return out;
    for (auto it = args.begin(); it != args.end(); ++it) {
        const json& v = it.value();
        if (v.is_null()) continue;
        if (v.is_boolean()) {
            out.push_back((v.get<bool>() ? "--" : "--no-") + it.key());
            continue;
        }
        out.push_back("--" + it.key());
        if (v.is_array())
            for (const json& x : v) out.push_back(arg_str(x));
        else out.push_back(arg_str(v));
    }
    return out;
}

std::optional<json> args_as_object(const json& args) {
    if (!args.is_array()) return std::nullopt;
    auto flag = [](const std::string& s) { return s.size() > 2 && starts_with(s, "--"); };
    auto value = [](const std::string& s) -> json {   // a number when the text is one that writes back the same
        json j;
        if (!s.empty() && (std::isdigit((unsigned char) s[0]) || s[0] == '-') && py_loads(s, j) && j.is_number() &&
            py_dumps(j) == s)
            return j;
        return s;
    };
    json out = json::object();
    for (size_t i = 0; i < args.size();) {
        const std::string f = arg_str(args[i]);
        if (!flag(f)) return std::nullopt;   // a value before any flag
        size_t j = i + 1;
        while (j < args.size() && !flag(arg_str(args[j]))) ++j;
        std::string key = f.substr(2);
        json v;
        if (j == i + 1) {
            const bool no = starts_with(key, "no-");
            v = !no;
            if (no) key = key.substr(3);
        } else if (j == i + 2) {
            v = value(arg_str(args[i + 1]));
        } else {
            v = json::array();
            for (size_t k = i + 1; k < j; ++k) v.push_back(value(arg_str(args[k])));
        }
        if (out.contains(key)) return std::nullopt;   // a flag twice: the list says it, the object could not
        out[key] = std::move(v);
        i = j;
    }
    return out;
}

void args_to_list(json& cfg) {
    if (cfg.is_object() && jget(cfg, "args").is_object()) cfg["args"] = args_as_list(cfg["args"]);
}

void split_joined_args(json& cfg) {
    if (!jget(cfg, "args").is_array()) return;
    static const std::regex joined(R"(^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$)");
    static const std::regex flag(R"(^--[A-Za-z0-9][A-Za-z0-9-]*$)");
    json out = json::array();
    std::vector<std::string> changed;
    for (const auto& a : cfg["args"]) {
        std::smatch m;
        const std::string s = a.is_string() ? a.get<std::string>() : "";
        const bool value_place =
            !out.empty() && out.back().is_string() && std::regex_match(out.back().get_ref<const std::string&>(), flag);
        if (!a.is_string() || !std::regex_match(s, m, joined) || value_place) {
            out.push_back(a);
            continue;
        }
        out.push_back(m[1].str());
        out.push_back(std::string(strip(m[2].str())));
        changed.push_back(s);
    }
    if (changed.empty()) return;
    cfg["args"] = out;
    std::string list;
    for (const auto& c : changed) list += (list.empty() ? "" : ", ") + py_repr_value(json(c));
    log_line("the config's args hold " + list +
             " as one element each: split into the flag and its value (write them "
             "as two elements, e.g. \"--ple-io\", \"mmap\")");
}

void lift_reasoning_effort_arg(json& cfg) {
    if (!jget(cfg, "args").is_array()) return;
    json out = json::array(), value;
    const json& args = cfg["args"];
    for (size_t i = 0; i < args.size();) {
        const std::string a = args[i].is_string() ? args[i].get<std::string>() : "";
        if (a == "--reasoning-effort" && i + 1 < args.size()) {
            value = args[i + 1];
            i += 2;
        } else if (starts_with(a, "--reasoning-effort=")) {
            value = a.substr(a.find('=') + 1);
            ++i;
        } else {
            out.push_back(args[i]);
            ++i;
        }
    }
    if (value.is_null()) return;
    cfg["args"] = out;
    if (jget(cfg, "reasoning_effort").is_null()) cfg["reasoning_effort"] = value;
    log_line("'--reasoning-effort' in the config's args is not an engine option: taken out of them. The thinking level "
             "is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
             py_repr_value(cfg["reasoning_effort"]));
}

namespace {

/// `s` as a shell takes it as one word
std::string shell_word(const std::string& s) { return s.find(' ') == std::string::npos ? s : "\"" + s + "\""; }

/// this platform's script that downloads the draft layer, by its path where it lies (beside the program, as a release
/// has it; in the config's folder or the one above the program's, as in a clone), else by its name
std::string draft_layer_script(const json& cfg) {
    const std::filesystem::path self = u8_path(self_dir());
    std::error_code ec;
    for (const std::filesystem::path& dir :
         {self, std::filesystem::absolute(u8_path(here_path(cfg, ".")), ec), self.parent_path()}) {
        const std::filesystem::path script = dir / kDraftLayerScript;
        if (std::filesystem::is_regular_file(script, ec)) return shell_word(u8_str(script.lexically_normal()));
    }
#ifdef _WIN32
    return kDraftLayerScript;
#else
    return std::string("./") + kDraftLayerScript;
#endif
}

/// The args' drafter flags (--drafter and its earlier names, artifact/drafter.hpp) down to the last one, the one the
/// engine takes, the others taken out: its index (its file after it), or -1 where none names a file
ptrdiff_t last_drafter(json& args) {
    std::vector<size_t> at;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i].is_string() && lamina::is_drafter_flag(args[i].get<std::string>(), arg_str(args[i + 1])))
            at.push_back(i++);
    if (at.empty()) return -1;
    for (size_t k = at.size() - 1; k-- > 0;) {   // the earlier ones, from the back: the indices before them hold
        args.erase(at[k]);
        args.erase(at[k]);
    }
    return (ptrdiff_t) (at.back() - 2 * (at.size() - 1));
}

/// Inkling 2's DSpark beside the model: the smallest dspark-*.gguf in its folder, else in its dspark/ folder (unsloth's
/// layout), else the checkpoint's own mtp.safetensors beside it (the same weights in BF16; Lucebox's files carry it),
/// made Q8_0 as the engine loads it; empty where none is
std::filesystem::path find_dspark(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path best;
    std::uintmax_t best_size = 0;
    for (const fs::path& dir : {model_dir, model_dir / "dspark"}) {
        if (!fs::is_directory(dir, ec)) continue;
        for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
            const std::string n = u8_str(e.path().filename());
            if (!e.is_regular_file(ec) || !starts_with(n, "dspark-") || !ends_with(n, ".gguf")) continue;
            const std::uintmax_t size = e.file_size(ec);
            if (best.empty() || size < best_size) {
                best = e.path();
                best_size = size;
            }
        }
        if (!best.empty()) return best;
    }
    if (const fs::path mtp = model_dir / "mtp.safetensors";
        fs::is_regular_file(mtp, ec) && lamina::inkling2::mtp_file(u8_str(mtp)))
        return mtp;
    return {};
}

/// Hy4-flash's DFly2 in `dir` as the tencent/Hy4-flash checkpoint has it: a safetensors shard of model.dfly_layers.*
/// (the checkpoint's last, model-00148-of-00148.safetensors) with the checkpoint's config.json beside it, which names
/// DFly's layers (dfly_target_kv_layers); of several shards the first by name; empty where none is
std::filesystem::path dfly_in(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string text;
    if (!lamina::platform::read_whole_file(dir / "config.json", text)) return {};
    if (text.find("\"dfly_target_kv_layers\"") == std::string::npos) return {};
    std::vector<fs::path> shards;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec))   // (each shard's header alone is read)
        if (e.is_regular_file(ec) && e.path().extension() == ".safetensors" &&
            lamina::drafter_kind(u8_str(e.path())) == lamina::DrafterKind::DFly2)
            shards.push_back(e.path());
    std::sort(shards.begin(), shards.end());
    return shards.empty() ? fs::path() : shards.front();
}

/// Hy4-flash's DFly2 beside the model, else in a folder inside the model's (the first by name that holds one; the
/// hidden ones not looked into); empty where none is
std::filesystem::path find_dfly(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::path p = dfly_in(model_dir); !p.empty()) return p;
    std::vector<fs::path> dirs;
    for (const fs::directory_entry& e : fs::directory_iterator(model_dir, ec))
        if (e.is_directory(ec) && !starts_with(u8_str(e.path().filename()), ".")) dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    for (const fs::path& d : dirs)
        if (fs::path p = dfly_in(d); !p.empty()) return p;
    return {};
}

/// Gemma 4's drafter beside the model: the smallest gemma4-assistant GGUF in its folder made for the model's width
/// (embedding_length_out: unsloth's mtp-*.gguf); empty where none is
std::filesystem::path find_assistant(const std::filesystem::path& model_dir, const std::string& model) {
    namespace fs = std::filesystem;
    std::error_code ec;
    int64_t width = -1;
    try {
        const GgufFile f(model);
        if (const MetaValue* n = f.get(std::string(gemma4::kArch) + ".embedding_length"); n != nullptr && n->is_int())
            width = (int64_t) n->u;
    } catch (const std::exception&) {
        return {};
    }
    fs::path best;
    std::uintmax_t best_size = 0;
    for (const fs::directory_entry& e : fs::directory_iterator(model_dir, ec)) {
        if (!e.is_regular_file(ec) || e.path().extension() != ".gguf") continue;
        const std::uintmax_t size = e.file_size(ec);
        if (!best.empty() && size >= best_size) continue;
        try {
            const GgufFile d(u8_str(e.path()));
            const MetaValue* a = d.get("general.architecture");
            const MetaValue* out = d.get(std::string(gemma4::kDraftArch) + ".embedding_length_out");
            if (a == nullptr || a->s != gemma4::kDraftArch || out == nullptr || !out->is_int() ||
                (int64_t) out->u != width)
                continue;
        } catch (const std::exception&) {
            continue;
        }
        best = e.path();
        best_size = size;
    }
    return best;
}

/// What a qwen4exp file's MTP block must share with its model's trunk: the width, the experts, an expert's width and
/// the trunk's layers (block_count less the next-token layers); empty where one is missing
std::vector<uint64_t> trunk_facts(const GgufFile& f, const std::string& arch) {
    std::vector<uint64_t> out;
    for (const char* k : {".embedding_length", ".expert_count", ".expert_feed_forward_length", ".block_count"}) {
        const MetaValue* v = f.get(arch + k);
        if (v == nullptr || !v->is_int()) return {};
        out.push_back(v->u);
    }
    const MetaValue* n = f.get(arch + ".nextn_predict_layers");
    const uint64_t own = n != nullptr && n->is_int() ? n->u : 0;
    if (own >= out.back()) return {};
    out.back() -= own;
    return out;
}

/// An MTP head beside the model `model` of architecture `arch`, whose files hold no block of their own: of the GGUF
/// files in its folder holding a block alone (gguf_mtp_head: unsloth's mtp-*.gguf) that follows the model's trunk, the
/// one of the fewest bytes in VRAM (its block's: a head's copies of the embedding and the head are not read, the
/// model's are); empty where none is
std::filesystem::path find_mtp_head(const std::filesystem::path& model_dir, const std::string& model,
                                    const std::string& arch) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<uint64_t> trunk;
    try {
        trunk = trunk_facts(GgufFile(gguf_split_paths(model, true).front()), arch);
    } catch (const std::exception&) {
        return {};
    }
    if (trunk.empty()) return {};
    std::tuple<uint64_t, std::uintmax_t, fs::path> best;   // the block's bytes, the file's, its path
    for (const fs::directory_entry& e : fs::directory_iterator(model_dir, ec)) {
        if (!e.is_regular_file(ec) || e.path().extension() != ".gguf") continue;
        uint64_t block = 0;
        try {
            const GgufFile f(u8_str(e.path()));
            const MetaValue* a = f.get("general.architecture");
            if (a == nullptr || a->s != arch || !lamina::gguf_mtp_head(f, arch) || trunk_facts(f, arch) != trunk)
                continue;
            for (const TensorInfo& t : f.tensors())
                if (block_layer(t.name) >= 0) block += tensor_payload_bytes(t);
        } catch (const std::exception&) {
            continue;
        }
        auto key = std::make_tuple(block, e.file_size(ec), e.path());
        if (std::get<2>(best).empty() || key < best) best = std::move(key);
    }
    return std::get<2>(best);
}

/// Whether the model file `path` (any of its shards) has an MTP block of its own (`arch`.nextn_predict_layers:
/// Qwen4-35B-A3B's), which the engine drafts with where no --drafter names a layer
bool own_mtp_block(const std::string& path, const std::string& arch) {
    try {
        const GgufFile f(gguf_split_paths(path, true).front());
        const MetaValue* n = f.get(arch + ".nextn_predict_layers");
        return n != nullptr && n->is_int() && n->u > 0;
    } catch (const std::exception&) {
        return false;
    }
}

}   // namespace

std::string resolve_draft_layer(json& cfg, const std::string& arch) {
    if (lamina::family_facts(arch).drafts != lamina::DraftSource::kDraftLayer || !jget(cfg, "args").is_array())
        return "";
    namespace fs = std::filesystem;
    json& args = cfg["args"];
    std::error_code ec;
    const fs::path model_dir = fs::absolute(u8_path(model_file(cfg)), ec).parent_path().lexically_normal();
    // a model file with an MTP block of its own drafts with it (--no-mtp: none): no layer added, none asked for
    const bool own = own_mtp_block(model_file(cfg), arch);
    // the warning's parts: why, the folder the download goes to, what the config needs then
    std::string why, into = shell_word(u8_str(model_dir)), then = ": the server takes it from beside the model";
    bool named = false;
    if (const ptrdiff_t i = last_drafter(args); i >= 0) {
        const std::string flag = arg_str(args[i]), name = arg_str(args[i + 1]);
        const fs::path at = fs::absolute(u8_path(here_path(cfg, name)), ec).lexically_normal();
        if (fs::is_regular_file(at, ec)) return "";   // the engine reads it (and refuses a file of another kind)
        if (own) {                                    // (the engine stops at a file it cannot read)
            args.erase((size_t) i);
            args.erase((size_t) i);
            return "[lamina] " + flag + " " + name + " is not there: the model file's MTP block drafts";
        }
        const bool folder = fs::is_directory(at, ec);
        std::string gone;   // a folder of the earlier layout: what the engine cannot do without
        for (const char* f : {"dense.txt", "dense.bin", "experts.bin"})
            if (folder && !fs::is_regular_file(at / f, ec)) gone += (gone.empty() ? "" : ", ") + std::string(f);
        if (folder && gone.empty()) return "";
        named = true;
        why = flag + " " + name +
              (folder ? " is a folder without " + gone + " (the layer's earlier layout)" : " is not there");
        if (!folder && at.filename() == kDraftLayerFile) {   // download it where the config names it
            into = shell_word(u8_str(at.parent_path()));
            then.clear();
        } else {
            then = ",\n         then take \"" + flag + "\", \"" + name +
                   "\" out of the config's \"args\": the server takes "
                   "the file from beside the model";
        }
        args.erase((size_t) i);   // the engine stops at a file it cannot read
        args.erase((size_t) i);
    }
    if (!named && own) return "";
    if (!named) {   // none named: the layer's file beside the model, else beside the program
        for (const fs::path& dir : {model_dir, u8_path(self_dir())}) {
            const fs::path at = (dir / kDraftLayerFile).lexically_normal();
            if (fs::is_regular_file(at, ec)) {
                args.push_back(lamina::kDrafterFlag);
                args.push_back(u8_str(at));
                return "[lamina] draft layer: " + u8_str(at);
            }
        }
        why = std::string("no ") + kDraftLayerFile +
              " beside the model or the program, and the config's \"args\" name no "
              "--drafter";
    }
    if (const fs::path head = find_mtp_head(model_dir, model_file(cfg), arch); !head.empty()) {
        args.push_back(lamina::kDrafterFlag);
        args.push_back(u8_str(head));
        return "[lamina] draft layer: " + u8_str(head) + ", an MTP head (" + why + ")";
    }
    return "[lamina] WARNING: no draft layer (" + why +
           "): generation runs without its drafts, a verify window a "
           "token, and is slower.\n         Download it (0.8 GB) with  " +
           draft_layer_script(cfg) + " " + into + "  (or from\n         " + kDraftLayerUrl + ")" + then;
}

namespace {
/// the drafter file of a family's drafts' `source` beside the model in `model_dir`; empty where none is (or the source
/// is no file)
std::filesystem::path drafter_beside(DraftSource source, const std::filesystem::path& model_dir,
                                     const std::string& model) {
    switch (source) {
        case DraftSource::kDSpark: return find_dspark(model_dir);
        case DraftSource::kDFly2: return find_dfly(model_dir);
        case DraftSource::kAssistant: return find_assistant(model_dir, model);
        default: return {};
    }
}
}   // namespace

std::string resolve_drafter(json& cfg, const std::string& arch) {
    const lamina::DraftSource source = lamina::family_facts(arch).drafts;
    const bool dfly = source == lamina::DraftSource::kDFly2;
    if ((source != lamina::DraftSource::kDSpark && !dfly && source != lamina::DraftSource::kAssistant) ||
        !jget(cfg, "args").is_array())
        return "";
    namespace fs = std::filesystem;
    json& args = cfg["args"];
    std::error_code ec;
    const std::string per_step = EngineArgs(args_of(cfg)).value("--drafts-per-step").value_or("");
    // drafts asked for: Inkling 2's 7 and Gemma 4's 3 by default, Hy4-flash's none (its preset's 4)
    const bool drafts = per_step.empty() ? !dfly : per_step != "0";
    if (const ptrdiff_t i = last_drafter(args); i >= 0) {
        const std::string flag = arg_str(args[i]), name = arg_str(args[i + 1]);
        if (fs::is_regular_file(fs::absolute(u8_path(here_path(cfg, name)), ec), ec)) return "";
        args.erase((size_t) i);   // the engine stops at a file that is not there (Hy4-flash's with no drafts asked too)
        args.erase((size_t) i);
        if (!drafts) return "";
        return "[lamina] WARNING: no drafter (" + flag + " " + name + " is not there): " +
               (dfly ? "the model file's MTP block drafts instead (none with --no-mtp)"
                     : "generation runs without its drafts");
    }
    if (!drafts) return "";
    const fs::path model_dir = fs::absolute(u8_path(model_file(cfg)), ec).parent_path().lexically_normal();
    const fs::path found = drafter_beside(source, model_dir, model_file(cfg));
    if (found.empty()) return "";
    args.push_back(lamina::kDrafterFlag);
    args.push_back(u8_str(found.lexically_normal()));
    return "[lamina] drafter: " + u8_str(found.lexically_normal());
}

namespace {

/// the "gpu" value's items: numbers, cards' texts (a comma inside one is its settings') or objects; a text of numbers
/// and commas ("0,2") its numbers, a JSON text ("[0, 2]") its items
std::vector<json> gpu_items(const json& g) {
    std::vector<json> out;
    auto text = [&](const std::string& raw) {
        const std::string s(strip(raw));
        if (s.empty()) return;
        if (s[0] == '[' || s[0] == '{') {
            json j;
            if (py_loads(s, j)) {
                if (j.is_array())
                    for (const json& x : j) out.push_back(x);
                else out.push_back(j);
                return;
            }
        }
        const std::vector<std::string> parts = split(s, ",");
        const bool numbers = std::all_of(parts.begin(), parts.end(),
                                         [](const std::string& p) { return core::card_number(strip(p)).has_value(); });
        if (!numbers) {
            out.push_back(s);
            return;
        }
        for (const std::string& p : parts) out.push_back(*core::card_number(strip(p)));
    };
    if (g.is_array()) {
        for (const json& x : g) {
            if (x.is_string()) text(x.get<std::string>());
            else if (!x.is_null()) out.push_back(x);
        }
    } else if (g.is_string()) {
        text(g.get<std::string>());
    } else if (!g.is_null()) {
        out.push_back(g);
    }
    return out;
}

bool numbers_only(const std::vector<json>& items) {
    return std::all_of(items.begin(), items.end(), [](const json& x) { return x.is_number_integer(); });
}

/// a JSON value as a card setting's text: text as it is, a number as JSON writes it
std::string card_value(const json& v) { return v.is_string() ? v.get<std::string>() : py_dumps(v); }

}   // namespace

std::vector<int> gpu_list(const json& cfg) {
    const std::vector<json> items = gpu_items(jget(cfg, "gpu"));
    std::vector<int> out;
    if (!numbers_only(items)) return out;   // cards: gpu_cards
    for (const json& x : items) out.push_back(x.get<int>());
    return out;
}

std::optional<std::vector<std::string>> gpu_cards(const json& cfg) {
    const std::vector<json> items = gpu_items(jget(cfg, "gpu"));
    if (items.empty() || numbers_only(items)) return std::nullopt;
    std::vector<std::string> out;
    for (const json& x : items) {
        std::string text;
        if (x.is_object()) {
            const json& id = jget(x, "id");
            if (id.is_null())
                throw ConfigError("\"gpu\": " + py_repr_value(x) + " names no card: {\"id\": \"RTX 3090\", ...}");
            text = card_value(id);
            for (auto it = x.begin(); it != x.end(); ++it)
                if (it.key() != "id") text += "," + it.key() + "=" + card_value(it.value());
        } else {
            text = card_value(x);
        }
        program::GpuCard card;
        std::string why;
        if (!program::parse_gpu_card(text, card, why)) throw ConfigError("\"gpu\": " + why);
        out.push_back(text);
    }
    return out;
}

std::optional<std::vector<json>> card_objects(const json& cfg) {
    const std::optional<std::vector<std::string>> texts = gpu_cards(cfg);
    if (!texts) return std::nullopt;
    std::vector<json> out;
    for (const std::string& t : *texts) {   // "id,key=value,..." as parse_gpu_card took it
        const std::vector<std::string> items = split(t, ",");
        json c = {{"id", std::string(strip(items[0]))}};
        for (size_t i = 1; i < items.size(); ++i) {
            const std::string item(strip(items[i]));
            const size_t eq = item.find('=');
            if (eq != std::string::npos)
                c[lower(std::string(strip(item.substr(0, eq))))] = std::string(strip(item.substr(eq + 1)));
        }
        out.push_back(std::move(c));
    }
    return out;
}

json cards_json(const std::vector<json>& cards) {
    auto number = [](const json& c) {
        const std::string id = card_value(c["id"]);
        return c.size() == 1 && core::card_number(id).has_value();
    };
    const bool objects = std::all_of(cards.begin(), cards.end(), number);
    json out = json::array();
    for (const json& c : cards) out.push_back(c.size() == 1 && !objects ? c["id"] : c);
    return out;
}

json gpu_canonical(const json& g) {
    const std::vector<json> items = gpu_items(g);
    if (items.empty()) return g;
    json out = json::array();
    for (const json& x : items) out.push_back(x);
    return out;
}

EngineArgs::EngineArgs(const std::vector<std::string>& words) {
    // an option's words: the engine's own table, else the next word that is no option
    auto words_of = [](const std::string& flag) -> int {
        for (const program::OptionHelp& o : program::engine_options())
            if (flag == o.flag) return *o.value == '\0' ? 0 : 1;
        if (const program::DeprecatedOption* d = program::deprecated_option(flag.c_str()))
            return *d->value == '\0' ? 0 : 1;
        return -1;
    };
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        if (w.size() <= 2 || w.compare(0, 2, "--") != 0) continue;   // (a word no option took)
        const int n = words_of(w);
        if (n == 0) {
            opts_.emplace_back(w, "");
        } else if (i + 1 < words.size() &&
                   (n == 1 || !(words[i + 1].size() > 2 && words[i + 1].compare(0, 2, "--") == 0))) {
            opts_.emplace_back(w, words[++i]);
        } else if (n < 0) {
            opts_.emplace_back(w, "");   // (one the table does not list, no word after it: a switch)
        }
    }
}

std::optional<std::string> EngineArgs::value(std::string_view flag) const {
    for (auto it = opts_.rbegin(); it != opts_.rend(); ++it)
        if (it->first == flag) return it->second;
    return std::nullopt;
}

std::optional<std::string> EngineArgs::value_of(std::initializer_list<std::string_view> names) const {
    for (auto it = opts_.rbegin(); it != opts_.rend(); ++it)
        if (std::find(names.begin(), names.end(), it->first) != names.end()) return it->second;
    return std::nullopt;
}

std::vector<std::string> config_args(const json& cfg) { return args_of(cfg); }

std::vector<std::string> EngineArgs::values(std::string_view flag) const {
    std::vector<std::string> out;
    for (const auto& [f, v] : opts_)
        if (f == flag) out.push_back(v);
    return out;
}

std::vector<std::string> engine_cards(const json& cfg) {
    if (auto cards = gpu_cards(cfg)) return *cards;
    const std::vector<std::string> args = args_of(cfg);
    std::vector<std::string> out = EngineArgs(args).values("--gpu");
    if (!out.empty()) return out;
    std::optional<std::string> main;
    std::vector<std::string> tiers;
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == "--main-gpu") main = args[i + 1];
        if (args[i] == "--second-gpu" || args[i] == "--tier-gpus") {
            tiers.clear();
            for (const std::string& x : split(args[i + 1], ",")) {
                const std::string s(strip(x));
                if (!s.empty() && s[0] != '-') tiers.push_back(s);
            }
        }
    }
    if (!main && tiers.empty()) return out;
    out.push_back(main.value_or("0"));
    out.insert(out.end(), tiers.begin(), tiers.end());
    return out;
}

namespace {
// CUDA_VISIBLE_DEVICES as the process started with it (the server sets its own for the engine later): the cards CUDA
// shows this process, numbers in the bus order (main sets it) or UUIDs or their starts; nullopt: not set, or a form
// read here as all of them (MIG)
const std::optional<std::vector<std::string>> g_visible = [] {
    const char* v = std::getenv("CUDA_VISIBLE_DEVICES");
    std::optional<std::vector<std::string>> out;
    if (v == nullptr) return out;
    out.emplace();
    for (std::string item : split(v, ",")) {
        item = std::string(strip(item));
        if (item.empty()) break;   // (CUDA stops at the first item it cannot read)
        if (lower(item).rfind("mig-", 0) == 0) return std::optional<std::vector<std::string>>();
        out->push_back(lower(item));
    }
    return out;
}();

bool visible(const GpuInfo& g) {
    if (!g_visible) return true;
    for (const std::string& v : *g_visible) {
        const std::optional<int> number = core::card_number(v);
        if (number ? *number == g.index : lower(g.uuid).rfind(v, 0) == 0) return true;
    }
    return false;
}
}   // namespace

std::optional<GpuInfo> gpu_from_smi(const std::string& line) {
    std::vector<std::string> f = split(line, ",");
    for (auto& x : f) x = std::string(strip(x));
    auto digits = [](const std::string& s) { return !s.empty() && std::all_of(s.begin(), s.end(), ::isdigit); };
    if (f.size() != 8 || !digits(f[0])) return std::nullopt;
    GpuInfo g{(int) std::strtol(f[0].c_str(), nullptr, 10), f[1], f[2], f[3]};
    g.memory_mib = digits(f[4]) ? std::atoll(f[4].c_str()) : -1;
    const size_t dot = f[5].find('.');   // "8.6"; "[N/A]" where the driver does not say
    if (dot != std::string::npos && std::isdigit((unsigned char) f[5][0]))
        g.cc = std::atoi(f[5].c_str()) * 10 + std::atoi(f[5].c_str() + dot + 1);
    g.display = lower(f[6]) == "enabled";
    g.driver = f[7];
    return g;
}

namespace {
// a PCI bus id's domain, bus and device, nvidia-smi's ("00000000:01:00.0") and CUDA's ("0000:01:00.0") alike
bool same_bus(const std::string& a, const std::string& b) {
    const std::optional<core::PciBus> x = core::parse_pci_bus(a);
    return x && x == core::parse_pci_bus(b);
}
}   // namespace

std::vector<GpuInfo> nvidia_gpus() {
    std::vector<GpuInfo> out;
    try {
        SpawnOptions o;
        const char* smi = std::getenv("LAMINA_NVIDIA_SMI");
        o.args = {smi != nullptr && *smi != '\0' ? smi : "nvidia-smi",
                  "--query-gpu=index,name,pci.bus_id,uuid,memory.total,compute_cap,display_active,"
                  "driver_version",
                  "--format=csv,noheader,nounits"};
        o.in = SpawnOptions::null;
        o.out = SpawnOptions::pipe;
        o.err = SpawnOptions::null;
        Process p(o);
        std::string line;
        while (p.read_line(line, 30) == 1) {
            std::optional<GpuInfo> g = gpu_from_smi(line);
            if (!g) continue;
            bool known = false;   // (the display flag reads off while a monitor sleeps: NVML's desktop use too)
            g->display = g->display || core::gpu_in_desktop_use(g->bus_id, known);
            g->display_known = known || g->display;
            if (visible(*g)) out.push_back(std::move(*g));
        }
        p.wait(30);
    } catch (const std::exception&) {}
    const bool unknown = std::any_of(out.begin(), out.end(), [](const GpuInfo& g) { return g.memory_mib < 0; });
    if (out.empty() || unknown) {
        // CUDA's own list (its CUDA_VISIBLE_DEVICES applied; the bus order, main sets it): a card's memory nvidia-smi
        // does not say (a GPU of unified memory: the system's), or every card where it lists none (no nvidia-smi)
        const std::vector<core::GpuInfo> cuda = core::list_gpus(true);
        if (out.empty()) {
            for (const core::GpuInfo& c : cuda) {
                GpuInfo g{c.ordinal, c.name, c.bus_id, c.uuid};
                g.memory_mib = (int64_t) (c.memory >> 20);
                g.cc = c.cc;
                g.display_known = false;
                out.push_back(std::move(g));
            }
        } else {
            for (GpuInfo& g : out)
                for (const core::GpuInfo& c : cuda)
                    if (g.memory_mib < 0 && same_bus(g.bus_id, c.bus_id)) g.memory_mib = (int64_t) (c.memory >> 20);
        }
    }
    return out;
}

int pick_main_gpu(const std::vector<GpuInfo>& gpus, const std::vector<int>& allowed) {
    std::vector<core::MainCard> cards;   // (a compute capability nvidia-smi does not say: the engine's check decides)
    for (const GpuInfo& g : gpus)
        cards.push_back({g.index, g.cc, g.display, g.memory_mib,
                         allowed.empty() || std::find(allowed.begin(), allowed.end(), g.index) != allowed.end()});
    return core::pick_main_card(cards);
}

int find_gpu(const std::string& spec_in, const std::vector<GpuInfo>& gpus, std::string* why) {
    // a number (or, when no card has it, a word of a name: "3090"), a UUID or its start, a PCI bus id, or a name or a
    // part of one (a whole name first): core::find_cards, nvidia-smi's numbers
    const std::string s(strip_chars(strip(spec_in), "\"'"));
    std::vector<core::CardName> cards;
    for (const GpuInfo& g : gpus) cards.push_back({g.index, g.name, g.bus_id, g.uuid});
    const std::vector<size_t> hits = core::find_cards(cards, s);
    if (hits.size() == 1) return gpus[hits[0]].index;
    if (why != nullptr) {   // the engine's words (core::find_gpu), nvidia-smi's list in place of CUDA's
        const bool num = !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
        if (gpus.empty()) {
            *why = "nvidia-smi lists no GPU";
        } else if (hits.empty() && num) {
            *why = "no GPU " + s + " (nvidia-smi lists " + std::to_string(gpus.size()) + ") or GPU named so";
        } else if (hits.empty()) {
            *why = "no GPU is " + s;
        } else {
            *why = "several GPUs match " + s + " (name one by its UUID):";
            for (const size_t i : hits)
                *why += " " + std::to_string(gpus[i].index) + " " + gpus[i].name + " " + gpus[i].uuid + ";";
            why->pop_back();
        }
    }
    return -1;
}

std::vector<int> engine_gpus(const json& cfg) {
    // (numbers alone are as given; cards named, or none, are read against nvidia-smi's list)
    return engine_gpus(cfg, gpu_list(cfg).empty() ? nvidia_gpus() : std::vector<GpuInfo>{});
}

std::vector<int> engine_gpus(const json& cfg, const std::vector<GpuInfo>& gpus, std::string* why) {
    const std::vector<int> listed = gpu_list(cfg);
    if (!listed.empty()) return listed;
    const std::vector<std::string> cards = engine_cards(cfg);
    // none named (or auto first): the engine's pick, core::pick_main_gpu's rule (0 where nvidia-smi lists nothing)
    const int picked = pick_main_gpu(gpus, {});
    int main_gpu = picked >= 0 ? gpus[(size_t) picked].index : 0;
    if (cards.empty()) return gpus.empty() ? std::vector<int>{} : std::vector<int>{main_gpu};
    auto name = [](const std::string& card) { return std::string(strip(card.substr(0, card.find(',')))); };
    auto index = [&](const std::string& spec, std::string* w) {   // a number as given when nvidia-smi lists nothing
        if (const std::optional<int> k = core::card_number(spec); gpus.empty() && k) return *k;
        return find_gpu(spec, gpus, w);
    };
    std::vector<std::string> tiers;
    if (const std::string m = name(cards[0]); m == "auto") {
        tiers.push_back("auto");
    } else {
        std::string w;
        main_gpu = index(m, &w);
        if (main_gpu < 0) {   // the engine stops at it; said with what named it
            const char* by = gpu_cards(cfg)                          ? "\"gpu\""
                             : EngineArgs(args_of(cfg)).has("--gpu") ? "--gpu"
                                                                     : "--main-gpu";
            if (why != nullptr) *why = std::string(by) + " " + m + ": " + w;
            return {};
        }
    }
    for (size_t i = 1; i < cards.size(); ++i) tiers.push_back(name(cards[i]));
    std::vector<int> out = {main_gpu};
    if (tiers.size() == 1 && tiers[0] == "auto") {   // as the engine's auto: the cards it runs on, three at most
        for (const auto& g : gpus)
            if (g.index != main_gpu && (g.cc == 0 || g.cc >= 80) && out.size() <= 3) out.push_back(g.index);
        return out;
    }
    for (const auto& t : tiers) {   // one no card matches the engine leaves out
        const int i = index(t, nullptr);
        if (i >= 0 && std::find(out.begin(), out.end(), i) == out.end() && out.size() <= 3)
            out.push_back(i);   // kMaxGpuTiers
    }
    return out;
}

std::optional<std::vector<std::string>> effort_end_args(const json& cfg, const Tokenizer& tok) {
    if (jget(cfg, "effort_position") != "end") return std::nullopt;
    const std::vector<int32_t> role = tok.encode("system", true);
    if (role.size() != 1) {
        log_line("effort_position \"end\" needs the role \"system\" to be one token: the reasoning effort stays at the "
                 "top of the prompt");
        return std::nullopt;
    }
    log_line(
        "effort_position end: a request's non-default reasoning effort goes right before the answer, so changing it "
        "keeps the cached conversation");
    return std::vector<std::string>{"--tail-role-token", std::to_string(role[0])};
}

double engine_silence_s(const json& cfg) {
    const json& v = jget(cfg, "engine_silence_s");
    return v.is_number() ? v.get<double>() : kEngineSilenceDefaultS;
}

std::optional<int64_t> parallel_of(const json& cfg) {
    const json& n = jget(cfg, "parallel");
    if (n.is_null() || n == false) return std::nullopt;
    if (!n.is_number_integer() || n.get<int64_t>() < 1 || n.get<int64_t>() > kParallelFlagMax)
        throw ConfigError("parallel (--parallel) must be a whole number of requests in 1.." +
                          std::to_string(kParallelFlagMax) + ", not " + py_repr_value(n));
    return n.get<int64_t>();
}

std::vector<std::string> engine_args(const json& cfg) {
    std::vector<std::string> args = args_of(cfg);
    // the config's "model" when its args name none
    if (!EngineArgs(args).has("--native") && !jstr(cfg, "model").empty())
        args.insert(args.begin(), {"--native", here_path(cfg, jstr(cfg, "model"))});
    // "gpu" as cards: a --gpu each, in place of the args' own GPU names
    if (const auto cards = gpu_cards(cfg)) {
        std::vector<std::string> kept;
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string& a = args[i];
            if ((a == "--main-gpu" || a == "--second-gpu" || a == "--tier-gpus" || a == "--gpu") &&
                i + 1 < args.size()) {
                ++i;
                continue;
            }
            kept.push_back(a);
        }
        args = std::move(kept);
        for (const std::string& c : *cards) args.insert(args.end(), {"--gpu", c});
    }
    // "p2p": the GPUs' peer access, the engine's --p2p - its text, or {"CARD+CARD": "MODE", ...} as its rules in order
    if (const json& p2p = jget(cfg, "p2p"); !p2p.is_null() && !EngineArgs(args).has("--p2p")) {
        std::string text;
        if (p2p.is_string()) {
            text = p2p.get<std::string>();
        } else if (p2p.is_boolean()) {
            text = p2p.get<bool>() ? "auto" : "off";
        } else if (p2p.is_object()) {
            for (const auto& [pair, mode] : p2p.items())
                text +=
                    (text.empty() ? "" : ",") + pair + "=" + (mode.is_string() ? mode.get<std::string>() : mode.dump());
        }
        if (!text.empty()) args.insert(args.end(), {"--p2p", text});
    }
    // the "vision" section is the engine's --vision (#1322: without it the server advertised images and the engine
    // refused every picture)
    if (jget(cfg, "vision").is_object() && !EngineArgs(args).has("--vision")) args.push_back("--vision");
    // #465 (opt-in): "parallel": N - up to N requests decode together in the engine's batch slots
    const std::optional<int64_t> n = parallel_of(cfg);
    if (const EngineArgs ea(args); n && *n > 1 && !ea.has("--batch") && !ea.has("--slots")) {
        if (*n > kParallelMax && !ea.has("--batch-mtp"))
            log_line("\"parallel\": " + std::to_string(*n) + " - the engine runs at most " +
                     std::to_string(kParallelMax) + " requests together; it will use " + std::to_string(kParallelMax));
        args.insert(args.end(), {"--batch", std::to_string(*n)});
    }
    // #477 (opt-in): "expert_profile_save": the engine saves what its adaptive tier learned there, and the next start
    // begins from it when it is a profile of the same model
    const json& save = jget(cfg, "expert_profile_save");
    if (!save.is_string() || strip(save.get<std::string>()).empty() || EngineArgs(args).has("--expert-profile-save"))
        return args;
    args.insert(args.end(), {"--expert-profile-save", save.get<std::string>()});
    const json& every = jget(cfg, "expert_profile_save_every");
    if (every.is_number() && every.get<double>() >= 0)
        args.insert(args.end(),
                    {"--expert-profile-save-every",
                     every.is_number_integer() ? std::to_string(every.get<int64_t>()) : py_repr(every.get<double>())});
    // the profile the engine would start from: the args' --expert-profile, else (--serve) the built-in one of the
    // model's shape (the one a config's earlier path to the clone's data/expert-profile.bin stands for too)
    auto at = std::find(args.begin(), args.end(), "--expert-profile");
    const bool named = at != args.end() && at + 1 != args.end();
    const auto learned = profile_shape(here_path(cfg, save.get<std::string>()));
    const bool builtin = !named || *(at + 1) == core::kBuiltinExpertProfile ||
                         core::legacy_expert_profile_path(here_path(cfg, *(at + 1)));
    const auto base = !builtin ? profile_shape(here_path(cfg, *(at + 1)))
                      : learned && !core::builtin_expert_profile(learned->first, learned->second).empty()
                          ? learned
                          : std::nullopt;
    if (learned && learned == base) {
        if (named) *(at + 1) = save.get<std::string>();
        else args.insert(args.end(), {"--expert-profile", save.get<std::string>()});
    }
    return args;
}

std::vector<std::string> deprecated_options(const json& file, const std::vector<std::string>& line) {
    std::vector<std::string> out;
    auto add = [&](const std::string& note) {
        if (std::find(out.begin(), out.end(), note) == out.end()) out.push_back(note);
    };
    if (EngineArgs(args_of(file)).has("--native")) add("--native: the config's \"model\"");
    auto scan = [&](const std::vector<std::string>& args) {
        for (size_t i = 0; i < args.size(); ++i) {
            const program::DeprecatedOption* d = program::deprecated_option(args[i].c_str());
            if (d == nullptr) continue;
            std::string used = args[i];
            if (*d->value && i + 1 < args.size()) used += " " + shell_word(args[++i]);
            add(used + ": " + d->instead);
        }
    };
    scan(line);
    return out;
}

void apply_engine_options(json& cfg, const std::vector<EngineOption>& opts) {
    if (opts.empty()) return;
    auto flag = [](const std::string& s) { return s.size() > 2 && starts_with(s, "--"); };
    std::set<std::string> drop;
    bool drafter = false;   // the line names a drafter: the args' own go under any of its names
    for (const EngineOption& o : opts) {
        drop.insert(o[0]);
        const bool file = lamina::is_drafter_flag(o[0], o.size() > 1 ? o[1] : "");
        drafter = drafter || file;
        // its other form; not between a drafter's --mtp FILE and Hy4-flash's --no-mtp (the file's MTP block left
        // out), which are no one option's two forms
        const auto on = after_prefix(o[0], "--no-");
        const std::string other = on ? "--" + std::string(*on) : "--no-" + o[0].substr(2);
        const auto& names = lamina::drafter_flags();
        if (!file && std::find(names.begin(), names.end(), other) == names.end()) drop.insert(other);
    }
    const std::vector<std::string> args = args_of(cfg);
    json out = json::array();
    for (size_t i = 0; i < args.size();) {
        if (flag(args[i]) && (drop.count(args[i]) > 0 ||
                              (drafter && lamina::is_drafter_flag(args[i], i + 1 < args.size() ? args[i + 1] : "")))) {
            for (++i; i < args.size() && !flag(args[i]);) ++i;   // its values
            continue;
        }
        out.push_back(args[i++]);
    }
    for (const EngineOption& o : opts)
        for (const std::string& w : o) out.push_back(w);
    cfg["args"] = std::move(out);
}

std::string model_file(const json& cfg) {
    if (const auto native = EngineArgs(args_of(cfg)).value("--native")) return here_path(cfg, *native);
    const std::string model = jstr(cfg, "model");   // the config's "model" when its args name none
    return model.empty() ? "" : here_path(cfg, model);
}

const std::vector<std::pair<std::string, std::string>>& offline_env() {
    // what the common runtimes honour (Hugging Face, Transformers, pip, the proxies): an accidental call fails fast
    static const std::vector<std::pair<std::string, std::string>> env = {{"HF_HUB_OFFLINE", "1"},
                                                                         {"TRANSFORMERS_OFFLINE", "1"},
                                                                         {"HF_HUB_DISABLE_TELEMETRY", "1"},
                                                                         {"DO_NOT_TRACK", "1"},
                                                                         {"PIP_NO_INDEX", "1"},
                                                                         {"PIP_DISABLE_PIP_VERSION_CHECK", "1"},
                                                                         {"NO_PROXY", "*"},
                                                                         {"no_proxy", "*"},
                                                                         {"HTTP_PROXY", ""},
                                                                         {"HTTPS_PROXY", ""},
                                                                         {"http_proxy", ""},
                                                                         {"https_proxy", ""},
                                                                         {"LAMINA_OFFLINE", "1"}};
    return env;
}

void apply_engine_env(const json& cfg, bool offline) {
    const std::vector<int> gpus = gpu_list(cfg);
    if (!gpus.empty()) {   // issue #51: the GPU(s) as nvidia-smi numbers them (CUDA's own order can differ)
        std::string v;
        for (const int g : gpus) v += (v.empty() ? "" : ",") + std::to_string(g);
        set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        set_env("CUDA_VISIBLE_DEVICES", v);
    }
    const json& env = jget(cfg, "env");   // engine settings the config carries
    if (env.is_object())
        for (auto it = env.begin(); it != env.end(); ++it) set_env(it.key(), arg_str(it.value()));
    if (offline)   // last, so the config's own "env" cannot remove the policy
        for (const auto& [k, v] : offline_env()) set_env(k, v);
}

void show_vision_gpu(const json& cfg, std::vector<GpuInfo>& gpus) {
    const std::vector<int> engine = gpu_list(cfg);
    const json& v = jget(cfg, "vision");
    const json& dev = jget(v, "cuda_device");
    if (engine.empty() || !v.is_object() || !truthy(jget(v, "gpu")) || dev.is_null()) return;
    const std::string spec(strip(arg_str(dev)));
    if (spec.empty()) return;
    if (gpus.empty()) gpus = nvidia_gpus();
    const int index = find_gpu(spec, gpus);   // -1 where nvidia-smi lists nothing: the name as it is
    const int named = index >= 0 ? index : core::card_number(spec).value_or(-1);
    if (named >= 0 && std::find(engine.begin(), engine.end(), named) != engine.end()) return;   // one of the engine's
    std::string list;
    for (const int g : engine) list += (list.empty() ? "" : ",") + std::to_string(g);
    set_env("CUDA_VISIBLE_DEVICES", list + "," + (named >= 0 ? std::to_string(named) : spec));
    core::engine_gpu_count((int) engine.size());
}

std::vector<std::string> offline_blockers(const json& cfg) {
    std::vector<std::string> needs;
    const json& servers = truthy(jget(cfg, "mcp_servers")) ? cfg["mcp_servers"] : jget(cfg, "mcpServers");
    if (truthy(servers))
        needs.push_back("the config declares " +
                        std::to_string(servers.is_object() || servers.is_array() ? servers.size() : 1) +
                        " MCP server(s), which are started as subprocesses and may fetch tools");
    for (const char* key : {"before_load", "beforeLoad"})
        if (truthy(jget(cfg, key)))
            needs.push_back(std::string("the config declares a ") + key +
                            " command, which runs before the model loads");
    for (const char* key : {"images", "vision"}) {
        const json& section = jget(cfg, key);
        if (!section.is_object()) continue;
        for (const char* field : {"remote_sources", "allowed_hosts", "url"})
            if (truthy(jget(section, field)))
                needs.push_back(std::string("the config's ") + key + "." + field + " permits network sources");
    }
    return needs;
}

namespace {

bool is_flag(const std::string& s) { return s.size() > 2 && starts_with(s, "--"); }

/// an older flag's number with its unit
std::string with_unit(const std::string& number, const char* u) {
    char b[48];
    std::snprintf(b, sizeof b, "%g%s", std::atof(number.c_str()), u);
    return b;
}

/// the tiers' options under their older names in `a` renamed, a value given its unit
void rename_older(std::vector<std::string>& a) {
    struct Rename {
        const char *from, *to, *unit;
    };
    static const Rename kRenames[] = {{"--second-gpu-clocks-hold", "--clocks-hold", "s"},
                                      {"--second-gpu-clocks-lead", "--clocks-lead", "s"},
                                      {"--second-gpu-min-mb", "--tier-min", "M"},
                                      {"--second-gpu-adapt", "--tier-adapt", nullptr},
                                      {"--no-second-gpu-adapt", "--no-tier-adapt", nullptr}};
    for (size_t i = 0; i < a.size(); ++i)
        for (const Rename& r : kRenames) {
            if (a[i] != r.from) continue;
            a[i] = r.to;
            if (r.unit != nullptr && i + 1 < a.size() && !is_flag(a[i + 1]))
                a[i + 1] =
                    std::string(r.unit) == "s" && std::atof(a[i + 1].c_str()) < 0 ? "off" : with_unit(a[i + 1], r.unit);
        }
}

}   // namespace

json modern_config(json cfg, bool flash) {
    std::vector<std::string> a = args_of(cfg);
    auto at = [&](const std::string& f) -> std::optional<size_t> {
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] == f) return i;
        return std::nullopt;
    };
    auto value = [&](const std::string& f) -> std::optional<std::string> {   // the word after the flag
        const auto i = at(f);
        if (!i || *i + 1 >= a.size() || is_flag(a[*i + 1])) return std::nullopt;
        return a[*i + 1];
    };
    auto erase = [&](const std::string& f) {   // the flag and its values
        if (const auto i = at(f)) {
            size_t j = *i + 1;
            while (j < a.size() && !is_flag(a[j])) ++j;
            a.erase(a.begin() + (std::ptrdiff_t) *i, a.begin() + (std::ptrdiff_t) j);
        }
    };
    // the GPUs as cards: "gpu"'s, else --main-gpu's and --second-gpu's (--tier-gpus') names, the main GPU the
    // engine's "0" when none names it; the older per-card flags their settings where a card has none of its own (its
    // own wins, as in the engine).  Beside a "gpu" of numbers (the cards the engine sees) the flags stay, and where a
    // setting would go to an auto card (it takes none as the first, an auto tier's stay the per-tier lists').
    if (gpu_list(cfg).empty()) {
        auto list = [&](const char* f) {
            std::vector<std::string> v;
            if (const auto s = value(f))
                for (const std::string& x : split(*s, ",")) v.push_back(std::string(strip(x)));
            return v;
        };
        auto pick = [](const std::vector<std::string>& v, size_t t) {
            return v.empty() ? std::string() : v[std::min(t, v.size() - 1)];
        };
        const auto gib = list("--second-gpu-gib"), reserve = list("--second-gpu-reserve-mib"),
                   prefetch = list("--second-gpu-prefetch-mb"), clocks = list("--second-gpu-clocks"),
                   sleep = list("--second-gpu-sleep-us");
        const auto pin = value("--second-gpu-pin-gib");
        const auto cache = value("--expert-cache"), keep = value("--vram-reserve-mib"), only = value("--vram-pin-gib");
        const bool per_tier =
            !gib.empty() || !reserve.empty() || !prefetch.empty() || !clocks.empty() || !sleep.empty() || pin;
        std::optional<std::vector<json>> cards = card_objects(cfg);
        const bool given = cards.has_value();
        bool named = given;   // a card named: "gpu"'s, --main-gpu's or a tier
        if (!given) {
            cards.emplace();
            const auto main = value("--main-gpu");
            named = main.has_value();
            cards->push_back(json{{"id", main.value_or("0")}});
            if (const auto t = value("--second-gpu") ? value("--second-gpu") : value("--tier-gpus"))
                for (const std::string& x : split(*t, ",")) {
                    const std::string s(strip(x));
                    if (s.empty() || s[0] == '-') continue;
                    cards->push_back(json{{"id", s}});
                    named = true;
                }
        }
        auto is_auto = [](const json& c) { return lower(card_value(c["id"])) == "auto"; };
        const bool auto_main = is_auto(cards->front());
        const bool auto_tier = auto_main || std::any_of(cards->begin() + 1, cards->end(), is_auto);
        if (!((cache || keep || only) && auto_main) && !(per_tier && auto_tier)) {
            bool changed = false;
            auto set = [&](json& c, const char* k, const std::string& v) {
                if (c.contains(k)) return;
                c[k] = v;
                changed = true;
            };
            json& m = cards->front();
            if (cache && *cache != program::option_default("--expert-cache")) set(m, "cache", *cache);
            if (keep && *keep != program::option_default("--vram-reserve-mib"))
                set(m, "reserve", with_unit(*keep, "M"));
            if (only && std::atof(only->c_str()) > 0) set(m, "vram-only", with_unit(*only, "G"));
            for (size_t t = 0; t + 1 < cards->size(); ++t) {
                json& c = (*cards)[t + 1];
                if (std::atof(pick(gib, t).c_str()) > 0) set(c, "cache", with_unit(pick(gib, t), "G"));
                if (!reserve.empty()) set(c, "reserve", with_unit(pick(reserve, t), "M"));
                if (!prefetch.empty()) set(c, "prefetch", with_unit(pick(prefetch, t), "M"));
                if (const std::string k = pick(clocks, t); !k.empty() && k != "0") set(c, "clocks", k);
                if (std::atof(pick(sleep, t).c_str()) > 0) set(c, "sleep", with_unit(pick(sleep, t), "us"));
                if (t == 0 && pin && std::atof(pin->c_str()) > 0) set(c, "vram-only", with_unit(*pin, "G"));
            }
            // "gpu" as it was unless a card took a setting; from the flags, unless they leave the engine's default
            if (changed || (!given && named)) cfg["gpu"] = cards_json(*cards);
            // the rest: at their default, a card's own in their place, per-tier lists without a tier, or (beside
            // "gpu"'s cards) the names, which the engine reads no more
            for (const char* f :
                 {"--main-gpu", "--second-gpu", "--tier-gpus", "--expert-cache", "--vram-reserve-mib", "--vram-pin-gib",
                  "--second-gpu-gib", "--second-gpu-reserve-mib", "--second-gpu-prefetch-mb", "--second-gpu-clocks",
                  "--second-gpu-sleep-us", "--second-gpu-pin-gib"})
                erase(f);
        }
    }
    rename_older(a);
    // Qwen3.8-Flash-Next's options at the engine's default (the qwen35 path's defaults are its own)
    for (size_t i = 0; flash && i < a.size();) {
        size_t j = i + 1;
        while (j < a.size() && !is_flag(a[j])) ++j;
        const std::string def = is_flag(a[i]) ? program::option_default(a[i].c_str()) : "";
        bool same = false;
        if (!def.empty() && j == i + 1) {
            same = def == "on";   // a switch the engine has on anyway
        } else if (!def.empty() && j == i + 2) {
            const std::string& v = a[i + 1];
            char* e1 = nullptr;
            char* e2 = nullptr;
            const double x = std::strtod(v.c_str(), &e1), y = std::strtod(def.c_str(), &e2);
            same = v == def || (a[i] == "--prefill" && v == "auto") ||
                   (e1 != v.c_str() && *e1 == '\0' && e2 != def.c_str() && *e2 == '\0' && x == y);
        }
        if (same) a.erase(a.begin() + (std::ptrdiff_t) i, a.begin() + (std::ptrdiff_t) j);
        else i = j;
    }
    // the model as "model", the pictures as their section says
    if (const auto v = value("--native"); v && (jstr(cfg, "model").empty() || jstr(cfg, "model") == *v)) {
        cfg["model"] = *v;
        erase("--native");
    }
    if (jget(cfg, "vision").is_object()) {
        erase("--vision");
        if (!jstr(cfg, "model").empty() && jstr(cfg["vision"], "model") == jstr(cfg, "model"))
            cfg["vision"].erase("model");
    }
    cfg.erase("lib_dirs");   // taken and not read: the engine runs in the server's process
    json list = json::array();
    for (const std::string& w : a) list.push_back(w);
    cfg["args"] = args_as_object(list).value_or(list);   // an empty one stays: a config without "args" is a preset's
    // the model, its cards and its options first
    json out = json::object();
    for (const char* k : {"model", "gpu", "args"})
        if (cfg.contains(k)) out[k] = cfg[k];
    for (auto it = cfg.begin(); it != cfg.end(); ++it)
        if (!out.contains(it.key())) out[it.key()] = it.value();
    return out;
}

}   // namespace lamina
