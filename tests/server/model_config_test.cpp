// The pieces of -m's config that need no model and no GPU (src/server/model_config.hpp): the preset by the
// header's architecture and quantizer, the main GPU and the image encoder's, a GPU's name in a config, the cards a
// config's --main-gpu and --second-gpu name (none for a --main-gpu the engine would not find), the command
// line's engine options in place of the config's, image projectors by their file name and told apart by their width,
// a config written over an earlier one, an earlier config's GPU flags as cards, and the Settings view's reserve on
// the main card.  The projectors are small GGUF headers written here.  (CPU only.)
#include "config.hpp"
#include "family.hpp"
#include "log.hpp"
#include "model_config.hpp"
#include "process.hpp"
#include "runconfig.hpp"
#include "service.hpp"
#include "vision.hpp"

#include "../core/gguf_fixture.hpp"
#include "check.hpp"
#include "lamina/inkling2/geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using lamina::json;
namespace fs = std::filesystem;

namespace {

/// a GGUF v3 header without tensors: string, bool, uint32, float and float-array keys
struct Header {
    std::vector<std::pair<std::string, std::string>> strs;
    std::vector<std::pair<std::string, bool>> bools;
    std::vector<std::pair<std::string, uint32_t>> u32s;
    std::vector<std::pair<std::string, float>> f32s;
    std::vector<std::pair<std::string, std::vector<float>>> f32_arrays;
    void write(const fs::path& path, size_t pad_to = 0) const {
        std::string b = "GGUF";
        auto u32 = [&](uint32_t v) { b.append((const char*) &v, 4); };
        auto u64 = [&](uint64_t v) { b.append((const char*) &v, 8); };
        auto f32 = [&](float v) { b.append((const char*) &v, 4); };
        auto str = [&](const std::string& s) {
            u64(s.size());
            b += s;
        };
        u32(3);
        u64(0);
        u64(strs.size() + bools.size() + u32s.size() + f32s.size() + f32_arrays.size());
        for (const auto& [k, v] : f32s) {
            str(k);
            u32(6);
            f32(v);
        }
        for (const auto& [k, v] : f32_arrays) {
            str(k);
            u32(9);
            u32(6);
            u64(v.size());
            for (const float x : v) f32(x);
        }
        for (const auto& [k, v] : strs) {
            str(k);
            u32(8);
            str(v);
        }
        for (const auto& [k, v] : bools) {
            str(k);
            u32(7);
            b += (char) (v ? 1 : 0);
        }
        for (const auto& [k, v] : u32s) {
            str(k);
            u32(4);
            u32(v);
        }
        while (b.size() % 32 != 0 || b.size() < pad_to) b += '\0';
        std::ofstream(path, std::ios::binary) << b;
    }
};

/// a projector's header as the image encoder reads one (vision::Projector's open: its tower's keys), made for a model
/// `dim` wide
void projector(const fs::path& path, uint32_t dim, size_t size = 0, const char* type = "qwen3vl_merger") {
    Header h;
    h.strs = {{"general.architecture", "clip"}, {"clip.projector_type", type}};
    h.bools = {{"clip.has_vision_encoder", true}, {"clip.use_gelu", true}};
    h.u32s = {{"clip.vision.projection_dim", dim},      {"clip.vision.embedding_length", 1152},
              {"clip.vision.attention.head_count", 16}, {"clip.vision.block_count", 2},
              {"clip.vision.patch_size", 16},           {"clip.vision.spatial_merge_size", 2}};
    h.f32s = {{"clip.vision.attention.layer_norm_epsilon", 1e-6f}};
    h.f32_arrays = {{"clip.vision.image_mean", {0.5f, 0.5f, 0.5f}}, {"clip.vision.image_std", {0.5f, 0.5f, 0.5f}}};
    h.write(path, size);
}

lamina::GpuInfo gpu(int index, const char* name, const char* uuid, int64_t mib, int cc, bool display) {
    lamina::GpuInfo g{index, name, "", uuid};
    g.memory_mib = mib;
    g.cc = cc;
    g.display = display;
    return g;
}

std::vector<std::string> args(const json& cfg) {
    std::vector<std::string> out;
    for (const auto& a : cfg["args"]) out.push_back(a.get<std::string>());
    return out;
}

/// lamina check's lines for a model's facts (report_model) on `gpus`, the RAM free `ram_free`; `stops`: why it would
/// not start
std::string report_lines(const json& cfg, const std::vector<lamina::GpuInfo>& gpus, const lamina::ModelFacts& m,
                         uint64_t ram_free, std::vector<std::string>* stops = nullptr) {
    std::string out;
    std::vector<std::string> st;
    {
        const lamina::SayRedirect lines([&](std::string_view text, bool) {
            out += text;
            out += "\n";
        });
        lamina::report_model(cfg, gpus, m, st, ram_free);
    }
    if (stops != nullptr) *stops = st;
    return out;
}

}   // namespace

int main() {
    {   // a config's relative paths: from the config file's folder, or from its cwd (a relative one from that folder)
        const fs::path origin = fs::temp_directory_path() / "lamina-config-origin";
        lamina::set_config_origin(origin);
        auto at = [](const fs::path& p) { return lamina::u8_str(p.lexically_normal()); };
        const lamina::json none = lamina::json::object();
        CHECK(lamina::config_path(none, "models/m.gguf") == at(origin / "models/m.gguf"));
        CHECK(lamina::config_path(none, "../data/t.jinja") == at(origin.parent_path() / "data/t.jinja"));
        CHECK(lamina::config_path({{"cwd", "../src"}}, "data/t.jinja") ==
              at(origin.parent_path() / "src/data/t.jinja"));
        CHECK(lamina::config_path({{"cwd", "."}}, "x.bin") == at(origin / "x.bin"));
        const fs::path elsewhere = fs::temp_directory_path() / "lamina-config-elsewhere";
        CHECK(lamina::config_path({{"cwd", lamina::u8_str(elsewhere)}}, "x.bin") == at(elsewhere / "x.bin"));
        const std::string absolute = lamina::u8_str(elsewhere / "y.bin");
        CHECK(lamina::config_path({{"cwd", "../src"}}, absolute) == absolute);   // an absolute path as it is
        CHECK(lamina::config_path(none, "").empty());
        CHECK(lamina::config_base({{"cwd", "../src"}}) == (origin.parent_path() / "src").lexically_normal());
        lamina::set_config_origin({});   // (the presets below: the folder the test runs in)
    }
    // the presets: by architecture, and for Flash-Next by quantizer
    CHECK(lamina::preset_name("qwen4exp", "ISTA DASLab") == "iq3_s");
    CHECK(lamina::preset_name("qwen4exp", "Unsloth") == "ud-q4_k_xl");
    CHECK(lamina::preset_name("qwen4exp", "Agention") == "ud-q4_k_xl");
    CHECK(lamina::preset_name("qwen4exp", "") == "ud-q4_k_xl");
    CHECK(lamina::preset_name("qwen4", "Unsloth") == "qwen4-35b-a3b-ud-q4_k_xl");
    CHECK(lamina::preset_name("qwen4", "ISTA DASLab") == "qwen4-35b-a3b-ud-q4_k_xl");
    CHECK(lamina::preset_name("qwen35moe", "Unsloth") == "qwen36-ud-q4_k_xl");
    CHECK(lamina::preset_name("qwen35", "") == "qwen38-27b-ud-q6_k_m");
    CHECK(lamina::preset_name("hy_v4_flash", "") == "hy4-flash-q4_k_m");
    CHECK(lamina::preset_name("inkling2", "Unsloth") == "inkling2-mini-ud-iq4_xs");
    CHECK(lamina::preset_name("inkling2_loop", "") == "inkling2-mini-ud-iq4_xs");
    CHECK(lamina::preset_name("llama", "").empty());
    {   // nvidia-smi's lines: a discrete card's, a GPU of unified memory's (GB10: its memory not said), another line
        const auto d = lamina::gpu_from_smi(
            "1, NVIDIA GeForce RTX 3090, 00000000:02:00.0, GPU-11111111-2222-3333-4444-555555555555, 24576, 8.6, "
            "Disabled, 580.88");
        CHECK(d && d->index == 1 && d->memory_mib == 24576 && d->cc == 86 && !d->display && d->driver == "580.88");
        const auto u = lamina::gpu_from_smi(
            "0, NVIDIA GB10, 0000000F:01:00.0, GPU-00000000-0000-0000-0000-000000000000, [N/A], 12.1, Enabled, 580.95.05");
        CHECK(u && u->memory_mib == -1 && u->cc == 121 && u->display);
        const auto n =
            lamina::gpu_from_smi("0, NVIDIA Thor, 00000000:01:00.0, GPU-0, [Not Supported], [N/A], Disabled, 580");
        CHECK(n && n->memory_mib == -1 && n->cc == 0);
        CHECK(!lamina::gpu_from_smi("No devices were found"));
        CHECK(!lamina::gpu_from_smi("index, name"));
    }
    {   // engine args read as the engine reads them (EngineArgs)
        const lamina::EngineArgs ea({"--native", "a.gguf", "--no-mtp", "--kv", "q8_0", "--slots", "2", "--gpu", "0",
                                     "--gpu", "1:layers=6-17", "--native", "b.gguf", "--batch-mtp", "--x",
                                     "--max-context", "--weird"});
        CHECK(ea.value("--native") == "b.gguf" && ea.value_of({"--batch", "--slots"}) == "2");
        CHECK(ea.has("--no-mtp") && ea.value("--no-mtp") == "");
        CHECK(ea.value("--kv") == "q8_0" && ea.value("--slots") == "2");   // (--slots: no option the table lists)
        CHECK((ea.values("--gpu") == std::vector<std::string>{"0", "1:layers=6-17"}));
        CHECK(ea.has("--batch-mtp") && ea.has("--x"));   // a switch the table lists; an option it does not, alone
        CHECK(ea.value("--max-context") == "--weird");   // the next word, as the engine's parser takes it
        CHECK(!ea.has("--drafter") && !ea.has("a.gguf"));
    }
    // qwen4exp's two models by their width: Flash-Next's 2560, Qwen4-35B-A3B's 2048 (another width: Flash-Next's)
    CHECK(lamina::family_key("qwen4exp", 2048) == "qwen4");
    CHECK(lamina::family_key("qwen4exp", 2560) == "qwen4exp" && lamina::family_key("qwen4exp", 0) == "qwen4exp");
    CHECK(lamina::family_key("qwen35moe", 2048) == "qwen35moe" && lamina::family_key("llama", 2048) == "llama");
    // Gemma 4's sizes by their width, each its own name, one preset, the files' sampling and drafter
    CHECK(lamina::family_key("gemma4", 1536) == "gemma4-e2b" && lamina::family_key("gemma4", 2560) == "gemma4-e4b" &&
          lamina::family_key("gemma4", 3840) == "gemma4-12b" &&
          lamina::family_key("gemma4", 2816) == "gemma4-26b-a4b" &&
          lamina::family_key("gemma4", 5376) == "gemma4-31b" && lamina::family_key("gemma4", 1024) == "gemma4");
    CHECK(lamina::default_model_name(json::object(), "gemma4-26b-a4b") == "gemma-4-26b-a4b" &&
          lamina::default_model_name(json::object(), "gemma4-31b") == "gemma-4-31b" &&
          lamina::default_model_name(json::object(), "gemma4-e2b") == "gemma-4-e2b" &&
          lamina::default_model_name(json::object(), "gemma4") == "gemma-4");
    for (const char* key : {"gemma4-e2b", "gemma4-e4b", "gemma4-12b", "gemma4-26b-a4b", "gemma4-31b", "gemma4"}) {
        CHECK(lamina::preset_name(key, "unsloth") == "gemma4-qat");
        CHECK(lamina::model_card_sampling(key, false).dump() == R"({"temperature":1.0,"top_p":0.95,"top_k":64})");
        CHECK(lamina::family_facts(key).drafts == lamina::DraftSource::kAssistant);
    }
    // each family's served name and model card sampling (family.cpp)
    CHECK(lamina::default_model_name(json::object(), "qwen4exp") == "qwen3.8-flash-next");
    CHECK(lamina::default_model_name(json::object(), "qwen4") == "qwen4-35b-a3b");
    CHECK(lamina::default_model_name(json::object(), "qwen35moe") == "qwen3.6-35b-a3b");
    CHECK(lamina::default_model_name(json::object(), "qwen35") == "qwen3.8-27b");
    CHECK(lamina::default_model_name(json::object(), "hy_v4_flash") == "hy4-flash");
    CHECK(lamina::default_model_name(json::object(), "inkling2") == "inkling-2-mini");
    CHECK(lamina::default_model_name(json::object(), "llama") == "qwen3.8-flash-next");
    CHECK(lamina::default_model_name(json{{"model_name", "m"}}, "qwen35") == "m");
    const std::string flash_think = R"({"temperature":1.0,"top_p":0.95,"top_k":20})",
                      qwen_plain = R"({"temperature":0.7,"top_p":0.8,"top_k":20,"presence_penalty":1.5})",
                      inkling_card = R"({"temperature":1.0,"top_p":1.0,"top_k":64})";
    CHECK(lamina::model_card_sampling("qwen4exp", true).dump() == flash_think);
    CHECK(lamina::model_card_sampling("qwen4exp", false).dump() == qwen_plain);
    CHECK(lamina::model_card_sampling("qwen4", true).dump() == flash_think);   // the file's general.sampling
    CHECK(lamina::model_card_sampling("qwen4", false).dump() == flash_think);
    CHECK(lamina::family_facts("qwen4").drafts == lamina::DraftSource::kMtpBlock &&
          lamina::family_facts("qwen4").expert_tiers && lamina::family_facts("qwen4exp").expert_tiers);
    CHECK(lamina::model_card_sampling("qwen35", true).dump() == flash_think);
    CHECK(lamina::model_card_sampling("qwen35", false).dump() == qwen_plain);
    CHECK(lamina::model_card_sampling("qwen35moe", true).dump() ==
          R"({"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":1.5})");
    CHECK(lamina::model_card_sampling("qwen35moe", false).dump() == qwen_plain);
    CHECK(lamina::model_card_sampling("inkling2_loop", true).dump() == inkling_card);
    CHECK(lamina::model_card_sampling("inkling2_loop", false).dump() == inkling_card);
    CHECK(lamina::model_card_sampling("hy_v4_flash", true).dump() == "{}");
    CHECK(lamina::model_card_sampling("llama", false).dump() == "{}");
    CHECK(lamina::preset_name("llama", "Unsloth").empty());
    for (const char* name : {"iq3_s", "ud-q4_k_xl", "qwen4-35b-a3b-ud-q4_k_xl", "qwen36-ud-q4_k_xl",
                             "qwen38-27b-ud-q6_k_m", "hy4-flash-q4_k_m", "inkling2-mini-ud-iq4_xs", "gemma4-qat"}) {
        const json p = lamina::preset(name);                                         // built in from examples/
        CHECK(!lamina::model_file(p).empty() && lamina::gpu_cards(p).has_value());   // "model", the "gpu" cards
        const std::vector<std::string> a = lamina::engine_args(p);
        CHECK(std::find(a.begin(), a.end(), "--native") != a.end() &&
              std::find(a.begin(), a.end(), "--gpu") != a.end());
        CHECK(p["port"].is_number_integer());
        // its pictures: on a GPU, in VRAM borrowed from the engine (Gemma 4's lends none: its own), on the card the
        // PC's choice gives it (none named), the CPU path's threads the encoder's default (none named)
        const json v = p.value("vision", json::object());
        const bool lends = std::string(name) != "gemma4-qat";
        CHECK(v.value("gpu", json()) == true && v.contains("lend") == lends &&
              (!lends || v.value("lend", json()) == true) && !v.contains("cuda_device") && !v.contains("threads"));
    }

    // the main GPU: no display first, then the most VRAM, then the lower number; compute capability 8.0 or newer
    const std::vector<lamina::GpuInfo> pc = {gpu(0, "NVIDIA GeForce RTX 5070 Ti", "GPU-aaa", 16303, 120, true),
                                             gpu(1, "NVIDIA GeForce RTX 3090", "GPU-bbb", 24576, 86, false),
                                             gpu(2, "NVIDIA GeForce RTX 3090", "GPU-ccc", 24576, 86, false)};
    CHECK(lamina::pick_main_gpu(pc, {}) == 1);
    CHECK(lamina::pick_main_gpu(pc, {0, 2}) == 2);
    CHECK(lamina::pick_main_gpu(pc, {0}) == 0);   // only the display's card is left: it runs the model
    CHECK(lamina::pick_main_gpu({}, {}) == -1);
    const std::vector<lamina::GpuInfo> old = {gpu(0, "Tesla V100", "GPU-v", 32768, 70, false),
                                              gpu(1, "NVIDIA GeForce RTX 4080", "GPU-x", 16376, 89, true)};
    CHECK(lamina::pick_main_gpu(old, {}) == 1);
    CHECK(lamina::pick_main_gpu({gpu(0, "Tesla V100", "GPU-v", 32768, 70, false)}, {}) == -1);
    CHECK(lamina::gpu_spec(pc[0], pc) == "NVIDIA GeForce RTX 5070 Ti");
    CHECK(lamina::gpu_spec(pc[1], pc) == "GPU-bbb");   // two cards answer to that name

    // the image encoder's GPU: besides the main one, no display first, then the least VRAM, then the higher number
    CHECK(lamina::pick_vision_gpu(pc, 1) == 2);   // this development PC's: the other 3090, not the display's 5070 Ti
    CHECK(lamina::pick_vision_gpu(pc, 2) == 1);
    const std::vector<lamina::GpuInfo> three = {gpu(0, "NVIDIA GeForce RTX 3090", "GPU-a", 24576, 86, false),
                                                gpu(1, "NVIDIA GeForce RTX 4060 Ti", "GPU-b", 16380, 89, false),
                                                gpu(2, "NVIDIA GeForce RTX 4060 Ti", "GPU-c", 16380, 89, false)};
    CHECK(lamina::pick_vision_gpu(three, 0) == 2);            // the least VRAM; of two alike the higher number
    CHECK(lamina::pick_vision_gpu({pc[0], pc[1]}, 1) == 0);   // only a display's card is left besides the main one
    CHECK(lamina::pick_vision_gpu({pc[1]}, 1) == 1);          // one card: the main one
    CHECK(lamina::pick_vision_gpu(old, 1) == 1);              // the V100 is too old: the main card
    CHECK(lamina::pick_vision_gpu(pc, -1) == 2);              // the main card unknown: the least VRAM without a display
    CHECK(lamina::pick_vision_gpu({}, -1) == -1);

    // the cards the engine works on, as it reads --main-gpu: one it cannot find gives none and why, not a guess
    auto on = [&](std::vector<std::string> a, const std::vector<lamina::GpuInfo>& gpus, std::string* why = nullptr) {
        a.insert(a.begin(), {"--native", "m.gguf"});
        return lamina::engine_gpus(json{{"args", a}}, gpus, why);
    };
    std::string why;
    CHECK((on({"--main-gpu", "GPU-bbb", "--second-gpu", "auto"}, pc) == std::vector<int>{1, 0, 2}));
    CHECK((on({"--main-gpu", "RTX 5070", "--second-gpu", "GPU-ccc"}, pc) == std::vector<int>{0, 2}));
    CHECK((on({"--second-gpu", "auto"}, pc) == std::vector<int>{0, 1, 2}));   // the engine's default, GPU 0
    CHECK((on({"--main-gpu", "2", "--second-gpu", "GPU-dead"}, pc, &why) == std::vector<int>{2}) && why.empty());
    CHECK(on({"--main-gpu", "RTX 3090", "--second-gpu", "auto"}, pc, &why).empty());
    CHECK(why == "--main-gpu RTX 3090: several GPUs match RTX 3090 (name one by its UUID): 1 NVIDIA GeForce RTX 3090 "
                 "GPU-bbb; 2 NVIDIA GeForce RTX 3090 GPU-ccc");
    CHECK(on({"--main-gpu", "GPU-dead"}, pc, &why).empty() && why == "--main-gpu GPU-dead: no GPU is GPU-dead");
    CHECK(on({"--main-gpu", "5"}, pc, &why).empty() &&
          why == "--main-gpu 5: no GPU 5 (nvidia-smi lists 3) or GPU named so");
    CHECK((on({"--main-gpu", "1"}, {}) == std::vector<int>{1}));   // nvidia-smi lists nothing: the number as given
    // a number past int's range: no card, said as of any other (it threw std::out_of_range from stoi)
    auto overlong = [&](const std::vector<lamina::GpuInfo>& gpus) {
        try {
            return on({"--main-gpu", "99999999999"}, gpus, &why);
        } catch (const std::exception& e) {
            why = std::string("threw: ") + e.what();
            return std::vector<int>{-2};
        }
    };
    CHECK(overlong(pc).empty() &&
          why == "--main-gpu 99999999999: no GPU 99999999999 (nvidia-smi lists 3) or GPU named so");
    CHECK(overlong({}).empty() && why == "--main-gpu 99999999999: nvidia-smi lists no GPU");
    CHECK((lamina::engine_gpus(json{{"gpu", "0,2"}, {"args", {"--main-gpu", "GPU-dead"}}}, pc) ==
           std::vector<int>{0, 2}));

    // the command line's engine options in place of the config's, with their values and the other form's
    json cfg = {{"args",
                 {"--native", "m.gguf", "--kv", "int8", "--kv-grow", "--second-gpu", "-1",
                  "--control-vector-layer-range", "4", "44", "--hc-q8"}}};
    lamina::apply_engine_options(cfg, {{"--kv", "q4_0"},
                                       {"--no-kv-grow"},
                                       {"--control-vector-layer-range", "1", "2"},
                                       {"--second-gpu", "auto"},
                                       {"--max-context", "65536"}});
    CHECK((args(cfg) == std::vector<std::string>{"--native", "m.gguf", "--hc-q8", "--kv", "q4_0", "--no-kv-grow",
                                                 "--control-vector-layer-range", "1", "2", "--second-gpu", "auto",
                                                 "--max-context", "65536"}));
    json flip = {{"args", {"--no-kv-grow", "--spec", "4"}}};
    lamina::apply_engine_options(flip, {{"--kv-grow"}});
    CHECK((args(flip) == std::vector<std::string>{"--spec", "4", "--kv-grow"}));
    // a drafter under any of its names (--drafter; --mtp, --dspark, --dfly) in place of the args' own under any;
    // --mtp N, the qwen35 path's earlier draft count, is no drafter
    json dr = {{"args", {"--mtp", "a.gguf", "--spec", "4", "--dfly", "b", "--mtp", "7", "--dspark", "c"}}};
    lamina::apply_engine_options(dr, {{"--drafter", "d.gguf"}});
    CHECK((args(dr) == std::vector<std::string>{"--spec", "4", "--mtp", "7", "--drafter", "d.gguf"}));
    json dr_back = {{"args", {"--drafter", "d.gguf", "--spec", "4", "--no-mtp"}}};
    lamina::apply_engine_options(dr_back, {{"--mtp", "a.gguf"}});
    CHECK((args(dr_back) == std::vector<std::string>{"--spec", "4", "--no-mtp", "--mtp", "a.gguf"}));
    json dr_block = {{"args", {"--dfly", "b", "--no-mtp"}}};   // (Hy4-flash's --no-mtp: no form of a drafter's flag)
    lamina::apply_engine_options(dr_block, {{"--no-mtp"}});
    CHECK((args(dr_block) == std::vector<std::string>{"--dfly", "b", "--no-mtp"}));

    // a projector's file name beside a model: "mmproj" anywhere in it and the .gguf extension, either in any case
    for (const char* name : {"mmproj-F16.gguf", "MMPROJ-other.gguf", "mmproj.gguf", "gemma-4-12b-it-mmproj-bf16.gguf",
                             "Model.MMProj.GGUF"})
        CHECK(lamina::projector_name(name));
    for (const char* name : {"vision.gguf", "mmproj-F16.bin", "mmproj-F16.gguf.part", "mm-proj.gguf", "mmproj", ".gguf",
                             "mmproj-F16.gguf_file", ""})
        CHECK(!lamina::projector_name(name));

    // projectors: for the model's width only, the smallest first; not one: another architecture, not a GGUF
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path() / ("lamina-model-config-test-" + std::to_string(std::rand()));
    fs::create_directories(dir);
    lamina::ModelFacts m;
    m.path = lamina::u8_str(dir / "model.gguf");
    m.n_embd = 2560;
    Header model;
    model.strs = {{"general.architecture", "qwen4exp"}};
    model.write(dir / "model.gguf");
    projector(dir / "mmproj-BF16.gguf", 2560, 4096);
    projector(dir / "mmproj-Q8_0.gguf", 2560, 2048);
    projector(dir / "MMPROJ-other.gguf", 2048);
    projector(dir / "vision.gguf", 2560);                                 // not named as a projector: not looked at
    projector(dir / "mmproj-other-type.gguf", 2560, 1024, "llava_mlp");   // a type the encoder does not read
    std::ofstream(dir / "mmproj-broken.gguf") << "not a GGUF";
    {   // a tower the image encoder does not read, by its own header
        // check (vision::Projector's open), where it is built
        projector(dir / "mmproj-no-gelu.gguf", 2560, 512);
        Header h;
        h.strs = {{"general.architecture", "clip"}, {"clip.projector_type", "qwen3vl_merger"}};
        h.bools = {{"clip.has_vision_encoder", true}, {"clip.use_gelu", false}};
        h.u32s = {{"clip.vision.projection_dim", 2560},
                  {"clip.vision.embedding_length", 1152},
                  {"clip.vision.attention.head_count", 16},
                  {"clip.vision.block_count", 2},
                  {"clip.vision.patch_size", 16}};
        h.f32s = {{"clip.vision.attention.layer_norm_epsilon", 1e-6f}};
        h.f32_arrays = {{"clip.vision.image_mean", {0.5f, 0.5f, 0.5f}}, {"clip.vision.image_std", {0.5f, 0.5f, 0.5f}}};
        h.write(dir / "mmproj-no-gelu.gguf", 512);
        const std::string refused = lamina::projector_problem(lamina::u8_str(dir / "mmproj-no-gelu.gguf"), m);
        CHECK(lamina::vision_built() ? refused.find("GELU") != std::string::npos : refused.empty());
        int64_t width = 0;
        CHECK(lamina::projector_check(lamina::u8_str(dir / "MMPROJ-other.gguf"), &width).empty() && width == 2048);
    }
    CHECK(lamina::projector_problem(lamina::u8_str(dir / "mmproj-Q8_0.gguf"), m).empty());
    CHECK(!lamina::projector_problem(lamina::u8_str(dir / "MMPROJ-other.gguf"), m).empty());
    {   // the type named, and the encoder's types listed
        const std::string other = lamina::projector_problem(lamina::u8_str(dir / "mmproj-other-type.gguf"), m);
        CHECK(other.find("llava_mlp") != std::string::npos);
        CHECK(other.find("qwen3vl_merger, hy_v4_flash, inkling2v, gemma4v and gemma4uv") != std::string::npos);
    }
    CHECK(!lamina::projector_problem(lamina::u8_str(dir / "model.gguf"), m).empty());
    CHECK(!lamina::projector_problem(lamina::u8_str(dir / "mmproj-broken.gguf"), m).empty());
    const std::vector<std::string> found = lamina::projectors_beside(m);
    CHECK(found.size() == 2);
    CHECK(found.size() == 2 && fs::path(lamina::u8_path(found[0])).filename() == "mmproj-Q8_0.gguf");
    CHECK(found.size() == 2 && fs::path(lamina::u8_path(found[1])).filename() == "mmproj-BF16.gguf");

    // a config written, then written again over it: the earlier file's own keys stay, the earlier file as .bak
    const std::string path = lamina::u8_str(dir / "lamina-test.json");
    CHECK(lamina::write_config(path, {{"args", {"--native", "a.gguf"}}, {"port", 8081}}).empty());
    json first;
    {
        std::ifstream f(lamina::u8_path(path), std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), {});
        CHECK(lamina::py_loads(text, first) && first["port"] == 8081);
        CHECK(text.find('\r') == std::string::npos && !text.empty() && text.back() == '\n');
    }
    first["api_key"] = "secret";
    first["port"] = 9000;
    std::ofstream(lamina::u8_path(path), std::ios::binary) << lamina::py_dumps(first, true, false, 2) << "\n";
    const std::vector<std::string> kept =
        lamina::write_config(path, {{"args", {"--native", "b.gguf"}}, {"port", 8082}});
    CHECK((kept == std::vector<std::string>{"api_key"}));
    json second;
    {
        std::ifstream f(lamina::u8_path(path), std::ios::binary);
        CHECK(lamina::py_loads(std::string((std::istreambuf_iterator<char>(f)), {}), second));
    }
    CHECK(second["port"] == 8082 && second["api_key"] == "secret" && second["args"][1] == "b.gguf");
    CHECK(fs::is_regular_file(dir / "lamina-test.json.bak"));
    // a key the preset has, left out this time (pictures off), is not taken back from the earlier file
    second["vision"] = {{"mmproj", "p.gguf"}};
    std::ofstream(lamina::u8_path(path), std::ios::binary) << lamina::py_dumps(second, true, false, 2) << "\n";
    CHECK((lamina::write_config(path, {{"args", {"--native", "c.gguf"}}}, {"args", "port", "vision"}) ==
           std::vector<std::string>{"api_key"}));
    json third;
    {
        std::ifstream f(lamina::u8_path(path), std::ios::binary);
        CHECK(lamina::py_loads(std::string((std::istreambuf_iterator<char>(f)), {}), third));
    }
    CHECK(!third.contains("vision") && !third.contains("port") && third["api_key"] == "secret");

    // "args" as an object of flags: the engine's words in its order, and back (a list it cannot say stays a list)
    {
        const json obj = {{"kv", "k8v4"},
                          {"prompt-split", 26},
                          {"arena-place", true},
                          {"hc-q8", false},
                          {"control-vector-layer-range", {4, 44}},
                          {"spec-min-p", 0.5},
                          {"mtp", nullptr}};
        const json words = {
            "--kv", "k8v4", "--prompt-split", "26", "--arena-place", "--no-hc-q8", "--control-vector-layer-range",
            "4",    "44",   "--spec-min-p",   "0.5"};
        CHECK(lamina::args_as_list(obj) == words);
        json back = obj;
        back.erase("mtp");
        CHECK(lamina::args_as_object(words) == back);
        CHECK(!lamina::args_as_object(json{"--kv", "int8", "--kv", "k8v4"}) &&
              !lamina::args_as_object(json{"x", "--kv"}));
        json c = {{"args", obj}};
        lamina::args_to_list(c);
        CHECK(c["args"] == words);
    }
    // "gpu": cards (names, objects of "id" and settings) or the earlier numbers; engine_args puts a --gpu each in place
    // of the args' own GPU names
    {
        const json carded = {{"gpu",
                              {"GPU-75af3083",
                               "RTX 5070 Ti",
                               {{"id", "GPU-f26e9ba6"}, {"clocks", "1395-2100/9751"}, {"sleep", "55us"}}}},
                             {"args", {"--native", "m.gguf", "--main-gpu", "0", "--kv", "int8"}}};
        CHECK((lamina::gpu_cards(carded) == std::vector<std::string>{"GPU-75af3083", "RTX 5070 Ti",
                                                                     "GPU-f26e9ba6,clocks=1395-2100/9751,sleep=55us"}));
        CHECK(lamina::gpu_list(carded).empty() && (lamina::gpu_list({{"gpu", "0,2"}}) == std::vector<int>{0, 2}) &&
              !lamina::gpu_cards({{"gpu", {0, 2}}}));
        CHECK((lamina::engine_args(carded) ==
               std::vector<std::string>{"--native", "m.gguf", "--kv", "int8", "--gpu", "GPU-75af3083", "--gpu",
                                        "RTX 5070 Ti", "--gpu", "GPU-f26e9ba6,clocks=1395-2100/9751,sleep=55us"}));
        bool refused = false;
        try {
            (void) lamina::gpu_cards({{"gpu", {{{"id", "RTX 3090"}, {"reserve", 2048}}}}});   // a size without its unit
        } catch (const lamina::ConfigError&) {
            refused = true;
        }
        CHECK(refused);
    }
    // the form write-config writes: the older GPU flags as cards, the other older names renamed, the options at the
    // engine's default left out, --native as "model", "args" an object
    {
        const json earlier = {{"args",
                               {"--native",
                                "m.gguf",
                                "--expert-cache",
                                "auto",
                                "--prefill",
                                "16384",
                                "--spec",
                                "4",
                                "--spec-min-p",
                                "0.5",
                                "--adapt-every",
                                "1",
                                "--max-context",
                                "262144",
                                "--kv",
                                "k8v4",
                                "--kv-grow",
                                "--hc-q8",
                                "--arena-place",
                                "--pcie-mode",
                                "kernel",
                                "--pcie-frac",
                                "0",
                                "--second-gpu",
                                "RTX 5070 Ti,GPU-f26e9ba6",
                                "--second-gpu-clocks",
                                "0,1395-2100/9751",
                                "--second-gpu-clocks-hold",
                                "1",
                                "--second-gpu-clocks-lead",
                                "1.0",
                                "--second-gpu-sleep-us",
                                "0,55",
                                "--main-gpu",
                                "GPU-75af3083",
                                "--prompt-split",
                                "26"}},
                              {"port", 8081},
                              {"lib_dirs", json::array()}};
        const json written = lamina::modern_config(earlier, true);
        CHECK(written["model"] == "m.gguf");
        CHECK(!written.contains("lib_dirs"));   // taken and not read: left out
        CHECK((written["gpu"] == json{"GPU-75af3083",
                                      "RTX 5070 Ti",
                                      {{"id", "GPU-f26e9ba6"}, {"clocks", "1395-2100/9751"}, {"sleep", "55us"}}}));
        CHECK((written["args"] == json{{"kv", "k8v4"},
                                       {"arena-place", true},
                                       {"pcie-frac", 0},   // (0 is not the default, auto, any more)
                                       {"clocks-hold", "1s"},
                                       {"clocks-lead", "1s"},
                                       {"prompt-split", 26}}));
        CHECK(written["port"] == 8081 && written.begin().key() == "model");
        // the engine reads the same: the cards, the renamed options
        const std::vector<std::string> e = lamina::engine_args(written);
        CHECK(std::find(e.begin(), e.end(), "GPU-f26e9ba6,clocks=1395-2100/9751,sleep=55us") != e.end() &&
              std::find(e.begin(), e.end(), "--clocks-lead") != e.end());
        // another model's path keeps its options (its defaults are its own), and an auto tier its per-tier lists
        const json q = lamina::modern_config(
            {{"args",
              {"--native", "q.gguf", "--max-context", "262144", "--second-gpu", "auto", "--second-gpu-gib", "20"}}},
            false);
        CHECK(q["args"]["max-context"] == 262144 && q["args"]["second-gpu"] == "auto" && !q.contains("gpu"));
        // nothing left: an empty object, not none (a config without "args" is the preset's)
        const json e2 = lamina::modern_config({{"args", {"--native", "m.gguf", "--spec", "4"}}}, true);
        CHECK(e2["args"].is_object() && e2["args"].empty());
        // the deprecated options a start names: the older config's, in its order; none in the form written
        CHECK((lamina::deprecated_options(earlier, lamina::engine_args(earlier)) ==
               std::vector<std::string>{
                   "--native: the config's \"model\"",
                   "--expert-cache auto: the main GPU's cache= (N slots; 0: the profile's count)",
                   "--second-gpu \"RTX 5070 Ti,GPU-f26e9ba6\": the later --gpu's cards, or auto (-1: none)",
                   "--second-gpu-clocks 0,1395-2100/9751: each tier's clocks= (0: the driver's)",
                   "--second-gpu-clocks-hold 1: --clocks-hold in seconds",
                   "--second-gpu-clocks-lead 1.0: --clocks-lead in seconds",
                   "--second-gpu-sleep-us 0,55: each tier's sleep= in microseconds (0: none)",
                   "--main-gpu GPU-75af3083: the first --gpu's card"}));
        CHECK(lamina::deprecated_options(written, lamina::engine_args(written)).empty());
        // a switch of an object's args; an option given twice, once
        const json r = {{"model", "m.gguf"}, {"args", {{"second-gpu-adapt", false}}}};
        CHECK((lamina::deprecated_options(r, lamina::engine_args(r)) ==
               std::vector<std::string>{"--no-second-gpu-adapt: --no-tier-adapt"}));
        const json twice = {{"model", "m.gguf"}, {"args", {"--vram-reserve-mib", "800", "--vram-reserve-mib", "800"}}};
        CHECK((lamina::deprecated_options(twice, lamina::engine_args(twice)) ==
               std::vector<std::string>{"--vram-reserve-mib 800: the main GPU's reserve= in MiB"}));
        // its form written beside "gpu" numbers: the older names renamed, the GPU flags kept
        const json rw =
            lamina::modern_config({{"gpu", {0, 1, 2, 3}},
                                   {"args", {"--native", "m.gguf", "--vram-reserve-mib", "800", "--second-gpu-adapt"}}},
                                  false);
        CHECK((rw["args"] == json{{"vram-reserve-mib", 800}, {"tier-adapt", true}}) && rw["gpu"] == json({0, 1, 2, 3}));
        // the engine's default switch left out, as the options at their default
        CHECK(lamina::modern_config({{"args", {"--native", "m.gguf", "--second-gpu-adapt"}}}, true)["args"].empty());
    }
    // the GPU flags as cards in each config's form: numbers (the cards the engine sees otherwise) as objects, the main
    // GPU's flags without a GPU named on the engine's "0", into "gpu"'s own cards (a card's own setting wins), kept for
    // an auto card
    {
        const json n =
            lamina::modern_config({{"args", {"--native", "m.gguf", "--main-gpu", "1", "--second-gpu", "0,2"}}}, true);
        CHECK((n["gpu"] == json{{{"id", "1"}}, {{"id", "0"}}, {{"id", "2"}}}) && n["args"].empty());
        CHECK((lamina::engine_cards(n) == std::vector<std::string>{"1", "0", "2"}) && lamina::gpu_list(n).empty());
        const json mixed = lamina::modern_config(
            {{"args", {"--native", "m.gguf", "--main-gpu", "1", "--second-gpu", "RTX 5070 Ti"}}}, true);
        CHECK((mixed["gpu"] == json{"1", "RTX 5070 Ti"}));
        const json flags = lamina::modern_config(
            {{"args",
              {"--native", "m.gguf", "--vram-reserve-mib", "800", "--expert-cache", "512", "--vram-pin-gib", "4"}}},
            true);
        CHECK((flags["gpu"] == json{{{"id", "0"}, {"cache", "512"}, {"reserve", "800M"}, {"vram-only", "4G"}}}));
        CHECK(flags["args"].empty() && lamina::deprecated_options(flags, lamina::engine_args(flags)).empty());
        // nothing named, nothing set: the engine's defaults, no "gpu"
        const json none = lamina::modern_config(
            {{"args",
              {"--native", "m.gguf", "--second-gpu", "-1", "--vram-reserve-mib", "auto", "--second-gpu-gib", "12"}}},
            true);
        CHECK(!none.contains("gpu") && none["args"].empty());
        const json carded = lamina::modern_config(
            {{"gpu", {"GPU-75af3083", "RTX 5070 Ti,clocks=0", {{"id", "GPU-f26e9ba6"}, {"clocks", "1395-2100/9751"}}}},
             {"args",
              {"--native", "m.gguf", "--main-gpu", "GPU-x", "--vram-reserve-mib", "800", "--second-gpu-clocks", "1-2/3",
               "--second-gpu-sleep-us", "0,55"}}},
            true);
        CHECK((carded["gpu"] == json{{{"id", "GPU-75af3083"}, {"reserve", "800M"}},
                                     {{"id", "RTX 5070 Ti"}, {"clocks", "0"}},
                                     {{"id", "GPU-f26e9ba6"}, {"clocks", "1395-2100/9751"}, {"sleep", "55us"}}}));
        CHECK(carded["args"].empty());
        // "gpu"'s cards as written when they take nothing; the names beside them (which the engine skips) out
        const json as_is = lamina::modern_config(
            {{"gpu", "GPU-75af3083"}, {"args", {"--native", "m.gguf", "--second-gpu", "auto"}}}, true);
        CHECK(as_is["gpu"] == "GPU-75af3083" && as_is["args"].empty());
        const json first_auto = lamina::modern_config(
            {{"gpu", {"auto"}}, {"args", {"--native", "m.gguf", "--vram-reserve-mib", "800"}}}, true);
        CHECK((first_auto["gpu"] == json{"auto"}) && (first_auto["args"] == json{{"vram-reserve-mib", 800}}));
    }
    // the Settings view's reserve: the main card's when "gpu" names cards (it wins over the flag), the flag beside
    // numbers; a change goes to the card and takes the flag out
    {
        namespace rc = lamina::runconfig;
        const json c = {{"gpu", {"GPU-75af3083", "RTX 5070 Ti"}},
                        {"args", {"--native", "m.gguf", "--vram-reserve-mib", "800"}}};
        CHECK(rc::value_of(c, "vram_reserve_mib") == 800);
        const json set = rc::apply(c, {{"vram_reserve_mib", 900}}).first;
        CHECK((set["gpu"] == json{{{"id", "GPU-75af3083"}, {"reserve", "900M"}}, "RTX 5070 Ti"}));
        CHECK((set["args"] == json{"--native", "m.gguf"}) && rc::value_of(set, "vram_reserve_mib") == 900);
        const json cleared = rc::apply(set, {{"vram_reserve_mib", nullptr}}).first;
        CHECK((cleared["gpu"] == json{"GPU-75af3083", "RTX 5070 Ti"}) &&
              rc::value_of(cleared, "vram_reserve_mib").is_null());
        const json listed =
            rc::apply({{"gpu", {0, 2}}, {"args", {"--native", "m.gguf"}}}, {{"vram_reserve_mib", 900}}).first;
        CHECK((listed["gpu"] == json{0, 2}) &&
              (listed["args"] == json{"--native", "m.gguf", "--vram-reserve-mib", "900"}));
    }

    {   // Inkling 2's drafter in either layout: unsloth's first (the window as the checkpoint counts it) and mainline
        // llama.cpp's (markov_w2, the window one cell more): the same window, the same rings
        auto drafter = [&](const char* name, uint64_t window, bool folded) {
            std::vector<fixture::Kv> kv = {fixture::str("general.architecture", "dflash"),
                                           fixture::u32("dflash.attention.head_count_kv", 8),
                                           fixture::u32("dflash.attention.key_length", 128),
                                           fixture::u32("dflash.attention.sliding_window", window),
                                           fixture::u32s("dflash.attention.sliding_window_pattern", {1, 0, 1})};
            std::vector<fixture::Tensor> ts = {{"markov_w1.weight", {4, 8}, 0, 1}};
            ts.push_back(folded ? fixture::Tensor{"markov_w2.weight", {4, 8}, 0, 2}
                                : fixture::Tensor{"dspark_hidden_out.weight", {4, 8}, 0, 2});
            fixture::write(dir / name, kv, ts);
            return lamina::GgufFile((dir / name).string());
        };
        const lamina::GgufFile old_f = drafter("dspark-old.gguf", 1024, false),
                               new_f = drafter("dspark-new.gguf", 1025, true);
        CHECK(!lamina::inkling2::drafter_folded(old_f) && lamina::inkling2::drafter_folded(new_f));
        CHECK(lamina::inkling2::drafter_window(old_f) == 1024 && lamina::inkling2::drafter_window(new_f) == 1024);
        for (const bool q8 : {false, true})
            CHECK(lamina::inkling2::drafter_rings_bytes(old_f, 32768, q8) ==
                      lamina::inkling2::drafter_rings_bytes(new_f, 32768, q8) &&
                  lamina::inkling2::drafter_rings_bytes(new_f, 32768, q8) > 0);

        // and the checkpoint's own file (mtp.safetensors, the settings its config.json has: those of the GGUFs above):
        // the same rings; its matrices weighed as Q8_0, its Markov table as it is; found beside a model that has no
        // dspark GGUF, after one that has
        const fs::path md = dir / "ink", mtp = md / "mtp.safetensors";
        fs::create_directories(md, ec);
        auto safetensors = [](const fs::path& p, const std::string& head, size_t data) {
            std::ofstream o(p, std::ios::binary);
            const uint64_t n = head.size();
            o.write(reinterpret_cast<const char*>(&n), 8);
            o << head << std::string(data, '\0');
        };
        safetensors(mtp,
                    "{\"__metadata__\":{\"format\":\"pt\"},\"layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\","
                    "\"shape\":[64,32],\"data_offsets\":[0,4096]},\"markov_head.markov_w1.weight\":{\"dtype\":\"BF16\","
                    "\"shape\":[16,64],\"data_offsets\":[4096,6144]}}",
                    6144);
        const std::string ms = mtp.string();
        CHECK(lamina::inkling2::mtp_file(ms) && !lamina::inkling2::mtp_file((dir / "dspark-old.gguf").string()));
        for (const bool q8 : {false, true})
            CHECK(lamina::inkling2::drafter_file_rings_bytes(ms, 32768, q8) ==
                  lamina::inkling2::drafter_rings_bytes(old_f, 32768, q8));
        const uint64_t file = (uint64_t) fs::file_size(mtp, ec);
        CHECK(lamina::inkling2::drafter_weights_bytes(ms, file) == 2048 + (file - 2048) * 34 / 64);
        CHECK(lamina::inkling2::drafter_weights_bytes((dir / "dspark-old.gguf").string(), 1000) == 1000);
        CHECK(lamina::inkling2::mtp_tensor_name("blk.2.attn_k_ctx_norm.weight") ==
                  "layers.2.self_attn.k_norm_ctx.weight" &&
              lamina::inkling2::mtp_tensor_name("dspark_fuse.weight") == "fuse_weight" &&
              lamina::inkling2::mtp_tensor_name("blk.0.ctx_mix.weight").empty());
        json c = {{"model", (md / "m.gguf").string()}, {"args", json::array()}};
        CHECK(lamina::resolve_drafter(c, "inkling2_loop").find("mtp.safetensors") != std::string::npos &&
              c["args"].size() == 2 && c["args"][1].get<std::string>().find("mtp.safetensors") != std::string::npos);
        fs::copy_file(dir / "dspark-old.gguf", md / "dspark-old.gguf", ec);
        json d = {{"model", (md / "m.gguf").string()}, {"args", json::array()}};
        lamina::resolve_drafter(d, "inkling2_loop");
        CHECK(d["args"].size() == 2 && d["args"][1].get<std::string>().find("dspark-old.gguf") != std::string::npos);
        // (a safetensors file without the Markov head's table is not taken)
        safetensors(
            mtp,
            "{\"layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[64,32],\"data_offsets\":[0,4096]}}",
            4096);
        fs::remove(md / "dspark-old.gguf", ec);
        json e = {{"model", (md / "m.gguf").string()}, {"args", json::array()}};
        CHECK(lamina::resolve_drafter(e, "inkling2_loop").empty() && e["args"].empty());

        // --drafter and its earlier names: a file's kind from its contents, another model's drafter refused by name,
        // the last of several names the one taken (the engines take the last)
        CHECK(lamina::is_drafter_flag("--drafter", "x") && lamina::is_drafter_flag("--dspark", "x") &&
              lamina::is_drafter_flag("--dfly", "x") && lamina::is_drafter_flag("--mtp", "x.gguf") &&
              lamina::is_drafter_flag("--mtp", "7b/x.gguf") && !lamina::is_drafter_flag("--mtp", "7") &&
              !lamina::is_drafter_flag("--spec", "4") && !lamina::is_drafter_flag("--no-mtp", ""));
        const fs::path layer = dir / "layer.gguf", plain = dir / "dflash.gguf", rt = dir / "rt",
                       dfly = dir / "model-00148-of-00148.safetensors", gone = dir / "gone.gguf",
                       df2 = dir / "dflash2.gguf";
        fixture::write(layer, {fixture::str("general.architecture", lamina::kDraftLayerArch)},
                       {{"draft_vocab", {4}, 0, 3}});
        fixture::write(plain, {fixture::str("general.architecture", "dflash")},
                       {{"blk.0.attn_q.weight", {4, 8}, 0, 4}});
        fixture::write(df2, {fixture::str("general.architecture", "dflash")},
                       {{"selector_hidden.weight", {4, 8}, 0, 4}});
        safetensors(dfly,
                    "{\"model.dfly_layers.0.input_layernorm.weight\":{\"dtype\":\"BF16\",\"shape\":[32],"
                    "\"data_offsets\":[0,64]}}",
                    64);
        fs::create_directories(rt, ec);
        using K = lamina::DrafterKind;
        CHECK(lamina::drafter_kind(layer.string()) == K::DraftLayer && lamina::drafter_kind(rt.string()) == K::Other);
        for (const char* f : {"dense.txt", "dense.bin", "experts.bin"}) std::ofstream(rt / f) << "\n";
        CHECK(lamina::drafter_kind(rt.string()) == K::DraftLayer);
        CHECK(lamina::drafter_kind((dir / "dspark-old.gguf").string()) == K::DSpark &&
              lamina::drafter_kind((dir / "dspark-new.gguf").string()) == K::DSpark);
        CHECK(lamina::drafter_kind(dfly.string()) == K::DFly2 && lamina::drafter_kind(plain.string()) == K::Other &&
              lamina::drafter_kind(mtp.string()) == K::Other && lamina::drafter_kind(gone.string()) == K::Missing &&
              lamina::drafter_kind(df2.string()) == K::DFlash2);
        CHECK(lamina::gguf_drafter(df2.string()).read);
        // Qwen4-35B-A3B's path takes a DFlash2 drafter beside its MTP block; another path names it
        CHECK(lamina::drafter_mismatch("--drafter", df2.string(), {K::DraftLayer, K::DFlash2}, "Qwen4-35B-A3B",
                                       "its MTP block")
                  .empty());
        CHECK(lamina::drafter_mismatch("--drafter", df2.string(), K::DSpark, "Inkling 2", "DSpark") ==
              "--drafter " + df2.string() +
                  " is a DFlash2 block drafter, which this path does not run: Inkling 2's drafter is DSpark");
        CHECK(lamina::drafter_mismatch("--dfly", (dir / "dspark-old.gguf").string(), K::DFly2, "Hy4-flash", "DFly2") ==
              "--dfly " + (dir / "dspark-old.gguf").string() +
                  " is Inkling 2's block drafter (DSpark), another model's: Hy4-flash's drafter is DFly2");
        CHECK(lamina::drafter_mismatch("--drafter", dfly.string(), K::DFly2, "Hy4-flash", "DFly2").empty() &&
              lamina::drafter_mismatch("--drafter", mtp.string(), K::DSpark, "Inkling 2", "DSpark").empty());
        // a drafter of a kind no path runs: named before anything loads
        CHECK(lamina::drafter_mismatch("--drafter", plain.string(), K::DSpark, "Inkling 2", "DSpark") ==
              "--drafter " + plain.string() +
                  " is a drafter this engine does not run (DFlash, architecture dflash without DSpark's table or "
                  "DFlash2's selector): Inkling 2's drafter is DSpark");
        CHECK(lamina::drafter_mismatch("--drafter", gone.string(), K::DraftLayer, "Qwen3.8-Flash-Next", "its layer") ==
              "--drafter " + gone.string() + " is not there");

        const fs::path md2 = dir / "ink2", mtp2 = md2 / "mtp.safetensors";
        fs::create_directories(md2, ec);
        safetensors(mtp2,
                    "{\"markov_head.markov_w1.weight\":{\"dtype\":\"BF16\",\"shape\":[16,64],\"data_offsets\":[0,"
                    "2048]}}",
                    2048);
        json f2 = {{"model", (md2 / "m.gguf").string()},
                   {"args", {"--dspark", gone.string(), "--spec-lookup", "16", "--drafter", mtp2.string()}}};
        CHECK(lamina::resolve_drafter(f2, "inkling2").empty() &&
              (args(f2) == std::vector<std::string>{"--spec-lookup", "16", "--drafter", mtp2.string()}));
        json f3 = {{"model", (md2 / "m.gguf").string()},
                   {"args", {"--drafter", mtp2.string(), "--mtp", gone.string()}}};
        CHECK(lamina::resolve_drafter(f3, "inkling2").find("no drafter (--mtp " + gone.string() + " is not there)") !=
                  std::string::npos &&
              args(f3).empty());
        json f4 = {{"model", (md2 / "m.gguf").string()},
                   {"args", {"--drafts-per-step", "7", "--drafts-per-step", "0"}}};
        CHECK(lamina::resolve_drafter(f4, "inkling2").empty() && args(f4).size() == 4);   // (no drafter: none found)

        // Flash-Next's draft layer: found beside the model as --drafter; of several named, the last one
        const fs::path fl = dir / "flash";
        fs::create_directories(fl, ec);
        fs::copy_file(layer, fl / lamina::kDraftLayerFile, ec);
        json g1 = {{"model", (fl / "m.gguf").string()}, {"args", json::array()}};
        CHECK(lamina::resolve_draft_layer(g1, "qwen4exp").find("draft layer: ") != std::string::npos &&
              (args(g1) ==
               std::vector<std::string>{"--drafter", (fl / lamina::kDraftLayerFile).lexically_normal().string()}));
        json g2 = {{"model", (fl / "m.gguf").string()},
                   {"args", {"--mtp", (fl / lamina::kDraftLayerFile).string(), "--drafter", gone.string()}}};
        CHECK(lamina::resolve_draft_layer(g2, "qwen4exp")
                      .find("no draft layer (--drafter " + gone.string() + " is not there)") != std::string::npos &&
              args(g2).empty());
        json g3 = {{"model", (fl / "m.gguf").string()}, {"args", {"--drafter", gone.string(), "--mtp", rt.string()}}};
        CHECK(lamina::resolve_draft_layer(g3, "qwen4exp").empty() &&
              (args(g3) == std::vector<std::string>{"--mtp", rt.string()}));   // (a folder of the earlier layout)
        // a model file with an MTP block of its own (Qwen4-35B-A3B's) drafts with it: the layer beside it is not added,
        // no download is asked for, and a named file that is not there is taken out
        const fs::path q4 = dir / "qwen4";
        fs::create_directories(q4, ec);
        fs::copy_file(layer, q4 / lamina::kDraftLayerFile, ec);
        fixture::write(q4 / "m.gguf",
                       {fixture::str("general.architecture", "qwen4exp"), fixture::u32("qwen4exp.block_count", 41),
                        fixture::u32("qwen4exp.nextn_predict_layers", 1)},
                       {{"blk.40.nextn.enorm.weight", {32}, 0, 1}});
        json g4 = {{"model", (q4 / "m.gguf").string()}, {"args", json::array()}};
        CHECK(lamina::resolve_draft_layer(g4, "qwen4exp").empty() && args(g4).empty());
        json g5 = {{"model", (q4 / "m.gguf").string()}, {"args", {"--drafter", gone.string()}}};
        CHECK(lamina::resolve_draft_layer(g5, "qwen4exp").find("is not there: the model file's MTP block drafts") !=
                  std::string::npos &&
              args(g5).empty());
        // an MTP head beside a model without a block of its own (unsloth's mtp-*.gguf), where no layer's file is found
        // or in place of a named one that is not there: of several the one of the fewest bytes in VRAM (its block's;
        // its copies of the embedding and the head are not read); another trunk's not taken, nor one in a folder
        const fs::path un = dir / "unsloth";
        fs::create_directories(un / "MTP", ec);
        auto flash = [](uint64_t blocks, uint64_t nextn, uint64_t width) {
            return std::vector<fixture::Kv>{fixture::str("general.architecture", "qwen4exp"),
                                            fixture::u32("qwen4exp.block_count", blocks),
                                            fixture::u32("qwen4exp.nextn_predict_layers", nextn),
                                            fixture::u32("qwen4exp.embedding_length", width),
                                            fixture::u32("qwen4exp.expert_count", 512),
                                            fixture::u32("qwen4exp.expert_feed_forward_length", 640)};
        };
        fixture::write(un / "m.gguf", flash(48, 0, 2560), {{"blk.0.attn_q.weight", {32}, 0, 1}});
        const fs::path whole = (un / "mtp-m-Q8_0.gguf").lexically_normal();
        fixture::write(whole, flash(49, 1, 2560),
                       {{"blk.48.ffn_gate_exps.weight", {64}, 0, 1}, {"token_embd.weight", {1024}, 0, 2}});
        fixture::write(un / "mtp-m-shared-BF16.gguf", flash(49, 1, 2560),
                       {{"blk.48.ffn_gate_exps.weight", {128}, 0, 1}});
        fixture::write(un / "mtp-other.gguf", flash(41, 1, 2048), {{"blk.40.ffn_gate_exps.weight", {8}, 0, 1}});
        fixture::write(un / "MTP" / "mtp-m-Q4_K_M.gguf", flash(49, 1, 2560),
                       {{"blk.48.ffn_gate_exps.weight", {8}, 0, 1}});
        json g6 = {{"model", (un / "m.gguf").string()}, {"args", json::array()}};
        CHECK(lamina::resolve_draft_layer(g6, "qwen4exp") ==
                  "[lamina] draft layer: " + whole.string() + ", an MTP head (no " + lamina::kDraftLayerFile +
                      " beside the model or the program, and the config's \"args\" name no --drafter)" &&
              (args(g6) == std::vector<std::string>{"--drafter", whole.string()}));
        json g7 = {{"model", (un / "m.gguf").string()}, {"args", {"--drafter", gone.string()}}};
        CHECK(lamina::resolve_draft_layer(g7, "qwen4exp") == "[lamina] draft layer: " + whole.string() +
                                                                 ", an MTP head (--drafter " + gone.string() +
                                                                 " is not there)" &&
              (args(g7) == std::vector<std::string>{"--drafter", whole.string()}));
        // the layer's file comes first
        fs::copy_file(layer, un / lamina::kDraftLayerFile, ec);
        json g8 = {{"model", (un / "m.gguf").string()}, {"args", json::array()}};
        CHECK(lamina::resolve_draft_layer(g8, "qwen4exp").find(lamina::kDraftLayerFile) != std::string::npos &&
              (args(g8) ==
               std::vector<std::string>{"--drafter", (un / lamina::kDraftLayerFile).lexically_normal().string()}));

        // Hy4-flash's DFly2: a shard of model.dfly_layers.* with the checkpoint's config.json beside it, found beside
        // the model, else in a folder inside the model's (not a
        // hidden one), where drafts are asked for (its default: none)
        const std::string dfly_head =
            "{\"model.dfly_layers.0.input_layernorm.weight\":{\"dtype\":\"BF16\",\"shape\":[32],"
            "\"data_offsets\":[0,64]}}";
        const fs::path hy = dir / "hy4", hy_sub = hy / "dfly", shard = hy_sub / "model-00148-of-00148.safetensors";
        fs::create_directories(hy_sub, ec);
        safetensors(shard, dfly_head, 64);
        auto hy_cfg = [&](json a) { return json{{"model", (hy / "h.gguf").string()}, {"args", std::move(a)}}; };
        json h0 = hy_cfg({"--drafts-per-step", "4"});   // (no config.json beside the shard: not taken)
        CHECK(lamina::resolve_drafter(h0, "hy_v4_flash").empty() && args(h0).size() == 2);
        std::ofstream(hy_sub / "config.json") << "{\"dfly_target_kv_layers\": [25, 29, 33, 37, 41]}";
        json h1 = hy_cfg({"--drafts-per-step", "4"});
        CHECK(lamina::resolve_drafter(h1, "hy_v4_flash") == "[lamina] drafter: " + shard.lexically_normal().string() &&
              (args(h1) ==
               std::vector<std::string>{"--drafts-per-step", "4", "--drafter", shard.lexically_normal().string()}));
        json h2 = hy_cfg(json::array());   // (no drafts asked: no drafter)
        CHECK(lamina::resolve_drafter(h2, "hy_v4_flash").empty() && args(h2).empty());
        json h3 = hy_cfg({"--drafts-per-step", "4", "--dfly", gone.string()});
        CHECK(lamina::resolve_drafter(h3, "hy_v4_flash")
                      .find("is not there): the model file's MTP block drafts instead") != std::string::npos &&
              args(h3).size() == 2);
        json h4 = hy_cfg({"--drafts-per-step", "0", "--dfly", gone.string()});   // (taken out, unsaid: the
                                                                                 // engine stops at it)
        CHECK(lamina::resolve_drafter(h4, "hy_v4_flash").empty() && args(h4).size() == 2);
        // the checkpoint's other shards and a config.json beside the
        // model are not DFly2's; one beside the model comes first
        safetensors(hy / "model-00001-of-00148.safetensors",
                    "{\"model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[0,64]}}",
                    64);
        std::ofstream(hy / "config.json") << "{\"dfly_target_kv_layers\": [25]}";
        json h5 = hy_cfg({"--drafts-per-step", "4"});
        CHECK(lamina::resolve_drafter(h5, "hy_v4_flash") == "[lamina] drafter: " + shard.lexically_normal().string());
        fs::copy_file(shard, hy / "model-00148-of-00148.safetensors", ec);
        json h6 = hy_cfg({"--drafts-per-step", "4"});
        CHECK(lamina::resolve_drafter(h6, "hy_v4_flash") ==
              "[lamina] drafter: " + (hy / "model-00148-of-00148.safetensors").lexically_normal().string());
        json i1 = {{"model", (hy / "i.gguf").string()}, {"args", json::array()}};   // (not Inkling 2's drafter)
        CHECK(lamina::resolve_drafter(i1, "inkling2").empty() && args(i1).empty());
        const fs::path hy2 = dir / "hy4-hidden", hidden = hy2 / ".cache";
        fs::create_directories(hidden, ec);
        safetensors(hidden / "model-00148-of-00148.safetensors", dfly_head, 64);
        std::ofstream(hidden / "config.json") << "{\"dfly_target_kv_layers\": [25]}";
        json h7 = {{"model", (hy2 / "h.gguf").string()}, {"args", {"--drafts-per-step", "4"}}};
        CHECK(lamina::resolve_drafter(h7, "hy_v4_flash").empty() && args(h7).size() == 2);

        // Gemma 4's drafter: the smallest gemma4-assistant GGUF beside the model made for its width, found unless no
        // drafts are asked for
        const fs::path gd = dir / "gemma4";
        fs::create_directories(gd, ec);
        fixture::write(gd / "g.gguf",
                       {fixture::str("general.architecture", "gemma4"), fixture::u32("gemma4.embedding_length", 2816)},
                       {});
        auto assistant = [&](const char* name, uint64_t width, uint64_t pad) {
            fixture::write(gd / name,
                           {fixture::str("general.architecture", "gemma4-assistant"),
                            fixture::u32("gemma4-assistant.embedding_length_out", width),
                            fixture::str("general.pad", std::string(pad, 'x'))},
                           {});
        };
        assistant("mtp-g-Q8_0.gguf", 2816, 4096);
        assistant("mtp-g-Q4_0.gguf", 2816, 1024);
        assistant("mtp-other-Q4_0.gguf", 3840, 0);   // (another size's: smaller, not taken)
        auto g4_cfg = [&](json a) { return json{{"model", (gd / "g.gguf").string()}, {"args", std::move(a)}}; };
        json a0 = g4_cfg(json::array());
        const std::string small = (gd / "mtp-g-Q4_0.gguf").lexically_normal().string();
        CHECK(lamina::resolve_drafter(a0, "gemma4-26b-a4b") == "[lamina] drafter: " + small &&
              (args(a0) == std::vector<std::string>{"--drafter", small}));
        json a1 = g4_cfg({"--drafts-per-step", "0"});
        CHECK(lamina::resolve_drafter(a1, "gemma4-26b-a4b").empty() && args(a1).size() == 2);
    }

    {   // lamina check on Gemma 4: the drafts line by --drafts-per-step, a drafter beside the model or none
        const fs::path gd = dir / "gemma4-report";
        fs::create_directories(gd, ec);
        fixture::write(gd / "g.gguf",
                       {fixture::str("general.architecture", "gemma4"), fixture::u32("gemma4.embedding_length", 2816)},
                       {});
        lamina::ModelFacts g4;
        g4.path = (gd / "g.gguf").string();
        g4.arch = "gemma4";
        g4.name = "g";
        g4.context = 262144;
        g4.full_query_width = 8192;
        g4.draft_from = 4;
        for (int l = 0; l < 6; ++l) {   // a full layer after five window layers
            g4.layer_bytes.push_back(1ull << 30);
            g4.layer_cell_bytes.push_back(l == 5 ? 8192 : 0);
            g4.layer_ring_bytes.push_back(l == 5 ? 0 : 1ull << 20);
        }
        g4.bytes = 7ull << 30;
        g4.cell_bytes_fp16 = 8192;
        g4.ring_bytes = 5ull << 20;
        const std::vector<lamina::GpuInfo> one = {gpu(1, "RTX 3090", "GPU-a", 24576, 86, false)};
        auto drafts = [&](json a) {
            const json c{
                {"model", g4.path}, {"gpu", json::array({"GPU-a"})}, {"args", std::move(a)}, {"vision", false}};
            const std::string out = report_lines(c, one, g4, 100ull << 30);
            const size_t at = out.find("  drafts:");
            return at == std::string::npos ? out : out.substr(at, out.find('\n', at) - at);
        };
        CHECK(drafts(json::array()) ==
              "  drafts: none (no gemma4-assistant drafter, unsloth's mtp-*.gguf, beside the model)");
        fixture::write(gd / "mtp-g-Q4_0.gguf",
                       {fixture::str("general.architecture", "gemma4-assistant"),
                        fixture::u32("gemma4-assistant.embedding_length_out", 2816)},
                       {});
        CHECK(drafts(json::array()) == "  drafts: up to 3 a window");
        CHECK(drafts({"--drafts-per-step", "2"}) == "  drafts: up to 2 a window");
        CHECK(drafts({"--drafts-per-step", "0"}) == "  drafts: none (--drafts-per-step 0)");

        // where the model goes: its card, a split over the cards, none; E2B and E4B on one card; --max-context
        const std::vector<lamina::GpuInfo> two = {gpu(0, "RTX 5070 Ti", "GPU-b", 16303, 120, true),
                                                  gpu(1, "RTX 3090", "GPU-a", 24576, 86, false)};
        auto report = [&](const lamina::ModelFacts& f, json a, std::vector<std::string>& stops) {
            const json c{
                {"model", f.path}, {"gpu", json::array({"GPU-a", "GPU-b"})}, {"args", std::move(a)}, {"vision", false}};
            return report_lines(c, two, f, 100ull << 30, &stops);
        };
        auto sized = [&](uint64_t layer) {   // g4 with layers of `layer` bytes
            lamina::ModelFacts f = g4;
            f.layer_bytes.assign(6, layer);
            f.bytes = 6 * layer + (1ull << 30);
            return f;
        };
        std::vector<std::string> st;
        std::string out = report(sized(1ull << 30), json::array(), st);
        CHECK(out.find("GPU 1 holds the model (7.0 GiB), its drafter and K and V for about") != std::string::npos &&
              st.empty());
        out = report(sized(5ull << 30), json::array(), st);
        CHECK(out.find("  VRAM: layers 0-") != std::string::npos && out.find("on GPU 1") != std::string::npos &&
              out.find("on GPU 0") != std::string::npos &&
              out.find("the last with the embedding and the drafter") != std::string::npos && st.empty());
        out = report(sized(8ull << 30), json::array(), st);
        CHECK(out.find("are more than GPU 1 and GPU 0 hold") != std::string::npos && st.size() == 1 &&
              st[0].find("do not hold the model at 32,768 cells") != std::string::npos);
        lamina::ModelFacts e2b = sized(5ull << 30);
        e2b.one_card = true;
        out = report(e2b, json::array(), st);
        CHECK(out.find("GPU 1 holds the model") != std::string::npos && st.size() == 1 &&
              st[0].find("GPU 1 does not hold the model with room for its context") != std::string::npos);
        lamina::ModelFacts small = sized(1ull << 30);
        small.one_card = true;   // (on its card, the context past what the card's room holds)
        out = report(small, {"--max-context", "2000000"}, st);
        CHECK(st.size() == 1 && st[0].rfind("--max-context 2000000 is past the about", 0) == 0);
    }

    {   // lamina check on Inkling 2: a made-up file's facts (no file: nothing beside it is found) on made-up cards
        lamina::ModelFacts ink;
        ink.path = (dir / "inkling" / "Inkling-test.gguf").string();
        ink.arch = "inkling2_loop";
        ink.name = "Inkling-test";
        ink.bytes = 16000000000ull;
        ink.expert_bytes = 13ull << 30;
        ink.context = 1048576;
        ink.cell_pair_bytes = 4096;
        ink.loop_first = 6;
        ink.loop_last = 17;
        for (int l = 0; l < 24; ++l) {   // a full-attention layer in four, the looped ones visited twice
            ink.layer_bytes.push_back(600000000ull);
            ink.layer_full.push_back(l % 4 != 3 ? 0 : l >= 6 && l <= 17 ? 2 : 1);
        }
        const std::vector<lamina::GpuInfo> cards = {
            gpu(0, "RTX 5070 Ti", "GPU-b", 16303, 120, true), gpu(1, "RTX 3090", "GPU-a", 24576, 86, false),
            gpu(2, "RTX 3090", "GPU-c", 24576, 86, false), gpu(3, "RTX 3060", "GPU-d", 12288, 86, false)};
        auto ink_cfg = [&](json on, std::vector<std::string> more = {}) {
            json a = json::array({"--drafts-per-step", "0"});
            for (const std::string& x : more) a.push_back(x);
            return json{{"model", ink.path}, {"gpu", std::move(on)}, {"args", a}, {"vision", false}};
        };
        const uint64_t plenty = 100ull << 30, short_ = 8ull << 30;
        const json split = json::array({"GPU-a", {{"id", "GPU-b"}, {"layers", "6-17"}, {"reserve", "4G"}}, "GPU-c"});
        struct Case {
            const char* name;
            json c;
            uint64_t ram;
            std::string want;
        };
        const std::vector<Case> all = {
            {"one", ink_cfg(json::array({"GPU-a"})), plenty,
             "  runs on GPU 1 (RTX 3090)\n"
             "  VRAM: the whole model on GPU 1 (16.4 GiB with its buffers), the rest of the card's 24.0 GiB for the context\n"
             "  context: about 226K of the model's 1,048,576 tokens fit (226K on GPU 1); with \"kv\": \"q8_0\", which stores a token in about half the memory, about 426K\n"
             "  pictures: off (--no-mmproj)\n"},
            {"one-q8", ink_cfg(json::array({"GPU-a"}), {"--kv", "q8_0"}), plenty,
             "  runs on GPU 1 (RTX 3090)\n"
             "  VRAM: the whole model on GPU 1 (16.4 GiB with its buffers), the rest of the card's 24.0 GiB for the context\n"
             "  context: about 426K of the model's 1,048,576 tokens fit (426K on GPU 1)\n"
             "  pictures: off (--no-mmproj)\n"},
            {"two", ink_cfg(json::array({"GPU-a", "GPU-c"})), plenty,
             "  runs on GPU 1 (RTX 3090), the context also on GPU 2 (RTX 3090)\n"
             "  VRAM: the whole model on GPU 1 (16.4 GiB with its buffers), the rest of the card's 24.0 GiB for the context\n"
             "  context: about 957K of the model's 1,048,576 tokens fit (226K on GPU 1, 731K on GPU 2); with \"kv\": \"q8_0\", which stores a token in about half the memory, all of them\n"
             "  pictures: off (--no-mmproj)\n"},
            {"split", ink_cfg(split), plenty,
             "  runs on GPU 1 (RTX 3090), layers 6-17 on GPU 0 (RTX 5070 Ti), the context also on GPU 2 (RTX 3090)\n"
             "  VRAM: layers 6-17 on GPU 0 (6.7 GiB), the other layers on GPU 1 (8.2 GiB), each card with the context of its own layers\n"
             "  context: the model's whole context, 1,048,576 tokens, fits\n"
             "  pictures: off (--no-mmproj)\n"},
            {"small", ink_cfg(json::array({"GPU-b"})), plenty,
             "  runs on GPU 0 (RTX 5070 Ti)\n"
             "  VRAM: the model does not fit GPU 0 beside a context, so the card keeps its dense weights (1.9 GiB) and the experts used most: about 10.0 GiB of the 13.0 GiB of experts with a short context, fewer as the context grows\n"
             "  RAM: all 13.0 GiB of experts, pinned; the CPU computes the experts a token needs that the GPU does not hold\n"
             "  context: about 361K of the model's 1,048,576 tokens fit (up to 361K on GPU 0 in place of experts); with \"kv\": \"q8_0\", which stores a token in about half the memory, about 679K\n"
             "  pictures: off (--no-mmproj)\n"},
            {"small-short", ink_cfg(json::array({"GPU-b"})), short_,
             "  runs on GPU 0 (RTX 5070 Ti)\n"
             "  VRAM: the model does not fit GPU 0 beside a context, so the card keeps its dense weights (1.9 GiB) and the experts used most: about 10.0 GiB of the 13.0 GiB of experts with a short context, fewer as the context grows\n"
             "  RAM: 2.0 GiB of the experts (no more is free above the 6 GiB left to the system: \"ram-reserve-mib\"), the other 11.0 GiB on GPU 0 alone; the CPU computes the experts a token needs that the GPU does not hold\n"
             "  context: about 0K of the model's 1,048,576 tokens fit (up to 0K on GPU 0 in place of experts); with \"kv\": \"q8_0\", which stores a token in about half the memory, about 1K\n"
             "  pictures: off (--no-mmproj)\n"},
            {"small-first", ink_cfg(json::array({"GPU-b", "GPU-a"})), plenty,
             "  runs on GPU 0 (RTX 5070 Ti), the context also on GPU 1 (RTX 3090)\n"
             "  VRAM: the model does not fit GPU 0 beside a context, so the card keeps its dense weights (1.9 GiB) and the experts used most: about 10.5 GiB of the 13.0 GiB of experts with a short context, fewer as the context grows\n"
             "  RAM: all 13.0 GiB of experts, pinned; the CPU computes the experts a token needs that the GPU does not hold\n"
             "  context: the model's whole context, 1,048,576 tokens, fits (room for 1,092K: 731K on GPU 1, up to 361K on GPU 0 in place of experts)\n"
             "  pictures: off (--no-mmproj)\n"},
            {"small-move", ink_cfg(json::array({"GPU-d", "GPU-a"})), plenty,
             "  runs on GPU 3 (RTX 3060), the context also on GPU 1 (RTX 3090)\n"
             "  VRAM: the model does not fit GPU 3 beside a context, so the card keeps its dense weights (1.9 GiB) and the experts used most: about 7.4 GiB of the 13.0 GiB of experts with a short context, fewer as the context grows\n"
             "  RAM: all 13.0 GiB of experts, pinned; the CPU computes the experts a token needs that the GPU does not hold\n"
             "  context: about 990K of the model's 1,048,576 tokens fit (731K on GPU 1, up to 258K on GPU 3 in place of experts); with \"kv\": \"q8_0\", which stores a token in about half the memory, all of them\n"
             "  note: with about 56% of the experts on GPU 3 (under 80%), the engine's start moves layers 6-17 (6.7 GiB) to GPU 1 (RTX 3090) instead and keeps every expert on a GPU; its start says which it chose (\"layer-split\": 0 keeps the experts in RAM)\n"
             "  pictures: off (--no-mmproj)\n"},
        };
        for (const Case& k : all) {
            std::vector<std::string> stops;
            const std::string got = report_lines(k.c, cards, ink, k.ram, &stops);
            CHECK(got == k.want);
            CHECK(stops.empty() == (std::string(k.name) != "small-short"));
        }
    }

    fs::remove_all(dir, ec);
    if (fails == 0) std::printf("model_config_test: ok\n");
    return fails == 0 ? 0 : 1;
}
