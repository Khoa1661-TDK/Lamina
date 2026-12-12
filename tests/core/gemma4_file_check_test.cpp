// tests/core/gemma4_file_check_test.cpp - Gemma 4's file checks (gemma4_file_problem, gemma4_drafter_problem: the
// engine's load and lamina check) on synthetic GGUFs, no model and no GPU: a small MoE file at the head widths the
// path's kernels are built for passes, one whose full layers' heads are another width is refused, naming the limit;
// the kernels' other limits (experts, picks, query heads a K/V head) on geometries alone; a drafter whose matrices the
// products take passes, one with a matrix in F32 is refused, naming it.
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/kernel_limits.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace g4 = lamina::gemma4;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path =
            fs::temp_directory_path() / ("lamina-gemma4-file-check-test-" +
                                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

/// Two layers, a window one then a full one, with routed experts in BF16: the kernels' head widths, the rest small
struct Dims {
    uint64_t embd = 256, heads = 2, dim_full = 512, dim_swa = 256, ff = 64, experts = 4, top_k = 2, ff_exp = 64;
    uint64_t vocab = 8;
};

std::vector<fixture::Kv> heads_keys(const std::string& p, const Dims& d, std::vector<uint64_t> swa) {
    using namespace fixture;
    const size_t n = swa.size();
    return {u32(p + "attention.head_count", d.heads),
            u32(p + "attention.key_length", d.dim_full),
            u32(p + "attention.value_length", d.dim_full),
            u32(p + "attention.key_length_swa", d.dim_swa),
            u32(p + "attention.value_length_swa", d.dim_swa),
            u32(p + "rope.dimension_count", d.dim_full),
            u32(p + "rope.dimension_count_swa", d.dim_swa),
            f32(p + "rope.freq_base", 1000000.0f),
            f32(p + "rope.freq_base_swa", 10000.0f),
            u32(p + "attention.sliding_window", 16),
            f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            u32s(p + "attention.head_count_kv", std::vector<uint64_t>(n, 1)),
            u32s(p + "attention.sliding_window_pattern", std::move(swa))};
}

std::vector<fixture::Kv> tokens(const Dims& d) {
    std::vector<std::string> t;
    for (uint64_t i = 0; i < d.vocab; ++i) t.push_back("t" + std::to_string(i));
    return {fixture::str_array("tokenizer.ggml.tokens", t)};
}

std::vector<fixture::Kv> metadata(const Dims& d) {
    using namespace fixture;
    const std::string p = "gemma4.";
    std::vector<Kv> kv = {
        str("general.architecture", "gemma4"),         u32(p + "block_count", 2),
        u32(p + "embedding_length", d.embd),           u32(p + "context_length", 1024),
        u32s(p + "feed_forward_length", {d.ff, d.ff}), u32(p + "expert_count", d.experts),
        u32(p + "expert_used_count", d.top_k),         u32(p + "expert_feed_forward_length", d.ff_exp),
    };
    for (fixture::Kv& k : heads_keys(p, d, {1, 0})) kv.push_back(std::move(k));
    for (fixture::Kv& k : tokens(d)) kv.push_back(std::move(k));
    return kv;
}

/// A table's tensors but the optional ones: 2-D ones `mat` (BF16 for the experts), the rest F32; `f32` (a name, or
/// empty) F32, which the products do not take
std::vector<fixture::Tensor> tensors_of(const std::vector<lamina::TensorWant>& want, uint32_t mat,
                                        const std::string& f32 = "") {
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 1;
    for (const lamina::TensorWant& w : want) {
        if (w.optional) continue;
        const bool experts = w.name.find("_exps") != std::string::npos,
                   matrix = w.shape.size() == 2 && w.name.find("ffn_gate_inp") == std::string::npos;
        const uint32_t type = w.name == f32 ? (uint32_t) lamina::GgmlType::F32
                              : experts     ? (uint32_t) lamina::GgmlType::BF16
                              : matrix      ? mat
                                            : (uint32_t) lamina::GgmlType::F32;
        ts.push_back({w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()), type, seed++});
    }
    return ts;
}

/// A model file of `d` (its metadata, then the tensors its geometry names), and its geometry; "" or the geometry's
/// problem
std::string write_model(const fs::path& file, const Dims& d, g4::Geometry& g) {
    const fs::path meta = file.parent_path() / "meta.gguf";
    fixture::write(meta, metadata(d), {});
    if (std::string e = g4::read_geometry(lamina::GgufFile(meta.string()), g); !e.empty()) return e;
    std::vector<lamina::TensorWant> want = g4::global_tensors(g);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (lamina::TensorWant& w : g4::layer_tensors(g, l)) want.push_back(std::move(w));
    fixture::write(file, metadata(d), tensors_of(want, lamina::GgmlType::Q8_0));
    return {};
}

/// gemma4_drafter_problem of a one-layer drafter (a full layer) for `g`, `f32` the name of a matrix in F32
std::string drafter_problem(const fs::path& file, const Dims& d, const g4::Geometry& g, const std::string& f32) {
    using namespace fixture;
    const std::string p = "gemma4-assistant.";
    std::vector<Kv> kv = {str("general.architecture", "gemma4-assistant"), u32(p + "block_count", 1),
                          u32(p + "embedding_length", d.embd), u32(p + "embedding_length_out", d.embd),
                          u32(p + "feed_forward_length", d.ff)};
    for (Kv& k : heads_keys(p, d, {0})) kv.push_back(std::move(k));
    for (Kv& k : tokens(d)) kv.push_back(std::move(k));
    const fs::path meta = file.parent_path() / "draft-meta.gguf";
    write(meta, kv, {});
    g4::DraftGeometry dg;
    if (std::string e = g4::read_draft_geometry(lamina::GgufFile(meta.string()), dg); !e.empty())
        return "geometry: " + e;
    write(file, kv, tensors_of(g4::draft_tensors(dg), lamina::GgmlType::Q8_0, f32));
    return lamina::core::gemma4_drafter_problem(lamina::GgufModel::open(file.string()), g);
}
}   // namespace

int main() {
    TempDir dir;
    std::printf("gemma4_file_check_test\n");
    const fs::path file = dir.path / "gemma4.gguf";
    g4::Geometry g;
    {
        const std::string e = write_model(file, Dims{}, g);
        const std::string p = e.empty() ? lamina::core::gemma4_file_problem(lamina::GgufModel::open(file.string())) : e;
        check(p.empty(), "the kernels' head widths pass" + (p.empty() ? "" : " (" + p + ")"));
    }
    {   // a width the geometry takes (a multiple of 64) and no kernel is built for
        Dims d;
        d.dim_full = 384;
        g4::Geometry g384;
        const std::string e = write_model(dir.path / "gemma4-384.gguf", d, g384);
        const std::string p =
            e.empty()
                ? lamina::core::gemma4_file_problem(lamina::GgufModel::open((dir.path / "gemma4-384.gguf").string()))
                : "geometry: " + e;
        check(p.find("heads of 384") != std::string::npos, "full layers' heads of 384 values: refused (" + p + ")");
    }
    struct Case {
        const char* what;
        void (*set)(g4::Geometry&);
        const char* names;   // in the refusal
    };
    const Case cases[] = {
        {"window heads of 128 values", [](g4::Geometry& x) { x.dim_swa = 128; }, "heads of 128"},
        {"257 experts", [](g4::Geometry& x) { x.n_expert = 257; }, "experts"},
        {"9 experts a token (a window's 8 rows past group_rank's 64)",
         [](g4::Geometry& x) {
             x.n_expert = 16;
             x.top_k = 9;
         },
         "experts"},
        {"72 query heads a 512-wide K/V head", [](g4::Geometry& x) { x.n_head = 72; }, "query heads"},
    };
    for (const Case& c : cases) {
        g4::Geometry x = g;
        c.set(x);
        const std::string e = g4::kernel_limits(x);
        check(e.find(c.names) != std::string::npos, std::string(c.what) + ": refused (" + e + ")");
    }
    {
        g4::Geometry x = g;
        x.n_head = 64;   // (the prompt attention's 64 rows of a 512-wide head's block)
        check(g4::kernel_limits(x).empty(), "64 query heads a 512-wide K/V head: taken");
    }
    {
        const std::string ok = drafter_problem(dir.path / "mtp.gguf", Dims{}, g, "");
        check(ok.empty(), "a drafter of Q8_0 matrices passes" + (ok.empty() ? "" : " (" + ok + ")"));
        const std::string e = drafter_problem(dir.path / "mtp-f32.gguf", Dims{}, g, "blk.0.ffn_down.weight");
        check(e.find("blk.0.ffn_down.weight") != std::string::npos,
              "a drafter's layer matrix in F32: refused (" + e + ")");
    }
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
