// tests/core/gemma4_file_check_test.cpp - Gemma 4's file checks (gemma4_file_problem, gemma4_drafter_problem: the
// engine's load and lamina check) on synthetic GGUFs, no model and no GPU: a small MoE file at the head widths the
// path's kernels are built for passes, one whose full layers' heads are another width is refused, naming the limit;
// the kernels' other limits (experts, picks, query heads a K/V head) on geometries alone; a drafter whose matrices the
// products take passes, one with a matrix in F32 is refused, naming it; the routed experts' formats taken and refused.
// The geometry (lamina/gemma4/geometry.hpp): the shared K/V layers' cells, per-layer keys of one number or an array
// (another count refused), the drafter's fit to the model (draft_fits), the shared layers' rules.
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

/// The routed experts' formats: gate/up's and down's
struct Exps {
    uint32_t gate_up = lamina::GgmlType::BF16, down = lamina::GgmlType::BF16;
};

/// A table's tensors but the optional ones: 2-D ones `mat`, the experts `exps`, the rest F32; `f32` (a name, or
/// empty) F32, which the products do not take
std::vector<fixture::Tensor> tensors_of(const std::vector<lamina::TensorWant>& want, uint32_t mat,
                                        const std::string& f32 = "", const Exps& exps = {}) {
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 1;
    for (const lamina::TensorWant& w : want) {
        if (w.optional) continue;
        const bool experts = w.name.find("_exps") != std::string::npos,
                   matrix = w.shape.size() == 2 && w.name.find("ffn_gate_inp") == std::string::npos;
        const uint32_t expert_type = w.name.find("ffn_down_exps") != std::string::npos ? exps.down : exps.gate_up;
        const uint32_t type = w.name == f32 ? (uint32_t) lamina::GgmlType::F32
                              : experts     ? expert_type
                              : matrix      ? mat
                                            : (uint32_t) lamina::GgmlType::F32;
        ts.push_back({w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()), type, seed++});
    }
    return ts;
}

/// A model file of `d` (its metadata, then the tensors its geometry names, the experts `exps`), and its geometry; ""
/// or the geometry's problem
std::string write_model(const fs::path& file, const Dims& d, g4::Geometry& g, const Exps& exps = {}) {
    const fs::path meta = file.parent_path() / "meta.gguf";
    fixture::write(meta, metadata(d), {});
    if (std::string e = g4::read_geometry(lamina::GgufFile(meta.string()), g); !e.empty()) return e;
    std::vector<lamina::TensorWant> want = g4::global_tensors(g);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (lamina::TensorWant& w : g4::layer_tensors(g, l)) want.push_back(std::move(w));
    fixture::write(file, metadata(d), tensors_of(want, lamina::GgmlType::Q8_0, "", exps));
    return {};
}

/// `kv` with `k` in place of its key of that name (appended where it has none)
void put(std::vector<fixture::Kv>& kv, fixture::Kv k) {
    for (fixture::Kv& x : kv)
        if (x.key == k.key) {
            x = std::move(k);
            return;
        }
    kv.push_back(std::move(k));
}

/// E2B's and E4B's form at the test's sizes: eight layers, a full one after each window pair but the first, the last
/// three reading the cells of the K/V layers' last window layer (3: two K/V heads) and last full one (4: one);
/// feed_forward_length one number for every layer
std::vector<fixture::Kv> shared_metadata(const Dims& d) {
    using namespace fixture;
    std::vector<Kv> kv = metadata(d);
    put(kv, u32("gemma4.block_count", 8));
    put(kv, u32("gemma4.attention.shared_kv_layers", 3));
    put(kv, u32("gemma4.feed_forward_length", d.ff));
    put(kv, u32s("gemma4.attention.sliding_window_pattern", {1, 0, 1, 1, 0, 1, 1, 0}));
    put(kv, u32s("gemma4.attention.head_count_kv", {1, 1, 1, 2, 1, 2, 2, 1}));
    return kv;
}

/// read_geometry of a header of `kv` alone; "" or its problem
std::string geometry_of(const fs::path& file, const std::vector<fixture::Kv>& kv, g4::Geometry& g) {
    fixture::write(file, kv, {});
    return g4::read_geometry(lamina::GgufFile(file.string()), g);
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
    {   // the routed experts' formats: BF16 gate/up and down both, or a pair the expert kernels read at the geometry
        // (MXFP4's FP4 activations among them); NVFP4 (its activations need row scales), BF16 beside another format and
        // a format no expert kernel reads refused, naming both
        using T = lamina::GgmlType;
        struct Fmt {
            Exps exps;
            bool taken;
        };
        const Fmt fmts[] = {{{T::BF16, T::BF16}, true},  {{T::Q8_0, T::Q8_0}, true},    {{T::MXFP4, T::MXFP4}, true},
                            {{T::Q4_0, T::Q8_0}, true},  {{T::NVFP4, T::NVFP4}, false}, {{T::NVFP4, T::Q8_0}, false},
                            {{T::BF16, T::Q8_0}, false}, {{T::Q8_0, T::BF16}, false},   {{T::F16, T::F16}, false}};
        for (const Fmt& f : fmts) {
            const std::string pair = std::string(lamina::ggml_type_name(f.exps.gate_up)) + " gate/up and " +
                                     lamina::ggml_type_name(f.exps.down) + " down";
            const fs::path at = dir.path / "experts.gguf";
            g4::Geometry x;
            const std::string e = write_model(at, Dims{}, x, f.exps);
            const std::string p =
                e.empty() ? lamina::core::gemma4_file_problem(lamina::GgufModel::open(at.string())) : "geometry: " + e;
            check(f.taken ? p.empty() : p.find("blk.0: experts of " + pair + " rows") != std::string::npos,
                  "experts of " + pair + (f.taken ? ": taken" : ": refused") + (p.empty() ? "" : " (" + p + ")"));
        }
    }
    {   // shared K/V layers: one past the K/V layers reads the second last K/V layer's cells (a window layer) or the
        // last's (a full one); a per-layer key of one number is every layer's
        const Dims d;
        g4::Geometry s;
        const std::string e = geometry_of(dir.path / "shared.gguf", shared_metadata(d), s);
        check(e.empty() && s.n_kv_layers == 5,
              "eight layers, three shared: five of their own cells" + (e.empty() ? "" : " (" + e + ")"));
        if (!e.empty()) {   // (the checks below index its layers)
            std::printf("%d FAILED\n", g_fail);
            return 1;
        }
        bool own = true;
        for (int64_t l = 0; l < s.n_kv_layers; ++l) own = own && s.kv_layer(l) == l;
        check(own && s.kv_layer(5) == 3 && s.kv_layer(6) == 3 && s.kv_layer(7) == 4,
              "the shared window layers read layer 3's cells, the shared full layer layer 4's");
        check(s.n_ff == std::vector<int64_t>(8, (int64_t) d.ff) &&
                  s.n_head_kv == std::vector<int64_t>({1, 1, 1, 2, 1, 2, 2, 1}),
              "a per-layer key: one number for every layer, or an array of a value each");

        // the drafter: its window layers read the cells the model's last window layer reads (layer 3's: two K/V
        // heads), its full layer those of the last full one (layer 4's: one)
        g4::DraftGeometry dg;
        dg.n_layers = 4;
        dg.n_target = s.n_embd;
        dg.n_vocab = s.n_vocab;
        dg.n_head = s.n_head;
        dg.dim_full = s.dim_full;
        dg.dim_swa = s.dim_swa;
        dg.n_swa = s.n_swa;
        dg.swa = {1, 1, 1, 0};
        dg.n_head_kv = {2, 2, 2, 1};
        check(g4::draft_fits(dg, s).empty(), "a drafter of the shared layers' K/V heads fits");
        struct Misfit {
            const char* what;
            void (*set)(g4::DraftGeometry&);
            std::string why;
        };
        const Misfit misfits[] = {
            {"a window layer of one K/V head", [](g4::DraftGeometry& x) { x.n_head_kv[1] = 1; },
             "the drafter's layer 1 reads 1 K/V heads, the model's layer 3 has 2"},
            {"a full layer of two K/V heads", [](g4::DraftGeometry& x) { x.n_head_kv[3] = 2; },
             "the drafter's layer 3 reads 2 K/V heads, the model's layer 4 has 1"},
            {"another width", [](g4::DraftGeometry& x) { x.n_target = 512; },
             "the drafter reads a width of 512, the model's is 256: another model's drafter"},
            {"another vocabulary", [](g4::DraftGeometry& x) { ++x.n_vocab; },
             "the drafter's vocabulary is not the model's"},
            {"window heads of another width", [](g4::DraftGeometry& x) { x.dim_swa = 512; },
             "the drafter's heads are not the model's: another model's drafter"},
            {"another window", [](g4::DraftGeometry& x) { x.n_swa *= 2; },
             "the drafter's heads are not the model's: another model's drafter"},
        };
        for (const Misfit& m : misfits) {
            g4::DraftGeometry x = dg;
            m.set(x);
            const std::string why = g4::draft_fits(x, s);
            check(why == m.why, std::string("a drafter with ") + m.what + ": refused (" + why + ")");
        }
    }
    {   // a per-layer key of another count; shared layers whose K/V heads are not those they read, K/V layers that do
        // not end with a window layer and a full one: refused
        struct Bad {
            const char* what;
            fixture::Kv kv;
            const char* names;
        };
        const Bad bads[] = {
            {"feed_forward_length of 7 values for 8 layers",
             fixture::u32s("gemma4.feed_forward_length", std::vector<uint64_t>(7, 64)),
             "gemma4.feed_forward_length has 7 values"},
            {"head_count_kv of 9 values for 8 layers",
             fixture::u32s("gemma4.attention.head_count_kv", std::vector<uint64_t>(9, 1)),
             "gemma4.attention.head_count_kv has 9 values"},
            {"a shared window layer of one K/V head",
             fixture::u32s("gemma4.attention.head_count_kv", {1, 1, 1, 2, 1, 1, 2, 1}),
             "a shared layer's K/V heads are not those of the layer it reads"},
            {"K/V layers ending with two full layers",
             fixture::u32s("gemma4.attention.sliding_window_pattern", {1, 0, 1, 0, 0, 1, 1, 0}),
             "the K/V layers do not end with a window and a full layer"},
        };
        for (const Bad& b : bads) {
            std::vector<fixture::Kv> kv = shared_metadata(Dims{});
            put(kv, b.kv);
            g4::Geometry x;
            const std::string e = geometry_of(dir.path / "bad.gguf", kv, x);
            check(e.find(b.names) != std::string::npos, std::string(b.what) + ": refused (" + e + ")");
        }
        std::vector<fixture::Kv> kv = shared_metadata(Dims{});
        put(kv, fixture::u32("gemma4.attention.head_count_kv", 2));
        g4::Geometry x;
        const std::string e = geometry_of(dir.path / "kv-one.gguf", kv, x);
        check(e.empty() && x.n_head_kv == std::vector<int64_t>(8, 2),
              "head_count_kv one number: every layer's" + (e.empty() ? "" : " (" + e + ")"));
    }
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
