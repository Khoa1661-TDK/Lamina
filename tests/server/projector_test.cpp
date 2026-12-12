// The image encoder's reading of a projector's header (lamina/vision/projector.hpp, Projector::open): gemma4v's
// clipped linears (each limit a scalar beside its matrix, as Gemma 4 E2B's and E4B's towers have them; the audio
// tower's left alone), the limits another type's tower may not have, gemma4v's standardization, both tensors or
// neither, gemma4uv's header without heads (it has no blocks), and Gemma 4's position tables (two F32 tables of the
// tower's width).  The projectors are small GGUF files written here.
// (CPU only.)
#include "check.hpp"

#include "lamina/vision/projector.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using lamina::vision::Clip;
using lamina::vision::Projector;

namespace {

constexpr uint32_t kGgufF32 = 0;
constexpr uint64_t kAlign = 32;   // GGUF's default alignment of the tensors' data
constexpr float kNone = std::numeric_limits<float>::max();

struct Tensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<float> v;
};

/// a GGUF v3 file: string, bool, uint32, float and float-array keys, then F32 tensors
struct File {
    std::vector<std::pair<std::string, std::string>> strs;
    std::vector<std::pair<std::string, bool>> bools;
    std::vector<std::pair<std::string, uint32_t>> u32s;
    std::vector<std::pair<std::string, float>> f32s;
    std::vector<std::pair<std::string, std::vector<float>>> f32_arrays;
    std::vector<Tensor> tensors;

    void write(const fs::path& path) const {
        std::string b = "GGUF";
        auto u32 = [&](uint32_t v) { b.append((const char*) &v, 4); };
        auto u64 = [&](uint64_t v) { b.append((const char*) &v, 8); };
        auto str = [&](const std::string& s) {
            u64(s.size());
            b += s;
        };
        auto padded = [](uint64_t n) { return (n + kAlign - 1) / kAlign * kAlign; };
        u32(3);
        u64(tensors.size());
        u64(strs.size() + bools.size() + u32s.size() + f32s.size() + f32_arrays.size());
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
        for (const auto& [k, v] : f32s) {
            str(k);
            u32(6);
            b.append((const char*) &v, 4);
        }
        for (const auto& [k, v] : f32_arrays) {
            str(k);
            u32(9);
            u32(6);
            u64(v.size());
            b.append((const char*) v.data(), v.size() * 4);
        }
        uint64_t off = 0;
        for (const Tensor& t : tensors) {
            str(t.name);
            u32((uint32_t) t.ne.size());
            for (const int64_t n : t.ne) u64((uint64_t) n);
            u32(kGgufF32);
            u64(off);
            off += padded(t.v.size() * 4);
        }
        b.resize(padded(b.size()), '\0');
        for (const Tensor& t : tensors) {
            const size_t at = b.size();
            b.append((const char*) t.v.data(), t.v.size() * 4);
            b.resize(at + padded(t.v.size() * 4), '\0');
        }
        std::ofstream(path, std::ios::binary) << b;
    }
};

constexpr int64_t kWidth = 8;   // the tower's width: two heads of four

Tensor matrix(const std::string& name) { return {name, {kWidth, kWidth}, std::vector<float>(kWidth * kWidth, 0.5f)}; }
Tensor vec(const std::string& name) { return {name, {kWidth}, std::vector<float>(kWidth, 1.0f)}; }
Tensor scalar(const std::string& name, float v) { return {name, {1}, {v}}; }
/// Gemma 4's position tables: the column's and the row's, `side` rows each
Tensor positions(int64_t side = 4) {
    return {"v.position_embd.weight", {kWidth, side, 2}, std::vector<float>((size_t) (kWidth * side * 2), 0.0f)};
}

/// the file's tensor `name` (null: none)
Tensor* tensor(File& f, const std::string& name) {
    for (Tensor& t : f.tensors)
        if (t.name == name) return &t;
    return nullptr;
}

/// a gemma4v tower of one block (the norms and the gate mtmd's builder applies), no standardization; `type` another
/// projector type's name in its place
File gemma4v(const char* type = "gemma4v") {
    File f;
    f.strs = {{"general.architecture", "clip"}, {"clip.projector_type", type}};
    f.bools = {{"clip.has_vision_encoder", true}};
    f.u32s = {{"clip.vision.embedding_length", (uint32_t) kWidth},
              {"clip.vision.attention.head_count", 2},
              {"clip.vision.block_count", 1},
              {"clip.vision.projection_dim", 16},
              {"clip.vision.patch_size", 16}};
    f.f32s = {{"clip.vision.attention.layer_norm_epsilon", 1e-6f}};
    f.f32_arrays = {{"clip.vision.image_mean", {0.5f, 0.5f, 0.5f}}, {"clip.vision.image_std", {0.5f, 0.5f, 0.5f}}};
    f.tensors = {matrix("mm.input_projection.weight"), positions(), matrix("v.blk.0.attn_q.weight"),
                 matrix("v.blk.0.ffn_down.weight")};
    for (const char* n : {"attn_q_norm", "attn_k_norm", "attn_post_norm", "ffn_post_norm"})
        f.tensors.push_back(vec(std::string("v.blk.0.") + n + ".weight"));
    f.tensors.push_back(matrix("v.blk.0.ffn_gate.weight"));
    return f;
}

/// a gemma4uv projector (no blocks) whose header names `heads` heads: Google's files 0, unsloth's 1
File gemma4uv(uint32_t heads) {
    File f = gemma4v("gemma4uv");
    f.u32s = {{"clip.vision.embedding_length", (uint32_t) kWidth},
              {"clip.vision.attention.head_count", heads},
              {"clip.vision.block_count", 0},
              {"clip.vision.projection_dim", 16},
              {"clip.vision.patch_size", 16}};
    f.tensors = {matrix("mm.input_projection.weight"), positions()};
    return f;
}

/// Projector::open's refusal of the file ("" when it reads it); `p`: the projector, open where it was read
std::string refusal(const fs::path& path, Projector& p) {
    lamina::vision::EncoderParams params;
    params.mmproj = path.string();
    try {
        p.open(params);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}
std::string refusal(const File& f, const fs::path& path) {
    f.write(path);
    Projector p;
    return refusal(path, p);
}
bool says(const std::string& why, const char* part) { return why.find(part) != std::string::npos; }

}   // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("lamina-projector-test-" + std::to_string(std::rand()));
    fs::create_directories(dir);

    {   // the limits read: q's input clamped, down's output above; the audio tower's limit (no matrix here) skipped
        File f = gemma4v();
        f.tensors.push_back(scalar("v.blk.0.attn_q.input_min", -2.0f));
        f.tensors.push_back(scalar("v.blk.0.attn_q.input_max", 3.0f));
        f.tensors.push_back(scalar("v.blk.0.ffn_down.output_max", 5.0f));
        f.tensors.push_back(scalar("a.blk.0.ffn_up.output_min", -1.0f));
        f.write(dir / "clipped.gguf");
        Projector p;
        CHECK(refusal(dir / "clipped.gguf", p).empty());
        const Clip* q = p.clip("v.blk.0.attn_q.weight");
        const Clip* down = p.clip("v.blk.0.ffn_down.weight");
        CHECK(q != nullptr && q->in_lo == -2.0f && q->in_hi == 3.0f && q->out_lo == -kNone && q->out_hi == kNone);
        CHECK(down != nullptr && down->in_lo == -kNone && down->in_hi == kNone && down->out_hi == 5.0f);
        CHECK(p.clip("mm.input_projection.weight") == nullptr && p.clips().size() == 2);
    }
    {   // a tower without limits: no clipped linears
        Projector p;
        gemma4v().write(dir / "plain.gguf");
        CHECK(refusal(dir / "plain.gguf", p).empty() && p.clips().empty());
    }
    {   // a limit of no matrix, a limit of two values
        File f = gemma4v();
        f.tensors.push_back(scalar("v.blk.0.attn_k.input_min", -2.0f));
        CHECK(says(refusal(f, dir / "orphan.gguf"), "limits no matrix"));
        File g = gemma4v();
        g.tensors.push_back({"v.blk.0.attn_q.input_min", {2}, {-2.0f, -1.0f}});
        CHECK(says(refusal(g, dir / "pair.gguf"), "not one value"));
    }
    {   // another type's tower with limits refused (gemma4uv here, with gemma4v's block)
        File f = gemma4uv(1);
        f.tensors.push_back(scalar("v.blk.0.attn_q.input_min", -2.0f));
        CHECK(says(refusal(f, dir / "uv.gguf"), "clipped linears"));
    }
    {   // gemma4uv: no heads (Google's header) or one (unsloth's), read; a tower with blocks and no heads refused
        Projector p, q;
        gemma4uv(0).write(dir / "uv0.gguf");
        CHECK(refusal(dir / "uv0.gguf", p).empty() && p.d_head() == 0);
        gemma4uv(1).write(dir / "uv1.gguf");
        CHECK(refusal(dir / "uv1.gguf", q).empty());
        File f = gemma4v();
        f.u32s[1].second = 0;
        CHECK(says(refusal(f, dir / "headless.gguf"), "sizes are not ones"));
        File g = gemma4uv(1);   // (its header naming blocks it has not)
        g.u32s[2].second = 1;
        CHECK(says(refusal(g, dir / "uv-blocks.gguf"), "sizes are not ones"));
    }
    {   // Gemma 4's position tables: two F32 tables of the tower's width, else refused
        Projector p;
        File f = gemma4v();
        tensor(f, "v.position_embd.weight")->ne = {kWidth / 2, 8, 2};
        tensor(f, "v.position_embd.weight")->v.resize((size_t) (kWidth / 2 * 8 * 2));
        CHECK(says(refusal(f, dir / "pos-narrow.gguf"), "position tables"));
        *tensor(f, "v.position_embd.weight") = {
            "v.position_embd.weight", {kWidth, 8, 1}, std::vector<float>((size_t) (kWidth * 8), 0.0f)};
        CHECK(says(refusal(f, dir / "pos-one.gguf"), "position tables"));
        File g = gemma4uv(0);
        g.tensors.pop_back();
        CHECK(says(refusal(g, dir / "pos-none.gguf"), "position tables"));
        g.tensors.push_back(positions(6));
        g.write(dir / "pos-six.gguf");
        CHECK(refusal(dir / "pos-six.gguf", p).empty());
    }
    {   // the standardization: both tensors read, one alone refused
        File f = gemma4v();
        f.tensors.push_back(vec("v.std_bias"));
        f.tensors.push_back(vec("v.std_scale"));
        CHECK(refusal(f, dir / "std.gguf").empty());
        File g = gemma4v();
        g.tensors.push_back(vec("v.std_bias"));
        CHECK(says(refusal(g, dir / "half-std.gguf"), "without the other"));
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
    if (fails) std::fprintf(stderr, "projector_test: %d failed\n", fails);
    else std::fprintf(stderr, "projector_test: ok\n");
    return fails ? 1 : 0;
}
