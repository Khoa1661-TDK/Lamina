// src/vision/projector.cpp - see include/lamina/vision/projector.hpp.
#include "lamina/vision/projector.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace lamina::vision {
namespace {

int seek64(std::FILE* f, uint64_t at) {
#ifdef _WIN32
    return _fseeki64(f, (long long) at, SEEK_SET);
#else
    return fseeko(f, (off_t) at, SEEK_SET);
#endif
}

struct Keys {
    const gguf_context* g;
    int find(const char* key) const { return (int) gguf_find_key(g, key); }
    /// an integer key's value; `dflt` when the key is not there and not `required`
    int integer(const char* key, bool required, int dflt = 0) const {
        const int i = find(key);
        if (i < 0) {
            if (required) throw std::runtime_error(std::string("the projector has no ") + key);
            return dflt;
        }
        int64_t v = 0;
        switch (gguf_get_kv_type(g, i)) {
            case GGUF_TYPE_UINT8: v = gguf_get_val_u8(g, i); break;
            case GGUF_TYPE_INT8: v = gguf_get_val_i8(g, i); break;
            case GGUF_TYPE_UINT16: v = gguf_get_val_u16(g, i); break;
            case GGUF_TYPE_INT16: v = gguf_get_val_i16(g, i); break;
            case GGUF_TYPE_UINT32: v = gguf_get_val_u32(g, i); break;
            case GGUF_TYPE_INT32: v = gguf_get_val_i32(g, i); break;
            case GGUF_TYPE_UINT64: v = (int64_t) gguf_get_val_u64(g, i); break;
            case GGUF_TYPE_INT64: v = gguf_get_val_i64(g, i); break;
            default: throw std::runtime_error(std::string("the projector's ") + key + " is not an integer");
        }
        if (v < 0 || v > std::numeric_limits<int32_t>::max())
            throw std::runtime_error(std::string("the projector's ") + key + " is out of range");
        return (int) v;
    }
    float f32(const char* key) const {
        const int i = find(key);
        if (i < 0) throw std::runtime_error(std::string("the projector has no ") + key);
        if (gguf_get_kv_type(g, i) != GGUF_TYPE_FLOAT32)
            throw std::runtime_error(std::string("the projector's ") + key + " is not a float");
        return gguf_get_val_f32(g, i);
    }
    bool boolean(const char* key) const {
        const int i = find(key);
        return i >= 0 && gguf_get_kv_type(g, i) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, i);
    }
    std::string str(const char* key) const {
        const int i = find(key);
        if (i < 0 || gguf_get_kv_type(g, i) != GGUF_TYPE_STRING) return "";
        return gguf_get_val_str(g, i);
    }
    void rgb(const char* key, float out[3]) const {
        const int i = find(key);
        if (i < 0 || gguf_get_kv_type(g, i) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, i) != GGUF_TYPE_FLOAT32 ||
            gguf_get_arr_n(g, i) < 3)
            throw std::runtime_error(std::string("the projector's ") + key + " is not three floats");
        const float* v = (const float*) gguf_get_arr_data(g, i);
        for (int c = 0; c < 3; ++c) out[c] = v[c];
    }
};

/// The type (kProjectorTypes'), the tower's shape and the merge from the header (throws for a type or a shape the
/// encoders do not read)
void read_shape(ProjectorParams& pp, const Keys& k) {
    if (!k.boolean("clip.has_vision_encoder")) throw std::runtime_error("the file has no vision encoder");
    std::string name;
    for (const char* key : kProjectorTypeKeys)
        if (name.empty()) name = k.str(key);
    const ProjectorType* type = projector_type_named(name);
    if (type == nullptr)
        throw std::runtime_error("its projector type is " + (name.empty() ? std::string("not named") : name) +
                                 ": this encoder reads " + projector_types_text());
    pp.kind = type->kind;
    pp.n_embd = k.integer("clip.vision.embedding_length", true);
    pp.n_head = k.integer("clip.vision.attention.head_count", true);
    pp.n_embd_head = k.integer("clip.vision.attention.head_dim", false);
    pp.n_head_kv = k.integer("clip.vision.attention.head_count_kv", false, pp.n_head);
    pp.n_layer = k.integer("clip.vision.block_count", true);
    pp.projection_dim = k.integer("clip.vision.projection_dim", true);
    pp.eps = k.f32("clip.vision.attention.layer_norm_epsilon");
    pp.patch_size = k.integer("clip.vision.patch_size", true);
    k.rgb("clip.vision.image_mean", pp.mean);
    k.rgb("clip.vision.image_std", pp.std);
    if (!type->gelu && !k.boolean("clip.use_gelu")) throw std::runtime_error("its feed-forward activation is not GELU");
    // (Gemma 4's encoder-free projector has no blocks, and no heads: Google's file a head count of 0, unsloth's 1)
    const bool blocks = pp.kind != ProjectorKind::gemma4uv;
    if (pp.n_embd <= 0 || pp.patch_size <= 0 ||
        (blocks ? pp.n_layer < 1 || pp.n_head <= 0 || pp.n_embd % pp.n_head != 0 || pp.n_head_kv != pp.n_head
                : pp.n_layer != 0))
        throw std::runtime_error("its tower's sizes are not ones this encoder reads");
    if (pp.gemma4()) {
        // mtmd's for both types: the blocks' output averaged over 3x3 patches (gemma4v), or patches of 3x3 times
        // the file's size (gemma4uv) - a token of 48x48 pixels either way; 2-D rotary positions of base 100
        const int pool = k.integer("clip.vision.projector.scale_factor", false, 3);
        pp.n_merge = pp.kind == ProjectorKind::gemma4v ? pool : 1;
        if (pp.kind == ProjectorKind::gemma4uv) pp.patch_size *= pool;
        pp.rope_theta = 100.0f;
    } else {
        pp.n_merge = k.integer("clip.vision.spatial_merge_size", false, 2);
        if (pp.n_merge != 2) throw std::runtime_error("its spatial merge is not 2x2");
    }
}

/// How the type's pictures are sized: its tokens a picture (the caller's limits, else the type's), the filter, the
/// rounding and the padding its processor has
void size_pictures(ProjectorParams& pp, const Keys& k, const EncoderParams& e) {
    const ProjectorType& type = projector_type(pp.kind);
    const int patch_area = pp.patch_size * pp.patch_size * pp.n_merge * pp.n_merge;
    SizeRule& size = pp.size;
    size.align = pp.patch_size * pp.n_merge;
    size.min_pixels = (e.min_tokens > 0 ? e.min_tokens : type.min_tokens) * patch_area;
    size.max_pixels = (e.max_tokens > 0 ? e.max_tokens : type.max_tokens) * patch_area;
    pp.filter = Filter::bicubic;
    pp.letterbox = false;
    switch (pp.kind) {
        case ProjectorKind::gemma4v:
        case ProjectorKind::gemma4uv:
            // each side to whole tokens with a half rounded up, resized straight to that size: transformers' Gemma 4
            // processor, as mtmd has it
            size.min_pixels = std::min(size.max_pixels, size.min_pixels);
            size.half_even = false;
            break;
        case ProjectorKind::qwen3vl: {
            // resized straight to its size, a side of a whole number of merged patches and a half going to the even
            // one: what transformers' Qwen2VLImageProcessor does (smart_resize rounds with Python's round(), then
            // resizes), and so what the model saw in training.  mtmd at the pinned commit instead rounds a half up
            // and scales the picture to fit inside the size, the rest black (llama.cpp took the processor's way on
            // 2026-10-19, its #30736): a 16:9 screenshot at 1,024 tokens then has 6 px of black above and below.
            // LAMINA_VISION_LETTERBOX=1 keeps that, for comparisons with such a build.
            const char* lb = std::getenv("LAMINA_VISION_LETTERBOX");
            pp.letterbox = lb != nullptr && std::atoi(lb) != 0;
            size.half_even = !pp.letterbox;
            break;
        }
        case ProjectorKind::inkling2v:
            // a picture keeps its size and is padded to whole merged patches; one whose padded area passes the
            // limit is first resized to fit it
            size.min_pixels = 0;
            pp.pad_to_align = true;
            break;
        case ProjectorKind::hy4:
            // the file's own pixel limits over the type's (the caller's too, as the pull request has it); Lanczos
            size.min_pixels = k.integer("clip.vision.image_min_pixels", false, size.min_pixels);
            size.max_pixels = k.integer("clip.vision.image_max_pixels", false, size.max_pixels);
            pp.filter = Filter::lanczos;
            break;
    }
}

}   // namespace

Projector::~Projector() {
    if (file_ != nullptr) std::fclose(file_);
    if (meta_ != nullptr) ggml_free(meta_);
    if (gguf_ != nullptr) gguf_free(gguf_);
}

void Projector::open(const EncoderParams& p) {
    path_ = p.mmproj;
    gguf_init_params gp = {/*.no_alloc =*/true, /*.ctx =*/&meta_};
    gguf_ = gguf_init_from_file(path_.c_str(), gp);
    if (gguf_ == nullptr) throw std::runtime_error("not a GGUF file that can be read");
    const Keys k{gguf_};
    read_shape(*this, k);
    size_pictures(*this, k, p);

    // where each tensor lies
    const uint64_t data = gguf_get_data_offset(gguf_);
    const int64_t n = gguf_get_n_tensors(gguf_);
    for (int64_t i = 0; i < n; ++i) {
        const char* name = gguf_get_tensor_name(gguf_, i);
        const ggml_tensor* t = ggml_get_tensor(meta_, name);
        if (t == nullptr) continue;
        TensorInfo info;
        info.type = (int) t->type;
        for (int d = 0; d < 4; ++d) info.ne[d] = t->ne[d];
        info.offset = data + gguf_get_tensor_offset(gguf_, i);
        info.bytes = ggml_nbytes(t);
        tensors_.emplace(name, info);
    }
    file_ = ggml_fopen(path_.c_str(), "rb");
    if (file_ == nullptr) throw std::runtime_error("the file cannot be opened");
    read_clips();
    check_tower();
}

void Projector::read_clips() {
    // mtmd's gemma4v products clamp their inputs and outputs where the file has the limits (clipped linears: E2B's
    // and E4B's towers), each a scalar beside its matrix; another type's tower has none mtmd would read
    constexpr std::pair<const char*, float Clip::*> kLimits[] = {{".input_min", &Clip::in_lo},
                                                                 {".input_max", &Clip::in_hi},
                                                                 {".output_min", &Clip::out_lo},
                                                                 {".output_max", &Clip::out_hi}};
    for (const auto& [name, info] : tensors_)
        for (const auto& [suffix, limit] : kLimits) {
            if (!name.ends_with(suffix) || name.starts_with("a.")) continue;   // (the audio tower's: not read)
            if (kind != ProjectorKind::gemma4v)
                throw std::runtime_error("its tower has clipped linears (" + name +
                                         "), which this encoder does not read");
            const std::string weight = name.substr(0, name.size() - std::strlen(suffix)) + ".weight";
            if (find(weight) == nullptr) throw std::runtime_error(name + " limits no matrix of the projector");
            const std::vector<float> v = floats(name);
            if (v.size() != 1) throw std::runtime_error(name + " is not one value");
            clips_[weight].*limit = v[0];
        }
}

void Projector::check_tower() const {
    if (gemma4()) {   // the column's position table, then the row's, each n_side rows of the tower's width
        const TensorInfo* pos = find("v.position_embd.weight");
        if (pos == nullptr || pos->type != GGML_TYPE_F32 || pos->ne[0] != n_embd || pos->ne[1] < 1 || pos->ne[2] != 2)
            throw std::runtime_error("its position tables are not two F32 tables of the tower's width");
    }
    if (kind == ProjectorKind::gemma4v) {   // (the standardization both or neither: E2B's and E4B's have none)
        if (find("mm.input_projection.weight") == nullptr)
            throw std::runtime_error("the projector has no tensor mm.input_projection.weight");
        if ((find("v.std_bias") == nullptr) != (find("v.std_scale") == nullptr))
            throw std::runtime_error("the projector has one of v.std_bias and v.std_scale without the other");
    }

    // what mtmd's tower builder would also apply, and these projectors do not have (Inkling 2's has a class token
    // and scales each block's two outputs; Gemma 4's norms its heads and its two outputs, and gates its FFN)
    const bool inkling = kind == ProjectorKind::inkling2v;
    if ((find("v.class_embd") != nullptr) != inkling)
        throw std::runtime_error(inkling ? "its tower has no class embedding"
                                         : "its tower has a class embedding, which this encoder does not read");
    for (int il = 0; il < n_layer; ++il) {
        const std::string blk = "v.blk." + std::to_string(il) + ".";
        for (const char* scale : {"ls1.weight", "ls2.weight"})
            if ((find(blk + scale) != nullptr) != inkling)
                throw std::runtime_error("its tower has " + std::string(inkling ? "no " : "") + blk + scale +
                                         (inkling ? "" : ", which this encoder does not read"));
        for (const char* other : {"attn_q_norm.weight", "attn_k_norm.weight", "ffn_gate.weight",
                                  "attn_post_norm.weight", "ffn_post_norm.weight"})
            if ((find(blk + other) != nullptr) != gemma4())
                throw std::runtime_error("its tower has " + std::string(gemma4() ? "no " : "") + blk + other +
                                         (gemma4() ? "" : ", which this encoder does not read"));
        if (find("v.deepstack." + std::to_string(il) + ".fc1.weight") != nullptr)
            throw std::runtime_error("its tower has deepstack layers, which the engine's models do not take");
    }
}

const TensorInfo* Projector::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const Clip* Projector::clip(const std::string& weight) const {
    const auto it = clips_.find(weight);
    return it == clips_.end() ? nullptr : &it->second;
}

void Projector::read(const std::string& name, const TensorInfo& info, void* dst) {
    if (seek64(file_, info.offset) != 0 || std::fread(dst, 1, info.bytes, file_) != info.bytes)
        throw std::runtime_error("the file ends inside the tensor " + name);
}

std::vector<float> Projector::floats(const std::string& name) {
    const TensorInfo* info = find(name);
    if (info == nullptr) throw std::runtime_error("the projector has no tensor " + name);
    const int64_t n = info->ne[0] * info->ne[1] * info->ne[2] * info->ne[3];
    std::vector<float> out((size_t) n);
    if (info->type == GGML_TYPE_F32) {
        read(name, *info, out.data());
    } else if (info->type == GGML_TYPE_F16 || info->type == GGML_TYPE_BF16) {
        std::vector<uint16_t> raw((size_t) n);
        read(name, *info, raw.data());
        if (info->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t*) raw.data(), out.data(), n);
        else ggml_bf16_to_fp32_row((const ggml_bf16_t*) raw.data(), out.data(), n);
    } else {
        throw std::runtime_error("the tensor " + name + " is not F32, F16 or BF16");
    }
    return out;
}

// ggml's upscale, GGML_SCALE_MODE_BILINEAR with GGML_SCALE_FLAG_ALIGN_CORNERS, over the table as a picture of
// n_side x n_side cells: the output cell (x, y) reads the table at x / sf0, y / sf1, sf = (out - 1) / (in - 1);
// without the flag at (x + 0.5) / sf0 - 0.5, sf = out / in
std::vector<float> qwen_position_table(const std::vector<float>& table, int n_embd, int n_side, int width, int height,
                                       bool align_corners) {
    std::vector<float> out((size_t) width * height * n_embd);
    if (width == n_side && height == n_side) {
        std::copy(table.begin(), table.begin() + (ptrdiff_t) out.size(), out.begin());
        return out;
    }
    float sf0 = (float) width / n_side;
    float sf1 = (float) height / n_side;
    const float pixel_offset = align_corners ? 0.0f : 0.5f;
    if (align_corners) {
        sf0 = width > 1 && n_side > 1 ? (float) (width - 1) / (n_side - 1) : sf0;
        sf1 = height > 1 && n_side > 1 ? (float) (height - 1) / (n_side - 1) : sf1;
    }
    for (int i1 = 0; i1 < height; i1++) {
        const float y = ((float) i1 + pixel_offset) / sf1 - pixel_offset;
        int64_t y0 = (int64_t) floorf(y);
        int64_t y1 = y0 + 1;
        y0 = std::max(int64_t(0), std::min(y0, (int64_t) n_side - 1));
        y1 = std::max(int64_t(0), std::min(y1, (int64_t) n_side - 1));
        float dy = y - (float) y0;
        dy = std::max(0.0f, std::min(dy, 1.0f));
        for (int i0 = 0; i0 < width; i0++) {
            const float x = ((float) i0 + pixel_offset) / sf0 - pixel_offset;
            int64_t x0 = (int64_t) floorf(x);
            int64_t x1 = x0 + 1;
            x0 = std::max(int64_t(0), std::min(x0, (int64_t) n_side - 1));
            x1 = std::max(int64_t(0), std::min(x1, (int64_t) n_side - 1));
            float dx = x - (float) x0;
            dx = std::max(0.0f, std::min(dx, 1.0f));
            const float* a = &table[((size_t) y0 * n_side + x0) * n_embd];
            const float* b = &table[((size_t) y0 * n_side + x1) * n_embd];
            const float* c = &table[((size_t) y1 * n_side + x0) * n_embd];
            const float* d = &table[((size_t) y1 * n_side + x1) * n_embd];
            float* o = &out[((size_t) i1 * width + i0) * n_embd];
            for (int e = 0; e < n_embd; ++e)
                o[e] = a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
        }
    }
    return out;
}

std::vector<float> hy4_position_table(const std::vector<float>& src, int64_t n_embd, int n_grid, int out_w, int out_h) {
    std::vector<float> dst((size_t) n_embd * out_h * out_w);

    const float sx = (float) (out_w + 0.1f) / (float) n_grid;
    const float sy = (float) (out_h + 0.1f) / (float) n_grid;

    for (int y = 0; y < out_h; ++y) {
        const float fy = ((float) y + 0.5f) / sy - 0.5f;
        int y0 = (int) std::floor(fy);
        int y1 = y0 + 1;
        y0 = std::clamp(y0, 0, n_grid - 1);
        y1 = std::clamp(y1, 0, n_grid - 1);
        float wy1 = std::clamp(fy - (float) y0, 0.0f, 1.0f);
        const float wy0 = 1.0f - wy1;
        for (int x = 0; x < out_w; ++x) {
            const float fx = ((float) x + 0.5f) / sx - 0.5f;
            int x0 = (int) std::floor(fx);
            int x1 = x0 + 1;
            x0 = std::clamp(x0, 0, n_grid - 1);
            x1 = std::clamp(x1, 0, n_grid - 1);
            float wx1 = std::clamp(fx - (float) x0, 0.0f, 1.0f);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const float* s00 = &src[((size_t) y0 * n_grid + x0) * n_embd];
            const float* s01 = &src[((size_t) y0 * n_grid + x1) * n_embd];
            const float* s10 = &src[((size_t) y1 * n_grid + x0) * n_embd];
            const float* s11 = &src[((size_t) y1 * n_grid + x1) * n_embd];
            float* d = &dst[((size_t) y * out_w + x) * n_embd];
            for (int c = 0; c < n_embd; ++c) {
                d[c] = w00 * s00[c] + w01 * s01[c] + w10 * s10[c] + w11 * s11[c];
            }
        }
    }
    return dst;
}

std::vector<float> projector_planes(const Rgb& picture, const ProjectorParams& p, int& tw, int& th) {
    if (p.pad_to_align) return planes_padded(picture, p.size, p.filter, p.mean, p.std, tw, th);
    target_size(picture.w, picture.h, p.size, tw, th);
    if (tw <= 0 || th <= 0 || tw % p.size.align != 0 || th % p.size.align != 0)
        throw std::runtime_error("the picture's size cannot be brought to the projector's grid");
    return planes(fit(picture, tw, th, p.filter, p.letterbox, p.pad), p.mean, p.std);
}

std::vector<float> frame_planes(const ProjectorParams& p, const Rgb& first, const Rgb* second) {
    if (!p.video()) throw std::runtime_error("this model's projector takes no video");
    const int a = p.size.align;
    if (first.w <= 0 || first.h <= 0 || first.w % a != 0 || first.h % a != 0 ||
        first.px.size() != (size_t) first.w * (size_t) first.h * 3)
        throw std::runtime_error("a video frame of " + std::to_string(first.w) + "x" + std::to_string(first.h) +
                                 " is not of whole merged patches of " + std::to_string(a) + " pixels");
    if (second != nullptr && p.kind != ProjectorKind::qwen3vl)
        throw std::runtime_error("this projector takes a video's frames one at a time");
    if (second != nullptr && (second->w != first.w || second->h != first.h || second->px.size() != first.px.size()))
        throw std::runtime_error("a pair of video frames of two sizes");
    return planes(first, p.mean, p.std);
}

}   // namespace lamina::vision
