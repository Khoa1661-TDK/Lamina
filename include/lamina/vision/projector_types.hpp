// include/lamina/vision/projector_types.hpp - the projector types the image encoders read and each one's facts:
// shared by the encoders (projector.hpp) and the server, which checks a file's type before it loads one.
#pragma once

#include <cstddef>
#include <iterator>
#include <string>
#include <string_view>

namespace lamina::vision {

enum class ProjectorKind { qwen3vl, hy4, inkling2v, gemma4v, gemma4uv };

/// A projector type: its name in the file, and what the encoders take from the type rather than the file
struct ProjectorType {
    ProjectorKind kind;
    const char* name;             ///< its clip.projector_type
    bool gelu;                    ///< its blocks are GELU by the type (the others' files say so: clip.use_gelu)
    bool video;                   ///< the encoder takes videos with it (frame_planes)
    int min_tokens, max_tokens;   ///< a picture's tokens where the caller names no limits
};

/// The types, in ProjectorKind's order: qwen3vl_merger (Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Qwen3.8-27B: 8 to
/// 4,096 tokens a picture, transformers' processor), hy_v4_flash (its reference processor's 4 to 4,096, then the file's
/// own pixel limits), inkling2v (Inkling 2 Mini: up to mtmd's 4,096, a picture not resized below them), gemma4v
/// (Gemma 4 E2B, E4B, 26B-A4B and 31B) and gemma4uv (Gemma 4 12B: both its processor's 70 to 280, its max_soft_tokens;
/// the model was trained up to 1,120)
inline constexpr ProjectorType kProjectorTypes[] = {
    {ProjectorKind::qwen3vl, "qwen3vl_merger", false, true, 8, 4096},
    {ProjectorKind::hy4, "hy_v4_flash", false, true, 4, 4096},
    {ProjectorKind::inkling2v, "inkling2v", true, false, 0, 4096},
    {ProjectorKind::gemma4v, "gemma4v", true, false, 70, 280},
    {ProjectorKind::gemma4uv, "gemma4uv", true, false, 70, 280},
};
static_assert(std::size(kProjectorTypes) == (size_t) ProjectorKind::gemma4uv + 1 && [] {
    for (size_t i = 0; i < std::size(kProjectorTypes); ++i)
        if ((size_t) kProjectorTypes[i].kind != i) return false;
    return true;
}());

/// the keys a file names its type under, the first one found
inline constexpr const char* kProjectorTypeKeys[] = {"clip.projector_type", "clip.vision.projector_type"};

constexpr const ProjectorType& projector_type(ProjectorKind k) { return kProjectorTypes[(size_t) k]; }

/// the type named `name`; nullptr for one the encoders do not read
constexpr const ProjectorType* projector_type_named(std::string_view name) {
    for (const ProjectorType& t : kProjectorTypes)
        if (name == t.name) return &t;
    return nullptr;
}

/// the types' names in words: "qwen3vl_merger, hy_v4_flash, ... and gemma4uv"
inline std::string projector_types_text() {
    std::string out;
    const size_t n = std::size(kProjectorTypes);
    for (size_t i = 0; i < n; ++i)
        out += (i == 0 ? "" : i + 1 == n ? " and " : ", ") + std::string(kProjectorTypes[i].name);
    return out;
}

}   // namespace lamina::vision
