// include/lamina/artifact/block_name.hpp - a layer's tensor names in a GGUF, "blk.<layer>.<suffix>" (llama.cpp's):
// built from a layer and a suffix, and taken apart.
#pragma once

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>

namespace lamina {

/// "blk.<layer>."
inline std::string block_prefix(int64_t layer) { return "blk." + std::to_string(layer) + "."; }

/// "blk.<layer>.<suffix>"
inline std::string block_name(int64_t layer, std::string_view suffix) {
    return block_prefix(layer) + std::string(suffix);
}

/// The layer of a "blk.<digits>.<rest>" name (`rest`, where given, set to what follows the digits' dot), else -1
inline int64_t block_layer(std::string_view name, std::string_view* rest = nullptr) {
    constexpr std::string_view kPrefix = "blk.";
    if (name.substr(0, kPrefix.size()) != kPrefix) return -1;
    const char* const end = name.data() + name.size();
    const char* const digits = name.data() + kPrefix.size();
    int64_t layer = -1;
    const auto [dot, ec] = std::from_chars(digits, end, layer);
    if (ec != std::errc() || layer < 0 || dot == end || *dot != '.') return -1;
    if (rest != nullptr) *rest = std::string_view(dot + 1, (size_t) (end - dot - 1));
    return layer;
}

}   // namespace lamina
