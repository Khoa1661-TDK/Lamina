// include/lamina/core/state_copy.hpp - pieces of the copies an engine makes for the prompt cache (prompt_cache.hpp):
// a range of a layer's cells in kv_range's layout (each KV head's cells in turn), and a prompt end's logits after a
// checkpoint's state.
#pragma once

#include "lamina/core/cuda_host.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lamina::core {

/// Cells [lo, hi) of each of `heads` rows of `cap` cells of `cell` bytes at `dev` (a layer's K or V), to or from
/// `host` in rows of held - lo cells, queued on `st`; `host` moves past them.  false where the copy failed.
inline bool kv_rows_copy(void* dev, size_t heads, size_t cap, size_t cell, int64_t lo, int64_t hi, int64_t held,
                         uint8_t*& host, bool to_host, cudaStream_t st) {
    const size_t w = (size_t) (hi - lo) * cell, mine = (size_t) (held - lo) * cell, row = cap * cell;
    uint8_t* const at = static_cast<uint8_t*>(dev) + (size_t) lo * cell;
    const bool ok =
        w == 0 || soft(to_host ? cudaMemcpy2DAsync(host, mine, at, row, w, heads, cudaMemcpyDeviceToHost, st)
                               : cudaMemcpy2DAsync(at, row, host, mine, w, heads, cudaMemcpyHostToDevice, st));
    host += heads * mine;
    return ok;
}

/// Cells [lo, hi) of each of `rows` rows of `held` cells of `cell` bytes at `copy` (a parked copy in kv_range's layout)
/// into `out`; both move past the rows
inline void kv_rows_pack(const uint8_t*& copy, size_t rows, size_t cell, int64_t lo, int64_t hi, int64_t held,
                         uint8_t*& out) {
    const size_t w = (size_t) (hi - lo) * cell, mine = (size_t) held * cell;
    for (size_t r = 0; r < rows; ++r) std::memcpy(out + r * w, copy + r * mine + (size_t) lo * cell, w);
    out += rows * w;
    copy += rows * mine;
}

/// A checkpoint's prompt-end logits after the engine's own state: kEndLogitsHead bytes, the first int32 1 where the
/// logits follow, then the vocabulary's floats
constexpr size_t kEndLogitsHead = 16;
inline size_t end_logits_bytes(int64_t n_vocab) { return kEndLogitsHead + (size_t) n_vocab * sizeof(float); }
/// The record at `at`: `logits` where they are given and a row of n_vocab, else none
inline void end_logits_out(uint8_t* at, const std::vector<float>* logits, int64_t n_vocab) {
    const int32_t held = logits != nullptr && logits->size() == (size_t) n_vocab ? 1 : 0;
    std::memset(at, 0, kEndLogitsHead);
    std::memcpy(at, &held, sizeof held);
    if (held == 1) std::memcpy(at + kEndLogitsHead, logits->data(), logits->size() * sizeof(float));
}
/// The record at `at`: whether it holds logits, those in `out`
inline bool end_logits_in(const uint8_t* at, int64_t n_vocab, std::vector<float>& out) {
    int32_t held = 0;
    std::memcpy(&held, at, sizeof held);
    if (held != 1) return false;
    out.resize((size_t) n_vocab);
    std::memcpy(out.data(), at + kEndLogitsHead, out.size() * sizeof(float));
    return true;
}

}   // namespace lamina::core
