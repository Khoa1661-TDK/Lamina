// include/lamina/gemma4/pictures.hpp - a prompt chunk's pictures (--vision): where the chunk ends so that none is
// split, and each row's picture row and the last cell it sees.  Header-only and GPU-free.
#pragma once

#include "lamina/program/serve_io.hpp"

#include <algorithm>
#include <cstdint>

namespace lamina::gemma4 {

/// The rows of a prompt chunk of at most T from position pos: fewer where a picture would be split (it starts the next
/// chunk; a picture is no longer than a chunk: picture_fits)
inline int picture_chunk_rows(const lamina::program::ImageCells& ir, int64_t pos, int T) {
    for (const auto& pc : ir.pictures)
        if (pc.cell > pos && pc.cell < pos + T && pc.cell + pc.n > pos + T) return (int) (pc.cell - pos);
    return T;
}

/// The T rows from position pos: each one's picture row in rows[t] (-1: text) and the last cell it sees in sees[t] (its
/// own; a picture's rows see the whole picture, as mtmd decodes it).  Whether a row takes a picture's row.
inline bool picture_rows(const lamina::program::ImageCells& ir, int64_t pos, int T, int32_t* rows, int32_t* sees) {
    bool any = false;
    for (int t = 0; t < T; ++t) {
        rows[t] = ir.row(pos + t);
        sees[t] = (int32_t) (pos + t);
        any = any || rows[t] >= 0;
    }
    for (const auto& pc : ir.pictures)
        for (int64_t p = std::max(pc.cell, pos); p < std::min(pc.cell + pc.n, pos + T); ++p)
            sees[p - pos] = (int32_t) (pc.cell + pc.n - 1);
    return any;
}

}   // namespace lamina::gemma4
