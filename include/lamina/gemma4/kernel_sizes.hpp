// include/lamina/gemma4/kernel_sizes.hpp - the sizes Gemma 4's kernels are built for (src/gemma4/gemma4_kernels.cuh
// and gemma4_fa.cuh take their constants from here), host code's too: a model's geometry is checked against them
// where no CUDA header is read (kernel_limits.hpp).
#pragma once

#include "lamina/kernels/hd.hpp"
#include "lamina/kernels/native_mmvq.hpp"

namespace lamina::gemma4::sizes {

inline constexpr int kMaxT = lamina::kernels::kMmvqMaxCols;   // rows a decode or verify forward takes at most
inline constexpr int kHeadNarrow = 256, kHeadWide = 512;      // the heads' widths the attention kernels are built for
inline constexpr int kMaxExperts = 256;                       // the router's experts at most
inline constexpr int kMaxPicks = 16;                          // its picks at most
inline constexpr int kWindowPicks = 64;   // a window's picks (rows x picks) at most: group_rank's block
inline constexpr int kFaWarps = 8;        // the prompt attention's warps a block
inline constexpr int kFaWarpDims = 256;   // a warp's dims of its rows (a 512-wide head's two halves: two warps)

/// The prompt attention's query rows a block, at most a K/V head's query heads
LAMINA_HD constexpr int fa_rows(int hd) { return kFaWarps / (hd / kFaWarpDims) * 16; }

}   // namespace lamina::gemma4::sizes
