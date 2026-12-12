// include/lamina/gemma4/kernel_limits.hpp - what Gemma 4's kernels take of a model's and a drafter's geometry (the
// sizes they are built for: kernel_sizes.hpp): the engine's load and lamina check refuse a file past them alike.
#pragma once

#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/kernel_sizes.hpp"

#include <algorithm>
#include <string>

namespace lamina::gemma4 {

namespace detail {
inline std::string not_run(const std::string& what, const std::string& takes) {
    return "Gemma 4's path does not run " + what + " (its kernels take " + takes + ")";
}
}   // namespace detail

/// "" or the first limit of the attention kernels that heads `h` (a model's or a drafter's) pass
inline std::string head_limits(const Heads& h) {
    namespace k = sizes;
    using std::to_string;
    for (const int64_t hd : {h.dim_full, h.dim_swa})
        if (hd != k::kHeadNarrow && hd != k::kHeadWide)
            return detail::not_run("heads of " + to_string(hd) + " values",
                                   to_string(k::kHeadNarrow) + " or " + to_string(k::kHeadWide));
    for (size_t l = 0; l < h.n_head_kv.size(); ++l)
        if (const int64_t hd = h.head_dim((int64_t) l), q = h.n_head / h.n_head_kv[l]; q > k::fa_rows((int) hd))
            return detail::not_run(to_string(q) + " query heads a K/V head of " + to_string(hd) + " values",
                                   "at most " + to_string(k::fa_rows((int) hd)));
    return {};
}

/// "" or the first limit of the kernels that model `g` passes
inline std::string kernel_limits(const Geometry& g) {
    namespace k = sizes;
    using std::to_string;
    if (std::string e = head_limits(g); !e.empty()) return e;
    if (g.moe() && (g.n_expert > k::kMaxExperts || g.top_k > k::kMaxPicks || g.top_k * k::kMaxT > k::kWindowPicks))
        return detail::not_run(to_string(g.n_expert) + " experts a layer, " + to_string(g.top_k) + " a token",
                               "at most " + to_string(k::kMaxExperts) + ", " +
                                   to_string(std::min(k::kMaxPicks, k::kWindowPicks / k::kMaxT)));
    return {};
}

}   // namespace lamina::gemma4
