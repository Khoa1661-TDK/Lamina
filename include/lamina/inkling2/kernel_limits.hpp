// include/lamina/inkling2/kernel_limits.hpp - what Inkling 2's kernels take of a model's geometry (the sizes they are
// built for: kernel_sizes.hpp): the engine's load and lamina check refuse a model past them alike.
#pragma once

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/inkling2/kernel_sizes.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cstdint>
#include <string>

namespace lamina::inkling2 {

/// "" or the first limit of the kernels that `g` passes
inline std::string kernel_limits(const Geometry& g) {
    namespace k = sizes;
    auto no = [](const std::string& what) { return "Inkling 2's path does not run " + what; };
    if (g.head_dim != k::kHeadDim)
        return no("a head of " + std::to_string(g.head_dim) + " values (its kernels take 128)");
    if (g.n_head / g.n_head_kv > k::kQH) return no("more than 4 query heads a K/V head");
    if (g.n_rel > k::kRelMax) return no("a distance bias of more than 32 values a head");
    if (g.n_head > k::kRingHeads || g.n_head * g.n_rel > k::kRingRs) return no("that many heads");
    if (g.n_expert > k::kExpertMax || g.top_k * k::kMaxT > k::kTB) return no("that many experts a layer or a token");
    if (g.n_pass > 1 && (g.gate_rank > k::kRankMax || g.gate_rank % 16 != 0)) return no("a loop gate of that rank");
    if ((g.n_layers + g.res_block - 1) / g.res_block > k::kBlk) return no("more than 4 blocks of layers");
    if (g.n_embd % 256 != 0 || g.q_width() % 256 != 0) return no("rows that are no multiple of 256 values");
    if (g.n_embd > 4 * k::kWide) return no("rows of more than 4,096 values");
    if (g.rel_extent % k::kTcCells != 0 || g.n_swa % k::kTcCells != 0)
        return no("a window or a table of distances that is no multiple of 32 cells");
    return {};
}

/// Why the path's matrix kernels do not read `t` (named `name`) as a matrix [n_in, rows]: they take BF16 of even rows
/// and the formats native_mmvq or iq_mmvq reads, whose rows fill its bytes; empty when they do.  The file check and
/// the load (inkling2_load.cpp) hold a matrix to it.
inline std::string matrix_problem(const std::string& name, const TensorInfo& t) {
    const int type = (int) t.type, n_in = (int) t.shape[0];
    const uint64_t rows = t.rows();
    const bool takes = type == GgmlType::BF16 ? n_in % 2 == 0
                                              : (kernels::native_mmvq_supported(type) || kernels::iq_supported(type)) &&
                                                    kernels::iq_row_bytes(type, n_in) * rows == tensor_payload_bytes(t);
    return takes ? std::string()
                 : name + " is " + t.type_name() + " with rows of " + std::to_string(n_in) +
                       " values, which this path's kernels do not read";
}

}   // namespace lamina::inkling2
