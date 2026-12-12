// src/inkling2/inkling2_load.cpp - Inkling 2's model read from its file (inkling2_model.hpp): the dense weights on
// their card in their GGUF blocks, the experts as native blobs in slots on the card or in RAM by the ranking, a layer
// split's card; the drafter (DSpark) from a dspark GGUF or the checkpoint's mtp.safetensors; the sizes the engine
// shares.
#include "inkling2_model.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/safetensors.hpp"
#include "lamina/inkling2/kernel_limits.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/serve_io.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <thread>

namespace lamina::inkling2 {

namespace MMQ = lamina::prefill::mmq;
using lamina::GgmlType;
using lamina::kGiB;
using lamina::kMiB;
using lamina::kQ8_0Bytes;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)
using lamina::core::dalloc;
using lamina::core::Fatal;
using lamina::core::hmalloc;
using lamina::core::OnDevice;
using lamina::core::soft;

int64_t ring_cells(const Geometry& g) { return (g.n_swa + kMaxT + kRingSub - 1) / kRingSub * kRingSub; }

uint64_t mark_bytes(const Geometry& g, bool q8) {
    return (uint64_t) kMarkRings * 2 * (uint64_t) ring_cells(g) * (uint64_t) g.cell_bytes(q8) +
           (uint64_t) kMaxMarks * (uint64_t) (g.n_conv - 1) * (uint64_t) g.conv_channels() * 4;
}

ArenaPages::~ArenaPages() {
    for (uint8_t* p : pieces) (void) cudaHostUnregister(p);
    (void) cudaGetLastError();
    if (locked > 0) lamina::platform::unlock_resident(base + pinned, locked);
    if (base != nullptr) lamina::platform::release_pageable(base, bytes);
}

bool ArenaPages::make(const std::vector<uint64_t>& layer_bytes, uint64_t pin_most) {
    uint64_t n = 0;
    for (const uint64_t b : layer_bytes) n += b;
    base = (uint8_t*) lamina::platform::reserve_pageable(n);
    if (base == nullptr) return false;
    bytes = n;
    if (!lamina::platform::keep_from_children(base, n))   // (fork() would copy registered pages at once)
        lamina::platform::notice("madvise(MADV_DONTFORK) refused for the experts' RAM: a program started after the "
                                 "load (nvidia-smi, an MCP server) takes a copy of it");
    constexpr uint64_t kPiece = 256ull << 20;
    for (size_t l = 0; l < layer_bytes.size();) {
        uint64_t len = 0;   // whole layers, kPiece or more
        while (l < layer_bytes.size() && (len < kPiece || layer_bytes[l] == 0)) len += layer_bytes[l++];
        if (len == 0) break;
        if (pinned + len > pin_most ||
            cudaHostRegister(base + pinned, (size_t) len, cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        pieces.push_back(base + pinned);
        pinned += len;
    }
    if (pinned < n) {
        const lamina::platform::LockResult lr = lamina::platform::lock_resident(base + pinned, n - pinned);
        lamina::platform::say_not_locked(lr, n - pinned, "the experts past those the driver pinned");
        locked = lr.locked_bytes;
    }
    return true;
}

int64_t slot_chunks(const Layer& L, int n) {
    const uint64_t G = lamina::core::vmm_granularity();
    return n > 0 ? (int64_t) (((uint64_t) n * L.stride + kWeightPad + G - 1) / G) : 0;
}

namespace {

struct Loader : lamina::core::GgufLoader {   // (the shared loader; this path's matrices in their GGUF blocks)
    using GgufLoader::GgufLoader;
    /// a matrix [n_in, n_out] in its GGUF blocks on the device: a format native_mmvq or iq_mmvq reads, or BF16
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = find(name);
        Mat m;
        m.type = (int) t->type;
        m.n_in = (int) t->shape[0];
        uint64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= t->shape[i];
        m.n_out = (int) rows;
        if (const std::string e = lamina::inkling2::matrix_problem(name, *t); !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            throw Fatal{1};
        }
        m.d = device_bytes(name);
        return m;
    }
    /// a tensor's values as floats, whatever its format (core/ggml_floats.hpp: ggml's dequantizers)
    std::vector<float> floats(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        const uint8_t* src = host(name, &t);
        std::vector<float> h((size_t) t->elements());
        if (!lamina::core::read_floats(t->type, src, h.size(), h.data())) {
            std::fprintf(stderr, "lamina: %s is %s, which has no dequantizer here\n", name.c_str(), t->type_name());
            throw Fatal{1};
        }
        return h;
    }
    const float* f32(const std::string& name) { return arena.floats(floats(name)); }
};

}   // namespace

bool load(const std::string& path, Model& m, const LoadOpts& o, std::string& err) {
    const int threads = o.threads;
    const bool file_cache = o.file_cache;
    const size_t reserve = o.reserve;
    const auto t0 = Clock::now();
    const lamina::GgufModel gm = lamina::GgufModel::open(path);
    // what the file must hold for this path (lamina check says the same of it)
    if (std::string e = lamina::core::inkling2_file_problem(gm); !e.empty()) {
        err = e;
        return false;
    }
    if (std::string e = lamina::inkling2::read_geometry(gm.meta(), m.g); !e.empty()) {
        err = e;
        return false;
    }
    const Geometry& g = m.g;
    m.eos = gm.meta().eos_id();
    if (const lamina::MetaValue* v = gm.meta().get(g.arch + ".context_length"); v && v->is_num() && v->u > 0)
        m.trained_ctx = (int64_t) v->u;
    {
        const char* const starts[4] = {"<|message_user|>", "<|message_model|>", "<|message_system|>",
                                       "<|message_tool|>"};
        for (int i = 0; i < 4; ++i)
            m.msg_start[i] = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", starts[i]);
        m.end_message = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", "<|end_message|>");
    }
    m.image_pad = (int32_t) lamina::inkling2::image_pad_token(gm.meta());
    const int64_t N = g.n_embd, E = g.n_expert;

    // the experts' layouts, and whether the model fits the GPU: the dense weights, every expert, the window visits'
    // cells and the rows' buffers (the full visits' cells take what is left)
    m.layers.resize((size_t) g.n_layers);
    uint64_t dense = 0, experts = 0, stage_max = 0;
    for (size_t s = 0; s < gm.size(); ++s)
        for (const lamina::TensorInfo& t : gm.shard(s).tensors())
            if (t.name.find("_exps.weight") == std::string::npos && t.name != "token_embd.weight")
                dense += lamina::tensor_payload_bytes(t) + kWeightPad;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        Layer& y = m.layers[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        const lamina::TensorInfo* tg = gm.find(p + "ffn_gate_up_exps.weight");
        const lamina::TensorInfo* td = gm.find(p + "ffn_down_exps.weight");
        // (a format the expert kernels read at this geometry, E blobs of the layout's rows: inkling2_file_problem)
        y.gl = K::native_expert_layout((int) tg->type, (int) td->type, N, g.n_ff);
        y.gl.act = K::ExpertAct::inkling;
        y.gl.act_beta = g.situ_beta;
        y.gl.act_lbeta = g.situ_lbeta;
        const bool scaled = gm.find(p + "ffn_gate_up_exps.scale") || gm.find(p + "ffn_down_exps.scale");
        // A prompt chunk's MMQ reads past the down matrix's last row (its steps of 256 values against rows of n_ff,
        // meeting zero activations): zeros follow the matrix for as far as it reads, the scales after them.  It walks
        // from one expert's matrix to the next in the format's blocks: a blob apart is whole blocks of both formats.
        // How far it reads is the card's (FP4 rows on an RTX 50: steps of 512 values): the most of the cards that
        // may run the layer, this one and a split's.
        size_t over = 0;
        if (MMQ::built() && MMQ::supported((int) td->type)) {
            over = MMQ::tab_overread((int) td->type, g.n_ff);
            std::vector<int> devs = o.split_cands;
            devs.push_back(o.sat_dev);
            devs.push_back(o.split_try);
            for (const int dev : devs)
                if (dev >= 0) {
                    const OnDevice dv(dev);
                    over = std::max(over, MMQ::tab_overread((int) td->type, g.n_ff));
                }
        }
        y.gl.scale_off = scaled ? (y.gl.bytes + over + 7) / 8 * 8 : 0;
        y.gl.x_il = K::native_expert_il(y.gl);   // (a decode forward's image of the MoE's input follows it)
        y.stride = lamina::core::expert_stride((int) tg->type, (int) td->type,
                                               scaled ? y.gl.scale_off + 8 : y.gl.bytes + over, 8);
        experts += (uint64_t) E * y.stride + kWeightPad;
        stage_max = std::max<uint64_t>(stage_max, (uint64_t) E * y.stride);
    }
    const double dense_gib = (double) dense / (double) (1ull << 30),
                 expert_gib = (double) experts / (double) (1ull << 30);
    uint64_t sat_bytes = 0, twin_bytes = 0;   // a split's weights on its card, and the looped layers' second copy here
    double sat_gib = 0, twin_gib = 0;
    std::string ranking;                          // what the ranking is, for the log
    const int64_t loop_n = g.n_pass * g.core();   // (the loop's applications: none where the layers run once)
    const int64_t back = std::min<int64_t>(o.sat_back, std::max<int64_t>(0, loop_n - 1));
    if (o.sat_back > 0 && loop_n == 0)
        std::fprintf(stderr, "lamina: --layer-split-back: this model's layers run once a token: left out\n");
    if (o.sat_dev >= 0) {
        const bool whole = o.sat_lo <= g.loop_start && o.sat_hi >= g.loop_end - 1;
        const bool none = o.sat_hi < g.loop_start || o.sat_lo >= g.loop_end;
        if (o.sat_lo < 1 || o.sat_hi > g.n_layers - 2 || o.sat_lo > o.sat_hi || (g.n_pass > 1 && !whole && !none)) {
            err = "--layer-split: layers A-B among 1 .. " + std::to_string(g.n_layers - 2) +
                  ", with the looped layers " + std::to_string(g.loop_start) + "-" + std::to_string(g.loop_end - 1) +
                  " all among them or none";
            return false;
        }
        if (back > 0 && o.sat_hi != g.loop_end - 1) {
            err =
                "--layer-split-back: a split whose layers end with the loop's last, " + std::to_string(g.loop_end - 1);
            return false;
        }
        m.sat_dev = o.sat_dev;
        m.sat_lo = o.sat_lo;
        m.sat_hi = o.sat_hi;
    }
    m.sat_back = back;
    auto layer_weights = [&](bool twin) {   // the weights of m's split (twin: of the layers this card has too)
        auto in = [&](int64_t l) { return twin ? m.twin_layer(l) : m.on_sat(l); };
        uint64_t n = 0;
        for (size_t s = 0; s < gm.size(); ++s)
            for (const lamina::TensorInfo& t : gm.shard(s).tensors())
                if (t.name.rfind("blk.", 0) == 0 && t.name.find("_exps.weight") == std::string::npos &&
                    in(std::atoll(t.name.c_str() + 4)))
                    n += lamina::tensor_payload_bytes(t) + kWeightPad;
        for (int64_t l = 0; l < g.n_layers; ++l)
            if (in(l)) n += (uint64_t) E * m.layers[(size_t) l].stride + kWeightPad;
        return n;
    };
    auto split_weights = [&] {
        sat_bytes = layer_weights(false);
        twin_bytes = layer_weights(true);
        m.sat_bytes = sat_bytes;
        m.twin_bytes = twin_bytes;
        sat_gib = (double) sat_bytes / (double) (1ull << 30);
        twin_gib = (double) twin_bytes / (double) (1ull << 30);
    };
    if (m.sat_dev >= 0) split_weights();
    // The experts' place.  A card that holds the dense weights, every expert and what a context takes beside them -
    // its cells (the floor's; those of the context asked for where this card alone holds it), the window rings, the
    // rows of the decode and of a chunk at its fewest - has them all, each in its own slot.  Else they are in RAM
    // and the card has the ranking's first.
    std::vector<int> fixed((size_t) g.n_layers, 0);   // (a layer's experts that VRAM alone holds)
    {
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        const double gib = (double) (1ull << 30);
        const uint64_t cell = (uint64_t) g.cell_bytes(o.q8);
        const uint64_t per_pos = (uint64_t) g.n_full_visits() * 2 * cell;
        const int64_t trained = m.trained_ctx;
        const uint64_t ring = (uint64_t) (g.n_visits() - g.n_full_visits()) * 2 * cell * (uint64_t) ring_cells(g);
        const uint64_t beside =
            (o.cache ? 2 * ring + mark_bytes(g, o.q8) : ring) + (o.prefill > 0 ? 230ull << 20 : 0) + (96ull << 20);
        auto least_with = [&](bool cards) {   // (the fewest cells a card holds: with cards after it a few units)
            return cards ? 4 * kGrow : o.max_ctx > 0 ? std::min(o.max_ctx, kContextFloor) : kContextFloor;
        };
        const int64_t least = least_with(o.cell_cards);
        int64_t asked = o.max_ctx > 0 && !o.cell_cards ? std::min(o.max_ctx, trained) : least;
        m.expert_cap = o.expert_vram;
        int64_t full_sat = 0;   // the full visits a split runs on its card
        uint64_t per_main = 0;
        bool all = false;
        auto fit = [&] {   // whether this card holds its share (with a split: less its layers and their cells)
            full_sat = 0;
            for (int64_t v = 0; v < g.n_visits(); ++v) full_sat += g.full(g.visit_layer(v)) && m.sat_visit(v);
            per_main = per_pos - (uint64_t) full_sat * 2 * cell;
            all = dense + experts - sat_bytes + twin_bytes + (uint64_t) asked * per_main + beside + reserve <= fr &&
                  (o.expert_vram == 0 || o.expert_vram >= experts);
        };
        uint64_t sat_res = o.sat_reserve;   // (the split's card's VRAM left free: each candidate's own)
        auto there = [&](size_t& fs) {      // whether the split's card holds its own
            const OnDevice dv(m.sat_dev);
            size_t ts = 0;
            CK(lamina::core::device_mem_info(&fs, &ts));
            return sat_bytes + (uint64_t) asked * (uint64_t) full_sat * 2 * cell + beside + sat_res <= fs;
        };
        // (a split's cards: each its layers and its share of the fewest cells; the context is theirs together - the
        // fuller one takes the other's older cells - and that of the cards after them)
        const int64_t split_least = least_with(o.more_cards);
        if (m.sat_dev >= 0) asked = split_least;
        fit();
        std::vector<int> cands = o.split_cands;
        std::vector<uint64_t> cand_res = o.split_reserves;
        if (cands.empty() && o.split_try >= 0) {
            cands.push_back(o.split_try);
            cand_res.push_back(o.sat_reserve);
        }
        const bool may_split = g.n_pass > 1 && g.loop_start >= 1 && g.loop_end <= g.n_layers - 1;   // (the first and
                                                                                                    // the last layer
                                                                                                    // here)
        for (size_t ci = 0; ci < cands.size() && !all && m.sat_dev < 0 && may_split && o.expert_vram == 0; ++ci) {
            sat_res = ci < cand_res.size() ? cand_res[ci] : o.sat_reserve;
            // The layers over two cards before experts in RAM: where this card would keep under 80% of the experts
            // beside its cells, the looped layers go to the next card if both then hold their shares, and between
            // them (or with the cards after them) the cells of a context that was asked for.
            const uint64_t rest = dense + (uint64_t) asked * per_pos + beside + reserve;
            const double share = fr > rest ? (double) (fr - rest) / (double) experts : 0.0;
            if (share < 0.8) {
                const int64_t with_cards = asked;
                asked = split_least;
                m.sat_dev = cands[ci];
                m.sat_lo = (int) g.loop_start;
                m.sat_hi = (int) g.loop_end - 1;
                split_weights();
                fit();
                size_t fs = 0;
                bool takes = all && there(fs);
                if (takes && o.max_ctx > 0 && !o.more_cards) {   // (what the two have free past their
                                                                 // layers, a chunk's growth apart)
                    const uint64_t here = dense + experts - sat_bytes + twin_bytes + beside + reserve,
                                   its = sat_bytes + beside + sat_res;
                    const uint64_t joint = (fr > here ? fr - here : 0) + (fs > its ? fs - its : 0);
                    takes = joint >= (uint64_t) std::min(o.max_ctx, trained) * per_pos +
                                         (o.prefill > 0 ? 3ull << 30 : 512ull << 20);
                }
                if (takes) {
                    std::fprintf(
                        stderr,
                        "lamina: this GPU would keep %.0f%% of the experts beside the cells of %lld tokens: the "
                        "looped layers run on GPU %d instead (a card's layers=A-B sets a split, --layer-split 0 keeps "
                        "the experts in RAM)\n",
                        100.0 * share, (long long) with_cards, m.sat_dev);
                    m.sat_reserve = sat_res;
                } else {
                    m.sat_dev = -1;
                    sat_bytes = twin_bytes = 0;
                    m.sat_bytes = m.twin_bytes = 0;   // (the Model keeps the loader's decision)
                    asked = with_cards;
                    fit();
                }
            }
        }
        if (m.sat_dev >= 0) {   // each card holds its layers and its cells, or the start says which does not
            if (o.expert_vram > 0 && o.expert_vram < experts) {
                char b[256];
                std::snprintf(b, sizeof b,
                              "--layer-split keeps every expert on the cards: --expert-cache under their %.2f "
                              "GiB does not go with it",
                              expert_gib);
                err = b;
                return false;
            }
            size_t fs = 0;
            const bool held = there(fs);
            if (!all || !held) {
                char b[512];
                std::snprintf(b, sizeof b,
                              "--layer-split: %s holds its layers with the cells of %lld tokens (%.2f GiB of "
                              "weights, %.2f GiB of VRAM free)",
                              !all ? "the first card no more" : "the split's card no more", (long long) asked,
                              !all ? dense_gib + expert_gib - sat_gib + twin_gib : sat_gib,
                              (double) (!all ? fr : fs) / gib);
                err = b;
                return false;
            }
        }
        if (!all) {
            if (!lamina::core::vmm_available()) {
                char b[512];
                std::snprintf(
                    b, sizeof b,
                    "the model's %.2f GiB of dense weights and %.2f GiB of experts, with the cells of "
                    "%lld tokens and the %.1f GiB left free, pass this GPU's %.2f GiB of free VRAM, and experts in "
                    "RAM need CUDA's virtual memory, which this driver does not have",
                    dense_gib, expert_gib, (long long) asked, (double) reserve / gib, (double) fr / gib);
                err = b;
                return false;
            }
            // the ranking: the profile's, the pairs it leaves out after it in their order; a layer the CPU has no
            // kernels for first of all (VRAM alone holds its experts)
            int64_t slots = 0;
            std::string perr;
            ranking = o.profile.empty() ? "the built-in ranking" : o.profile;
            m.ranking_given = !o.profile.empty();
            if (!lamina::core::read_expert_profile(o.profile.empty() ? lamina::core::kBuiltinExpertProfile : o.profile,
                                                   g.n_layers, E, m.ranked, slots, perr)) {
                if (!o.profile.empty()) {
                    err = perr;
                    return false;
                }
                std::fprintf(stderr,
                             "lamina: no ranking of this model's experts is built in (%s): they are placed in "
                             "their layers' order (--expert-profile FILE names a ranking)\n",
                             perr.c_str());
                m.ranked.clear();
                ranking = "no ranking";
            }
            std::vector<char> seen((size_t) (g.n_layers * E), 0), cpu_ok((size_t) g.n_layers, 1);
            {
                std::vector<std::pair<int32_t, int32_t>> r;
                for (const auto& [l, e] : m.ranked)
                    if (l >= 0 && l < g.n_layers && e >= 0 && e < E && !seen[(size_t) (l * E + e)]) {
                        seen[(size_t) (l * E + e)] = 1;
                        r.emplace_back(l, e);
                    }
                for (int64_t e = 0; e < E; ++e)
                    for (int64_t l = 0; l < g.n_layers; ++l)
                        if (!seen[(size_t) (l * E + e)]) r.emplace_back((int32_t) l, (int32_t) e);
                int64_t n_must = 0;
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    Layer& y = m.layers[(size_t) l];
                    std::string why;
                    cpu_ok[(size_t) l] = C::native_fmt(y.gl.gu_type, y.gl.d_type, N, g.n_ff, y.fmt, why) ? 1 : 0;
                    if (!cpu_ok[(size_t) l]) {
                        std::fprintf(stderr, "lamina: layer %lld's experts stay in VRAM (%s)\n", (long long) l,
                                     why.c_str());
                        n_must += E;
                    }
                    y.fmt.act = K::ExpertAct::inkling;
                    y.fmt.act_beta = g.situ_beta;
                    y.fmt.act_lbeta = g.situ_lbeta;
                    y.fmt.scale_off = y.gl.scale_off;
                }
                std::stable_partition(r.begin(), r.end(), [&](const auto& le) { return !cpu_ok[(size_t) le.first]; });
                m.ranked = std::move(r);
                m.n_fixed = n_must;
            }
            // RAM: the experts from the ranking's end, as many as it holds above what it leaves free and what the
            // load takes beside them: the embedding table, and the dense tensors' read-ahead, then the experts'
            // stage (the one gone before the other comes)
            uint64_t avail = 0;
            const bool known = lamina::platform::available_ram(avail);
            const lamina::TensorInfo* te = gm.find("token_embd.weight");
            const uint64_t ram_beside = (te ? lamina::tensor_payload_bytes(*te) : 0) + std::max(dense, stage_max);
            const uint64_t ram = !known                               ? UINT64_MAX
                                 : avail > o.ram_reserve + ram_beside ? avail - o.ram_reserve - ram_beside
                                                                      : 0;
            int64_t a0 = (int64_t) m.ranked.size();
            while (a0 > m.n_fixed) {
                const uint64_t b = m.layers[(size_t) m.ranked[(size_t) (a0 - 1)].first].stride;
                if (m.arena_bytes + b > ram) break;
                m.arena_bytes += b;
                --a0;
            }
            m.n_fixed = a0;
            for (int64_t r = 0; r < a0; ++r) ++fixed[(size_t) m.ranked[(size_t) r].first];
            const uint64_t G = lamina::core::vmm_granularity();
            uint64_t fixed_bytes = 0;   // (the VRAM of the experts RAM has no room for)
            for (int64_t l = 0; l < g.n_layers; ++l)
                fixed_bytes += (uint64_t) slot_chunks(m.layers[(size_t) l], fixed[(size_t) l]) * G;
            if (dense + fixed_bytes + (uint64_t) least * per_pos + beside + reserve > fr ||
                (o.expert_vram > 0 && fixed_bytes > o.expert_vram)) {
                char b[640];
                std::snprintf(
                    b, sizeof b,
                    "the model's %.2f GiB of experts fit neither this GPU nor the RAM: beside the %.2f "
                    "GiB of dense weights, the cells of %lld tokens and the %.1f GiB left free the GPU's %.2f GiB of "
                    "free VRAM%s hold under the %.2f GiB of them that the RAM has no room for (%.1f GiB available, "
                    "%.1f GiB of it left free: --ram-reserve-mib, %.1f GiB for the load's other buffers).  A smaller "
                    "quant of the model fits",
                    expert_gib, dense_gib, (long long) least, (double) reserve / gib, (double) fr / gib,
                    o.expert_vram > 0 ? " (and --expert-cache)" : "", (double) fixed_bytes / gib, (double) avail / gib,
                    (double) o.ram_reserve / gib, (double) ram_beside / gib);
                err = b;
                return false;
            }
            m.in_ram = true;
            if (m.arena_bytes > 0) {
                // pinned in one piece, else in pieces as far as the driver allows (a 21K-token prompt of Inkling 2
                // Mini's with 13 GiB of experts in RAM: 2,452 tok/s pinned, 1,932 pageable).  LAMINA_INK_ARENA_PIN_MIB
                // (tests): the pieces at once, at most that many MiB pinned
                const char* most = std::getenv("LAMINA_INK_ARENA_PIN_MIB");
                if (most != nullptr || !soft(hmalloc(&m.arena, m.arena_bytes, cudaHostAllocPortable))) {
                    std::vector<uint64_t> layer_bytes((size_t) g.n_layers);   // (the fill's order below)
                    for (int64_t l = 0; l < g.n_layers; ++l)
                        layer_bytes[(size_t) l] =
                            (uint64_t) (g.n_expert - fixed[(size_t) l]) * m.layers[(size_t) l].stride;
                    m.arena_pages = std::make_unique<ArenaPages>();
                    if (!m.arena_pages->make(layer_bytes, most != nullptr
                                                              ? (uint64_t) std::max(0LL, std::atoll(most)) << 20
                                                              : UINT64_MAX)) {
                        err = "no memory for the experts in RAM";
                        return false;
                    }
                    m.arena = m.arena_pages->base;
                }
            }
        }
    }

    Loader L(gm, m.weights);
    // the reader's pieces (platform::kCachedPiece through the OS file cache)
    const uint64_t read_piece = file_cache ? lamina::platform::kCachedPiece : lamina::platform::kUncachedPiece;
    if (!L.read_ahead(
            [](const std::string& n) {
                return n.find("_exps.weight") == std::string::npos && n != "token_embd.weight";
            },
            threads, !file_cache, err))
        return false;
    {   // the embedding table: host memory, its rows dequantized as tokens come
        size_t s = 0;
        const lamina::TensorInfo* te = L.find("token_embd.weight", &s);
        const uint64_t n = lamina::tensor_payload_bytes(*te);   // (a type ggml dequantizes: inkling2_file_problem)
        m.embd_type = (int) te->type;
        m.embd_row = (size_t) (n / (uint64_t) g.n_vocab_padded);
        m.embd.reset(new (std::nothrow) uint8_t[n]);
        if (!m.embd) {
            err = "no memory for the embedding table";
            return false;
        }
        uint8_t* b = m.embd.get();
        const std::vector<lamina::platform::SliceRun> run{
            {gm.shard(s).path(), gm.shard(s).data_start() + te->offset, n, 0, n, 1, 0}};
        if (!lamina::platform::read_slices(run, threads, !file_cache, read_piece, [b](int) { return b; }, err))
            return false;
        m.tok_norm = L.floats("token_embd_norm.weight");
    }
    m.out_norm = L.f32("output_norm.weight");
    m.out_query = L.f32("output_res_query.weight");
    m.head = L.mat("output.weight");
    m.head.n_out = (int) g.n_vocab;   // the padded rows are not computed

    // (a looped layer's second copy, on this card, where it runs some of the layer's visits: --layer-split-back)
    const bool twins = m.sat_dev >= 0 && m.sat_back > 0;
    int here_dev = 0;
    CK(cudaGetDevice(&here_dev));
    if (twins) m.twin.resize((size_t) g.n_layers);
    auto dense_of = [&](Layer& y, int64_t l) {   // (on the current card)
        const std::string p = "blk." + std::to_string(l) + ".";
        y.il = (int) l;
        y.full = g.full(l);
        y.looped = g.looped(l);
        y.first = l % g.res_block == 0;
        y.nq = l == 0 ? 0 : y.full ? 3 : 1;
        y.ext = (int) (y.full ? g.rel_extent : g.n_swa);
        y.wq = L.mat(p + "attn_q.weight");
        y.wk = L.mat(p + "attn_k.weight");
        y.wv = L.mat(p + "attn_v.weight");
        y.wrel = L.mat(p + "attn_rel.weight");
        y.wgate = L.mat(p + "attn_gate.weight");
        y.wo = L.mat(p + "attn_output.weight");
        y.sink = L.f32(p + "attn_sink_proj.weight");
        y.q_scale = L.f32(p + "attn_q_clip.weight");
        y.rel_scale = L.f32(p + "attn_rel_clip.weight");
        y.rel_table = L.f32(p + "attn_rel_bias.weight");
        y.k_conv = L.f32(p + "attn_k_conv.weight");
        y.v_conv = L.f32(p + "attn_v_conv.weight");
        y.a_conv = L.f32(p + "attn_post_conv.weight");
        y.f_conv = L.f32(p + "ffn_post_conv.weight");
        if (y.full) {
            y.norm[0] = L.f32(p + "attn_q_inp_norm.weight");
            y.norm[1] = L.f32(p + "attn_k_inp_norm.weight");
            y.norm[2] = L.f32(p + "attn_v_inp_norm.weight");
            y.k_dyn = L.f32(p + "attn_k_conv_proj.weight");
            y.v_dyn = L.f32(p + "attn_v_conv_proj.weight");
        } else {
            y.norm[0] = y.norm[1] = y.norm[2] = L.f32(p + "attn_norm.weight");
        }
        if (l > 0) y.attn_query = L.f32(p + "attn_res_query.weight");
        y.ffn_query = L.f32(p + "ffn_res_query.weight");
        y.ffn_norm = L.f32(p + "ffn_norm.weight");
        y.router = L.f32(p + "ffn_gate_inp.weight");
        if (L.has(p + "exp_probs_b.bias")) y.route_bias = L.f32(p + "exp_probs_b.bias");
        if (y.looped) {
            std::vector<float> q((size_t) (4 * N));
            for (int c = 0; c < lamina::inkling2::kCtrlCount; ++c) {
                const auto [name, idx] = lamina::inkling2::msg_query_at(g, l, c);
                const std::vector<float> all = L.floats(name);
                std::memcpy(q.data() + (size_t) c * (size_t) N, all.data() + (size_t) idx * (size_t) N, (size_t) N * 4);
                y.cD[c] = L.f32(lamina::inkling2::ctrl_name(g, l, c, "down"));
                y.cG[c] = L.f32(lamina::inkling2::ctrl_name(g, l, c, "gain"));
                y.cF[c] = L.f32(lamina::inkling2::ctrl_name(g, l, c, "forget"));
            }
            y.msg_query = m.weights.floats(q);
        }
    };
    for (int64_t l = 0; l < g.n_layers; ++l) {
        {
            const OnDevice dv(m.on_sat(l) ? m.sat_dev : -1);
            dense_of(m.layers[(size_t) l], l);
        }
        if (m.twin_layer(l)) {
            const OnDevice dv(here_dev);
            dense_of(m.twin[(size_t) l], l);
        }
    }

    L.drop_ahead();   // (its copies to the cards were synchronous)

    // the experts: every one in a slot of its layer, read in large pieces through a pinned stage
    uint8_t* stage = nullptr;
    const bool stage_pinned =
        soft(cudaHostAlloc((void**) &stage, stage_max, m.sat_dev >= 0 ? cudaHostAllocPortable : cudaHostAllocDefault));
    std::unique_ptr<uint8_t[]> stage_heap;
    if (!stage_pinned) {
        stage_heap.reset(new (std::nothrow) uint8_t[stage_max]);
        stage = stage_heap.get();
        if (!stage) {
            err = "no memory to stage a layer's experts";
            return false;
        }
    }
    struct StageFree {
        uint8_t* p;
        bool pinned;
        ~StageFree() {
            if (pinned) cudaFreeHost(p);
        }
    } stage_free{stage, stage_pinned};
    uint8_t* arena_at = m.arena;
    std::vector<std::vector<int32_t>> by_rank((size_t) g.n_layers);   // (with experts in RAM: a
                                                                      // layer's, the ranking's order)
    for (const auto& [l, e] : m.ranked) by_rank[(size_t) l].push_back(e);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const OnDevice dv(m.on_sat(l) ? m.sat_dev : -1);
        Layer& y = m.layers[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        size_t sg = 0, sd = 0;
        const lamina::TensorInfo* tg = L.find(p + "ffn_gate_up_exps.weight", &sg);
        const lamina::TensorInfo* td = L.find(p + "ffn_down_exps.weight", &sd);
        const std::vector<lamina::platform::SliceRun> runs{
            {gm.shard(sg).path(), gm.shard(sg).data_start() + tg->offset, y.gl.down_off, 0, y.stride, E, 0},
            {gm.shard(sd).path(), gm.shard(sd).data_start() + td->offset, y.gl.bytes - y.gl.down_off, y.gl.down_off,
             y.stride, E, 0}};
        if (!lamina::platform::read_slices(runs, threads, !file_cache, read_piece, [stage](int) { return stage; }, err))
            return false;
        // the bytes between one blob and the next: zeros (a prompt chunk's kernels read past a matrix's last row,
        // against zero activations: what they read there must be finite in the row's format)
        for (int64_t e = 0; e < E; ++e)
            std::memset(stage + (size_t) e * y.stride + y.gl.bytes, 0, y.stride - y.gl.bytes);
        std::vector<float> sgu, sdn;   // (the experts' scales, where the layout has them)
        if (y.gl.scale_off) {
            sgu.assign((size_t) E, 1.0f);
            sdn.assign((size_t) E, 1.0f);
            if (L.has(p + "ffn_gate_up_exps.scale")) sgu = L.floats(p + "ffn_gate_up_exps.scale");
            if (L.has(p + "ffn_down_exps.scale")) sdn = L.floats(p + "ffn_down_exps.scale");
            for (int64_t e = 0; e < E; ++e) {
                const float two[2] = {sgu[(size_t) e], sdn[(size_t) e]};
                std::memcpy(stage + (size_t) e * y.stride + y.gl.scale_off, two, 8);
            }
            y.gu_scale = m.weights.floats(sgu);
            y.d_scale = m.weights.floats(sdn);
        }
        std::vector<int32_t> so((size_t) E);
        auto in_slots = [&](Layer& x) {   // every expert in its own number's slot, on the current card
            x.n_slots = (int) E;
            x.slots = m.weights.take((size_t) E * x.stride + kWeightPad);
            CK(cudaMemcpy(x.slots, stage, (size_t) E * x.stride, cudaMemcpyHostToDevice));
            CK(cudaMemset(x.slots + (size_t) E * x.stride, 0, kWeightPad));
            for (int64_t e = 0; e < E; ++e) so[(size_t) e] = (int32_t) e;
            x.order = so;
            x.slot_at = so;
        };
        y.slot_of = dalloc<int32_t>((size_t) E);
        if (!m.in_ram) {
            in_slots(y);
        } else {   // the slots in the ranking's order: the ones VRAM alone holds now, the others' blobs into RAM
            y.order = by_rank[(size_t) l];
            y.slot_at.assign((size_t) E, 0);
            for (int64_t k = 0; k < E; ++k) y.slot_at[(size_t) y.order[(size_t) k]] = (int32_t) k;
            y.n_slots = fixed[(size_t) l];
            y.slot_vm = std::make_unique<lamina::core::VmmRange>();
            const int64_t nc = slot_chunks(y, y.n_slots);
            if (!y.slot_vm->reserve((uint64_t) E * y.stride + kWeightPad) ||
                !y.slot_vm->map_range(0, nc, [] { return (lamina::core::VmmChunk) 0; })) {
                err = "no VRAM for the experts that RAM has no room for";
                return false;
            }
            y.slots = y.slot_vm->base();
            y.blob_h.assign((size_t) E, nullptr);
            // the slots' copies queued as one submission from the stage while the others' blobs go to RAM; the stage
            // takes the next layer's experts once they landed
            std::vector<void*> to;
            std::vector<const void*> from;
            for (int64_t k = 0; k < y.n_slots; ++k) {
                to.push_back(y.slots + (size_t) k * y.stride);
                from.push_back(stage + (size_t) y.order[(size_t) k] * y.stride);
            }
            const std::vector<size_t> sizes(to.size(), y.stride);
            lamina::core::Stream cs;
            if (!to.empty()) {
                if (!cs.create(cudaStreamNonBlocking)) CK(cs.refusal());
                if (!lamina::core::copy_runs(to.data(), from.data(), sizes.data(), to.size(), stage_pinned, cs.get()))
                    CK(cudaGetLastError());
            }
            for (int64_t k = y.n_slots; k < E; ++k) {
                const int32_t e = y.order[(size_t) k];
                std::memcpy(arena_at, stage + (size_t) e * y.stride, y.stride);
                y.blob_h[(size_t) e] = arena_at;
                arena_at += y.stride;
            }
            if (!to.empty()) CK(cudaStreamSynchronize(cs.get()));
            if (nc > 0)
                CK(cudaMemset(y.slots + (size_t) y.n_slots * y.stride, 0,
                              (size_t) nc * lamina::core::vmm_granularity() - (size_t) y.n_slots * y.stride));
            for (int64_t e = 0; e < E; ++e)
                so[(size_t) e] = y.slot_at[(size_t) e] < y.n_slots ? y.slot_at[(size_t) e] : -1;
        }
        CK(cudaMemcpy(y.slot_of, so.data(), (size_t) E * 4, cudaMemcpyHostToDevice));
        if (m.twin_layer(l)) {   // (its copy on this card: a split has no experts in RAM)
            const OnDevice dv_here(here_dev);
            Layer& t = m.twin[(size_t) l];
            t.gl = y.gl;
            t.stride = y.stride;
            if (y.gl.scale_off) {
                t.gu_scale = m.weights.floats(sgu);
                t.d_scale = m.weights.floats(sdn);
            }
            in_slots(t);
            t.slot_of = dalloc<int32_t>((size_t) E);
            CK(cudaMemcpy(t.slot_of, so.data(), (size_t) E * 4, cudaMemcpyHostToDevice));
        }
    }
    const double load_s = ms_since(t0) / 1000.0;
    std::string pinned_note;   // (the arena in pieces: how much the driver pinned)
    if (m.arena_pages) {
        char b[96];
        std::snprintf(b, sizeof b, ", %.2f GiB of it pinned in pieces",
                      (double) m.arena_pages->pinned / (double) (1ull << 30));
        pinned_note = m.arena_pages->pinned > 0 ? b : ", not pinned";
    }
    char where[320];
    if (m.in_ram)
        std::snprintf(
            where, sizeof where, "%.2f GiB of dense weights on the GPU, %.2f GiB of experts in RAM%s%s (%s)", dense_gib,
            (double) m.arena_bytes / (double) (1ull << 30), pinned_note.c_str(),
            m.n_fixed > 0
                ? (", the " + std::to_string(m.n_fixed) + " that RAM has no room for on the GPU alone").c_str()
                : "",
            ranking.c_str());
    else
        std::snprintf(where, sizeof where, "%.2f GiB of dense weights and %.2f GiB of experts on the GPU", dense_gib,
                      expert_gib);
    char loop[96] = "";
    if (g.n_pass > 1)
        std::snprintf(loop, sizeof loop, " (layers %lld-%lld %lld times)", (long long) g.loop_start,
                      (long long) g.loop_end - 1, (long long) g.n_pass);
    std::fprintf(stderr,
                 "lamina: Inkling 2 (%s): %lld layers, %lld applications a token%s, %lld experts a layer; %s, loaded "
                 "in %.1f s\n",
                 g.arch.c_str(), (long long) g.n_layers, (long long) g.n_visits(), loop, (long long) E, where, load_s);
    if (twins)
        std::fprintf(stderr,
                     "lamina: layers %d-%d on GPU %d: %.2f GiB of the weights; the loop's last %lld of its %lld "
                     "applications run on this GPU, with the weights of layers %lld-%lld a second time (%.2f GiB)\n",
                     m.sat_lo, m.sat_hi, m.sat_dev, sat_gib, (long long) m.sat_back, (long long) loop_n,
                     (long long) (m.sat_back >= g.core() ? g.loop_start : g.loop_end - m.sat_back),
                     (long long) g.loop_end - 1, twin_gib);
    else if (m.sat_dev >= 0)
        std::fprintf(stderr, "lamina: layers %d-%d on GPU %d: %.2f GiB of the weights\n", m.sat_lo, m.sat_hi, m.sat_dev,
                     sat_gib);
    else if (m.sat_back > 0) std::fprintf(stderr, "lamina: --layer-split-back: no layer split: left out\n");
    return true;
}

namespace {

/// A drafter file's tensors by the names of the dspark GGUFs (unsloth's first layout's where the layouts differ): read
/// from such a GGUF, or from the checkpoint's mtp.safetensors by its own names (lamina/inkling2/geometry.hpp), its
/// matrices made Q8_0 as the GGUF files have them (the same bytes) and its floats the same values
struct SparkFile {
    Loader* L = nullptr;                          // a GGUF's
    lamina::SafeTensors* st = nullptr;            // else the checkpoint's file
    lamina::core::WeightArena* arena = nullptr;   // where its tensors go on the GPU (the drafter's)
    [[noreturn]] static void missing(const std::string& name) {
        std::fprintf(stderr, "lamina: missing %s\n", name.c_str());
        throw Fatal{1};
    }
    const lamina::SafeTensors::Tensor* mtp(const std::string& name) const {
        const std::string n = lamina::inkling2::mtp_tensor_name(name);
        return n.empty() ? nullptr : st->find(n);
    }
    bool has(const std::string& name) const { return L ? L->has(name) : mtp(name) != nullptr; }
    /// its shape, the innermost dimension first (the GGUF's order); empty where it has no such tensor
    std::vector<int64_t> shape(const std::string& name) const {
        if (L) {
            const lamina::TensorInfo* t = L->gm.find(name);
            return t ? std::vector<int64_t>(t->shape.begin(), t->shape.end()) : std::vector<int64_t>();
        }
        const lamina::SafeTensors::Tensor* t = mtp(name);
        return t ? std::vector<int64_t>(t->shape.rbegin(), t->shape.rend()) : std::vector<int64_t>();
    }
    std::vector<float> floats(const std::string& name) {
        if (L) return L->floats(name);
        std::vector<float> v;
        std::vector<int64_t> sh;
        if (!st->read(lamina::inkling2::mtp_tensor_name(name), v, sh)) missing(name);
        return v;
    }
    const float* f32(const std::string& name) { return arena->floats(floats(name)); }
    Mat mat(const std::string& name) {
        if (L) return L->mat(name);
        const std::vector<int64_t> sh = shape(name);
        if (sh.size() != 2 || sh[0] % 32 != 0) {
            std::fprintf(stderr, "lamina: %s is not a matrix of rows the Q8_0 blocks take\n", name.c_str());
            throw Fatal{1};
        }
        const std::vector<float> w = floats(name);
        return lamina::core::q8_0_mat(*arena, w.data(), sh[1], sh[0]);   // (~260M values for the three layers)
    }
    /// a bfloat16 tensor's bytes on the device; nullptr where it is of another type
    uint16_t* bf16(const std::string& name) {
        if (L) {
            const lamina::TensorInfo* t = nullptr;
            const uint8_t* src = L->host(name, &t);
            if (t->type != GgmlType::BF16) return nullptr;
            return reinterpret_cast<uint16_t*>(arena->copy(src, (size_t) t->elements() * 2));
        }
        const lamina::SafeTensors::Tensor* t = mtp(name);
        std::vector<uint8_t> b;
        if (t == nullptr || !st->bytes(lamina::inkling2::mtp_tensor_name(name), b)) missing(name);
        if (t->dtype != "BF16") return nullptr;
        return reinterpret_cast<uint16_t*>(arena->copy(b.data(), b.size()));
    }
};

}   // namespace

bool load_spark(const std::string& path, const Model& m, Spark& s, std::string& err) {
    const auto t0 = Clock::now();
    const Geometry& g = m.g;
    auto no = [&](const std::string& what) {
        err = "the drafter " + path + ": " + what;
        return false;
    };
    const bool mtp = lamina::inkling2::mtp_file(path);
    std::unique_ptr<lamina::GgufModel> gm;
    std::unique_ptr<Loader> loader;
    lamina::SafeTensors st;
    bool folded = false;   // mainline llama.cpp's layout
    int Vp = 0;
    std::vector<uint64_t> tl, pat;
    if (mtp) {   // the settings the checkpoint's config.json has; the sizes its tensors' shapes say
        if (!st.open(path, err)) return false;
        const SparkFile F{nullptr, &st};
        const lamina::inkling2::MtpSettings& c = lamina::inkling2::mtp_settings();
        while (F.has("blk." + std::to_string(s.n_layer) + ".attn_q.weight")) ++s.n_layer;
        const std::vector<int64_t> q = F.shape("blk.0.attn_q.weight"), k = F.shape("blk.0.attn_k.weight"),
                                   qn = F.shape("blk.0.attn_q_norm.weight"), gt = F.shape("blk.0.ffn_gate.weight"),
                                   w1 = F.shape("markov_w1.weight");
        if (q.size() != 2 || k.size() != 2 || qn.size() != 1 || gt.size() != 2 || w1.size() != 2)
            return no("not the model's own DSpark in the checkpoint's form (its tensors are not there)");
        s.N = (int) q[0];
        s.D = (int) qn[0];
        s.H = s.D > 0 ? (int) (q[1] / s.D) : 0;
        s.HK = s.D > 0 ? (int) (k[1] / s.D) : 0;
        s.F = (int) gt[1];
        s.R = (int) w1[0];
        Vp = (int) w1[1];
        s.V = (int) g.n_vocab;
        s.block = (int) c.block;
        s.n_swa = (int) c.window;
        s.eps = c.eps;
        s.cap = g.softcap;
        s.rope_base = c.rope_base;
        tl = c.taps;
        pat = c.pattern;
        if (s.D != c.D || s.HK != c.HK || (int) pat.size() != s.n_layer)
            return no("heads or layers other than the checkpoint's settings say (Inkling 2 Mini's own DSpark)");
    } else {
        gm = std::make_unique<lamina::GgufModel>(lamina::gguf_split_paths(path));
        const auto& f = gm->meta();
        if (const lamina::MetaValue* a = f.get("general.architecture"); a == nullptr || a->s != "dflash") {
            err = path + " is not a block drafter (general.architecture dflash, or the checkpoint's mtp.safetensors)";
            return false;
        }
        folded = lamina::inkling2::drafter_folded(f);
        auto num = [&](const char* k, double def) {
            const lamina::MetaValue* v = f.get(std::string("dflash.") + k);
            return v && v->is_num() ? v->num() : def;
        };
        s.n_layer = (int) num("block_count", 0);
        s.N = (int) num("embedding_length", 0);
        s.F = (int) num("feed_forward_length", 0);
        s.H = (int) num("attention.head_count", 0);
        s.HK = (int) num("attention.head_count_kv", 0);
        s.D = (int) num("attention.key_length", 0);
        s.R = (int) num("dspark.markov_rank", 0);
        s.block = (int) num("block_size", 0);
        s.n_swa = (int) lamina::inkling2::drafter_window(f);
        s.V = (int) num("vocab_size_unpadded", 0);
        s.eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
        s.cap = (float) num("final_logit_softcapping", 0);
        s.rope_base = num("rope.freq_base", 10000.0);
        Vp = (int) num("vocab_size", 0);
        // (a file without the rank and the vocabulary's keys: markov_w1 [rank, its vocabulary] says them)
        if (const lamina::TensorInfo* t = gm->find("markov_w1.weight"); t != nullptr && t->shape.size() == 2) {
            if (s.R == 0) s.R = (int) t->shape[0];
            if (Vp == 0) Vp = (int) t->shape[1];
            if (s.V == 0) s.V = Vp;
        }
        f.numbers("dflash.target_layers", &tl);
        f.numbers("dflash.attention.sliding_window_pattern", &pat);
        for (const char* k : {"dflash.attention.causal", "dflash.sample_from_anchor"})
            if (const lamina::MetaValue* v = f.get(k); v && v->u != 0) return no(std::string(k) + " set");
        loader.reset(new Loader(*gm, s.weights));
    }
    SparkFile L{loader.get(), mtp ? &st : nullptr, &s.weights};
    if (s.R != ik::kMarkovRank || !L.has("markov_w1.weight"))
        return no("no Markov head of rank 256 (the model's own DSpark has one)");
    if (s.block != kMaxT)
        return no("a block of " + std::to_string(s.block) + " rows, where the kernels take " + std::to_string(kMaxT));
    if (s.N != g.n_embd || s.V != g.n_vocab || Vp < s.V)
        return no("another model's (its rows or its vocabulary are not this model's)");
    if (s.D != 128 || s.HK <= 0 || s.H % s.HK != 0 || s.H / s.HK > ik::kQH || s.H * s.D % 256 != 0)
        return no("heads the kernels do not take");
    if (s.n_layer < 1 || s.n_layer > 3 || (int) pat.size() != s.n_layer || s.n_swa <= 0 || s.F % 32 != 0 ||
        !(s.cap > 0))
        return no("layers the kernels do not take");
    if (tl.size() < 2 || tl.size() > 4 || (int64_t) tl.back() != g.n_visits())
        return no("states of the target this path does not tap");
    for (size_t i = 0; i < tl.size(); ++i) {
        if (i > 0 && tl[i] <= tl[i - 1]) return no("states of the target out of order");
        s.taps.push_back((int) tl[i]);
    }
    size_t fr0 = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr0, &tot));
    const size_t nt = s.taps.size();
    s.fuse.resize(nt * (size_t) (s.n_layer + 1));
    if (folded) {   // each row of the mix (a layer's, then the head's) softmaxed, a tensor each
        for (int r = 0; r <= s.n_layer; ++r) {
            const std::vector<float> w =
                L.floats(r < s.n_layer ? "blk." + std::to_string(r) + ".ctx_mix.weight" : "markov_ctx_mix.weight");
            if (w.size() != nt) return no("a mix of the target's states of another shape");
            std::copy(w.begin(), w.end(), s.fuse.begin() + (ptrdiff_t) ((size_t) r * nt));
        }
    } else {   // each row of the mix: the softmax of its weights
        const std::vector<float> w = L.floats("dspark_fuse.weight");
        if (w.size() != s.fuse.size()) return no("a mix of the target's states of another shape");
        for (int r = 0; r <= s.n_layer; ++r) {
            double mx = -1e30, sum = 0;
            for (size_t k = 0; k < nt; ++k) mx = std::max(mx, (double) w[(size_t) r * nt + k]);
            for (size_t k = 0; k < nt; ++k) sum += std::exp((double) w[(size_t) r * nt + k] - mx);
            for (size_t k = 0; k < nt; ++k)
                s.fuse[(size_t) r * nt + k] = (float) (std::exp((double) w[(size_t) r * nt + k] - mx) / sum);
        }
    }
    std::string wrong;   // (the first vector of another length)
    auto vec = [&](const std::string& name, size_t n) -> const float* {
        const std::vector<float> h = L.floats(name);
        if (h.size() != n && wrong.empty()) wrong = name;
        return h.size() == n ? s.weights.floats(h) : nullptr;
    };
    s.out_norm = vec("output_norm.weight", (size_t) s.N);
    {   // a masked row's input: one row for all, or a row each [block - 1][N]
        const std::vector<float> w = L.floats("mask_embd.weight");
        if (w.size() != (size_t) s.N && w.size() != (size_t) s.N * (size_t) (s.block - 1))
            return no("a mask embedding of another shape");
        s.mask_rows = (int) (w.size() / (size_t) s.N);
        s.mask = s.weights.floats(w);
    }
    s.rnn_norm = vec(folded ? "markov_ctx_norm.weight" : "dspark_norm.weight", (size_t) s.N);
    s.joint_b = vec("joint_proj.bias", (size_t) 3 * s.R);
    {
        const std::vector<int64_t> t = L.shape("joint_proj.weight");
        if (t.size() != 2 || t[0] != 2 * s.R + 2 * s.N || t[1] != 3 * s.R)
            return no("a head projection of another shape");
        s.joint_w = L.f32("joint_proj.weight");
    }
    if (folded) {   // the head's product as the file folds it: markov_w2 [R -> V], its bias [V]
        const std::vector<int64_t> t = L.shape("markov_w2.weight");
        if (t.size() != 2 || t[0] != s.R || t[1] != s.V) return no("a folded head of another shape");
        s.w2 = L.floats("markov_w2.weight");
        s.w2_bias = L.floats("markov_w2.bias");
        if (s.w2_bias.size() != (size_t) s.V) return no("a folded head's bias of another length");
    } else {   // hidden_out [R -> N] by columns, its bias after them
        const std::vector<int64_t> t = L.shape("dspark_hidden_out.weight");
        if (t.size() != 2 || t[0] != s.R || t[1] != s.N) return no("a head output of another shape");
        const std::vector<float> w = L.floats("dspark_hidden_out.weight"), b = L.floats("dspark_hidden_out.bias");
        if (b.size() != (size_t) s.N) return no("a head output's bias of another length");
        s.hidden_cols.resize((size_t) (s.R + 1) * s.N);
        for (int o = 0; o < s.N; ++o) {
            for (int r = 0; r < s.R; ++r) s.hidden_cols[(size_t) r * s.N + o] = w[(size_t) o * s.R + r];
            s.hidden_cols[(size_t) s.R * s.N + o] = b[(size_t) o];
        }
    }
    {
        const std::vector<int64_t> t = L.shape("markov_w1.weight");
        if (t.size() != 2 || t[0] != s.R || t[1] != Vp || (s.w1 = L.bf16("markov_w1.weight")) == nullptr)
            return no("a Markov table that is not [rank, vocabulary] bfloat16");
    }
    s.layers.resize((size_t) s.n_layer);
    for (int i = 0; i < s.n_layer; ++i) {
        SparkLayer& y = s.layers[(size_t) i];
        const std::string b = "blk." + std::to_string(i) + ".";
        y.window = pat[(size_t) i] != 0;
        y.wq = L.mat(b + "attn_q.weight");
        y.wk = L.mat(b + "attn_k.weight");
        y.wv = L.mat(b + "attn_v.weight");
        y.wo = L.mat(b + "attn_output.weight");
        y.wk_ctx = L.mat(b + "attn_k_ctx.weight");
        y.wv_ctx = L.mat(b + "attn_v_ctx.weight");
        y.gate = L.mat(b + "ffn_gate.weight");
        y.up = L.mat(b + "ffn_up.weight");
        y.down = L.mat(b + "ffn_down.weight");
        const int Q = s.H * s.D, KV = s.HK * s.D;
        for (const Mat* W : {&y.wq, &y.wk, &y.wv, &y.wk_ctx, &y.wv_ctx, &y.gate, &y.up})
            if (W->n_in != s.N) return no("a layer's matrices of another shape");
        if (y.wq.n_out != Q || y.wk.n_out != KV || y.wv.n_out != KV || y.wo.n_in != Q || y.wo.n_out != s.N ||
            y.wk_ctx.n_out != KV || y.wv_ctx.n_out != KV || y.gate.n_out != s.F || y.up.n_out != s.F ||
            y.down.n_in != s.F || y.down.n_out != s.N)
            return no("a layer's matrices of another shape");
        for (const Mat* W : {&y.wk_ctx, &y.wv_ctx})
            if (W->type != GgmlType::BF16 &&
                !(MMQ::built() && MMQ::fits(W->type, W->n_out) && !MMQ::native_fp4(W->type)))
                return no("context projections in a format a prompt chunk's kernels do not read");
        y.attn_norm = vec(b + "attn_norm.weight", (size_t) s.N);
        y.ffn_norm = vec(b + "ffn_norm.weight", (size_t) s.N);
        y.ctx_norm = vec(b + (folded ? "ctx_norm.weight" : "dflare_norm.weight"), (size_t) s.N);
        y.q_norm = vec(b + "attn_q_norm.weight", (size_t) s.D);
        y.k_norm = vec(b + "attn_k_norm.weight", (size_t) s.D);
        y.k_ctx_norm = vec(b + "attn_k_ctx_norm.weight", (size_t) s.D);
    }
    if (!wrong.empty()) return no(wrong + " of another length");
    size_t fr1 = 0;
    CK(lamina::core::device_mem_info(&fr1, &tot));
    s.gib = (double) (fr0 - fr1) / (double) (1ull << 30);
    s.load_s = ms_since(t0) / 1000.0;
    return true;
}

}   // namespace lamina::inkling2
