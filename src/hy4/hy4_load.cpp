// src/hy4/hy4_load.cpp - Hy4-flash's model read from its files (hy4_model.hpp): the dense tensors on the GPU as Q8_0
// (made so from BF16 and F32 here), the routed experts as native blobs in host memory read in large pieces on several
// threads and pinned within a budget, the start profile's order; DFly2's layers from the checkpoint's safetensors
// file.
#include "hy4_dfly_file.hpp"
#include "hy4_model.hpp"

#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/safetensors.hpp"
#include "lamina/hy4/kernel_limits.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/platform/workers.hpp"
#include "lamina/program/serve_io.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace lamina::hy4 {

using lamina::GgmlType;
using lamina::kGiB;
using lamina::kQ8_0Bytes;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;

#define CK(x) LAMINA_CK(x)
using lamina::kWeightPad;   // zero bytes after each dense weight
using lamina::core::Fatal;
using lamina::core::heap_new;
using lamina::core::hmalloc;
using lamina::core::soft;

bool read_hy4p(const std::string& path, int64_t n_layers, int64_t n_dense, int64_t n_expert,
               std::vector<std::vector<float>>& shares) {
    shares.clear();
    if (path.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    int32_t hdr[3] = {};
    bool ok = std::fread(hdr, 4, 3, f) == 3 && hdr[0] == 0x50345948 && hdr[1] == (int32_t) n_layers &&
              hdr[2] == (int32_t) n_expert;
    for (int64_t l = n_dense; ok && l < n_layers; ++l) {
        std::vector<float> sh((size_t) n_expert);
        ok = std::fread(sh.data(), 4, sh.size(), f) == sh.size();
        shares.push_back(std::move(sh));
    }
    std::fclose(f);
    if (!ok) shares.clear();
    return ok;
}

namespace {

using lamina::core::q8_0_mat;

struct Loader : lamina::core::GgufLoader {   // (the shared loader; this path's matrices made Q8_0)
    using GgufLoader::GgufLoader;
    /// the matrices' bytes still to send to their places (upload_parallel's, before the read-ahead goes)
    std::vector<lamina::core::Upload> jobs;
    /// a matrix [n_in, n_out...] as Q8_0 rows on the device: Q8_0 as it is, BF16 or F32 quantized here (ggml's Q8_0;
    /// the MTP block's matrices are BF16)
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        const uint8_t* src = host(name, &t);
        Mat m = lamina::core::mat_shape(*t);
        m.type = GgmlType::Q8_0;   // (the file's, or its floats quantized below)
        const uint64_t rows = t->rows();
        if (t->type == GgmlType::Q8_0) {
            m.d = device_room(name, jobs);
            return m;
        }
        if (const std::string e = lamina::hy4::dense_matrix_problem(name, *t); !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            throw Fatal{1};
        }
        const size_t n = (size_t) rows * (size_t) m.n_in;
        std::vector<float> f(n);
        lamina::widen_floats(t->type, src, n, f.data());   // (F32 or BF16: dense_matrix_problem's)
        return q8_0_mat(arena, f.data(), (int64_t) rows, m.n_in);
    }
};

/// The start profile's order of each MoE layer's experts (the learned one first, as load_profile takes them): the most
/// used first; empty when there is none of this model's shape
std::vector<std::vector<int32_t>> profile_order(const std::vector<std::string>& paths, int64_t n_layers,
                                                int64_t n_dense, int64_t n_expert) {
    std::vector<std::vector<float>> shares;
    for (const std::string& path : paths) {
        if (!read_hy4p(path, n_layers, n_dense, n_expert, shares)) continue;
        std::vector<std::vector<int32_t>> out;
        for (const std::vector<float>& sh : shares) {
            std::vector<int32_t> order((size_t) n_expert);
            for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = (int32_t) e;
            std::stable_sort(order.begin(), order.end(),
                             [&](int32_t a, int32_t b) { return sh[(size_t) a] > sh[(size_t) b]; });
            out.push_back(std::move(order));
        }
        return out;
    }
    return {};
}

}   // namespace

bool load(const std::string& path, Model& m, int threads, double pin_gib, bool want_mtp, bool file_cache,
          const std::vector<std::string>& profiles, bool serving, std::string& err) {
    const auto t0 = Clock::now();
    const lamina::GgufModel gm = lamina::GgufModel::open(path);
    {   // what the file must hold for this path, before anything is read (lamina check says the same of it)
        lamina::core::FileCheckOptions fo;
        fo.mtp = want_mtp;
        if (std::string e = lamina::core::hy4_file_problem(gm, fo); !e.empty()) {
            err = e;
            return false;
        }
    }
    if (std::string e = lamina::hy4::read_geometry(gm.meta(), m.g); !e.empty()) {
        err = e;
        return false;
    }
    m.eos = gm.meta().eos_id();
    m.image_pad = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", lamina::hy4::kImagePadToken);
    m.video_pad = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", "<\xEF\xBD\x9Chy_video\xE2\x96\x81pad");
    m.turn_start = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", "<\xEF\xBD\x9Chy_start");
    m.turn_middle = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", "<\xEF\xBD\x9Chy_middle");
    m.turn_end = (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", "<\xEF\xBD\x9Chy_end");
    const auto& g = m.g;
    Loader L(gm, m.weights);
    {   // the dense tensors: all but the routed experts, the Engram table and the MTP block when it is not loaded
        const std::string mtp = "blk." + std::to_string(g.n_layers) + ".";
        const bool keep_mtp = want_mtp && g.n_mtp > 0;
        if (!L.read_ahead(
                [&](const std::string& n) {
                    return n.find("_exps.") == std::string::npos && n != "per_layer_token_embd.weight" &&
                           (keep_mtp || n.rfind(mtp, 0) != 0);
                },
                threads, !file_cache, err))
            return false;
    }
    // (the types below as hy4_file_problem took them: the table F8_E4M3, the embedding one iq_embed_rows reads, the
    // head BF16; every layer sliding-window or indexed)
    {
        size_t s = 0;
        const lamina::TensorInfo* t = gm.find("per_layer_token_embd.weight", &s);
        m.table_path = gm.shard(s).path();
        m.table_off = gm.shard(s).data_start() + t->offset;
    }
    const lamina::TensorInfo* te = nullptr;
    m.embd = L.device_room("token_embd.weight", L.jobs, &te);
    m.embd_type = (int) te->type;
    m.embd_row = (size_t) (lamina::tensor_payload_bytes(*te) / te->shape[1]);
    m.out_norm = L.f32("output_norm.weight");
    m.ohc_fn = L.f32("output_hc_fn.weight");
    m.ohc_base = L.f32("output_hc_base.weight");
    m.ohc_scale = L.f32("output_hc_scale.weight");
    m.head = reinterpret_cast<const uint16_t*>(L.device_room("output.weight", L.jobs));
    m.layers.resize((size_t) g.n_layers);
    m.has_mtp = want_mtp && g.n_mtp > 0;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool mtp = l >= g.n_layers;   // the MTP block: one stream, no Engram, its own head norms
        Layer& y = mtp ? m.mtp : m.layers[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        y.il = (int) l;
        y.swa = g.swa[(size_t) l];
        y.has_idx = g.has_indexer(l);
        y.mtp = mtp;
        y.dense = !mtp && l < g.n_dense;
        y.eng = mtp ? -1 : g.engram_index(l);
        y.H = (int) g.n_head[(size_t) l];
        y.theta = powf((float) g.base(l), -2.0f / (float) g.n_rot);
        y.attn_norm = L.f32(p + "attn_norm.weight");
        y.sinks = L.f32(p + "attn_sinks.weight");
        y.q_a = L.mat(p + "attn_q_a.weight");
        y.q_a_norm = L.f32(p + "attn_q_a_norm.weight");
        y.q_b = L.mat(p + "attn_q_b.weight");
        y.kv_a = L.mat(p + "attn_kv_a_mqa.weight");
        y.kv_a_norm = L.f32(p + "attn_kv_a_norm.weight");
        y.k_b = L.mat(p + "attn_k_b.weight");
        y.v_b = L.mat(p + "attn_v_b.weight");
        y.wo = L.mat(p + "attn_output.weight");
        y.gate = L.mat(p + "attn_gate.weight");
        y.post_attn = L.f32(p + "post_attention_norm.weight");
        y.ffn_norm = L.f32(p + "ffn_norm.weight");
        y.post_ffw = L.f32(p + "post_ffw_norm.weight");
        if (mtp) {
            m.eh_proj = L.mat(p + "nextn.eh_proj.weight");
            m.mtp_enorm = L.f32(p + "nextn.enorm.weight");
            m.mtp_hnorm = L.f32(p + "nextn.hnorm.weight");
            m.mtp_shnorm = L.f32(p + "nextn.shared_head_norm.weight");
        } else {
            y.hca_fn = L.f32(p + "hc_attn_fn.weight");
            y.hca_base = L.f32(p + "hc_attn_base.weight");
            y.hca_scale = L.f32(p + "hc_attn_scale.weight");
            y.hcf_fn = L.f32(p + "hc_ffn_fn.weight");
            y.hcf_base = L.f32(p + "hc_ffn_base.weight");
            y.hcf_scale = L.f32(p + "hc_ffn_scale.weight");
        }
        if (y.has_idx) {
            y.iq_b = L.mat(p + "indexer.attn_q_b.weight");
            y.ik = L.mat(p + "indexer.attn_k.weight");
            y.ik_norm = L.f32(p + "indexer.k_norm.weight");
            y.icv = L.mat(p + "indexer_compressor_value.weight");
            y.icg = L.mat(p + "indexer_compressor_gate.weight");
            y.ape = L.f32(p + "indexer_compressor_ape.weight");
            y.ipool_norm = L.f32(p + "indexer_compressor_norm.weight");
            y.iproj = L.f32(p + "indexer.proj.weight");
        }
        if (y.eng >= 0) {
            y.e_kv = L.mat(p + "engram_kv.weight");
            y.e_kv_b = L.f32(p + "engram_kv_b.weight");
            y.e_gate = L.f32(p + "engram_gate.weight");
            y.e_lnorm = L.f32(p + "engram_lookup_norm.weight");
            y.e_gamma = L.f32(p + "engram_pre_gamma.weight");
            y.e_hcs = L.f32(p + "engram_hc_scale.weight");
        }
        if (y.dense) {
            y.f_gate = L.mat(p + "ffn_gate.weight");
            y.f_up = L.mat(p + "ffn_up.weight");
            y.f_down = L.mat(p + "ffn_down.weight");
        } else {
            y.router = L.f32(p + "ffn_gate_inp.weight");
            y.bias = L.f32(p + "exp_probs_b.bias");
            y.r_down = L.mat(p + "ffn_routed_down.weight");
            y.r_up = L.mat(p + "ffn_routed_up.weight");
            y.s_gate = L.mat(p + "ffn_gate_shexp.weight");
            y.s_up = L.mat(p + "ffn_up_shexp.weight");
            y.s_down = L.mat(p + "ffn_down_shexp.weight");
        }
    }
    if (!lamina::core::upload_parallel(L.jobs, "Hy4-flash's dense weights", err)) return false;
    CK(cudaDeviceSynchronize());
    L.drop_ahead();
    const double dense_s = ms_since(t0) / 1000.0;
    // the routed experts: native blobs [gate rows | up rows | down rows] in host memory, read from the file in large
    // pieces by `threads` threads (a copy out of the mapping faults its pages in a few at a time; through the OS file
    // cache, which reads ahead, or past it), each layer's block allocated on a thread of its own as the reads come to
    // it; BF16 experts made Q8_0 from the mapping after
    struct Src {
        Layer* y = nullptr;
        const uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
        size_t gsz = 0, dsz = 0;
        bool bf16 = false;        // BF16 experts (the MTP block's): each matrix quantized to Q8_0 into the blob
        std::string gp, up, dp;   // the shards that hold the three tensors, and their places in them
        uint64_t go = 0, uo = 0, dof = 0;
    };
    std::vector<Src> src;
    size_t total = 0;
    std::vector<Layer*> moe;
    for (Layer& y : m.layers) moe.push_back(&y);
    if (m.has_mtp) moe.push_back(&m.mtp);
    auto file_at = [&](const std::string& name, std::string& path) {
        size_t s = 0;
        const lamina::TensorInfo* t = L.find(name, &s);
        path = gm.shard(s).path();
        return gm.shard(s).data_start() + t->offset;
    };
    for (Layer* yp : moe) {
        Layer& y = *yp;
        if (y.dense) continue;
        const std::string p = "blk." + std::to_string(y.il) + ".";
        const lamina::TensorInfo *tg = nullptr, *tu = nullptr, *td = nullptr;
        Src s;
        s.y = &y;
        s.g = L.host(p + "ffn_gate_exps.weight", &tg);
        s.u = L.host(p + "ffn_up_exps.weight", &tu);
        s.d = L.host(p + "ffn_down_exps.weight", &td);
        s.go = file_at(p + "ffn_gate_exps.weight", s.gp);
        s.uo = file_at(p + "ffn_up_exps.weight", s.up);
        s.dof = file_at(p + "ffn_down_exps.weight", s.dp);
        // the experts' formats: a BF16 file's quantized here, to Q8_0 (gate and up of one type: hy4_file_problem)
        const lamina::hy4::ExpertTypes et = lamina::hy4::expert_types(tg->type, td->type);
        s.bf16 = et.bf16;
        const int gt = et.gate_up, dt = et.down;
        if (!C::native_fmt(gt, dt, g.n_latent, g.n_ff_exp, y.fmt, err)) {
            err = p + "routed experts: " + err;
            return false;
        }
        y.fmt.swiglu_limit = g.swiglu_limit[(size_t) y.il];
        s.gsz = lamina::tensor_payload_bytes(*tg) / (size_t) g.n_expert;
        s.dsz = lamina::tensor_payload_bytes(*td) / (size_t) g.n_expert;
        y.stride = lamina::core::expert_stride(gt, dt, y.fmt.bytes, 64);   // (MMQ reads expert e at e * stride)
        total += y.stride * (size_t) g.n_expert;
        src.push_back(s);
    }
    m.arena_gib = (double) total / (double) (1ull << 30);
    {   // the RAM: every routed expert in host memory, weighed before any is taken
        const lamina::platform::RamFit ram = lamina::platform::ram_fit(total);
        const std::string what = "the routed experts (in RAM, every one)";
        if (ram.total > 0)
            std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                         (double) total / kGiB, (double) ram.available / kGiB, (double) ram.total / kGiB);
        if (ram.too_much()) {
            err = ram.say(what, "a smaller quant of the model takes less");
            return false;
        }
        if (ram.tight())
            lamina::program::serve_warn(serving,
                                        ram.say(what, "close other programs, or use a smaller quant of the model"));
    }
    // each layer's blocks, in order, on a thread of its own.  Pinned while the limit allows: the GPUs copy from it at
    // their links' full rate, the host not waiting.  With a start profile each layer keeps its `hot` most used experts
    // (the GPUs' at the start, rarely streamed to a GPU) in a pageable block, as many in every layer as the pin budget
    // leaves out, and the rest pinned, so what a prompt streams is pinned in every layer; without one, whole layers
    // pinned until the next would pass the budget
    const std::vector<std::vector<int32_t>> order = profile_order(profiles, g.n_layers, g.n_dense, g.n_expert);
    int64_t hot = 0;
    {
        size_t trunk = 0, per_expert = 0;
        int n_moe = 0;
        for (const Src& s : src)
            if (!s.y->mtp) {
                trunk += s.y->stride * (size_t) g.n_expert;
                per_expert += s.y->stride;
                ++n_moe;
            }
        const double budget = pin_gib * (double) (1ull << 30);
        if (!order.empty() && (int) order.size() == n_moe && (double) trunk > budget && per_expert > 0 &&
            std::getenv("LAMINA_HY4_ARENA_LAYERS") == nullptr)
            hot = std::min<int64_t>(g.n_expert, (int64_t) (((double) trunk - budget) / (double) per_expert) + 1);
    }
    std::vector<uint8_t*> bases(src.size(), nullptr);
    std::vector<char> pinned_at(src.size(), 0);
    for (Src& s : src) {
        s.y->blob.assign((size_t) g.n_expert, nullptr);
        s.y->blob_pinned.assign((size_t) g.n_expert, 0);
    }
    lamina::platform::MadeGate blocks;   // the blocks made so far, which the read's base(i) waits for
    double alloc_s = 0;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    const bool serial = std::getenv("LAMINA_HY4_LOAD_SERIAL") != nullptr;
    auto make_blocks = [&] {
        const auto ta = Clock::now();
        if (!serial) (void) cudaSetDevice(dev);   // no context made on another GPU for this thread
        size_t pinned = 0;
        // (mapped on a GPU that shares the system's memory: its kernels read the experts there, Engine::place_slots)
        const unsigned pin_flags =
            cudaHostAllocPortable | (lamina::core::gpu_shares_memory(dev) ? cudaHostAllocMapped : 0u);
        auto pin = [&](size_t bytes) -> uint8_t* {   // pinned within the budget, else null
            void* h = nullptr;
            if (bytes == 0 || (double) (pinned + bytes) > pin_gib * (double) (1ull << 30)) return nullptr;
            if (!soft(hmalloc(&h, bytes, pin_flags))) return nullptr;
            pinned += bytes;
            return (uint8_t*) h;
        };
        for (size_t i = 0; i < src.size(); ++i) {
            Layer& y = *src[i].y;
            const size_t st = y.stride;
            // the hot experts (the profile's first `hot` of this layer; none for the MTP block) and the cold ones
            std::vector<char> is_hot((size_t) g.n_expert, 0);
            const size_t li = (size_t) (y.il - g.n_dense);
            if (hot > 0 && !y.mtp && li < order.size())
                for (int64_t k = 0; k < hot; ++k) is_hot[(size_t) order[li][(size_t) k]] = 1;
            size_t n_hot = 0;
            for (const char c : is_hot) n_hot += c ? 1 : 0;
            const size_t n_cold = (size_t) g.n_expert - n_hot;
            uint8_t* cold = pin(n_cold * st);
            const bool cold_pinned = cold != nullptr;
            // a hot block pinned only while the later layers' cold blocks still fit the budget
            size_t later_cold = 0;
            for (size_t j = i + 1; j < src.size(); ++j)
                later_cold += src[j].y->stride * (size_t) (g.n_expert - (src[j].y->mtp ? 0 : hot));
            uint8_t* hotb = n_hot && (double) (pinned + n_hot * st + later_cold) <= pin_gib * (double) (1ull << 30)
                                ? pin(n_hot * st)
                                : nullptr;
            const bool hot_pinned = hotb != nullptr;
            if (!cold) cold = (uint8_t*) heap_new(std::max<size_t>(n_cold * st, 64));
            if (n_hot && !hotb) hotb = (uint8_t*) heap_new(n_hot * st);
            bool ok = cold != nullptr && (n_hot == 0 || hotb != nullptr);
            if (ok) {
                size_t ic = 0, ih = 0;
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    const bool h = is_hot[(size_t) e] != 0;
                    y.blob[(size_t) e] = h ? hotb + (ih++) * st : cold + (ic++) * st;
                    y.blob_pinned[(size_t) e] = h ? (char) hot_pinned : (char) cold_pinned;
                }
            }
            bases[i] = ok ? y.blob[0] : nullptr;
            pinned_at[i] = cold_pinned && (n_hot == 0 || hot_pinned);
            if (ok && i + 1 == src.size()) m.pinned = pinned;
            blocks.made(i + 1);
            if (!ok) break;
        }
        alloc_s = ms_since(ta) / 1000.0;
        blocks.stop();
    };
    lamina::platform::JoiningThread alloc;
    if (serial) {
        make_blocks();
    } else {
        alloc.start([&] {
            try {
                make_blocks();
            } catch (...) {
                blocks.stop();   // the read's waits for a block end; join() throws it
                throw;
            }
        });
    }
    auto base = [&](int i) -> uint8_t* { return blocks.wait((size_t) i) ? bases[(size_t) i] : nullptr; };
    std::vector<lamina::platform::SliceRun> runs;
    uint64_t read_bytes = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        const Src& s = src[i];
        if (s.bf16) continue;
        const uint64_t st = s.y->stride;
        uint8_t* const* pl = s.y->blob.data();   // filled by the allocation before base(i) returns
        runs.push_back({s.gp, s.go, s.gsz, 0, st, g.n_expert, (int) i, pl});
        runs.push_back({s.up, s.uo, s.gsz, s.gsz, st, g.n_expert, (int) i, pl});
        runs.push_back({s.dp, s.dof, s.dsz, 2 * s.gsz, st, g.n_expert, (int) i, pl});
        read_bytes += (uint64_t) (2 * s.gsz + s.dsz) * (uint64_t) g.n_expert;
    }
    double read_s = 0;
    const bool read_ok = lamina::platform::read_slices(
        runs, std::max(1, threads), !file_cache,
        file_cache ? lamina::platform::kCachedPiece : lamina::platform::kUncachedPiece, base, err, &read_s);
    for (size_t i = 0; i < src.size(); ++i) base((int) i);   // every block made (or the allocation's end)
    alloc.join();
    if (!read_ok) return false;
    for (size_t i = 0; i < src.size(); ++i)
        if (bases[i] == nullptr) {
            err = "out of host memory for the routed experts";
            return false;
        }
    // BF16 experts (the MTP block's): each matrix through float into Q8_0 rows, gate, up (n_ff rows of n_latent), down
    std::atomic<size_t> next{0};
    std::vector<size_t> bf;
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i].bf16) bf.push_back(i);
    const size_t jobs = bf.size() * (size_t) g.n_expert;
    auto convert = [&] {
        for (size_t j; (j = next.fetch_add(1)) < jobs;) {
            const Src& s = src[bf[j / (size_t) g.n_expert]];
            const size_t e = j % (size_t) g.n_expert;
            uint8_t* dst = s.y->blob[e];
            lamina::core::q8_0_rows(GgmlType::BF16, s.g + e * s.gsz, g.n_ff_exp, g.n_latent, dst);
            lamina::core::q8_0_rows(GgmlType::BF16, s.u + e * s.gsz, g.n_ff_exp, g.n_latent, dst + s.y->fmt.up_off);
            lamina::core::q8_0_rows(GgmlType::BF16, s.d + e * s.dsz, g.n_latent, g.n_ff_exp, dst + s.y->fmt.down_off);
        }
    };
    if (jobs > 0) lamina::platform::run_workers((size_t) std::max(1, threads), convert);
    std::fprintf(stderr,
                 "lamina: Hy4-flash: %lld layers%s, dense weights on the GPU in %.1f s, the routed experts "
                 "(%.1f GiB, %.1f of it pinned%s) in host memory in %.1f s (read %s the file cache at %.1f GiB/s; "
                 "the blocks made in %.1f s beside)\n",
                 (long long) g.n_layers, m.has_mtp ? " and the MTP block" : "", dense_s, m.arena_gib,
                 (double) m.pinned / (double) (1ull << 30),
                 hot > 0 ? (", each layer's " + std::to_string(hot) + " most used experts pageable").c_str() : "",
                 ms_since(t0) / 1000.0 - dense_s, file_cache ? "through" : "past",
                 read_s > 0 ? (double) read_bytes / read_s / (double) (1ull << 30) : 0.0, alloc_s);
    return true;
}

// ------------------------------------------------------------------------------------------------ DFly2
bool load_dfly(const std::string& path, Model& m, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    lamina::hy4::DFlyConfig c;
    lamina::SafeTensors st;
    if (!lamina::hy4::read_dfly_config(std::filesystem::path(path).parent_path().string(), c, err) ||
        !st.open(path, err))
        return false;
    if (c.top_k != g.idx_top_k || c.width < 2 || c.width > kMaxT || c.mask < 0 || c.mask >= g.n_vocab) {
        err = "DFly: its top-k " + std::to_string(c.top_k) + " (the trunk's " + std::to_string(g.idx_top_k) +
              "), its block of " + std::to_string(c.width) + " rows or its mask token " + std::to_string(c.mask) +
              " does not fit this model";
        return false;
    }
    Model::DFly& d = m.dfly;
    d.target = c.kv_layers;
    d.mask = c.mask;
    d.width = c.width;
    const std::string P = "model.dfly_layers.";
    std::vector<float> v;
    std::vector<int64_t> sh;
    auto read = [&](const std::string& name, size_t dims) {
        if (!st.read(P + name, v, sh) || sh.size() != dims)
            throw std::runtime_error("DFly: " + name + " is missing, or not BF16 / F32 of " + std::to_string(dims) +
                                     " dimensions");
    };
    auto vec = [&](const std::string& name) -> const float* {
        read(name, 1);
        return m.weights.floats(v);
    };
    auto mat = [&](const std::string& name) -> Mat {
        read(name, 2);
        return q8_0_mat(m.weights, v.data(), sh[0], sh[1]);
    };
    try {
        d.layers.resize(d.target.size());
        for (size_t i = 0; i < d.target.size(); ++i) {
            const int t = d.target[i];
            if (t < 0 || t >= g.n_layers || g.swa[(size_t) t] || !g.has_indexer(t)) {
                err = "DFly: its target layer " + std::to_string(t) + " is not a sparse layer with an indexer";
                return false;
            }
            Layer& y = d.layers[i];
            const Layer& tl = m.layers[(size_t) t];
            const std::string p = std::to_string(i) + ".";
            y.il = t;   // the trunk layer it reads
            y.H = tl.H;
            y.theta = tl.theta;
            y.attn_norm = vec(p + "input_layernorm.weight");
            y.ffn_norm = vec(p + "post_attention_layernorm.weight");
            y.q_a = mat(p + "self_attn.q_a_proj.weight");
            y.q_a_norm = vec(p + "self_attn.q_a_layernorm.weight");
            y.q_b = mat(p + "self_attn.q_b_proj.weight");
            y.kv_a = mat(p + "self_attn.kv_a_proj_with_mqa.weight");
            y.kv_a_norm = vec(p + "self_attn.kv_a_layernorm.weight");
            y.wo = mat(p + "self_attn.o_proj.weight");
            y.gate = mat(p + "self_attn.linear_gate.weight");
            y.sinks = vec(p + "self_attn.learnable_sink_param");
            y.post_attn = vec(p + "self_attn.post_proj_norm.weight");
            y.f_gate = mat(p + "mlp.gate_proj.weight");
            y.f_up = mat(p + "mlp.up_proj.weight");
            y.f_down = mat(p + "mlp.down_proj.weight");
            // kv_b [H (nope + v), latent] -> k_b [H][latent][nope] (each head's block transposed), v_b [H][v][latent]
            read(p + "self_attn.kv_b_proj.weight", 2);
            const int64_t H = y.H, nope = g.nope(), vh = g.v_head, lat = hy4k::kLatent;
            if (sh[0] != H * (nope + vh) || sh[1] != lat) {
                err = "DFly: layer " + std::to_string(i) + "'s kv_b_proj is not [" + std::to_string(H * (nope + vh)) +
                      ", " + std::to_string(lat) + "]";
                return false;
            }
            std::vector<float> kb((size_t) (H * lat * nope)), vb((size_t) (H * vh * lat));
            for (int64_t h = 0; h < H; ++h) {
                const float* blk = v.data() + (size_t) (h * (nope + vh) * lat);
                for (int64_t j = 0; j < lat; ++j)
                    for (int64_t k = 0; k < nope; ++k)
                        kb[(size_t) ((h * lat + j) * nope + k)] = blk[(size_t) (k * lat + j)];
                std::memcpy(vb.data() + (size_t) (h * vh * lat), blk + (size_t) (nope * lat), (size_t) (vh * lat) * 4);
            }
            y.k_b = q8_0_mat(m.weights, kb.data(), H * lat, nope);
            y.v_b = q8_0_mat(m.weights, vb.data(), H * vh, lat);
        }
        d.eh_proj = mat("mtp_fusion.eh_proj.weight");
        d.enorm = vec("mtp_fusion.enorm.weight");
        d.hnorm = vec("mtp_fusion.hnorm.weight");
        d.fgate = vec("mtp_fusion.gate");
        d.hc_gate = mat("hidden_correction.gate_proj.weight");
        d.hc_up = mat("hidden_correction.up_proj.weight");
        d.hc_down = mat("hidden_correction.down_proj.weight");
        d.hc_hnorm = vec("hidden_correction.hidden_norm.weight");
        d.hc_enorm = vec("hidden_correction.embed_norm.weight");
        d.norm = vec("final_norm.weight");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaDeviceSynchronize());
    d.on = true;
    std::fprintf(stderr,
                 "lamina: DFly2: %zu layers on the trunk's layers %d .. %d, its FFN %d, a block of %d rows, in "
                 "%.1f s\n",
                 d.layers.size(), d.target.front(), d.target.back(), d.layers[0].f_gate.n_out, d.width,
                 ms_since(t0) / 1000.0);
    return true;
}

}   // namespace lamina::hy4
