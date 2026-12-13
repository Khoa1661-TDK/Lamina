// src/program/flash_engine.cpp - see flash_engine.hpp.
#include "flash_engine.hpp"

#include "device_owners.hpp"
#include "draft_dump.hpp"
#include "drive.hpp"
#include "family_switch.hpp"
#include "flash_options.hpp"
#include "kv_grow.hpp"
#include "lamina/artifact/draft_layer.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/core/pack_image.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/split_head.hpp"
#include "lamina/core/tier_gpu.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/experts.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/options.hpp"
#include "lamina/program/prompt_plan.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"
#include "prompt_buffers.hpp"
#include "prompt_path.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using lamina::program::serve_print;

namespace lamina::program {
namespace {

using Clock = std::chrono::steady_clock;

/// A per-tier option's value for tier `t` (--second-gpu's order): its list's t-th, the last one for the tiers past it.
double tier_value(const std::vector<double>& v, size_t t) { return v.empty() ? 0.0 : v[std::min(t, v.size() - 1)]; }

/// Whether tier `t` sleeps under its threshold (its card's sleep): a tier after the first, in a run whose experts move.
bool tier_sleeps(const Options& o, const Resolved& rv, size_t t) {
    return t > 0 && rv.adapt_every > 0 && !o.deterministic_adapt;
}

/// What a Flash-Next run sets in the process-wide variables of the code it shares with the process: the session's
/// and the drafter's K/V (its format, whether it grows and from how many cells), the prompt path's buffers (the
/// hyper-connections in 8 bits) and every rope kernel (the scaling).  The start decides each where it does and
/// applies them at once, before the session is sized; the next run in lamina's process applies its own.
struct ProcessConfig {
    lamina::core::KvFormat kv = lamina::core::KvFormat::F16;   // --kv
    bool kv_elastic = false;                                   // --kv-grow, where it can run
    int64_t kv_elastic_init = 16384;                           // its first cells (LAMINA_KV_GROW_INIT)
    bool hc_q8 = false;                                        // --hc-q8
    lamina::kernels::RopeScaling rope;                         // --rope-scaling and its knobs, validated
};
void apply_process_config(const ProcessConfig& c) {
    lamina::core::qsa_set_kv_format(c.kv);
    lamina::core::qsa_set_kv_elastic(c.kv_elastic, c.kv_elastic_init);
    lamina::prefill::set_hc_q8(c.hc_q8);
    lamina::kernels::rope_scaling_set(c.rope);
}

// The CUDA stack reservation: a context keeps cudaLimitStackSize bytes (1 KiB by default) for every thread its SMs
// can hold, 122 MiB on the 3090 and 104 MiB on the 5070 Ti.  The engine's kernels need at most kStackBytes (cuobjdump
// -res-usage of the build: llama.cpp's MMQ tiles, 104 bytes on sm_120 and 88 on sm_86, past a tuning-only instance;
// the matrix products keep no frame; from a limit of 0, requests of both models raised it to 64 at most on either
// GPU), so each GPU gets that before the caches size themselves from the free VRAM.  Not 0: a kernel with a larger
// frame than the limit makes the driver grow the reservation at its first
// launch, mid-request (a resize can wait for the device's queued work).
constexpr size_t kStackBytes = 104;
// The expert cache of a main GPU that shares the system's memory: the elastic K/V's and the prompt path's floor (128
// slots kept), its experts read where they lie past it
constexpr int64_t kUmaCacheSlots = 128;
// The threads that read the model file at a start: the token embedding's and the expert arena's (LAMINA_LOAD_THREADS
// sets the arena's)
constexpr int kLoadThreads = 6;
size_t g_stack_set[64] = {};   // the limit each GPU took (the driver rounds it up to 16 bytes)
bool set_stack_limit(int dev) {
    const lamina::core::OnDevice on(dev);
    return cudaDeviceSetLimit(cudaLimitStackSize, kStackBytes) == cudaSuccess &&
           (dev < 0 || dev >= 64 || cudaDeviceGetLimit(&g_stack_set[dev], cudaLimitStackSize) == cudaSuccess);
}
// Says once a GPU's limit was grown by a kernel's frame: raise kStackBytes past that kernel's (cuobjdump -res-usage).
}   // namespace

void check_stack_limit(int dev) {
    static bool warned[64] = {};
    const lamina::core::OnDevice on(dev);
    size_t now = 0;
    if (dev >= 0 && dev < 64 && cudaDeviceGetLimit(&now, cudaLimitStackSize) == cudaSuccess && now > g_stack_set[dev] &&
        !warned[dev]) {
        warned[dev] = true;
        std::fprintf(stderr,
                     "lamina: warning: a kernel grew GPU %d's CUDA stack limit from %zu to %zu "
                     "bytes a thread (the driver resizes it at that kernel's first launch)\n",
                     dev, g_stack_set[dev], now);
    }
}

/// LAMINA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized).
/// LAMINA_TRACE=2 also waits for the device at each mark and names the first step after which it reports an error:
/// a sticky failure that surfaces in a later, unrelated call is pinned to the step that ran the faulting work.
void mem_mark(const char* where) {
    static const char* const env = std::getenv("LAMINA_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    lamina::core::device_mem_info(&free_b, &total_b);
    std::fprintf(stderr, "lamina trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
    if (env[0] == '2') {
        const cudaError_t sync_e = cudaDeviceSynchronize();
        const cudaError_t last_e = cudaGetLastError();
        std::fprintf(stderr, "lamina trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == cudaSuccess && last_e == cudaSuccess ? "ok" : "ERROR", where, cudaGetErrorString(sync_e),
                     cudaGetErrorString(last_e));
    }
}

void print_sections(const char* stage, const lamina::prefill::PrefillStats& now,
                    const lamina::prefill::PrefillStats* before) {
    std::fprintf(stderr, "lamina: prefill GPU ms by section%s:", stage);
    for (int i = 0; i < lamina::prefill::kPsCount; ++i)
        std::fprintf(stderr, "%s %s %.1f", i ? ";" : "", lamina::prefill::prefill_section_name(i),
                     now.ms_section[i] - (before != nullptr ? before->ms_section[i] : 0.0));
    std::fprintf(stderr, "\n");
}

int FlashEngine::start() {
    if (const int rc = select_gpus(); rc != 0) return rc;
    if (const int rc = read_model(); rc != 0) return rc;
    if (const int rc = make_session(); rc != 0) return rc;
    if (const int rc = open_ple(); rc != 0) return rc;
    if (const int rc = place_experts(); rc != 0) return rc;
    if (const int rc = load_drafter(); rc != 0) return rc;
    if (const int rc = probe_tiers(); rc != 0) return rc;
    if (const int rc = make_host(); rc != 0) return rc;
    if (const int rc = size_cache(); rc != 0) return rc;
    if (const int rc = fill_cache(); rc != 0) return rc;
    if (const int rc = make_drive(); rc != 0) return rc;
    if (const int rc = upload_residency(); rc != 0) return rc;
    if (const int rc = make_tiers(); rc != 0) return rc;
    arena_src.release_files();   // (the start's reads of the model's files done)
    return 0;
}

// the GPUs: the main one, the tiers named (their contexts made beside the loads), the stack limit
int FlashEngine::select_gpus() {
    // exact: a prompt's experts on the main GPU, whatever it holds (llama.cpp's MMQ kernels round them differently on
    // the second GPU, so a residency would show in the output)
    if (o.expert_math == "exact") rv.no_prompt_offload = true;
    // every routed expert on the CPU: no tier may bring one back to a GPU
    if (o.disable_hit && (!rv.tier_names.empty() || rv.adapt_every > 0)) {
        std::fprintf(stderr, "lamina: --disable-hit: no second GPU, no adaptive tier\n");
        rv.tier_names.clear();
        rv.tier_cards.clear();
        rv.adapt_every = 0;
    }
    // how this build's ggml rounds the Q5_K dot's mins: --expert-math exact's Q5_K kernels need it known (below)
    q5k_mins = lamina::kernels::cpu::ggml_q5_K_mins_rounding();
    // every CUDA call from here on uses this device; the adaptive tier sets it on its own thread too
    gpus = lamina::core::list_gpus();
    std::string gpu_why;
    const char* const main_flag = o.cards.empty() ? "--main-gpu" : "--gpu";   // the flag that named it, for its words
    const char* const tier_flag = o.cards.empty() ? "--second-gpu" : "--gpu";
    // none named: lamina -m's pick, a card without a display and with the most VRAM
    const int picked = o.main_gpu_name.empty() ? lamina::core::pick_main_gpu(gpus) : -1;
    const std::string main_spec = !o.main_gpu_name.empty() ? o.main_gpu_name : std::to_string(std::max(0, picked));
    rv.main_gpu = lamina::core::find_gpu(gpus, main_spec, gpu_why);
    if (rv.main_gpu < 0 || cudaSetDevice(rv.main_gpu) != cudaSuccess) {
        std::fprintf(stderr, "lamina: %s %s: %s\n", main_flag, main_spec.c_str(),
                     rv.main_gpu < 0 ? gpu_why.c_str() : "cannot use it");
        return 2;
    }
    if (const std::string no = lamina::core::gpu_unusable(rv.main_gpu); !no.empty()) {
        std::fprintf(stderr, "lamina: %s %s: GPU %d, %s: %s\n", main_flag, main_spec.c_str(), rv.main_gpu,
                     gpus[(size_t) rv.main_gpu].name.c_str(), no.c_str());
        return 2;
    }
    {
        const lamina::core::GpuInfo& gi = gpus[(size_t) rv.main_gpu];
        std::fprintf(stderr, "lamina: main GPU %d, %s (%s, %s)%s\n", rv.main_gpu, gi.name.c_str(), gi.bus_id.c_str(),
                     gi.uuid.c_str(), picked >= 0 ? ": none named, one without a display and with the most VRAM" : "");
    }
    // the GPU tiers: the ones named, a name no visible GPU answers to (a card taken out, a failed driver) left out, or
    // with "auto" every other GPU, ordered by the probe below (and one this build's kernels do not run on left out
    // once its context is made)
    // (each tier's card goes with it: its settings stay its own whichever tiers are left out)
    tier_auto = rv.tier_names.size() == 1 && rv.tier_names[0] == "auto";
    std::vector<lamina::program::GpuCard> kept_cards;
    auto card_of = [&](size_t i) {
        if (i < rv.tier_cards.size()) return rv.tier_cards[i];
        lamina::program::GpuCard card;
        card.name = rv.tier_names[i];
        return card;
    };
    for (const lamina::core::GpuInfo& gi : gpus)
        if (tier_auto && gi.ordinal != rv.main_gpu) {
            rv.tier_gpus.push_back(gi.ordinal);
            kept_cards.push_back(card_of(0));
        }
    if (tier_auto && rv.tier_gpus.empty()) std::fprintf(stderr, "lamina: %s auto: no other GPU\n", tier_flag);
    for (size_t i = 0; i < rv.tier_names.size() && !tier_auto; ++i) {
        const int d = lamina::core::find_gpu(gpus, rv.tier_names[i], gpu_why);
        const bool twice = std::find(rv.tier_gpus.begin(), rv.tier_gpus.end(), d) != rv.tier_gpus.end();
        const bool full = (int) rv.tier_gpus.size() == lamina::core::kMaxGpuTiers;
        if (d < 0 || d == rv.main_gpu || twice || full) {
            const std::string why = d < 0              ? gpu_why
                                    : d == rv.main_gpu ? "it is the main GPU"
                                    : twice ? "it is named twice"
                                            : "the tiers are at most " + std::to_string(lamina::core::kMaxGpuTiers);
            std::fprintf(stderr, "lamina: %s %s left out: %s\n", tier_flag, rv.tier_names[i].c_str(), why.c_str());
            if (card_of(i).has_vram_only()) {   // the experts it would hold have no other home
                std::fprintf(stderr, "lamina: --gpu %s: its vram-only experts need that GPU\n",
                             lamina::program::gpu_card_text(card_of(i)).c_str());
                return 2;
            }
            continue;
        }
        rv.tier_gpus.push_back(d);
        kept_cards.push_back(card_of(i));
    }
    rv.tier_cards = std::move(kept_cards);
    // --second-gpu-pin-gib: the vram-only experts of the tier that comes first once the unusable ones are left out
    // and auto's are ordered by their links (each tier's settings), unless its card gives its own
    first_tier_pins =
        rv.tier_cards.empty() || rv.tier_cards[0].has_vram_only() ? 0 : (uint64_t) (o.second_gpu_pin_gib * kGiB);
    rv.second_gpu = rv.tier_gpus.empty() ? -1 : rv.tier_gpus[0];
    // the VRAM the main GPU keeps free: the command line's, else the card's (more where the desktop draws on it)
    if (rv.vram_reserve_mib < 0) rv.vram_reserve_mib = (int) (lamina::core::gpu_default_reserve(rv.main_gpu) >> 20);
    // A main GPU that shares the system's memory (the DGX Spark's GB10, a Jetson) reads the RAM experts where they lie
    // at its own memory's rate: no second copy of them in its "VRAM" (the same memory) - every expert the cache does
    // not hold read in place (--pcie-frac 1, --pcie-mode direct), a cache of kUmaCacheSlots, the prompt path's buffers
    // its own (they cannot borrow from that cache)
    rv.uma = lamina::core::gpu_shares_memory(rv.main_gpu);
    if (rv.pcie_mode.empty()) rv.pcie_mode = rv.uma ? "direct" : "kernel";
    if (rv.uma) rv.prefill_borrow = false;
    if (!set_stack_limit(rv.main_gpu)) {   // the second GPU's before its tier sizes itself
        std::fprintf(stderr, "lamina: cannot set the CUDA stack limit\n");
        return 2;
    }
    // the GPU tiers' contexts, each made on a thread of its own beside the loads: a first CUDA call took ~2 s here (the
    // head split's or the tier's, whichever came first), there asked whether this build's kernels run on each.  Joined
    // before either, and on any return.
    tier_unusable = std::vector<std::string>(rv.tier_gpus.size());
    for (size_t i = 0; i < rv.tier_gpus.size(); ++i)
        second_ctx.t.emplace_back(
            [dev = rv.tier_gpus[i], &no = tier_unusable[i]] { no = lamina::core::gpu_unusable(dev); });
    return 0;
}

// the model: its file checked, the pack, the experts' layout, the embedding, the weights, the control vector
int FlashEngine::read_model() {
    if (o.native_preset.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL.gguf is required\n");
        return 2;
    }
    {
        try {
            // (a PLE table's file named: the model's own table shard may be missing, llama.cpp's --ple)
            native_shards = lamina::gguf_split_paths(o.native_preset, !rv.ple_gguf.empty());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "lamina: --native: %s\n", e.what());
            return 2;
        }
        if (rv.ple_gguf.empty()) rv.ple_gguf = lamina::kernels::ple_table_shard(native_shards);
        if (rv.ple_gguf.empty()) {
            std::fprintf(stderr, "lamina: no shard of the --native model holds per_layer_token_embd; "
                                 "name the file with --ple-gguf\n");
            return 2;
        }
    }
    // P7 audit: positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "lamina: --max-context must be below 2^31\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "lamina: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    if (rv.expert_cache < -1 || o.pool_workers < 0) {
        std::fprintf(stderr, "lamina: invalid --expert-cache or --pool-workers\n");
        return 2;
    }

    // what the file must hold for this path, before anything is allocated or read (lamina check says the same of
    // it): its pack, its experts' and dense matrices' formats, its tables and the tensors the windows read.  The pack
    // the check builds is the run's (core::PackImage: the index and the expert table, dense.bin's bytes made as the
    // loader reads them; nothing on disk).
    {
        const Clock::time_point t0 = Clock::now();
        lamina::core::FileCheckOptions fo;
        fo.ple_gguf = rv.ple_gguf;
        fo.hc_q8 = o.hc_q8;
        fo.expert_exact = o.expert_math == "exact";
        fo.mtp = rv.file_mtp(o);
        if (const std::string e = lamina::core::flash_file_problem(native_shards, fo, &pack_image); !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 1;
        }
        // the dequantized ones are rounded to the engine's form
        // (UD-Q4_K_XL's Q8_0 projections; GSQ-RCO files have none)
        size_t converted = 0, dequantized = 0;
        for (const lamina::core::PackImage::Piece& p : pack_image.pieces()) {
            converted += p.conv != lamina::core::PackImage::Conv::Copy;
            dequantized += p.dequantized();
        }
        std::fprintf(stderr,
                     "lamina: the file checked and %s in %.0f ms: %zu float tensors (dense.bin %.0f MiB; %zu converted "
                     "to the engine's form, %zu of them dequantized), %zu served from the GGUF\n",
                     pack_image.where().c_str(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     pack_image.pieces().size(), (double) pack_image.dense_bytes() / kMiB, converted, dequantized,
                     pack_image.served());
    }
    {   // the model's tokens: an answer's end (unless --eos-ids names others), the chat grammar's, the PLE hash's end
        const lamina::GgufFile meta(native_shards[0]);
        if (rv.eos_ids.empty()) rv.eos_ids = meta.end_ids();
        rv.chat = meta.chat_tokens();
        // and its geometry: every size below is the file's (flash_file_problem has checked it against the kernels'),
        // and its PLE hash's constants
        std::string e = lamina::read_geometry(meta, g);
        if (e.empty()) e = lamina::kernels::ple_consts_read(meta, ple_consts);
        if (const lamina::MetaValue* v = meta.get("qwen4exp.context_length"); v != nullptr && v->is_int() && v->u > 0)
            trained_ctx = (int64_t) v->u;
        if (!e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 1;
        }
    }
    // the drafter named: not there, another model's or of a kind no path runs, said before the weights load;
    // Qwen4-35B-A3B's DFlash2 block drafter in the draft layer's place
    if (!rv.mtp.empty()) {
        const int shape = lamina::core::compiled_shape(g);   // (one of them: flash_file_problem refuses another)
        const bool flash_next = shape == lamina::core::kShapeFlashNext;
        using K = lamina::DrafterKind;
        if (const std::string e = lamina::drafter_mismatch(
                o.mtp_flag, rv.mtp,
                flash_next ? std::vector<K>{K::DraftLayer} : std::vector<K>{K::DraftLayer, K::DFlash2},
                lamina::core::kShapeTitles[shape],
                flash_next
                    ? (std::string("its draft layer, ") + kDraftLayerFile + ", or its MTP head, an mtp-*.gguf").c_str()
                    : "its MTP block, in the model's file or an mtp-*.gguf of its own, or a DFlash2 block "
                      "drafter");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 1;
        }
        if (lamina::drafter_kind(rv.mtp) == K::DFlash2) rv.dflash = std::exchange(rv.mtp, std::string());
    }
    // --serve without a --max-context serves the model's trained context (Qwen4-35B-A3B's 1,048,576; Flash-Next's
    // 262,144, as the option's default) as far as the QSA selection takes cells; KvGrow fits it to the main GPU, and
    // make_session keeps the default where the K/V cannot grow
    {
        const int64_t cells = lamina::kernels::qsa_select_max_cells(lamina::kernels::qsa_shapes(g));
        if (o.max_context_fit && trained_ctx > rv.max_context)
            rv.max_context = std::max(rv.max_context, std::min(trained_ctx, cells));
        if (rv.max_context > cells) {
            std::fprintf(stderr, "lamina: --max-context %lld is past the QSA selection's %lld cells on this GPU\n",
                         (long long) rv.max_context, (long long) cells);
            return 2;
        }
    }
    const std::string pack_name = pack_image.where();
    // Where the experts live.  The pack keeps every quantized tensor in its GGUF form (the dense
    // projections, head and embedding come from the model file), and its experts run in verify windows only (--spec).
    {
        if (pack_image.hadamard().any())
            std::fprintf(stderr, "lamina: Hadamard-folded experts, their inputs rotated per %d values\n",
                         pack_image.hadamard().block);
        if (!lamina::kernels::cpu::expert_layout_of(pack_image.experts(), g.n_layers, pack_image.hadamard(), xlay,
                                                    err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // the run's expert math, each layer's: the GPU's kernels and the CPU pool's SwiGLU read it there (each
        // layer's formats have the kernels it asks for: flash_file_problem)
        for (lamina::kernels::cpu::NativeFmt& f : xlay.fmt) f.exact = o.expert_math == "exact";
    }
#if LAMINA_X86
    if (!lamina::kernels::cpu::cpu_avx512_ok())
        std::fprintf(stderr, "lamina: this CPU has no AVX-512: the expert kernels run on AVX2\n");
#endif
    {
        if (o.spec < 2 || (rv.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "lamina: the engine needs --spec T (T >= 2) and --prefill CHUNK\n");
            return 2;
        }
        if (!native_embed.load(native_shards, g.n_embd, g.n_vocab, kLoadThreads, o.no_file_cache, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "lamina: %s: the experts' largest blob %.2f MB, token embedding type %d in mapped "
                     "host memory (%.0f MiB)\n",
                     pack_name.c_str(), (double) xlay.max_blob / 1e6, native_embed.type(),
                     (double) native_embed.bytes() / kMiB);
    }
    // the tensors served in their GGUF form are not loaded from the pack
    std::set<std::string> skip;
    {
        if (!lamina::core::NativeDense::served_names(native_shards, true, skip, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        skip.insert("output.weight");
        if (o.hc_q8 && !lamina::core::HcQ8::names(native_shards, skip, err)) {   // their 8-bit planes instead
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        skip.insert("token_embd.weight");
    }
    uint64_t pool_bytes = 0;
    const std::set<std::string>* skipped = skip.empty() ? nullptr : &skip;
    if (!lamina::core::WeightTable::pool_bytes(pack_image, pool_bytes, err, skipped)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    // The engine may run in the server's process (lamina), which starts it again after an unload: what it holds outside
    // its objects (device buffers, the main stream, the image position tables, the elastic K/V's ranges) has an owner
    // (device_owners.hpp) declared before the objects that use it, which gives it back at every return.
    if (!arena.alloc(pool_bytes)) {
        std::fprintf(stderr, "lamina: cudaMalloc(%llu) for the weight arena failed\n", (unsigned long long) pool_bytes);
        return 1;
    }
    if (!wt.load(pack_image, arena.get(), pool_bytes, err, skipped)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr,
                 "lamina: %llu MiB of weights loaded from %s (%zu canonical tensors skipped: "
                 "served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), pack_name.c_str(), skip.size());
    {
        if (!native_dense.load(native_shards, wt, err, true)) {
            std::fprintf(stderr, "lamina: native dense projections: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "lamina: %zu native projection matrices, %.2f MiB of weights\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0));
    }
    if (o.hc_q8) {
        if (!hc_q8.load(native_shards, wt, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "lamina: %zu hyper-connection matrices in 8 bits (%zu as the GGUF stores them), "
                     "%.2f MiB\n",
                     hc_q8.matrices(), hc_q8.stored_q8_0(), (double) hc_q8.bytes() / kMiB);
    }

    // a control vector: layer weights the verify windows and the prompt path apply (and a prompt split copies)
    if (!o.cvec.files.empty()) {
        if (!cvec.load(o.cvec, g, wt, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 2;
        }
        const lamina::core::ControlVectorTables& t = cvec.tables();
        for (const std::string& w : t.warnings) std::fprintf(stderr, "lamina: control vector: %s\n", w.c_str());
        std::string files;
        for (const auto& f : o.cvec.files)
            files += (files.empty() ? "" : ", ") + f.path + " x " + std::to_string(f.scale);
        std::fprintf(stderr, "lamina: control vector (%s%s), layers %lld..%lld (%zu steered): %s\n",
                     o.cvec.project ? "project" : "add",
                     o.cvec.single >= 0 ? (", the direction of layer " + std::to_string(o.cvec.single)).c_str() : "",
                     (long long) t.first, (long long) t.last, t.layers.size(), files.c_str());
    }

    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (lamina/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    // --prompt-split's later stages run rope kernels on their GPUs: a copy of the table on each (PromptPath::setup)
    if (o.vision) {
        const int64_t cells = rv.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (!mrope.add(rv.main_gpu, mrope_host)) {
            std::fprintf(stderr, "lamina: cannot allocate the image position table\n");
            return 1;
        }
    }
    if (rv.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "lamina: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) rv.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }
    return 0;
}

// the session: the elastic K/V, the rope scaling, the process-wide settings, the state and the main stream
int FlashEngine::make_session() {
    // ---- the elastic K/V (--kv-grow): set before the session and the drafter are sized.  With --serve (the CLI path
    // does not grow), a profiled cache that can give slots up, and every expert in RAM for the CPU to compute the ones
    // it gives up.  The ranges are the main GPU's alone: nothing here reads another card's memory directly (the
    // second GPU's tier gets its rows through the host), so --second-gpu keeps it.
    int64_t kv_elastic_init = 16384;
    {
        const char* ev = std::getenv("LAMINA_KV_GROW");
        const bool asked = !o.no_kv_grow && (ev != nullptr && ev[0] != '\0' ? ev[0] != '0' : o.kv_grow);
        kv_elastic = asked && o.serve && !o.expert_profile.empty() && rv.expert_cache != 0 && !o.disable_hit &&
                     lamina::core::vmm_available();
        if (asked && !kv_elastic)
            std::fprintf(stderr, "lamina: --kv-grow is off here: it needs --serve, --expert-profile, an expert "
                                 "cache with GPU hits (not --disable-hit) and CUDA virtual memory\n");
        if (const char* iv = std::getenv("LAMINA_KV_GROW_INIT"); iv != nullptr && std::atoll(iv) > 0)
            kv_elastic_init = std::atoll(iv);
        // a K/V that cannot grow is allocated whole now: the option's default context, not a longer trained one
        if (!kv_elastic) rv.max_context = std::min(rv.max_context, o.max_context);
    }

    // ---- the rope scaling, validated as a whole: the captured graphs bake the rotation kernels' arguments
    lamina::kernels::RopeScaling rope_cfg;
    {
        using RST = lamina::kernels::RopeScalingType;
        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "lamina: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }
        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "lamina: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }
        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "lamina: --rope-scale %g must be >= 1 (it extends the context)\n", o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "lamina: --rope-freq-base must be a base above 1 (0: the file's)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "lamina: invalid rope scaling knob (see usage)\n");
            return 2;
        }
        if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;
        rope_cfg.freq_base = o.rope_freq_base > 0 ? o.rope_freq_base : g.rope_base;
        rope_cfg.orig_ctx = o.yarn_orig_ctx > 0 ? o.yarn_orig_ctx : (double) trained_ctx;
        rope_cfg.freq_scale_in = o.rope_freq_scale;
        rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
        rope_cfg.attn_factor = o.yarn_attn_factor;
        rope_cfg.beta_fast = o.yarn_beta_fast;
        rope_cfg.beta_slow = o.yarn_beta_slow;
        if (const char* why = lamina::kernels::rope_scaling_invalid(rope_cfg)) {
            std::fprintf(stderr,
                         "lamina: invalid rope scaling configuration: %s (factor %g, base %g, "
                         "original context %g)\n",
                         why, rope_cfg.factor, rope_cfg.freq_base, rope_cfg.orig_ctx);
            return 2;
        }
        if (rope_cfg.type != RST::None) {
            const char* tn = rope_cfg.type == RST::YaRN ? "yarn" : "linear";
            std::fprintf(stderr,
                         "lamina: rope scaling %s, factor %.6g (freq_scale %.6g, mscale %.6f), "
                         "--max-context %lld against a trained context of %.0f\n",
                         tn, rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.mscale(), (long long) rv.max_context,
                         rope_cfg.orig_ctx);
        } else if (o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0) {
            std::fprintf(stderr, "lamina: note: --rope-scaling none, so the scaling knobs have no effect\n");
        }
    }
    {   // what the run gives the code it shares with the process, before the session and the drafter are sized
        ProcessConfig pc;
        pc.kv = o.kv == "int8"   ? lamina::core::KvFormat::Int8
                : o.kv == "k8v4" ? lamina::core::KvFormat::K8V4
                : o.kv == "q4_0" ? lamina::core::KvFormat::Q4
                                 : lamina::core::KvFormat::F16;
        pc.kv_elastic = kv_elastic;
        pc.kv_elastic_init = kv_elastic_init;
        pc.hc_q8 = o.hc_q8;
        pc.rope = rope_cfg;
        apply_process_config(pc);
    }
    if (!sbuf.alloc(lamina::core::session_bytes(g, rv.max_context))) {
        std::fprintf(stderr, "lamina: session state allocation failed\n");
        return 1;
    }
    kv_pools.emplace();
    ss_free.emplace(SessionFree{ss});
    // the engine's own non-blocking stream: on WDDM the legacy default stream costs ~8x a launch
    if (!main_stream.create(cudaStreamNonBlocking)) {
        std::fprintf(stderr, "lamina: cannot create the main stream\n");
        return 1;
    }
    main_cs = (void*) main_stream.get();
    if (lamina::core::session_init(g, rv.max_context, g.n_expert_used, sbuf.get(), ss) == 0) {
        std::fprintf(stderr, "lamina: session_init failed\n");
        return 1;
    }
    // a run starts from a zeroed state (#167): a native pack's prompt goes through the batched path and verify
    // windows, which zero nothing, and the cudaMalloc'd state holds whatever the allocator last held
    lamina::core::session_zero(ss, g, main_cs);
    if (cudaStreamSynchronize(main_stream.get()) != cudaSuccess) {
        std::fprintf(stderr, "lamina: zeroing the session state failed\n");
        return 1;
    }
    return 0;
}

// the PLE
int FlashEngine::open_ple() {
    // ================================ THE PLE ================================
    //
    // **WITHOUT IT THE ENGINE RUNS A DIFFERENT MODEL**: its layer (ple.layers: 1) carries six `blk.N.ple_*` tensors,
    // the whole module was built and parity-tested, and nothing called it.  Everything below is construction - the
    // table is a mapping of the ORIGINAL second GGUF shard, the six weights are already loaded in the arena, and the
    // history is the session's.
    {
        lamina::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "mmap"  ? lamina::kernels::PleIo::Mmap
                   : o.ple_io == "ram" ? lamina::kernels::PleIo::Ram
                                       : lamina::kernels::PleIo::Direct;
        if (!ple_table.open(rv.ple_gguf, err, pio)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // a token's 16 rows make one n_embd-wide vector, and every head's rows are in the table
        if ((int64_t) ple_table.head_dim() * lamina::kernels::PLE_N_HEADS != g.n_embd) {
            std::fprintf(stderr, "lamina: the PLE table's rows are %d values; this model's are %lld (n_embd / %d)\n",
                         ple_table.head_dim(), (long long) (g.n_embd / lamina::kernels::PLE_N_HEADS),
                         lamina::kernels::PLE_N_HEADS);
            return 1;
        }
        for (int h = 0; h < lamina::kernels::PLE_N_HEADS; ++h)
            if (ple_consts.offset[h] + ple_consts.vocab[h] > ple_table.rows()) {
                std::fprintf(stderr, "lamina: the PLE table's %llu rows end before its head %d's (%llu)\n",
                             (unsigned long long) ple_table.rows(), h,
                             (unsigned long long) (ple_consts.offset[h] + ple_consts.vocab[h]));
                return 1;
            }
        const std::string pl = "blk." + std::to_string(g.ple_layer) + ".";
        const lamina::core::WeightRef* wk = wt.find(pl + "ple_key.weight");
        const lamina::core::WeightRef* wv = wt.find(pl + "ple_value.weight");
        const lamina::core::WeightRef* wnk = wt.find(pl + "ple_norm_key.weight");
        const lamina::core::WeightRef* wnq = wt.find(pl + "ple_norm_query.weight");
        const lamina::core::WeightRef* wnc = wt.find(pl + "ple_norm_conv.weight");
        const lamina::core::WeightRef* wc = wt.find(pl + "ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr,
                         "lamina: the pack has no %sple_* tensors, so the PLE cannot be wired - and running without "
                         "it is a DIFFERENT MODEL\n",
                         pl.c_str());
            return 1;
        }
        if (wk->kind != lamina::core::WeightKind::Native) {
            // the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else {
            // Q2_0 in the Q2_0 file, Q8_0 in UD-Q4_K_XL
            if (!wk->native_data || !lamina::kernels::native_mmvq_supported(wk->native_type)) {
                std::fprintf(stderr, "lamina: native PLE key is absent or incompatible\n");
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        ss.ple.consts = ple_consts;
        ss.ple.table = &ple_table;
        ss.ple.hist = ss.ple_hist;
        if (!ss.ple.ready()) {
            std::fprintf(stderr, "lamina: the PLE run is not ready after construction\n");
            return 1;
        }
        std::fprintf(stderr, "lamina: PLE on, table %llu rows of %s\n", (unsigned long long) ple_table.rows(),
                     rv.ple_gguf.c_str());
    }
    return 0;
}

// the experts in RAM: the vram-only pins, the arena and its loads
int FlashEngine::place_experts() {
    // ---- the CPU expert pool
    //
    // The experts are read from the model's GGUF into a resident arena (ArenaExpertSource): memory the engine
    // owns, which the OS has no cheaper reason to evict.  A mapping of the experts' file ran the pool 1.8x slower warm
    // and 3.7x cold: mapped file pages are the first the OS reclaims.
    // ---- vram-only (--gpu's key; --vram-pin-gib, --second-gpu-pin-gib): the profile's hottest experts live only in
    // VRAM.  Each card's go into its lowest slots, where nothing evicts them, lends them to the prompt path or gives
    // them to the K/V; that GPU computes them whenever they are routed, and the arena leaves them out (each GiB pinned
    // is a GiB of RAM).  The main GPU's are the profile's first, a tier's the ones right after the cards' before it:
    // each card holds the experts it holds without pins (the main one, the faster, the hottest).  So with pins the
    // arena loads once the main GPU's cache is sized, just before its fill.  A tier's pins need its share of the
    // prompts: the first tier's is the prompt path's offload, the second's --prompt-tiers 2 (a fourth GPU has none).
    pinning = o.vram_pin_gib > 0 || o.vram_pin_auto || first_tier_pins > 0;
    {
        std::string why;
        if (o.vram_pin_auto) pin_auto = -1;
        if (first_tier_pins > 0 && rv.no_prompt_offload)
            why = "--second-gpu-pin-gib: the first tier's vram-only experts need the prompt path's share there (not "
                  "--no-prompt-offload, nor --expert-math exact)";
        for (size_t t = 0; t < rv.tier_cards.size() && why.empty(); ++t) {
            const lamina::program::GpuCard& c = rv.tier_cards[t];
            if (!c.has_vram_only()) continue;
            pinning = true;
            const std::string card = "--gpu " + lamina::program::gpu_card_text(c) + ": ";
            const double sleep_us = c.sleep ? *c.sleep * 1e6 : tier_value(o.second_gpu_sleep_us, t);
            if (c.vram_only_auto && pin_auto != -2) why = "vram-only=auto on one card only";
            else if (t >= 2)
                why = card + "vram-only on the fourth GPU: it computes no prompts, so they would have no home";
            else if (rv.no_prompt_offload)
                why = card + "a tier's vram-only experts need the prompt path's share there "
                             "(not --no-prompt-offload, nor --expert-math exact)";
            else if (sleep_us > 0 && tier_sleeps(o, rv, t))
                why = card + "a card with vram-only experts does not sleep (they have no other home)";
            else if (t == 1 && rv.prompt_split > 0 && o.prompt_split2 > rv.prompt_split)
                why = card + "--prompt-split L,M runs the third GPU's own layers there: its vram-only experts of the "
                             "other layers would have no home in prompts";
            if (c.vram_only_auto) pin_auto = (int) t;
            // its pins are its own to compute in prompts (auto's, once it knows it pins any)
            if (t == 1 && why.empty() && rv.prompt_tiers < 2 && !c.vram_only_auto) {
                rv.prompt_tiers = 2;
                std::fprintf(stderr,
                             "lamina: --gpu %s: its vram-only experts are its own to compute in prompts too: "
                             "--prompt-tiers 2\n",
                             lamina::program::gpu_card_text(c).c_str());
            }
        }
        if (why.empty() && pinning)
            why = o.expert_profile.empty() ? "vram-only needs --expert-profile (its first experts are the ones pinned)"
                  : o.disable_hit ? "vram-only: --disable-hit computes every expert on the CPU, which has no copy "
                                    "of them"
                                  : "";
        if (!why.empty()) {
            std::fprintf(stderr, "lamina: %s\n", why.c_str());
            return 2;
        }
    }
    arena_src.set_layout(xlay);
    // The RAM the model takes against this PC's, before the arena takes it: the experts in it and, with --ple-io ram,
    // the PLE table (read in after them).  False when they cannot fit, said; a warning when they leave little.
    if (o.ple_io == "ram") {
        try {
            const lamina::GgufFile f(rv.ple_gguf);
            if (const lamina::TensorInfo* t = f.find("per_layer_token_embd.weight"))
                ple_ram = lamina::tensor_payload_bytes(*t);
        } catch (const std::exception&) {   // the table's open has said what is wrong with the file
        }
    }
    // vram-only=auto: only when the experts would not fit the RAM (and leave its spare) beside the other cards' pins;
    // then they load once the main GPU's cache is sized, as with any pins, and take() works out how many
    if (pin_auto != -2) {
        const lamina::kernels::cpu::ExpertLayout& lay = xlay;
        uint64_t named = (uint64_t) (o.vram_pin_gib * kGiB) + first_tier_pins;
        for (const lamina::program::GpuCard& c : rv.tier_cards) named += c.vram_only.value_or(0);
        const uint64_t in_ram = lay.total > named ? lay.total - named : 0;
        const uint64_t room = lamina::platform::ram_fit(0).room();
        if (in_ram + ple_ram <= room) {
            std::fprintf(stderr, "lamina: vram-only=auto: the experts (%.1f GiB%s) fit the RAM, none only in VRAM\n",
                         (double) in_ram / kGiB, ple_ram > 0 ? " and the PLE table" : "");
            pin_auto = -2;
            bool named_pins = o.vram_pin_gib > 0 || first_tier_pins > 0;
            for (const lamina::program::GpuCard& c : rv.tier_cards)
                named_pins = named_pins || c.vram_only.value_or(0) > 0;
            pinning = named_pins;
        } else if (pin_auto == 1 && rv.prompt_tiers < 2) {
            rv.prompt_tiers = 2;
            std::fprintf(stderr,
                         "lamina: --gpu %s: its vram-only experts are its own to compute in prompts too: "
                         "--prompt-tiers 2\n",
                         lamina::program::gpu_card_text(rv.tier_cards[1]).c_str());
        }
    }
    if (!pinning && !load_experts()) return 1;
    return 0;
}

// the drafter: the MTP draft layer or a DFlash2 block drafter
int FlashEngine::load_drafter() {
    // The drafter, loaded before the VRAM expert tier is sized from what is left: the one named (its kind checked by
    // read_model), else the model file's own MTP block (Qwen4-35B-A3B's; not with --no-mtp)
    const bool flash_next = lamina::core::compiled_shape(g) == lamina::core::kShapeFlashNext;
    if (!rv.dflash.empty()) {
        if (!dflash.load(rv.dflash, g, o.spec, o.max_window(), err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        dflash.set_prompt(o.tokens.data(), 0, (int64_t) o.tokens.size());
        return 0;
    }
    if (rv.file_mtp(o) && g.n_mtp_layers > 0) {
        rv.mtp = native_shards[0];
        std::fprintf(stderr, "lamina: the model file's MTP block (blk.%lld) drafts\n", (long long) g.n_layers);
    }
    if (!rv.mtp.empty()) {
        if (!mtp.load(rv.mtp, g, ss, o.max_window(), err, o.mtp_window)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        mtp.set_prompt(o.tokens.data(), 0, (int64_t) o.tokens.size());
    } else if (o.serve && !flash_next) {
        std::fprintf(stderr, "lamina: WARNING: no drafter (--no-mtp): every verify window holds one token, or prompt "
                             "lookup's drafts (--spec-lookup), and generation is slower\n");
    } else if (o.serve) {
        // the server says the same in its window (resolve_draft_layer: this line goes to the engine's log there)
        std::fprintf(stderr,
                     "lamina: WARNING: no draft layer (--drafter FILE): every verify window holds one token, or "
                     "prompt lookup's drafts (--spec-lookup), and generation is slower. Download it with  %s "
                     "FOLDER  (or from %s)\n",
                     kDraftLayerScript, kDraftLayerUrl);
    }
    return 0;
}

// the GPU tiers' probe: the ones that run, auto's order, each card's settings
int FlashEngine::probe_tiers() {
    // a GPU tier this build's kernels do not run on is left out
    if (!rv.tier_gpus.empty()) {
        second_ctx.join();
        std::vector<int> usable;
        std::vector<lamina::program::GpuCard> usable_cards;
        for (size_t i = 0; i < rv.tier_gpus.size(); ++i) {
            const int d = rv.tier_gpus[i];
            if (tier_unusable[i].empty()) {
                usable.push_back(d);
                usable_cards.push_back(rv.tier_cards[i]);
                continue;
            }
            std::fprintf(stderr, "lamina: GPU %d, %s, left out: %s\n", d, gpus[(size_t) d].name.c_str(),
                         tier_unusable[i].c_str());
            if (rv.tier_cards[i].has_vram_only()) {
                std::fprintf(stderr, "lamina: --gpu %s: its vram-only experts need that GPU\n",
                             lamina::program::gpu_card_text(rv.tier_cards[i]).c_str());
                return 2;
            }
        }
        rv.tier_gpus = usable;
        rv.tier_cards = usable_cards;
        rv.second_gpu = usable.empty() ? -1 : usable[0];
    }
    if (o.second_gpu_pin_gib > 0 && rv.tier_cards.empty()) {
        std::fprintf(stderr, "lamina: --second-gpu-pin-gib needs a GPU tier, and none is left\n");
        return 2;
    }
    // Every GPU's link measured, and whether the desktop uses each, while no load reads the RAM: "auto" puts the
    // fastest first (host-to-device rate x multiprocessors) and keeps the first kMaxGpuTiers; a reserve or a prefetch
    // budget not given comes from them.
    second_ctx.join();
    const auto p0 = std::chrono::steady_clock::now();
    std::vector<int> probe_devs = rv.tier_gpus;
    probe_devs.push_back(rv.main_gpu);
    // their peer copies too, before the caches fill the cards (a process of its own, kept for the boot)
    if (probe_devs.size() > 1) lamina::core::PeerLinks::get().check(probe_devs);
    auto probe = lamina::core::probe_gpus(probe_devs, rv.main_gpu);
    rv.prompt_transfer.resize(gpus.size());
    for (size_t i = 0; i < probe_devs.size(); ++i) {
        const int dev = probe_devs[i];
        auto& policy = rv.prompt_transfer[(size_t) dev];
        policy.gbps = probe[i].h2d_gbps;
        std::fprintf(stderr, "lamina: GPU %d prompt transfers: %.2f GB/s%s, %.2f MiB pieces\n", dev,
                     policy.measured() ? policy.gbps : 1.0,
                     policy.measured() ? "" : " (probe failed; conservative fallback)",
                     (double) policy.piece_bytes() / kMiB);
    }
    probe.pop_back();   // the tier selection below keeps its input order
    std::fprintf(stderr, "lamina: the GPU links probed in %.2f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count());
    if (!rv.tier_gpus.empty()) {
        std::vector<size_t> order;
        for (size_t i = 0; i < probe.size(); ++i) order.push_back(i);
        auto score = [&](size_t i) { return probe[i].h2d_gbps * gpus[(size_t) rv.tier_gpus[i]].sms; };
        if (tier_auto)
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score(a) > score(b); });
        std::vector<int> devs;
        std::vector<lamina::program::GpuCard> dev_cards;
        std::vector<double> reserve, prefetch;   // the probe's, for a tier whose card and the lists give none
        for (const size_t i : order) {
            const int d = rv.tier_gpus[i];
            if ((int) devs.size() == lamina::core::kMaxGpuTiers) {   // "auto" past the third: its context goes
                std::fprintf(stderr, "lamina: GPU %d, %s, left out: the tiers are at most %d\n", d,
                             gpus[(size_t) d].name.c_str(), lamina::core::kMaxGpuTiers);
                lamina::core::gpu_reset_unused(d);
                continue;
            }
            devs.push_back(d);
            dev_cards.push_back(rv.tier_cards[i]);
            reserve.push_back(probe[i].display ? 2048.0 : 512.0);
            prefetch.push_back(probe[i].h2d_gbps >= 20.0 ? 12.0 : 0.0);
        }
        cudaSetDevice(rv.main_gpu);
        rv.tier_gpus = devs;
        rv.tier_cards = dev_cards;
        rv.second_gpu = devs[0];
        // each tier's settings: its card's, else the per-tier list's (its last value for the tiers past it), else the
        // probe's
        rv.tier_set.assign(devs.size(), Options::TierSet{});
        for (size_t t = 0; t < devs.size(); ++t) {
            const lamina::program::GpuCard& c = rv.tier_cards[t];
            Options::TierSet& s = rv.tier_set[t];
            s.gib = c.cache_auto    ? 0.0
                    : c.cache_bytes ? (double) *c.cache_bytes / kGiB
                                    : tier_value(o.second_gpu_gib, t);
            s.reserve_mib = c.reserve                           ? (double) *c.reserve / kMiB
                            : !o.second_gpu_reserve_mib.empty() ? tier_value(o.second_gpu_reserve_mib, t)
                                                                : reserve[t];
            s.prefetch_mb = c.prefetch                          ? (double) *c.prefetch / kMiB
                            : !o.second_gpu_prefetch_mb.empty() ? tier_value(o.second_gpu_prefetch_mb, t)
                                                                : prefetch[t];
            s.clocks = c.clocks                      ? *c.clocks
                       : o.second_gpu_clocks.empty() ? std::string()
                                                     : o.second_gpu_clocks[std::min(t, o.second_gpu_clocks.size() - 1)];
            s.sleep_us = c.sleep ? *c.sleep * 1e6 : tier_value(o.second_gpu_sleep_us, t);
            s.vram_only = c.vram_only.value_or(t == 0 && !c.has_vram_only() ? first_tier_pins : 0);
            s.vram_only_auto = c.vram_only_auto && pin_auto != -2;
        }
        for (size_t t = 0; t < devs.size(); ++t) {
            const lamina::core::GpuInfo& gi = gpus[(size_t) devs[t]];
            const lamina::core::GpuProbe& pr = probe[order[t]];
            std::fprintf(stderr,
                         "lamina: GPU tier %zu: GPU %d, %s (%s, %s): %.1f GB/s from the host, %d "
                         "multiprocessors, %s; reserve %.0f MiB, prefetch %.0f MiB\n",
                         t + 1, gi.ordinal, gi.name.c_str(), gi.bus_id.c_str(), gi.uuid.c_str(), pr.h2d_gbps, gi.sms,
                         !pr.display_known ? "its use unknown"
                         : pr.display      ? "a desktop"
                                           : "headless",
                         rv.tier_set[t].reserve_mib, rv.tier_set[t].prefetch_mb);
        }
    }
    // --feed-max auto (flash_options.hpp): with tiers 46; on one GPU from its link's rate, IQ3_S's break-evens alone
    // (27 tokens at 52 GB/s, 550 at 6.4: 3,817 / rate - 46), 16 to 768.  --pcie-frac auto: 0.55 at 20 GB/s or more
    const lamina::prefill::TransferPolicy link = rv.transfer_for(rv.main_gpu);
    if (rv.pcie_frac < 0.0) rv.pcie_frac = rv.uma ? 1.0 : link.measured() && link.gbps >= 20.0 ? 0.55 : 0.0;
    if (rv.pcie_frac > 0.0)
        std::fprintf(stderr,
                     "lamina: the main GPU reads %.0f%% of a layer's missed experts over its link (--pcie-frac)\n",
                     100.0 * rv.pcie_frac);
    if (rv.feed_max < 0) {
        rv.feed_max = !rv.tier_gpus.empty() || !link.measured()
                          ? 46
                          : std::clamp<int64_t>(std::llround(3817.0 / link.gbps) - 46, 16, 768);
        std::fprintf(stderr, "lamina: prompt parts of up to %lld tokens through verify windows (--feed-max)\n",
                     (long long) rv.feed_max);
    }
    return 0;
}

// the host: the PLE table's RAM load, the CPU pool and its cores, the head
int FlashEngine::make_host() {
    if (!pinning) start_ple_ram();
    // where the host loop and the pool's workers run, moved off the processors that take interrupts as generation
    // goes (drive_window); with a second GPU, whose work raises most of them, the first core starts free
    placement.emplace(/*spare_first=*/rv.second_gpu >= 0);
    pool.emplace(o.pool_workers, placement->workers());
    host_pin.emplace(placement->host());
    std::fprintf(stderr, "lamina: session is up; locating the head\n");
    const lamina::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) {
        std::fprintf(stderr, "lamina: output.weight is missing\n");
        return 1;
    }
    n_vocab = wo->ne1;
    {
        const std::vector<std::string>& head_shards = native_shards;
        if (!native_head.load(head_shards, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "lamina: native head, type %d, %llu bytes\n", native_head.type(),
                     (unsigned long long) native_head.weight_bytes());
        // the head's last rows on the second GPU (split_head.hpp): each GPU streams its part after the last layer.
        // The drafter gathers its draft head's rows first; without one it needs the whole head here.  The share,
        // where the command line gives none: by the cards' memory bandwidth, as each reads its rows once a window -
        // 0.45 measured with an RTX 5070 Ti (896 GB/s) beside an RTX 3090 (936), tier / (main + tier) scaled from
        // there (a tier of a third of the main GPU's bandwidth ~0.23)
        double share = o.head_split;
        if (share < 0.0 && rv.second_gpu >= 0) {
            auto bandwidth = [](int dev) {   // bytes a second at the memory's peak (a DDR bus: two transfers a clock)
                int khz = 0, bits = 0;
                return cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
                               cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess
                           ? 2.0 * khz * 1e3 * bits / 8.0
                           : 0.0;
            };
            const double m_bw = bandwidth(rv.main_gpu), t_bw = bandwidth(rv.second_gpu);
            share = m_bw > 0.0 && t_bw > 0.0 ? 0.92 * t_bw / (m_bw + t_bw) : 0.45;
            std::fprintf(stderr, "lamina: the head's rows on the second GPU: %.0f%% (by the cards' memory bandwidth)\n",
                         100.0 * share);
        }
        if (rv.second_gpu >= 0 && share > 0.0 && share < 1.0 && o.spec >= 2) {
            second_ctx.join();
            const int64_t split = (int64_t) ((1.0 - share) * (double) n_vocab) / 256 * 256;
            auto sh = std::make_unique<lamina::core::SplitHead>();
            std::string e2;
            const bool ok =
                rv.dflash.empty() && (rv.mtp.empty() || mtp.bind_head(&native_head, e2)) &&
                (rv.mtp.empty() || mtp.has_draft_head()) &&
                sh->init(rv.second_gpu, native_head, rv.main_gpu, g.n_embd, n_vocab, split, o.max_window(), e2) &&
                native_head.keep_rows(split, e2);
            if (ok) {
                std::fprintf(stderr,
                             "lamina: the head's rows %lld-%lld on the second GPU (%.0f MiB), the "
                             "first %lld here\n",
                             (long long) split, (long long) n_vocab, (double) sh->bytes() / kMiB, (long long) split);
                split_head = std::move(sh);
            } else {
                std::fprintf(stderr, "lamina: the head stays on the main GPU: %s\n",
                             !e2.empty()          ? e2.c_str()
                             : !rv.dflash.empty() ? "the DFlash2 drafter scores every token with it"
                                                  : "the draft layer has no draft head of its own");
            }
        }
    }
    return 0;
}

// the main GPU's expert cache
int FlashEngine::size_cache() {
    // ---- the VRAM tier's slot storage.  Allocated AFTER the weights, the session and the head, so `cudaMemGetInfo`
    // inside `open` sees the memory this process actually has left rather than the card's idle figure - and refuses
    // with both numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    mem_mark("the weights, the session, the drafter and the head");
    if (o.expert_cache_bytes > 0)   // the main GPU's cache=SIZE: slots of the
                                    // largest blob, each sized for its pair below
        rv.expert_cache = (int) std::max<uint64_t>(1, o.expert_cache_bytes / xlay.max_blob);
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!lamina::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            if (o.expert_profile != lamina::core::kBuiltinExpertProfile ||
                !lamina::core::builtin_expert_profile(g.n_layers, g.n_expert).empty()) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            // a shape no built-in profile ranks (Qwen4-35B-A3B's): every expert alike, each id's across the layers in
            // turn, so every layer keeps a share; the adaptive tier moves the routed ones in, and
            // --expert-profile-save writes the model's own ranking
            profile.clear();
            for (int64_t e = 0; e < g.n_expert; ++e)
                for (int64_t l = 0; l < g.n_layers; ++l) profile.emplace_back((int32_t) l, (int32_t) e);
            pslots = (int64_t) profile.size();
            std::fprintf(stderr,
                         "lamina: no profile of a %lldx%lld model is built into the programs: every expert ranked "
                         "alike (--expert-profile-save learns this model's)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        }
        // The profile knows how many slots it was built for.  `--expert-cache 0` means "take the profile's";
        // an explicit smaller number is allowed and simply truncates the ranked list, which is the right
        // behaviour for asking "what would 2,000 slots give" without rebuilding the file.
        if (rv.expert_cache == 0) rv.expert_cache = (int) pslots;
        std::fprintf(stderr, "lamina: profile %s: %zu ranked pairs, built for %lld slots\n", o.expert_profile.c_str(),
                     profile.size(), (long long) pslots);
    }
    const bool auto_cache = rv.expert_cache < 0;
    if (rv.expert_cache < 0) {
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        // The batched prompt path's chunk buffers are allocated later, so they are reserved here -
        // under WDDM an over-subscribed allocation does not fail, it pages to system memory and crawls.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead)
        const bool borrow = rv.prefill_borrow && !o.expert_profile.empty();
        const int64_t prefill_mib =
            (rv.prefill_chunk > 0 && !borrow)
                ? (int64_t) (lamina::prefill::Prefill::bytes_needed(g, xlay, ss, rv.prefill_chunk,
                                                                    rv.second_gpu >= 0 && !rv.no_prompt_offload) >>
                             20)
                : 0;
        const int64_t reserve = ((int64_t) rv.vram_reserve_mib + prefill_mib) << 20;
        int64_t slots = ((int64_t) free_b - reserve) / (int64_t) xlay.max_blob;
        if (rv.uma) slots = std::min<int64_t>(slots, kUmaCacheSlots);   // (the experts read where they lie)
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
        rv.expert_cache = (int) std::max<int64_t>(slots, 0);
        std::fprintf(stderr, "lamina: expert cache auto: %.2f GiB free, %d MiB reserved -> %d slots\n",
                     (double) free_b / kGiB, rv.vram_reserve_mib, rv.expert_cache);
        if (rv.uma)
            std::fprintf(stderr,
                         "lamina: the main GPU shares the system's memory: %d slots, the other experts read where they "
                         "lie in RAM (--pcie-mode %s), the prompt path's buffers its own\n",
                         rv.expert_cache, rv.pcie_mode.c_str());
        if (rv.expert_cache == 0)   // the verify window cannot run without it (#174)
            std::fprintf(stderr, "lamina: no VRAM is left for the expert cache: lower --max-context or close "
                                 "other programs that use the GPU\n");
    }
    // a native pack's blobs differ per layer, so with a profile its slots are sized per pair: the
    // same VRAM holds ~30% more IQ3_XXS experts than slots of the largest blob would
    std::vector<int64_t> sized_slots;
    if (rv.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        const auto& lay = xlay;
        const uint64_t budget = (uint64_t) rv.expert_cache * lay.max_blob;   // what the uniform sizing granted
        uint64_t used = 0;
        size_t free_room =
            free_b > ((size_t) rv.vram_reserve_mib << 20) ? free_b - ((size_t) rv.vram_reserve_mib << 20) : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first));
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        rv.expert_cache = (int) sized_slots.size();
    }
    if (rv.expert_cache > 0) {
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: under WDDM an
        // allocation is not resident until it is touched, and the free figure read before it can be ~1 GB too
        // high.  A cache sized from it filled the card to 0 MiB, the driver then paged, and a request that needed a
        // page back while the verify graph spun on a host flag never finished.  So the free figure is read again once
        // the slots are zeroed (open's); while it is short of the reserve the cache is reopened smaller.
        // The elastic K/V's VMM arena is this cache alone: the GPU tiers open theirs on their own cards (vmm.cpp's
        // chunks belong to the device current at its first call, the main one).
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            const bool ok =
                sized_slots.empty()
                    ? xcache.open(rv.expert_cache, g.n_layers, g.n_expert, (int64_t) xlay.max_blob, err, kv_elastic)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err, kv_elastic);
            if (!ok) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            if (!auto_cache || attempt >= 6) break;
            size_t free_b = 0, total_b = 0;
            lamina::core::device_mem_info(&free_b, &total_b);
            const int64_t want = (int64_t) rv.vram_reserve_mib << 20;
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least": the first two such reads give back 1 GiB
            // each (under WDDM the free figure read before the allocation runs ~0.7 GiB high), later ones a quarter
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr,
                         "lamina: only %lld MiB free once the slots are written (reserve %d MiB); "
                         "shrinking the expert cache\n",
                         (long long) (free_b >> 20), rv.vram_reserve_mib);
            xcache.close();
            if (keep_bytes <= 0) {
                rv.expert_cache = 0;
                sized_slots.clear();
                break;
            }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() &&
                       used + lamina::core::ExpertCache::slot_stride(sized_slots[keep]) <= keep_bytes)
                    used += lamina::core::ExpertCache::slot_stride(sized_slots[keep++]);
                sized_slots.resize(keep);
                rv.expert_cache = (int) keep;
            } else {
                rv.expert_cache = (int) (keep_bytes / (int64_t) xlay.max_blob);
            }
            if (rv.expert_cache <= 0) {
                rv.expert_cache = 0;
                sized_slots.clear();
                break;
            }
        }
    }
    if (rv.expert_cache > 0) {
        std::fprintf(stderr, "lamina: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        mem_mark("opening the expert cache");
        // fast: the GPU computes its experts from q8_1 activations, the CPU pool from ggml's, so a run with the cache
        // can part from a cache-off run at a near tie (rounding; the next-token distributions agree with llama.cpp's).
        // exact: the CPU's activation formats and operations, so it cannot (--disable-hit is the cache-off run).
        std::fprintf(stderr, "lamina: GPU expert math %s%s\n", o.expert_math.c_str(),
                     o.expert_math != "exact" ? " (llama.cpp q8_1; agrees with the CPU pool to rounding)"
                     : q5k_mins == 1 ? " (bit-identical to the CPU pool; ggml's Q5_K mins summed by FMA)"
                                     : " (bit-identical to the CPU pool; ggml's Q5_K mins: a product, then a sum)");
        if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }
    return 0;
}

// the cache's fill from the profile
int FlashEngine::fill_cache() {
    // ---- fill the tier from the profile.  This is the only place the profile is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    if (pinning) {
        const auto& lay = xlay;
        const size_t n_main = (size_t) std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        tier_pins.assign(rv.tier_gpus.size(), {});
        vram_only.assign((size_t) (g.n_layers * g.n_expert), 0);
        auto stride = [&](int64_t l) {
            return (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l));
        };
        // the RAM a pin saves: the main GPU's of the layers --prompt-split's later stages run stay in the arena too
        // (load_experts), a tier's leave it
        auto saves = [&](uint8_t code, int64_t l) -> uint64_t {
            return code == 1 && rv.prompt_split > 0 && l >= (int64_t) rv.prompt_split ? 0 : lay.blob_bytes(l);
        };
        // into `out`: the profile's entries from `from` on, up to `budget` bytes of slots, or until `want` bytes of RAM
        // are saved (0: no such goal), past those pinned already and those of layers from `below` on
        struct Took {
            uint64_t slots = 0, saved = 0;
        };
        auto take = [&](size_t from, size_t to, uint64_t budget, uint64_t want, uint8_t code, int64_t below,
                        std::vector<std::pair<int32_t, int32_t>>& out) {
            Took t;
            for (size_t i = from; i < to && (want == 0 || t.saved < want); ++i) {
                const auto& pr = profile[i];
                const size_t at = (size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second;
                if (vram_only[at] != 0 || pr.first >= below) continue;
                const uint64_t b = stride(pr.first);
                if (t.slots + b > budget) break;
                t.slots += b;
                t.saved += saves(code, pr.first);
                vram_only[at] = code;
                out.push_back(pr);
            }
            return t;
        };
        // where each tier's experts begin in the profile: after the main GPU's cache and the tiers' before it, each
        // tier's cache estimated from its VRAM now (its card's size, else what is free less its reserve)
        std::vector<size_t> tier_from(rv.tier_gpus.size(), n_main);
        std::vector<uint64_t> tier_room(rv.tier_gpus.size(), 0);
        for (size_t t = 0; t < rv.tier_gpus.size(); ++t) {
            size_t free_b = 0, total_b = 0;
            {
                const lamina::core::OnDevice on(rv.tier_gpus[t]);
                lamina::core::device_mem_info(&free_b, &total_b);
            }
            const uint64_t reserve = (uint64_t) (rv.tier_set[t].reserve_mib * kMiB);
            tier_room[t] = rv.tier_set[t].gib > 0 ? (uint64_t) (rv.tier_set[t].gib * kGiB)
                                                  : (free_b > reserve ? (uint64_t) free_b - reserve : 0);
            if (t + 1 == rv.tier_gpus.size()) break;
            uint64_t used = 0;
            size_t i = tier_from[t];
            for (; i < profile.size() && used + stride(profile[i].first) <= tier_room[t]; ++i)
                used += stride(profile[i].first);
            tier_from[t + 1] = i;
        }
        // with --prompt-split the third GPU takes the layers before the split: the later stages stream theirs
        const int64_t third_below = rv.prompt_split > 0 ? (int64_t) rv.prompt_split : g.n_layers;
        auto below_of = [&](size_t t) { return t == 1 ? third_below : g.n_layers; };
        Took main_took, tier_took[lamina::core::kMaxGpuTiers];
        if (pin_auto != -1) main_took = take(0, n_main, (uint64_t) (o.vram_pin_gib * kGiB), 0, 1, g.n_layers, pin1);
        for (size_t t = 0; t < rv.tier_gpus.size(); ++t)
            if (rv.tier_set[t].vram_only > 0)
                tier_took[t] = take(tier_from[t], profile.size(), rv.tier_set[t].vram_only, 0, (uint8_t) (2 + t),
                                    below_of(t), tier_pins[t]);
        // vram-only=auto: what keeps the arena, beside the PLE table in RAM, within the RAM's room (and its spare)
        if (pin_auto != -2) {
            uint64_t saved = main_took.saved;
            for (size_t t = 0; t < rv.tier_gpus.size(); ++t) saved += tier_took[t].saved;
            const uint64_t in_ram = lay.total - std::min(lay.total, saved);
            const uint64_t room = lamina::platform::ram_fit(0).room();
            const uint64_t margin = 256ull << 20;   // the RAM's availability as it moves until the arena takes it
            const uint64_t need =
                room == UINT64_MAX || in_ram + ple_ram + margin <= room ? 0 : in_ram + ple_ram + margin - room;
            size_t at = 0;   // the auto card, tier `at` (pin_auto >= 0)
            for (size_t t = 0; t < rv.tier_set.size(); ++t)
                if (rv.tier_set[t].vram_only_auto) at = t;
            const Took got = need == 0 ? Took{}
                             : pin_auto == -1
                                 ? (main_took = take(0, n_main, UINT64_MAX, need, 1, g.n_layers, pin1))
                                 : (tier_took[at] = take(tier_from[at], profile.size(), tier_room[at], need,
                                                         (uint8_t) (2 + at), below_of(at), tier_pins[at]));
            const std::string who = pin_auto == -1 ? std::string("main") : kTierName[at];
            std::fprintf(stderr,
                         "lamina: vram-only=auto: the experts in RAM %.1f GiB%s, its room %.1f GiB: %.2f GiB "
                         "of them only in the %s GPU's VRAM\n",
                         (double) in_ram / kGiB, ple_ram > 0 ? " beside the PLE table" : "", (double) room / kGiB,
                         (double) got.saved / kGiB, who.c_str());
            if (got.saved < need) {
                std::fprintf(stderr,
                             "lamina: vram-only=auto: %.2f GiB of experts must leave the RAM, and the %s GPU "
                             "holds %.2f GiB of them: a smaller quant of the model, or vram-only on another card "
                             "too\n",
                             (double) need / kGiB, who.c_str(), (double) got.saved / kGiB);
                return 1;
            }
        }
        std::string line;
        auto put = [&](const char* who, size_t n, const Took& t) {
            if (n == 0) return;
            char b[160];
            std::snprintf(b, sizeof b, "%s%s %zu (%.2f GiB of slots, %.2f GiB fewer in RAM)", line.empty() ? "" : ", ",
                          who, n, (double) t.slots / kGiB, (double) t.saved / kGiB);
            line += b;
        };
        put("the main GPU", pin1.size(), main_took);
        for (size_t t = 0; t < rv.tier_gpus.size(); ++t)
            put((std::string("the ") + kTierName[t] + " GPU").c_str(), tier_pins[t].size(), tier_took[t]);
        std::fprintf(stderr,
                     "lamina: experts only in VRAM: %s; the RAM holds the others (the main GPU's cache holds "
                     "the profile's first %zu)\n",
                     line.empty() ? "none" : line.c_str(), n_main);
        if (!load_experts()) return 1;
        start_ple_ram();
    }
    if (!profile.empty() && srcp != nullptr) {
        const int64_t want = std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        std::vector<std::array<int32_t, 3>> from_model;   // (slot, layer, expert): only in VRAM, read from the model
        std::vector<lamina::core::ExpertCache::SlotFill> fills;   // the others, from the arena
        for (int64_t i = 0; i < want; ++i) {
            const auto [l, e] = profile[(size_t) i];
            const int32_t slot = xcache.admit(l, e);
            if (slot == lamina::core::kNotResident) break;
            ++prefilled;
            if (is_vram_only(l, e)) {
                from_model.push_back({slot, l, e});
                continue;
            }
            const uint8_t* b = srcp->blob(l, e);
            if (b == nullptr) {
                std::fprintf(stderr, "lamina: the profile fill failed at pair %lld: the arena has no blob of it\n",
                             (long long) i);
                return 1;
            }
            fills.push_back({slot, b, (int64_t) xlay.blob_bytes(l), srcp->pinned(l, e)});
        }
        if (!fill_from_model(xcache, rv.main_gpu, from_model, err)) {
            std::fprintf(stderr, "lamina: the VRAM-only experts: %s\n", err.c_str());
            return 1;
        }
        // the pinned experts are the cache's lowest slots, in order (the rest of the engine keeps away from them)
        for (size_t k = 0; k < pin1.size(); ++k)
            if (xcache.slot_of(pin1[k].first, pin1[k].second) != (int32_t) k) {
                std::fprintf(stderr,
                             "lamina: the main GPU's cache holds %lld slots, fewer than its %zu vram-only "
                             "experts: lower vram-only\n",
                             (long long) xcache.slots(), pin1.size());
                return 1;
            }
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.  Slot 0 here where the
        // model's file filled it; the arena's first and last once their copies land (land_fills).
        const int32_t slot0 = xcache.slot_of(profile[0].first, profile[0].second);
        if (prefilled > 0 && is_vram_only(profile[0].first, profile[0].second) &&
            !verify_from_model(xcache, slot0, profile[0].first, profile[0].second, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // and the last pinned one, the far end of the parallel reads
        if (pin1.size() > 1 &&
            !verify_from_model(xcache, (int32_t) pin1.size() - 1, pin1.back().first, pin1.back().second, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // the arena's experts: queued with the tiers' (make_tiers), once the residency table is up (a copy queued
        // after them waits on the card's copy engine)
        main_fill = std::move(fills);
        mem_mark("the profile fill");
        std::fprintf(stderr, "lamina: the profile fills %lld of %lld slots\n", (long long) prefilled, (long long) want);
    }
    return 0;
}

// the drive, the routing trace, the generate mode's counters
int FlashEngine::make_drive() {
    drive.d.pool = &*pool;
    drive.placement = &*placement;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    // ---- the routing trace (--dump-routing): every verify window row's routed experts (drive_pool_multi); closed at
    // every return, the serve loop's too (lamina's process starts the engine again after an unload)
    if (!o.dump_routing.empty()) {
        routing.reset(std::fopen(o.dump_routing.c_str(), "wb"));
        if (routing == nullptr) {
            std::fprintf(stderr, "lamina: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing.get();
    }
    std::string on;
    for (int i = 0; i < pool->workers() && i < (int) placement->workers().size(); ++i)
        on += (i > 0 ? "," : "") + std::to_string(placement->workers()[(size_t) i]);
    const std::string parked = *pool->park_wait() ? std::string(" (parked in ") + pool->park_wait() + ")" : "";
    std::fprintf(stderr, "lamina: %d pool workers on logical processors %s%s, the host thread on %d (draining too)\n",
                 pool->workers(), on.c_str(), parked.c_str(), placement->host());

    mem_mark("the expert cache");
    t_start = Clock::now();
    n_prompt = (int64_t) o.tokens.size();
    tok = o.tokens[0];
    return 0;
}

// the residency table, the hits, the main GPU's adaptive tier
int FlashEngine::upload_residency() {
    // with a profile-filled cache the residency is static: the verify windows decide the hits on the device from
    // this table
    const bool graph_hits = rv.expert_cache > 0 && !profile.empty();
    if (pinning && !graph_hits) {   // the residency table is their only path (checked with the options above)
        std::fprintf(stderr, "lamina: vram-only: the experts only in VRAM need the GPU hit path\n");
        return 2;
    }
    if (graph_hits) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), lamina::core::kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                // --disable-hit: the cache stays filled, the table holds none of it, so every expert goes to the CPU
                const int32_t slot = o.disable_hit ? lamina::core::kNotResident : xcache.slot_of(l, e);
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != lamina::core::kNotResident) ++resident;
            }
        if (!res_buf.alloc(host_res.size() * sizeof(int32_t))) {
            std::fprintf(stderr, "lamina: the device residency table could not be staged\n");
            return 1;
        }
        d_res = (int32_t*) res_buf.get();
        if (res_put(d_res, host_res) != cudaSuccess) {
            std::fprintf(stderr, "lamina: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;
        thits.cache_base = (const uint8_t*) xcache.device_slot(0);
        thits.blob = (int64_t) xlay.max_blob;
        drive.d.host_res = host_res.data();
        std::fprintf(stderr, "lamina: the residency table: %lld resident experts, decided on the device%s\n",
                     (long long) resident, o.disable_hit ? " (--disable-hit)" : "");
    }
    // the VRAM tier follows the conversation in both decode loops (--serve and the speculative loop):
    // moves every --adapt-every rounds on the adapt thread, admitted once their copies have landed
    adaptive = !host_res.empty() && rv.adapt_every > 0 && o.adapt_swaps > 0;
    if (adaptive && !tier.init(xcache, *srcp, host_res, g.n_layers, g.n_expert, o.adapt_swaps, err, rv.main_gpu,
                               o.deterministic_adapt)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    tier.set_frozen((int64_t) pin1.size());
    return 0;
}

// the GPU tiers, the fitted prompt chunk, --arena-place, the tiers' adaptation and what the drive reads of them
int FlashEngine::make_tiers() {
    // ---- GPUs as further expert tiers (--second-gpu A[,B,C]): each holds the profile's pairs no GPU before it holds,
    // then empty slots for every layer, which its own adaptive tier fills with the conversation's experts the tiers
    // before it have not.  A GPU without free VRAM (another process holds it) stays out; without any the engine runs on
    // the main GPU alone.
    // the vram-only experts of each tier that works, by its place among them (their lowest slots, frozen)
    // the first (the "second GPU"): the prompt path's share, the head's rows, --prompt-split's second stage
    second_ctx.join();
    if (!rv.tier_gpus.empty() && (host_res.empty() || o.spec < 2)) {
        std::fprintf(stderr, "lamina: the GPU tiers need --expert-profile and --spec\n");
        return 2;
    }
    // the main GPU's fill in flight while the tiers are made and filled (land_fills, below)
    if (!queue_fill(xcache, rv.main_gpu, main_fill, "the main GPU", err)) {
        std::fprintf(stderr, "lamina: the profile fill: %s\n", err.c_str());
        return 1;
    }
    main_fill = {};
    {
        const auto& lay = xlay;
        uint64_t min_blob = lay.max_blob;   // prefetch slots for the most of the smallest experts a budget holds
        for (int64_t l = 0; l < g.n_layers; ++l) min_blob = std::min<uint64_t>(min_blob, lay.blob_bytes(l));
        for (size_t ti = 0; ti < rv.tier_gpus.size(); ++ti) {
            const int dev = rv.tier_gpus[ti];
            const int t = n_tiers;       // its place among the tiers that work
            const bool first = t == 0;   // the prompt path's own buffers are the first's
            TierSlot& ts = tiers[(size_t) t];
            lamina::core::TierGpu& gp = ts.gpu;
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, dev);
            const Options::TierSet& set = rv.tier_set[ti];
            const uint64_t pf_bytes = (uint64_t) (std::max(0.0, set.prefetch_mb) * kMiB);
            const double gib = set.gib;
            const int reserve_mib = (int) set.reserve_mib;
            // its vram-only experts: the lowest slots, read from the model's files
            static const std::vector<std::pair<int32_t, int32_t>> kNone;
            const std::vector<std::pair<int32_t, int32_t>>& own = ti < tier_pins.size() ? tier_pins[ti] : kNone;
            const uint8_t own_code = (uint8_t) (2 + ti);
            // its context made here (or by the head's rows): one made at startup took the RAM the pinned arena gets,
            // and the CPU pool read IQ3_S's experts 5-10% slower
            if (!set_stack_limit(dev)) {
                std::fprintf(stderr, "lamina: cannot set GPU %d's CUDA stack limit\n", dev);
                return 2;
            }
            constexpr int kMaxPrefetch = lamina::core::TierGpu::kPrefetchMax;
            const uint64_t pf_slots = pf_bytes / min_blob;   // the smallest experts the budget holds
            if (pf_slots > (uint64_t) kMaxPrefetch)
                std::fprintf(
                    stderr, "lamina: GPU %d: a prefetch of %.0f MiB holds %llu experts; a tier prefetches %d at most\n",
                    dev, set.prefetch_mb, (unsigned long long) pf_slots, kMaxPrefetch);
            bool ok = gp.init(dev, g.n_embd, g.n_ff, o.max_window(), ss.k, xlay, err) &&
                      gp.init_prefetch((int) std::min<uint64_t>(pf_slots, kMaxPrefetch), lay.max_blob, err);
            std::vector<int64_t> sizes;
            std::vector<std::pair<int32_t, int32_t>> pre;
            std::vector<int32_t> empty;
            if (ok) {
                const lamina::core::OnDevice on(dev);   // its cache sized, filled and checked there
                size_t free_b = 0, total_b = 0;
                lamina::core::device_mem_info(&free_b, &total_b);
                // the prompt path's buffers there borrow cache slots, else they are reserved here
                const bool offload_own = first && rv.prefill_chunk > 0 && !rv.no_prompt_offload && !rv.prefill_borrow;
                const uint64_t reserve =
                    ((uint64_t) reserve_mib << 20) +
                    (offload_own
                         ? lamina::prefill::ExpertRunner::bytes_needed(xlay, rv.prefill_chunk, g.n_expert, true, true)
                         : 0);
                const uint64_t budget =
                    gib > 0 ? (uint64_t) (gib * kGiB) : (free_b > reserve ? (uint64_t) free_b - reserve : 0);
                uint64_t used = 0;
                for (const auto& pr : own) {   // first: its own, in the lowest slots
                    used += (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first));
                    sizes.push_back((int64_t) lay.blob_bytes(pr.first));
                    pre.push_back(pr);
                }
                for (size_t i = (size_t) prefilled; i < profile.size(); ++i) {
                    const auto& pr = profile[i];
                    const size_t at = (size_t) (pr.first * g.n_expert + pr.second);
                    bool held = host_res[at] >= 0;   // the main GPU or a tier before it holds it
                    for (int j = 0; j < t && !held; ++j) held = tiers[(size_t) j].res[at] >= 0;
                    // its own pins are in already; another card's live there only (no RAM copy to fill from)
                    if (held || (!vram_only.empty() && vram_only[at] != 0)) continue;
                    const uint64_t b =
                        (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first));
                    if (used + b > budget) break;
                    used += b;
                    sizes.push_back((int64_t) lay.blob_bytes(pr.first));
                    pre.push_back(pr);
                }
                {   // the rest in empty slots (without the adaptive tier only the prompt path's loans use them)
                    uint64_t round = 0;
                    for (int64_t l = 0; l < g.n_layers; ++l)
                        round += (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l));
                    for (uint64_t q = budget > used ? (budget - used) / round : 0; q > 0; --q)
                        for (int64_t l = 0; l < g.n_layers; ++l) {
                            sizes.push_back((int64_t) lay.blob_bytes(l));
                            empty.push_back((int32_t) l);
                        }
                }
                if (sizes.empty()) err = "no VRAM for experts (" + std::to_string(free_b >> 20) + " MiB free)";
                ok = !sizes.empty() && gp.cache().open_sized(sizes, g.n_layers, g.n_expert, err);
                // as on the main GPU, the reserve must still be free once the slots are written (WDDM makes memory
                // resident when it is first touched; open zeroes them): short of it, the cache reopens without its
                // last (empty) slots
                for (int attempt = 0; ok && gib <= 0 && attempt < 6; ++attempt) {
                    lamina::core::device_mem_info(&free_b, &total_b);
                    if ((uint64_t) free_b + (64ull << 20) >= reserve) break;
                    std::fprintf(stderr,
                                 "lamina: %s GPU: only %lld MiB free once its slots are written "
                                 "(reserve %d MiB); shrinking its cache\n",
                                 kTierName[t], (long long) (free_b >> 20), reserve_mib);
                    gp.cache().close();
                    bool pins_short = false;
                    for (uint64_t cut = 0; !sizes.empty() && cut < reserve - free_b + (64ull << 20);) {
                        if (empty.empty() && pre.size() <= own.size()) {
                            pins_short = true;
                            break;
                        }
                        cut += (uint64_t) lamina::core::ExpertCache::slot_stride(sizes.back());
                        sizes.pop_back();
                        if (!empty.empty()) empty.pop_back();
                        else pre.pop_back();
                    }
                    if (pins_short && !own.empty()) {   // pins stay
                        ok = false;
                        err = "too little VRAM for its vram-only experts once its slots are written: lower vram-only";
                        break;
                    }
                    if (sizes.empty()) err = "no VRAM for experts once the slots are written";
                    ok = !sizes.empty() && gp.cache().open_sized(sizes, g.n_layers, g.n_expert, err);
                }
                std::vector<std::array<int32_t, 3>> from_model;   // (slot, layer, expert): only in this GPU's VRAM
                std::vector<lamina::core::ExpertCache::SlotFill> fills;   // the others, from the arena
                for (size_t i = 0; ok && i < pre.size(); ++i) {
                    const auto [l, e] = pre[i];
                    const int32_t slot = gp.cache().admit(l, e);
                    if (slot != lamina::core::kNotResident && vram_only.size() > 0 &&
                        vram_only[(size_t) (l * g.n_expert + e)] == own_code) {
                        from_model.push_back({slot, l, e});
                        continue;
                    }
                    const uint8_t* b = srcp->blob(l, e);
                    ok = slot != lamina::core::kNotResident && b != nullptr;
                    if (!ok)
                        err = slot == lamina::core::kNotResident ? "its cache holds fewer slots than its experts"
                                                                 : "the arena has no blob of one of its experts";
                    fills.push_back({slot, b, (int64_t) lay.blob_bytes(l), srcp->pinned(l, e)});
                }
                ok = ok && fill_from_model(gp.cache(), dev, from_model, err);
                for (size_t k = 0; ok && k < own.size(); ++k)
                    if (gp.cache().slot_of(own[k].first, own[k].second) != (int32_t) k) {
                        ok = false;
                        err = "its cache holds " + std::to_string(gp.cache().slots()) + " slots, fewer than its " +
                              std::to_string(own.size()) + " vram-only experts: lower vram-only";
                    }
                if (ok && !own.empty())
                    ok = verify_from_model(gp.cache(), 0, own[0].first, own[0].second, err) &&
                         verify_from_model(gp.cache(), (int32_t) own.size() - 1, own.back().first, own.back().second,
                                           err);
                // the arena's experts: their copies land beside the other GPUs' (land_fills, below)
                ok = ok && queue_fill(gp.cache(), dev, fills, std::string("the ") + kTierName[t] + " GPU", err);
            }
            if (ok) {
                ts.res.assign((size_t) (g.n_layers * g.n_expert), lamina::core::kNotResident);
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        ts.res[(size_t) (l * g.n_expert + e)] = gp.cache().slot_of(l, e);
            }
            if (ok && adaptive) {
                ok = ts.adapt.init(gp.cache(), *srcp, ts.res, g.n_layers, g.n_expert, o.adapt_swaps, err, dev,
                                   o.deterministic_adapt);
                if (ok) {
                    ts.adapt.set_frozen((int64_t) own.size());
                    // lowest slots first: the last ones, which the prompt path borrows, stay empty longest
                    for (size_t i = empty.size(); i-- > 0;) ts.adapt.add_free(empty[i], (int32_t) (pre.size() + i));
                    // behind the main GPU's tier and the tiers before it
                    ts.adapt.add_upper(&tier);
                    tier.add_lower(&ts.adapt);
                    for (int j = 0; j < t; ++j) {
                        ts.adapt.add_upper(&tiers[(size_t) j].adapt);
                        tiers[(size_t) j].adapt.add_lower(&ts.adapt);
                    }
                    ts.adapt.set_paced(gp.done_event());   // between windows; a window's last
                                                           // share may still read its slots
                    drive.paced.push_back(&ts.adapt);
                    drive.copies_end.emplace_back();
                }
            }
            if (const std::string& cs = set.clocks; ok && !cs.empty() && cs != "0") {
                std::string why;
                if (!clocks.add(dev, cs, why)) {
                    std::fprintf(stderr, "lamina: the %s GPU's clocks %s: %s\n", kTierName[t], cs.c_str(), why.c_str());
                    return 2;
                }
                if (clocks.locks(dev))
                    std::fprintf(stderr, "lamina: %s GPU %d: its clocks locked at %s MHz while the engine generates\n",
                                 kTierName[t], dev, cs.c_str());
            }
            if (ok) {
                drive.d.tiers[t].gpu = &gp;
                drive.d.tiers[t].res = ts.res.data();
                drive.d.tiers[t].prefetch_bytes = pf_bytes;
                // sleep: a tier after the first may sleep, in a run whose experts move
                drive.power[t].device = dev;
                drive.power[t].adapt = &ts.adapt;
                work_pins[(size_t) t] = own;
                if (const double us = set.sleep_us; us > 0) {
                    if (!tier_sleeps(o, rv, (size_t) t)) {
                        std::fprintf(stderr, "lamina: the %s GPU does not sleep (%s)\n", kTierName[t],
                                     t == 0
                                         ? "the first tier carries the prompts' share, the head's rows and the prefetch"
                                         : "--adapt-every 0 and --deterministic-adapt keep the experts in place");
                    } else {
                        drive.power[t].sleep_us = us;
                        drive.power_on = true;
                        std::fprintf(stderr,
                                     "lamina: %s GPU %d sleeps while the CPU pool would need less than %.0f us a "
                                     "layer without it\n",
                                     kTierName[t], dev, us);
                    }
                }
                drive.d.n_tiers = ++n_tiers;
                std::fprintf(stderr,
                             "lamina: %s GPU %d (%s): %zu experts from the profile and %zu empty "
                             "slots, %.2f GiB\n",
                             kTierName[t], dev, prop.name, pre.size(), empty.size(), gp.cache().gib());
            } else {
                // another process may hold its VRAM (a model, a desktop app): the engine runs without it
                std::fprintf(stderr, "lamina: %s GPU %d unused: %s\n", kTierName[t], dev, err.c_str());
                if (!own.empty()) {   // its pinned experts are in no RAM: nothing else can compute them
                    std::fprintf(stderr, "lamina: the %s GPU's vram-only experts have no other home\n", kTierName[t]);
                    return 1;
                }
                forget_fill(gp.cache());
                ts.reset();   // a fresh slot for the next GPU
            }
        }
        // every GPU's fill landed (the arena's placement below moves what they read), its first and last slots checked
        if (!land_fills(err)) {
            std::fprintf(stderr, "lamina: the profile fill: %s\n", err.c_str());
            return 1;
        }
        drive.d.tier_min_bytes = (uint64_t) (o.second_gpu_min_mb * kMiB);
        drive.clocks = &clocks;
        // an expert's time in the CPU pool, by its bytes at ~50 GB/s (IQ3_S's 2 MB: 0.04 ms; measured 0.04-0.06)
        drive.expert_ms = (double) lay.total / (double) (g.n_layers * g.n_expert) / 50e9 * 1e3;
        // the tiers that work, in order: the first takes the prompt path's share and the split
        rv.tier_gpus.clear();
        for (int t = 0; t < n_tiers; ++t) rv.tier_gpus.push_back(tiers[(size_t) t].gpu.device());
        rv.second_gpu = n_tiers > 0 ? rv.tier_gpus[0] : -1;
        // the pairs' peer access (core::PeerLinks): each tier's rows to the main GPU, and the prompt path's copies
        // both ways (its share, the prompt split's stages); with three stages the middle one's with the second GPU
        // too (its residual on to the last stage, its share of the experts it lacks)
        std::vector<std::pair<int, int>> crossings;
        for (const int dev : rv.tier_gpus) {
            crossings.emplace_back(dev, rv.main_gpu);
            crossings.emplace_back(rv.main_gpu, dev);
        }
        if (n_tiers >= 2 && rv.prompt_split > 0 && o.prompt_split2 > rv.prompt_split) {
            crossings.emplace_back(rv.tier_gpus[1], rv.tier_gpus[0]);
            crossings.emplace_back(rv.tier_gpus[0], rv.tier_gpus[1]);
        }
        if (!crossings.empty())
            lamina::core::PeerLinks::get().setup(crossings, "the GPU tiers' rows and the prompt path's copies");
    }
    // --prompt-tiers 2: the main GPU's prompt buffers hold a later tier's sums too
    prompt_helpers = rv.prompt_tiers >= 2 && n_tiers >= 2 && !rv.no_prompt_offload ? 1 : 0;
    // A cache too small to lend the prompt path's buffers would make them allocate on top of a card the cache filled to
    // its reserve, which then pages: the chunk halves until they fit in the lendable slots (it only reads slower).
    // Before any loan is sized from the chunk (--arena-place, the elastic K/V's bound, the prompt path's buffers).
    if (rv.prefill_borrow && d_res != nullptr && rv.expert_cache > 0) {
        const bool off = rv.second_gpu >= 0 && !rv.no_prompt_offload;
        const auto bytes = [&](int64_t c) {
            return lamina::prefill::Prefill::bytes_needed(g, xlay, ss, c, off, prompt_helpers);
        };
        SlotLoan probe;
        probe.cache = &xcache;
        probe.keep = (int64_t) pin1.size();   // the pinned slots are never lent
        int64_t chunk = rv.prefill_chunk;
        while (chunk > 256 && !probe.plan(bytes(chunk))) chunk /= 2;
        // (none fits: the smallest, whose buffers of their own take the least of a card the cache filled)
        const bool lent = probe.plan(bytes(chunk));
        if (chunk != rv.prefill_chunk) {
            std::fprintf(stderr,
                         lent ? "lamina: prompt chunk %lld -> %lld tokens so its buffers fit in the expert cache\n"
                              : "lamina: prompt chunk %lld -> %lld tokens: the expert cache cannot lend a chunk's "
                                "buffers, so they take VRAM of their own\n",
                         (long long) rv.prefill_chunk, (long long) chunk);
            rv.prefill_chunk = chunk;
        }
        // The served context first, up to 131,072 cells (the long contexts the engine is judged by): without a
        // --max-context, a chunk whose worst loan (its buffers and a whole layer's streamed experts) leaves the elastic
        // K/V's slots less than that halves, down to 4,096 (a 16K chunk's left a card of ~10 GB 16,384 cells; kv_grow
        // then fits the context to what is left)
        const auto kv_holds = [&](int64_t c) {
            SlotLoan worst;
            worst.cache = &xcache;
            worst.keep = (int64_t) pin1.size();
            const int64_t floor = std::max<int64_t>(128, (int64_t) pin1.size());
            if (!worst.plan(worst_loan(off, c)) || worst.first < floor) return false;
            const uint64_t G = lamina::core::vmm_granularity();
            const int64_t room =
                (int64_t) (xcache.slot_offset(worst.first) / G) - (int64_t) ((xcache.slot_offset(floor) + G - 1) / G);
            return lamina::core::qsa_kv_elastic_need(std::min<int64_t>(rv.max_context, 131072) + 64) <= room;
        };
        if (lent && o.max_context_fit && lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr) {
            while (chunk > 4096 && !kv_holds(chunk)) chunk /= 2;
            if (chunk != rv.prefill_chunk) {
                std::fprintf(stderr,
                             "lamina: prompt chunk %lld -> %lld tokens so the context's K/V keeps room beside its "
                             "loan (no --max-context)\n",
                             (long long) rv.prefill_chunk, (long long) chunk);
                rv.prefill_chunk = chunk;
            }
        }
    }
    // --arena-place: the RAM's slow places go to the experts that stay on a GPU: below the slots each GPU's prompt
    // path borrows at every batched prompt (its cache's last ones) and, with the elastic K/V, below the slots the whole
    // context's K/V takes under the main GPU's loan (after the PLE table's load, whose reads would slow the timing)
    if (o.arena_place && srcp == &arena_src) {
        if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready())
            ple_table.wait_ram_load();
        const bool off = rv.second_gpu >= 0 && !rv.no_prompt_offload;
        auto below_loan = [&](lamina::core::ExpertCache& c, size_t pinned, uint64_t need) -> int64_t {
            SlotLoan l;
            l.cache = &c;
            l.keep = (int64_t) pinned;
            return l.plan_prefetch(need, 0) ? (int64_t) l.first : c.slots();
        };
        // A conservative loan bound: calibration can change the dense window between prompts.
        // The largest layer's streamed experts bound every transfer budget.
        using lamina::prefill::ExpertRunner;
        const int64_t chunk = rv.prefill_chunk;
        const int32_t* res1 = host_res.empty() ? nullptr : host_res.data();
        const int32_t* res2 = host_res2.empty() ? nullptr : host_res2.data();
        const uint64_t need1 = lamina::prefill::Prefill::bytes_needed(g, xlay, ss, chunk, off, prompt_helpers) +
                               (off ? 0 : ExpertRunner::prefetch_need(xlay, res1, nullptr, g.n_expert, true));
        const uint64_t need2 =
            ExpertRunner::bytes_needed(xlay, chunk, g.n_expert, true, true) +
            ExpertRunner::prefetch_need(xlay, res2, res1, g.n_expert, true,
                                        chunk >= ExpertRunner::kShiftMinTokens ? o.prompt_shift : 0.0);
        const bool borrow = rv.prefill_borrow && d_res != nullptr;
        stay1 = host_res.empty() ? 0 : !borrow ? xcache.slots() : below_loan(xcache, pin1.size(), need1);
        if (lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && stay1 > 0) {
            if (borrow) stay1 = std::min(stay1, below_loan(xcache, 0, worst_loan(off)));
            const uint64_t G = lamina::core::vmm_granularity();
            const uint64_t kv = (uint64_t) lamina::core::qsa_kv_elastic_need(rv.max_context + 64) * G + G;
            const uint64_t top = xcache.slot_offset(stay1);
            while (stay1 > (int64_t) pin1.size() && top - xcache.slot_offset(stay1) < kv) --stay1;
        }
        stay2 = host_res2.empty()  ? 0
                : !(off && borrow) ? gpu2.cache().slots()
                                   : below_loan(gpu2.cache(), work_pins[0].size(), need2);
        profile_rank.assign((size_t) (g.n_layers * g.n_expert), -1);
        for (size_t k = 0; k < profile.size(); ++k) {
            int32_t& r = profile_rank[(size_t) profile[k].first * (size_t) g.n_expert + (size_t) profile[k].second];
            if (r < 0) r = (int32_t) k;
        }
        std::fprintf(stderr,
                     "lamina: --arena-place: the experts in the main GPU's slots below %lld and the "
                     "second's below %lld stay there\n",
                     (long long) stay1, (long long) stay2);
        std::string line;
        const bool ok = arena_src.place(profile_rank, arena_on_gpu(), line);
        std::fprintf(stderr, "lamina: %s\n", line.c_str());
        if (!ok) return 1;
    }
    // the GPU tiers rank after the main GPU's on the same counts, each after the ones before it; the last decays them
    auto adapt = [&](std::string& adapt_err) -> bool {
        const bool tiers_adapt = tier2.on() && !o.no_second_gpu_adapt;
        if (!tier.adapt(drive.d.usage, adapt_err, !tiers_adapt)) return false;
        if (!tiers_adapt) return true;
        for (int t = 0; t < n_tiers; ++t)
            if (!tiers[(size_t) t].adapt.adapt(drive.d.usage, adapt_err, t + 1 == n_tiers)) return false;
        return pump_gap(&drive, adapt_err);
    };
    drive.adapt = adapt;
    if (tier.on()) drive.tier1 = &tier;   // its copies in pieces, or at once without a GPU tier (Drive::tier1)
    drive.burst = !tier2.on();
    tier.set_wait(drive.burst);
    tier.set_decay(o.adapt_decay);
    for (TierSlot& ts : tiers) ts.adapt.set_decay(o.adapt_decay);
    drive.n_layers = g.n_layers;
    drive.ring_us.assign((size_t) ((lamina::kernels::kVerifyMaxT + 1) * g.n_layers), 0.0);
    return 0;
}

bool FlashEngine::ram_fits(uint64_t arena_bytes) {
    const uint64_t need = arena_bytes + ple_ram;
    const std::string what = ple_ram > 0 ? "the model's experts and its PLE table" : "the model's experts";
    const lamina::platform::RamFit ram = lamina::platform::ram_fit(need);
    if (ram.total > 0)
        std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                     (double) need / kGiB, (double) ram.available / kGiB, (double) ram.total / kGiB);
    if (ram.too_much()) {
        std::fprintf(stderr, "lamina: %s\n",
                     ram.say(what, "a smaller quant of the model takes less, and a card's vram-only=auto (--gpu) "
                                   "keeps experts in VRAM instead")
                         .c_str());
        return false;
    }
    if (ram.tight())
        lamina::program::serve_warn(o.serve, ram.say(what, "close other programs, or use a smaller quant of the "
                                                           "model"));
    return true;
}

bool FlashEngine::load_experts() {
    arena_src.set_gguf(native_shards);
    const lamina::kernels::cpu::ExpertLayout& lay = xlay;
    uint64_t arena_bytes = lay.total;
    if (!vram_only.empty()) {
        // --prompt-split: the second stage streams the experts of its layers that its GPU lacks from this arena,
        // and the main GPU's pinned ones of those layers live nowhere else, so they stay here too (the first
        // stage's experts the main GPU lacks are the second GPU's, pinned there or streamed: as without the
        // split).  Before, a prompt of two chunks or more stopped at "the expert source has no blob".
        std::vector<uint8_t> left_out = vram_only;
        if (rv.prompt_split > 0)
            for (int64_t l = (int64_t) rv.prompt_split; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (uint8_t& v = left_out[(size_t) (l * g.n_expert + e)]; v == 1) v = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (left_out[(size_t) (l * g.n_expert + e)] != 0) arena_bytes -= lay.blob_bytes(l);
        arena_src.set_vram_only(std::move(left_out));
    }
    if (!ram_fits(arena_bytes)) return false;
    arena_src.set_uncached(o.no_file_cache);
    if (!arena_src.open(g.n_layers, g.n_expert, kLoadThreads, err)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return false;
    }
    std::fprintf(stderr, "lamina: expert arena: %s\n", arena_src.note().c_str());
    std::fprintf(stderr, "lamina: loaded %.2f GiB at %.2f GiB/s\n",
                 (double) (xlay.total - arena_src.vram_only_bytes()) / (1024.0 * 1024 * 1024),
                 arena_src.load_gib_per_second());
    srcp = &arena_src;
    return true;
}

// The experts only in VRAM go from the model's files straight into their slots: (slot, layer, expert) each, read by
// upload_pieces' threads, each through a stage of its own (pageable where the driver refuses a pinned one: the arena
// can take its pinned limit).

bool FlashEngine::is_vram_only(int64_t layer, int64_t expert) {
    return !vram_only.empty() && vram_only[(size_t) layer * (size_t) g.n_expert + (size_t) expert] != 0;
}

bool FlashEngine::fill_from_model(lamina::core::ExpertCache& cache, int device,
                                  const std::vector<std::array<int32_t, 3>>& list, std::string& e) {
    if (list.empty()) return true;
    const lamina::core::OnDevice on(device);
    if (!on.ok) {
        e = lamina::core::device_refused(device);
        return false;
    }
    const lamina::core::UploadPiece piece = [&](size_t i, uint8_t* stage, void*& dev, uint64_t& bytes,
                                                std::string& why) {
        const auto [slot, l, ex] = list[i];
        dev = cache.device_slot(slot);
        bytes = xlay.blob_bytes(l);
        return arena_src.read_file_blob(l, ex, stage, why);
    };
    return lamina::core::upload_pieces(list.size(), xlay.max_blob, piece, "copying a VRAM-only expert", e);
}

// a slot holding an expert only in VRAM read back and compared with the model's bytes

bool FlashEngine::verify_from_model(lamina::core::ExpertCache& cache, int32_t slot, int64_t layer, int64_t expert,
                                    std::string& e) {
    std::vector<uint8_t> want(xlay.max_blob);
    const int64_t bytes = (int64_t) xlay.blob_bytes(layer);
    return arena_src.read_file_blob(layer, expert, want.data(), e) && cache.verify_slot(slot, want.data(), e, bytes);
}

// The start's profile fills: a cache's copies from the arena as one submission on a stream of its GPU, every GPU's
// in flight at once (an RTX 3090's x4 link takes 2.4-3.4 s for its cache), landed before the arena's placement moves
// what they read.

bool FlashEngine::queue_fill(lamina::core::ExpertCache& cache, int device,
                             const std::vector<lamina::core::ExpertCache::SlotFill>& list, const std::string& who,
                             std::string& e) {
    if (list.empty()) return true;
    const lamina::core::OnDevice on(device);
    if (!on.ok) {
        e = who + ": " + lamina::core::device_refused(device);
        return false;
    }
    Fill f;
    f.device = device;
    f.cache = &cache;
    f.first = list.front();
    f.last = list.back();
    f.who = who;
    for (const auto& x : list) f.bytes += (uint64_t) x.bytes;
    if (!f.stream.create(cudaStreamNonBlocking)) {
        e = who + ": no stream for its fill";
        return false;
    }
    if (fills_in_flight.v.empty()) fills_in_flight.t0 = Clock::now();
    if (!cache.fill_slots(list, f.stream, e)) {
        (void) cudaStreamSynchronize(f.stream);   // those queued before the refusal
        e = who + ": " + e;
        return false;
    }
    fills_in_flight.v.push_back(std::move(f));
    return true;
}

bool FlashEngine::land_fills(std::string& e) {
    bool ok = true;
    uint64_t bytes = 0;
    for (Fill& f : fills_in_flight.v) {
        const lamina::core::OnDevice on(f.device);
        const cudaError_t r = cudaStreamSynchronize(f.stream);
        bytes += f.bytes;
        if (ok && r != cudaSuccess) {
            e = f.who + ": " + cudaGetErrorString(r);
            ok = false;
        }
    }
    const double s = std::chrono::duration<double>(Clock::now() - fills_in_flight.t0).count();
    for (Fill& f : fills_in_flight.v) {
        const lamina::core::OnDevice on(f.device);
        if (ok && !(f.cache->verify_slot(f.first.slot, f.first.blob, e, f.first.bytes) &&
                    f.cache->verify_slot(f.last.slot, f.last.blob, e, f.last.bytes))) {
            e = f.who + ": " + e;
            ok = false;
        }
    }
    if (ok && !fills_in_flight.v.empty())
        std::fprintf(stderr,
                     "lamina: the profile's experts copied to %zu GPU%s (%.2f GiB) in %.2f s; each one's first "
                     "and last slots verified\n",
                     fills_in_flight.v.size(), fills_in_flight.v.size() > 1 ? "s" : "", (double) bytes / kGiB, s);
    fills_in_flight.v.clear();
    return ok;
}

void FlashEngine::forget_fill(const lamina::core::ExpertCache& cache) {
    for (auto it = fills_in_flight.v.begin(); it != fills_in_flight.v.end(); ++it)
        if (it->cache == &cache) {
            const lamina::core::OnDevice on(it->device);
            (void) cudaStreamSynchronize(it->stream);
            fills_in_flight.v.erase(it);
            return;
        }
}

// --ple-io ram: the table goes into RAM once the SSD has delivered the experts and the draft layer (with pinned
// experts the arena loads later, before the cache's fill: the table follows it there)

void FlashEngine::start_ple_ram() {
    if (ple_table.is_open() && !ple_table.start_ram_load(err))
        std::fprintf(stderr, "lamina: %s; its rows stay on the SSD\n", err.c_str());
}

// The largest loan the main GPU's prompt path can take: its buffers for the longest chunk with a whole layer
// streamed (the prefetch area grows with the experts the cache does not hold).  The elastic K/V stays below it.

uint64_t FlashEngine::worst_loan(bool off) { return worst_loan(off, rv.prefill_chunk); }

uint64_t FlashEngine::worst_loan(bool off, int64_t chunk) {
    const auto& lay = xlay;
    uint64_t stride = 0;
    for (int64_t l = 0; l < lay.n_layers; ++l)
        stride =
            std::max<uint64_t>(stride, (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)));
    // (with pinned experts and the second GPU's share of the prompt path, no layer streams here: the loan is its
    // buffers alone, Prefill::bytes_for)
    const uint64_t worst_pre = !pin1.empty() && off ? 0 : stride * (uint64_t) g.n_expert;
    return lamina::prefill::Prefill::bytes_needed(g, xlay, ss, chunk, off, prompt_helpers) + worst_pre + worst_pre / 10;
}

// per (layer, expert): whether it stays on a GPU, from the residency as it is now

std::vector<uint8_t> FlashEngine::arena_on_gpu() {
    std::vector<uint8_t> on((size_t) (g.n_layers * g.n_expert), 0);
    for (size_t i = 0; i < on.size(); ++i)
        on[i] = (!host_res.empty() && host_res[i] >= 0 && host_res[i] < stay1) ||
                (!host_res2.empty() && host_res2[i] >= 0 && host_res2[i] < stay2);
    return on;
}

// ---- the batched prompt path, and the second GPU's share of its experts (not --no-prompt-offload): what it reads
// of the start, for the serve loop's and the generate mode's alike

PromptPath::Inputs FlashEngine::prompt_inputs() {
    PromptPath::Inputs in;
    in.wt = &wt;
    in.embed = &native_embed;
    in.g = &g;
    in.ss = &ss;
    in.src = srcp;
    in.lay = &xlay;
    in.profile = &profile;
    in.stream = main_cs;
    in.main = {&xcache, &host_res, &pin1, &tier};
    in.d_res = d_res;
    for (int t = 0; t < 2; ++t)
        in.tiers[t] = {&tiers[(size_t) t].gpu.cache(), &tiers[(size_t) t].res, &work_pins[(size_t) t],
                       t < n_tiers ? &tiers[(size_t) t].adapt : nullptr};
    in.n_tiers = n_tiers;
    in.mtp = &mtp;
    in.mrope = &mrope;
    in.mrope_host = &mrope_host;
    return in;
}

// the verifier over the main GPU's expert cache (its residency and hits, the split head) and the draft layer bound to
// its rows, for the serve loop and the one-shot run alike

bool FlashEngine::make_verifier(lamina::core::Verifier& ver) {
    lamina::core::VerifyHits vh;
    vh.res = host_res.data();
    vh.cache_base = thits.cache_base;
    vh.slot_off = xcache.slot_offsets();
    vh.slots = xcache.slots();
    vh.blob = thits.blob;
    vh.layout = &xlay;
    ver.set_split_head(split_head.get());
    using lamina::core::PcieMode;   // (before init: it carves the staging blobs where the share lands in them)
    ver.set_pcie_mode(rv.pcie_mode == "direct"   ? PcieMode::Direct
                      : rv.pcie_mode == "kernel" ? PcieMode::Kernel
                                                 : PcieMode::Dma);
    ver.set_pcie_share(pcie_share() > 0);
    if (!ver.init(wt, native_embed, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.max_window(), err))
        return false;
    // the split head's input: its GPU's kernel reads the main GPU's rows over its peer access (core::PeerLinks), none
    // through mapped memory (LAMINA_P2P_HEAD=0, an A/B)
    if (split_head != nullptr && split_head->on()) {
        static const bool head_peer = [] {
            const char* v = std::getenv("LAMINA_P2P_HEAD");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool on = head_peer && lamina::core::PeerLinks::get().reaches(split_head->device(), rv.main_gpu);
        split_head->set_source(on ? ver.head_mixed() : nullptr);
        ver.set_head_peer(on);
    }
    if (!rv.dflash.empty()) {   // the trunk's rows it reads, written by every window
        if (!dflash.bind(native_embed, native_head, err)) return false;
        ver.set_taps(dflash.tap_layers(), dflash.tap_rows());
    }
    return rv.mtp.empty() || mtp.bind(wt, native_embed, &native_head, ver.final_R_all(), err);
}

int FlashEngine::pcie_share() const {
    constexpr int kOne = lamina::core::kPcieShareOne;
    return std::max(0, std::min(kOne, (int) (rv.pcie_frac * kOne + 0.5)));
}

// the verifier's options, the tiers' hooks into it (prefetch, the watch, the updates at the tail) and the drive's view
// of it (the plan sink, the residency snapshot, the PCIe share, the routing counts), set after init by the serve loop
// and the one-shot run alike

void FlashEngine::hook_verifier(lamina::core::Verifier& ver) {
    // --deterministic-adapt sends the main tier's moves at the window's tail: after the window's last layer read
    if (o.deterministic_adapt && tier.on()) tier.set_after(ver.window_done());
    ver.set_split(o.spec_split);
    ver.set_profile(o.window_profile);
    bool prefetching = false;
    for (int t = 0; t < n_tiers; ++t)
        prefetching =
            prefetching || (tiers[(size_t) t].gpu.prefetch_slots() > 0 && drive.d.tiers[t].prefetch_bytes > 0);
    if (prefetching) ver.set_predict(&drive_predict, &drive, rv.adapt_every > 0 && o.adapt_swaps > 0);
    if (n_tiers > 0) {
        ver.set_tiers(n_tiers);
        ver.set_watch(&drive_watch, &drive);
        // a tier whose kernels reach the main GPU's memory stores its rows there (LAMINA_P2P_TIER_ROWS=0, an A/B:
        // through host memory as without peer access)
        static const bool tier_rows = [] {
            const char* v = std::getenv("LAMINA_P2P_TIER_ROWS");
            return v == nullptr || std::atoi(v) != 0;
        }();
        for (int t = 0; t < n_tiers; ++t)
            ver.set_tier_peer(t, tier_rows &&
                                     lamina::core::PeerLinks::get().reaches(rv.tier_gpus[(size_t) t], rv.main_gpu));
    }
    if (drive.tier1 != nullptr || !drive.paced.empty()) {   // the tiers' updates start at the tail
        ver.set_tail(&drive_tail, &drive);
        ver.set_rows_in(&drive_rows_in, &drive, tier.guarded());
    }
    drive.d.plan = ver.plan_sink();
    drive.d.host_res = ver.residency();   // the snapshot the windows decide their GPU hits by
    drive.d.pcie_num = pcie_share();
    if (rv.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
}

}   // namespace lamina::program
