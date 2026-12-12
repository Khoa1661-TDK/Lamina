// src/kernels/cpu/native_expert.cpp - native (GGUF-form) experts on the CPU: ggml-cpu's dots, or from a layer's
// thresholds its own kernels (the header).
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cpu/iq_avx2.hpp"
#include "lamina/kernels/cpu/iq_avx512.hpp"
#include "lamina/kernels/cpu/nvfp4_avx2.hpp"
#include "lamina/kernels/cpu/tq_cpu.hpp"
#include "lamina/kernels/expf_contract.hpp"
#include "lamina/platform/cpu_arch.hpp"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace lamina::kernels::cpu {
namespace {

// ggml-cpu's entry for `type`, nullptr past its table: ggml indexes it unchecked, and a file names ids it lacks (MXFP8,
// the APR types)
const ggml_type_traits_cpu* traits(int type) {
    return type >= 0 && type < GGML_TYPE_COUNT ? ggml_get_type_traits_cpu((ggml_type) type) : nullptr;
}

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

// Inkling 2's activation in SwiGLU's place (ExpertAct::inkling)
inline float inkling_act(float g, float u, float beta, float lbeta) {
    return beta * std::tanh(g / beta) / (1.f + std::exp(-g)) * (lbeta * std::tanh(u / lbeta));
}

[[noreturn]] void refuse_act(const char* who) {
    std::fprintf(stderr, "lamina: %s given GELU experts, which the GPU's kernels alone run\n", who);
    std::abort();
}

// The kernels this CPU runs and the switches leave on, read once: what native_fmt picks from and the quantizers call.
// Their files are compiled for AVX2 or AVX-512, so calling one on a CPU without it is an illegal instruction, not a
// slow path: every probe here is expert_layout.cpp's.
struct CpuKernels {
    // an AVX-512 CPU
    bool avx512 = false;
    // iq_avx512.cpp's rows, unless LAMINA_NO_IQ512
    bool iq512 = false;
    // iq_avx2.cpp's i-quant rows, unless LAMINA_NO_IQ256
    bool iq256 = false;
    // its IQ4_NL down rows, unless LAMINA_NO_IQ4NL
    bool iq4nl = false;
    // nvfp4_avx2.cpp's dot products, unless LAMINA_NVFP4_MT=0
    bool nvfp4 = false;
    // q8k_quant_avx2 for Q8_K, the i-quant rows' activations, unless LAMINA_NO_Q8K_AVX2: ggml-cpu's x86 quantizer is
    // the scalar reference, ~3 us per token and layer on the host before the pool can start; it writes the same bytes
    bool q8k = false;
    // LAMINA_IQ_MT_MIN (#152: pick_kernels)
    int mt_min = 2;
    // LAMINA_IQ3S_MT1's IQ3_S rows of one token on the AVX2 kernel (pick_kernels)
    bool iq3s_one = false;
};

const CpuKernels& cpu_kernels() {
    static const CpuKernels kernels = [] {
        const auto unset = [](const char* name) { return std::getenv(name) == nullptr; };
        CpuKernels k;
        k.avx512 = cpu_avx512_ok();
        k.iq512 = k.avx512 && unset("LAMINA_NO_IQ512");
        const bool avx2 = cpu_avx2_ok();
        k.iq256 = avx2 && unset("LAMINA_NO_IQ256");
        k.iq4nl = avx2 && unset("LAMINA_NO_IQ4NL");
        const char* nvfp4 = std::getenv("LAMINA_NVFP4_MT");
        k.nvfp4 = avx2 && (nvfp4 == nullptr || std::atoi(nvfp4) != 0);
        k.q8k = avx2 && unset("LAMINA_NO_Q8K_AVX2");
        const char* mt_min = std::getenv("LAMINA_IQ_MT_MIN");
        if (mt_min != nullptr) k.mt_min = std::atoi(mt_min);
        const char* iq3s_one = std::getenv("LAMINA_IQ3S_MT1");
        k.iq3s_one = mt_min == nullptr && iq3s_one != nullptr && std::atoi(iq3s_one) != 0 && k.iq256 && !k.avx512 &&
                     iq256_gather_setting() != 0 && cpu_gather_fast();
        return k;
    }();
    return kernels;
}

// NVFP4's dot products are ggml's bits at any group size: from two tokens, where they decode a row once for them
constexpr int kNvfp4MtMin = 2;

// The i-quant kernel of a layer's matrix of `type`, gate/up or down.  The kernels decode the weights once for all
// tokens: 2.0-2.4x ggml-cpu at three tokens, no faster at one (all are bound by the codebook lookups, ~5 GB/s per
// core), measured by native_expert_parity.  AVX-512 first, then the AVX-2 one (Zen 2/3, Intel 12th-14th gen).
// LAMINA_NO_IQ512 drops an AVX-512 CPU to the AVX-2 kernel, LAMINA_NO_IQ256 drops the AVX-2 kernel; ggml-cpu's dot is
// reached only with both set (and on a CPU without AVX-512, LAMINA_NO_IQ512 changes nothing).  A format with only an
// AVX-2 kernel (IQ4_XS) takes it on CPUs without AVX-512 alone.  On an AVX-512 CPU its rows are faster than ggml's
// (a Ryzen 9700X, an expert's gate/up on one thread: 0.17 -> 0.14 ms at two tokens, 0.34 -> 0.18 at four), but decode
// was no faster: the pool reads its experts at the RAM's rate (49 GB/s), 1.1-1.4 tokens an expert, and a token's rows
// would round otherwise alone than in a group.  Each kernel only for the formats it implements: its switch over them
// would leave the rows unwritten.
NativeKernel iq_kernel(const CpuKernels& k, int type) {
    if (k.iq512 && iq512_supported(type)) return NativeKernel::Iq512;
    if (k.iq256 && iq256_supported(type) && (!k.avx512 || iq512_supported(type))) return NativeKernel::Iq256;
    return NativeKernel::Ggml;
}

// From how many tokens the i-quant kernels run a matrix of `type` (#152), ggml's dot below.  The default 2 is the
// measured-fastest rule, but a token's expert rows then round differently alone than in a group, so greedy output can
// depend on how many drafts a verify window held.  LAMINA_IQ_MT_MIN=1 (opt-in) uses the kernels for every group:
// output independent of the drafting, at a measured -1..-3% decode on IQ3_S (AVX-512).
// IQ3_S where the AVX-2 kernel gathers its grid (cpu_gather_fast, unless LAMINA_IQ256_GATHER=0) on a CPU without
// AVX-512: there that kernel beats ggml's dot for ONE token too (14900KF P-core, an expert's gate/up rows: 0.34 ->
// 0.19 ms; its E-cores, which keep the scalar decode: 0.71 -> 0.68), and in decode most CPU experts serve one token of
// the window.  So IQ3_S takes it for every group, and those rows no longer depend on the drafting.  A machine-wide
// rule, not a per-core one: every core rounds an expert the same.  LAMINA_IQ_MT_MIN set keeps its rule.  Opt-in
// (LAMINA_IQ3S_MT1=1): it changes a lone token's IQ3_S rounding on those CPUs.
int iq_mt_min(const CpuKernels& k, int type) { return k.iq3s_one && type == GgmlType::IQ3_S ? 1 : k.mt_min; }

// native_fmt's pick of a layer's kernels (NativeFmt::gu_kernel, d_kernel) and from how many tokens they run
void pick_kernels(NativeFmt& f) {
    const CpuKernels& k = cpu_kernels();
    f.gu_kernel = f.d_kernel = NativeKernel::Ggml;
    f.gu_mt_min = f.d_mt_min = 1;
    if (tq_supported(f.gu_type)) {   // a trellis layer (native_fmt: both matrices), any group
        f.gu_kernel = f.d_kernel = NativeKernel::Trellis;
        return;
    }
    f.gu_kernel = iq_kernel(k, f.gu_type);
    if (f.gu_kernel != NativeKernel::Ggml) f.gu_mt_min = iq_mt_min(k, f.gu_type);
    if (k.nvfp4 && f.gu_type == GgmlType::NVFP4) {
        f.gu_kernel = NativeKernel::Nvfp4;
        f.gu_mt_min = kNvfp4MtMin;
    }
    if (k.nvfp4 && f.d_type == GgmlType::NVFP4) {
        f.d_kernel = NativeKernel::Nvfp4;
        f.d_mt_min = kNvfp4MtMin;
    } else if (k.iq4nl && f.d_type == GgmlType::IQ4_NL) {
        // the IQ4_NL kernel decodes the nibbles and absolutises the weights once per block instead of once per token;
        // #152: the gate/up rows' rule
        f.d_kernel = NativeKernel::Iq256;
        f.d_mt_min = k.mt_min;
    } else if ((f.d_kernel = iq_kernel(k, f.d_type)) != NativeKernel::Ggml) {
        f.d_mt_min = iq_mt_min(k, f.d_type);
    }
}

}   // namespace

// The "is this format handled by that kernel" questions, answered here and not next to the kernels: iq_avx512.cpp is
// compiled for AVX-512 and iq_avx2.cpp for AVX2, and these are asked on any CPU (the tests ask before they check what
// it runs).  A function in a wide-ISA file may use that ISA anywhere in its body, so an answer that is only a
// comparison must not come from one (#795).
bool iq512_supported(int type) noexcept {
    return type == GgmlType::IQ2_XXS || type == GgmlType::IQ2_XS || type == GgmlType::IQ3_XXS ||
           type == GgmlType::IQ3_S || type == GgmlType::IQ2_S;
}

bool iq256_supported(int type) noexcept {
    return type == GgmlType::IQ2_XXS || type == GgmlType::IQ2_XS || type == GgmlType::IQ3_XXS ||
           type == GgmlType::IQ3_S || type == GgmlType::IQ2_S || type == GgmlType::IQ4_XS;
}

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    init_once();
    static const bool q5k_fma = ggml_q5_K_mins_rounding() == 1;   // this build's, probed once
    f.q5k_fma = q5k_fma;
    // the trellis types are not ggml's: tq_cpu.hpp's kernels, q8_1 activations
    if (tq_supported(gu_type) || tq_supported(d_type)) {
        if (!tq_supported(gu_type) || !tq_supported(d_type)) {
            err = "native experts: a layer of trellis experts with a down or gate/up of another format";
            return false;
        }
        if (n_embd > H || n_ff > FF || n_embd % kTqBlock || n_ff % kTqBlock) {
            err = "native experts: the trellis experts' geometry is not whole blocks of the pool's rows";
            return false;
        }
        f.gu_type = gu_type;
        f.d_type = d_type;
        f.gu_act = f.d_act = GgmlType::Q8_1;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.gu_row = (size_t) (n_embd / kTqBlock) * tq_block_bytes(gu_type);
        f.d_row = (size_t) (n_ff / kTqBlock) * tq_block_bytes(d_type);
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = 2 * f.up_off;
        f.bytes = f.down_off + f.d_row * (size_t) n_embd;
        f.act_bytes = (size_t) (n_embd / kQ8Values) * kQ8_1Bytes;
        f.h_bytes = (size_t) (n_ff / kQ8Values) * kQ8_1Bytes;
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
            err = "native experts: activation larger than the pool's buffers";
            return false;
        }
        pick_kernels(f);
        return true;
    }
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    if (tg == nullptr || tg->vec_dot == nullptr || td == nullptr || td->vec_dot == nullptr) {
        const int t = tg && tg->vec_dot ? d_type : gu_type;
        err = std::string("native experts: ggml-cpu has no dot product for ") + lamina::ggml_type_name((uint32_t) t) +
              " (type " + std::to_string(t) + ")";
        return false;
    }
    const ggml_type_traits_cpu* ag = traits(tg->vec_dot_type);
    const ggml_type_traits_cpu* ad = traits(td->vec_dot_type);
    if (ag == nullptr || ag->from_float == nullptr || ad == nullptr || ad->from_float == nullptr) {
        err = "native experts: ggml-cpu cannot quantize an activation for this layer";
        return false;
    }
    if (n_embd > H || n_ff > kNativeFF) {   // the pool's per-token rows (ExpertPool's SplitBufMulti)
        err = "native experts: an expert wider than the pool's buffers (at most " + std::to_string(kNativeFF) + " x " +
              std::to_string(H) + ")";
        return false;
    }
    if (n_embd % ggml_blck_size((ggml_type) gu_type) || n_ff % ggml_blck_size((ggml_type) d_type) ||
        n_embd % ggml_blck_size(tg->vec_dot_type) || n_ff % ggml_blck_size(td->vec_dot_type)) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = (int) tg->vec_dot_type;
    f.d_act = (int) td->vec_dot_type;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    f.d_row = ggml_row_size((ggml_type) d_type, n_ff);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = 2 * f.up_off;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    f.act_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    f.h_bytes = ggml_row_size(td->vec_dot_type, n_ff);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    pick_kernels(f);
    return true;
}

namespace {
#if LAMINA_X86
bool q8k_avx2(int type) { return type == GgmlType::Q8_K && cpu_kernels().q8k; }
#endif
}   // namespace

// the GPU's exact kernels' operations in their order: expf_contract(-g), 1 + it, g over that, times u
float native_swiglu_exact(float g, float u) noexcept { return (g / (1.f + expf_contract(-g))) * u; }

int ggml_q5_K_mins_rounding() {
    init_once();
    // Zero quants and scales but scales[4] (sub-block 0's min, m): the dot is the blocks' dmin * m * bsums[0].
    const auto* tr = traits(GgmlType::Q5_K);
    const float yd[] = {0.7310586f, 1.2345678f, 0.913f, 1.0571f, 0.3318f, 1.7779f, 0.6211f, 1.4142135f};
    for (int k = 0; k + 1 < (int) (sizeof yd / sizeof yd[0]); ++k) {
        block_q5_K x[2] = {};
        block_q8_K y[2] = {};
        const float dm[2] = {0.0137f, 0.00931f};
        const int m[2] = {37, 53}, bsum[2] = {1500, -1789};
        float dmin[2];
        for (int b = 0; b < 2; ++b) {
            x[b].data.data.dmin = ggml_fp32_to_fp16(dm[b]);
            x[b].scales[4] = (uint8_t) m[b];
            y[b].d = yd[k + b];
            y[b].bsums[0] = (int16_t) bsum[b];
            dmin[b] = -(yd[k + b] * ggml_fp16_to_fp32(x[b].data.data.dmin));
        }
        const float t0 = (float) (m[0] * bsum[0]), t1 = (float) (m[1] * bsum[1]);
        const float s0 = dmin[0] * t0;
        const float fused = std::fma(dmin[1], t1, s0);
        const float p1 = dmin[1] * t1;
        const float separate = s0 + p1;
        if (fused == separate) continue;   // these values round alike either way: the next pair
        float got = 0.f;
        tr->vec_dot(2 * QK_K, &got, 0, x, 0, y, 0, 1);
        return got == fused ? 1 : got == separate ? 0 : -1;
    }
    return -1;
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    if (f.had_gu) {
        float r[H];
        std::memcpy(r, x, (size_t) f.n_embd * sizeof(float));
        hadamard_rotate(r, (int) f.n_embd, f.had_block, f.gu_signs);
        traits(f.gu_act)->from_float(r, dst, f.n_embd);
        return;
    }
#if LAMINA_X86
    if (q8k_avx2(f.gu_act)) {
        q8k_quant_avx2(x, dst, f.n_embd);
        return;
    }
#endif
    traits(f.gu_act)->from_float(x, dst, f.n_embd);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (f.had_d) {
        float r[kNativeFF];
        std::memcpy(r, h, (size_t) f.n_ff * sizeof(float));
        hadamard_rotate(r, (int) f.n_ff, f.had_block, f.d_signs);
        traits(f.d_act)->from_float(r, dst, f.n_ff);
        return;
    }
#if LAMINA_X86
    if (q8k_avx2(f.d_act)) {
        q8k_quant_avx2(h, dst, f.n_ff);
        return;
    }
#endif
    traits(f.d_act)->from_float(h, dst, f.n_ff);
}

namespace {
// Gate and up rows [r0, r1) through ggml-cpu's dot a token, then the layer's activation `act(g, u)`
template <class Act>
void ggml_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* x, int nt, float* const* ff, int r0,
                  int r1, Act act) {
    const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot;
    const int n = (int) f.n_embd;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, x[t], 0, 1);
            dot(n, &u, 0, ur, 0, x[t], 0, 1);
            ff[t][r] = act(g, u);
        }
    }
}

// Gate and up rows [r0, r1) through a kernel's plain rows (`rows`: out[t][r] = w_r . a[t]), for an activation its
// gate/up rows do not compute: a chunk of rows at a time, the gate dots into `ff`, the up dots beside them on the
// stack, then `act(g, u)`
using PlainRows = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
template <class Act>
void plain_gu_rows(PlainRows rows, const NativeFmt& f, const uint8_t* blob, const void* const* x, int nt,
                   float* const* ff, int r0, int r1, Act act) {
    constexpr int kChunk = 64;
    float ub[MAXT][kChunk];
    float* gp[MAXT];
    float* up[MAXT];
    for (int c0 = r0; c0 < r1; c0 += kChunk) {
        const int len = std::min(kChunk, r1 - c0);
        for (int t = 0; t < nt; ++t) {
            gp[t] = ff[t] + c0;
            up[t] = ub[t];
        }
        const uint8_t* g = blob + (size_t) c0 * f.gu_row;
        rows(f.gu_type, g, f.gu_row, (int) f.n_embd, x, nt, gp, 0, len);
        rows(f.gu_type, g + f.up_off, f.gu_row, (int) f.n_embd, x, nt, up, 0, len);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < len; ++r) gp[t][r] = act(gp[t][r], ub[t][r]);
    }
}

#if LAMINA_X86
// The same through nvfp4_avx2.cpp's dot products of several tokens (at most MAXT: the entries' check_group): each row
// decoded once for them, every token's bits ggml's
template <class Act>
void nvfp4_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* x, int nt, float* const* ff, int r0,
                   int r1, Act act) {
    const int n = (int) f.n_embd;
    float g[MAXT], u[MAXT];
    for (int r = r0; r < r1; ++r) {
        nvfp4_dots(blob + (size_t) r * f.gu_row, n, x, nt, g);
        nvfp4_dots(blob + f.up_off + (size_t) r * f.gu_row, n, x, nt, u);
        for (int t = 0; t < nt; ++t) ff[t][r] = act(g[t], u[t]);
    }
}

// NVFP4 rows [r0, r1) of `w` the same way: out[t][r]
void nvfp4_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* x, int nt, float* const* out, int r0,
                int r1) {
    float s[MAXT];
    for (int r = r0; r < r1; ++r) {
        nvfp4_dots(w + (size_t) r * row_bytes, n, x, nt, s);
        for (int t = 0; t < nt; ++t) out[t][r] = s[t];
    }
}
#endif

// Gate and up rows [r0, r1) through the layer's dot products, then `act(g, u)`: from gu_mt_min tokens the layer's
// kernel's for a group (the trellis and i-quant kernels' plain rows; NVFP4's, ggml's bits), else ggml-cpu's a token
// (which has no dot product for the trellis types: their kernel takes every group)
template <class Act>
void dot_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* x, int nt, float* const* ff, int r0,
                 int r1, Act act) {
    if (nt >= f.gu_mt_min) {
        switch (f.gu_kernel) {
            case NativeKernel::Trellis: plain_gu_rows(tq_rows, f, blob, x, nt, ff, r0, r1, act); return;
#if LAMINA_X86
            case NativeKernel::Nvfp4: nvfp4_gu_rows(f, blob, x, nt, ff, r0, r1, act); return;
            case NativeKernel::Iq512: plain_gu_rows(iq512_rows, f, blob, x, nt, ff, r0, r1, act); return;
            case NativeKernel::Iq256: plain_gu_rows(iq256_rows, f, blob, x, nt, ff, r0, r1, act); return;
#endif
            default: break;
        }
    }
    ggml_gu_rows(f, blob, x, nt, ff, r0, r1, act);
}
}   // namespace

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                    int r1) {
    check_group(nt, "native_gu_rows");
    if (f.act == ExpertAct::gelu) refuse_act("native_gu_rows");
    if (f.act == ExpertAct::inkling) {   // Inkling 2: the products times the blob's gate/up scale, then its activation
        float sc = 1.f;
        if (f.scale_off) std::memcpy(&sc, blob + f.scale_off, 4);
        dot_gu_rows(f, blob, act, nt, ff, r0, r1, [sc, beta = f.act_beta, lbeta = f.act_lbeta](float g, float u) {
            return inkling_act(g * sc, u * sc, beta, lbeta);
        });
        return;
    }
    if (f.swiglu_limit > 0.f) {   // the clamped SwiGLU (Hy4-flash): ggml_swiglu_clamp's arithmetic
        const float lim = f.swiglu_limit;
        dot_gu_rows(f, blob, act, nt, ff, r0, r1,
                    [lim](float g, float u) { return swiglu(std::min(g, lim), std::clamp(u, -lim, lim)); });
        return;
    }
    if (nt >= f.gu_mt_min) {
        switch (f.gu_kernel) {
            case NativeKernel::Trellis:
                tq_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
#if LAMINA_X86
            case NativeKernel::Iq512:
                iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            case NativeKernel::Iq256:
                iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
#endif
            default: break;
        }
    }
    if (f.exact) dot_gu_rows(f, blob, act, nt, ff, r0, r1, [](float g, float u) { return native_swiglu_exact(g, u); });
    else dot_gu_rows(f, blob, act, nt, ff, r0, r1, [](float g, float u) { return swiglu(g, u); });
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                      int r1) {
    check_group(nt, "native_down_rows");
    const uint8_t* w = blob + f.down_off;
    const int n = (int) f.n_ff;
    if (nt >= f.d_mt_min) {
        switch (f.d_kernel) {
            case NativeKernel::Trellis: tq_rows(f.d_type, w, f.d_row, n, hq, nt, out, r0, r1); return;
#if LAMINA_X86
            case NativeKernel::Nvfp4: nvfp4_rows(w, f.d_row, n, hq, nt, out, r0, r1); return;
            case NativeKernel::Iq512: iq512_rows(f.d_type, w, f.d_row, n, hq, nt, out, r0, r1); return;
            case NativeKernel::Iq256:
                if (f.d_type == GgmlType::IQ4_NL) iq4nl256_down_rows(w, f.d_row, n, hq, nt, out, r0, r1);
                else iq256_rows(f.d_type, w, f.d_row, n, hq, nt, out, r0, r1);
                return;
#endif
            default: break;
        }
    }
    const ggml_vec_dot_t dot = traits(f.d_type)->vec_dot;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = w + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = s;
        }
    }
}

}   // namespace lamina::kernels::cpu
