// include/lamina/kernels/cpu/native_expert.hpp - one routed expert in its GGUF form on the CPU.
//
// A native expert blob is the three GGUF slices back to back, [gate rows | up rows | down rows], of any type ggml-cpu
// has a dot for and the trellis types it lacks.  Below a layer's gu_mt_min / d_mt_min tokens of a group the rows run
// ggml-cpu's own arithmetic (`ggml_get_type_traits_cpu`: the activation quantized with the weight type's
// `vec_dot_type`, each row one `vec_dot`, what llama.cpp's CPU backend computes for the same tensor), from them the
// layer's kernels (NativeFmt): NVFP4's ggml's bits, the i-quant rows ggml's integer sums with the float additions in
// another order, the trellis rows and the pool's Q2_0 rows Lamina's own.  Hadamard-folded inputs are rotated first.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/expert_act.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace lamina::kernels::cpu {

/// Bytes of the largest quantized activation any native layer uses (2,560 values as Q8_K, 10 x 292 - or as BF16).
inline constexpr size_t kNativeActBytes = 5120;
/// The widest native expert's hidden (n_ff): the pool's per-token rows (Hy4-flash's 1,536; Flash-Next's 640).
inline constexpr int kNativeFF = 2048;
/// Bytes of the largest quantized down activation (2,048 values as Q8_K: 8 x 292).
inline constexpr size_t kNativeHBytes = 2560;

/// The CPU kernels of a layer's rows (NativeFmt::gu_kernel, d_kernel)
enum class NativeKernel : uint8_t {
    Ggml,      ///< ggml-cpu's vec_dot, a token at a time
    Trellis,   ///< tq_cpu.hpp's (the trellis types)
    Iq512,     ///< iq_avx512.cpp's i-quant rows
    Iq256,     ///< iq_avx2.cpp's: the i-quant rows, the IQ4_NL down rows
    Nvfp4,     ///< nvfp4_avx2.cpp's dot products
};

/// One layer's native expert geometry.
struct NativeFmt {
    int gu_type = -1, d_type = -1;   ///< ggml types of gate/up and of down
    int gu_act = -1, d_act = -1;     ///< their vec_dot_type (the activation formats)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;      ///< bytes per weight row
    size_t up_off = 0, down_off = 0;   ///< inside the blob
    size_t bytes = 0;                  ///< the whole blob
    /// Quantized activation sizes (n_embd of gu_act, n_ff of d_act)
    size_t act_bytes = 0, h_bytes = 0;
    /// Hadamard-folded weights (hadamard.hpp): the rotation's block, else 0
    int had_block = 0;
    bool had_gu = false, had_d = false;                    ///< which of the layer's inputs are rotated
    const float *gu_signs = nullptr, *d_signs = nullptr;   ///< their sign vectors (null: identity)
    /// SwiGLU's clamp (Hy4-flash's routed experts: silu(min(g, L)) * clamp(u, -L, L), ggml_swiglu_clamp); 0: none
    float swiglu_limit = 0.f;
    /// SwiGLU, or Inkling 2's activation in its place (GELU's experts are the GPU's alone)
    ExpertAct act = ExpertAct::swiglu;
    float act_beta = 0.f, act_lbeta = 0.f;
    /// > 0: two floats there in the blob, the scales of its gate/up and of its down rows' products (NVFP4's
    /// per-expert scales, as the GPU's NativeExpertLayout::scale_off), with Inkling 2's act (the SwiGLU rows read
    /// none).  The gate/up rows take theirs before the activation; the down rows' products are left without (the
    /// caller's, where it sums the experts' rows).
    size_t scale_off = 0;
    /// --expert-math exact, the run's for every layer (false: fast, the default).  The CPU pool always runs ggml's own
    /// contract (the vec_dot types above); this decides what the GPU does with the experts it holds:
    ///  - fast: llama.cpp's CUDA contract - q8_1 activations for gate/up and the hidden, lane-strided warp sums.  A GPU
    ///    hit agrees with the CPU computing the same expert to rounding (~1e-2 relative at the expert output, the
    ///    CPU's own distance from fp32), not bit for bit, so greedy output can change with which experts are resident.
    ///  - exact: the CPU pool's ggml arithmetic - Q8_K / Q8_0 / Q8_1 per the vec_dot types, the accumulation and
    ///    reduction order of ggml's x86 dots (AVX2 code: an AVX-512 build of the pinned ggml has no other branches for
    ///    these formats), and `expf_contract`, which the pool's SwiGLU takes too here - so a GPU hit is bit-identical
    ///    to the CPU's result and the output does not depend on residency.  Slower; for regression tests, A/B runs and
    ///    reproducible output.  Another CPU back end would need its own contract: arm64 builds, whose pool runs ggml's
    ///    ARM dots, refuse the mode (flash_experts_problem).
    bool exact = false;
    /// How this build's ggml rounds the Q5_K dot's mins (ggml_q5_K_mins_rounding() == 1: one FMA), which exact's Q5_K
    /// kernels follow (NativeExpertLayout::q5k_fma)
    bool q5k_fma = true;
    /// The CPU kernels of the gate/up and the down rows, which native_fmt picks by the formats, the CPU and the
    /// switches, and from how many tokens of a group they run (ggml-cpu's dot a token below that).  Trellis, Iq512
    /// and Iq256 compute the gate/up rows' SwiGLU themselves, under another activation their plain rows' dot
    /// products; Nvfp4's dot products take any activation.
    NativeKernel gu_kernel = NativeKernel::Ggml, d_kernel = NativeKernel::Ggml;
    int gu_mt_min = 1, d_mt_min = 1;
    /// The activation types the GPU's kernels take: the vec_dot types under `exact`, else Q8_1
    int gpu_gu_act() const { return exact ? gu_act : (int) GgmlType::Q8_1; }
    int gpu_d_act() const { return exact ? d_act : (int) GgmlType::Q8_1; }
};

/// An expert's rows of one of its matrices in its blob (role 0 gate, 1 up, 2 down, in that order): where they start
/// and their bytes, the expert's share of the model's tensor
struct ExpertSlice {
    size_t at = 0, bytes = 0;
};
inline ExpertSlice expert_slice(const NativeFmt& f, int role) {
    if (role == 0) return {0, f.up_off};
    if (role == 1) return {f.up_off, f.down_off - f.up_off};
    return {f.down_off, f.bytes - f.down_off};
}

/// Fills `f` for a layer; false (with a reason) when ggml-cpu has no dot product for a type.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);

/// x (n_embd floats) -> the gate/up activation (act_bytes), rotated first where the layer is Hadamard-folded.
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes), rotated first where the layer is Hadamard-folded.
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// silu(g) * u through `expf_contract`: the exact SwiGLU (swiglu_expf_parity checks it against the GPU's).
float native_swiglu_exact(float g, float u) noexcept;
/// How this build's ggml rounds ggml_vec_dot_q5_K_q8_K's `summs += dmin * total` (C, so the compiler decides): 1 one
/// FMA, 0 a product then a sum, -1 neither.  Probed on two blocks whose quants are zero; --expert-math exact's GPU
/// dots follow it (NativeFmt::q5k_fma, which native_fmt sets from it).
int ggml_q5_K_mins_rounding();
/// ff[t][r] = act(gate_r . a[t], up_r . a[t]) for rows r in [r0, r1), `nt` tokens (1 .. MAXT, check_group): the
/// layer's activation (SwiGLU as f.exact says, its clamp, Inkling 2's), on f.gu_kernel from f.gu_mt_min tokens (1: a
/// token's rows the same alone and in any group).
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                    int r1);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1), `nt` tokens (1 .. MAXT), on f.d_kernel from f.d_mt_min tokens.
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                      int r1);

}   // namespace lamina::kernels::cpu
