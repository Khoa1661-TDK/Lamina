// include/lamina/kernels/activation.cuh - SiLU and the sigmoid (SwiGLU is silu(gate) * up) in the three arithmetics
// the kernels keep, each named for its rounding, so a kernel shows which one it matches:
//   _fast  ggml-cuda's (llama.cpp compiles its CUDA backend with --use_fast_math): __expf's ex2.approx, then an
//          approximate division or reciprocal; in a file without that flag the same instructions without the flush
//          of subnormals (.ftz) the flag adds
//   _rn    the same exponential, the division correctly rounded (what `/` is in a file without the flag)
//   _expf  CUDA's expf (within 2 ulp) and the division correctly rounded, the qwen35 path's: for files without the
//          flag (under it, expf is __expf)
// And SwiGLU's clamped form, ggml's tanh GELU (GEGLU is gelu(gate) * up).
#pragma once

#include "lamina/kernels/fast_math.cuh"

#include <cuda_runtime.h>

namespace lamina::kernels {

__device__ __forceinline__ float silu_fast(const float x) { return __fdividef(x, 1.0f + __expf(-x)); }

/// silu_fast(g) * u, clamped where lim > 0 as ggml's swiglu clamp (Hy4-flash's routed experts): silu(min(g, L)) *
/// clamp(u, -L, L)
__device__ __forceinline__ float swiglu_clamped(float g, float u, const float lim) {
    if (lim > 0.f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return silu_fast(g) * u;
}

/// `1.0f / y` under --use_fast_math in a file of either mode: __fdividef(1, y) under the flag adds a flushing move
__device__ __forceinline__ float sigmoid_fast(const float x) { return frcp_fm(1.0f + __expf(-x)); }

__device__ __forceinline__ float silu_rn(const float x) { return __fdiv_rn(x, 1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_rn(const float x) { return __frcp_rn(1.0f + __expf(-x)); }

/// An attention output gated, x * sigmoid(g), as ggml-cuda computes it (its sigmoid, then the product) and flushed as
/// under --use_fast_math in a file of either mode, its instructions written out: every path's decode and prompt
/// kernels gate with it, so a token's output is gated alike in both
__device__ __forceinline__ float gated(const float x, const float g) {
    float r;
    asm("{\n\t.reg .f32 e;\n\tmul.ftz.f32 e, %2, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"
        "add.ftz.f32 e, e, 0f3F800000;\n\trcp.approx.ftz.f32 e, e;\n\tmul.ftz.f32 %0, %1, e;\n\t}"
        : "=f"(r)
        : "f"(x), "f"(g));
    return r;
}

__device__ __forceinline__ float silu_expf(const float x) { return __fdiv_rn(x, 1.0f + expf(-x)); }

/// GELU's tanh form as ggml-cuda writes it (ggml_cuda_op_gelu_single)
__device__ __forceinline__ float gelu_tanh(const float x) {
    constexpr float kCoefA = 0.044715f, kSqrt2OverPi = 0.79788456080286535587989211986876f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoefA * x * x)));
}
__device__ __forceinline__ float sigmoid_expf(const float x) { return __frcp_rn(1.0f + expf(-x)); }

}   // namespace lamina::kernels
