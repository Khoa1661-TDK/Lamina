// v5_split_u4.cu: Split UP (xb==24) and DOWN (hb==128) cleanly (zero dead branches/spills),
// XOR shuffle + even/odd rows, 3-tile preload for UP, 4-tile preload for DOWN.
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/nemo_prompt.hpp"
#include "lamina/kernels/q8_1_block.hpp"
#include "lamina/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
#error "nemo_mxfp4_fp4.cu must be compiled for sm_120a (or sm_121a) with block-scaled FP4 MMA support"
#endif

namespace lamina::kernels {
namespace {

struct __align__(16) Mxfp4Tile32 {
    uint4 qs[32];
    uint8_t e[32];
};
static_assert(sizeof(Mxfp4Tile32) == 32 * 17);

__device__ __forceinline__ float e8m0_half_fp4(uint8_t x) {
    return __uint_as_float(x < 2 ? 0x00200000u << x : (uint32_t) (x - 1) << 23);
}

__device__ __forceinline__ float nemo_clamped_relu2_fp4(float v) {
    if (v <= 0.0f) return 0.0f;
    const float a = 16.0f * tanhf(v * 0.0625f);
    return a * a;
}

__device__ __forceinline__ uint32_t digits_to_e2m1_unsigned(uint32_t d) {
    return (d << 1) - (d & (d >> 1));
}

__device__ __forceinline__ uint32_t digits_to_e2m1_signed(uint32_t d) {
    const uint32_t b0 = d & 0x01010101u;
    const uint32_t b1 = (d >> 1) & 0x01010101u;
    return ((b1 << 3) | (d << 1)) ^ ((b1 & b0) << 2);
}

__device__ __forceinline__ void pack_q8_1_b(const BlockQ8_1* __restrict__ bq, int g, int t,
                                            uint32_t& b0, uint32_t& b1) {
    const auto* qw = reinterpret_cast<const uint32_t*>(bq->qs);
    const uint32_t qlo = qw[t];
    const uint32_t qhi = qw[t + 4];
    const uint32_t shift = uint32_t(g & 3) * 2u;
    const uint32_t dlo = (qlo >> shift) & 0x03030303u;
    const uint32_t dhi = (qhi >> shift) & 0x03030303u;
    const bool is_top = (g & 3) == 3;
    const uint32_t elo = is_top ? digits_to_e2m1_signed(dlo) : digits_to_e2m1_unsigned(dlo);
    const uint32_t ehi = is_top ? digits_to_e2m1_signed(dhi) : digits_to_e2m1_unsigned(dhi);
    const uint32_t bv = elo | (ehi << 4);
    b0 = (g < 4) ? bv : 0u;
    b1 = (g < 4) ? 0u : bv;
}

__device__ __forceinline__ void mma_mxf4_m16n8k64(float d[4],
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr uint32_t kUnityScale = 0x7F7F7F7Fu;
    d[0] = 0.0f;
    d[1] = 0.0f;
    d[2] = 0.0f;
    d[3] = 0.0f;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kUnityScale), "r"(kUnityScale));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ void mxfp4_fp4_accum_xor(const float d[4], int odd, float dw, float d8,
                                                    float& acc) {
    const float s0 = fmaf(d[1], 4.0f, d[0]);
    const float s1 = fmaf(d[3], 4.0f, d[2]);
    const float send = odd ? s0 : s1;
    const float recv = __shfl_xor_sync(0xffffffffu, send, 1);
    const float lo = odd ? recv : s0;
    const float hi = odd ? s1 : recv;
    const float sumi = fmaf(hi, 32.0f, lo + lo);
    acc = fmaf(dw * d8, sumi, acc);
}

struct WeightFrag {
    uint32_t a0, a1, a2, a3;
    uint8_t e;
};

__device__ __forceinline__ WeightFrag load_w(const Mxfp4Tile32* __restrict__ tp, int lane, int row_self) {
    const auto* qw = reinterpret_cast<const uint32_t*>(tp->qs);
    WeightFrag f;
    f.a0 = qw[lane];
    f.a1 = qw[lane + 32];
    f.a2 = qw[lane + 64];
    f.a3 = qw[lane + 96];
    f.e = tp->e[row_self];
    return f;
}

__device__ __forceinline__ void dot_1_frag(const WeightFrag& wf, const BlockQ8_1* __restrict__ bq,
                                           int g, int t, int odd, float& acc) {
    const float d8 = __low2float(bq->ds);
    uint32_t b0, b1;
    pack_q8_1_b(bq, g, t, b0, b1);
    float d[4];
    mma_mxf4_m16n8k64(d, wf.a0, wf.a1, wf.a2, wf.a3, b0, b1);
    mxfp4_fp4_accum_xor(d, odd, e8m0_half_fp4(wf.e), d8, acc);
}

__device__ __forceinline__ void dot_2_frag(const WeightFrag& wf,
                                           const BlockQ8_1* __restrict__ bq0,
                                           const BlockQ8_1* __restrict__ bq1,
                                           int g, int t, int odd,
                                           float& acc0, float& acc1) {
    const float d8_0 = __low2float(bq0->ds);
    const float d8_1 = __low2float(bq1->ds);
    uint32_t b0_0, b1_0, b0_1, b1_1;
    pack_q8_1_b(bq0, g, t, b0_0, b1_0);
    pack_q8_1_b(bq1, g, t, b0_1, b1_1);
    float d0[4], d1[4];
    mma_mxf4_m16n8k64(d0, wf.a0, wf.a1, wf.a2, wf.a3, b0_0, b1_0);
    mma_mxf4_m16n8k64(d1, wf.a0, wf.a1, wf.a2, wf.a3, b0_1, b1_1);
    const float dw = e8m0_half_fp4(wf.e);
    mxfp4_fp4_accum_xor(d0, odd, dw, d8_0, acc0);
    mxfp4_fp4_accum_xor(d1, odd, dw, d8_1, acc1);
}

__device__ __forceinline__ float run_up_1(const Mxfp4Tile32* __restrict__ W,
                                          const BlockQ8_1* __restrict__ X,
                                          int xb, int warp, int lane, int g, int t, int odd, int row_self) {
    float acc = 0.0f;
    if (xb == 24) {
        const WeightFrag w0 = load_w(W + warp, lane, row_self);
        const WeightFrag w1 = load_w(W + warp + 8, lane, row_self);
        const WeightFrag w2 = load_w(W + warp + 16, lane, row_self);
        dot_1_frag(w0, X + warp, g, t, odd, acc);
        dot_1_frag(w1, X + warp + 8, g, t, odd, acc);
        dot_1_frag(w2, X + warp + 16, g, t, odd, acc);
    } else {
        for (int kb = warp; kb < xb; kb += 8)
            dot_1_frag(load_w(W + kb, lane, row_self), X + kb, g, t, odd, acc);
    }
    return acc;
}

__device__ __forceinline__ void run_up_2(const Mxfp4Tile32* __restrict__ W,
                                         const BlockQ8_1* __restrict__ X0,
                                         const BlockQ8_1* __restrict__ X1,
                                         int xb, int warp, int lane, int g, int t, int odd, int row_self,
                                         float& acc0, float& acc1) {
    acc0 = 0.0f;
    acc1 = 0.0f;
    if (xb == 24) {
        const WeightFrag w0 = load_w(W + warp, lane, row_self);
        const WeightFrag w1 = load_w(W + warp + 8, lane, row_self);
        const WeightFrag w2 = load_w(W + warp + 16, lane, row_self);
        dot_2_frag(w0, X0 + warp, X1 + warp, g, t, odd, acc0, acc1);
        dot_2_frag(w1, X0 + warp + 8, X1 + warp + 8, g, t, odd, acc0, acc1);
        dot_2_frag(w2, X0 + warp + 16, X1 + warp + 16, g, t, odd, acc0, acc1);
    } else {
        for (int kb = warp; kb < xb; kb += 8)
            dot_2_frag(load_w(W + kb, lane, row_self), X0 + kb, X1 + kb, g, t, odd, acc0, acc1);
    }
}

__device__ __forceinline__ float run_down_1(const Mxfp4Tile32* __restrict__ W,
                                            const BlockQ8_1* __restrict__ X,
                                            int hb, int warp, int lane, int g, int t, int odd, int row_self) {
    float acc = 0.0f;
    if (hb == 128) {
        #pragma unroll
        for (int kb = warp; kb < 128; kb += 32) {
            const WeightFrag w0 = load_w(W + kb, lane, row_self);
            const WeightFrag w1 = load_w(W + kb + 8, lane, row_self);
            const WeightFrag w2 = load_w(W + kb + 16, lane, row_self);
            const WeightFrag w3 = load_w(W + kb + 24, lane, row_self);
            dot_1_frag(w0, X + kb, g, t, odd, acc);
            dot_1_frag(w1, X + kb + 8, g, t, odd, acc);
            dot_1_frag(w2, X + kb + 16, g, t, odd, acc);
            dot_1_frag(w3, X + kb + 24, g, t, odd, acc);
        }
    } else {
        for (int kb = warp; kb < hb; kb += 8)
            dot_1_frag(load_w(W + kb, lane, row_self), X + kb, g, t, odd, acc);
    }
    return acc;
}

__device__ __forceinline__ void run_down_2(const Mxfp4Tile32* __restrict__ W,
                                           const BlockQ8_1* __restrict__ X0,
                                           const BlockQ8_1* __restrict__ X1,
                                           int hb, int warp, int lane, int g, int t, int odd, int row_self,
                                           float& acc0, float& acc1) {
    acc0 = 0.0f;
    acc1 = 0.0f;
    if (hb == 128) {
        #pragma unroll
        for (int kb = warp; kb < 128; kb += 32) {
            const WeightFrag w0 = load_w(W + kb, lane, row_self);
            const WeightFrag w1 = load_w(W + kb + 8, lane, row_self);
            const WeightFrag w2 = load_w(W + kb + 16, lane, row_self);
            const WeightFrag w3 = load_w(W + kb + 24, lane, row_self);
            dot_2_frag(w0, X0 + kb, X1 + kb, g, t, odd, acc0, acc1);
            dot_2_frag(w1, X0 + kb + 8, X1 + kb + 8, g, t, odd, acc0, acc1);
            dot_2_frag(w2, X0 + kb + 16, X1 + kb + 16, g, t, odd, acc0, acc1);
            dot_2_frag(w3, X0 + kb + 24, X1 + kb + 24, g, t, odd, acc0, acc1);
        }
    } else {
        for (int kb = warp; kb < hb; kb += 8)
            dot_2_frag(load_w(W + kb, lane, row_self), X0 + kb, X1 + kb, g, t, odd, acc0, acc1);
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_up_mxfp4_fp4_kernel(NemoExpertBatch batch, int n_lat, int n_ff,
                                 const BlockQ8_1* __restrict__ xq, BlockQ8_1* __restrict__ hq) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int odd = t & 1;
    const int row_self = g + ((t >> 1) << 4) + (odd << 3);
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;

    __shared__ float sRed[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.up[s]) + size_t(tm) * xb;
    const BlockQ8_1* X = xq + size_t(batch.tok[s]) * xb;
    sRed[warp][row_self] = run_up_1(W, X, xb, warp, lane, g, t, odd, row_self);
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[w][lane];
        q8_1_warp_block(nemo_clamped_relu2_fp4(sum), [&] { return hq + size_t(s) * hb + tm; }, lane, lane == 0);
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_mxfp4_fp4_kernel(NemoExpertBatch batch, int n_lat, int n_ff,
                                   const BlockQ8_1* __restrict__ hq, float* __restrict__ out) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int odd = t & 1;
    const int row_self = g + ((t >> 1) << 4) + (odd << 3);
    const int hb = n_ff / 32;

    __shared__ float sRed[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.dn[s]) + size_t(tm) * hb;
    const BlockQ8_1* H = hq + size_t(s) * hb;
    sRed[warp][row_self] = run_down_1(W, H, hb, warp, lane, g, t, odd, row_self);
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += sRed[w][lane];
        out[size_t(batch.dst[s]) * n_lat + tm * 32 + lane] = sum;
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_up_mxfp4_dedup_fp4_kernel(NemoDedupBatch batch, int n_lat, int n_ff,
                                       const BlockQ8_1* __restrict__ xq, BlockQ8_1* __restrict__ hq) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int odd = t & 1;
    const int row_self = g + ((t >> 1) << 4) + (odd << 3);
    const int xb = n_lat / 32;
    const int hb = n_ff / 32;
    const int t0 = batch.tok0[s];
    const int t1 = batch.tok1[s];

    __shared__ float sRed0[8][32];
    __shared__ float sRed1[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.up[s]) + size_t(tm) * xb;
    if (t1 < 0) {
        const BlockQ8_1* X0 = xq + size_t(t0) * xb;
        sRed0[warp][row_self] = run_up_1(W, X0, xb, warp, lane, g, t, odd, row_self);
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_fp4(sum), [&] { return hq + size_t(batch.hq0[s]) * hb + tm; },
                            lane, lane == 0);
        }
    } else {
        const BlockQ8_1* X0 = xq + size_t(t0) * xb;
        const BlockQ8_1* X1 = xq + size_t(t1) * xb;
        float acc0, acc1;
        run_up_2(W, X0, X1, xb, warp, lane, g, t, odd, row_self, acc0, acc1);
        sRed0[warp][row_self] = acc0;
        sRed1[warp][row_self] = acc1;
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_fp4(sum), [&] { return hq + size_t(batch.hq0[s]) * hb + tm; },
                            lane, lane == 0);
        } else if (warp == 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed1[w][lane];
            q8_1_warp_block(nemo_clamped_relu2_fp4(sum), [&] { return hq + size_t(batch.hq1[s]) * hb + tm; },
                            lane, lane == 0);
        }
    }
}

__global__ void __launch_bounds__(256)
nemo_grouped_down_mxfp4_dedup_fp4_kernel(NemoDedupBatch batch, int n_lat, int n_ff,
                                         const BlockQ8_1* __restrict__ hq, float* __restrict__ out) {
    const int tm = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int odd = t & 1;
    const int row_self = g + ((t >> 1) << 4) + (odd << 3);
    const int hb = n_ff / 32;
    const int t1 = batch.tok1[s];

    __shared__ float sRed0[8][32];
    __shared__ float sRed1[8][32];

    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(batch.dn[s]) + size_t(tm) * hb;
    if (t1 < 0) {
        const BlockQ8_1* H0 = hq + size_t(batch.hq0[s]) * hb;
        sRed0[warp][row_self] = run_down_1(W, H0, hb, warp, lane, g, t, odd, row_self);
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            out[size_t(batch.dst0[s]) * n_lat + tm * 32 + lane] = sum;
        }
    } else {
        const BlockQ8_1* H0 = hq + size_t(batch.hq0[s]) * hb;
        const BlockQ8_1* H1 = hq + size_t(batch.hq1[s]) * hb;
        float acc0, acc1;
        run_down_2(W, H0, H1, hb, warp, lane, g, t, odd, row_self, acc0, acc1);
        sRed0[warp][row_self] = acc0;
        sRed1[warp][row_self] = acc1;
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed0[w][lane];
            out[size_t(batch.dst0[s]) * n_lat + tm * 32 + lane] = sum;
        } else if (warp == 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sRed1[w][lane];
            out[size_t(batch.dst1[s]) * n_lat + tm * 32 + lane] = sum;
        }
    }
}

}   // namespace

bool nemo_mxfp4_fp4_code_loads_sm120a() noexcept {
    static std::atomic<int8_t> per_device[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = per_device[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        const bool cc_ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 12 && min == 0;
        cudaFuncAttributes a{};
        const bool loads =
            cc_ok &&
            cudaFuncGetAttributes(&a, nemo_grouped_up_mxfp4_fp4_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&a, nemo_grouped_down_mxfp4_fp4_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&a, nemo_grouped_up_mxfp4_dedup_fp4_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&a, nemo_grouped_down_mxfp4_dedup_fp4_kernel) == cudaSuccess;
        (void) cudaGetLastError();
        v = loads ? 1 : 2;
        per_device[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

cudaError_t nemo_launch_grouped_mxfp4_fp4(int n_lat, int n_ff, const NemoExpertBatch& batch,
                                          const void* x_q8_1, void* h_q8_1, float* out, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const BlockQ8_1*>(x_q8_1);
    auto* hq = static_cast<BlockQ8_1*>(h_q8_1);
    nemo_grouped_up_mxfp4_fp4_kernel<<<dim3(unsigned(n_ff / 32), unsigned(batch.count)), 256, 0, s>>>(
        batch, n_lat, n_ff, xq, hq);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    nemo_grouped_down_mxfp4_fp4_kernel<<<dim3(unsigned(n_lat / 32), unsigned(batch.count)), 256, 0, s>>>(
        batch, n_lat, n_ff, hq, out);
    return cudaGetLastError();
}

cudaError_t nemo_launch_grouped_mxfp4_dedup_fp4(int n_lat, int n_ff, const NemoDedupBatch& batch,
                                                const void* x_q8_1, void* h_q8_1, float* out, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const BlockQ8_1*>(x_q8_1);
    auto* hq = static_cast<BlockQ8_1*>(h_q8_1);
    nemo_grouped_up_mxfp4_dedup_fp4_kernel<<<dim3(unsigned(n_ff / 32), unsigned(batch.count)), 256, 0, s>>>(
        batch, n_lat, n_ff, xq, hq);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    nemo_grouped_down_mxfp4_dedup_fp4_kernel<<<dim3(unsigned(n_lat / 32), unsigned(batch.count)), 256, 0, s>>>(
        batch, n_lat, n_ff, hq, out);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Native Blackwell sm_120a MXFP4 FP4x2 (2-term residual E2M1 + UE8M0) prefill
// kernels. Zero weight unpacking, zero sA shared memory, zero scale FMAs in K.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float tanh_approx_fp4pf(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float nemo_clamped_relu2_fp4pf(float v) {
    if (v <= 0.0f) return 0.0f;
    const float a = 16.0f * tanh_approx_fp4pf(v * 0.0625f);
    return a * a;
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_fp4pf(float amax) {
    if (amax <= 0.0f) return 0u;
    const float t = amax * (1.0f / 6.0f);
    const uint32_t u = __float_as_uint(t);
    int e = int((u >> 23) & 0xFFu) + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    return uint8_t(max(1, min(254, e)));
}

__device__ __forceinline__ float ue8m0_to_inv_fp4pf(uint8_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(uint32_t(254 - int(e)) << 23);
}

__device__ __forceinline__ float ue8m0_to_f32_fp4pf(uint8_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(uint32_t(e) << 23);
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_fp4pf(float a, float b) {
    uint32_t out = 0;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\ncvt.u32.u8 %0, tmp;\n}"
        : "=r"(out) : "f"(a), "f"(b));
#else
    (void) a; (void) b;
#endif
    return out;
}

__device__ __forceinline__ float2 cvt_e2m1x2_to_f32_fp4pf(uint32_t e2m1_byte) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t h2 = 0;
    asm("{\n.reg .b8 b;\ncvt.u8.u32 b, %1;\ncvt.rn.f16x2.e2m1x2 %0, b;\n}"
        : "=r"(h2) : "r"(e2m1_byte));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    (void) e2m1_byte;
    return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ void mma_mxf4_2x_fp4pf(float d[4],
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1,
                                                  uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1; (void) sa; (void) sb;
    (void) d;
#endif
}

__global__ void q8_1_soa_to_fp4x2_kernel(const uint32_t* __restrict__ Xq, const float* __restrict__ Xd,
                                         int n_tok, int nb,
                                         uint4* __restrict__ Aq, uint8_t* __restrict__ Ae) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tok * nb;
    if (idx >= total) return;
    const uint4 w0 = reinterpret_cast<const uint4*>(Xq)[size_t(idx) * 2 + 0];
    const uint4 w1 = reinterpret_cast<const uint4*>(Xq)[size_t(idx) * 2 + 1];
    const float sc_q8 = Xd[idx];
    int8_t qi[32];
    reinterpret_cast<uint4*>(qi)[0] = w0;
    reinterpret_cast<uint4*>(qi)[1] = w1;
    int amax_i = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax_i = max(amax_i, abs(int(qi[i])));
    const uint8_t e0 = amax_to_ue8m0_fp4pf(float(amax_i) * sc_q8);
    const float sc0 = ue8m0_to_f32_fp4pf(e0);
    const float inv0 = sc_q8 * ue8m0_to_inv_fp4pf(e0);
    float r[32];
    uint8_t b0[16], b1[16];
    float amax1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t code = cvt_e2m1x2_fp4pf(float(qi[j]) * inv0, float(qi[j + 16]) * inv0);
        b0[j] = uint8_t(code);
        const float2 d = cvt_e2m1x2_to_f32_fp4pf(code);
        r[j] = float(qi[j]) * sc_q8 - d.x * sc0;
        r[j + 16] = float(qi[j + 16]) * sc_q8 - d.y * sc0;
        amax1 = fmaxf(amax1, fmaxf(fabsf(r[j]), fabsf(r[j + 16])));
    }
    const uint8_t e1 = amax_to_ue8m0_fp4pf(amax1);
    const float inv1 = ue8m0_to_inv_fp4pf(e1);
#pragma unroll
    for (int j = 0; j < 16; ++j)
        b1[j] = uint8_t(cvt_e2m1x2_fp4pf(r[j] * inv1, r[j + 16] * inv1));
    const size_t plane = size_t(nb) * n_tok;
    Aq[idx] = *reinterpret_cast<const uint4*>(b0);
    Aq[plane + idx] = *reinterpret_cast<const uint4*>(b1);
    Ae[idx] = e0;
    Ae[plane + idx] = e1;
}

__global__ void __launch_bounds__(256)
fp4_mxf4_up_128x64_fp4x2_kernel(const NemoTcMoETile* __restrict__ tiles,
                                const int32_t* __restrict__ tok_ids,
                                const uint4* __restrict__ Xq, const uint8_t* __restrict__ Xe, int n_tok,
                                uint4* __restrict__ Hq, uint8_t* __restrict__ He, int total_rows) {
    constexpr int BM = 128, BN = 64, WM = 32, WN = 32;
    constexpr int NB = 768 / 32;
    constexpr int OUT_NB = 4096 / 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int TM_CNT = BM / 32;
    constexpr int M_MMAS = WM / 16;
    constexpr int N_MMAS = WN / 8;
    constexpr int EPI_COLS = BN / 2;

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int tm0 = blockIdx.x * TM_CNT;
    const int bm = tm0 * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = (warp / WARPS_N) * WM;
    const int wx = (warp % WARPS_N) * WN;
    const int g = lane >> 2, t = lane & 3;

    union Smem {
        struct {
            uint32_t sB[2][2][BN][8];
            uint32_t sBe[2][2][BN];
        } mma;
        struct {
            float out[EPI_COLS][BM];
        } epi;
    };
    __shared__ Smem smem;
    __shared__ int32_t s_tok[BN];
    for (int i = tid; i < BN; i += 256)
        s_tok[i] = (i < tile.count) ? tok_ids[tile.row_off + i] : -1;
    __syncthreads();

    const size_t x_plane = size_t(NB) * n_tok;
    auto load_b = [&](int st, int kb0) {
        for (int idx = tid; idx < 2 * BN; idx += 256) {
            const int tr = idx / BN;
            const int c = idx % BN;
            const int gc = s_tok[c];
            if (gc >= 0) {
                const size_t i0 = size_t(tr) * x_plane + size_t(kb0) * n_tok + gc;
                const size_t i1 = i0 + n_tok;
                reinterpret_cast<uint4*>(smem.mma.sB[st][tr][c])[0] = Xq[i0];
                reinterpret_cast<uint4*>(smem.mma.sB[st][tr][c])[1] = Xq[i1];
                smem.mma.sBe[st][tr][c] = uint32_t(Xe[i0]) | (uint32_t(Xe[i1]) << 8);
            } else {
                reinterpret_cast<uint4*>(smem.mma.sB[st][tr][c])[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(smem.mma.sB[st][tr][c])[1] = make_uint4(0, 0, 0, 0);
                smem.mma.sBe[st][tr][c] = 0x7F7Fu;
            }
        }
    };
    load_b(0, 0);
    __syncthreads();

    float acc[M_MMAS][N_MMAS][4] = {};
    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(tile.w);
    int st = 0;
    for (int kb0 = 0; kb0 < NB; kb0 += 2) {
        const int nxt = st ^ 1;
        if (kb0 + 2 < NB) load_b(nxt, kb0 + 2);
        uint32_t a0[M_MMAS], a1[M_MMAS], a2[M_MMAS], a3[M_MMAS], sa[M_MMAS];
#pragma unroll
        for (int mi = 0; mi < M_MMAS; ++mi) {
            const int r0 = wy + mi * 16 + g, r1 = r0 + 8;
            const Mxfp4Tile32* tp0 = W + size_t(tm0 + (r0 >> 5)) * NB + kb0;
            const Mxfp4Tile32* tp1 = W + size_t(tm0 + (r1 >> 5)) * NB + kb0;
            a0[mi] = reinterpret_cast<const uint32_t*>(&tp0[0].qs[r0 & 31])[t];
            a1[mi] = reinterpret_cast<const uint32_t*>(&tp1[0].qs[r1 & 31])[t];
            a2[mi] = reinterpret_cast<const uint32_t*>(&tp0[1].qs[r0 & 31])[t];
            a3[mi] = reinterpret_cast<const uint32_t*>(&tp1[1].qs[r1 & 31])[t];
            const int sr = (t == 0) ? r0 : r1;
            const Mxfp4Tile32* tps = W + size_t(tm0 + (sr >> 5)) * NB + kb0;
            sa[mi] = uint32_t(tps[0].e[sr & 31]) | (uint32_t(tps[1].e[sr & 31]) << 8);
        }
#pragma unroll
        for (int ni = 0; ni < N_MMAS; ++ni) {
            const int col = wx + ni * 8 + g;
#pragma unroll
            for (int tr = 0; tr < 2; ++tr) {
                const uint32_t b0 = smem.mma.sB[st][tr][col][t];
                const uint32_t b1 = smem.mma.sB[st][tr][col][t + 4];
                const uint32_t sb = smem.mma.sBe[st][tr][col];
#pragma unroll
                for (int mi = 0; mi < M_MMAS; ++mi)
                    mma_mxf4_2x_fp4pf(acc[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sa[mi], sb);
            }
        }
        st = nxt;
        __syncthreads();
    }

    const size_t h_plane = size_t(OUT_NB) * total_rows;
    constexpr int n_blks = BM / 32;
    auto do_epilogue_half = [&](int c0) {
#pragma unroll
        for (int mi = 0; mi < M_MMAS; ++mi) {
            const int r0 = wy + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < N_MMAS; ++ni) {
                const int lc0 = wx + ni * 8 + 2 * t, lc1 = lc0 + 1;
                if (lc0 >= c0 && lc0 < c0 + EPI_COLS) {
                    smem.epi.out[lc0 - c0][r0] = nemo_clamped_relu2_fp4pf(acc[mi][ni][0]);
                    smem.epi.out[lc0 - c0][r1] = nemo_clamped_relu2_fp4pf(acc[mi][ni][2]);
                }
                if (lc1 >= c0 && lc1 < c0 + EPI_COLS) {
                    smem.epi.out[lc1 - c0][r0] = nemo_clamped_relu2_fp4pf(acc[mi][ni][1]);
                    smem.epi.out[lc1 - c0][r1] = nemo_clamped_relu2_fp4pf(acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
        const int n_cols = min(EPI_COLS, max(0, tile.count - c0));
        const int tasks = n_cols * n_blks;
        for (int task = tid; task < tasks; task += 256) {
            const int lc = task / n_blks;
            const int blk = task % n_blks;
            const float* p = smem.epi.out[lc] + blk * 32;
            float amax0 = 0.0f;
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                v[i] = p[i];
                amax0 = fmaxf(amax0, v[i]);
            }
            const uint8_t e0 = amax_to_ue8m0_fp4pf(amax0);
            const float sc0 = ue8m0_to_f32_fp4pf(e0);
            const float inv0 = ue8m0_to_inv_fp4pf(e0);
            uint8_t b0[16], b1[16];
            float r[32], amax1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t code = cvt_e2m1x2_fp4pf(v[j] * inv0, v[j + 16] * inv0);
                b0[j] = uint8_t(code);
                const float2 d = cvt_e2m1x2_to_f32_fp4pf(code);
                r[j] = v[j] - d.x * sc0;
                r[j + 16] = v[j + 16] - d.y * sc0;
                amax1 = fmaxf(amax1, fmaxf(fabsf(r[j]), fabsf(r[j + 16])));
            }
            const uint8_t e1 = amax_to_ue8m0_fp4pf(amax1);
            const float inv1 = ue8m0_to_inv_fp4pf(e1);
#pragma unroll
            for (int j = 0; j < 16; ++j)
                b1[j] = uint8_t(cvt_e2m1x2_fp4pf(r[j] * inv1, r[j + 16] * inv1));
            const size_t idx = size_t((bm >> 5) + blk) * total_rows + (tile.row_off + c0 + lc);
            Hq[idx] = *reinterpret_cast<const uint4*>(b0);
            Hq[h_plane + idx] = *reinterpret_cast<const uint4*>(b1);
            He[idx] = e0;
            He[h_plane + idx] = e1;
        }
        if (c0 == 0 && tile.count > EPI_COLS) __syncthreads();
    };
    do_epilogue_half(0);
    if (tile.count > EPI_COLS) do_epilogue_half(EPI_COLS);
}

__global__ void __launch_bounds__(256)
fp4_mxf4_down_128x64_fp4x2_kernel(const NemoTcMoETile* __restrict__ tiles,
                                  const int32_t* __restrict__ dst_ids,
                                  const uint4* __restrict__ Aq, const uint8_t* __restrict__ Ae, int stride_n,
                                  float* __restrict__ dst) {
    constexpr int BM = 128, BN = 64, WM = 32, WN = 32, NB = 4096 / 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int TM_CNT = BM / 32;
    constexpr int M_MMAS = WM / 16;
    constexpr int N_MMAS = WN / 8;

    const NemoTcMoETile tile = tiles[blockIdx.y];
    const int tm0 = blockIdx.x * TM_CNT;
    const int bm = tm0 * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = (warp / WARPS_N) * WM;
    const int wx = (warp % WARPS_N) * WN;
    const int g = lane >> 2, t = lane & 3;

    __shared__ uint32_t sB[2][2][BN][8];
    __shared__ uint32_t sBe[2][2][BN];
    __shared__ int32_t s_dst[BN];
    for (int i = tid; i < BN; i += 256)
        s_dst[i] = (i < tile.count) ? dst_ids[tile.row_off + i] : -1;

    const size_t plane = size_t(NB) * stride_n;
    auto load_b = [&](int st, int kb0) {
        for (int idx = tid; idx < 2 * BN; idx += 256) {
            const int tr = idx / BN;
            const int c = idx % BN;
            if (c < tile.count) {
                const size_t i0 = size_t(tr) * plane + size_t(kb0) * stride_n + tile.row_off + c;
                const size_t i1 = i0 + stride_n;
                reinterpret_cast<uint4*>(sB[st][tr][c])[0] = Aq[i0];
                reinterpret_cast<uint4*>(sB[st][tr][c])[1] = Aq[i1];
                sBe[st][tr][c] = uint32_t(Ae[i0]) | (uint32_t(Ae[i1]) << 8);
            } else {
                reinterpret_cast<uint4*>(sB[st][tr][c])[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(sB[st][tr][c])[1] = make_uint4(0, 0, 0, 0);
                sBe[st][tr][c] = 0x7F7Fu;
            }
        }
    };
    load_b(0, 0);
    __syncthreads();

    float acc[M_MMAS][N_MMAS][4] = {};
    const Mxfp4Tile32* W = reinterpret_cast<const Mxfp4Tile32*>(tile.w);
    int st = 0;
    for (int kb0 = 0; kb0 < NB; kb0 += 2) {
        const int nxt = st ^ 1;
        if (kb0 + 2 < NB) load_b(nxt, kb0 + 2);
        uint32_t a0[M_MMAS], a1[M_MMAS], a2[M_MMAS], a3[M_MMAS], sa[M_MMAS];
#pragma unroll
        for (int mi = 0; mi < M_MMAS; ++mi) {
            const int r0 = wy + mi * 16 + g, r1 = r0 + 8;
            const Mxfp4Tile32* tp0 = W + size_t(tm0 + (r0 >> 5)) * NB + kb0;
            const Mxfp4Tile32* tp1 = W + size_t(tm0 + (r1 >> 5)) * NB + kb0;
            a0[mi] = reinterpret_cast<const uint32_t*>(&tp0[0].qs[r0 & 31])[t];
            a1[mi] = reinterpret_cast<const uint32_t*>(&tp1[0].qs[r1 & 31])[t];
            a2[mi] = reinterpret_cast<const uint32_t*>(&tp0[1].qs[r0 & 31])[t];
            a3[mi] = reinterpret_cast<const uint32_t*>(&tp1[1].qs[r1 & 31])[t];
            const int sr = (t == 0) ? r0 : r1;
            const Mxfp4Tile32* tps = W + size_t(tm0 + (sr >> 5)) * NB + kb0;
            sa[mi] = uint32_t(tps[0].e[sr & 31]) | (uint32_t(tps[1].e[sr & 31]) << 8);
        }
#pragma unroll
        for (int ni = 0; ni < N_MMAS; ++ni) {
            const int col = wx + ni * 8 + g;
#pragma unroll
            for (int tr = 0; tr < 2; ++tr) {
                const uint32_t b0 = sB[st][tr][col][t];
                const uint32_t b1 = sB[st][tr][col][t + 4];
                const uint32_t sb = sBe[st][tr][col];
#pragma unroll
                for (int mi = 0; mi < M_MMAS; ++mi)
                    mma_mxf4_2x_fp4pf(acc[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sa[mi], sb);
            }
        }
        st = nxt;
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < M_MMAS; ++mi) {
        const int r0 = bm + wy + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < N_MMAS; ++ni) {
            const int lc0 = wx + ni * 8 + 2 * t, lc1 = lc0 + 1;
            if (lc0 < tile.count) {
                const int d0 = s_dst[lc0];
                dst[size_t(d0) * 768 + r0] = acc[mi][ni][0];
                dst[size_t(d0) * 768 + r1] = acc[mi][ni][2];
            }
            if (lc1 < tile.count) {
                const int d1 = s_dst[lc1];
                dst[size_t(d1) * 768 + r0] = acc[mi][ni][1];
                dst[size_t(d1) * 768 + r1] = acc[mi][ni][3];
            }
        }
    }
}

}   // namespace

bool nemo_mxf4_fp4x2_code_loads_sm120a() noexcept {
    static std::atomic<int8_t> per_device[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = per_device[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        const bool cc_ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 12 && min == 0;
        cudaFuncAttributes a{};
        const bool loads =
            cc_ok &&
            cudaFuncGetAttributes(&a, q8_1_soa_to_fp4x2_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&a, fp4_mxf4_up_128x64_fp4x2_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&a, fp4_mxf4_down_128x64_fp4x2_kernel) == cudaSuccess;
        (void) cudaGetLastError();
        v = loads ? 1 : 2;
        per_device[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

cudaError_t nemo_launch_q8_1_soa_to_fp4x2(const void* q8_packed, int n_tok, int nb,
                                          void* fp4_packed, void* stream) {
    const int tot = n_tok * nb;
    if (tot <= 0) return cudaSuccess;
    const auto* xq = static_cast<const uint32_t*>(q8_packed);
    const auto* xd = reinterpret_cast<const float*>(xq + size_t(nb) * n_tok * 8);
    auto* aq = static_cast<uint4*>(fp4_packed);
    auto* ae = reinterpret_cast<uint8_t*>(aq + size_t(2) * nb * n_tok);
    q8_1_soa_to_fp4x2_kernel<<<(tot + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        xq, xd, n_tok, nb, aq, ae);
    return cudaGetLastError();
}

cudaError_t nemo_launch_tc_moe_up_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                                              const void* lat_fp4, int n_tok, void* hid_fp4, int total_rows,
                                              void* stream) {
    if (ntiles <= 0 || total_rows <= 0) return cudaSuccess;
    const auto* xq = static_cast<const uint4*>(lat_fp4);
    const auto* xe = reinterpret_cast<const uint8_t*>(xq + size_t(2) * (768 / 32) * n_tok);
    auto* hq = static_cast<uint4*>(hid_fp4);
    auto* he = reinterpret_cast<uint8_t*>(hq + size_t(2) * (4096 / 32) * total_rows);
    fp4_mxf4_up_128x64_fp4x2_kernel<<<dim3(4096 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        tiles, tok_ids, xq, xe, n_tok, hq, he, total_rows);
    return cudaGetLastError();
}

cudaError_t nemo_launch_tc_moe_down_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                                                const void* hid_fp4, int total_rows, float* dst, void* stream) {
    if (ntiles <= 0 || total_rows <= 0) return cudaSuccess;
    const auto* hq = static_cast<const uint4*>(hid_fp4);
    const auto* he = reinterpret_cast<const uint8_t*>(hq + size_t(2) * (4096 / 32) * total_rows);
    fp4_mxf4_down_128x64_fp4x2_kernel<<<dim3(768 / 128, ntiles), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        tiles, dst_ids, hq, he, total_rows, dst);
    return cudaGetLastError();
}

}   // namespace lamina::kernels
