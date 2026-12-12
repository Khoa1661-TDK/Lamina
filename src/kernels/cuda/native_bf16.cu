#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/launch.hpp"
#include "mmvf_multi.cuh"

#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace lamina::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 or F16 matrix, FP32 activation vectors, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
template <int BLOCK_SIZE, bool F16>
__global__ void f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y,
                                int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) partials[t] = 0.0f;
        __syncthreads();
    }
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const float2 weight = mmvf_pair<F16>(weights2[pair]);
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(weight.x, input.x, acc);
        acc = __fmaf_rn(weight.y, input.y, acc);
    }
    acc = warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// `f32_mmvf_kernel` for up to kMultiT activation rows, kRows weight rows a block (mmvf_multi_rows); the blocks past
// n_out's take the rows of a second matrix of the same input
constexpr int kMultiT = kMmvfMaxRows, kRows = 4;
template <int BLOCK_SIZE, bool F16>
__global__ void f32_mmvf_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ y, int n_in, int n_out, int n_tok,
                                      const uint16_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int blocks1 = (n_out + kRows - 1) / kRows;
    const bool first = (int) blockIdx.x < blocks1;
    const int row0 = (first ? (int) blockIdx.x : (int) blockIdx.x - blocks1) * kRows, n = first ? n_out : n_out2;
    const int rows = min(kRows, n - row0);
    float acc[kRows][kMultiT];
    mmvf_multi_rows<BLOCK_SIZE, kRows, F16>(x, (first ? w : w2) + (size_t) row0 * n_in, n_in, n_tok, rows, acc);
    if (threadIdx.x == 0)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
            for (int k = 0; k < kMultiT; ++k)
                if (r < rows && k < n_tok) (first ? y : y2)[(size_t) k * n + row0 + r] = acc[r][k];
}

/// `bf16_expert_mmvf`'s: entry blockIdx.y's kRows rows of its expert's matrix against its input row
template <int BLOCK_SIZE>
__global__ void bf16_expert_mmvf_kernel(const uint8_t* __restrict__ w, size_t stride, size_t off,
                                        const int32_t* __restrict__ ids, const float* __restrict__ x, int per_row,
                                        float* __restrict__ y, int n_in, int n_out) {
    const int e = (int) blockIdx.y, row0 = (int) blockIdx.x * kRows, rows = min(kRows, n_out - row0);
    const uint16_t* W = reinterpret_cast<const uint16_t*>(w + (size_t) ids[e] * stride + off) + (size_t) row0 * n_in;
    float acc[kRows][1];
    mmvf_multi_rows<BLOCK_SIZE, kRows, false, 1>(x + (size_t) (e / per_row) * n_in, W, n_in, 1, rows, acc);
    if (threadIdx.x == 0)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            if (r < rows) y[(size_t) e * n_out + row0 + r] = acc[r][0];
}

constexpr int kMmvfMostBlock = 256;   // the block sizes are whole warps up to it

int mmvf_block_size(int64_t n_in) {
    int best = kWarpSize;
    int64_t best_iterations = (n_in + 2 * kWarpSize - 1) / (2 * kWarpSize);
    for (int candidate = 2 * kWarpSize; candidate <= kMmvfMostBlock; candidate += kWarpSize) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

template <bool F16>
void f32_mmvf(const char* what, const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
              void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 ||
        n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string(what) + ": require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 || (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument(std::string(what) + ": null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
    with_count<1, kMmvfMostBlock / kWarpSize>(mmvf_block_size(n_in) / kWarpSize, [&](auto warps) {
        constexpr int N = warps * kWarpSize;
        f32_mmvf_kernel<N, F16><<<(unsigned) n_out, N, 0, st>>>(x, w, y, (int) n_in);
    });
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) throw std::runtime_error(std::string(what) + " launch: " + cudaGetErrorString(result));
}

template <bool F16>
void f32_mmvf_multi(const char* what, const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                    int n_tok, void* stream, const uint16_t* w2, float* y2, int64_t n_out2) {
    if (n_tok < 1 || n_tok > kMultiT) refuse("%s: 1..%d activation rows", what, kMultiT);
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 || n_out2 < 0 ||
        n_out + n_out2 > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string(what) + ": require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr || (n_out2 > 0 && (w2 == nullptr || y2 == nullptr)) ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w2) & 3u) != 0 || (reinterpret_cast<uintptr_t>(y) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y2) & 3u) != 0)
        throw std::invalid_argument(std::string(what) + ": null or misaligned pointer");
    if (n_tok == 1 && n_out2 == 0) {   // the same sums: a row a block streams the weights faster
        f32_mmvf<F16>(what, x, w, y, n_in, n_out, stream);
        return;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned blocks = (unsigned) ((n_out + kRows - 1) / kRows + (n_out2 + kRows - 1) / kRows);
    with_count<1, kMmvfMostBlock / kWarpSize>(mmvf_block_size(n_in) / kWarpSize, [&](auto warps) {
        constexpr int N = warps * kWarpSize;
        f32_mmvf_multi_kernel<N, F16>
            <<<blocks, N, 0, st>>>(x, w, y, (int) n_in, (int) n_out, n_tok, w2, y2, (int) n_out2);
    });
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) throw std::runtime_error(std::string(what) + " launch: " + cudaGetErrorString(result));
}

}   // namespace

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    f32_mmvf<false>("bf16_gemv_fp32_mmvf", x, w, y, n_in, n_out, stream);
}

void bf16_gemv_fp32_mmvf_multi(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int n_tok,
                               void* stream, const uint16_t* w2, float* y2, int64_t n_out2) {
    f32_mmvf_multi<false>("bf16_gemv_fp32_mmvf_multi", x, w, y, n_in, n_out, n_tok, stream, w2, y2, n_out2);
}

void bf16_expert_mmvf(const uint8_t* w, size_t stride, size_t off, const int32_t* ids, const float* x, int per_row,
                      float* y, int64_t n_in, int64_t n_out, int n_ent, void* stream) {
    if (n_ent <= 0) return;
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 ||
        n_out > std::numeric_limits<int>::max() || per_row < 1 || (stride & 3u) != 0 || (off & 3u) != 0)
        throw std::invalid_argument("bf16_expert_mmvf: positive even n_in, n_out, per_row and 4-byte strides");
    if (w == nullptr || ids == nullptr || x == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(w) & 3u) != 0)
        throw std::invalid_argument("bf16_expert_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) ((n_out + kRows - 1) / kRows), (unsigned) n_ent);
    with_count<1, kMmvfMostBlock / kWarpSize>(mmvf_block_size(n_in) / kWarpSize, [&](auto warps) {
        constexpr int N = warps * kWarpSize;
        bf16_expert_mmvf_kernel<N><<<grid, N, 0, st>>>(w, stride, off, ids, x, per_row, y, (int) n_in, (int) n_out);
    });
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_expert_mmvf launch: ") + cudaGetErrorString(result));
}

void f16_gemv_fp32_mmvf_multi(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int n_tok,
                              void* stream) {
    f32_mmvf_multi<true>("f16_gemv_fp32_mmvf_multi", x, w, y, n_in, n_out, n_tok, stream, nullptr, nullptr, 0);
}

}   // namespace lamina::kernels
