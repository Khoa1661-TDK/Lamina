#pragma once

#include <cstddef>

namespace lamina::kernels {
/// The rows (tokens) one product takes at most, and with them a forward: a decode or verify window's, the
/// kernels' and the CPU rows' bounds
inline constexpr int kMmvqMaxCols = 8;
}   // namespace lamina::kernels

namespace lamina::kernels {

// GGUF weight rows against q8_1 activations: Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS
// by llama.cpp's generic MMVQ (adapted from 3cf03257f), IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S by iq_mmvq
// (iq_kernels.hpp). The activations are quantized as ggml's quantize_q8_1 (the build's ggml) writes them.
// All pointers are device pointers, at least 4-byte aligned (an interleaved copy x_il kQ81IlAlign), with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as ggml-cuda's build does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8.
// Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// A block's scale or sum past FP16's range is stored as the largest finite half (q8_1_finite.hpp).
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. true (default): the ncols == 1 layout, every column bitwise equal to a single-column call.
// false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to float rounding, no faster on the
// RTX 3090 (native_mmvq.cu). Set before graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();

// One quantization may serve multiple weight matrices sharing the same input. A q8_1 block stores its FP16 scale d
// and, as ggml's quantizers do, d times the sum of its 32 codes.
// silu(gate) * up (n_in x ncols floats each), rounded to q8_1 as native_quantize_q8_1 rounds: the Qwen3.6 path's
// hidden rows in one kernel.
void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream);

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine (lamina/artifact/ggml_type.hpp): the formats above. Unsupported IDs throw in the
// byte-count and launch helpers; only the capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream);

// Up to kMmvqJobs products of one weight format and n_in in one launch, each with its own matrix, activations
// (ncols columns of q8_1 blocks, as native_mmvq's) and output: job j's y[c * n_out + r] is native_mmvq's for it,
// bitwise - a launch's own time (2-3 us on this path's small products) is paid once.  False, and nothing launched:
// a format or shape without this kernel (Q8_0 rows of 32+ blocks have it), where the caller's separate native_mmvq
// calls stand.
constexpr int kMmvqJobs = 6;
struct MmvqJob {
    const void* weights;
    const void* x_q8_1;
    float* y;
    int n_out;
    const void* x_il = nullptr;   // native_mmvq_il_jobs: the columns' interleaved copy
};
bool native_mmvq_jobs(int ggml_type, const MmvqJob* jobs, int n_jobs, int n_in, int ncols, void* stream);
// native_mmvq_jobs for 2..8 columns read from each job's interleaved copy (x_il below; x_q8_1 is not read): the same
// values bitwise, through native_mmvq_il's kernel with a warp two rows.  False, and nothing launched, for a format
// without it (Q8_0 has it) or a job without its copy (or one not kQ81IlAlign-aligned).  Both refuse a null stream.
bool native_mmvq_il_jobs(int ggml_type, const MmvqJob* jobs, int n_jobs, int n_in, int ncols, void* stream);

// 2..8 columns also INTERLEAVED, so one 16-byte load reads a position of every column: CP = 2 (2
// columns), 4 (3-4) or 8 (5-8), the columns from ncols to CP never written (their products never stored);
// nb = n_in / 32 blocks; int32 bm[nb][8][CP] (block-major), int32
// pm[8][nb][CP] (position-major), float d[nb][CP] (each block's scale as the dots read it, __low2float of ds), float
// s[nb][CP] (its sum, __high2float of ds: Q4_0's dot reads it).
constexpr int native_q8_1_il_cp(int ncols) { return ncols <= 2 ? 2 : ncols <= 4 ? 4 : 8; }
static_assert(native_q8_1_il_cp(kMmvqMaxCols) >= kMmvqMaxCols, "the interleaved copy holds a window's columns");
/// The copy's alignment: its readers load 8 and 16 bytes at a time
inline constexpr std::size_t kQ81IlAlign = 16;
std::size_t native_q8_1_il_bytes(int n_in, int ncols);
// native_quantize_q8_1 that also writes the interleaved copy to x_il (native_q8_1_il_bytes); 2 <= ncols <= 8.
void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
// The interleaved copy of a q8_1 image of 2 <= ncols <= 8 columns another kernel wrote (native_quantize_q8_1's layout):
// native_quantize_q8_1_il's x_il for the same values.
void native_q8_1_il_from(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
// The copy's parts in a buffer of native_q8_1_il_bytes, for a kernel that writes the copy beside its own q8_1 image:
// column c's int p (4 values) of block b at bm[(8 b + p) cp + c] and pm[(p nb + b) cp + c], the block's scale and sum
// at d[b cp + c] and s[b cp + c] (the floats of the image's halves); cp = native_q8_1_il_cp(ncols), nb = n_in / 32.
struct Q81IlView {
    int* bm;
    int* pm;
    float* d;
    float* s;
};
Q81IlView native_q8_1_il_view(void* x_il, int n_in, int ncols);
// Where a kernel writes its output rows as q8_1 beside their floats (q8_1_il.cuh's writers): column c's block b at
// q + c nb blocks (native_quantize_q8_1's image, nb = n_in / 32), and with 2+ columns and an x_il the interleaved copy
// (native_quantize_q8_1_il's, cp = native_q8_1_il_cp(ncols)); q null: no image.
struct Q81Out {
    void* q = nullptr;
    Q81IlView il{};
    int cp = 0, nb = 0;
};
static_assert(sizeof(Q81Out) == 5 * sizeof(void*) + 2 * sizeof(int),
              "Q81Out: no padding (a kernel argument a captured graph keeps)");
// The image of ncols columns of n_in values at x_q8_1 (null: none), with x_il (null, or ncols 1: none) its copy
Q81Out native_q8_1_out(void* x_q8_1, void* x_il, int n_in, int ncols);
// native_mmvq for 1 column (x_il unused) or 2..8 quantized by native_quantize_q8_1_il: with `tensor_cores`, the
// tensor-core kernels where their table takes the format, rows and columns (native_mma.hpp: native_mmvq's output to
// float rounding); else, bitwise native_mmvq's output, kernels in which a warp takes 1, 2 or 4 rows, reading 2+ columns
// from the interleaved copy, where they are the faster on the RTX 3090 (a table by format, columns and rows: Q4_0,
// IQ4_XS, Q4_K, Q5_K, Q6_K and Q8_0 matrices of 2+ columns and 2048+ rows, Q8_0's of 2 columns from 4096, IQ3_S ones;
// an RTX 50 its own rows a warp for IQ4_XS's 8192-12287), and native_mmvq otherwise.
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream, bool tensor_cores = true);
// Whether native_mmvq_il without the tensor cores runs a kernel of its own for that format, row count and column
// count (else it is native_mmvq, and the interleaved copy is not read).
bool native_mmvq_il_takes(int ggml_type, int n_out, int ncols);
// Tests and benchmarks: every native_mmvq_il call takes `rows` a warp (0: the tables), and with `one` 1 column too;
// rows other than 0 keep the tensor-core kernels out.
void native_mmvq_il_tune(int rows, bool one);

}   // namespace lamina::kernels
