// include/lamina/kernels/iq_kernels.hpp - the GGUF expert and embedding formats on the GPU: the i-quants (IQ1_S,
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS), Q2_0, the K-quants Q3_K, Q4_K, Q5_K and Q6_K, Q5_0,
// Q5_1 and Q8_0, Agention's trellis types TQP5-TQP7 (Gyro-L), and NVFP4, MXFP4 and BF16 (Inkling 2 Mini's experts as
// its checkpoint and unsloth's largest file hold them).
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, see third_party/ggml/LICENSE and VERSION.txt), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include "lamina/artifact/ggml_type.hpp"

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
/// Values a row of the embedding kernel's (iq_embed_rows) is a multiple of: whole 256-value super-blocks.
inline constexpr int64_t kIqEmbedRowValues = 256;
/// Whether iq_embed_rows reads a table of `ggml_type` with rows of `n_embd` values (what a path's file check holds
/// its embedding to).
inline bool iq_embed_supported(int ggml_type, int64_t n_embd) noexcept {
    return iq_supported(ggml_type) && n_embd % kIqEmbedRowValues == 0;
}
/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block).
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// q8_1 blocks for `n_rows` rows of `n_cols` floats (n_cols a multiple of 32): y is n_rows * n_cols/32 blocks.
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// iq_mmvq for 2..8 columns from their interleaved copy (native_quantize_q8_1_il), or one from its q8_1 blocks,
/// bitwise, a warp taking `rows` rows (1, 2 or 4): IQ3_S.
bool iq_mmvq_il_supported(int ggml_type) noexcept;
void iq_mmvq_il(int ggml_type, const void* w, const void* x_q8_1, const void* x_il, float* y, int n_in, int n_out,
                int ncols, void* stream, int rows);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16; to fp32, the tests' reference (the values the fp16
/// form rounds).
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);
/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table of `n_rows` rows (`row_bytes` each; the table may
/// be mapped host memory) dequantized to fp32, `n_embd` per row (iq_embed_supported); an id outside the table (-1:
/// a pick of no finite logit) gives a row of zeros.
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, int64_t n_rows, const int32_t* tokens,
                   int64_t n_tok, int64_t n_embd, float* out, void* stream);
/// n experts' gate, up and down matrices to fp16 in one launch: expert i's blob at blobs[i] (a DEVICE array), its gate
/// and up rows interleaved into gu + i * 2 * n_ff * n_embd (gate row r at row 2r, up row r at 2r + 1, the order the
/// prompt path's interleaved SwiGLU reads) and its down rows into dn + i * n_embd * n_ff.
void iq_dequant_experts_f16(int gu_type, int d_type, const uint8_t* const* blobs, int n, size_t up_off, size_t down_off,
                            int64_t n_ff, int64_t n_embd, uint16_t* gu, uint16_t* dn, void* stream);

/// The layout of one native expert blob: [gate rows | up rows | down rows], raw GGUF blocks.  The kernels take it by
/// value: its padding is explicit fields, zero from the defaults, so a captured graph's argument holds no byte the
/// host's stack left there (the static_assert below holds it to that).
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int gu_act = GgmlType::Q8_1, d_act = GgmlType::Q8_1;   // ggml vec_dot activation types
    bool q5k_fma = true;       // exact Q5_K dots: the mins' sum as one FMA (cpu::NativeFmt::q5k_fma)
    bool shape_rows = false;   // the decoded-once kernels at every compiled shape's widths (core::kCompiledShapes:
                               // n_embd 2048 and n_ff 512 too), not Flash-Next's alone: the Flash-Next path's layouts
    uint8_t q5k_fma_pad[6] = {};
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;      // bytes per row
    size_t up_off = 0, down_off = 0;   // byte offsets inside the blob
    size_t bytes = 0;                  // the whole blob
    int had_block = 0;                 // Hadamard-folded down weights: h is rotated
                                       // before it is quantized (hadamard.hpp)
    int32_t had_block_pad = 0;
    const float* d_signs = nullptr;   // their sign vector, n_ff floats on this device, or null
    float swiglu_limit = 0.f;         // SwiGLU's clamp: silu(min(g, L)) * clamp(u, -L, L) (Hy4-flash); 0: none
    int act = 0;                      // 0: SwiGLU; 1: beta tanh(g / beta)
                                      // sigmoid(g) * lbeta tanh(u / lbeta) (Inkling 2)
    float act_beta = 0.f, act_lbeta = 0.f;
    size_t scale_off = 0;   // > 0: two floats there in the blob, the scales of its gate/up and down rows'
                            // products (NVFP4's per-expert scales); the q8_1 kernels alone read them
    bool x_il = false;      // the caller's q8_1 activations are interleaved (q8_1_il16.hpp): the kernels
                            // that decode an NVFP4 word once take them, where native_expert_il says so
    uint8_t x_il_pad[7] = {};
};
static_assert(sizeof(NativeExpertLayout) == 6 * sizeof(int) + 3 * sizeof(float) + sizeof(int32_t) + 3 * sizeof(bool) +
                                                6 + 7 + 2 * sizeof(int64_t) + 6 * sizeof(size_t) + sizeof(const float*),
              "NativeExpertLayout: a field the compiler pads after (make its padding a field)");
/// `native_expert_grouped` has kernels for this layout that read interleaved activations (NVFP4 gate/up and down rows
/// at Inkling 2 Mini's shape): a caller sets `x_il` and writes its q8_1 blocks in that order; the rows are the same
/// to the bit as with plain blocks.
bool native_expert_il(const NativeExpertLayout& L);
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int gu_act = -1,
                                        int d_act = -1);

/// Whether --expert-math exact (cpu::NativeFmt::exact: the CPU pool's ggml arithmetic on the GPU) has bit-exact GPU
/// kernels for these weight and CPU activation types (Q4_K/Q5_K gate/up with Q8_K, and Q5_1 + Q8_1 or Q8_0 + Q8_0
/// down).  Other formats only have the fast kernels; native_expert_grouped refuses any other pair but q8_1's.
bool native_expert_exact_supported(int gu_type, int d_type, int gu_act, int d_act) noexcept;
/// Whether the GPU has the dot products (native_expert_grouped) and the dequantizers (the prompt path) for a layer's
/// gate/up and down formats at this geometry.  `fp_rows`: BF16, MXFP4 and NVFP4 too - the Inkling 2 path's, which
/// reads their per-expert scales (NativeExpertLayout::scale_off) and gives the FP4 tensor cores their own activations;
/// the other paths' loaders and prompt kernels do neither.
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, bool fp_rows = false) noexcept;
/// Exact's dot products alone, for their test: `n_rows` rows of `type` (Q4_K, Q5_K, Q5_1, Q8_0; `row_bytes` apart,
/// device) against one activation row in the CPU's vec_dot type (`n` values, device) -> out[r] (device); `q5k_fma`:
/// the Q5_K mins' rounding (cpu::NativeFmt::q5k_fma).
void native_exact_dot_rows(int type, const void* rows, size_t row_bytes, int n_rows, const void* x, int64_t n,
                           bool q5k_fma, float* out, void* stream);
/// Exact's Q8_0 quantizer of the hidden rows, for its test: n floats (device) -> n / 32 blocks of Q8_0 (device).
void native_q8_0_contract_probe(const float* x, int64_t n, void* y, void* stream);

/// Bytes of scratch `native_expert_grouped` needs for `cap_entries` entries: the hidden activations in the larger of
/// its formats (Q8_0 or Q8_1).
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff, bool rotated = false);
/// y = H_128 (signs * x), the Hadamard-folded experts' rotation (hadamard.hpp), per 128 values of each of
/// `rows` rows of `width` floats (a multiple of 128), bitwise hadamard_rotate; x and y
/// may be the same.  `signs`: `width` floats on this device, or null.
void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, const float* signs, void* stream);
/// The same in place on FP16 rows: FP32 arithmetic, rounded once on the store.
void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, const float* signs, void* stream);

/// Grouped experts in the native format: group g's blob at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s activation in `L.gu_act` format and write row ent_dst[e]
/// of `out` (n_embd floats).  The hidden activation between GU and DOWN is quantized in `L.d_act`.  Counts are
/// read on the device.  The input and scratch pointers are byte-addressed because Q8_K and Q8_0 have different
/// block sizes from q8_1. `x_stride` is the byte distance between token rows: q8_1 rows are read unpadded (n_embd / 32
/// blocks, another stride refused), Q8_K rows `x_stride` apart.
void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, int64_t x_stride, void* scratch, float* out,
                           void* stream);
/// Entries [grp_start[0], grp_start[*n_groups]): entry e's row ent_dst[e] of `rows` (n_embd floats each,
/// n_embd % 4 == 0) to the same row of `*out`, at most `max_rows` rows, in 16-byte stores: rows bound for mapped host
/// memory cross PCIe in full transactions (the grouped kernels' one-float stores there cost ~0.2 ms a layer).  Then,
/// unless `*flag` is null, `**flag = *ring` once every row is visible to the host.  Counts and pointers are read on
/// the device; `counter` (device, zero) is left zero.
void native_expert_rows_out(const float* rows, const int32_t* n_groups, const int32_t* grp_start,
                            const int32_t* ent_dst, int64_t n_embd, int64_t max_rows, float* const* out,
                            uint32_t* const* flag, const int32_t* ring, unsigned* counter, void* stream);

// NemoChonk fused grouped MoE (up + clamped_relu2 -> Q8_1, then down -> out) in 2 kernel launches.
inline constexpr int kNemoMaxGrouped = 40;
struct NemoExpertBatch {
    const uint8_t* up[kNemoMaxGrouped];
    const uint8_t* dn[kNemoMaxGrouped];
    int32_t tok[kNemoMaxGrouped];
    int32_t dst[kNemoMaxGrouped];
    int32_t count = 0;
};
// Position-major Q8_1 for groups of eight prompt rows. Scratch is
// rows * (width / 32) * 36 bytes, aligned to 16. Rows must be a multiple of 8.
void nemo_pack_prompt(const float* x, void* packed, int width, int rows, void* stream);
void nemo_dense_prompt(int type, const void* w, const void* packed, float* y, int width, int outputs,
                       int rows, void* stream);

// Interleaved 2-column Q8_1 packing (optionally writing plain Q8_1 and/or applying clamped_relu2)
// and bit-exact 2-column dense IQ3_XXS / IQ2_S / IQ3_S GEMV for decode verify.
void nemo_pack_pair(const float* x, void* packed, int width, void* plain_q8_1, bool relu2, void* stream);
void nemo_pair_dense(int type, const void* w, const void* packed, float* y, int width, int outputs, void* stream,
                     bool soa = false);

// Deduplicated 2-token grouped IQ3_XXS MoE batch: each entry holds 1 or 2 tokens sharing one expert.
inline constexpr int kNemoMaxDedup = 20;
struct NemoDedupBatch {
    const uint8_t* up[kNemoMaxDedup];
    const uint8_t* dn[kNemoMaxDedup];
    int32_t tok0[kNemoMaxDedup];
    int32_t tok1[kNemoMaxDedup];   // -1 if only 1 token uses this expert
    int32_t dst0[kNemoMaxDedup];
    int32_t dst1[kNemoMaxDedup];
    int32_t hq0[kNemoMaxDedup];
    int32_t hq1[kNemoMaxDedup];
    int32_t count = 0;
};
void nemo_grouped_iq3_xxs_dedup(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoDedupBatch& batch,
                                const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa = false);
void nemo_grouped_mxfp4_dedup(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoDedupBatch& batch,
                              const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa = true);
// Peer-GPU (sm_120a) native FP4 Tensor Core variants (LAMINA_NEMO_PEER_FP4=1).
// Safe on any device/build: nemo_mxfp4_fp4_available() probes the current CUDA device and the entry points
// fall back to the existing SOA DP4A kernels when unavailable.
bool nemo_mxfp4_fp4_available() noexcept;
void nemo_grouped_mxfp4_fp4(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoExpertBatch& batch,
                            const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa = true);
void nemo_grouped_mxfp4_dedup_fp4(size_t up_row, size_t down_row, int n_lat, int n_ff, const NemoDedupBatch& batch,
                                  const void* x_q8_1, void* h_q8_1, float* out, void* stream, bool soa = true);

// Each run of cols consecutive slots shares weights. Up maps 768 -> 4096
// from batch.tok, down maps 4096 -> 768 to batch.dst. cols = 1, 2, 4 or 8.
void nemo_prompt_iq3_xxs(const NemoExpertBatch& batch, int cols, bool up, const void* xq, float* y, void* stream,
                         bool soa = false);
void nemo_prompt_mxfp4(const NemoExpertBatch& batch, int cols, bool up, const void* xq, float* y, void* stream,
                       bool soa = true);
// Prompt-only tiles for IQ3_XXS experts staged from the CPU. A tile
// addresses up to eight consecutive Q8_K rows and one resident matrix.
struct NemoColdTile {
    const uint8_t* weights;
    int first, count;
};
void nemo_cold_iq3_xxs(const NemoColdTile* tiles, int ntiles, const void* q8k,
                       bool up, float* output, void* stream);

bool nemo_grouped_supported(int up_type, int down_type) noexcept;
void nemo_grouped_moe(int up_type, int down_type, size_t up_row, size_t down_row, int n_lat, int n_ff,
                      const NemoExpertBatch& batch, const void* x_q8_1, void* h_q8_1, float* out, void* stream,
                      bool soa = false);
void nemo_clamped_relu2_q8_1(const float* x, int64_t n, void* y_q8_1, void* stream);

}   // namespace lamina::kernels
