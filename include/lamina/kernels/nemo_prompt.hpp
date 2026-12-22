#pragma once

#include <cstdint>
#include <cstddef>

namespace lamina::kernels {

// Full eight-token tiles only. One pair of weight pointers per expert
// tile keeps the whole launch descriptor within the kernel argument limit.
inline constexpr int kNemoPromptRows = 256;
struct NemoPromptBatch {
    const uint8_t* up[kNemoPromptRows / 8];
    const uint8_t* dn[kNemoPromptRows / 8];
    int32_t tok[kNemoPromptRows];
    int32_t dst[kNemoPromptRows];
    int count;
};
static_assert(sizeof(NemoPromptBatch) + 32 < 4096);

// IQ2_S, IQ3_XXS and IQ3_S on integer tensor cores. Rows must be a multiple
// of 32, outputs a multiple of 16. Each scratch uses 36 bytes per
// 32 values. Weight rows are sliced to fit wbuf without splitting K.
void nemo_mma_prompt(int type, const void* weights, const float* x, float* y, int width, int outputs,
                     int rows, void* wbuf, size_t wbytes, void* xbuf, size_t xbytes, void* stream);

// Eight-token Q8_0 projections with the native four-warp sum order.
void nemo_q80_prompt(const void* weights, const void* packed, float* y, int width, int outputs, int rows,
                     void* stream);

// Pack already quantized latent rows in tile order. Both projections
// consume 8 interleaved Q8_1 rows per tile, with FP32 copies of the scales.
void nemo_gather_latent(const NemoPromptBatch& batch, const void* xq, void* packed, void* stream);
void nemo_prompt_tiles(const NemoPromptBatch& batch, bool up, const void* packed, float* y, void* stream);

// On-the-fly INT8 Tensor Core prompt path (IQ3_XXS, IQ2_S, IQ3_S, Q8_0).
// Scratch holds [nb * rows * 8] uint32_t qs followed by [nb * rows] float scales
// (exact 36 bytes per 32 values, fitting in Work::mid with zero weight scratch).
void nemo_tc_pack_act(const float* x, void* packed, int width, int rows, bool relu2, void* stream);
void nemo_tc_pack_act_slice(const float* x, void* packed, int width, int rows, int dst_off, int total_rows,
                            bool relu2, void* stream);
void nemo_tc_dense(int type, const void* weights, const void* packed, float* y, int width, int outputs,
                   int rows, void* stream, bool soa = false);

// Load-time zero-extra-VRAM SOA repacking into Iq3Tile32 (IQ3_XXS), Iq2sTile32 (IQ2_S),
// Iq3sTile32 (IQ3_S), or Q80Tile32 (Q8_0). If n_out_orig < n_out_pad (multiple of 32),
// padded rows [n_out_orig, n_out_pad) are zero-filled.
void nemo_repack_iq_soa(int type, const void* src, void* dst, int n_in, int n_out_pad, void* stream,
                        int n_out_orig = -1);
// In-place repack of N contiguous IQ3_XXS or MXFP4 expert blobs (up [4096,768] at offset 0, down [768,4096] at down_off).
void nemo_repack_iq3_experts_inplace(uint8_t* base, int n_experts, size_t down_off, size_t blob_bytes, void* stream);
void nemo_repack_mxfp4_experts_inplace(uint8_t* base, int n_experts, size_t down_off, size_t blob_bytes, void* stream);
// Coalesced SOA GEMV fallback for n != 2 decode rows (IQ3_XXS / IQ2_S / IQ3_S / Q8_0).
void nemo_iq_mmvq_soa(int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out,
                      int ncols, void* stream);
// Single-CTA greedy argmax with top-2 logit margin (max1 - max2) for adaptive MTP draft gating.
void nemo_argmax_margin(const float* logits, int n_vocab, int32_t* out_idx, float* out_margin, void* stream);

// Grouped INT8 Tensor Core MoE for IQ3_XXS experts (128x32 CTA tiles).
// UP reads packed latent indexed by tok_ids[row], applies fused clamped_relu2, and writes
// packed hidden [128 * total_rows * 8] uint32 + [128 * total_rows] float.
// DOWN reads packed hidden and scatters 768-float rows directly to dst[dst_ids[row] * 768].
struct NemoTcMoETile {
    const uint8_t* w;
    int32_t row_off;
    int32_t count;
};
void nemo_tc_moe_up_iq3_xxs(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                            const void* lat_packed, int n_tok, void* hid_packed, int total_rows,
                            void* stream, bool soa = false);
void nemo_tc_moe_down_iq3_xxs(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                              const void* hid_packed, int total_rows, float* dst, void* stream,
                              bool soa = false);
void nemo_tc_moe_up_mxfp4(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                          const void* lat_packed, int n_tok, void* hid_packed, int total_rows,
                          void* stream, bool soa = true);
void nemo_tc_moe_down_mxfp4(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                            const void* hid_packed, int total_rows, float* dst, void* stream,
                            bool soa = true);

// Native Blackwell sm_120a MXFP4 FP4x2 (2-term residual E2M1 + UE8M0) prefill kernels.
// Layout for fp4_packed: [2 * nb * n_rows] uint4 qs followed by [2 * nb * n_rows] uint8_t e (34 B/block).
bool nemo_mxf4_fp4x2_available() noexcept;
void nemo_q8_1_soa_to_fp4x2(const void* q8_packed, int n_tok, int nb, void* fp4_packed, void* stream);
void nemo_tc_moe_up_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* tok_ids,
                                const void* lat_fp4, int n_tok, void* hid_fp4, int total_rows,
                                void* stream);
void nemo_tc_moe_down_mxfp4_fp4x2(const NemoTcMoETile* tiles, int ntiles, const int32_t* dst_ids,
                                  const void* hid_fp4, int total_rows, float* dst, void* stream);

}   // namespace lamina::kernels
