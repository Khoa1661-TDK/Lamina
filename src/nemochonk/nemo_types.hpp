// src/nemochonk/nemo_types.hpp - geometry, device weights, workspace, and kernel declarations for NemoChonk Nano.
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::nemochonk {

inline constexpr int kWidth = 3072;
inline constexpr int kVocab = 262144;
inline constexpr int kExperts = 512;
inline constexpr int kTopK = 10;
inline constexpr int kExpertLatent = 768;
inline constexpr int kExpertHidden = 4096;
inline constexpr int kPromptChunk = 1024;   // whole layers process a prompt chunk before advancing
inline constexpr int kMaxVerify = 4;      // up to 3 MTP drafts + 1 target row
inline constexpr int kNBlocks = 40;
inline constexpr int kMoeLayers = 28;
inline constexpr int kKvLayers = 8;
inline constexpr int kGdpLayers = 32;
inline constexpr int kFp8RowBytes = 660;

// Quantized or float matrix residing on GPU 0 (GGUF raw layout).
struct QMat {
    const void* data = nullptr;
    int type = -1;   // GgmlType
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
    bool soa = false;
};

struct Read {
    const float* w = nullptr;      // [3] post-sigmoid read weights (from GGUF hc_*_read.weight)
    const float* norm = nullptr;   // [3072] RMS norm weight
};

struct Write {
    const float* w = nullptr;     // [3] 2*sigmoid write weights (from GGUF hc_*_write.weight)
    const float* mix = nullptr;   // [9] 3x3 stream mixing matrix (from GGUF hc_*_mix.weight)
};

struct DeltaWeights {
    QMat gate, beta, decay;
    const float* conv_q = nullptr;   // [3072 * 4]
    const float* conv_k = nullptr;   // [9216 * 4] (update-major: 3 x 24 x 128)
    const float* conv_v = nullptr;   // [4608 * 4] (update-major: 3 x 24 x 64)
    const float* ssm_a = nullptr;    // [24] already -exp(A_log)
    const float* dt_bias = nullptr;  // [24]
    const float* o_norm = nullptr;   // [1536]
};

struct IndexerWeights {
    QMat q, k, weights;
    const float* q_norm = nullptr;
    const float* q_bias = nullptr;
    const float* k_norm = nullptr;
    const float* k_bias = nullptr;
};

struct Block {
    bool is_gdp = false;
    bool has_ffn = false;
    bool is_moe = false;
    int moe_idx = -1;
    int gdp_idx = -1;
    int kv_idx = -1;

    Read mixer;
    Write mixer_write;
    QMat q, k, v, o;
    DeltaWeights delta;
    IndexerWeights index;

    Read ffn;
    Write ffn_write;
    QMat w1, w2;   // dense FFN (12288) or shared expert (4096)

    Read shortcut;
    QMat router, down, up;
    const float* bias = nullptr;         // [512] F32
    const float* latent_norm = nullptr;  // [768] F32
};

struct MtpWeights {
    bool present = false;
    QMat eh_proj;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* shared_head_norm = nullptr;
    Block block;
    int up_type = -1;
    int down_type = -1;
    int up_act_cpu = -1;
    int down_act_cpu = -1;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    size_t expert_bytes = 0;
    const uint8_t* experts_dev = nullptr;    // optional GPU copy (nullptr when offloaded to CPU RAM)
    const uint8_t* experts_host = nullptr;   // all 512 MTP experts contiguous in CPU RAM
};

struct HParams {
    int n_blocks = kNBlocks;
    int n_vocab = kVocab;
    int n_embd = kWidth;
    int n_expert = kExperts;
    int n_expert_used = kTopK;
    int moe_latent = kExpertLatent;
    int context_length = 1 << 20;
    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;
    float expert_weights_scale = 3.16f;
    bool expert_weights_norm = true;
    bool router_bias_on_logits = false;
    float ssm_decay_min = 0.0f;   // < 0 means clamp decay log-rate from below
    int32_t eos_id = 2;
    int32_t bos_id = 1;
};

struct DeltaState {
    float q[3][3072];
    float k[3][9216];
    float v[3][4608];
    float s[24][64][128];
};

struct Recurrent {
    DeltaState layers[kGdpLayers];
};

struct Verification {
    Recurrent* snapshots = nullptr;
    int layer = 0;
};

struct DeltaWork {
    float q[3072 * kPromptChunk];
    float k[9216 * kPromptChunk];
    float v[4608 * kPromptChunk];
    float gate[1536 * kPromptChunk];
    float beta[72 * kPromptChunk];
    float decay[24 * kPromptChunk];
    float y[1536 * kPromptChunk];
};

struct AttentionWork {
    float q[4096 * kPromptChunk];
    float k[256 * kPromptChunk];
    float v[256 * kPromptChunk];
    float y[4096 * kPromptChunk];
    float iq[512 * kPromptChunk];
    float ik[128 * kPromptChunk];
    float iw[4 * kPromptChunk];
    float tmp[3072 * kPromptChunk];
};

struct Work {
    int pos[kPromptChunk];
    int tokens[kPromptChunk];
    int ids[kTopK * kPromptChunk];
    float routing[kTopK * kPromptChunk];
    alignas(16) float scores[kExperts * kPromptChunk];
    float streams[kPromptChunk][3 * kWidth];
    float x[kWidth * kPromptChunk];
    float update[kWidth * kPromptChunk];
    float skip[kWidth * kPromptChunk];
    float routed[kWidth * kPromptChunk];
    float latent[kExpertLatent * kPromptChunk];
    float mixture[kExpertLatent * kPromptChunk];
    float normed[kExpertLatent * kPromptChunk];
    // Shared by full expert tiles and packed dense projections.
    alignas(16) float mid[(12288 / 32) * 9 * kPromptChunk];  // largest packed Q8_1 input
    float partial[kTopK * kExpertLatent * kPromptChunk];
    // Q8_1 quantization scratch: max width 12288, up to 8 cols -> (12288/32)*36*8 = 110592 B
    alignas(16) uint8_t q8_1[12288 / 32 * 36 * 8];
    union {
        // A block finishes the mixer before starting the FFN. MTP keeps
        // its residual separately so its hidden rows can share this storage.
        float hidden[12288 * kPromptChunk];
        DeltaWork delta;
        AttentionWork mqa;
    };
};

// --- CUDA kernel wrappers (nemo_kernels.cu) ---
void embed_copy_to_streams(const float* emb_rows, Work* w, int n, cudaStream_t stream);
void read_wide(const float* streams, Read read, float* x, int n, float eps, cudaStream_t stream);
void read_wide_pair(const float* streams, Read first, Read second, float* x, float* y, int n, float eps,
                    cudaStream_t stream);
void write_wide(float* streams, Write write, const float* y, const float* extra, int n, cudaStream_t stream);
void add_wide_routed(float* streams, const float* w, const float* routed, int n, cudaStream_t stream);
void write_read_wide(float* streams, Write write, const float* y, const float* extra,
                     Read read, float* x, int n, float eps, cudaStream_t stream);
void write_read_wide_pair(float* streams, Write write, const float* y, const float* extra,
                          Read first, Read second, float* x, float* z, int n, float eps, cudaStream_t stream);
void delta_product(const DeltaWeights& d, Work* work, DeltaState* state, int n,
                   float decay_min, float rms_eps, cudaStream_t stream, Verification save);
void route_topk(const float* logits, const float* bias, int* ids, float* weights, int n,
                float scale, bool norm, bool bias_on_logits, cudaStream_t stream);
void clamped_relu2(float* x, int n, cudaStream_t stream);
void prompt_relu2_q8(const float* x, uint8_t* out, int rows, cudaStream_t stream);
void prompt_relu2_tiles(const float* x, uint8_t* out, int rows, cudaStream_t stream);
// A zero entry selects the original local row. Other entries select a
// one-based row in the combined peer and CPU result buffer.
struct DecodeRows {
    int remote[kMaxVerify * kTopK]{};
};
void mix_decode(const float* weights, const float* local, const float* remote, DecodeRows rows,
                float* out, int n, cudaStream_t stream);
void mix_partials(const float* weights, const float* partial, float* out, int n, cudaStream_t stream);
void rms_norm_rows(const float* x, const float* w, int n, int cols, float eps, float* out, cudaStream_t stream);
void layernorm_affine_rows(const float* x, const float* w, const float* b, int n, int cols, float eps, float* out, cudaStream_t stream);
void add_inplace(float* dst, const float* src, int n, cudaStream_t stream);
void mtp_pair_norm(const float* emb_rows, const float* h_rows, const float* norm_e, const float* norm_h,
                   float* out_2w, int n, float eps, cudaStream_t stream);
void f32_gemv_rows(const float* x, const float* w, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream);
void bf16_gemv_rows(const float* x, const uint16_t* w, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream);
void f16_gemv_rows(const float* x, const uint16_t* w, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream);
void gather_rows_f32(const float* src, const int* idx, float* dst, int cols, int count, cudaStream_t stream);
void scatter_rows_f32(const float* src, const int* idx, float* dst, int cols, int count, cudaStream_t stream);
void f32_to_f16_rows(const float* src, uint16_t* dst, int n_elems, cudaStream_t stream);
void add_f16_to_f32_inplace(float* dst, const uint16_t* src, int n_elems, cudaStream_t stream);
void scatter_rows_f16(const uint16_t* src, const int* idx, float* dst, int cols, int count, cudaStream_t stream);
void accum_weighted_rows_f32(const float* src, const int* global_slots, const float* routing,
                             float* mixture, int cols, int count, cudaStream_t stream);
void embed_f32_rows(const float* table, const int* tokens, float* out, int n, cudaStream_t stream);
void embed_bf16_rows(const uint16_t* table, const int* tokens, float* out, int n, cudaStream_t stream);
void embed_f16_rows(const uint16_t* table, const int* tokens, float* out, int n, cudaStream_t stream);
void q80_grouped_beta_decay_tc(const void* w0, const void* w1, const void* x_packed,
                               float* y0, float* y1, int n_in, int m0, int m1, int n,
                               cudaStream_t stream);

// --- Attention wrappers (nemo_attn.cu) ---
size_t attention_scratch_bytes(int capacity);
void attention_store(const int* pos, const float* k, const float* v, const float* ik,
                     uint16_t* cache, int n, cudaStream_t stream, bool fp8 = false);
void attention(const int* pos, int capacity, int bucket, const float* q, const float* k, const float* v,
               const float* iq, const float* ik, const float* iw, uint16_t* cache, void* scratch, float* out,
               cudaStream_t stream, int n = 1, bool fp8 = false, Work* workspace = nullptr);

}   // namespace lamina::nemochonk
