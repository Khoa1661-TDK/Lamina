// Standalone CUDA regression test for opt-in long-context nemochonk attention paths:
//   1) index_kernel<2/3> (grid.y=1) vs index_kernel<1> bitwise parity on valid scores
//   2) filtered_select<256> vs select_kernel exact top-2048 IDs including ties
//      at lengths 262145 and 524288 for 1-4 rows (scratch for 1 row, Work::partial for 2-4)
//   3) filtered_select_prefill vs select_kernel exact top-2048 IDs using production
//      attention_scratch_bytes(stride) and Work::mid pools:
//      n=12 stride=524288 (mixed + all-equal overflow fallback, multi-group),
//      n=48 stride=131072 (mixed), and n=48 stride=32769 (partial + nonoverflow)
//   4) shared_index<12> (block 96) vs index_kernel<1> bitwise parity on ordered valid
//      index keys for BF and Fp8Row
//
// Build & run (sm_86, matching production --use_fast_math):
//   nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math -Isrc/nemochonk \
//       tests/kernels/nemo_long_attn_parity.cu -o /tmp/nemo_long_attn_parity \
//       && /tmp/nemo_long_attn_parity

#include "nemo_attn.cu"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace nc = lamina::nemochonk;

#define CUDA_CHECK(expr)                                                                            \
    do {                                                                                            \
        cudaError_t err__ = (expr);                                                                 \
        if (err__ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                                \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

constexpr uint32_t kSentinel = 0xA5A5A5A5u;
constexpr int kGuardElems = 64;

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float u64_to_signed_float(uint64_t h, float scale) {
    const double u = double(h >> 11) * (1.0 / 9007199254740992.0);
    return float((u * 2.0 - 1.0) * double(scale));
}

__global__ void fill_u32_kernel(uint32_t* buf, size_t n, uint32_t val) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

__global__ void fill_fp8_cache_kernel(nc::Fp8Row* cache, int count, uint64_t seed) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    nc::Fp8Row r;
    const uint64_t base = seed ^ (uint64_t(j) * 0x9e3779b97f4a7c15ULL);
    static constexpr float kScales[8] = {0.0625f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 0.125f, 1.5f};
    r.index_scale = (j % 97 == 0) ? 0.0f : kScales[splitmix64(base + 12345ULL) & 7ULL];
    for (int i = 0; i < nc::index_dim / 4; ++i) {
        r.ik[i] = __nv_fp8x4_e4m3(make_float4(
            u64_to_signed_float(splitmix64(base + i * 4 + 0), 12.0f),
            u64_to_signed_float(splitmix64(base + i * 4 + 1), 12.0f),
            u64_to_signed_float(splitmix64(base + i * 4 + 2), 12.0f),
            u64_to_signed_float(splitmix64(base + i * 4 + 3), 12.0f)));
    }
    for (int i = 0; i < 4; ++i) r.scales[i] = 1.0f;
    for (int i = 0; i < nc::dim / 4; ++i) r.k[i] = __nv_fp8x4_e4m3(make_float4(0.f, 0.f, 0.f, 0.f));
    for (int i = 0; i < nc::dim; ++i) r.v[i] = __nv_fp8_e4m3(0.f);
    cache[j] = r;
}

__global__ void fill_bf_cache_kernel(nc::BF* cache, int count, uint64_t seed) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    nc::BF* dst = cache + size_t(j) * nc::row + 2 * nc::dim;
    const uint64_t base = seed ^ (uint64_t(j) * 0x517cc1b727220a95ULL);
    const float mag = (j % 97 == 0) ? 0.0f : (0.5f + float(splitmix64(base + 77ULL) & 15ULL) * 0.5f);
    for (int i = 0; i < nc::index_dim; ++i)
        dst[i] = __float2bfloat16_rn(u64_to_signed_float(splitmix64(base + i), mag));
}

__global__ void fill_queries_kernel(float* iq, float* iw, int rows, uint64_t seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * nc::index_heads * nc::index_dim)
        iq[idx] = u64_to_signed_float(splitmix64(seed + idx), 3.0f);
    if (idx < rows * nc::index_heads)
        iw[idx] = (idx == 5 && rows >= 2) ? 0.0f : u64_to_signed_float(splitmix64(seed + 0xABCDEFULL + idx), 2.5f);
}

// Fill synthetic score keys for selection parity:
//   mode 0: uniform random uint32 keys
//   mode 1: heavy ties spanning top-11-bit cutoff & tile boundaries
//   mode 2: all equal keys (pure tie-breaking order test)
//   mode 3: mixed per-row (random, heavy ties, strictly decreasing, all equal)
__global__ void fill_select_keys_kernel(uint32_t* keys, int rows, int stride, int mode, uint64_t seed) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * size_t(stride);
    if (tid >= total) return;
    const int r = int(tid / size_t(stride));
    const int j = int(tid % size_t(stride));
    const int eff = (mode == 3) ? (r & 3) : mode;
    uint32_t val = 0;
    if (eff == 0) {
        val = uint32_t(splitmix64(seed + tid) >> 32);
    } else if (eff == 1) {
        // Place ~4000 keys in the same top-11-bit bin, with many exact ties on the cut.
        if (j % 64 == 17) {
            const uint32_t low = (j % 256 == 17) ? 0x00001234u : uint32_t(splitmix64(seed + tid) & 0x0000ffffu);
            val = 0xC0000000u | low;
        } else {
            val = 0x40000000u | uint32_t(splitmix64(seed + tid) & 0x3fffffffu);
        }
    } else if (eff == 2) {
        val = 0x80000000u;
    } else {
        val = uint32_t(0xD0000000u - uint32_t(j));
    }
    keys[tid] = val;
}

struct ScoreStats {
    unsigned long long valid_checked;
    unsigned long long valid_mismatch;
    unsigned long long guard_past_last_written;
    unsigned long long guard_margin_written;
    unsigned long long first_row, first_j;
    uint32_t first_ref, first_got;
};

__global__ void verify_scores_kernel(const uint32_t* ref_alloc, const uint32_t* got_alloc,
                                     const int* positions, int bucket, int count,
                                     size_t total_alloc, ScoreStats* stats) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_alloc) return;
    const uint32_t ref = ref_alloc[tid], got = got_alloc[tid];
    const size_t payload_end = size_t(kGuardElems) + size_t(count) * size_t(bucket);
    if (tid < size_t(kGuardElems) || tid >= payload_end) {
        if (got != kSentinel || ref != kSentinel) atomicAdd(&stats->guard_margin_written, 1ULL);
        return;
    }
    const size_t off = tid - size_t(kGuardElems);
    const int r = int(off / size_t(bucket));
    const int j = int(off % size_t(bucket));
    if (j <= positions[r]) {
        atomicAdd(&stats->valid_checked, 1ULL);
        if (got != ref && atomicAdd(&stats->valid_mismatch, 1ULL) == 0) {
            stats->first_row = r;
            stats->first_j = j;
            stats->first_ref = ref;
            stats->first_got = got;
        }
    } else if (j > positions[count - 1]) {
        if (got != kSentinel || ref != kSentinel) atomicAdd(&stats->guard_past_last_written, 1ULL);
    }
}

struct IdStats {
    unsigned long long mismatch;
    unsigned long long first_row, first_i;
    int first_ref, first_got;
};

__global__ void verify_ids_kernel(const int* ref, const int* got, int total, IdStats* stats) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (ref[idx] != got[idx] && atomicAdd(&stats->mismatch, 1ULL) == 0) {
        stats->first_row = idx / nc::top;
        stats->first_i = idx % nc::top;
        stats->first_ref = ref[idx];
        stats->first_got = got[idx];
    }
}

template <class T>
void check_index(const char* name, const T* d_cache, const float* d_iq, const float* d_iw,
                 int bucket, const std::vector<int>& h_pos, int* d_pos,
                 uint32_t* d_ref_alloc, uint32_t* d_got_alloc, ScoreStats* d_stats,
                 int& failures) {
    const int count = int(h_pos.size());
    const size_t total_alloc = size_t(count) * size_t(bucket) + 2 * size_t(kGuardElems);
    uint32_t* d_ref = d_ref_alloc + kGuardElems;
    uint32_t* d_got = d_got_alloc + kGuardElems;

    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    fill_u32_kernel<<<(total_alloc + 255) / 256, 256>>>(d_ref_alloc, total_alloc, kSentinel);
    fill_u32_kernel<<<(total_alloc + 255) / 256, 256>>>(d_got_alloc, total_alloc, kSentinel);
    CUDA_CHECK(cudaMemset(d_stats, 0, sizeof(ScoreStats)));

    const int blocks_x = (bucket + 7) / 8;
    nc::index_kernel<1><<<dim3(blocks_x, count), 256>>>(d_pos, bucket, d_iq, d_iw, d_cache, d_ref);
    if (count == 2)
        nc::index_kernel<2><<<dim3(blocks_x, 1), 256>>>(d_pos, bucket, d_iq, d_iw, d_cache, d_got);
    else if (count == 3)
        nc::index_kernel<3><<<dim3(blocks_x, 1), 256>>>(d_pos, bucket, d_iq, d_iw, d_cache, d_got);
    else if (count == 12)
        nc::shared_index<12><<<dim3((bucket + 31) / 32, 1), 96>>>(d_pos, bucket, d_iq, d_iw, d_cache, d_got);
    else {
        ++failures;
        std::printf("FAIL index %-6s bucket=%d unsupported count=%d\n", name, bucket, count);
        return;
    }
    CUDA_CHECK(cudaGetLastError());

    verify_scores_kernel<<<(total_alloc + 255) / 256, 256>>>(
        d_ref_alloc, d_got_alloc, d_pos, bucket, count, total_alloc, d_stats);
    CUDA_CHECK(cudaGetLastError());

    ScoreStats st{};
    CUDA_CHECK(cudaMemcpy(&st, d_stats, sizeof(ScoreStats), cudaMemcpyDeviceToHost));
    const bool ok = (st.valid_mismatch == 0 && st.guard_past_last_written == 0 && st.guard_margin_written == 0);
    if (!ok) {
        ++failures;
        std::printf("FAIL index %-6s bucket=%d count=%d mismatch=%llu guard_past=%llu guard_margin=%llu "
                    "first=(r=%llu,j=%llu,ref=0x%08x,got=0x%08x)\n",
                    name, bucket, count, st.valid_mismatch, st.guard_past_last_written,
                    st.guard_margin_written, st.first_row, st.first_j, st.first_ref, st.first_got);
    } else {
        std::printf("PASS index %-6s bucket=%d count=%d checked=%llu\n", name, bucket, count, st.valid_checked);
    }
}

void check_select(int stride, const std::vector<int>& h_pos, int mode, uint64_t seed,
                  int* d_pos, uint32_t* d_keys, int* d_ref_ids, int* d_got_ids,
                  void* d_scratch_1row, void* d_work_partial, IdStats* d_id_stats,
                  int& failures) {
    const int rows = int(h_pos.size());
    const size_t total_keys = size_t(rows) * size_t(stride);
    const size_t total_ids = size_t(rows) * size_t(nc::top);

    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    fill_select_keys_kernel<<<(total_keys + 255) / 256, 256>>>(d_keys, rows, stride, mode, seed);
    fill_u32_kernel<<<(total_ids + 255) / 256, 256>>>(reinterpret_cast<uint32_t*>(d_ref_ids), total_ids, kSentinel);
    fill_u32_kernel<<<(total_ids + 255) / 256, 256>>>(reinterpret_cast<uint32_t*>(d_got_ids), total_ids, kSentinel);
    CUDA_CHECK(cudaMemset(d_id_stats, 0, sizeof(IdStats)));

    // Use scratch buffer for 1 row and Work::partial-sized buffer for 2-4 rows, matching attend().
    void* buf = (rows == 1) ? d_scratch_1row : d_work_partial;
    nc::select_kernel<<<rows, nc::select_threads>>>(d_pos, d_keys, stride, d_ref_ids);
    nc::filtered_select<nc::filter_tiles_512>(d_pos, d_keys, stride, rows, d_got_ids, buf, 0);
    CUDA_CHECK(cudaGetLastError());

    verify_ids_kernel<<<(total_ids + 255) / 256, 256>>>(d_ref_ids, d_got_ids, int(total_ids), d_id_stats);
    CUDA_CHECK(cudaGetLastError());

    IdStats st{};
    CUDA_CHECK(cudaMemcpy(&st, d_id_stats, sizeof(IdStats), cudaMemcpyDeviceToHost));
    if (st.mismatch != 0) {
        ++failures;
        std::printf("FAIL select stride=%d rows=%d mode=%d mismatch=%llu first=(r=%llu,i=%llu,ref=%d,got=%d)\n",
                    stride, rows, mode, st.mismatch, st.first_row, st.first_i, st.first_ref, st.first_got);
    } else {
        std::printf("PASS select stride=%d rows=%d mode=%d\n", stride, rows, mode);
    }
}

void check_prefill_select(int stride, const std::vector<int>& h_pos, int mode, uint64_t seed,
                          int* d_pos, uint32_t* d_keys, int* d_ref_ids, int* d_got_ids,
                          void* d_filter_pool, void* d_mid_pool, IdStats* d_id_stats,
                          int& failures) {
    const int rows = int(h_pos.size());
    const size_t total_keys = size_t(rows) * size_t(stride);
    const size_t total_ids = size_t(rows) * size_t(nc::top);

    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    fill_select_keys_kernel<<<(total_keys + 255) / 256, 256>>>(d_keys, rows, stride, mode, seed);
    fill_u32_kernel<<<(total_ids + 255) / 256, 256>>>(reinterpret_cast<uint32_t*>(d_ref_ids), total_ids, kSentinel);
    fill_u32_kernel<<<(total_ids + 255) / 256, 256>>>(reinterpret_cast<uint32_t*>(d_got_ids), total_ids, kSentinel);
    CUDA_CHECK(cudaMemset(d_id_stats, 0, sizeof(IdStats)));

    nc::select_kernel<<<rows, nc::select_threads>>>(d_pos, d_keys, stride, d_ref_ids);
    nc::filtered_select_prefill(d_pos, d_keys, stride, rows, d_got_ids,
                                d_filter_pool, nc::attention_scratch_bytes(stride),
                                d_mid_pool, sizeof(nc::Work::mid),
                                nc::prefill_filter_cap, 0);
    CUDA_CHECK(cudaGetLastError());

    verify_ids_kernel<<<(total_ids + 255) / 256, 256>>>(d_ref_ids, d_got_ids, int(total_ids), d_id_stats);
    CUDA_CHECK(cudaGetLastError());

    IdStats st{};
    CUDA_CHECK(cudaMemcpy(&st, d_id_stats, sizeof(IdStats), cudaMemcpyDeviceToHost));
    if (st.mismatch != 0) {
        ++failures;
        std::printf("FAIL prefill stride=%d rows=%d mode=%d mismatch=%llu first=(r=%llu,i=%llu,ref=%d,got=%d)\n",
                    stride, rows, mode, st.mismatch, st.first_row, st.first_i, st.first_ref, st.first_got);
    } else {
        std::printf("PASS prefill stride=%d rows=%d mode=%d\n", stride, rows, mode);
    }
}

int main() {
    constexpr int kMaxBucket = 524288;
    constexpr int kMaxRows = 4;

    nc::Fp8Row* d_fp8 = nullptr;
    nc::BF* d_bf = nullptr;
    float* d_iq = nullptr;
    float* d_iw = nullptr;
    float* d_iq_r = nullptr;
    float* d_iw_s = nullptr;
    int* d_pos = nullptr;
    uint32_t* d_ref_scores = nullptr;
    uint32_t* d_got_scores = nullptr;
    ScoreStats* d_score_stats = nullptr;
    int* d_ref_ids = nullptr;
    int* d_got_ids = nullptr;
    IdStats* d_id_stats = nullptr;
    void* d_scratch_1row = nullptr;
    void* d_work_partial = nullptr;

    const size_t max_score_alloc = size_t(kMaxRows) * size_t(kMaxBucket) + 2 * size_t(kGuardElems);
    CUDA_CHECK(cudaMalloc(&d_fp8, size_t(kMaxBucket) * sizeof(nc::Fp8Row)));
    CUDA_CHECK(cudaMalloc(&d_bf, size_t(kMaxBucket) * nc::row * sizeof(nc::BF)));
    CUDA_CHECK(cudaMalloc(&d_iq, size_t(kMaxRows) * nc::index_heads * nc::index_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iw, size_t(kMaxRows) * nc::index_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iq_r, size_t(kMaxRows) * nc::index_heads * nc::index_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iw_s, size_t(kMaxRows) * nc::index_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, size_t(kMaxRows) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ref_scores, max_score_alloc * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_got_scores, max_score_alloc * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_score_stats, sizeof(ScoreStats)));
    CUDA_CHECK(cudaMalloc(&d_ref_ids, size_t(kMaxRows) * nc::top * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_got_ids, size_t(kMaxRows) * nc::top * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_id_stats, sizeof(IdStats)));
    CUDA_CHECK(cudaMalloc(&d_scratch_1row, nc::query_tile * nc::pieces_bytes));
    CUDA_CHECK(cudaMalloc(&d_work_partial, sizeof(nc::Work::partial)));

    fill_fp8_cache_kernel<<<(kMaxBucket + 255) / 256, 256>>>(d_fp8, kMaxBucket, 0x123456789abcdef0ULL);
    fill_bf_cache_kernel<<<(kMaxBucket + 255) / 256, 256>>>(d_bf, kMaxBucket, 0xfedcba9876543210ULL);
    fill_queries_kernel<<<(kMaxRows * nc::index_heads * nc::index_dim + 255) / 256, 256>>>(
        d_iq, d_iw, kMaxRows, 0xdeadbeefcafebabeULL);
    nc::index_query_kernel<<<kMaxRows * nc::index_heads, 32>>>(d_iq, d_iw, d_iq_r, d_iw_s);
    CUDA_CHECK(cudaGetLastError());

    int failures = 0;

    std::printf("=== INDEX SCORE REUSE PARITY (bitwise) ===\n");
    for (int b : {32768, 262145, 524288}) {
        const std::vector<std::vector<int>> cases = {
            {b - 2, b - 1},
            {b - 17, b - 7},
            {b - 3, b - 2, b - 1},
            {b - 25, b - 12, b - 1},
        };
        for (const auto& pos : cases) {
            check_index("Fp8Row", d_fp8, d_iq_r, d_iw_s, b, pos, d_pos, d_ref_scores, d_got_scores, d_score_stats, failures);
            check_index("BF", d_bf, d_iq, d_iw, b, pos, d_pos, d_ref_scores, d_got_scores, d_score_stats, failures);
        }
    }

    std::printf("=== SHARED_INDEX<12> PARITY (bitwise, ordered valid keys BF/FP8) ===\n");
    {
        constexpr int k12Rows = 12;
        const size_t alloc12 = size_t(k12Rows) * size_t(kMaxBucket) + 2 * size_t(kGuardElems);
        float* d_iq12 = nullptr;
        float* d_iw12 = nullptr;
        float* d_iq12_r = nullptr;
        float* d_iw12_s = nullptr;
        int* d_pos12 = nullptr;
        uint32_t* d_ref12 = nullptr;
        uint32_t* d_got12 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_iq12, size_t(k12Rows) * nc::index_heads * nc::index_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iw12, size_t(k12Rows) * nc::index_heads * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iq12_r, size_t(k12Rows) * nc::index_heads * nc::index_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iw12_s, size_t(k12Rows) * nc::index_heads * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pos12, size_t(k12Rows) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ref12, alloc12 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_got12, alloc12 * sizeof(uint32_t)));

        fill_queries_kernel<<<(k12Rows * nc::index_heads * nc::index_dim + 255) / 256, 256>>>(
            d_iq12, d_iw12, k12Rows, 0x0123456789abcdefULL);
        nc::index_query_kernel<<<k12Rows * nc::index_heads, 32>>>(d_iq12, d_iw12, d_iq12_r, d_iw12_s);
        CUDA_CHECK(cudaGetLastError());

        for (int b : {32768, 262145, 524288}) {
            const std::vector<int> pos_tight = {
                b - 12, b - 11, b - 10, b - 9, b - 8, b - 7,
                b - 6,  b - 5,  b - 4,  b - 3, b - 2, b - 1,
            };
            const std::vector<int> pos_spread = {
                b - 513, b - 400, b - 300, b - 257, b - 200, b - 129,
                b - 100, b - 65,  b - 33,  b - 17,  b - 5,   b - 1,
            };
            for (const auto& pos : {pos_tight, pos_spread}) {
                check_index("Fp8Row", d_fp8, d_iq12_r, d_iw12_s, b, pos, d_pos12, d_ref12, d_got12, d_score_stats, failures);
                check_index("BF", d_bf, d_iq12, d_iw12, b, pos, d_pos12, d_ref12, d_got12, d_score_stats, failures);
            }
        }

        CUDA_CHECK(cudaFree(d_iq12));
        CUDA_CHECK(cudaFree(d_iw12));
        CUDA_CHECK(cudaFree(d_iq12_r));
        CUDA_CHECK(cudaFree(d_iw12_s));
        CUDA_CHECK(cudaFree(d_pos12));
        CUDA_CHECK(cudaFree(d_ref12));
        CUDA_CHECK(cudaFree(d_got12));
    }

    std::printf("=== 256-TILE FILTERED SELECTION PARITY (exact IDs incl. ties) ===\n");
    uint32_t* d_keys = d_ref_scores + kGuardElems;
    for (int stride : {262145, 524288}) {
        for (int rows : {1, 2, 3, 4}) {
            std::vector<int> pos_full(rows);
            for (int r = 0; r < rows; ++r) pos_full[r] = stride - rows + r;
            for (int mode : {0, 1, 2, 3}) {
                check_select(stride, pos_full, mode, 0x9e3779b9ULL ^ uint64_t(stride + rows * 17 + mode * 101),
                             d_pos, d_keys, d_ref_ids, d_got_ids, d_scratch_1row, d_work_partial, d_id_stats, failures);
            }
            if (rows >= 2) {
                std::vector<int> pos_stagger(rows);
                for (int r = 0; r < rows; ++r) pos_stagger[r] = (r == 0) ? (nc::top - 1) : (stride - 1 - (rows - 1 - r) * 37);
                check_select(stride, pos_stagger, 1, 0x517cc1b7ULL ^ uint64_t(stride + rows),
                             d_pos, d_keys, d_ref_ids, d_got_ids, d_scratch_1row, d_work_partial, d_id_stats, failures);
            }
        }
    }

    std::printf("=== PREFILL CAPPED FILTERED SELECTION PARITY (exact IDs incl. overflow) ===\n");
    constexpr int kPrefillMaxRows = 48;
    int* d_pf_pos = nullptr;
    int* d_pf_ref_ids = nullptr;
    int* d_pf_got_ids = nullptr;
    void* d_pf_scratch = nullptr;
    void* d_pf_mid = nullptr;
    // Reuse d_work_partial (sizeof(Work::partial) == 30 MB) as prefill keys, matching attend().
    static_assert(size_t(12) * 524288 * sizeof(uint32_t) <= sizeof(nc::Work::partial));
    static_assert(size_t(kPrefillMaxRows) * 131072 * sizeof(uint32_t) <= sizeof(nc::Work::partial));
    CUDA_CHECK(cudaMalloc(&d_pf_pos, size_t(kPrefillMaxRows) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pf_ref_ids, size_t(kPrefillMaxRows) * nc::top * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pf_got_ids, size_t(kPrefillMaxRows) * nc::top * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pf_scratch, nc::attention_scratch_bytes(kMaxBucket)));
    CUDA_CHECK(cudaMalloc(&d_pf_mid, sizeof(nc::Work::mid)));
    auto* d_pf_keys = static_cast<uint32_t*>(d_work_partial);

    {
        std::vector<int> pos12(12);
        for (int r = 0; r < 12; ++r) pos12[r] = 524288 - 1 - r * 17;
        check_prefill_select(524288, pos12, 3, 0x13579bdfULL, d_pf_pos, d_pf_keys,
                             d_pf_ref_ids, d_pf_got_ids, d_pf_scratch, d_pf_mid, d_id_stats, failures);
        check_prefill_select(524288, pos12, 2, 0x2468ace0ULL, d_pf_pos, d_pf_keys,
                             d_pf_ref_ids, d_pf_got_ids, d_pf_scratch, d_pf_mid, d_id_stats, failures);
    }
    {
        std::vector<int> pos48(48);
        for (int r = 0; r < 48; ++r) pos48[r] = 131072 - 1 - r * 29;
        check_prefill_select(131072, pos48, 3, 0xfdb97531ULL, d_pf_pos, d_pf_keys,
                             d_pf_ref_ids, d_pf_got_ids, d_pf_scratch, d_pf_mid, d_id_stats, failures);
    }
    {
        std::vector<int> pos48_partial(48);
        for (int r = 0; r < 48; ++r) pos48_partial[r] = (r % 4 == 0) ? (nc::top - 1) : (32768 - r * 13);
        check_prefill_select(32769, pos48_partial, 0, 0x0fedcba9ULL, d_pf_pos, d_pf_keys,
                             d_pf_ref_ids, d_pf_got_ids, d_pf_scratch, d_pf_mid, d_id_stats, failures);
        check_prefill_select(32769, pos48_partial, 1, 0x89abcdefULL, d_pf_pos, d_pf_keys,
                             d_pf_ref_ids, d_pf_got_ids, d_pf_scratch, d_pf_mid, d_id_stats, failures);
    }

    CUDA_CHECK(cudaFree(d_pf_pos));
    CUDA_CHECK(cudaFree(d_pf_ref_ids));
    CUDA_CHECK(cudaFree(d_pf_got_ids));
    CUDA_CHECK(cudaFree(d_pf_scratch));
    CUDA_CHECK(cudaFree(d_pf_mid));

    CUDA_CHECK(cudaFree(d_fp8));
    CUDA_CHECK(cudaFree(d_bf));
    CUDA_CHECK(cudaFree(d_iq));
    CUDA_CHECK(cudaFree(d_iw));
    CUDA_CHECK(cudaFree(d_iq_r));
    CUDA_CHECK(cudaFree(d_iw_s));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_ref_scores));
    CUDA_CHECK(cudaFree(d_got_scores));
    CUDA_CHECK(cudaFree(d_score_stats));
    CUDA_CHECK(cudaFree(d_ref_ids));
    CUDA_CHECK(cudaFree(d_got_ids));
    CUDA_CHECK(cudaFree(d_id_stats));
    CUDA_CHECK(cudaFree(d_scratch_1row));
    CUDA_CHECK(cudaFree(d_work_partial));

    std::printf("Total failures: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
