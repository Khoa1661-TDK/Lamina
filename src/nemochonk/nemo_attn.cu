// src/nemochonk/nemo_attn.cu - NoPE Sparse MQA + DSA Lightning Indexer for NemoChonk Nano.
// Ported directly from basalt-nemochonk-nano (MIT) with self-contained warp helpers for sm_86;120.
#include "nemo_types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace lamina::nemochonk {
namespace {

using BF = __nv_bfloat16;
constexpr int heads = 16, dim = 256, index_heads = 4, index_dim = 128;
constexpr int row = 2 * dim + index_dim;
constexpr int top = 2048, tile = 64, parts = top / tile;
constexpr int query_tile = 16;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

template <class T>
__device__ __forceinline__ void store_vec(void* dst, T val) {
    *reinterpret_cast<T*>(dst) = val;
}

struct Piece {
    float peak, denominator;
    float numerator[dim];
};
constexpr size_t pieces_bytes = heads * parts * sizeof(Piece);
static_assert(pieces_bytes % 256 == 0);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk attention: ") + cudaGetErrorString(e));
}

__device__ __forceinline__ void store_stage(int i, int pos, const float* k, const float* v, const float* ik, BF* cache) {
    BF* r = cache + size_t(pos) * row;
    r[i] = __float2bfloat16_rn(k[i]);
    r[dim + i] = __float2bfloat16_rn(v[i]);
    if (i < index_dim) r[2 * dim + i] = __float2bfloat16_rn(ik[i]);
}

__global__ void store_kernel(const int* pos, const float* k, const float* v, const float* ik, BF* cache) {
    const int r = blockIdx.x;
    store_stage(threadIdx.x, pos[r], k + r * dim, v + r * dim, ik + r * index_dim, cache);
}

struct Fp8Row {
    __nv_fp8x4_e4m3 k[dim / 4];
    __nv_fp8_e4m3 v[dim];
    float scales[4];
    __nv_fp8x4_e4m3 ik[index_dim / 4];
    float index_scale;
};
static_assert(sizeof(Fp8Row) == kFp8RowBytes && alignof(Fp8Row) == 4);

__device__ __forceinline__ __nv_fp8x4_e4m3 quantize4(const float* x, float& scale) {
    const float4 v = {x[0], x[1], x[2], x[3]};
    const float a = fmaxf(fabsf(v.x), fabsf(v.y)), b = fmaxf(fabsf(v.z), fabsf(v.w));
    const float m = warp_max(fmaxf(a, b));
    scale = __uint_as_float((__float_as_uint(__fdiv_rn(m, 448.f)) + 0x007fffffu) & 0x7f800000u);
    const float inv = scale == 0.f ? 0.f : __frcp_rn(scale);
    return __nv_fp8x4_e4m3(make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv));
}

__device__ __forceinline__ void store_fp8_stage(int lane, int group, const float* k, const float* v,
                                                const float* ik, Fp8Row& dst) {
    const float* input = group < 2 ? k : group < 4 ? v : ik;
    const int first = (group & 1) * 128 + 4 * lane;
    float scale;
    const auto packed = quantize4(input + first, scale);
    if (group < 2) dst.k[first / 4] = packed;
    else if (group < 4) store_vec(dst.v + first, packed.__x);
    else dst.ik[lane] = packed;
    if (lane == 0) {
        if (group < 4) dst.scales[group] = scale;
        else dst.index_scale = scale;
    }
}

__global__ void store_fp8_kernel(const int* pos, const float* k, const float* v, const float* ik, Fp8Row* cache) {
    const int r = blockIdx.x;
    store_fp8_stage(threadIdx.x % 32, threadIdx.x / 32, k + r * dim, v + r * dim, ik + r * index_dim, cache[pos[r]]);
}

__device__ __forceinline__ void index_query_stage(int lane, int head, const float* iq, const float* iw,
                                                  float* query, float* weights) {
    const int i = head * index_dim + 4 * lane;
    float scale;
    const auto packed = quantize4(iq + i, scale);
    store_vec(query + i, static_cast<float4>(packed));
    if (lane == 0) weights[head] = iw[head] * scale;
}

__global__ void index_query_kernel(const float* iq, const float* iw, float* query, float* weights) {
    index_query_stage(threadIdx.x, blockIdx.x, iq, iw, query, weights);
}

#if __CUDA_ARCH__ < 890
// Ampere has no native FP8 conversion. Align the E4M3 fraction with
// binary16, then compensate for the 15 - 7 exponent bias in FP32. This
// also maps subnormals exactly. Reserve both signs of 0x7f for NaN.
__device__ __forceinline__ float unpack_e4m3(unsigned byte) {
    const unsigned mag = byte & 127u;
    const unsigned bits = ((byte & 128u) << 8) | (mag == 127 ? 0x7fff : mag << 7);
    return __half2float(__ushort_as_half(bits)) * 256.f;
}

#endif

__device__ __forceinline__ float4 unpack4(__nv_fp8x4_e4m3 x) {
#if __CUDA_ARCH__ < 890
    const unsigned u = x.__x;
    return make_float4(unpack_e4m3(u), unpack_e4m3(u >> 8), unpack_e4m3(u >> 16), unpack_e4m3(u >> 24));
#else
    return static_cast<float4>(x);
#endif
}

__device__ __forceinline__ float4 index_key(const BF* cache, int j, int lane) {
    const auto* key = reinterpret_cast<const __nv_bfloat162*>(cache + size_t(j) * row + 2 * dim);
    const float2 a = __bfloat1622float2(key[2 * lane]), b = __bfloat1622float2(key[2 * lane + 1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 index_key(const Fp8Row* cache, int j, int lane) {
    const auto v = unpack4(cache[j].ik[lane]);
    const float s = cache[j].index_scale;
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ uint32_t score_key(float f) {
    const uint32_t bits = f == 0.f ? 0u : __float_as_uint(f);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

constexpr int select_threads = 512;
constexpr int per_thread = top / select_threads;
constexpr int warps = select_threads / 32;
using Scan = cub::BlockScan<int, select_threads>;
using Sort = cub::BlockRadixSort<uint32_t, select_threads, per_thread, int>;

struct Selection {
    union {
        struct {
            int hist[2048];
            typename Scan::TempStorage scan;
            int gt[warps], eq[warps];
        } radix;
        typename Sort::TempStorage sort;
    };
    uint32_t prefix;
    int need;
    int ids[top];
};

__device__ __forceinline__ void choose(int tid, const uint32_t* keys, int n, int* out, Selection& s, const int* remap = nullptr) {
    if (n <= top && !remap) return;
    auto& a = s.radix;
    if (tid == 0) { s.prefix = 0; s.need = top; }
    const int lane = tid % 32, warp = tid / 32;
    uint32_t mask = 0;
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int bins = pass == 2 ? 1024 : 2048;
        for (int i = tid; i < bins; i += select_threads) a.hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s.prefix;
        const int need = s.need;
        // Load a coalesced stripe of keys before touching shared counters.
        // Stride is a multiple of four for power-of-two context buckets.
        int j = 0;
        if ((reinterpret_cast<uintptr_t>(keys) & 15) == 0) {
            for (; j + 4 * select_threads <= n; j += 4 * select_threads) {
                const uint4 k = reinterpret_cast<const uint4*>(keys + j)[tid];
                const uint32_t v[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int digit = (v[u] >> shift) & (bins - 1);
                    if ((v[u] & mask) == prefix) atomicAdd(a.hist + digit, 1);
                }
            }
        }
        for (j += tid; j < n; j += select_threads) {
            const uint32_t key = keys[j];
            if ((key & mask) == prefix) atomicAdd(a.hist + ((key >> shift) & (bins - 1)), 1);
        }
        __syncthreads();
        int counts[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bin = bins - 1 - (4 * tid + i);
            counts[i] = bin >= 0 ? a.hist[bin] : 0;
        }
        int above[4];
        Scan(a.scan).ExclusiveSum(counts, above);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (above[i] < need && above[i] + counts[i] >= need) {
                const uint32_t bin = bins - 1 - (4 * tid + i);
                s.prefix = prefix | (bin << shift);
                s.need = need - above[i];
            }
        }
        mask = ~0u << shift;
        __syncthreads();
    }
    const uint32_t cut = s.prefix;
    const int span = ((n + select_threads - 1) / select_threads) * 32;
    const int begin = warp * span, end = min(begin + span, n);
    int gt = 0, eq = 0;
    for (int j = begin; j < end; j += 32) {
        const uint32_t key = j + lane < end ? keys[j + lane] : 0;
        gt += __popc(__ballot_sync(0xffffffffu, key > cut));
        eq += __popc(__ballot_sync(0xffffffffu, j + lane < end && key == cut));
    }
    if (lane == 0) { a.gt[warp] = gt; a.eq[warp] = eq; }
    __syncthreads();
    gt = 0;
    eq = top - s.need;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        if (w < warp) { gt += a.gt[w]; eq += a.eq[w]; }
    }
    const unsigned lower = (1u << lane) - 1;
    for (int j = begin; j < end; j += 32) {
        const uint32_t key = j + lane < end ? keys[j + lane] : 0;
        const auto g = __ballot_sync(0xffffffffu, key > cut);
        const auto e = __ballot_sync(0xffffffffu, j + lane < end && key == cut);
        if (key > cut) s.ids[gt + __popc(g & lower)] = j + lane;
        const int p = eq + __popc(e & lower);
        if (j + lane < end && key == cut && p < top) s.ids[p] = j + lane;
        gt += __popc(g);
        eq += __popc(e);
    }
    __syncthreads();
    uint32_t k[per_thread];
    int ids[per_thread];
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        ids[i] = s.ids[tid * per_thread + i];
        k[i] = keys[ids[i]];
    }
    Sort(s.sort).SortDescendingBlockedToStriped(k, ids);
#pragma unroll
    for (int i = 0; i < per_thread; ++i) out[tid + i * select_threads] = remap ? remap[ids[i]] : ids[i];
}

__global__ void select_kernel(const int* pos, const uint32_t* keys, int stride, int* out) {
    __shared__ Selection s;
    const int r = blockIdx.x;
    choose(threadIdx.x, keys + size_t(r) * stride, pos[r] + 1, out + r * top, s);
}

// Split the long-context radix pass across SMs when decoding a few rows.
// The inclusive histogram stores the number of keys at or above each bin.
// Stable compaction preserves tied scores and ascending index order so
// choose() produces identical top-2048 IDs and tie-breaking as select_kernel.
// Scratch ownership: filter_tiles (128, <=262144) and 1-row filter_tiles_512
// (256, 262145..524288) reuse scratch[0, query_tile * pieces_bytes) after
// index_query_kernel output is consumed; 2..4-row filter_tiles_512 reuses idle
// workspace->partial (safe iff total n <= 4 so scores never aliases partial).
constexpr int filter_bins = 2048, filter_span = 2048, filter_tiles = 128, filter_tiles_512 = 256;
template <int Tiles>
struct alignas(8) FilterT {
    unsigned short hist[Tiles][filter_bins];
    int offsets[Tiles + 1];
    unsigned cut;
};
using Filter = FilterT<filter_tiles>;
using Filter512 = FilterT<filter_tiles_512>;
constexpr int filter_max_rows = 3;
constexpr int filter_max_rows_512 = 4;
constexpr int prefill_filter_cap = 16384;
constexpr int filter_tiles_32 = 32;
constexpr int filter_tiles_64 = 64;
static_assert(prefill_filter_cap % 4 == 0);
static_assert(prefill_filter_cap >= top);
static_assert(filter_max_rows * (sizeof(Filter) + filter_span * filter_tiles * (sizeof(int) + sizeof(uint32_t))) <=
              query_tile * pieces_bytes);
static_assert(1 * (sizeof(Filter512) + filter_span * filter_tiles_512 * (sizeof(int) + sizeof(uint32_t))) <=
              query_tile * pieces_bytes);
static_assert(filter_max_rows_512 * (sizeof(Filter512) + filter_span * filter_tiles_512 * (sizeof(int) + sizeof(uint32_t))) <=
              sizeof(Work::partial));
static_assert(offsetof(Work, partial) % alignof(Filter512) == 0);
static_assert(offsetof(Work, mid) % 16 == 0);
static_assert(alignof(Work) >= alignof(Filter512));
static_assert(sizeof(FilterT<filter_tiles_32>) % 8 == 0);
static_assert(sizeof(FilterT<filter_tiles_64>) % 8 == 0);
static_assert(filter_span == select_threads * 4 && filter_bins == filter_span);
static_assert(filter_tiles_512 <= select_threads);

template <int Tiles>
__global__ void filter_hist(const int* pos, const uint32_t* keys, int stride, FilterT<Tiles>* filters) {
    __shared__ int bins[filter_bins];
    __shared__ Scan::TempStorage storage;
    const int tid = threadIdx.x, r = blockIdx.y, tile_id = blockIdx.x;
    const int start = tile_id * filter_span;
    const int n = pos[r] + 1;
    if (start >= n) return;
#pragma unroll
    for (int i = tid; i < filter_bins; i += select_threads)
        bins[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = start + tid; j < start + filter_span; j += select_threads)
        if (j < n) atomicAdd(&bins[(keys[size_t(r) * stride + j] >> 21) ^ 2047], 1);
    __syncthreads();
    int counts[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        counts[i] = bins[tid * 4 + i];
    Scan(storage).InclusiveSum(counts, counts);
#pragma unroll
    for (int i = 0; i < 4; i++)
        filters[r].hist[tile_id][tid * 4 + i] = counts[i];
}

template <int Tiles>
__global__ void filter_cut(const int* pos, FilterT<Tiles>* filters) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int tiles = (pos[r] + filter_span) / filter_span;
    FilterT<Tiles>& f = filters[r];
    __shared__ int bin;
    __shared__ Scan::TempStorage temp;
    int sums[4]{};
    for (int t = 0; t < tiles; t++) {
        const ushort4 v = reinterpret_cast<const ushort4*>(f.hist[t])[tid];
        sums[0] += v.x;
        sums[1] += v.y;
        sums[2] += v.z;
        sums[3] += v.w;
    }
    if (!tid) bin = 2047;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++)
        if (sums[i] >= top) atomicMin(&bin, tid * 4 + i);
    __syncthreads();
    int x = tid < tiles ? f.hist[tid][bin] : 0;
    int above;
    Scan(temp).ExclusiveSum(x, above);
    if (tid <= tiles) f.offsets[tid] = above;
    if (!tid) f.cut = unsigned(2047 - bin) << 21;
}

template <int Tiles, bool Capped = false>
__global__ void filter_pack(const int* pos, const uint32_t* keys, int stride, const FilterT<Tiles>* filters,
                            uint32_t* packed, int* remap, int cap = 0) {
    __shared__ Scan::TempStorage storage;
    const int r = blockIdx.y, tid = threadIdx.x, t = blockIdx.x;
    const int start = t * filter_span;
    const int n = pos[r] + 1;
    if (start >= n) return;
    if constexpr (Capped) {
        const int tiles = (pos[r] + filter_span) / filter_span;
        if (n <= top || filters[r].offsets[tiles] > cap) return;
    }
    const int offset = filters[r].offsets[t];
    if (offset == filters[r].offsets[t + 1]) return;
    const unsigned cut = filters[r].cut;
    uint32_t v[4];
    int hits[4], offsets[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int j = start + tid * 4 + i;
        v[i] = j < n ? keys[size_t(r) * stride + j] : 0;
        hits[i] = (j < n && v[i] >= cut);
    }
    Scan(storage).ExclusiveSum(hits, offsets);
    const size_t dst_stride = Capped ? size_t(cap) : size_t(stride);
#pragma unroll
    for (int i = 0; i < 4; i++)
        if (hits[i]) {
            const size_t dst = size_t(r) * dst_stride + offset + offsets[i];
            packed[dst] = v[i];
            remap[dst] = start + tid * 4 + i;
        }
}

template <int Tiles, bool Capped = false>
__global__ void filter_select(const int* pos, const uint32_t* packed, int stride, const int* remap,
                              const FilterT<Tiles>* filters, int* out,
                              const uint32_t* keys = nullptr, int cap = 0) {
    __shared__ Selection s;
    const int r = blockIdx.x;
    if (pos[r] < top) return;
    const int tiles = (pos[r] + filter_span) / filter_span;
    const int count = filters[r].offsets[tiles];
    if constexpr (Capped) {
        if (count > cap) {
            choose(threadIdx.x, keys + size_t(r) * stride, pos[r] + 1, out + r * top, s);
            return;
        }
        choose(threadIdx.x, packed + size_t(r) * cap, count, out + r * top, s, remap + size_t(r) * cap);
    } else {
        choose(threadIdx.x, packed + size_t(r) * stride, count, out + r * top, s, remap + size_t(r) * stride);
    }
}

template <int Tiles>
void filtered_select(const int* pos, const uint32_t* keys, int stride, int n, int* out, void* scratch,
                     cudaStream_t stream) {
    auto* filters = static_cast<FilterT<Tiles>*>(scratch);
    auto* packed = reinterpret_cast<uint32_t*>(filters + n);
    auto* remap = reinterpret_cast<int*>(packed + size_t(n) * stride);
    const dim3 grid((stride + filter_span - 1) / filter_span, n);
    filter_hist<Tiles><<<grid, select_threads, 0, stream>>>(pos, keys, stride, filters);
    filter_cut<Tiles><<<n, select_threads, 0, stream>>>(pos, filters);
    filter_pack<Tiles><<<grid, select_threads, 0, stream>>>(pos, keys, stride, filters, packed, remap);
    filter_select<Tiles><<<n, select_threads, 0, stream>>>(pos, packed, stride, remap, filters, out);
}

// Prefill capped compaction: reuses idle scratch[0, scratch_bytes) for FilterT<Tiles>
// (after index query is consumed) and idle workspace->mid[0, mid_bytes) for capped
// packed keys + remap. If a row's cutoff bin exceeds `cap`, packing is skipped and
// filter_select<Tiles, true> falls back to full choose() on the original keys for exact IDs.
template <int Tiles>
void filtered_select_prefill_t(const int* pos, const uint32_t* keys, int stride, int count, int* out,
                               void* filter_pool, size_t filter_pool_bytes,
                               void* pack_pool, size_t pack_pool_bytes,
                               int cap, cudaStream_t stream) {
    if (count < 1) return;
    const bool valid = filter_pool && pack_pool &&
                       (reinterpret_cast<uintptr_t>(filter_pool) % alignof(FilterT<Tiles>) == 0) &&
                       (reinterpret_cast<uintptr_t>(pack_pool) % 16 == 0) &&
                       (cap >= top) && (cap % 4 == 0);
    if (!valid) {
        select_kernel<<<count, select_threads, 0, stream>>>(pos, keys, stride, out);
        return;
    }
    const size_t max_by_filter = filter_pool_bytes / sizeof(FilterT<Tiles>);
    const size_t per_row_pack = size_t(cap) * (sizeof(uint32_t) + sizeof(int));
    const size_t max_by_pack = pack_pool_bytes / per_row_pack;
    const size_t max_group_sz = std::min(max_by_filter, max_by_pack);
    if (max_group_sz < 1) {
        select_kernel<<<count, select_threads, 0, stream>>>(pos, keys, stride, out);
        return;
    }
    const int max_group = int(std::min<size_t>(max_group_sz, size_t(count)));
    const int tiles_x = (stride + filter_span - 1) / filter_span;
    const int groups = (count + max_group - 1) / max_group;
    const int step = (count + groups - 1) / groups;
    auto* filters = static_cast<FilterT<Tiles>*>(filter_pool);
    auto* packed = static_cast<uint32_t*>(pack_pool);
    for (int g = 0; g < count; g += step) {
        const int gn = std::min(step, count - g);
        auto* remap = reinterpret_cast<int*>(packed + size_t(gn) * cap);
        const dim3 grid(tiles_x, gn);
        filter_hist<Tiles><<<grid, select_threads, 0, stream>>>(pos + g, keys + size_t(g) * stride, stride, filters);
        filter_cut<Tiles><<<gn, select_threads, 0, stream>>>(pos + g, filters);
        filter_pack<Tiles, true><<<grid, select_threads, 0, stream>>>(
            pos + g, keys + size_t(g) * stride, stride, filters, packed, remap, cap);
        filter_select<Tiles, true><<<gn, select_threads, 0, stream>>>(
            pos + g, packed, stride, remap, filters, out + g * top, keys + size_t(g) * stride, cap);
    }
}

void filtered_select_prefill(const int* pos, const uint32_t* keys, int stride, int count, int* out,
                             void* filter_pool, size_t filter_pool_bytes,
                             void* pack_pool, size_t pack_pool_bytes,
                             int cap, cudaStream_t stream) {
    if (stride <= filter_span * filter_tiles_32) {
        filtered_select_prefill_t<filter_tiles_32>(pos, keys, stride, count, out, filter_pool, filter_pool_bytes,
                                                   pack_pool, pack_pool_bytes, cap, stream);
    } else if (stride <= filter_span * filter_tiles_64) {
        filtered_select_prefill_t<filter_tiles_64>(pos, keys, stride, count, out, filter_pool, filter_pool_bytes,
                                                   pack_pool, pack_pool_bytes, cap, stream);
    } else if (stride <= filter_span * filter_tiles) {
        filtered_select_prefill_t<filter_tiles>(pos, keys, stride, count, out, filter_pool, filter_pool_bytes,
                                                pack_pool, pack_pool_bytes, cap, stream);
    } else if (stride <= filter_span * filter_tiles_512) {
        filtered_select_prefill_t<filter_tiles_512>(pos, keys, stride, count, out, filter_pool, filter_pool_bytes,
                                                    pack_pool, pack_pool_bytes, cap, stream);
    } else {
        select_kernel<<<count, select_threads, 0, stream>>>(pos, keys, stride, out);
    }
}
// Store index keys transposed for a thread to own one or more complete scores.
// Bit-reversed leaves reproduce the original warp XOR reduction order.
template <int Rows = 16, class T>
__global__ void shared_index(const int* __restrict__ positions, int bucket, const float* __restrict__ iq,
                             const float* __restrict__ iw, const T* __restrict__ cache, uint32_t* __restrict__ scores) {
    static_assert(Rows == 16 || Rows == 12);
    constexpr int Keys = 32, PerThread = 4;
    __shared__ float4 sk[32][Keys + 1];

    const int first = blockIdx.y * Rows;
    const int start = blockIdx.x * Keys;
    const int tid = threadIdx.x;
    const int last = min(bucket - 1, positions[first + Rows - 1]);
    if (start > last) return;
    for (int t = tid; t < Keys * 32; t += blockDim.x) {
        const int col = t / 32, l = t % 32;
        sk[l][col] = index_key(cache, min(start + col, last), l);
    }
    __syncthreads();
    const int col = tid % (Keys / PerThread), row_id = tid / (Keys / PerThread);
    // Each bit of t+1 that carries merges a completed pair of subtrees.
    // The compiler resolves the stack slots and loop bounds at compile time.
    float stack[6][PerThread][4];
#pragma unroll
    for (int t = 0; t < 32; t++) {
        const int l = __brev(t) >> 27;
        float4 vs[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {
            vs[h] = reinterpret_cast<const float4*>(iq)[(first + row_id) * 128 + h * 32 + l];
        }
#pragma unroll
        for (int c = 0; c < PerThread; c++) {
            float4 key = sk[l][col + c * (Keys / PerThread)];
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const float4 v = vs[h];
                float dot = (v.x * key.x + v.y * key.y) + (v.z * key.z + v.w * key.w);
#pragma unroll
                for (int i = 0; i < 6; i++) {
                    if (((t + 1) & ((2 << i) - 1)) == 0)
                        dot = stack[i][c][h] + dot;
                    else {
                        stack[i][c][h] = dot;
                        break;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < PerThread; c++) {
        const int j = start + col + c * (Keys / PerThread);
        float score = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++)
            score = fmaf(iw[(first + row_id) * 4 + h] * rsqrtf(float(index_dim * index_heads)),
                         fmaxf(stack[5][c][h], 0.f), score);
        if (j <= last) scores[size_t(first + row_id) * bucket + j] = score_key(score);
    }
}

// Reuse each unpacked index key across several consecutive queries.
template <int Rows, class T>
__global__ void index_kernel(const int* positions, int bucket, const float* iq, const float* iw,
                             const T* cache, uint32_t* scores) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * 8 + threadIdx.x / 32;
    const int first = blockIdx.y * Rows;
    if (j >= bucket || j > positions[first + Rows - 1]) return;
    const float4 key = index_key(cache, j, lane);
#pragma unroll
    for (int r = first; r < first + Rows; ++r) {
        float score = 0.f;
#pragma unroll
        for (int h = 0; h < index_heads; ++h) {
            const int head = r * index_heads + h;
            const float4 v = reinterpret_cast<const float4*>(iq + head * index_dim)[lane];
            const float dot = warp_reduce_sum((v.x * key.x + v.y * key.y) + (v.z * key.z + v.w * key.w));
            score = fmaf(iw[head] * rsqrtf(float(index_dim * index_heads)), fmaxf(dot, 0.f), score);
        }
        if (!lane) scores[size_t(r) * bucket + j] = score_key(score);
    }
}

struct Tile {
    int rows[tile];
    float weight[tile];
};

__device__ __forceinline__ float dot_key(const BF* cache, int j, int lane, const float (&q)[8]) {
    const BF* key = cache + size_t(j) * row;
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) dot = fmaf(q[d], __bfloat162float(key[lane + 32 * d]), dot);
    return dot;
}

__device__ __forceinline__ float dot_key(const Fp8Row* cache, int j, int lane, const float (&q)[8]) {
    float dot = 0.f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float4 k = unpack4(cache[j].k[g * 32 + lane]);
        const float d = (q[4 * g] * k.x + q[4 * g + 1] * k.y) + (q[4 * g + 2] * k.z + q[4 * g + 3] * k.w);
        dot = fmaf(d, cache[j].scales[g], dot);
    }
    return dot;
}

__device__ __forceinline__ float get_value(const BF* cache, int j, int i) {
    return __bfloat162float(cache[size_t(j) * row + dim + i]);
}

__device__ __forceinline__ float get_value(const Fp8Row* cache, int j, int i) {
#if __CUDA_ARCH__ < 890
    return unpack_e4m3(cache[j].v[i].__x) * cache[j].scales[2 + i / 128];
#else
    return static_cast<float>(cache[j].v[i]) * cache[j].scales[2 + i / 128];
#endif
}

// MQA heads share keys, values and selected positions. Reuse each unpacked
// key and value load across all Group heads while retaining each head's exact
// reduction order. One warp per head computes its local softmax.
template <int Group, class T>
__global__ void tile_kernel(const int* positions, const float* queries, const int* selected, const T* cache,
                            Piece* pieces) {
    __shared__ int s_rows[tile];
    __shared__ float s_weight[Group][tile];
    const int r = blockIdx.z, tid = threadIdx.x, part = blockIdx.x;
    const int head = (r * heads + blockIdx.y * Group);
    const int pos = positions[r];
    const int first = part * tile;
    const int n = min(tile, pos + 1 - first);
    if (n <= 0) return;
    const int lane = tid % 32, warp = tid / 32;

    if constexpr (std::is_same_v<T, Fp8Row>) {
        float qv[Group][8];
#pragma unroll
        for (int h = 0; h < Group; ++h) {
            const float* query = queries + (head + h) * dim;
#pragma unroll
            for (int d = 0; d < 8; ++d) qv[h][d] = query[4 * lane + (d / 4) * 128 + d % 4];
        }
        for (int i = warp; i < n; i += 8) {
            const int j = pos < top ? first + i : selected[r * top + first + i];
            if (lane == 0) s_rows[i] = j;
            const float4 k0 = unpack4(cache[j].k[lane]);
            const float4 k1 = unpack4(cache[j].k[32 + lane]);
            const float sc0 = cache[j].scales[0];
            const float sc1 = cache[j].scales[1];
#pragma unroll
            for (int h = 0; h < Group; ++h) {
                const float d0 = (qv[h][0] * k0.x + qv[h][1] * k0.y) + (qv[h][2] * k0.z + qv[h][3] * k0.w);
                const float d1 = (qv[h][4] * k1.x + qv[h][5] * k1.y) + (qv[h][6] * k1.z + qv[h][7] * k1.w);
                const float dot = warp_reduce_sum(fmaf(d1, sc1, fmaf(d0, sc0, 0.f)));
                if (lane == 0) s_weight[h][i] = dot * (1.f / 16.f);
            }
        }
        __syncthreads();
        if (warp < Group) {
            auto& p = pieces[(head + warp) * parts + part];
            float* w = s_weight[warp];
            const float a = lane < n ? w[lane] : -CUDART_INF_F;
            const float b = lane + 32 < n ? w[lane + 32] : -CUDART_INF_F;
            const float peak = warp_max(fmaxf(a, b));
            const float u = expf(a - peak), v = expf(b - peak);
            const float denom = warp_reduce_sum(u + v);
            w[lane] = u;
            w[lane + 32] = v;
            if (lane == 0) {
                p.peak = peak;
                p.denominator = denom;
            }
        }
        __syncthreads();
        float sum[Group]{};
#pragma unroll 8
        for (int i = 0; i < n; ++i) {
            const float value = get_value(cache, s_rows[i], tid);
#pragma unroll
            for (int h = 0; h < Group; ++h) sum[h] = fmaf(s_weight[h][i], value, sum[h]);
        }
#pragma unroll
        for (int h = 0; h < Group; ++h) pieces[(head + h) * parts + part].numerator[tid] = sum[h];
        return;
    }

    float qv[Group][8];
#pragma unroll
    for (int h = 0; h < Group; ++h) {
        const float* query = queries + (head + h) * dim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            if constexpr (std::is_same_v<T, Fp8Row>) qv[h][d] = query[4 * lane + (d / 4) * 128 + d % 4];
            else qv[h][d] = query[lane + 32 * d];
        }
    }
    for (int i = warp; i < n; i += 8) {
        const int j = pos < top ? first + i : selected[r * top + first + i];
        if (lane == 0) s_rows[i] = j;
#pragma unroll
        for (int h = 0; h < Group; ++h) {
            const float dot = warp_reduce_sum(dot_key(cache, j, lane, qv[h]));
            if (lane == 0) s_weight[h][i] = dot * (1.f / 16.f);
        }
    }
    __syncthreads();
    if (warp < Group) {
        auto& p = pieces[(head + warp) * parts + part];
        float* w = s_weight[warp];
        const float a = lane < n ? w[lane] : -CUDART_INF_F;
        const float b = lane + 32 < n ? w[lane + 32] : -CUDART_INF_F;
        const float peak = warp_max(fmaxf(a, b));
        const float u = expf(a - peak), v = expf(b - peak);
        const float denom = warp_reduce_sum(u + v);
        w[lane] = u;
        w[lane + 32] = v;
        if (lane == 0) {
            p.peak = peak;
            p.denominator = denom;
        }
    }
    __syncthreads();
    float sum[Group]{};
#pragma unroll 8
    for (int i = 0; i < n; ++i) {
        const float value = get_value(cache, s_rows[i], tid);
#pragma unroll
        for (int h = 0; h < Group; ++h)
            sum[h] = fmaf(s_weight[h][i], value, sum[h]);
    }
#pragma unroll
    for (int h = 0; h < Group; ++h)
        pieces[(head + h) * parts + part].numerator[tid] = sum[h];
}

template <class T>
void tiles(int chunks, int count, const int* pos, const float* q, const int* ids, const T* kv, Piece* pieces,
           cudaStream_t stream) {
    // Keep Group=8 for decode (64+ CTAs across 80 SMs) with hoisted FP8 K unpack.
    constexpr int group = std::is_same_v<T, Fp8Row> ? 8 : 1;
    tile_kernel<group><<<dim3(chunks, heads / group, count), dim, 0, stream>>>(pos, q, ids, kv, pieces);
}

__device__ __forceinline__ void merge_stage(int head, int tid, int pos, const Piece* pieces, float* coeff, float* out) {
    const int n = min(pos / tile + 1, parts);
    const auto* p = pieces + head * parts;
    if (tid < 32) {
        const float m = tid < n ? p[tid].peak : -CUDART_INF_F;
        const float scale = expf(m - warp_max(m));
        const float denom = warp_reduce_sum(tid < n ? scale * p[tid].denominator : 0.f);
        coeff[tid] = scale / denom;
    }
    __syncthreads();
    float v = 0.f;
#pragma unroll 4
    for (int i = 0; i < n; ++i) v = fmaf(coeff[i], p[i].numerator[tid], v);
    out[head * dim + tid] = v;
}

__global__ void merge_kernel(const int* pos, const Piece* pieces, float* out) {
    __shared__ float coeff[parts];
    const int r = blockIdx.y;
    merge_stage(blockIdx.x, threadIdx.x, pos[r], pieces + r * heads * parts, coeff, out + r * heads * dim);
}

constexpr int max_scores = 2 << 20;

__device__ __forceinline__ void attn_mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#if __CUDA_ARCH__ < 890
__device__ __forceinline__ __half e4m3_to_half_raw(unsigned byte) {
    const unsigned mag = byte & 127u;
    const unsigned bits = ((byte & 128u) << 8) | (mag == 127 ? 0x7fff : mag << 7);
    return __ushort_as_half(bits);
}
#endif

__device__ __forceinline__ void unpack4_h2(__nv_fp8x4_e4m3 x, __half2 sc2, __half2& lo, __half2& hi) {
#if __CUDA_ARCH__ < 890
    const unsigned u = x.__x;
    lo = __hmul2(__halves2half2(e4m3_to_half_raw(u), e4m3_to_half_raw(u >> 8)), sc2);
    hi = __hmul2(__halves2half2(e4m3_to_half_raw(u >> 16), e4m3_to_half_raw(u >> 24)), sc2);
#else
    const float4 f = static_cast<float4>(x);
    lo = __hmul2(__floats2half2_rn(f.x, f.y), sc2);
    hi = __hmul2(__floats2half2_rn(f.z, f.w), sc2);
#endif
}

// Prefill Flash-Online-Softmax MQA kernel for Fp8Row: 1 CTA (4 warps = 128 threads) per query,
// computing all 16 MQA heads simultaneously on FP16 Tensor Cores (FP32 accumulation) with zero Piece traffic.
__global__ void __launch_bounds__(128)
flash_mqa_fp8_kernel(const int* __restrict__ positions, const float* __restrict__ queries,
                     const int* __restrict__ selected, const Fp8Row* __restrict__ cache,
                     float* __restrict__ out) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int pos = positions[r];
    const int total = min(pos + 1, top);

    __shared__ uint32_t sQ[16][128];   // 16 x 256 FP16 (8 KB)
    union KVBuf {
        uint32_t k[32][132];           // 32 x 256 FP16 (16.9 KB)
        __half v[256][34];             // 256 x 32 FP16 (17.4 KB, 4-byte aligned rows)
    };
    __shared__ KVBuf sKV;
    union ScoreBuf {
        float f[16][33];
        __half h[16][34];
    };
    __shared__ ScoreBuf sS;
    // Each warp owns four heads. warp_max broadcasts to all lanes, so
    // keep the running maxima local and avoid racing lane zero's update.
    float maxima[4] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    __shared__ float sL[16];
    __shared__ float sAlpha[16];

    const float2* qr2 = reinterpret_cast<const float2*>(queries + size_t(r) * heads * dim);
#pragma unroll
    for (int i = tid; i < 16 * 128; i += 128) {
        const float2 v = qr2[i];
        const __half2 h2 = __floats2half2_rn(v.x * (1.f / 16.f), v.y * (1.f / 16.f));
        sQ[i >> 7][i & 127] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    if (tid < 16) sL[tid] = 0.f;
    __syncthreads();

    float o_acc[8][4] = {};
    const int key_id = tid >> 2;   // 0..31
    const int grp_id = tid & 3;    // 0..3
    const bool dense_kv = (pos < top);
    const int* sel_row = dense_kv ? nullptr : (selected + size_t(r) * top);

    for (int start = 0; start < total; start += 32) {
        const int cnt = min(32, total - start);
        const int j = (key_id < cnt) ? (dense_kv ? (start + key_id) : sel_row[start + key_id]) : -1;

        // Phase A: Load full 256-dim K in one pass and compute QK^T ([16, 256] x [32, 256]^T -> [16, 32])
        if (j >= 0) {
            const int d2_0 = grp_id * 16;
            const int base4 = grp_id * 8;
#pragma unroll
            for (int k0 = 0; k0 < 2; ++k0) {
#if __CUDA_ARCH__ < 890
                const __half2 sc2 = __float2half2_rn(cache[j].scales[k0] * 256.f);
#else
                const __half2 sc2 = __float2half2_rn(cache[j].scales[k0]);
#endif
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    __half2 lo, hi;
                    unpack4_h2(cache[j].k[k0 * 32 + base4 + u], sc2, lo, hi);
                    sKV.k[key_id][k0 * 64 + d2_0 + u * 2 + 0] = *reinterpret_cast<const uint32_t*>(&lo);
                    sKV.k[key_id][k0 * 64 + d2_0 + u * 2 + 1] = *reinterpret_cast<const uint32_t*>(&hi);
                }
            }
        } else {
            const int d2_0 = grp_id * 16;
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                sKV.k[key_id][d2_0 + u] = 0u;
                sKV.k[key_id][64 + d2_0 + u] = 0u;
            }
        }
        __syncthreads();

        float sc[4] = {};
#pragma unroll
        for (int ks = 0; ks < 128; ks += 8) {
            const uint32_t a0 = sQ[g][ks + t];
            const uint32_t a1 = sQ[g + 8][ks + t];
            const uint32_t a2 = sQ[g][ks + t + 4];
            const uint32_t a3 = sQ[g + 8][ks + t + 4];
            const uint32_t b0 = sKV.k[warp * 8 + g][ks + t];
            const uint32_t b1 = sKV.k[warp * 8 + g][ks + t + 4];
            attn_mma_f16(sc, a0, a1, a2, a3, b0, b1);
        }

        sS.f[g][warp * 8 + 2 * t] = sc[0];
        sS.f[g][warp * 8 + 2 * t + 1] = sc[1];
        sS.f[g + 8][warp * 8 + 2 * t] = sc[2];
        sS.f[g + 8][warp * 8 + 2 * t + 1] = sc[3];
        __syncthreads();

        // Phase B: Online Softmax across 16 heads x cnt keys (4 heads per warp)
        __half p_reg[4];
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int h = warp * 4 + hi;
            const float val = (lane < cnt) ? sS.f[h][lane] : -CUDART_INF_F;
            const float tmax = warp_max(val);
            const float m_old = maxima[hi];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (m_old == -CUDART_INF_F) ? 0.f : __expf(m_old - m_new);
            const float p = (lane < cnt) ? __expf(val - m_new) : 0.f;
            const float l_tile = warp_reduce_sum(p);
            p_reg[hi] = __float2half_rn(p);
            maxima[hi] = m_new;
            if (lane == 0) {
                sAlpha[h] = alpha;
                sL[h] = sL[h] * alpha + l_tile;
            }
        }
        // Load full 256-dim V into sKV.v BEFORE the next barrier (sKV.k is already dead!)
        if (j >= 0) {
            const int d0 = grp_id * 32;
            const auto* v4_base = reinterpret_cast<const __nv_fp8x4_e4m3*>(cache[j].v) + grp_id * 8;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#if __CUDA_ARCH__ < 890
                const __half2 sc2 = __float2half2_rn(cache[j].scales[2 + p] * 256.f);
#else
                const __half2 sc2 = __float2half2_rn(cache[j].scales[2 + p]);
#endif
                const auto* v4 = v4_base + p * 32;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    __half2 lo, hi;
                    unpack4_h2(v4[u], sc2, lo, hi);
                    const int d = p * 128 + d0 + u * 4;
                    sKV.v[d + 0][key_id] = __low2half(lo);
                    sKV.v[d + 1][key_id] = __high2half(lo);
                    sKV.v[d + 2][key_id] = __low2half(hi);
                    sKV.v[d + 3][key_id] = __high2half(hi);
                }
            }
        } else {
            const __half z = __float2half(0.f);
            const int d0 = grp_id * 32;
#pragma unroll
            for (int u = 0; u < 32; ++u) {
                sKV.v[d0 + u][key_id] = z;
                sKV.v[128 + d0 + u][key_id] = z;
            }
        }
        __syncthreads();
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) sS.h[warp * 4 + hi][lane] = p_reg[hi];
        __syncthreads();

        // Phase C: Rescale running output + PV ([16, 32] x [32, 256] -> [16, 256]) in one pass!
        const float al0 = sAlpha[g];
        const float al1 = sAlpha[g + 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_acc[i][0] *= al0;
            o_acc[i][1] *= al0;
            o_acc[i][2] *= al1;
            o_acc[i][3] *= al1;
        }
#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const auto* p0 = reinterpret_cast<const uint32_t*>(sS.h[g]);
            const auto* p1 = reinterpret_cast<const uint32_t*>(sS.h[g + 8]);
            const uint32_t a0 = p0[ks + t];
            const uint32_t a1 = p1[ks + t];
            const uint32_t a2 = p0[ks + t + 4];
            const uint32_t a3 = p1[ks + t + 4];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int d = p * 128 + warp * 32 + ni * 8 + g;
                    const auto* vd = reinterpret_cast<const uint32_t*>(sKV.v[d]);
                    const uint32_t b0 = vd[ks + t];
                    const uint32_t b1 = vd[ks + t + 4];
                    attn_mma_f16(o_acc[p * 4 + ni], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.f / sL[g];
    const float inv1 = 1.f / sL[g + 8];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int d0 = p * 128 + warp * 32 + ni * 8 + 2 * t;
            out[(size_t(r) * heads + g) * dim + d0] = o_acc[p * 4 + ni][0] * inv0;
            out[(size_t(r) * heads + g) * dim + d0 + 1] = o_acc[p * 4 + ni][1] * inv0;
            out[(size_t(r) * heads + g + 8) * dim + d0] = o_acc[p * 4 + ni][2] * inv1;
            out[(size_t(r) * heads + g + 8) * dim + d0 + 1] = o_acc[p * 4 + ni][3] * inv1;
        }
    }
}

template <class T>
void attend(const int* pos, int bucket, const float* q, const float* iq, const float* iw, const T* kv,
            void* scratch, float* out, cudaStream_t stream, int n, Work* workspace) {
    auto* pieces = static_cast<Piece*>(scratch);
    if (bucket <= top) {
        if constexpr (std::is_same_v<T, Fp8Row>) {
            if (n >= 32) {
                flash_mqa_fp8_kernel<<<n, 128, 0, stream>>>(pos, q, nullptr, kv, out);
                check(cudaGetLastError());
                return;
            }
        }
        const int chunks = (bucket + tile - 1) / tile;
        for (int r = 0; r < n; r += query_tile) {
            const int count = std::min(n - r, query_tile);
            tiles(chunks, count, pos + r, q + r * heads * dim, nullptr, kv, pieces, stream);
            merge_kernel<<<dim3(heads, count), dim, 0, stream>>>(pos + r, pieces, out + r * heads * dim);
        }
        check(cudaGetLastError());
        return;
    }
    // The mixture scratch is idle until the FFN. Run more independent
    // radix selections together without enlarging the per-head tile buffer.
    int step = std::min(query_tile, std::max(1, max_scores / bucket));
    auto* scores = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + query_tile * pieces_bytes);
    if (workspace && n > query_tile) {
        constexpr int available = sizeof(Work::partial) / sizeof(uint32_t);
        const int fit = std::min(128, available / (bucket + top)) & ~3;
        if (fit > step) {
            scores = reinterpret_cast<uint32_t*>(workspace->partial);
            step = fit >= 16 ? (fit & ~15) : fit;
        }
    }
    // Opt-in long-context decode fast path; read env per eligible invocation
    // (no static cache) and skip getenv entirely for ineligible n/bucket.
    const bool long_attn_opt = [&]() {
        if (n > 4 || bucket < 32768 || bucket > filter_span * filter_tiles_512) return false;
        const char* env = std::getenv("LAMINA_NEMO_LONG_ATTN");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    // Opt-in long-context prefill capped filter path; read env per eligible invocation.
    const bool prefill_opt = [&]() {
        if (n <= 16 || workspace == nullptr ||
            scores != reinterpret_cast<uint32_t*>(workspace->partial) ||
            bucket <= 32768 || bucket > filter_span * filter_tiles_512) {
            return false;
        }
        const char* env = std::getenv("LAMINA_NEMO_PREFILL");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    auto* selected = reinterpret_cast<int*>(scores + size_t(step) * bucket);
    for (int r = 0; r < n; r += step) {
        const int count = std::min(n - r, step);
        const float* query = iq + r * index_dim * index_heads;
        const float* weights = iw + r * index_heads;
        if constexpr (std::is_same_v<T, Fp8Row>) {
            static_assert(128 * (index_dim + 1) * index_heads * sizeof(float) <= query_tile * pieces_bytes);
            auto* rounded = static_cast<float*>(scratch);
            auto* scaled = rounded + count * index_dim * index_heads;
            index_query_kernel<<<count * index_heads, 32, 0, stream>>>(query, weights, rounded, scaled);
            query = rounded;
            weights = scaled;
        }
        if (count % 16 == 0)
            shared_index<<<dim3((bucket + 31) / 32, count / 16), 128, 0, stream>>>(pos + r, bucket, query, weights, kv, scores);
        else if (prefill_opt && step == 12 && count == 12)
            shared_index<12><<<dim3((bucket + 31) / 32, 1), 96, 0, stream>>>(pos + r, bucket, query, weights, kv, scores);
        else if (count % 4 == 0)
            index_kernel<4><<<dim3((bucket + 7) / 8, count / 4), 256, 0, stream>>>(pos + r, bucket, query, weights, kv, scores);
        else if (long_attn_opt && count == 2)
            index_kernel<2><<<dim3((bucket + 7) / 8, 1), 256, 0, stream>>>(pos + r, bucket, query, weights, kv, scores);
        else if (long_attn_opt && count == 3)
            index_kernel<3><<<dim3((bucket + 7) / 8, 1), 256, 0, stream>>>(pos + r, bucket, query, weights, kv, scores);
        else
            index_kernel<1><<<dim3((bucket + 7) / 8, count), 256, 0, stream>>>(pos + r, bucket, query, weights, kv, scores);
        if (count <= filter_max_rows && bucket >= 32768 && bucket <= filter_span * filter_tiles) {
            filtered_select<filter_tiles>(pos + r, scores, bucket, count, selected, scratch, stream);
        } else if (prefill_opt && count >= 4) {
            filtered_select_prefill(pos + r, scores, bucket, count, selected,
                                    scratch, attention_scratch_bytes(bucket),
                                    workspace->mid, sizeof(Work::mid),
                                    prefill_filter_cap, stream);
        } else if (long_attn_opt && n <= filter_max_rows_512 && count <= filter_max_rows_512 &&
                   bucket > filter_span * filter_tiles && bucket <= filter_span * filter_tiles_512) {
            const size_t need = size_t(count) * (sizeof(Filter512) + size_t(bucket) * (sizeof(int) + sizeof(uint32_t)));
            if (count == 1 && need <= query_tile * pieces_bytes &&
                (reinterpret_cast<uintptr_t>(scratch) % alignof(Filter512) == 0)) {
                filtered_select<filter_tiles_512>(pos + r, scores, bucket, count, selected, scratch, stream);
            } else if (count >= 2 && workspace != nullptr && need <= sizeof(Work::partial) &&
                       (reinterpret_cast<uintptr_t>(workspace->partial) % alignof(Filter512) == 0)) {
                filtered_select<filter_tiles_512>(pos + r, scores, bucket, count, selected, workspace->partial, stream);
            } else {
                select_kernel<<<count, select_threads, 0, stream>>>(pos + r, scores, bucket, selected);
            }
        } else {
            select_kernel<<<count, select_threads, 0, stream>>>(pos + r, scores, bucket, selected);
        }
        if constexpr (std::is_same_v<T, Fp8Row>) {
            if (count >= 32) {
                flash_mqa_fp8_kernel<<<count, 128, 0, stream>>>(
                    pos + r, q + size_t(r) * heads * dim, selected, kv, out + size_t(r) * heads * dim);
                continue;
            }
        }
        for (int j = 0; j < count; j += query_tile) {
            const int batch = std::min(query_tile, count - j);
            const int offset = (r + j) * heads * dim;
            tiles(parts, batch, pos + r + j, q + offset, selected + j * top, kv, pieces, stream);
            merge_kernel<<<dim3(heads, batch), dim, 0, stream>>>(pos + r + j, pieces, out + offset);
        }
    }
    check(cudaGetLastError());
}

}   // namespace

size_t attention_scratch_bytes(int capacity) {
    return query_tile * pieces_bytes +
           (capacity > top ? size_t(std::min(max_scores, query_tile * capacity) + query_tile * top) * sizeof(uint32_t) : 0);
}

void attention_store(const int* pos, const float* k, const float* v, const float* ik,
                     uint16_t* cache, int n, cudaStream_t stream, bool fp8) {
    if (fp8) {
        store_fp8_kernel<<<n, 160, 0, stream>>>(pos, k, v, ik, reinterpret_cast<Fp8Row*>(cache));
    } else {
        store_kernel<<<n, dim, 0, stream>>>(pos, k, v, ik, reinterpret_cast<BF*>(cache));
    }
    check(cudaGetLastError());
}

void attention(const int* pos, int capacity, int bucket, const float* q, const float* k, const float* v,
               const float* iq, const float* ik, const float* iw, uint16_t* cache, void* scratch, float* out,
               cudaStream_t stream, int n, bool fp8, Work* workspace) {
    if (n < 1 || bucket < 1 || bucket > capacity || (bucket > top && (!iq || !iw)))
        throw std::invalid_argument("nemochonk attention: invalid bucket or missing indexer");
    if (fp8) {
        auto* kv = reinterpret_cast<Fp8Row*>(cache);
        store_fp8_kernel<<<n, 160, 0, stream>>>(pos, k, v, ik, kv);
        check(cudaGetLastError());
        attend(pos, bucket, q, iq, iw, kv, scratch, out, stream, n, workspace);
    } else {
        attention_store(pos, k, v, ik, cache, n, stream);
        attend(pos, bucket, q, iq, iw, reinterpret_cast<const BF*>(cache), scratch, out, stream, n, workspace);
    }
}

}   // namespace lamina::nemochonk
