// src/gemma4/gemma4_kernels.cuh - the Gemma 4 path's own kernels beside the shared ones: the embedding's scale, the
// per-layer inputs (E2B, E4B), the norms (each fused with the residual add before it and the norm after it), the
// attention's preparation (q, k and v normed, RoPE, the cells' store), the decode attention (flash-decoding over
// 256-cell chunks, the window layers over their ring) and its merge, GEGLU, the router's top-k, a prompt chunk's
// entries sorted by expert, the experts' combine, the head's soft cap (the prompt attention: gemma4_fa.cuh).  A part of
// gemma4_engine.cu: included there alone, inside an anonymous namespace, after the headers it reads.
//
// The arithmetic is ggml's where llama.cpp has the op (src/models/gemma4.cpp): an RMS norm is x * rsqrt(mean(x^2) +
// eps) then times its weight; RoPE is NEOX's with ggml-cuda's theta (pos * theta_scale^i / freq_factor); GELU is the
// tanh form.
#pragma once

namespace g4k {

using lamina::kernels::gelu_tanh;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;

constexpr int kThreads = 256;       // an element-wise kernel's block
constexpr int kRowThreads = 1024;   // a row kernel's block (a row a block: a window's few rows read at once)
constexpr int kMaxExperts = 256;    // the router's experts at most
constexpr int kMaxPicks = 16;       // its picks at most

/// Sum over the block (blockDim.x a multiple of 32, up to 1024): every thread gets it
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32];
    v = warp_sum(v);
    const int w = (int) threadIdx.x / 32, l = (int) threadIdx.x % 32;
    __syncthreads();   // (part's last use)
    if (l == 0) part[w] = v;
    __syncthreads();
    v = l < (int) blockDim.x / 32 ? part[l] : 0.f;
    return warp_sum(v);
}
/// rsqrt(mean(row^2) + eps) of a row of n
__device__ __forceinline__ float row_rms(const float* row, int n, float eps) {
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += row[i] * row[i];
    return rsqrtf(block_sum(s) / (float) n + eps);
}

/// The embedding rows scaled (a picture's rows, map[t] >= 0, taken as they are from img), then h = rms(x) * w: one
/// block a row
__global__ void k_embed_norm(float* x, const float* img, const int32_t* map, float scale, const float* w, float* h,
                             int n, float eps) {
    float* xr = x + (size_t) blockIdx.x * n;
    const int pr = map ? map[blockIdx.x] : -1;
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] = pr >= 0 ? img[(size_t) pr * n + i] : xr[i] * scale;
    __syncthreads();
    const float r = row_rms(xr, n, eps);
    float* hr = h + (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}

/// out[r] = rms(x[r]) * w (w null: none), x rows ldx apart, out rows ld_out apart: one block a row
__global__ void k_rms(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    const float r = row_rms(xr, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = w ? xr[i] * r * w[i] : xr[i] * r;
}

/// After the attention's output o: x += rms(o) * w_post; then h = rms(x) * w_h, and on a layer with experts h2 = rms(x)
/// * w_h2 and the router's input ri = rms(x) / sqrt(n) * w_ri (h2 null: none): one block a row
__global__ void k_post_attn(float* x, const float* o, const float* w_post, const float* w_h, float* h,
                            const float* w_h2, float* h2, const float* w_ri, float* ri, int n, float eps) {
    const size_t off = (size_t) blockIdx.x * n;
    float* xr = x + off;
    const float* orow = o + off;
    const float ro = row_rms(orow, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] += orow[i] * ro * w_post[i];
    __syncthreads();
    const float r = row_rms(xr, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[off + i] = xr[i] * r * w_h[i];
    if (h2 == nullptr) return;
    const float inv = 1.0f / sqrtf((float) n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        h2[off + i] = xr[i] * r * w_h2[i];
        ri[off + i] = xr[i] * r * inv * w_ri[i];
    }
}

/// The layer's end: y = rms(a) * w_a, plus rms(b) * w_b where b is given (the experts' beside the MLP's); x = (x +
/// rms(y) * w_post) * scale; then h = rms(x) * w_next (the next layer's input norm, or the output norm; w_next null:
/// no h, the per-layer input's block still to come): one block a row, y written over a
__global__ void k_layer_end(float* x, float* a, const float* w_a, const float* b, const float* w_b, const float* w_post,
                            float scale, const float* w_next, float* h, int n, float eps) {
    const size_t off = (size_t) blockIdx.x * n;
    float* xr = x + off;
    float* ar = a + off;
    if (b != nullptr) {
        const float ra = row_rms(ar, n, eps);
        const float rb = row_rms(b + off, n, eps);
        for (int i = threadIdx.x; i < n; i += blockDim.x) ar[i] = ar[i] * ra * w_a[i] + b[off + i] * rb * w_b[i];
        __syncthreads();
    }
    const float ry = row_rms(ar, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] = (ar[i] * ry * w_post[i] + xr[i]) * scale;
    if (w_next == nullptr) return;
    __syncthreads();
    const float r = row_rms(xr, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[off + i] = xr[i] * r * w_next[i];
}

/// out = gelu(g) * u over n values
__global__ void k_geglu(const float* g, const float* u, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = u[i] * gelu_tanh(g[i]);
}

/// x's n floats rounded to nearest-even F16, or (bf16) BF16 as ggml rounds them: a prompt chunk's input to an F16 or
/// BF16 matrix
__global__ void k_round16(const float* x, uint16_t* y, int64_t n, bool bf16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16 ? lamina::kernels::bf16_from_f32(x[i]) : __half_as_ushort(__float2half_rn(x[i]));
}

/// The tokens whose per-layer table rows T rows read: their own, a picture's row token 0's (map[t] >= 0)
__global__ void k_ple_tokens(const int32_t* tok, const int32_t* map, int32_t* out, int T) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t < T) out[t] = map[t] >= 0 ? 0 : tok[t];
}

/// A row's per-layer inputs, one block a (row, layer) of P values: in = (rms(proj * proj_scale) * w + in * tab_scale)
/// * sum_scale, `proj` the embedding's projection [T][L][P] and `in` the table's rows [T][L][P]
__global__ void k_ple_in(const float* proj, float* in, const float* w, int P, float proj_scale, float tab_scale,
                         float sum_scale, float eps) {
    const size_t off = ((size_t) blockIdx.x * gridDim.y + blockIdx.y) * P;
    float s = 0.f;
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const float a = proj[off + i] * proj_scale;
        s += a * a;
    }
    const float r = rsqrtf(block_sum(s) / (float) P + eps);
    for (int i = threadIdx.x; i < P; i += blockDim.x)
        in[off + i] = (proj[off + i] * proj_scale * r * w[i] + in[off + i] * tab_scale) * sum_scale;
}

/// g = gelu(g) * the layer's input over T rows of P (`in`: [T][L][P], layer l's)
__global__ void k_ple_gate(float* g, const float* in, int l, int L, int P, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = gelu_tanh(g[i]) * in[((i / P) * L + l) * P + i % P];
}

/// The cells of a layer's K / V: a full layer's by position, a window layer's ring by position modulo `ring`
struct Cells {
    __half* k = nullptr;
    __half* v = nullptr;
    int cap = 0;    // cells a KV head (the context, or the ring)
    int ring = 0;   // > 0: a window layer's ring of that many cells
    __device__ __forceinline__ size_t at(int kvh, int pos, int hd) const {
        return ((size_t) kvh * cap + (ring ? pos % ring : pos)) * hd;
    }
};

/// q, k and v of T rows at positions *pos0 + t: each head RMS-normed (q and k with their weights, v without), q and k
/// rotated (NEOX over n_rot dims; ff: the frequencies' divisors, or null), q to q_out [T][H][hd], k and v to their
/// cells in FP16, or to sk / sv [T][HKV][hd] where given (a window layer's prompt chunk: gemma4_fa.cuh).  v_in null: v
/// is k's projection.  grid (H + 2 HKV, T), block hd (256 or 512).
__global__ void k_qkv(const float* q_in, const float* k_in, const float* v_in, const float* qw, const float* kw,
                      float* q_out, Cells c, __half* sk, __half* sv, int H, int HKV, int hd, int n_rot,
                      float theta_scale, const float* ff, const int32_t* pos0, float eps) {
    __shared__ float buf[512];
    const int head = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0 + t;
    const int kind = head < H ? 0 : head < H + HKV ? 1 : 2;   // q, k, v
    const int hh = kind == 0 ? head : kind == 1 ? head - H : head - H - HKV;
    const float* src = kind == 0   ? q_in + ((size_t) t * H + hh) * hd
                       : kind == 1 ? k_in + ((size_t) t * HKV + hh) * hd
                                   : (v_in ? v_in : k_in) + ((size_t) t * HKV + hh) * hd;
    const float v0 = src[i];
    const float r = rsqrtf(block_sum(v0 * v0) / (float) hd + eps);
    float v = v0 * r;
    const size_t at = sk != nullptr ? ((size_t) t * HKV + hh) * hd : c.at(hh, pos, hd);
    if (kind == 2) {
        (sv != nullptr ? sv : c.v)[at + i] = __float2half(v);
        return;
    }
    v *= kind == 0 ? qw[i] : kw[i];
    buf[i] = v;
    __syncthreads();
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        float theta = (float) pos * powf(theta_scale, (float) p);
        if (ff != nullptr) theta /= ff[p];
        const float cs = cosf(theta), sn = sinf(theta);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (kind == 0) q_out[((size_t) t * H + hh) * hd + i] = v;
    else (sk != nullptr ? sk : c.k)[at + i] = __float2half(v);
}

/// Decode attention (flash-decoding): T <= 8 rows at positions *pos0 + t, each seeing the cells [lo_r, p_r] (a full
/// layer: from 0; a window layer: its last `window` positions).  A block takes one chunk of `chunk` cells of one KV
/// head for `np` of its (row, query head) pairs, a warp each (pair i: row i / G, head i % G of the KV head's G = H /
/// HKV), with kDecWarps warps at least (the others only load).  The chunk's K and V go through shared memory in tiles
/// (FP16) in two stages through cp.async, the next tile's copies in flight while one is read, each read once for the
/// block's pairs: a cell's score on 32 / tile lanes (the dims in an order rotated by the lane, so the lanes read
/// distinct banks), then a lane holds HD / 32 of the pair's outputs.  Writes each pair's partial accumulator, max and
/// sum for the chunk (k_attn_merge combines them); a chunk past a row's cells writes nothing for it.  The chunks start
/// at the first row's window (`window` 0: at 0).  grid (n_chunk, HKV, ceil(T G / np)), block 32 max(np, kDecWarps),
/// dynamic shared attn_smem<HD>(np).
template <int HD> __host__ __device__ constexpr int attn_tile() { return HD >= 512 ? 16 : 32; }
template <int HD> __host__ __device__ constexpr size_t attn_stage() {   // a stage's K and V tiles, in bytes
    return (size_t) 2 * attn_tile<HD>() * HD * sizeof(__half);
}
template <int HD> __host__ __device__ constexpr size_t attn_smem(int pairs) {
    return 2 * attn_stage<HD>() + (size_t) pairs * HD * sizeof(float);
}
constexpr int kDecWarps = 4;
template <int HD>
__global__ void __launch_bounds__(512) k_attn_dec(const float* q, Cells c, const int32_t* pos0, int T, int H, int np,
                                                  int window, int chunk, int n_chunk, float* pacc, float* pm,
                                                  float* pl) {
    constexpr int TILE = attn_tile<HD>(), LPC = 32 / TILE, SPAN = HD / 2 / LPC, PER = HD / 32, PIECES = HD / 8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    float* qs = reinterpret_cast<float*>(smem_raw + 2 * attn_stage<HD>());
    const int HKV = (int) gridDim.y, G = H / HKV, n_pairs = T * G;
    const int w = (int) threadIdx.x / 32, lane = (int) threadIdx.x % 32;
    const int kvh = (int) blockIdx.y, pair0 = (int) blockIdx.z * np, pair = pair0 + w;
    const bool live = w < np && pair < n_pairs;
    const int r = live ? pair / G : 0, h = kvh * G + (live ? pair % G : 0);
    const int p_first = *pos0, p_r = p_first + r;
    const int lo = window > 0 ? max(0, p_first - window + 1) : 0;
    const int p_last = p_first + (min(n_pairs, pair0 + np) - 1) / G;   // the block's last row's position
    const int c0 = lo + (int) blockIdx.x * chunk;
    const int end = min(c0 + chunk, p_last + 1);
    if (c0 >= end) return;
    const int my_lo = window > 0 ? max(0, p_r - window + 1) : 0;
    // a tile's K then V into stage `st` (its cells from `base`, up to the chunk's end)
    auto issue = [&](int st, int base) {
        uint4* kd = reinterpret_cast<uint4*>(smem_raw + st * attn_stage<HD>());
        uint4* vd = kd + TILE * PIECES;
        const int n = min(TILE, end - base);
        for (int i = (int) threadIdx.x; i < n * PIECES; i += (int) blockDim.x) {
            const size_t at = c.at(kvh, base + i / PIECES, HD) + (size_t) (i % PIECES) * 8;
            lamina::kernels::cp_async16(kd + i, c.k + at);
            lamina::kernels::cp_async16(vd + i, c.v + at);
        }
    };
    issue(0, c0);
    lamina::kernels::cp_commit();
    float* qw = qs + w * HD;
    if (live)
        for (int d = lane; d < HD; d += 32) qw[d] = q[((size_t) r * H + h) * HD + d];
    float m = -INFINITY, l = 0.f, acc[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) acc[k] = 0.f;
    const float2* q2 = reinterpret_cast<const float2*>(qw);
    const int my_cell = lane % TILE, part = lane / TILE;
    for (int base = c0, st = 0; base < end; base += TILE, st ^= 1) {
        const int n = min(TILE, end - base);
        if (base + TILE < end) issue(st ^ 1, base + TILE);   // (its stage read before the last tile's barrier)
        lamina::kernels::cp_commit();
        lamina::kernels::cp_wait<1>();
        __syncthreads();   // this tile in place (and the queries written)
        if (live) {
            const __half2* k2 = reinterpret_cast<const __half2*>(smem_raw + st * attn_stage<HD>());
            const __half2* v2 = k2 + TILE * HD / 2;
            float s = 0.f;
            if (my_cell < n) {
                const __half2* kr = k2 + my_cell * (HD / 2) + part * SPAN;
                const float2* qr = q2 + part * SPAN;
                for (int i = 0; i < SPAN; ++i) {
                    const int d = (i + lane) & (SPAN - 1);
                    const float2 kv = __half22float2(kr[d]);
                    const float2 qv = qr[d];
                    s += qv.x * kv.x + qv.y * kv.y;
                }
            }
#pragma unroll
            for (int o = TILE; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const int cell = base + my_cell;
            const float sv = lane < TILE && my_cell < n && cell >= my_lo && cell <= p_r ? s : -INFINITY;
            const float mn = fmaxf(m, warp_max(sv));
            const float alpha = mn == -INFINITY ? 1.f : expf(m - mn);
            const float p = sv == -INFINITY ? 0.f : expf(sv - mn);
            l = l * alpha + warp_sum(p);
            m = mn;
#pragma unroll
            for (int k = 0; k < PER; ++k) acc[k] *= alpha;
            for (int j = 0; j < n; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p, j);
                const __half2* vr = v2 + j * (HD / 2) + lane * (PER / 2);
#pragma unroll
                for (int k = 0; k < PER / 2; ++k) {
                    const float2 vv = __half22float2(vr[k]);
                    acc[2 * k] += pj * vv.x;
                    acc[2 * k + 1] += pj * vv.y;
                }
            }
        }
        __syncthreads();   // the tile read: its stage takes the tile after next
    }
    if (!live) return;
    const size_t o = ((size_t) r * H + h) * n_chunk + blockIdx.x;
    float* dst = pacc + o * HD + lane * PER;
#pragma unroll
    for (int k = 0; k < PER; ++k) dst[k] = acc[k];
    if (lane == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}

/// The chunks' partials merged into out [T][H][HD]: grid T H, block HD
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const int32_t* pos0, int H,
                             int window, int chunk, int n_chunk, float* out) {
    const int row = (int) blockIdx.x, t = row / H, d = (int) threadIdx.x, HD = (int) blockDim.x;
    const int p_first = *pos0, p_r = p_first + t;
    const int lo = window > 0 ? max(0, p_first - window + 1) : 0;
    const int nc = min(n_chunk, (p_r - lo) / chunk + 1);
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        if (pm[o] == -INFINITY) continue;
        const float wgt = expf(pm[o] - M);
        num += wgt * pacc[o * HD + d];
        den += wgt * pl[o];
    }
    out[(size_t) row * HD + d] = num / den;
}

/// A row's routing from its E logits in pr (shared, overwritten): softmax over the experts, the top K by probability
/// (the lower id first on a tie), their probabilities normalized (the sum at least 2^-14, ggml's clamp), each times its
/// expert's output scale (dscale, or 1) for the combine, into ids and wts (K each).  Warp 0 alone.
__device__ __forceinline__ void route_pick(float* pr, const float* dscale, int E, int K, int32_t* ids, float* wts) {
    const int lane = (int) threadIdx.x % 32;
    float mx = -INFINITY;
    for (int e = lane; e < E; e += 32) mx = fmaxf(mx, pr[e]);
    mx = warp_max(mx);
    float sum = 0.f;
    for (int e = lane; e < E; e += 32) sum += expf(pr[e] - mx);
    sum = warp_sum(sum);
    for (int e = lane; e < E; e += 32) pr[e] = expf(pr[e] - mx) / sum;
    __syncwarp();
    float picked[kMaxPicks];
    int pid[kMaxPicks];
    float tot = 0.f;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = INT32_MAX;
        for (int e = lane; e < E; e += 32)
            if (pr[e] > bv) {
                bv = pr[e];
                bi = e;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        picked[k] = bv;
        pid[k] = bi;
        tot += bv;
        __syncwarp();
        if (lane == 0) pr[bi] = -INFINITY;
        __syncwarp();
    }
    tot = fmaxf(tot, 6.103515625e-5f);
    if (lane == 0)
        for (int k = 0; k < K; ++k) {
            ids[k] = pid[k];
            wts[k] = picked[k] / tot * (dscale ? dscale[pid[k]] : 1.f);
        }
}

/// The router's logits of T <= kMaxT rows (a decode or verify forward): lg [T][E] = W ri (W [E][n] F32, n a multiple of
/// 4): a warp an expert, its row read once for the rows.  grid ceil(E / warps), block kThreads.
__global__ void k_router_logits(const float* W, const float* ri, int n, int E, int T, float* lg) {
    const int e = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32), lane = (int) threadIdx.x % 32;
    if (e >= E) return;
    const float4* we = reinterpret_cast<const float4*>(W + (size_t) e * n);
    float s[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) s[t] = 0.f;
    for (int i = lane; i < n / 4; i += 32) {
        const float4 w = we[i];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t)
            if (t < T) {
                const float4 x = reinterpret_cast<const float4*>(ri + (size_t) t * n)[i];
                s[t] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t)
        if (t < T) {
            const float v = warp_sum(s[t]);
            if (lane == 0) lg[(size_t) t * E + e] = v;
        }
}

/// The routing of T rows from their logits lg [T][E]: one warp a row
__global__ void k_route_rows(const float* lg, const float* dscale, int E, int K, int32_t* ids, float* wts) {
    __shared__ float pr[kMaxExperts];
    for (int e = (int) threadIdx.x; e < E; e += 32) pr[e] = lg[(size_t) blockIdx.x * E + e];
    __syncwarp();
    route_pick(pr, dscale, E, K, ids + (size_t) blockIdx.x * K, wts + (size_t) blockIdx.x * K);
}

/// A prompt chunk's entries (row t's pick k: entry t K + k) sorted by expert: their counts, then each expert's first
/// sorted row (bounds, E + 1) and the most rows one has, then each entry's sorted row (inv), the entry and its token in
/// that row (dst, src).  The order within an expert follows the atomics; every row's sums are its own.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int E, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int at = 0, mx = 0;
    for (int x = 0; x < E; ++x) {
        bounds[x] = at;
        cur[x] = at;
        at += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[E] = at;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K;
    inv[e] = r;
}

/// out[r] = gelu(gate) * up of rows [2 nf] (gate's nf values, then up's: the fused gate_up's GGUF rows) over `rows`
__global__ void k_geglu_rows(const float* gu, float* out, int64_t rows, int nf) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nf) return;
    const int64_t r = i / nf, j = i % nf;
    out[i] = gu[r * 2 * nf + nf + j] * gelu_tanh(gu[r * 2 * nf + j]);
}

/// y[i] = x row rows[i] rounded to BF16 as ggml rounds it, n values a row: entries' rows gathered for the tensor cores
__global__ void k_gather_bf16(const float* x, const int32_t* rows, uint16_t* y, int64_t n_rows, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_rows * n) y[i] = lamina::kernels::bf16_from_f32(x[(size_t) rows[i / n] * n + i % n]);
}

/// out[t] = the sum over k of entry t K + k's row times wts[t K + k], in pick order: the entry's row of `rows` (map:
/// map[entry], the prompt's rows sorted by expert): one block a row
__global__ void k_combine(const float* rows, const float* wts, const int32_t* map, int K, float* out, int n) {
    const int t = (int) blockIdx.x;
    auto row = [&](int k) {
        const int e = t * K + k;
        return rows + (size_t) (map ? map[e] : e) * n;
    };
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float s = row(0)[i] * wts[(size_t) t * K];
        for (int k = 1; k < K; ++k) s += row(k)[i] * wts[(size_t) t * K + k];
        out[(size_t) t * n + i] = s;
    }
}

/// x = cap * tanh(x / cap) over n values (the head's soft cap; ggml's scale, tanh, scale)
__global__ void k_softcap(float* x, int64_t n, float inv_cap, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] * inv_cap) * cap;
}

/// The drafter's input of T rows: [emb(tok) * scale | h] (n each): one block a row
__global__ void k_draft_in(const float* emb, const float* h, float* out, int n, float scale) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[t * 2 * n + i] = emb[t * n + i] * scale;
        out[t * 2 * n + n + i] = h[t * n + i];
    }
}

}   // namespace g4k
