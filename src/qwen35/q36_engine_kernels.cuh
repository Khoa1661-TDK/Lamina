// src/qwen35/q36_engine_kernels.cuh - the Qwen3.6 engine's own kernels beside the shared ones: the norms, the MoE
// output's sum, SwiGLU, the GDN's gates, conv and recurrence for a prompt, the attention's preparation (the K/V
// cells' rows), decode and merge, the routed entries' grouping, the argmax and the top probability, the F32
// products and conversions. A part of q36_engine.cu: included there alone, inside an anonymous namespace after the
// using-declarations of what they read (q36_types.hpp's constants among them), so the kernels keep their names.
#pragma once

constexpr int kGemvRows = kThreads / 32;   // the warp-a-row kernels' rows a block of kThreads

__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a row's norm (ldx = ld_out = n), or into
/// a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    if (w == nullptr) return;   // the add alone
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[q36k::kMoeOutMaxK + 1];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigmoid_expf(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
/// `dab` [T][2 HV]: the adapters' deltas of the products, added before the epilogues (null: none).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV, const float* dab) {
    const int o = blockIdx.x * kGemvRows + threadIdx.x / 32;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    float acc = warp_dot_f32((isb ? Wb : Wa) + (size_t) r * n_in, x + (size_t) blockIdx.y * n_in, n_in);
    if (threadIdx.x % 32 != 0) return;
    if (dab != nullptr) acc += dab[(size_t) blockIdx.y * 2 * HV + o];
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigmoid_expf(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu_expf(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int o = blockIdx.x * kGemvRows + threadIdx.x / 32;
    if (o >= n_out) return;
    const float acc = warp_dot_f32(W + (size_t) o * n_in, x + (size_t) blockIdx.y * n_in, n_in);
    if (threadIdx.x % 32 == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + (kGemvRows - 1)) / kGemvRows); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigmoid_expf(beta[i]);
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  Every field null: one session, the rows are its
/// consecutive cells *pos0 + t (the prompt, a verify window, a decode step).
struct RowSel {
    const int32_t* cell = nullptr;    // device [T]
    const int32_t* slot = nullptr;    // device [T]
    const int32_t* delta = nullptr;   // device [T]
    __half* const* kc = nullptr;      // device [n_sessions]: this layer's K / V
                                      // base of each session (FP16 or q8_0 rows)
    __half* const* vc = nullptr;
};

static_assert(kKvQ8Row == q36a::kQ8Row, "the prompt attention reads the same rows");
/// Value i of a q8_0 row, from the lanes of i's warp (each warp a 32-value block)
__device__ __forceinline__ void q8_put(uint8_t* row, int i, float v) {
    float d;
    row[i] = (uint8_t) lamina::kernels::q8_0_code(v, d);
    if ((i & 31) == 0) reinterpret_cast<__half*>(row + 256)[i >> 5] = __float2half(d);
}
/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache (FP16, or q8_0
/// rows with `q8`), the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (mrope_pos).
/// grid (H + HKV, T), block 256 (HD <= 256; 256 with `q8`).
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, __half* kc, __half* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs, bool q8) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? lamina::kernels::mrope_pos(mtab, pos, p) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const float vv = vx[((size_t) t * HKV + kh) * HD + i];
        if (q8) {
            q8_put(reinterpret_cast<uint8_t*>(kc) + ((size_t) kh * ctx + pos) * kKvQ8Row, i, v);
            q8_put(reinterpret_cast<uint8_t*>(vc) + ((size_t) kh * ctx + pos) * kKvQ8Row, i, vv);
        } else {
            kc[((size_t) kh * ctx + pos) * HD + i] = __float2half(v);
            vc[((size_t) kh * ctx + pos) * HD + i] = __float2half(vv);
        }
    }
}

/// Decode attention (flash-decoding) over 256-cell chunks, the query heads of a KV head together: one block per (chunk,
/// KV head, row group), its G = blockDim.x / 32 warps the KV head's query heads, each warp the group's NR rows.  The
/// chunk's K and V (FP16, or q8_0 rows with Q8) are read once, kAttnTile cells at a time, into shared memory as FP32: a
/// warp's lanes score a tile's cells (each lane its cell, the dims in an order rotated by the lane, so no two lanes
/// read one bank), then hold 8 dims each of the rows' accumulators.  Row t sees the cells [0, *pos0 + t] (rows_mode:
/// rs.cell[t] of its session's K / V, one row a block).  Writes the chunk's partial accumulator, max and sum per query
/// row t * H + h (t from t0), which k_attn_merge combines; a chunk past a row's cells writes nothing for it (the merge
/// stops before it). grid (n_chunk, HKV, rows_mode ? rows : 1),
/// block 32 * G, dynamic shared attn_dec_smem(G, NR), HD == 256.
constexpr int kAttnTile = 32;
constexpr size_t attn_dec_smem(int G, int NR) { return (size_t) (G * NR + kAttnTile) * 256 * sizeof(float); }
template <int NR, bool Q8>
__global__ void __launch_bounds__(256) k_attn_dec(const float* q, const __half* kc, const __half* vc,
                                                  const int32_t* pos0, int t0, int H, int ctx, float scale, int n_chunk,
                                                  float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    extern __shared__ float smem[];
    const int G = (int) blockDim.x / 32, w = (int) threadIdx.x / 32, lane = (int) threadIdx.x % 32;
    const int c = blockIdx.x, kvh = blockIdx.y, h = kvh * G + w;
    const int r0 = t0 + (int) blockIdx.z;   // the block's first row (rows_mode: its only one)
    int pos[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) pos[r] = rs.cell ? rs.cell[r0 + r] : *pos0 + r0 + r;
    if (rs.kc) {
        kc = rs.kc[rs.slot[r0]];
        vc = rs.vc[rs.slot[r0]];
    }
    const int p0 = c * kChunkCells;
    const int end = min(p0 + kChunkCells, pos[NR - 1] + 1);   // a later row sees more cells
    if (p0 >= end) return;
    float* qs = smem + w * NR * HD;   // this warp's rows' queries
    float* tile = smem + G * NR * HD;
#pragma unroll
    for (int r = 0; r < NR; ++r)
        for (int d = lane; d < HD; d += 32) qs[r * HD + d] = q[((size_t) (r0 + r) * H + h) * HD + d];
    // FP16: 8 halves (16 bytes) a load, widened into two float4; q8_0: 16 values a load, times their block's scale
    const size_t row = Q8 ? kKvQ8Row : HD * sizeof(__half);
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(kc) + (size_t) kvh * ctx * row;
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(vc) + (size_t) kvh * ctx * row;
    float4* tile4 = reinterpret_cast<float4*>(tile);
    auto widen = [&](const uint8_t* src, int base, int n) {
        if constexpr (Q8) {
            for (int i = threadIdx.x; i < n * HD / 16; i += blockDim.x) {
                const uint8_t* r = src + (size_t) (base + i / (HD / 16)) * kKvQ8Row;
                const int part = i % (HD / 16);
                const uint4 u = *reinterpret_cast<const uint4*>(r + part * 16);
                const float d = __half2float(reinterpret_cast<const __half*>(r + HD)[part >> 1]);
                const int8_t* b = reinterpret_cast<const int8_t*>(&u);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    tile4[4 * i + k] = make_float4(b[4 * k] * d, b[4 * k + 1] * d, b[4 * k + 2] * d, b[4 * k + 3] * d);
            }
        } else {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            for (int i = threadIdx.x; i < n * HD / 8; i += blockDim.x) {
                const uint4 u = s4[(size_t) base * (HD / 8) + i];
                const float2 a = __half22float2(lamina::kernels::half2_from_bits(u.x));
                const float2 b = __half22float2(lamina::kernels::half2_from_bits(u.y));
                const float2 c2 = __half22float2(lamina::kernels::half2_from_bits(u.z));
                const float2 d = __half22float2(lamina::kernels::half2_from_bits(u.w));
                tile4[2 * i] = make_float4(a.x, a.y, b.x, b.y);
                tile4[2 * i + 1] = make_float4(c2.x, c2.y, d.x, d.y);
            }
        }
    };
    float m[NR], l[NR], acc[NR][8];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[r][k] = 0.f;
    }
    for (int base = p0; base < end; base += kAttnTile) {
        const int n = min(kAttnTile, end - base);
        __syncthreads();   // the last tile's V is read (and the queries written)
        widen(kb, base, n);
        __syncthreads();
        float s[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) s[r] = 0.f;
        if (lane < n) {
            const float* kt = tile + lane * HD;
            for (int i = 0; i < HD; ++i) {
                const int d = (i + lane) & (HD - 1);
                const float kv = kt[d];
#pragma unroll
                for (int r = 0; r < NR; ++r) s[r] += qs[r * HD + d] * kv;
            }
        }
        // the tile's scores into each row's running max, sum and accumulator (online softmax)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float sv = lane < n && base + lane <= pos[r] ? s[r] * scale : -INFINITY;
            const float mn = fmaxf(m[r], warp_max(sv));
            const float alpha = mn == -INFINITY ? 1.f : expf(m[r] - mn);
            const float p = sv == -INFINITY ? 0.f : expf(sv - mn);
            l[r] = l[r] * alpha + warp_sum(p);
            m[r] = mn;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[r][k] *= alpha;
            s[r] = p;
        }
        __syncthreads();   // every warp has scored the K tile
        widen(vb, base, n);
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float4 v0 = tile4[j * (HD / 4) + lane * 2], v1 = tile4[j * (HD / 4) + lane * 2 + 1];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const float p = __shfl_sync(0xffffffffu, s[r], j);
                acc[r][0] += p * v0.x;
                acc[r][1] += p * v0.y;
                acc[r][2] += p * v0.z;
                acc[r][3] += p * v0.w;
                acc[r][4] += p * v1.x;
                acc[r][5] += p * v1.y;
                acc[r][6] += p * v1.z;
                acc[r][7] += p * v1.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (p0 > pos[r]) continue;
        const size_t o = (size_t) ((r0 - t0 + r) * H + h) * n_chunk + c;
        float4* dst = reinterpret_cast<float4*>(pacc + o * HD) + lane * 2;
        dst[0] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        dst[1] = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        if (lane == 0) {
            pm[o] = m[r];
            pl[o] = l[r];
        }
    }
}
using AttnDec = void (*)(const float*, const __half*, const __half*, const int32_t*, int, int, int, float, int, float*,
                         float*, float*, RowSel);
// [q8_0 K / V][rows - 1]
constexpr AttnDec kAttnDec[2][8] = {
    {k_attn_dec<1, false>, k_attn_dec<2, false>, k_attn_dec<3, false>, k_attn_dec<4, false>, k_attn_dec<5, false>,
     k_attn_dec<6, false>, k_attn_dec<7, false>, k_attn_dec<8, false>},
    {k_attn_dec<1, true>, k_attn_dec<2, true>, k_attn_dec<3, true>, k_attn_dec<4, true>, k_attn_dec<5, true>,
     k_attn_dec<6, true>, k_attn_dec<7, true>, k_attn_dec<8, true>}};
using FaPrompt = void (*)(const float*, const __half*, const __half*, const float*, float*, int, int, int, int, float,
                          q36a::Parts);
// [q8_0 K / V][query heads a KV head - 1]
constexpr FaPrompt kFaPrompt[2][8] = {
    {q36a::k_fa_prompt<1, false>, q36a::k_fa_prompt<2, false>, q36a::k_fa_prompt<3, false>, q36a::k_fa_prompt<4, false>,
     q36a::k_fa_prompt<5, false>, q36a::k_fa_prompt<6, false>, q36a::k_fa_prompt<7, false>,
     q36a::k_fa_prompt<8, false>},
    {q36a::k_fa_prompt<1, true>, q36a::k_fa_prompt<2, true>, q36a::k_fa_prompt<3, true>, q36a::k_fa_prompt<4, true>,
     q36a::k_fa_prompt<5, true>, q36a::k_fa_prompt<6, true>, q36a::k_fa_prompt<7, true>, q36a::k_fa_prompt<8, true>}};
/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int nc = (npos + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = gated(num / den, gate[gi]);
}

// (the routed entries' grouping per expert, the CPU pool's rows and picture rows: lamina/kernels/expert_groups.cuh)

/// *p = v (a position for the stream's next kernels, without the pinned staging a later chunk would reuse)
__global__ void k_set_i32(int32_t* p, int32_t v) { *p = v; }
/// A draft pick past the head's first n0 rows: a gathered row, its token's id
__global__ void k_pick_tail(int32_t* pick, int n0, const int32_t* ids) {
    if (*pick >= n0) *pick = ids[*pick - n0];
}

/// The probability of the largest of n logits under their softmax, 1 / sum(exp(l - max)): one block (blockDim a
/// multiple of 32, up to 1024)
__global__ void k_pmax(const float* lg, int n, float* out) {
    __shared__ float sm[32], ss[32];
    auto merge = [](float& m, float& s, float m2, float s2) {   // two (max, sum of exp(l - max)) into one
        const float mn = fmaxf(m, m2);
        s = (m == -INFINITY ? 0.f : s * expf(m - mn)) + (m2 == -INFINITY ? 0.f : s2 * expf(m2 - mn));
        m = mn;
    };
    float m = -INFINITY, s = 0.f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) merge(m, s, lg[i], 1.f);
    for (int o = 16; o > 0; o >>= 1)
        merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    const int w = (int) threadIdx.x / 32, l = (int) threadIdx.x % 32;
    if (l == 0) {
        sm[w] = m;
        ss[w] = s;
    }
    __syncthreads();
    if (w != 0) return;
    m = l < (int) blockDim.x / 32 ? sm[l] : -INFINITY;
    s = l < (int) blockDim.x / 32 ? ss[l] : 0.f;
    for (int o = 16; o > 0; o >>= 1)
        merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    if (l == 0) *out = s > 0.f ? 1.f / s : 0.f;
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) {
                v = pv[i];
                id = pi[i];
            }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) {
                v = x[i];
                id = i;
            }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0] == 0x7fffffff ? -1 : bi[0];   // -1: no finite logit (a NaN row)
        else {
            pv[blockIdx.x] = bv[0];
            pi[blockIdx.x] = bi[0];
        }
    }
}

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x;
            As[lk + 1][lr] = a.y;
            As[lk + 2][lr] = a.z;
            As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x;
        Bs[lk + 1][lr] = b.y;
        Bs[lk + 2][lr] = b.z;
        Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - gdn_conv_l2_multi's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A
    // tile's history is the three inputs before its first token (exactly the values the sequential loop carries); tile
    // 0 reads the old history, and, as the only writer, stores the new one: the
    // last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = silu_rn(sum);
        if (qk) {
            y *= rsqrtf(block128_sum(y * y, part) + eps);
            __syncthreads();   // every thread has read `part` before the next token writes it
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The conv history after the first r tokens of a chunk: the last three of (the history before it, its inputs), which
/// is what k_conv_seq carries past token r - 1.  One block per 128 channels; before k_conv_seq, whose tile 0 stores
/// the chunk's own.
__global__ void __launch_bounds__(128) k_conv_hist(const float* hist, const float* qkv, float* out, int C, int r) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    for (int k = 0; k < 3; ++k) {
        const int idx = r - 3 + k;
        out[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : hist[c * 3 + idx + 3];
    }
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after
    // token t + 1's first barrier, off the chain of the recurrence (red_o
    // is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) {
            nsk = ht[h_k * S + qh * S + tid];
            nsq = ht[qh * S + tid];
        }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) {
            sk[par][tid] = nsk;
            sq[par][tid] = nsq;
        }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    y[i] = lamina::kernels::gdn_gated_norm<true>(oc, block128_sum(oc * oc, part), eps, gamma[threadIdx.x], z[i]);
}
