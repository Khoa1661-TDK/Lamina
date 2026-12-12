// src/gemma4/gemma4_engine.cu - the Gemma 4 engine's methods that launch kernels (gemma4_engine.hpp): the forward,
// its layers' parts (a window's and a prompt chunk's), the head, the drafter's step.
#include "gemma4_engine.hpp"

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/fa_tile64.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace lamina::gemma4 {
namespace {
#include "gemma4_fa.cuh"
#include "gemma4_kernels.cuh"

using g4k::kRowThreads;
using g4k::kThreads;

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

g4k::Cells cells_of(const LayerCells& c) { return {c.k, c.v, c.cap, c.ring}; }

/// The (row, head) pairs a decode attention block takes: 16 warps at most, and the shared memory the device gives
template <int HD> int attn_pairs() {
    static const int n = [] {
        int dev = 0, most = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        const int fit = (int) (((size_t) most - g4k::attn_smem<HD>(0)) / (HD * sizeof(float)));
        const int pairs = std::max(1, std::min(16, fit));
        CK(cudaFuncSetAttribute(g4k::k_attn_dec<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) g4k::attn_smem<HD>(pairs)));
        return pairs;
    }();
    return n;
}

/// A decode attention on the tensor cores (gemma4_fa.cuh's k_fa_dec), MT m-tiles a block: its dynamic shared memory
/// allowed on the first launch
template <int HD, int MT>
void dec_launch(const float* q, const g4k::Cells& c, const int32_t* pos0, int T, int H, int HKV, int window, int chunk,
                int n_chunk, float* pacc, float* pm, float* pl, cudaStream_t st) {
    static const bool set = [] {
        CK(cudaFuncSetAttribute(g4fa::k_fa_dec<HD, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) sizeof(g4fa::DecSmem<HD, MT>)));
        return true;
    }();
    (void) set;
    const int rows = T * (H / HKV);
    const dim3 grid((unsigned) n_chunk, (unsigned) HKV, (unsigned) ((rows + 16 * MT - 1) / (16 * MT)));
    g4fa::k_fa_dec<HD, MT><<<grid, g4fa::dec_threads<HD, MT>(), sizeof(g4fa::DecSmem<HD, MT>), st>>>(
        q, g4fa::Src{c.k, c.v, c.cap, c.ring}, pos0, T, H, window, chunk, n_chunk, pacc, pm, pl);
}

/// A decode or verify forward's attention of a layer, its chunks' partials merged into out.  A full layer's 512-wide
/// heads (G = 8 or 16 query heads a KV head, every cell of the context) on the tensor cores in chunks of kChunkCells,
/// its rows in m-tiles of 16 (one, two or four a block as the rows need: four took 64 rows 2.5% sooner than two blocks
/// of two); a window layer's (2 query heads a KV head over 1,024 cells) a warp a row's head (k_attn_dec), which left
/// the m-tiles mostly empty there (the tensor cores' 4.7% slower at 78K tokens), in chunks of kSwaChunkCells (64:
/// 3-5% faster decodes than 256, 32 the same at a short context and 5% slower at 78K with drafts).
template <int HD>
void attn_launch(const float* q, const g4k::Cells& c, const int32_t* pos0, int T, int H, int HKV, int window,
                 int n_chunk, float* pacc, float* pm, float* pl, float* out, cudaStream_t st) {
    const int G = H / HKV, chunk = window > 0 ? kSwaChunkCells : kChunkCells;
    if constexpr (HD == 512) {
        if (T * G <= 16) dec_launch<HD, 1>(q, c, pos0, T, H, HKV, window, chunk, n_chunk, pacc, pm, pl, st);
        else if (T * G <= 32) dec_launch<HD, 2>(q, c, pos0, T, H, HKV, window, chunk, n_chunk, pacc, pm, pl, st);
        else dec_launch<HD, 4>(q, c, pos0, T, H, HKV, window, chunk, n_chunk, pacc, pm, pl, st);
    } else {
        const int np = std::min(T * G, attn_pairs<HD>());
        const dim3 grid((unsigned) n_chunk, (unsigned) HKV, (unsigned) ((T * G + np - 1) / np));
        g4k::k_attn_dec<HD><<<grid, 32 * std::max(np, g4k::kDecWarps), g4k::attn_smem<HD>(np), st>>>(
            q, c, pos0, T, H, np, window, chunk, n_chunk, pacc, pm, pl);
    }
    g4k::k_attn_merge<<<T * H, HD, 0, st>>>(pacc, pm, pl, pos0, H, window, chunk, n_chunk, out);
}

/// A prompt chunk's attention of a layer (gemma4_fa.cuh), `see` its pictures' rows' reach (null: none): the kernel's
/// dynamic shared memory allowed on its first launch
template <int HD, bool PICTURES>
void fa_launch(const float* q, const g4fa::Src& src, float* out, int T, int H, int HKV, int p0, int window,
               const int32_t* see, cudaStream_t st) {
    static const bool set = [] {
        CK(cudaFuncSetAttribute(g4fa::k_fa<HD, PICTURES>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) sizeof(g4fa::Smem<HD>)));
        return true;
    }();
    (void) set;
    const int tt = g4fa::rows<HD>() / (H / HKV);
    g4fa::k_fa<HD, PICTURES>
        <<<dim3((unsigned) ((T + tt - 1) / tt), (unsigned) HKV), g4fa::kThreads, sizeof(g4fa::Smem<HD>), st>>>(
            q, src, out, T, H, p0, window, see);
}

template <int HD>
void fa_launch(const float* q, const g4fa::Src& src, float* out, int T, int H, int HKV, int p0, int window,
               const int32_t* see, cudaStream_t st) {
    if (see != nullptr) fa_launch<HD, true>(q, src, out, T, H, HKV, p0, window, see, st);
    else fa_launch<HD, false>(q, src, out, T, H, HKV, p0, window, see, st);
}

}   // namespace

void Engine::put_tokens(const int32_t* toks, int T) {
    CK(cudaStreamSynchronize(st));   // (hpin's last copy read)
    hpin[0] = (int32_t) pos;
    std::memcpy(hpin + 1, toks, (size_t) T * 4);
    CK(cudaMemcpyAsync(pos0, hpin, (size_t) (T + 1) * 4, cudaMemcpyHostToDevice, st));
}

void Engine::quant(const float* in, int n, int T) {
    if (T > kMaxT) {   // a prompt chunk: mm() makes its image for each format
        px = in;
        pn = n;
        pimg = kNoImage;
    } else if (T == 1) {
        K::native_quantize_q8_1(in, xq, n, 1, st);
    } else {
        K::native_quantize_q8_1_il(in, xq, xil, n, T, st);
    }
}

void Engine::mm(const Mat& w, float* out, int T) {
    if (T <= kMaxT) {
        K::native_mmvq_il(w.type, w.d, xq, xil, out, w.n_in, w.n_out, T, st);
        return;
    }
    const int image = use_mmq ? MMQ::ds_layout(w.type) : kQ81Image;
    const bool fresh = pimg != image;   // the input's image for this format (the formats of one image share it)
    pimg = image;
    if (use_mmq) {
        if (fresh) MMQ::quantize(px, nullptr, mq_x, w.type, pn, pn, T, st);
        mctx->run_dense(w.d, w.type, w.n_out, w.n_in, mq_x, T, out, w.n_out, st);
        return;
    }
    const size_t qb = K::native_q8_1_bytes(w.n_in, 1);   // (the MMVQ's kMaxT rows at a time)
    for (int r0 = 0; r0 < T; r0 += kMaxT) {
        const int nc = std::min(kMaxT, T - r0);
        char* q = static_cast<char*>(xq) + (size_t) r0 * qb;
        if (fresh) K::native_quantize_q8_1(px + (size_t) r0 * pn, q, pn, nc, st);
        K::native_mmvq(w.type, w.d, q, out + (size_t) r0 * w.n_out, w.n_in, w.n_out, nc, st);
    }
}

void Engine::attention(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const LayerCells& c = cells[(size_t) li];
    const bool own = own_cells((size_t) li);   // (else a shared layer: its queries over the cells it reads)
    quant(h, (int) g.n_embd, T);
    mm(L.wq, qp, T);
    if (own) {
        mm(L.wk, kp, T);
        if (L.wv.d) mm(L.wv, vp, T);
    }
    // a prompt chunk's window layer keeps its own K and V apart until the last attention over its cells is done (its
    // ring holds a window's rows past the window, fewer than the chunk's); a forward with a picture's rows is one too
    // (its window layers' rows may see later ones)
    const bool prompt = T > kMaxT || map_on, apart = prompt && !L.full;
    g4k::k_qkv<<<dim3((unsigned) (L.n_head + (own ? 2 * L.n_kv : 0)), (unsigned) T), L.hd, 0, st>>>(
        qp, kp, L.wv.d ? vp : nullptr, L.q_norm, L.k_norm, qr, cells_of(c), apart ? sk : nullptr, apart ? sv : nullptr,
        L.n_head, L.n_kv, L.hd, L.n_rot, L.theta_scale, L.full ? m->rope_ff : nullptr, pos0, g.eps);
    const int window = L.full ? 0 : (int) g.n_swa;
    if (prompt) {
        const g4fa::Src src{c.k, c.v, c.cap, c.ring, apart ? sk : nullptr, apart ? sv : nullptr};
        const int32_t* see = map_on && !L.full && g.pictures_see_ahead() ? d_map + tmax : nullptr;
        if (L.hd == 512) fa_launch<512>(qr, src, att, T, L.n_head, L.n_kv, (int) pos, window, see, st);
        else fa_launch<256>(qr, src, att, T, L.n_head, L.n_kv, (int) pos, window, see, st);
        if (apart && L.last_on_cells) {   // the chunk's last rows into the ring
            const int n = std::min(T, c.ring);
            g4fa::k_ring_put<<<dim3((unsigned) n, (unsigned) L.n_kv), L.hd / 8, 0, st>>>(sk, sv, c.k, c.v, T, n, L.n_kv,
                                                                                         L.hd, c.ring, (int) pos);
        }
    } else {
        const int n_chunk = L.full ? chunks_full : chunks_swa;
        if (L.hd == 512)
            attn_launch<512>(qr, cells_of(c), pos0, T, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
        else attn_launch<256>(qr, cells_of(c), pos0, T, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
    }
    quant(att, L.n_head * L.hd, T);
    mm(L.wo, o, T);
    const bool routed = L.router != nullptr;   // (the experts' input and the router's beside the MLP's)
    g4k::k_post_attn<<<T, kRowThreads, 0, st>>>(x, o, L.post_attn, L.ffn_norm, h, L.pre_ffw2, routed ? h2 : nullptr,
                                                L.router_scale, routed ? ri : nullptr, (int) g.n_embd, g.eps);
}

void Engine::experts(const Layer& L, int T) {
    if (T > kMaxT && use_mmq) {
        experts_mmq(L, T);
        return;
    }
    for (int r0 = 0; r0 < T; r0 += kMaxT) experts_rows(L, r0, std::min(kMaxT, T - r0));
}

void Engine::experts_rows(const Layer& L, int r0, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, Kp = (int) g.top_k, n_ent = T * Kp;
    const size_t at = (size_t) r0 * N;
    const int E = (int) g.n_expert;
    g4k::k_router_logits<<<grid1(E, kThreads / 32), kThreads, 0, st>>>(L.router, ri + at, N, E, T, lg_r);
    g4k::k_route_rows<<<T, 32, 0, st>>>(lg_r, L.down_scale, E, Kp, ids, ewts);
    K::group_rank<false><<<1, K::kGroupRankEntries, 0, st>>>(ids, n_ent, Kp, nullptr, L.experts, L.stride, grp_ptr,
                                                             grp_start, n_groups, ent_dst, ent_tok);
    quant(h2 + at, N, T);
    K::native_expert_grouped(L.gl, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert),
                             n_ent, xq, (int64_t) (N / 32) * 36, escr, erows, st);
    g4k::k_combine<<<T, kRowThreads, 0, st>>>(erows, ewts, nullptr, Kp, moe + at, N);
}

void Engine::experts_mmq(const Layer& L, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k, FE = (int) g.n_ff_exp, n_ent = T * Kp;
    // the router's logits as one product, each row's picks
    K::Gemm32 r;
    r.x = ri;
    r.w = L.router;
    r.y = lg_r;
    r.T = T;
    r.N = E;
    r.K = N;
    K::gemm32(r, gscr, st);
    g4k::k_route_rows<<<T, 32, 0, st>>>(lg_r, L.down_scale, E, Kp, ids, ewts);
    // the entries sorted by expert; the most rows one has and the bounds on the host (MMQ's tiles)
    CK(cudaMemsetAsync(rcnt, 0, (size_t) E * 4, st));
    g4k::k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, n_ent, rcnt);
    g4k::k_route_scan<<<1, 32, 0, st>>>(rcnt, E, rbounds, rcur, rmax);
    g4k::k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
    CK(cudaMemcpyAsync(hroute, rmax, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(hroute + 1, rbounds, ((size_t) E + 1) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    // gate+up of each expert's rows, GEGLU, down into the sorted rows; the combine reads them through rinv
    MMQ::quantize(h2, ent_tok, mq_x, L.gl.gu_type, N, N, n_ent, st);
    MMQ::Product gu;
    gu.w = L.experts;
    gu.type = L.gl.gu_type;
    gu.w_rows = 2 * FE;
    gu.w_cols = N;
    gu.expert_bytes = L.stride;
    gu.n = E;
    gu.xq = mq_x;
    gu.bounds = rbounds;
    gu.bounds_h = hroute + 1;
    gu.ids = ident;
    gu.ids_rows = ident_rows;
    gu.total_rows = n_ent;
    gu.max_rows = hroute[0];
    gu.dst = mq_gu;
    gu.ld_dst = 2 * FE;
    mctx->run(gu, st);
    g4k::k_geglu_rows<<<grid1((int64_t) n_ent * FE), kThreads, 0, st>>>(mq_gu, mq_h, n_ent, FE);
    MMQ::quantize(mq_h, nullptr, mq_hq, L.gl.d_type, FE, FE, n_ent, st);
    MMQ::Product dn = gu;
    dn.w = L.experts + L.gl.down_off;
    dn.type = L.gl.d_type;
    dn.w_rows = N;
    dn.w_cols = FE;
    dn.xq = mq_hq;
    dn.dst = erows;
    dn.ld_dst = N;
    mctx->run(dn, st);
    g4k::k_combine<<<T, kRowThreads, 0, st>>>(erows, ewts, rinv, Kp, moe, N);
}

void Engine::ffn(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    quant(h, (int) g.n_embd, T);
    mm(L.gate, fg, T);
    mm(L.up, fu, T);
    const int64_t nf = (int64_t) L.gate.n_out * T;
    g4k::k_geglu<<<grid1(nf), kThreads, 0, st>>>(fg, fu, fg, nf);
    quant(fg, L.gate.n_out, T);
    mm(L.down, mlp, T);
    if (L.router) experts(L, T);
    const bool last = li + 1 == (int) m->layers.size();
    const float* w_next = last ? m->out_norm : m->layers[(size_t) li + 1].attn_norm;
    float* h_next = last ? hfin : h;
    const bool ple = L.ple_gate.d != nullptr;   // (its block after the MLP's residual, the layer's scale after it)
    g4k::k_layer_end<<<T, kRowThreads, 0, st>>>(x, mlp, L.post_ffw1, L.router ? moe : nullptr, L.post_ffw2, L.post_ffw,
                                                ple ? 1.f : L.out_scale, ple ? nullptr : w_next, h_next, (int) g.n_embd,
                                                g.eps);
    if (!ple) return;
    const int P = (int) g.n_ple;
    quant(x, (int) g.n_embd, T);
    mm(L.ple_gate, fg, T);
    g4k::k_ple_gate<<<grid1((int64_t) T * P), kThreads, 0, st>>>(fg, ple_in, li, (int) g.n_layers, P, (int64_t) T * P);
    quant(fg, P, T);
    mm(L.ple_proj, mlp, T);
    g4k::k_layer_end<<<T, kRowThreads, 0, st>>>(x, mlp, nullptr, nullptr, nullptr, L.ple_norm, L.out_scale, w_next,
                                                h_next, (int) g.n_embd, g.eps);
}

void Engine::ple_inputs(int T) {
    const Geometry& g = m->g;
    const int P = (int) g.n_ple, NL = (int) g.n_layers;
    const int32_t* toks = tok;
    if (map_on) {
        g4k::k_ple_tokens<<<grid1(T), kThreads, 0, st>>>(tok, d_map, ple_tok, T);
        toks = ple_tok;
    }
    K::iq_embed_rows(m->ple.type, m->ple.d, m->ple_row, g.n_vocab, toks, T, (int64_t) P * NL, ple_in, st);
    quant(x, (int) g.n_embd, T);
    mm(m->ple_model, fg, T);
    // llama.cpp's scales (src/models/gemma4.cpp): the projection's 1 / sqrt(n_embd), the table's sqrt(P), the sum's
    // 1 / sqrt(2)
    g4k::k_ple_in<<<dim3((unsigned) T, (unsigned) NL), kThreads, 0, st>>>(
        fg, ple_in, m->ple_model_norm, P, 1.0f / std::sqrt((float) g.n_embd), std::sqrt((float) P),
        1.0f / std::sqrt(2.0f), g.eps);
}

void Engine::layer(int li, int T) {
    const Layer& L = m->layers[(size_t) li];
    attention(L, li, T);
    ffn(L, li, T);
}

void Engine::head(const float* hn, int rows, float* lg, int32_t* pk) {
    const Geometry& g = m->g;
    quant(hn, (int) g.n_embd, rows);
    K::native_mmvq_il(m->embd.type, m->embd.d, xq, xil, lg, (int) g.n_embd, (int) g.n_vocab, rows, st);
    if (g.softcap > 0) {
        const int64_t n = (int64_t) rows * g.n_vocab;
        g4k::k_softcap<<<grid1(n), kThreads, 0, st>>>(lg, n, 1.0f / g.softcap, g.softcap);
    }
    K::argmax_rows(lg, rows, (int) g.n_vocab, argmax_scratch, pk, st);
}

void Engine::forward_body(int T, int heads) {
    const Geometry& g = m->g;
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, tok, T, g.n_embd, x, st);
    g4k::k_embed_norm<<<T, kRowThreads, 0, st>>>(x, d_img, map_on ? d_map : nullptr, std::sqrt((float) g.n_embd),
                                                 m->layers[0].attn_norm, h, (int) g.n_embd, g.eps);
    if (m->ple.d != nullptr) ple_inputs(T);
    for (int li = 0; li < (int) m->layers.size(); ++li) layer(li, T);
    // the last row's normed hidden: the drafter's seed
    CK(cudaMemcpyAsync(hlast, hfin + (size_t) (T - 1) * g.n_embd, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
    if (heads > 0) head(hfin + (size_t) (T - heads) * g.n_embd, heads, logits, pick);
}

void Engine::forward(int T, int heads) {
    // graphs for the decode and verify windows (every row's logits), eagerly otherwise
    if (use_graphs && !map_on && heads == T) {
        cudaGraphExec_t& gr = gx[T];
        if (!gr) gr = lamina::core::graph_capture(st, [&] { forward_body(T, heads); });
        CK(cudaGraphLaunch(gr, st));
        return;
    }
    forward_body(T, heads);
}

void Engine::draft_step() {
    const Drafter& D = m->drafter;
    const Geometry& g = m->g;
    const DraftGeometry& dg = D.g;
    const int N = (int) dg.n_embd, NT = (int) g.n_embd;
    // [embedding(tok) * sqrt(n_target) | h] -> pre_projection
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, d_pick, 1, g.n_embd, d_emb, st);
    g4k::k_draft_in<<<1, kRowThreads, 0, st>>>(d_emb, d_h, d_in, NT, std::sqrt((float) NT));
    quant(d_in, 2 * NT, 1);
    mm(D.pre, d_x, 1);
    for (size_t li = 0; li < D.layers.size(); ++li) {
        const Layer& L = D.layers[li];
        const LayerCells& c = cells[(size_t) D.src[li]];
        g4k::k_rms<<<1, kRowThreads, 0, st>>>(d_x, N, L.attn_norm, h, N, N, dg.eps);
        quant(h, N, 1);
        mm(L.wq, qp, 1);
        // q alone (no K / V of its own): its rows of k_qkv, at the next position
        g4k::k_qkv<<<dim3((unsigned) L.n_head, 1), L.hd, 0, st>>>(
            qp, nullptr, nullptr, L.q_norm, nullptr, qr, cells_of(c), nullptr, nullptr, L.n_head, L.n_kv, L.hd, L.n_rot,
            L.theta_scale, L.full ? m->rope_ff : nullptr, d_pos, dg.eps);
        // its cells: the model's up to the position before (d_pos[1]), a window layer's the window's others
        const int window = L.full ? 0 : (int) dg.n_swa - 1, n_chunk = L.full ? chunks_full : chunks_swa;
        if (L.hd == 512)
            attn_launch<512>(qr, cells_of(c), d_pos + 1, 1, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
        else attn_launch<256>(qr, cells_of(c), d_pos + 1, 1, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
        quant(att, L.n_head * L.hd, 1);
        mm(L.wo, o, 1);
        g4k::k_post_attn<<<1, kRowThreads, 0, st>>>(d_x, o, L.post_attn, L.ffn_norm, h, nullptr, nullptr, nullptr,
                                                    nullptr, N, dg.eps);
        quant(h, N, 1);
        mm(L.gate, fg, 1);
        mm(L.up, fu, 1);
        g4k::k_geglu<<<grid1(L.gate.n_out), kThreads, 0, st>>>(fg, fu, fg, L.gate.n_out);
        quant(fg, L.gate.n_out, 1);
        mm(L.down, mlp, 1);
        const bool last = li + 1 == D.layers.size();
        const float* w_next = last ? D.out_norm : D.layers[li + 1].attn_norm;
        g4k::k_layer_end<<<1, kRowThreads, 0, st>>>(d_x, mlp, nullptr, nullptr, nullptr, L.post_ffw, L.out_scale,
                                                    w_next, last ? d_hn : h, N, dg.eps);
    }
    // the drafter's head (its own embedding) and its next step's state
    quant(d_hn, N, 1);
    K::native_mmvq(D.head.type, D.head.d, xq, d_logits, N, (int) dg.n_vocab, 1, st);
    K::argmax_rows(d_logits, 1, (int) dg.n_vocab, argmax_scratch, d_pick, st);
    mm(D.post, d_h, 1);
}

}   // namespace lamina::gemma4
