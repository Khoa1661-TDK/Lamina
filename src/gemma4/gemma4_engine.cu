// src/gemma4/gemma4_engine.cu - the Gemma 4 engine's methods that launch kernels (gemma4_engine.hpp): the forward,
// its layers' parts, the head, the drafter's step.
#include "gemma4_engine.hpp"

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/expert_groups.cuh"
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
#include "gemma4_kernels.cuh"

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

template <int HD>
void attn_launch(const float* q, const g4k::Cells& c, const int32_t* pos0, int T, int H, int HKV, int window,
                 int n_chunk, float* pacc, float* pm, float* pl, float* out, cudaStream_t st) {
    const int G = H / HKV, np = std::min(T * G, attn_pairs<HD>());
    const dim3 grid((unsigned) n_chunk, (unsigned) HKV, (unsigned) ((T * G + np - 1) / np));
    g4k::k_attn_dec<HD>
        <<<grid, 32 * np, g4k::attn_smem<HD>(np), st>>>(q, c, pos0, T, H, np, window, n_chunk, pacc, pm, pl);
    g4k::k_attn_merge<<<T * H, HD, 0, st>>>(pacc, pm, pl, pos0, H, window, n_chunk, out);
}

}   // namespace

void Engine::put_tokens(const int32_t* toks, int T) {
    CK(cudaStreamSynchronize(st));   // (hpin's last copy read)
    hpin[0] = (int32_t) pos;
    std::memcpy(hpin + 1, toks, (size_t) T * 4);
    CK(cudaMemcpyAsync(pos0, hpin, (size_t) (T + 1) * 4, cudaMemcpyHostToDevice, st));
}

void Engine::quant(const float* in, int n, int T) { K::native_quantize_q8_1(in, xq, n, T, st); }

void Engine::mm(const Mat& w, float* out, int T) { K::native_mmvq(w.type, w.d, xq, out, w.n_in, w.n_out, T, st); }

void Engine::attention(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const LayerCells& c = cells[(size_t) li];
    quant(h, (int) g.n_embd, T);
    mm(L.wq, qp, T);
    mm(L.wk, kp, T);
    if (L.wv.d) mm(L.wv, vp, T);
    g4k::k_qkv<<<dim3((unsigned) (L.n_head + 2 * L.n_kv), (unsigned) T), L.hd, 0, st>>>(
        qp, kp, L.wv.d ? vp : nullptr, L.q_norm, L.k_norm, qr, cells_of(c), L.n_head, L.n_kv, L.hd, L.n_rot,
        L.theta_scale, L.full ? m->rope_ff : nullptr, pos0, g.eps);
    const int window = L.full ? 0 : (int) g.n_swa, n_chunk = L.full ? chunks_full : chunks_swa;
    if (L.hd == 512)
        attn_launch<512>(qr, cells_of(c), pos0, T, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
    else attn_launch<256>(qr, cells_of(c), pos0, T, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
    quant(att, L.n_head * L.hd, T);
    mm(L.wo, o, T);
    const bool routed = L.router != nullptr;   // (the experts' input and the router's beside the MLP's)
    g4k::k_post_attn<<<T, kThreads, 0, st>>>(x, o, L.post_attn, L.ffn_norm, h, L.pre_ffw2, routed ? h2 : nullptr,
                                             L.router_scale, routed ? ri : nullptr, (int) g.n_embd, g.eps);
}

void Engine::experts(const Layer& L, int T) {
    const Geometry& g = m->g;
    const int Kp = (int) g.top_k, n_ent = T * Kp;
    g4k::k_router<<<T, kThreads, 0, st>>>(L.router, ri, L.down_scale, (int) g.n_embd, (int) g.n_expert, Kp, ids, ewts);
    K::group_rank<false><<<1, K::kGroupRankEntries, 0, st>>>(ids, n_ent, Kp, nullptr, L.experts, L.stride, grp_ptr,
                                                             grp_start, n_groups, ent_dst, ent_tok);
    quant(h2, (int) g.n_embd, T);
    K::native_expert_grouped(L.gl, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert),
                             n_ent, xq, (int64_t) (g.n_embd / 32) * 36, escr, erows, st);
    g4k::k_combine<<<T, kThreads, 0, st>>>(erows, ewts, Kp, moe, (int) g.n_embd);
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
    g4k::k_layer_end<<<T, kThreads, 0, st>>>(x, mlp, L.post_ffw1, L.router ? moe : nullptr, L.post_ffw2, L.post_ffw,
                                             L.out_scale, w_next, last ? hfin : h, (int) g.n_embd, g.eps);
}

void Engine::layer(int li, int T) {
    const Layer& L = m->layers[(size_t) li];
    attention(L, li, T);
    ffn(L, li, T);
}

void Engine::head(const float* hn, int rows, float* lg, int32_t* pk) {
    const Geometry& g = m->g;
    quant(hn, (int) g.n_embd, rows);
    K::native_mmvq(m->embd.type, m->embd.d, xq, lg, (int) g.n_embd, (int) g.n_vocab, rows, st);
    if (g.softcap > 0) {
        const int64_t n = (int64_t) rows * g.n_vocab;
        g4k::k_softcap<<<grid1(n), kThreads, 0, st>>>(lg, n, 1.0f / g.softcap, g.softcap);
    }
    K::argmax_rows(lg, rows, (int) g.n_vocab, argmax_scratch, pk, st);
}

void Engine::forward_body(int T, int heads) {
    const Geometry& g = m->g;
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, tok, T, g.n_embd, x, st);
    g4k::k_embed_norm<<<T, kThreads, 0, st>>>(x, d_img, map_on ? d_map : nullptr, std::sqrt((float) g.n_embd),
                                              m->layers[0].attn_norm, h, (int) g.n_embd, g.eps);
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
    g4k::k_draft_in<<<1, kThreads, 0, st>>>(d_emb, d_h, d_in, NT, std::sqrt((float) NT));
    quant(d_in, 2 * NT, 1);
    mm(D.pre, d_x, 1);
    for (size_t li = 0; li < D.layers.size(); ++li) {
        const Layer& L = D.layers[li];
        const LayerCells& c = cells[(size_t) D.src[li]];
        g4k::k_rms<<<1, kThreads, 0, st>>>(d_x, N, L.attn_norm, h, N, N, dg.eps);
        quant(h, N, 1);
        mm(L.wq, qp, 1);
        // q alone (no K / V of its own): its rows of k_qkv, at the next position
        g4k::k_qkv<<<dim3((unsigned) L.n_head, 1), L.hd, 0, st>>>(
            qp, nullptr, nullptr, L.q_norm, nullptr, qr, cells_of(c), L.n_head, L.n_kv, L.hd, L.n_rot, L.theta_scale,
            L.full ? m->rope_ff : nullptr, d_pos, dg.eps);
        // its cells: the model's up to the position before (d_pos[1]), a window layer's the window's others
        const int window = L.full ? 0 : (int) dg.n_swa - 1, n_chunk = L.full ? chunks_full : chunks_swa;
        if (L.hd == 512)
            attn_launch<512>(qr, cells_of(c), d_pos + 1, 1, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
        else attn_launch<256>(qr, cells_of(c), d_pos + 1, 1, L.n_head, L.n_kv, window, n_chunk, pacc, pm, pl, att, st);
        quant(att, L.n_head * L.hd, 1);
        mm(L.wo, o, 1);
        g4k::k_post_attn<<<1, kThreads, 0, st>>>(d_x, o, L.post_attn, L.ffn_norm, h, nullptr, nullptr, nullptr, nullptr,
                                                 N, dg.eps);
        quant(h, N, 1);
        mm(L.gate, fg, 1);
        mm(L.up, fu, 1);
        g4k::k_geglu<<<grid1(L.gate.n_out), kThreads, 0, st>>>(fg, fu, fg, L.gate.n_out);
        quant(fg, L.gate.n_out, 1);
        mm(L.down, mlp, 1);
        const bool last = li + 1 == D.layers.size();
        const float* w_next = last ? D.out_norm : D.layers[li + 1].attn_norm;
        g4k::k_layer_end<<<1, kThreads, 0, st>>>(d_x, mlp, nullptr, nullptr, nullptr, L.post_ffw, L.out_scale, w_next,
                                                 last ? d_hn : h, N, dg.eps);
    }
    // the drafter's head (its own embedding) and its next step's state
    quant(d_hn, N, 1);
    K::native_mmvq(D.head.type, D.head.d, xq, d_logits, N, (int) dg.n_vocab, 1, st);
    K::argmax_rows(d_logits, 1, (int) dg.n_vocab, argmax_scratch, d_pick, st);
    mm(D.post, d_h, 1);
}

}   // namespace lamina::gemma4
