// src/hy4/hy4_engine.cu - the Hy4-flash engine's methods that launch kernels (hy4_engine.hpp): a forward's layers
// on the GPU (the streams, Engram's rows, the attention and the indexer, the MoE's GPU part), the drafters' passes,
// the slots' tables, the tiers' doorbells; the prompt path's chunk; the kernels: hy4_kernels.cuh, hy4_prompt.cuh.
#include "hy4_engine.hpp"
#include "hy4_kernels.cuh"
#include "hy4_prompt.cuh"

namespace lamina::hy4 {

void Engine::attention_smem() {
    CK(cudaFuncSetAttribute(hy4p::k_attn_dec<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(hy4p::AttnSmem)));
    CK(cudaFuncSetAttribute(hy4p::k_attn_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(hy4p::AttnSmem)));
}

void Engine::enqueue_segment(int s, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, hc = (int) g.hc;
    size_t li = 0;
    if (s == 0) {
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, g.n_vocab, tok_d, T, N, emb, st);
        if (vision) lamina::kernels::put_rows<<<T, hy4k::kThreads, 0, st>>>(emb, img_rows_d, img_slot_d, N);
        hy4k::k_streams_init<<<T, hy4k::kThreads, 0, st>>>(emb, X, hc, N);
        hy4k::k_swa_cells<<<T, hy4k::kThreads, 0, st>>>(pos_d, (int) g.n_swa, (int) ring, cells_swa, n_swa);
        ph(0);
    } else {
        const int lm = moe_layers[(size_t) s - 1];
        moe_end(m->layers[(size_t) lm], T);
        ph(11);
        li = (size_t) lm + 1;
    }
    for (; li < m->layers.size(); ++li) {
        Layer& l = m->layers[li];
        front(l, T);
        if (!l.dense) {
            moe_front(l, T);
            return;
        }
        dense_ffn(l, T);
        ph(12);
    }
    // the head: the streams reduced, output_norm, the BF16 head
    hc_pre(m->ohc_fn, m->ohc_scale, m->ohc_base, hc, 0.f, nullptr, m->out_norm, T);
    K::bf16_gemv_fp32_mmvf_multi(xn, m->head, logits, N, g.n_vocab, T, st);
    if (hring) hy4k::k_ring_store<<<T, hy4k::kThreads, 0, st>>>(xn, hring, pos_d, kHRing, N);
}

void Engine::front(Layer& l, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, hc = (int) g.hc;
    if (l.eng >= 0) {
        const int eh = (int) g.eng_heads(), ed = (int) g.eng_dim;
        hy4k::k_engram_rows<<<dim3(eh, T), 128, 0, st>>>(eraw + (size_t) l.eng * T * eh * ed, l.e_lnorm, evalid, erows,
                                                         eh, ed, kEngramEps);
        quant(erows, T, (int64_t) eh * ed, erq);
        mmvq(l.e_kv, erq, ekv, T);
        hy4k::k_engram_mix<<<T, hy4k::kThreads, 0, st>>>(X, ekv, l.e_kv_b, l.e_gate, l.e_gamma, l.e_hcs, evalid, hc, N,
                                                         kEngramEps);
        ph(1);
    }
    const bool xq_made = hc_pre(l.hca_fn, l.hca_scale, l.hca_base, 2 * hc, g.hc_mag, post, l.attn_norm, T, true);
    ph(2);
    const bool post_fused = fuse && trace < 3;
    attend(l, T, xq_made, post_fused);
    if (post_fused)   // the post-attention norm and iHC's post in one
        hy4k::k_rms_post<<<dim3(blocks(N), T), hy4k::kThreads, 0, st>>>(y, nullptr, l.post_attn, X, post, hc, N, g.eps);
    else hc_post(T);
    if (!hc_pre(l.hcf_fn, l.hcf_scale, l.hcf_base, 2 * hc, g.hc_mag, post, l.ffn_norm, T, true)) quant(xn, T, N, xq);
    ph(2);
}

void Engine::attend(Layer& l, int T, bool xq_made, bool post_fused) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, H = l.H;
    const bool fz = fuse && trace < 3;
    if (!xq_made) quant(xn, T, N, xq);
    // branches: sb1 kv_a and the cell; sb2 the gate, then (a sparse layer) the indexer once qrq is made; st q_a ..
    // k_b; joined before the attention
    const bool br = br_on();
    cudaStream_t s1 = br ? sb1 : st, s2 = br ? sb2 : st;
    if (br) fork(sb1, sb2);
    mmvq(l.kv_a, xq, kva, T, s1);
    (l.kv_q8 ? hy4k::k_kv_store<true> : hy4k::k_kv_store<false>) <<<T, hy4k::kThreads, 0, s1>>>(
        kva, l.kv_a_norm, l.kv, pos_d, l.swa ? (int) ring : 0, 0, l.theta, g.eps, mr);
    mmvq(l.gate, xq, gt, T, s2);
    mmvq(l.q_a, xq, qa, T);
    if (fz && g.q_lora % 256 == 0) {
        hy4k::k_rms_q<<<T, hy4k::kThreads, 0, st>>>(qa, (int) g.q_lora, l.q_a_norm,
                                                    reinterpret_cast<K::BlockQ8_1*>(qrq), (int) g.q_lora, g.eps);
    } else {
        hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(qa, (int) g.q_lora, l.q_a_norm, qa, (int) g.q_lora, (int) g.q_lora,
                                                  g.eps);
        quant(qa, T, g.q_lora, qrq);
    }
    const int32_t* cells = cells_swa;
    const int32_t* counts = n_swa;
    int ld = (int) g.n_swa;
    if (l.ext_cells) {   // a DFly layer
        cells = l.ext_cells;
        counts = l.ext_n;
        ld = l.ext_ld;
    } else if (!l.swa) {
        if (br) {   // the indexer reads qrq
            CK(cudaEventRecord(ev_q, st));
            CK(cudaStreamWaitEvent(s2, ev_q, 0));
        }
        indexer(l, T, s2);
        cells = cells_sel;
        counts = n_sel;
        ld = (int) g.idx_top_k;
        if (const int sl = m->dfly.on ? dfly_slot(l.il) : -1; sl >= 0) {   // a layer DFly reads: its picks kept
            CK(cudaMemcpyAsync(snap_cells + (size_t) sl * kMaxT * g.idx_top_k, cells_sel, (size_t) T * g.idx_top_k * 4,
                               cudaMemcpyDeviceToDevice, s2));
            CK(cudaMemcpyAsync(snap_n + (size_t) sl * kMaxT, n_sel, (size_t) T * 4, cudaMemcpyDeviceToDevice, s2));
        }
        ph(5);
    }
    mmvq(l.q_b, qrq, q, T);
    ph(3);
    if (fz && g.nope() % 32 == 0 && g.n_rot <= 64) {
        hy4k::k_qsplit_rope_q<<<dim3(H, T), hy4k::kThreads, 0, st>>>(q, reinterpret_cast<K::BlockQ8_1*>(qnq), qabs, H,
                                                                     (int) g.k_head, (int) g.nope(), (int) g.n_rot,
                                                                     pos_d, l.theta, mr);
    } else {
        hy4k::k_q_split<<<dim3(H, T), hy4k::kThreads, 0, st>>>(q, qnope, qabs, H, (int) g.k_head, (int) g.nope());
        hy4k::k_rope_norm<<<dim3(H, T), 32, 0, st>>>(qabs, H, hy4k::kKvRow, hy4k::kLatent, (int) g.n_rot, pos_d, 0,
                                                     l.theta, mr);
        quant(qnope, (int64_t) T * H, g.nope(), qnq);
    }
    hy4k::k_head_q8_0_w2<<<(unsigned) ((H * hy4k::kLatent + (2 * hy4k::kRowWarps - 1)) / (2 * hy4k::kRowWarps)),
                           hy4k::kThreads, 0, st>>>(l.k_b.d, qnq, qabs, H, (int) g.nope(), hy4k::kLatent,
                                                    H * hy4k::kKvRow, hy4k::kKvRow, T);
    if (br) join(sb1, sb2);
    ph(4);
    if (H % hy4p::kQRows == 0) {   // on the tensor cores, the cells in splits of `per`
        const int per = std::max(64, (ld / 16 + 31) / 32 * 32), n_split = (ld + per - 1) / per;
        (l.kv_q8 ? hy4p::k_attn_dec<true>
                 : hy4p::k_attn_dec<
                       false>) <<<dim3(n_split, H / hy4p::kQRows, T), hy4p::kAttnThreads, sizeof(hy4p::AttnSmem), st>>>(
            qabs, l.kv, cells, counts, ld, H, per, 1.0f / sqrtf((float) g.k_head), part, n_split);
        if (fz)
            hy4k::k_mla_merge<true>
                <<<dim3(H, T), 128, 0, st>>>(part, l.sinks, reinterpret_cast<K::BlockQ8_1*>(attq), H, n_split);
        else hy4k::k_mla_merge<false><<<dim3(H, T), 128, 0, st>>>(part, l.sinks, att, H, n_split);
    } else {
        const int n_chunks = (ld + hy4k::kAttnChunk - 1) / hy4k::kAttnChunk;
        const size_t smem = (size_t) hy4k::kAttnChunk * hy4k::kKvRowPad * sizeof(__half);
        (l.kv_q8 ? hy4k::k_mla_chunk<true>
                 : hy4k::k_mla_chunk<false>) <<<dim3(n_chunks, T), hy4k::kThreads, smem, st>>>(
            qabs, l.kv, cells, counts, ld, H, 1.0f / sqrtf((float) g.k_head), part, n_chunks);
        hy4k::k_mla_merge<false><<<dim3(H, T), 128, 0, st>>>(part, l.sinks, att, H, n_chunks);
    }
    ph(6);
    if (!fz || H % hy4p::kQRows != 0) quant(att, (int64_t) T * H, hy4k::kLatent, attq);
    hy4k::k_head_q8_0_w2<<<(unsigned) ((H * g.v_head + (2 * hy4k::kRowWarps - 1)) / (2 * hy4k::kRowWarps)),
                           hy4k::kThreads, 0, st>>>(l.v_b.d, attq, o, H, hy4k::kLatent, (int) g.v_head,
                                                    H * (int) g.v_head, (int) g.v_head, T);
    if (fz && (H * g.v_head) % 32 == 0) {
        hy4k::k_gate_mul_q<<<blocks((int64_t) T * H * g.v_head), hy4k::kThreads, 0, st>>>(
            o, gt, reinterpret_cast<K::BlockQ8_1*>(oq), (int64_t) T * H * g.v_head);
    } else {
        hy4k::k_gate_mul<<<blocks((int64_t) T * H * g.v_head), hy4k::kThreads, 0, st>>>(o, gt,
                                                                                        (int64_t) T * H * g.v_head);
        quant(o, T, (int64_t) H * g.v_head, oq);
    }
    mmvq(l.wo, oq, y, T);
    if (!post_fused) hy4k::k_rms_inplace<<<T, hy4k::kThreads, 0, st>>>(y, l.post_attn, N, g.eps);
    ph(7);
}

void Engine::indexer(Layer& l, int T, cudaStream_t is) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, ih = (int) g.idx_heads, idd = (int) g.idx_dim, pool_n = (int) g.idx_pool;
    mmvq(l.iq_b, qrq, iq, T, is);
    hy4k::k_rope_norm<<<dim3(ih, T), 32, 0, is>>>(iq, ih, idd, idd - (int) g.n_rot, (int) g.n_rot, pos_d, 0, l.theta,
                                                  mr);
    mmvq(l.ik, xq, ik, T, is);
    hy4k::k_rms<<<T, 128, 0, is>>>(ik, idd, l.ik_norm, ik, idd, idd, g.eps);
    quant(ik, T, idd, ikq, is);
    mmvq(l.icv, ikq, ivg, T, is);
    mmvq(l.icg, ikq, ivg + (size_t) kMaxT * idd, T, is);
    hy4k::k_tail_store<<<T, 128, 0, is>>>(ivg, ivg + (size_t) kMaxT * idd, l.tail, pos_d, kTail, idd);
    hy4k::k_pool_rows<<<T, 128, 0, is>>>(l.tail, kTail, idd, pool_n, l.ape, l.ipool_norm, g.eps, l.theta, (int) g.n_rot,
                                         pos_d, l.pooled, mr);
    const int reach = (int) (g.idx_top_k / pool_n - (g.idx_tail ? 1 : 0));
    hy4k::k_gemv_f32<<<dim3((unsigned) ((ih + (hy4k::kGemvRows - 1)) / hy4k::kGemvRows), T), hy4k::kThreads, 0, is>>>(
        l.iproj, xn, iw, N, ih, 1.0f / sqrtf((float) (idd * ih)));
    const size_t smem = ((size_t) ih * idd + ih) * sizeof(float);
    hy4k::k_index_scores_pos<<<dim3(kScoreBlocks, T), hy4k::kThreads, smem, is>>>(
        iq, iw, l.pooled, pos_d, pool_n, reach, ih, idd, scores, (int) (ctx / pool_n));
    hy4k::k_select_cells<<<T, hy4k::kSelectThreads, 0, is>>>(scores, (int) (ctx / pool_n), pos_d, pool_n, reach,
                                                             cells_sel, (int) g.idx_top_k, n_sel);
}

void Engine::dense_ffn(Layer& l, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    mmvq(l.f_gate, xq, fg, T);
    mmvq(l.f_up, xq, fu, T);
    hy4k::k_swiglu<<<blocks((int64_t) T * g.n_ff), hy4k::kThreads, 0, st>>>(fg, fu, fh, (int64_t) T * g.n_ff);
    quant(fh, T, g.n_ff, hq);
    mmvq(l.f_down, hq, y, T);
    hy4k::k_rms_inplace<<<T, hy4k::kThreads, 0, st>>>(y, l.post_ffw, N, g.eps);
    hc_post(T);
}

void Engine::moe_front(Layer& l, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kk = (int) g.top_k, Ld = (int) g.n_latent, F = (int) g.n_ff_exp;
    const bool br = br_on();
    cudaStream_t s1 = br ? sb1 : st;
    if (br) fork(sb1);   // the router and its picks beside routed_down
    hy4k::k_gemv_f32<<<dim3((unsigned) ((E + (hy4k::kGemvRows - 1)) / hy4k::kGemvRows), T), hy4k::kThreads, 0, s1>>>(
        l.router, xn, logits_r, N, E, 1.f);
    if (E <= 32 * hy4k::kRoutePer && Kk <= 32)   // (a pick a lane)
        hy4k::k_route_w<<<(unsigned) ((T + (hy4k::kRowWarps - 1)) / hy4k::kRowWarps), hy4k::kThreads, 0, s1>>>(
            logits_r, l.bias, E, Kk, g.w_norm, g.w_scale, T, ids, wts);
    else
        hy4k::k_route<<<T, std::max(32, ((E + 31) / 32) * 32), 0, s1>>>(logits_r, l.bias, E, Kk, g.w_norm, g.w_scale,
                                                                        ids, wts);
    mmvq(l.r_down, xq, rin, T);
    if (br) join(sb1);
    CK(cudaMemcpyAsync(h_rin, rin, (size_t) T * Ld * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_ids, ids, (size_t) T * Kk * 4, cudaMemcpyDeviceToHost, st));
    // a graph's node the host waits on; launched (no graphs, the MTP block's event) a plain record
    if (ev_moe == ev && use_graphs) CK(cudaEventRecordWithFlags(ev, st, cudaEventRecordExternal));
    else CK(cudaEventRecord(ev_moe, st));
    ph(8);
    if (!l.held.empty() && l.held[0].n > 0) {
        quant(rin, T, Ld, rinq);
        group_slots(ids, T * Kk, Kk, E, l.held[0].slot_of_d, l.held[0].slots, l.stride, grp_ptr, grp_start, n_groups,
                    ent_dst, ent_tok, st);
        K::native_expert_grouped(l.gl, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>((int64_t) T * Kk, E), (int64_t) T * Kk, rinq,
                                 (int64_t) (Ld / 32) * kQ8_1Bytes, escr, parts, st);
        ph(9);
    }
    mmvq(l.s_gate, xq, sg, T);
    mmvq(l.s_up, xq, su, T);
    hy4k::k_swiglu<<<blocks((int64_t) T * F), hy4k::kThreads, 0, st>>>(sg, su, sh, (int64_t) T * F);
    quant(sh, T, F, hq);
    mmvq(l.s_down, hq, sy, T);
    ph(10);
}

void Engine::moe_end(Layer& l, int T) {
    const bool post_fused = fuse && trace < 3;
    moe_out(l, T, post_fused);
    if (post_fused)   // y + the shared expert's, the FFN's norm and iHC's post in one
        hy4k::k_rms_post<<<dim3(blocks(m->g.n_embd), T), hy4k::kThreads, 0, st>>>(
            y, sy, l.post_ffw, X, post, (int) m->g.hc, (int) m->g.n_embd, m->g.eps);
    else hc_post(T);
}

bool Engine::hc_pre(const float* fn, const float* scale, const float* base, int m_mix, float mag, float* post_out,
                    const float* wn, int T, bool with_q) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, hc = (int) g.hc;
    const bool fq = with_q && fuse_pre && wn != nullptr && N % 256 == 0;
    hy4k::k_hc_pre1<<<dim3(hy4k::kHcSlices, T), hy4k::kThreads, 0, st>>>(X, fn, hc * N, m_mix, hc_part);
    hy4k::k_hc_pre2<<<T, hy4k::kThreads, 0, st>>>(X, hc_part, scale, base, hc, N, m_mix, g.eps, g.hc_eps, mag, post_out,
                                                  xh, wn, xn, g.eps, fq ? (void*) xq : nullptr);
    return fq;
}

void Engine::group_slots(const int32_t* ids_, int n_ent, int K_, int E_, const int32_t* slot_of, const uint8_t* slots,
                         size_t stride, unsigned long long* gptr, int32_t* gstart, int32_t* ngroups, int32_t* edst,
                         int32_t* etok, cudaStream_t s_) {
    if (E_ <= K::kGroupScanExperts && n_ent <= K::kGroupScanEntries)
        lamina::kernels::group_scan<true><<<1, K::kGroupScanExperts, 0, s_>>>(
            ids_, n_ent, K_, E_, slot_of, slots, stride, gptr, gstart, ngroups, edst, etok);
    else
        lamina::kernels::group_serial<1024, true><<<1, K::kGroupScanExperts, 0, s_>>>(
            ids_, n_ent, K_, E_, slot_of, slots, stride, gptr, gstart, ngroups, edst, etok);
}

void Engine::hc_post(int T) {
    const int N = (int) m->g.n_embd;
    hy4k::k_hc_post<<<dim3(blocks(N), T), hy4k::kThreads, 0, st>>>(X, y, post, (int) m->g.hc, N);
}

void Engine::moe_out(Layer& l, int T, bool post_fused) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, Kk = (int) g.top_k, Ld = (int) g.n_latent;
    if (fuse && trace < 3 && Ld % 256 == 0) {
        hy4k::k_moe_end_q<<<dim3((unsigned) (Ld / hy4k::kThreads), T), hy4k::kThreads, 0, st>>>(
            parts, h_out_d, h_miss_d, wts, reinterpret_cast<K::BlockQ8_1*>(moeq), Kk, Ld);
    } else {
        lamina::kernels::merge_cpu_rows<<<T * Kk, hy4k::kThreads, 0, st>>>(parts, h_out_d, h_miss_d, Ld);
        hy4k::k_moe_sum<<<dim3(blocks(Ld), T), hy4k::kThreads, 0, st>>>(parts, wts, moe, Kk, Ld);
        quant(moe, T, Ld, moeq);
    }
    mmvq(l.r_up, moeq, y, T);
    if (post_fused) return;
    hy4k::k_add<<<blocks((int64_t) T * N), hy4k::kThreads, 0, st>>>(y, sy, (int64_t) T * N);
    hy4k::k_rms_inplace<<<T, hy4k::kThreads, 0, st>>>(y, l.post_ffw, N, g.eps);
}

void Engine::mtp_forward(const int32_t* toks, const int32_t* src, int T, int64_t p0, bool head) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    Layer& l = m->mtp;
    ensure(p0 + T);
    for (int t = 0; t < T; ++t) {
        h_tok[t] = toks[t];
        h_pos[t] = (int32_t) (p0 + t);
        h_src[t] = src[t];
    }
    CK(cudaMemcpyAsync(tok_d, h_tok, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(pos_d, h_pos, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(mtp_src, h_src, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    hy4k::k_gather_states<<<T, hy4k::kThreads, 0, st>>>(hring, mtp_h, mtp_src, mtp_hs, N);
    K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, g.n_vocab, tok_d, T, N, emb, st);
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(emb, N, m->mtp_enorm, mtp_cat, 2 * N, N, g.eps);
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(mtp_hs, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, g.eps);
    quant(mtp_cat, T, 2 * N, mtp_catq);
    mmvq(m->eh_proj, mtp_catq, mtp_x, T);
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(mtp_x, N, l.attn_norm, xn, N, N, g.eps);
    attend(l, T);
    if (!head) return;
    // the last row on: the residual, the FFN, the head
    float* xl = mtp_x + (size_t) (T - 1) * N;
    hy4k::k_add<<<blocks(N), hy4k::kThreads, 0, st>>>(xl, y + (size_t) (T - 1) * N, N);
    hy4k::k_rms<<<1, hy4k::kThreads, 0, st>>>(xl, N, l.ffn_norm, xn, N, N, g.eps);
    quant(xn, 1, N, xq);
    ev_moe = ev_mtp;
    moe_front(l, 1);
    cpu_part(l, 1);
    ev_moe = ev;
    moe_out(l, 1);
    hy4k::k_add<<<blocks(N), hy4k::kThreads, 0, st>>>(xl, y, N);
    hy4k::k_rms<<<1, hy4k::kThreads, 0, st>>>(xl, N, m->mtp_shnorm, mtp_h, N, N, g.eps);
    K::bf16_gemv_fp32_mmvf_multi(mtp_h, m->head, mtp_lg, N, g.n_vocab, 1, st);
}

void Engine::dfly_block(int W, bool dump) {
    const auto& g = m->g;
    const auto& d = m->dfly;
    const int N = (int) g.n_embd;
    for (size_t i = 0; i < d.layers.size(); ++i)
        hy4k::k_dfly_cells_d<<<W, hy4k::kThreads, 0, st>>>(
            snap_cells, snap_n, dfly_prm_d, (int) i, kMaxT, (int) g.idx_top_k,
            dfly_cells + i * d.width * (size_t) dfly_ld, dfly_n + i * d.width, dfly_ld);
    // the block's rows; row 0 += gate * eh_proj([enorm(row 0) | hnorm(the trunk's state of anchor - 1)])
    K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, g.n_vocab, tok_d, W, N, dfly_h, st);
    if (dump) {
        dfly_dump_emb.resize((size_t) W * N);
        CK(cudaMemcpyAsync(dfly_dump_emb.data(), dfly_h, dfly_dump_emb.size() * 4, cudaMemcpyDeviceToHost, st));
    }
    hy4k::k_rms<<<1, hy4k::kThreads, 0, st>>>(dfly_h, N, d.enorm, dfly_cat, 2 * N, N, g.eps);
    hy4k::k_ring_row<<<blocks(N), hy4k::kThreads, 0, st>>>(hring, dfly_prm_d, dfly_ring, N);
    hy4k::k_rms<<<1, hy4k::kThreads, 0, st>>>(dfly_ring, N, d.hnorm, dfly_cat + N, 2 * N, N, g.eps);
    quant(dfly_cat, 1, 2 * N, dfly_catq);
    mmvq(d.eh_proj, dfly_catq, dfly_d, 1);
    hy4k::k_gated_add<<<blocks(N), hy4k::kThreads, 0, st>>>(dfly_h, d.fgate, dfly_d, N);
    // the layers (pre-norm, one residual stream): h = attention(norm(h)) + h, h = FFN(norm(h)) + h; the sum normed
    const int64_t WN = (int64_t) W * N;
    for (size_t i = 0; i < d.layers.size(); ++i) {
        Layer& l = m->dfly.layers[i];
        if (i > 0) hy4k::k_add<<<blocks(WN), hy4k::kThreads, 0, st>>>(dfly_h, dfly_res, WN);
        CK(cudaMemcpyAsync(dfly_res, dfly_h, (size_t) WN * 4, cudaMemcpyDeviceToDevice, st));
        hy4k::k_rms<<<W, hy4k::kThreads, 0, st>>>(dfly_h, N, l.attn_norm, xn, N, N, g.eps);
        attend(l, W);
        hy4k::k_add<<<blocks(WN), hy4k::kThreads, 0, st>>>(dfly_res, y, WN);
        hy4k::k_rms<<<W, hy4k::kThreads, 0, st>>>(dfly_res, N, l.ffn_norm, xn, N, N, g.eps);
        quant(xn, W, N, xq);
        const int F = l.f_gate.n_out;
        mmvq(l.f_gate, xq, fg, W);
        mmvq(l.f_up, xq, fu, W);
        hy4k::k_swiglu<<<blocks((int64_t) W * F), hy4k::kThreads, 0, st>>>(fg, fu, fh, (int64_t) W * F);
        quant(fh, W, F, hq);
        mmvq(l.f_down, hq, dfly_h, W);
    }
    hy4k::k_add<<<blocks(WN), hy4k::kThreads, 0, st>>>(dfly_h, dfly_res, WN);
    hy4k::k_rms<<<W, hy4k::kThreads, 0, st>>>(dfly_h, N, d.norm, dfly_out, N, N, g.eps);
}

std::vector<int32_t> Engine::dfly_draft(int32_t bonus, int64_t anchor, int n) {
    const auto& g = m->g;
    const auto& d = m->dfly;
    const int N = (int) g.n_embd;
    std::vector<int32_t> out;
    n = std::min(n, d.width - 1);
    const int W = n + 1;   // the block's rows needed (causal: row k + 1 sees rows 0 .. k + 1 alone)
    const int64_t src = anchor - 1 - snap_base;
    if (n < 1 || snap_base < 0 || src < 0 || src >= snap_rows || anchor + W > ctx) return out;
    ensure(anchor + W);
    for (int t = 0; t < W; ++t) {
        h_tok[t] = t == 0 ? bonus : d.mask;
        h_pos[t] = (int32_t) (anchor + t);
    }
    CK(cudaMemcpyAsync(tok_d, h_tok, (size_t) W * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(pos_d, h_pos, (size_t) W * 4, cudaMemcpyHostToDevice, st));
    h_dfly_prm[0] = (int32_t) src;
    h_dfly_prm[1] = (int32_t) anchor;
    h_dfly_prm[2] = (int32_t) ((anchor - 1) % kHRing);
    CK(cudaMemcpyAsync(dfly_prm_d, h_dfly_prm, 3 * 4, cudaMemcpyHostToDevice, st));
    const bool dump = dfly_dump_path != nullptr;
    if (use_graphs && dfly_graph_on && !dump && trace < 3) {   // the block pass's graph for W rows
        auto it = dfly_graphs.find(W);
        if (it == dfly_graphs.end())
            it = dfly_graphs.emplace(W, graph_capture(st, [&] { dfly_block(W, false); })).first;
        CK(cudaGraphLaunch(it->second, st));
    } else {
        dfly_block(W, dump);
    }
    // the drafts: row k + 1's state + down(silu(gate) * up([hidden_norm(it) | embed_norm(the last token)]))
    double joint = 1.0;
    for (int k = 0; k < n; ++k) {
        const float* hk = dfly_out + (size_t) (k + 1) * N;
        if (k > 0) {   // the last draft's embedding (tok_d row 0 held the bonus token for the first)
            h_tok[0] = out.back();
            CK(cudaMemcpyAsync(tok_d, h_tok, 4, cudaMemcpyHostToDevice, st));
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, g.n_vocab, tok_d, 1, N, emb, st);
        hy4k::k_rms<<<1, hy4k::kThreads, 0, st>>>(hk, N, d.hc_hnorm, dfly_cat, 2 * N, N, g.eps);
        hy4k::k_rms<<<1, hy4k::kThreads, 0, st>>>(emb, N, d.hc_enorm, dfly_cat + N, 2 * N, N, g.eps);
        quant(dfly_cat, 1, 2 * N, dfly_catq);
        const int F = d.hc_gate.n_out;
        mmvq(d.hc_gate, dfly_catq, fg, 1);
        mmvq(d.hc_up, dfly_catq, fu, 1);
        hy4k::k_swiglu<<<blocks(F), hy4k::kThreads, 0, st>>>(fg, fu, fh, F);
        quant(fh, 1, F, hq);
        mmvq(d.hc_down, hq, dfly_d, 1);
        hy4k::k_add<<<blocks(N), hy4k::kThreads, 0, st>>>(dfly_d, hk, N);
        if (dump && k == 0) dfly_dump(anchor, bonus, W, src);
        K::bf16_gemv_fp32_mmvf_multi(dfly_d, m->head, dfly_lg, N, g.n_vocab, 1, st);
        const int32_t tok = pick_draft(dfly_lg, joint);
        if (tok < 0) break;
        out.push_back(tok);
    }
    return out;
}

int32_t Engine::pick_draft(const float* lg_d, double& joint) {
    hy4k::k_pick<<<1, hy4k::kPickThreads, 0, st>>>(lg_d, (int) m->g.n_vocab, pick_d);
    CK(cudaMemcpyAsync(h_pick, pick_d, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (spec_min_p > 0.f) {
        float z = 0.f;
        std::memcpy(&z, &h_pick[1], 4);
        joint /= (double) z;
        if (joint < spec_min_p) return -1;
    }
    return h_pick[0];
}

void Engine::upload_table(Layer& l, int gi) {
    lamina::core::OnDevice ds(gpus[(size_t) gi].dev, gi > 0);
    SlotSet& s = l.held[(size_t) gi];
    for (size_t at = 0; at < s.slot_of.size(); at += 512) {   // by a kernel: the copy engine has the slots' copies
        hy4k::SlotTable t;
        const int n = (int) std::min<size_t>(512, s.slot_of.size() - at);
        std::memcpy(t.v, s.slot_of.data() + at, (size_t) n * 4);
        hy4k::k_slot_table<<<1, 512, 0, gpus[(size_t) gi].st>>>(s.slot_of_d + at, t, n);
    }
    CK(cudaGetLastError());
}

void Engine::door_launch(int n_seg, int T) {
    for (size_t gi = 1; gi < gpus.size(); ++gi) {
        Gpu& gp = gpus[gi];
        lamina::core::OnDevice ds(gp.dev);
        if (!gp.door) gp.door = hmapped<uint32_t>(128, &gp.door_d);
        CK(cudaStreamSynchronize(gp.st));   // the last forward's shares done: their doorbells down
        for (int s = 0; s < n_seg; ++s) reinterpret_cast<volatile uint32_t*>(gp.door)[s] = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        auto it = gp.door_graphs.find(T);
        if (it == gp.door_graphs.end()) {
            while ((int) gp.door_ev.size() < n_seg) {
                cudaEvent_t e = nullptr;
                e = event_new();
                gp.door_ev.push_back(e);
            }
            const cudaGraphExec_t ex = graph_capture(gp.st, [&] {
                for (int s = 1; s < n_seg; ++s) {
                    hy4k::k_wait_flag<<<1, 1, 0, gp.st>>>(gp.door_d + s, 10000000000ull);
                    tier_enqueue(gp, (int) gi, m->layers[(size_t) moe_layers[(size_t) s - 1]], T,
                                 gp.door_ev[(size_t) s]);
                }
            });
            it = gp.door_graphs.emplace(T, ex).first;
        }
        CK(cudaGraphLaunch(it->second, gp.st));
    }
}

void Engine::warm_streams() {
    if (warm_ms <= 0) return;
    warm_st.assign(gpus.size(), nullptr);
    warm_flag_d.assign(gpus.size(), nullptr);
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        lamina::core::OnDevice ds(gpus[gi].dev, gi > 0);
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        warm_st[gi] = stream_new(cudaStreamNonBlocking, lo);
        if (gi == 0) warm_flag = hmapped<int>(1, &warm_flag_d[0]);
        else CK(cudaHostGetDevicePointer((void**) &warm_flag_d[gi], warm_flag, 0));
        hy4k::k_keep<<<1, 32, 0, warm_st[gi]>>>(1000ull, warm_flag_d[gi]);   // its first launch's setup now too
    }
}

void Engine::warm_up() {
    if (warm_st.empty() || warm_st.size() < gpus.size()) return;
    if (served && ms_since(last_end) < 1000.0) return;   // back to back: at speed already
    warm_until = Clock::now() + std::chrono::milliseconds(warm_ms);
    warm_launch();
}

void Engine::warm_launch() {
    const double ns = std::chrono::duration<double, std::nano>(warm_until - Clock::now()).count();
    if (ns <= 0) return;
    *static_cast<volatile int*>(warm_flag) = 0;
    for (size_t gi = 0; gi < warm_st.size(); ++gi) {
        lamina::core::OnDevice ds(gpus[gi].dev, gi > 0);
        hy4k::k_keep<<<1, 32, 0, warm_st[gi]>>>((unsigned long long) ns, warm_flag_d[gi]);
    }
}

Engine::WarmPause::WarmPause(Engine& en) : e(en) {
    if (e.warm_flag != nullptr && e.warm_paused++ == 0) *static_cast<volatile int*>(e.warm_flag) = 1;
}

Engine::WarmPause::~WarmPause() {
    if (e.warm_flag == nullptr || --e.warm_paused > 0 || std::uncaught_exceptions() > 0) return;
    if (Clock::now() >= e.warm_until) return;
    for (size_t gi = 0; gi < e.warm_st.size(); ++gi) {   // the stopped kernels through first
        lamina::core::OnDevice ds(e.gpus[gi].dev, gi > 0);
        (void) cudaStreamSynchronize(e.warm_st[gi]);
    }
    e.warm_launch();
}

void Prompt::attention_smem() {
    CK(cudaFuncSetAttribute(hy4p::k_attn_prompt<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(hy4p::AttnSmem)));
    CK(cudaFuncSetAttribute(hy4p::k_attn_prompt<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(hy4p::AttnSmem)));
    CK(cudaFuncSetAttribute(hy4p::k_attn_prompt<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(hy4p::AttnSmem)));
}

void Prompt::run(const int32_t* toks, int T, const Engine::Snaps* snaps) {
    const auto& g = m->g;
    if (T > rows_now) {
        std::fprintf(stderr, "lamina: a prompt chunk of %d rows, its buffers %d\n", T, rows_now);
        throw Fatal{1};
    }
    const int N = (int) g.n_embd, hc = (int) g.hc;
    if (E.chunk_snaps.size() > snap_devs.size()) more_snap_devs();
    E.ensure(E.pos() + T);
    const int64_t p0 = E.pos();
    for (int t = 0; t < T; ++t) E.seq.push_back(toks[t]);
    const auto tt = Clock::now();
    const size_t n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    std::vector<uint32_t> r(n_mod * eh);
    for (int t = 0; t < T; ++t) {
        engram_ids(g, E.seq, p0 + t, r.data(), h_valid[t]);
        for (size_t e = 0; e < n_mod; ++e)
            std::memcpy(h_rows + (e * (size_t) T + (size_t) t) * eh, r.data() + e * eh, eh * 4);
        h_pos[t] = (int32_t) (p0 + t);
        h_tok[t] = toks[t];
    }
    const lamina::ngram::PleReader::Ticket ticket = E.reader.issue(h_rows, n_mod * (size_t) T * eh, h_raw);
    CK(cudaMemcpyAsync(tok_d, h_tok, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(pos_d, h_pos, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    // the dense steps' sub-chunks: as even as cap allows (one when the chunk fits)
    const int nsub = (T + cap - 1) / cap, ssz = (T + nsub - 1) / nsub;
    pass_p0 = p0;
    for (int r0 = 0; r0 < T; r0 += ssz) {   // the embeddings into the streams, a sub-chunk at a time
        const int ts = std::min(ssz, T - r0);
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, g.n_vocab, tok_d + r0, ts, N, emb, st);
        if (E.img)   // a picture's cells: its rows, a copy a run
            for (int t = 0; t < ts;) {
                const int32_t row = E.img->row(p0 + r0 + t);
                if (row < 0) {
                    ++t;
                    continue;
                }
                int len = 1;
                while (t + len < ts && E.img->row(p0 + r0 + t + len) == row + len) ++len;
                CK(cudaMemcpyAsync(emb + (size_t) t * N, E.img->rows.data() + (size_t) row * N, (size_t) len * N * 4,
                                   cudaMemcpyHostToDevice, st));
                t += len;
            }
        hy4k::k_streams_init<<<ts, hy4k::kThreads, 0, st>>>(emb, X + (size_t) r0 * hc * N, hc, N);
    }
    std::string err;
    if (!E.reader.collect(ticket, err)) {
        std::fprintf(stderr, "lamina: the Engram table: %s\n", err.c_str());
        throw Fatal{1};
    }
    E.table_ms += ms_since(tt);
    CK(cudaMemcpyAsync(eraw, h_raw, n_mod * (size_t) T * eh * ed, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(evalid, h_valid, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    std::fill(std::begin(ph), std::end(ph), 0.0);
    ph_t = Clock::now();
    const auto c0 = Clock::now();
    eng_T = T;
    const size_t ew = (size_t) g.eng_heads() * (size_t) g.eng_dim;
    auto view = [&](int r0, int ts) {   // a sub-chunk's views; the head-group tables for its rows (cap at most)
        Xc = X + (size_t) r0 * hc * N;
        postc = post + (size_t) r0 * hc;
        posc = pos_d + r0;
        erawc = eraw + (size_t) r0 * ew;
        evalidc = evalid + r0;
        if (ts != hids_T && ts <= cap) {
            hy4p::k_head_ids<<<blocks(kG * ts), hy4k::kThreads, 0, st>>>(hids, kG, ts);
            hy4p::k_head_bounds<<<1, 64, 0, st>>>(hb, kG, ts);
            hids_T = ts;
        }
    };
    if (halves_on && nsub >= 2 && devs.size() > 1 && !trace && tq_h2) {
        // two halves of sub-chunks: one half's dense steps on the main GPU while the tiers run the other's experts
        const int nh0 = (nsub + 1) / 2, T0 = std::min(T, nh0 * ssz);
        const int hr0[2] = {0, T0}, hT[2] = {T0, T - T0};
        auto dense_half = [&](Layer& l, int hf) {
            for (int r0 = hr0[hf]; r0 < hr0[hf] + hT[hf]; r0 += ssz) {
                const int ts = std::min(ssz, hr0[hf] + hT[hf] - r0);
                view(r0, ts);
                front(l, ts, p0 + r0);
                if (l.dense) dense_ffn(l, ts);
                else moe_a(l, ts, r0, true);
            }
        };
        Layer* pend[2] = {nullptr, nullptr};   // the layer whose experts a half has started
        auto finish = [&](int hf) {
            if (pend[hf]) finish_moe(*pend[hf], hT[hf], hr0[hf], hf);
            pend[hf] = nullptr;
        };
        for (Layer& l : m->layers) {
            if (l.dense) {
                finish(0);
                finish(1);
                dense_half(l, 0);
                dense_half(l, 1);
                continue;
            }
            finish(0);
            dense_half(l, 0);
            route_out(l, hT[0], hr0[0], 0);
            finish(1);   // queued before the host waits on half 0's routing: the GPU runs it while the host plans
            start_moe(l, hT[0], hr0[0], 0);
            pend[0] = &l;
            dense_half(l, 1);
            route_out(l, hT[1], hr0[1], 1);
            finish(0);
            start_moe(l, hT[1], hr0[1], 1);
            pend[1] = &l;
        }
        finish(0);
        finish(1);
    } else {
        for (Layer& l : m->layers) {
            for (int r0 = 0; r0 < T; r0 += ssz) {   // the dense steps a sub-chunk at a time
                const int ts = std::min(ssz, T - r0);
                view(r0, ts);
                front(l, ts, p0 + r0);
                mark(0);
                if (l.dense) dense_ffn(l, ts);
                else moe_a(l, ts, r0, nsub > 1);
                mark(l.dense ? 5 : 1);
            }
            if (!l.dense) moe_b(l, T, nsub > 1);
            mark(5);
        }
    }
    view(0, T);   // the whole chunk's views (the MTP block's catch-up: a chunk of one sub-chunk, its tables made)
    // the head over the last row; with the MTP block kept up, every row's normed final hidden (y) for its catch-up;
    // with DFly's, the last row's in the ring (its picks kept above)
    if (E.drafts_on && m->has_mtp) {
        hy4k::k_hc_pre<<<T, hy4k::kThreads, 0, st>>>(X, m->ohc_fn, m->ohc_scale, m->ohc_base, hc, N, hc, g.eps,
                                                     g.hc_eps, 0.f, nullptr, xh, m->out_norm, y, g.eps);
        K::bf16_gemv_fp32_mmvf_multi(y + (size_t) (T - 1) * N, m->head, E.logits, N, g.n_vocab, 1, st);
        // the ring as of each snapshot inside the chunk (the block's first row after a restore there takes the
        // state of the row before): the ring before the chunk, the chunk's rows up to the snapshot; before the
        // catch-up, whose attention takes y
        for (size_t si = 0; si < E.chunk_snaps.size(); ++si) {
            const int64_t S = E.chunk_snaps[si];
            uint8_t* hr = snap_devs[si] + hring_off;
            CK(cudaMemcpyAsync(hr, E.hring, (size_t) Engine::kHRing * N * 4, cudaMemcpyDeviceToDevice, st));
            for (int64_t q = std::max<int64_t>(p0, S - Engine::kHRing); q < S; ++q)
                CK(cudaMemcpyAsync(hr + (size_t) (q % Engine::kHRing) * N * 4, y + (size_t) (q - p0) * N,
                                   (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        mtp_catch_up(T, p0);
    } else {
        const float* Xl = X + (size_t) (T - 1) * hc * N;
        hy4k::k_hc_pre<<<1, hy4k::kThreads, 0, st>>>(Xl, m->ohc_fn, m->ohc_scale, m->ohc_base, hc, N, hc, g.eps,
                                                     g.hc_eps, 0.f, nullptr, xh, m->out_norm, xn, g.eps);
        K::bf16_gemv_fp32_mmvf_multi(xn, m->head, E.logits, N, g.n_vocab, 1, st);
        if (E.drafts_on) {
            hy4k::k_ring_store<<<1, hy4k::kThreads, 0, st>>>(xn, E.hring, pos_d + (T - 1), Engine::kHRing, N);
            E.snap_base = p0 + T - 1;
            E.snap_rows = 1;
        }
    }
    bool copied = false;
    for (size_t si = 0; si < E.chunk_snaps.size(); ++si) {   // the snapshots inside the chunk, in order
        const int64_t S = E.chunk_snaps[si];
        uint8_t* sd = snap_devs[si];
        // each to a pinned checkpoint buffer of the cache's, its header saying no logits follow (none to give:
        // not taken)
        auto* const ck_host = static_cast<uint8_t*>(snaps && snaps->buffer ? snaps->buffer() : nullptr);
        if (ck_host == nullptr) continue;
        for (const Layer& l : E.cl) {   // tails as they are (a snapshot at a multiple of the pool reads none)
            if (!l.has_idx) continue;
            const size_t li = l.mtp ? (size_t) g.n_layers : (size_t) l.il;
            CK(cudaMemcpyAsync(sd + tail_off[li], l.tail, (size_t) kTail * 2 * (size_t) g.idx_dim * 4,
                               cudaMemcpyDeviceToDevice, st));
        }
        // DFly's ring: it re-anchors after a restore (the MTP block's above)
        if (E.hring && !(E.drafts_on && m->has_mtp))
            CK(cudaMemcpyAsync(sd + hring_off, E.hring, (size_t) Engine::kHRing * N * 4, cudaMemcpyDeviceToDevice, st));
        reinterpret_cast<int32_t*>(ck_host + snap_size)[0] = 0;
        CK(cudaMemcpyAsync(ck_host, sd, snap_size, cudaMemcpyDeviceToHost, st));
        copied = true;
        E.add_snapshot(S, ck_host);
    }
    if (copied) CK(cudaStreamSynchronize(st));
    ++E.forwards;
    if (trace) {
        mark(5);
        std::fprintf(stderr,
                     "lamina: chunk of %d rows at %lld: %.0f ms; attention and indexer %.0f, routing %.0f, plan "
                     "%.0f, experts %.0f, the rest %.0f\n",
                     T, (long long) p0, ms_since(c0), ph[0], ph[1], ph[2], ph[3], ph[5]);
    }
}

void Prompt::mtp_catch_up(int T, int64_t p0) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    Layer& l = m->mtp;
    // states: sy row 0 from the ring (zeros at position 0), rows 1 .. from y
    E.h_src[0] = Engine::ring_src(p0);
    CK(cudaMemcpyAsync(E.mtp_src, E.h_src, 4, cudaMemcpyHostToDevice, st));
    hy4k::k_gather_states<<<1, hy4k::kThreads, 0, st>>>(E.hring, nullptr, E.mtp_src, sy, N);
    if (T > 1) CK(cudaMemcpyAsync(sy + N, y, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
    const int keep = std::min(T, (int) Engine::kHRing);
    hy4k::k_ring_store<<<keep, hy4k::kThreads, 0, st>>>(y + (size_t) (T - keep) * N, E.hring, pos_d + (T - keep),
                                                        Engine::kHRing, N);
    // [enorm(embedding) | hnorm(state)] in X (free now: 2N of its hc N a row), eh_proj into emb, its attention
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(emb, N, m->mtp_enorm, X, 2 * N, N, g.eps);
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(sy, N, m->mtp_hnorm, X + N, 2 * N, N, g.eps);
    q8(X, T, 2 * N, hdq);
    dense(m->eh_proj, hdq, T, emb);
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(emb, N, l.attn_norm, xn, N, N, g.eps);
    attend(l, T, p0);
}

void Prompt::front(Layer& l, int T, int64_t p0) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, hc = (int) g.hc;
    if (l.eng >= 0) {
        const int ehn = (int) g.eng_heads(), edn = (int) g.eng_dim, w = ehn * edn;
        hy4k::k_engram_rows<<<dim3(ehn, T), 128, 0, st>>>(erawc + (size_t) l.eng * eng_T * w, l.e_lnorm, evalidc, erows,
                                                          ehn, edn, kEngramEps);
        for (int r0 = 0; r0 < T; r0 += kSub) {
            const int n = std::min(kSub, T - r0);
            q8(erows + (size_t) r0 * w, n, w, subq);
            dense(l.e_kv, subq, n, ekv);
            hy4k::k_engram_mix<<<n, hy4k::kThreads, 0, st>>>(Xc + (size_t) r0 * hc * N, ekv, l.e_kv_b, l.e_gate,
                                                             l.e_gamma, l.e_hcs, evalidc + r0, hc, N, kEngramEps);
        }
    }
    hy4k::k_hc_pre<<<T, hy4k::kThreads, 0, st>>>(Xc, l.hca_fn, l.hca_scale, l.hca_base, hc, N, 2 * hc, g.eps, g.hc_eps,
                                                 g.hc_mag, postc, xh, l.attn_norm, xn, g.eps);
    attend(l, T, p0);
    hy4k::k_hc_post<<<dim3(1, T), hy4k::kThreads, 0, st>>>(Xc, y, postc, hc, N);
    hy4k::k_hc_pre<<<T, hy4k::kThreads, 0, st>>>(Xc, l.hcf_fn, l.hcf_scale, l.hcf_base, hc, N, 2 * hc, g.eps, g.hc_eps,
                                                 g.hc_mag, postc, xh, l.ffn_norm, xn, g.eps);
    q8(xn, T, N, xq);
}

void Prompt::attend(Layer& l, int T, int64_t p0) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, H = l.H;
    q8(xn, T, N, xq);
    dense(l.q_a, xq, T, qa);
    hy4k::k_rms<<<T, hy4k::kThreads, 0, st>>>(qa, (int) g.q_lora, l.q_a_norm, qa, (int) g.q_lora, (int) g.q_lora,
                                              g.eps);
    q8(qa, T, g.q_lora, qrq);
    dense(l.kv_a, xq, T, kva);
    const int64_t p_end = p0 + T;
    const int ring = (int) E.ring, n_swa = (int) g.n_swa;
    int lin0 = 0;
    if (l.swa) {
        // the window's cells in position order: the ring's before
        // the chunk, then the chunk's; the ring keeps the last
        lin0 = (int) std::max<int64_t>(0, p0 - n_swa + 1);
        __half* rh = reinterpret_cast<__half*>(l.kv);   // a ring's rows are halves
        if (p0 > lin0) hy4p::k_copy_cells<<<(unsigned) (p0 - lin0), 64, 0, st>>>(rh, ring, lin, 0, lin0, lin0);
        hy4k::k_kv_store<false>
            <<<T, hy4k::kThreads, 0, st>>>(kva, l.kv_a_norm, lin, posc, 0, lin0, l.theta, g.eps, E.mr);
        for (size_t si = 0; si < E.chunk_snaps.size() && !l.mtp; ++si) {   // the ring as of each snapshot's S
            const int64_t S = E.chunk_snaps[si];
            if (S <= pass_p0 || S < p0 || S >= p_end) continue;
            __half* dst = reinterpret_cast<__half*>(snap_devs[si] + ring_off[(size_t) l.il]);
            const int64_t a = std::max<int64_t>(0, S - ring);
            if (a < lin0)   // the oldest from the ring (still the chunk's predecessor's)
                hy4p::k_copy_cells<<<(unsigned) (lin0 - a), 64, 0, st>>>(rh, ring, dst, ring, (int) a, 0);
            const int64_t b = std::max<int64_t>(a, lin0);
            hy4p::k_copy_cells<<<(unsigned) (S - b), 64, 0, st>>>(lin, 0, dst, ring, (int) b, lin0);
        }
        const int64_t pa = std::max<int64_t>(p0, p_end - ring);
        hy4p::k_copy_cells<<<(unsigned) (p_end - pa), 64, 0, st>>>(lin, 0, rh, ring, (int) pa, lin0);
    } else {
        (l.kv_q8 ? hy4k::k_kv_store<true> : hy4k::k_kv_store<false>) <<<T, hy4k::kThreads, 0, st>>>(
            kva, l.kv_a_norm, l.kv, posc, 0, 0, l.theta, g.eps, E.mr);
        indexer(l, T, p0);
        if (const int sl = m->dfly.on ? E.dfly_slot(l.il) : -1; sl >= 0) {   // DFly reads it: the last row's picks
            CK(cudaMemcpyAsync(E.snap_cells + (size_t) sl * kMaxT * g.idx_top_k, cells + (size_t) (T - 1) * g.idx_top_k,
                               (size_t) g.idx_top_k * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(E.snap_n + (size_t) sl * kMaxT, ncells + (T - 1), 4, cudaMemcpyDeviceToDevice, st));
        }
    }
    const float scale = 1.0f / sqrtf((float) g.k_head);
    const size_t kb_bytes = (size_t) hy4k::kLatent * ((size_t) g.nope() / 32 * kQ8_0Bytes);
    const size_t vb_bytes = (size_t) g.v_head * ((size_t) hy4k::kLatent / 32 * kQ8_0Bytes);
    for (int h0 = 0; h0 < H; h0 += kG) {
        dense(l.q_b, qrq, T, qg, kG * g.k_head, (size_t) h0 * g.k_head);
        hy4k::k_rope_norm<<<dim3(kG, T), 32, 0, st>>>(qg, kG, (int) g.k_head, (int) g.nope(), (int) g.n_rot, posc, 0,
                                                      l.theta, E.mr);
        q8(qg, (int64_t) kG * T, g.nope(), hdq, 8, hids, g.k_head);
        MMQ::Product kb;
        kb.w = l.k_b.d + (size_t) h0 * kb_bytes;
        kb.type = l.k_b.type;
        kb.w_rows = hy4k::kLatent;
        kb.w_cols = g.nope();
        kb.expert_bytes = kb_bytes;
        kb.n = kG;
        kb.xq = hdq;
        kb.bounds = hb;
        kb.ids = hids;
        kb.ids_rows = hids_rows;
        kb.total_rows = (int64_t) kG * T;
        kb.max_rows = T;
        kb.dst = ql;
        kb.ld_dst = hy4k::kLatent;
        devs[0].mmq->run(kb, st);
        if (l.swa)
            hy4p::k_attn_prompt<false><<<T, hy4p::kAttnThreads, sizeof(hy4p::AttnSmem), st>>>(
                ql, qg, lin, nullptr, nullptr, 0, posc, n_swa, lin0, l.sinks + h0, scale);
        else
            (l.kv_q8 ? hy4p::k_attn_prompt<true, true>
                     : hy4p::k_attn_prompt<true, false>) <<<T, hy4p::kAttnThreads, sizeof(hy4p::AttnSmem), st>>>(
                ql, qg, l.kv, cells, ncells, (int) g.idx_top_k, posc, 0, 0, l.sinks + h0, scale);
        q8(ql, (int64_t) kG * T, hy4k::kLatent, hdq, 8, hids);
        MMQ::Product vb = kb;
        vb.w = l.v_b.d + (size_t) h0 * vb_bytes;
        vb.type = l.v_b.type;
        vb.w_rows = g.v_head;
        vb.w_cols = hy4k::kLatent;
        vb.expert_bytes = vb_bytes;
        vb.dst = qg;
        vb.ld_dst = g.v_head;
        devs[0].mmq->run(vb, st);
        dense(l.gate, xq, T, gt, kG * g.v_head, (size_t) h0 * g.v_head);
        const int64_t n_o = (int64_t) T * kG * g.v_head;
        hy4k::k_gate_mul<<<blocks(n_o), hy4k::kThreads, 0, st>>>(qg, gt, n_o);
        // into the wo input's column blocks of these heads
        q8(qg, T, (int64_t) kG * g.v_head, oq + (size_t) h0 * g.v_head / 128 * T * kQ8Block);
    }
    dense(l.wo, oq, T, y);
    hy4k::k_rms_inplace<<<T, hy4k::kThreads, 0, st>>>(y, l.post_attn, N, g.eps);
}

void Prompt::indexer(Layer& l, int T, int64_t p0) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, ih = (int) g.idx_heads, idd = (int) g.idx_dim, pool_n = (int) g.idx_pool;
    dense(l.iq_b, qrq, T, iq);
    hy4k::k_rope_norm<<<dim3(ih, T), 32, 0, st>>>(iq, ih, idd, idd - (int) g.n_rot, (int) g.n_rot, posc, 0, l.theta,
                                                  E.mr);
    dense(l.ik, xq, T, ik);
    hy4k::k_rms<<<T, 128, 0, st>>>(ik, idd, l.ik_norm, ik, idd, idd, g.eps);
    q8(ik, T, idd, ikq);
    dense(l.icv, ikq, T, iv);
    dense(l.icg, ikq, T, ig);
    const int64_t p_end = p0 + T;
    const int64_t g_a = (p0 + pool_n) / pool_n - 1, g_b = p_end / pool_n;   // the groups the chunk completes
    if (g_b > g_a)
        hy4p::k_pool_chunk<<<(unsigned) (g_b - g_a), idd, 0, st>>>(iv, ig, l.tail, kTail, (int) p0, (int) g_a, idd,
                                                                   pool_n, l.ape, l.ipool_norm, g.eps, l.theta,
                                                                   (int) g.n_rot, l.pooled, E.mr);
    const int keep = std::min(T, kTail);
    hy4k::k_tail_store<<<keep, 128, 0, st>>>(iv + (size_t) (T - keep) * idd, ig + (size_t) (T - keep) * idd, l.tail,
                                             posc + (T - keep), kTail, idd);
    hy4k::k_gemv_f32<<<dim3((unsigned) ((ih + (hy4k::kGemvRows - 1)) / hy4k::kGemvRows), T), hy4k::kThreads, 0, st>>>(
        l.iproj, xn, iw, N, ih, 1.0f / sqrtf((float) (idd * ih)));
    const int reach = (int) (g.idx_top_k / pool_n - (g.idx_tail ? 1 : 0));
    const int ld = (int) (E.ctx / pool_n);
    for (int r0 = 0; r0 < T; r0 += R) {
        const int rr = std::min(R, T - r0);
        const int vis_max = (int) ((p0 + r0 + rr - 1) / pool_n);
        static const bool f32 = std::getenv("LAMINA_HY4_IDX_F32") != nullptr;   // the decode's FP32 scores (A/B)
        if (vis_max > reach && f32) {
            const size_t smem = ((size_t) ih * idd + ih) * sizeof(float);
            hy4k::k_index_scores_pos<<<dim3(kScoreBlocks, rr), hy4k::kThreads, smem, st>>>(
                iq + (size_t) r0 * ih * idd, iw + (size_t) r0 * ih, l.pooled, posc + r0, pool_n, reach, ih, idd, scores,
                ld);
        } else if (vis_max > reach) {
            const int splits = std::max(1, std::min(64, (vis_max + 1023) / 1024));
            const int per = (vis_max + splits - 1) / splits / hy4p::kIdxTile * hy4p::kIdxTile + hy4p::kIdxTile;
            hy4p::k_index_scores_mma<<<dim3((unsigned) ((rr + (hy4k::kRowWarps - 1)) / hy4k::kRowWarps),
                                            (unsigned) splits),
                                       hy4k::kThreads, 0, st>>>(iq, iw, l.pooled, posc, pool_n, reach, r0, rr, per,
                                                                scores, ld);
        }
        hy4k::k_select_cells<<<rr, hy4k::kSelectThreads, 0, st>>>(
            scores, ld, posc + r0, pool_n, reach, cells + (size_t) r0 * g.idx_top_k, (int) g.idx_top_k, ncells + r0);
    }
}

void Prompt::dense_ffn(Layer& l, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, hc = (int) g.hc, FF = (int) g.n_ff;
    for (int r0 = 0; r0 < T; r0 += kSub) {
        const int n = std::min(kSub, T - r0);
        q8(xn + (size_t) r0 * N, n, N, subq);
        dense(l.f_gate, subq, n, fg);
        dense(l.f_up, subq, n, fu);
        hy4k::k_swiglu<<<blocks((int64_t) n * FF), hy4k::kThreads, 0, st>>>(fg, fu, fh, (int64_t) n * FF);
        q8(fh, n, FF, subq);
        dense(l.f_down, subq, n, y + (size_t) r0 * N);
    }
    hy4k::k_rms_inplace<<<T, hy4k::kThreads, 0, st>>>(y, l.post_ffw, N, g.eps);
    hy4k::k_hc_post<<<dim3(1, T), hy4k::kThreads, 0, st>>>(Xc, y, postc, hc, N);
}

void Prompt::run_group(MoeDev& d, Layer& l, int T, const Group& gr, float* acc) {
    const auto& g = m->g;
    const int Ld = (int) g.n_latent, F = (int) g.n_ff_exp;
    hy4p::k_gather_q8<<<gr.n_ent, 128, 0, d.st>>>(reinterpret_cast<const uint4*>(d.tq), reinterpret_cast<uint4*>(d.eq),
                                                  d.plan + gr.o_tok, gr.n_ent, T, Ld / 128);
    MMQ::Product gu;
    gu.w = gr.w;
    gu.type = l.fmt.gu_type;
    gu.w_rows = 2 * F;
    gu.w_cols = Ld;
    gu.expert_bytes = l.stride;
    gu.n = gr.n;
    gu.xq = d.eq;
    gu.bounds = d.plan + gr.o_bounds;
    gu.ids = d.ident;
    gu.ids_rows = d.ident_rows;
    gu.total_rows = gr.n_ent;
    gu.max_rows = gr.max_rows;
    gu.dst = d.gu;
    gu.ld_dst = 2 * F;
    d.mmq->run(gu, d.st);
    MMQ::swiglu(d.gu, d.h, gr.n_ent, F, false, d.st, l.fmt.swiglu_limit);
    d.mmq->run_down(gu, l.fmt.down_off, l.fmt.d_type, d.h, d.hq, d.rows, d.st);
    hy4p::k_accum_runs<<<gr.n_runs, hy4k::kThreads, 0, d.st>>>(
        d.rows, d.plan + gr.o_rtok, d.plan + gr.o_rstart, d.plan + gr.o_rent,
        reinterpret_cast<const float*>(d.plan + gr.o_rw), acc, Ld);
}

void Prompt::enqueue(MoeDev& d, Layer& l, int T, int hf, int r0) {
    const auto& g = m->g;
    const int Ld = (int) g.n_latent;
    DevPlan& dp = ps[hf].plans[(size_t) d.gi];
    lamina::core::OnDevice ds(d.dev, d.gi > 0);
    int32_t* plan_h = hf ? d.plan_h2 : d.plan_h;
    float* acc = d.gi > 0 ? d.acc : d.acc + (size_t) r0 * Ld;   // a tier's from its row 0 (a half at a time)
    std::memcpy(plan_h, dp.P.data(), dp.P.size() * 4);
    CK(cudaMemcpyAsync(d.plan, plan_h, dp.P.size() * 4, cudaMemcpyHostToDevice, d.st));
    CK(cudaMemsetAsync(acc, 0, (size_t) T * Ld * 4, d.st));
    if (d.gi > 0) CK(cudaMemcpyAsync(d.tq, hf ? tq_h2 : tq_h, MMQ::q8_bytes(T, Ld), cudaMemcpyHostToDevice, d.st));
    const size_t n_batch_groups = dp.groups.size() - (size_t) dp.n_slot_groups;
    for (size_t gi = n_batch_groups; gi < dp.groups.size(); ++gi) run_group(d, l, T, dp.groups[gi], acc);
    for (size_t b = 0; b < dp.batches.size(); ++b) {
        const Batch& bt = dp.batches[b];
        const int buf = (int) (b % 2);
        CK(cudaStreamWaitEvent(d.cst, d.used[buf], 0));
        for (size_t j = 0; j < bt.experts.size(); ++j)
            CK(cudaMemcpyAsync(d.stage[buf] + j * l.stride, l.blob[(size_t) bt.experts[j]], l.fmt.bytes,
                               cudaMemcpyHostToDevice, d.cst));
        CK(cudaEventRecord(d.copied[buf], d.cst));
        CK(cudaStreamWaitEvent(d.st, d.copied[buf], 0));
        for (int gi = bt.g0; gi < bt.g1; ++gi) run_group(d, l, T, dp.groups[(size_t) gi], acc);
        CK(cudaEventRecord(d.used[buf], d.st));
    }
    if (d.gi > 0) {   // the sums out (as halves: sum_f16)
        if (sum_f16) {
            __half* a16 = d.acc16;
            hy4p::k_to_half<<<blocks((int64_t) T * Ld), hy4k::kThreads, 0, d.st>>>(acc, a16, (int64_t) T * Ld);
            CK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d.acc_h) + (size_t) r0 * Ld * 2, a16, (size_t) T * Ld * 2,
                               cudaMemcpyDeviceToHost, d.st));
        } else {
            CK(cudaMemcpyAsync(d.acc_h + (size_t) r0 * Ld, acc, (size_t) T * Ld * 4, cudaMemcpyDeviceToHost, d.st));
        }
        CK(cudaEventRecord(hf ? d.done2 : d.done, d.st));
    }
}

void Prompt::moe_a(Layer& l, int ts, int r0, bool shared) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, nE = (int) g.n_expert, K = (int) g.top_k, Ld = (int) g.n_latent;
    lamina::kernels::Gemm32 rp;   // the router's logits [ts][nE], in floats
    rp.x = xn;
    rp.w = l.router;
    rp.y = logits_r;
    rp.T = ts;
    rp.N = nE;
    rp.K = N;
    lamina::kernels::gemm32(rp, {gsc, gsc_bytes}, st);
    hy4k::k_route<<<ts, std::max(32, ((nE + 31) / 32) * 32), 0, st>>>(logits_r, l.bias, nE, K, g.w_norm, g.w_scale,
                                                                      ids + (size_t) r0 * K, wts + (size_t) r0 * K);
    dense(l.r_down, xq, ts, rin + (size_t) r0 * Ld);
    if (shared) shared_expert(l, ts, sy + (size_t) r0 * N);
}

void Prompt::shared_expert(Layer& l, int ts, float* out) {
    const int F = (int) m->g.n_ff_exp;
    dense(l.s_gate, xq, ts, sg);
    dense(l.s_up, xq, ts, su);
    hy4k::k_swiglu<<<blocks((int64_t) ts * F), hy4k::kThreads, 0, st>>>(sg, su, sh, (int64_t) ts * F);
    q8(sh, ts, F, shq);
    dense(l.s_down, shq, ts, out);
}

void Prompt::finish_moe(Layer& l, int T, int r0, int hf) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, hc = (int) g.hc, Ld = (int) g.n_latent;
    MoeDev& d0 = devs[0];
    float* acc = d0.acc + (size_t) r0 * Ld;
    for (size_t d = 1; d < devs.size(); ++d) {
        CK(cudaStreamWaitEvent(st, hf ? devs[d].done2 : devs[d].done, 0));
        const size_t esz = sum_f16 ? 2 : 4;
        uint8_t* dst = reinterpret_cast<uint8_t*>(tmp) + (size_t) r0 * Ld * 4;
        CK(cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(devs[d].acc_h) + (size_t) r0 * Ld * esz,
                           (size_t) T * Ld * esz, cudaMemcpyHostToDevice, st));
        if (sum_f16)
            hy4p::k_add_half<<<blocks((int64_t) T * Ld), hy4k::kThreads, 0, st>>>(
                acc, reinterpret_cast<const __half*>(dst), (int64_t) T * Ld);
        else
            hy4k::k_add<<<blocks((int64_t) T * Ld), hy4k::kThreads, 0, st>>>(acc, reinterpret_cast<const float*>(dst),
                                                                             (int64_t) T * Ld);
    }
    mark(3);
    float* yr = y + (size_t) r0 * N;
    q8(acc, T, Ld, mq);
    dense(l.r_up, mq, T, yr);
    hy4k::k_add<<<blocks((int64_t) T * N), hy4k::kThreads, 0, st>>>(yr, sy + (size_t) r0 * N, (int64_t) T * N);
    hy4k::k_rms_inplace<<<T, hy4k::kThreads, 0, st>>>(yr, l.post_ffw, N, g.eps);
    hy4k::k_hc_post<<<dim3(1, T), hy4k::kThreads, 0, st>>>(X + (size_t) r0 * hc * N, yr, post + (size_t) r0 * hc, hc,
                                                           N);
}

}   // namespace lamina::hy4
