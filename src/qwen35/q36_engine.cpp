// src/qwen35/q36_engine.cpp - the qwen35 engine's host methods (q36_engine.hpp): its buffers and sessions, the
// stages' hand-overs, the prompt's and the decode's host parts, the hybrid mode's slots and the CPU pool's experts,
// the drafts' host part, the conversation cache's state; the experts' placement (place_experts).
#include "q36_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/state_copy.hpp"

namespace lamina::qwen35 {

bool Engine::mark_lost(const void* buf) {
    bool lost = false;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        const size_t n = e->marks_lost.size();
        e->marks_lost.erase(std::remove(e->marks_lost.begin(), e->marks_lost.end(), static_cast<const uint8_t*>(buf)),
                            e->marks_lost.end());
        lost = lost || e->marks_lost.size() != n;
    }
    return lost;
}

void Engine::on() const {
    if (split) CK(cudaSetDevice(dev));
}

void Engine::sync_all() {
    for_each([](Engine& e) { CK(cudaStreamSynchronize(e.st)); });
}

void Engine::put_pos(int64_t p) {
    for_each([&](Engine& e) {
        e.hpin[1] = (int32_t) p;
        CK(cudaMemcpyAsync(e.pos0, e.hpin + 1, 4, cudaMemcpyHostToDevice, e.st));
    });
}

void Engine::advance(int64_t n) {
    for (Engine* e = this; e != nullptr; e = e->nxt) e->pos() += n;
}

void Engine::look_start(const std::vector<int32_t>& text) {
    if (!sfx) return;
    sfx->assign(text.data(), text.size());
    sfx_ok = text.size();
}

std::vector<int32_t> Engine::look_up(const std::vector<int32_t>& text, size_t n, int32_t x_tok, int D) {
    std::vector<int32_t> out;
    if (!sfx) return out;
    sfx->sync(text.data(), n, sfx_ok);
    sfx->append(x_tok);   // not in the state yet: the next sync takes it out
    out.resize(kVerify - 1);
    const int k = sfx->propose(kVerify - 1, out.data());
    out.resize(k > 0 && k >= D ? (size_t) k : 0);
    return out;
}

bool Engine::lhy(size_t li) const {
    if (!m->hybrid) return false;
    const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
    return L.n_slots < (int) m->g.n_expert;
}

bool Engine::streamed(int T) const {
    static_assert(kVerify <= kGemmT, "a decode window's rows never stream");
    return main_hybrid && use_mmq && T > hybrid_t && T > kGemmT;
}

void Engine::count_rows(int n) {
    const int Kp = (int) m->top_k;
    for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
        if (!row_ids[li].empty())
            for (int e = 0; e < n * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
}

void Engine::after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
    if (!m->hybrid) return;
    count_rows(n);
    if (pos() % kRebalanceEvery == 0) {
        CK(cudaStreamSynchronize(st));
        rebalance(8);
    }
}

void Engine::alloc_session(Sess& ss) const {
    const auto& g = m->g;
    const size_t C = (size_t) g.ssm_conv_channels;
    for (size_t l = 0; l < m->layers.size(); ++l) {
        const Layer& L = m->layers[l];
        const bool here = l >= l0 && l < l1;   // another stage's layer: nothing here
        if (L.attn) {
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
            ss.kc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
            ss.vc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
        } else {
            ss.conv.push_back(here ? dzero<float>(C * (g.ssm_d_conv - 1)) : nullptr);
            ss.S.push_back(here ? dzero<float>((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) : nullptr);
            ss.kc.push_back(nullptr);
            ss.vc.push_back(nullptr);
        }
    }
    if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers), on the last stage
        const bool here = lst == this;
        ss.conv.push_back(nullptr);
        ss.S.push_back(nullptr);
        ss.kc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
        ss.vc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
    }
    ss.hlast = dzero<float>((size_t) g.n_embd);
}

void Engine::select(int i) {
    for_each([&](Engine& e) { e.select_own(i); });
}

void Engine::select_own(int i) {
    if (i == cur) return;
    cur = i;
    load_cur();
}

void Engine::load_cur() {
    Sess& ss = sess[(size_t) cur];
    conv = ss.conv;
    S = ss.S;
    kc = ss.kc;
    vc = ss.vc;
    hlast = ss.hlast;
    ss.used = ++use_clock;
    set_delta_own(ss.rdelta);
}

void Engine::set_delta_own(int32_t d) {
    sess[(size_t) cur].rdelta = d;
    if (!d_delta) return;
    hpin[60] = d;
    CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
}

void Engine::init(const Model& model, int ctx_, int tmax_, int n_sessions, bool vision_, bool snapshots) {
    m = &model;
    ctx = ctx_;
    n_sess = std::max(1, std::min(n_sessions, kVerify));
    vision = vision_;
    tmax = std::max(tmax_, kVerify);
    on();
    const auto& g = m->g;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd;
    gdn_sh = lamina::core::gdn_shape(g);
    st = stream_new();
    make_activations();
    setup_mmq();
    make_gemm();
    make_grouping();
    make_attention();
    make_verify_gdn();
    if (m->has_mtp) make_mtp();
    make_sessions();
    if (vision) {
        d_mtab = dzero<int32_t>((size_t) ctx * 3);
        d_map = dzero<int32_t>(T);
        CK(hmalloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
    }
    d_delta = dzero<int32_t>(1);
    if (nxt != nullptr) ev_hand = event_new();
    if (split) {
        ev_tb = event_new(cudaEventDefault);
        ev_te = event_new(cudaEventDefault);
    }
    for (int i = 0; i < 2 && split; ++i) {
        if (nxt != nullptr) ev_out[i] = event_new();
        if (l0 > 0) {
            x_in[i] = dzero<float>(T * N);
            ev_free[i] = event_new();
        }
    }
    cur = 0;
    load_cur();
    if (snapshots) make_snapshots();
    CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    std::fprintf(stderr, "lamina: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                 m->has_mtp ? ", MTP block loaded" : "", (double) fr / (1 << 30));
}

void Engine::make_activations() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, m->top_k);
    const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
    const size_t C = (size_t) g.ssm_conv_channels;
    x = dzero<float>(T * N);
    h = dzero<float>(T * N);
    y = dzero<float>(T * N);
    hmain = dzero<float>(T * N);
    qkv = dzero<float>(T * C);
    hc = dzero<float>(T * C);
    z = dzero<float>(T * g.ssm_value_dim);
    alpha = dzero<float>(T * g.ssm_v_heads);
    beta = dzero<float>(T * g.ssm_v_heads);
    gdn_y = dzero<float>(T * g.ssm_value_dim);
    qg = dzero<float>(T * 2 * g.n_head * g.head_dim);
    kx = dzero<float>(T * g.n_head_kv * g.head_dim);
    vx = dzero<float>(T * g.n_head_kv * g.head_dim);
    q = dzero<float>(T * g.n_head * g.head_dim);
    gate = dzero<float>(T * g.n_head * g.head_dim);
    att = dzero<float>(T * g.n_head * g.head_dim);
    logits_r = dzero<float>(T * (g.n_expert + 1));
    eparts = dzero<float>(T * Kp * N);
    moe_out = dzero<float>(T * N);
    sg = dzero<float>(T * FW);
    // the prompt attention's parts (q36a::Parts) in the larger of the two, which the layer fills after its attention
    fa_scratch_n = std::max(T * Kp * N, T * (size_t) FW);
    fa_scratch = T * Kp * N >= T * (size_t) FW ? eparts : sg;
    su = dzero<float>(T * FW);
    shh = dzero<float>(T * FW);
    sy = dzero<float>(T * N);
    sgate = dzero<float>(T);
    ewts = dzero<float>(T * Kp);
    logits = dzero<float>((size_t) kVerify * g.n_vocab);
    const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW});
    CK(dmalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
    CK(dmalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
    if (il_mode) {
        CK(dmalloc(&q8_il, K::native_q8_1_il_bytes(max_in, 8)));
        CK(dmalloc(&xq_il, K::native_q8_1_il_bytes((int) N, 8)));
        for (const Layer& L : m->layers)
            for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up,
                                 &L.sh_down, &L.ffn_gate, &L.ffn_up, &L.ffn_down})
                il_quant = il_quant || (w->d != nullptr && w->type != GgmlType::Q8_0 && il_pays(w->type, 3));
    }
    x16 = dzero<__half>(T * (size_t) max_in);
    // the F32 projections' widest output: the router with the
    // shared expert's gate (n_expert + 1), or GDN alpha / beta
    sk_part = dzero<float>((size_t) kSplitK * T * (size_t) std::max<int64_t>(g.n_expert + 1, g.ssm_v_heads));
}

void Engine::setup_mmq() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, Kp = (size_t) std::max<int64_t>(1, m->top_k), FF = (size_t) g.n_ff;
    const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
    const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW});
    const bool mmq_built = MMQ::built() && std::getenv("LAMINA_Q36_NO_MMQ") == nullptr;
    use_mmq = mmq_built && m->moe;   // the prompt's experts on MMQ
    auto mmq_ok = [&](const Layer& L) {
        return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
               MMQ::fits(L.L.d_type, g.n_embd);
    };
    for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
    if (m->has_mtp) use_mmq = use_mmq && mmq_ok(m->mtp);
    if (mmq_built) {   // the prompt's projections on MMQ (apply)
        mctx = std::make_unique<MMQ::Context>();
        CK(dmalloc(&mq_dx, MMQ::q8_bytes(T, max_in)));
    }
    if (use_mmq) {
        const int64_t ne = (int64_t) T * Kp;
        rcnt = dzero<int32_t>((size_t) g.n_expert);
        rcur = dzero<int32_t>((size_t) g.n_expert);
        rbounds = dzero<int32_t>((size_t) g.n_expert + 1);
        rmax = dzero<int32_t>(1);
        ident_rows = MMQ::ids_table_rows(ne);
        ident = dzero<int32_t>((size_t) ident_rows);
        rinv = dzero<int32_t>((size_t) ne);
        CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before
                                       // the iota on the non-blocking stream
        MMQ::iota(ident, ident_rows, st);
        CK(dmalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
        CK(dmalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
        mq_gu = dzero<float>((size_t) ne * 2 * FF);
        mq_h = dzero<float>((size_t) ne * FF);
    }
    if (m->moe)
        std::fprintf(stderr, "lamina: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
}

void Engine::make_gemm() {
    int64_t big = 0;
    auto take = [&](const Layer& L) {
        for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
            big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
    };
    for (const Layer& L : m->layers) take(L);
    if (m->has_mtp) {
        take(m->mtp);
        big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
    }
    gemm.init(st);
    constexpr size_t kGemmWs = 32u << 20;   // the products' scratch, as the Flash-Next prompt path's
    uint16_t* gscr = dzero<uint16_t>((size_t) big);
    void* gws = nullptr;
    CK(dmalloc(&gws, kGemmWs));
    gemm.set_buffers(gscr, big, gws, kGemmWs);
    gscratch = {gws, kGemmWs};
}

void Engine::make_grouping() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, Kp = (size_t) std::max<int64_t>(1, m->top_k), FF = (size_t) g.n_ff;
    CK(dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
    ids = dzero<int32_t>(T * Kp);
    grp_ptr = dzero<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
    grp_start = dzero<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
    n_groups = dzero<int32_t>(1);
    ent_dst = dzero<int32_t>(T * Kp);
    ent_tok = dzero<int32_t>(T * Kp);
    tok = dzero<int32_t>(T);
    pos0 = dzero<int32_t>(1);
    pick = dzero<int32_t>(kVerify);
    amv = dzero<float>((size_t) kArgBlocks * kVerify);
    ami = dzero<int32_t>((size_t) kArgBlocks * kVerify);
    CK(hmalloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
}

void Engine::make_verify_gdn() {
    const auto& g = m->g;
    const size_t C = (size_t) g.ssm_conv_channels;
    for (size_t l = 0; l < m->layers.size(); ++l) {   // the verify windows' GDN inputs
                                                      // (one set, whichever session runs)
        const Layer& L = m->layers[l];
        if (L.attn || l < l0 || l >= l1) {
            for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
        } else {
            v_qkv.push_back(dzero<float>((size_t) kVerify * C));
            v_hc.push_back(dzero<float>((size_t) kVerify * C));
            v_alpha.push_back(dzero<float>((size_t) kVerify * g.ssm_v_heads));
            v_beta.push_back(dzero<float>((size_t) kVerify * g.ssm_v_heads));
        }
    }
}

void Engine::make_mtp() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd;
    mtp_cat = dzero<float>(T * 2 * N);
    hmtp = dzero<float>(T * N);
    logits_m = dzero<float>((size_t) g.n_vocab);
    tok_m = dzero<int32_t>(T);
    pos0_m = dzero<int32_t>(1);
    pick_m = dzero<int32_t>(1);
    p_draft = dzero<float>(1);
}

void Engine::make_sessions() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax;
    const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
    const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW});
    sess.resize((size_t) n_sess);
    gsets.resize((size_t) n_sess * 2);
    n_ad = (int) m->loras.size();
    if (n_ad > 0) {
        d_lscale = dzero<float>((size_t) kVerify * n_ad);
        h_lscale.assign((size_t) kVerify * n_ad, 0.f);
        const size_t ks_max = (size_t) (max_in + q36lora::kChunk - 1) / q36lora::kChunk;
        l_part = dzero<float>(ks_max * kVerify * q36lora::kMaxR);
        l_t = dzero<float>(T * q36lora::kMaxR);   // a prompt chunk's t (one pair a GEMM)
        l_dab = dzero<float>((size_t) kVerify * 2 * g.ssm_v_heads);
    }
    {   // the sessions' caches: said before they fail (a slot's K / V at the context, in the --kv format, for the
        // attention layers and the MTP block, and its recurrent state)
        size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
        for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
        const size_t per = (size_t) g.n_head_kv * m->kv_row() * 2 * (size_t) ctx * n_attn +
                           (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
        size_t fr0 = 0, tot0 = 0;
        CK(lamina::core::device_mem_info(&fr0, &tot0));
        if (n_sess > 1)
            std::fprintf(stderr,
                         "lamina: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                         "all), %.2f GiB free before them\n",
                         n_sess, (double) per / (1 << 30), ctx, (double) per * n_sess / (1 << 30),
                         (double) fr0 / (1 << 30));
        if (n_sess > 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
            std::fprintf(stderr,
                         "lamina: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                         "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n",
                         n_sess, ctx, (double) per / (1 << 30), (double) fr0 / (1 << 30));
            throw Fatal{1};
        }
    }
    for (Sess& ss : sess) alloc_session(ss);
    if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
        const size_t ns = sess[0].conv.size();
        std::vector<float*> hcs(ns * (size_t) n_sess), hs(hcs);
        std::vector<__half*> hk(ns * (size_t) n_sess), hv(hk);
        for (size_t li = 0; li < ns; ++li)
            for (int s_ = 0; s_ < n_sess; ++s_) {
                hcs[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                hk[li * n_sess + s_] = sess[(size_t) s_].kc[li];
                hv[li * n_sess + s_] = sess[(size_t) s_].vc[li];
            }
        auto upload = [](void** dst, const void* src, size_t bytes) {
            CK(dmalloc(dst, bytes));
            CK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
        };
        upload((void**) &d_conv_tab, hcs.data(), hcs.size() * sizeof(float*));
        upload((void**) &d_S_tab, hs.data(), hs.size() * sizeof(float*));
        upload((void**) &d_kc_tab, hk.data(), hk.size() * sizeof(__half*));
        upload((void**) &d_vc_tab, hv.data(), hv.size() * sizeof(__half*));
        d_rcell = dzero<int32_t>(kVerify);
        d_rslot = dzero<int32_t>(kVerify);
        d_rdelta = dzero<int32_t>(kVerify);
        d_gslot = dzero<int32_t>(kVerify);
        d_grow0 = dzero<int32_t>(kVerify);
        d_gcnt = dzero<int32_t>(kVerify);
        CK(hmalloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocDefault));
    }
}

void Engine::make_snapshots() {
    const auto& g = m->g;
    const size_t C = (size_t) g.ssm_conv_channels;
    size_t at = 0;
    for (size_t l = 0; l < conv.size(); ++l) {
        snap_at.push_back(at);
        if (conv[l])
            at += C * (g.ssm_d_conv - 1) * 4 + (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
    }
    snap = dzero<uint8_t>((size_t) state_bytes_own());
    snap_end = dzero<uint8_t>((size_t) state_bytes_own());
    st_snap = stream_new();
    ev_snap = event_new();
    ev_landed = event_new();
    ev_landed_end = event_new();
    // (a GDN layer's part: its conv history and state; a tail: hlast's part and the word)
    ring_slot = ((C * (g.ssm_d_conv - 1) + (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) * 4 + 255) &
                ~(size_t) 255;
    tail_slot = ((size_t) g.n_embd * 4 + 4 + 255) & ~(size_t) 255;
    ring = dzero<uint8_t>(kRingSlots * ring_slot);
    tail = dzero<uint8_t>(kMaxMarks * tail_slot);
    ev_ring_in = event_new();
    for (cudaEvent_t& e : ev_ring_free) e = event_new();
    ev_tail_free = event_new();
}

void Engine::reset() {
    for_each([](Engine& e) { e.reset_own(); });
}

void Engine::reset_own() {
    const auto& g = m->g;
    for (size_t l = 0; l < conv.size(); ++l) {
        if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
        if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
    }
    CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
    CK(cudaStreamSynchronize(st));
    sess[(size_t) cur].pos = 0;
    set_delta_own(0);
}

void Engine::mm(const Mat& w, const float* xin, float* out, int T) {
    prep(xin, w.n_in, T, q8);
    apply(w, q8, out, T);
}

void Engine::prep(const float* xin, int n, int T, void* xq81) {
    if (T > kGemmT) {
        px = xin;
        pn = n;
        pq = -1;
        p16 = false;
    } else {
        quant(xin, n, T, xq81);
    }
}

void Engine::quant(const float* xin, int n, int T, void* xq81) {
    bool* ok = il_ok(xq81);
    if (ok && il_mode && il_quant && T >= 2 && T <= 8) {
        K::native_quantize_q8_1_il(xin, xq81, il_buf(xq81), n, T, st);
        *ok = true;
        return;
    }
    if (ok) *ok = false;
    K::native_quantize_q8_1(xin, xq81, n * T, 1, st);
}

void Engine::il_stale(const void* p) {
    if (bool* ok = il_ok(p)) *ok = false;
}

bool Engine::il_pays(int type, int T) {
    switch (type) {
        case GgmlType::Q6_K: return T >= 2;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::IQ4_XS: return T >= 3;
        case GgmlType::Q8_0: return T >= 4;
        default: return false;
    }
}

void Engine::prep_in(int T) {
    if (xq_ready && T <= kGemmT) {
        xq_ready = false;
        return;
    }
    xq_ready = false;
    prep(h, (int) m->g.n_embd, T, xq);
}

void Engine::mmq(const Mat& w, const void* xq81, float* out, int T) {
    if (bool* ok = il_ok(xq81); ok && il_mode && T >= 2 && T <= 8 && il_pays(w.type, T)) {
        if (!*ok) {   // these rows' interleaved copy, on its first use
            K::native_q8_1_il_from(xq81, il_buf(xq81), w.n_in, T, st);
            *ok = true;
        }
        K::native_mmvq_il(w.type, w.d, xq81, il_buf(xq81), out, w.n_in, w.n_out, T, st, il_mode == 2);
        return;
    }
    const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
    for (int c0 = 0; c0 < T; c0 += 8) {
        const int nc = std::min(8, T - c0);
        K::native_mmvq(w.type, w.d, (const char*) xq81 + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                       nc, st);
    }
}

void Engine::lora_rows(const int* rows, int T) {
    if (n_ad == 0) return;
    std::vector<float> tab((size_t) kVerify * n_ad, 0.f);
    bool live = false;
    for (int r = 0; r < kVerify; ++r) {
        const int s_ = rows == nullptr ? cur : r < T ? rows[r] : -1;
        if (s_ < 0) continue;
        const std::vector<float>& sc = sess[(size_t) s_].lora;
        for (int a = 0; a < n_ad && a < (int) sc.size(); ++a) {
            tab[(size_t) r * n_ad + a] = sc[(size_t) a];
            live = live || sc[(size_t) a] != 0.f;
        }
    }
    for_each([&](Engine& e) {
        e.lora_live = live;
        if (tab == e.h_lscale) return;
        e.h_lscale = tab;
        CK(cudaMemcpyAsync(e.d_lscale, e.h_lscale.data(), tab.size() * 4, cudaMemcpyHostToDevice, e.st));
    });
}

void Engine::pass_chunk(int T, int64_t p0, int heads, int slot) {
    const size_t bytes = (size_t) T * m->g.n_embd * 4;
    for (Engine *e = this, *prev = nullptr; e != nullptr; prev = e, e = e->nxt) {
        e->on();
        if (prev != nullptr) {
            CK(cudaStreamWaitEvent(e->st, prev->ev_out[slot], 0));
            CK(cudaMemcpyAsync(e->x, e->x_in[slot], bytes, cudaMemcpyDeviceToDevice, e->st));
            CK(cudaEventRecord(e->ev_free[slot], e->st));
        }
        if (timing) CK(cudaEventRecord(e->ev_tb, e->st));
        e->forward(T, p0, heads, false, false);
        if (timing && e->nxt != nullptr) CK(cudaEventRecord(e->ev_te, e->st));   // (the last stage's: with its MTP)
        if (Engine* n = e->nxt) {   // the input the next stage copied two chunks ago is free again
            CK(cudaStreamWaitEvent(e->st, n->ev_free[slot], 0));
            CK(cudaMemcpyPeerAsync(n->x_in[slot], n->dev, e->x, e->dev, bytes, e->st));
            CK(cudaEventRecord(e->ev_out[slot], e->st));
        }
    }
    on();
}

void Engine::commit(int n_keep) {
    for_each([&](Engine& e) { e.commit_own(n_keep); });
}

void Engine::stream_begin(const std::vector<int>& seq) {
    stream_seq = seq;
    stream_pos = 0;
    for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
}

void Engine::stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % 2, after its last reader
    const int b = i % 2;
    const Layer& L = layer_at(stream_seq[(size_t) i]);
    CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
    // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
    // of consecutive experts from the same source in one copy each
    const int ne = (int) m->g.n_expert;
    const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
    // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
    // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
    if (2 * L.n_slots < ne) {
        CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
    } else {
        for (int ea = 0; ea < ne;) {
            const bool held = H.slot_of[(size_t) ea] >= 0;
            int eb = ea + 1;
            if (held)   // consecutive slots holding consecutive experts
                while (eb < ne && H.slot_of[(size_t) eb] == H.slot_of[(size_t) eb - 1] + 1) ++eb;
            else
                while (eb < ne && H.slot_of[(size_t) eb] < 0) ++eb;
            const size_t n = (size_t) (eb - ea) * L.stride;
            if (held)
                CK(cudaMemcpyAsync(stage[b] + (size_t) ea * L.stride,
                                   L.blobs + (size_t) H.slot_of[(size_t) ea] * L.stride, n, cudaMemcpyDeviceToDevice,
                                   cst));
            else
                CK(cudaMemcpyAsync(stage[b] + (size_t) ea * L.stride, L.hblobs + (size_t) ea * L.stride, n,
                                   cudaMemcpyHostToDevice, cst));
            ea = eb;
        }
    }
    CK(cudaEventRecord(ev_copy[b], cst));
}

const uint8_t* Engine::stream_take(int li) {
    if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
        std::fprintf(stderr, "lamina: the expert stream is out of step (layer %d)\n", li);
        throw Fatal{1};
    }
    const int b = stream_pos % 2;
    CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
    return stage[b];
}

void Engine::stream_done() {
    const int b = stream_pos % 2;
    CK(cudaEventRecord(ev_used[b], st));
    if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
    ++stream_pos;
}

void Engine::moe_hybrid_gpu(const Layer& L, size_t li, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, Kp = (int) m->top_k;
    const int64_t n_ent = (int64_t) T * Kp;
    CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(ev_route, st));
    group_entries(L, hy[li].slot_of_d, T);
    if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
    K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert),
                             n_ent, xq, (int64_t) (N / 32) * kQ8_1Bytes, escr, eparts, st);
}

void Engine::rebalance(int max_swaps) {
    static const bool off = std::getenv("LAMINA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
    if (!m->hybrid || off || warming) return;
    const int64_t ne = m->g.n_expert;
    struct Swap {
        double gain;
        int li, ex, slot;
    };
    std::vector<Swap> swaps;
    for (size_t li = 0; li < hy.size(); ++li) {
        const Hy& H = hy[li];
        const int n_slots = layer_at((int) li).n_slots;
        if (n_slots <= 0 || n_slots >= ne) continue;
        std::vector<int> order((size_t) ne);
        for (int ex = 0; ex < ne; ++ex) order[(size_t) ex] = ex;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
        // the residents lowest score first: the slots to give away
        std::vector<int> victims;
        for (int s = 0; s < n_slots; ++s) victims.push_back(s);
        std::sort(victims.begin(), victims.end(), [&](int a, int b) {
            return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
        });
        // the top n_slots' experts outside the slots, highest first, each for the next victim while it scores
        // more (the victims are then outside the top n_slots themselves)
        size_t vi = 0;
        for (int i = 0; i < n_slots && vi < victims.size() && (int) vi < max_swaps; ++i) {
            const int ex = order[(size_t) i];
            if (H.slot_of[(size_t) ex] >= 0) continue;
            const int s = victims[vi];
            const double gain = H.score[(size_t) ex] - H.score[(size_t) H.exp_in_slot[(size_t) s]];
            if (gain <= 0) break;
            swaps.push_back({gain, (int) li, ex, s});
            ++vi;
        }
    }
    if ((int) swaps.size() > max_swaps) {
        std::partial_sort(swaps.begin(), swaps.begin() + max_swaps, swaps.end(),
                          [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        swaps.resize((size_t) max_swaps);
    }
    std::vector<char> changed(hy.size(), 0);
    for (const Swap& w : swaps) {
        Hy& H = hy[(size_t) w.li];
        const Layer& L = layer_at(w.li);
        H.slot_of[(size_t) H.exp_in_slot[(size_t) w.slot]] = -1;
        H.slot_of[(size_t) w.ex] = w.slot;
        H.exp_in_slot[(size_t) w.slot] = w.ex;
        CK(cudaMemcpyAsync(L.blobs + (size_t) w.slot * L.stride, L.hblobs + (size_t) w.ex * L.stride, L.L.bytes,
                           cudaMemcpyHostToDevice, st));
        ++hy_swaps;
        changed[(size_t) w.li] = 1;
    }
    for (size_t li = 0; li < hy.size(); ++li) {
        Hy& H = hy[li];
        if (changed[li])
            CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
        for (double& v : H.score) v *= 0.5;
    }
    CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
}

void Engine::set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                        const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta) {
    for_each([&](Engine& e) { e.set_images_own(rows, cell_row, mrope, n_prompt, delta); });
}

void Engine::set_images_own(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                            const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta) {
    const size_t need = takes_rows() ? rows.size() : 0;
    if (need > img_cap) {
        CK(cudaDeviceSynchronize());
        if (d_img) CK(dfree(d_img));
        CK(dmalloc((void**) &d_img, need * 4));
        img_cap = need;
    }
    if (need > 0) CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
    img_map = cell_row;
    img_prompt_cells = n_prompt;
    img_active = true;
    set_delta_own(delta);
}

void Engine::clear_images() {
    for_each([](Engine& e) { e.clear_images_own(); });
}

void Engine::clear_images_own() {
    img_map.clear();
    img_active = false;
    img_prompt_cells = 0;
    mtab_now = nullptr;
    map_on = false;
    set_delta_own(0);
}

void Engine::pictures(int64_t c0, int T) {
    for_each([&](Engine& e) { e.chunk_pictures(c0, T); });
}

void Engine::pictures_off() {
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->mtab_now = nullptr;
        e->map_on = false;
    }
}

void Engine::chunk_pictures(int64_t c0, int T) {
    mtab_now = nullptr;
    map_on = false;
    if (!img_active) return;
    if (c0 < img_prompt_cells) mtab_now = d_mtab;
    bool any = false;
    for (int j = 0; j < T; ++j) {
        const int64_t c = c0 + j;
        const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
        h_map[j] = v;
        any = any || v >= 0;
    }
    if (any && takes_rows()) {
        CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        map_on = true;
    }
}

void Engine::run_graph_key(int key, const std::function<void()>& body) {
    if (!use_graph) {
        body();
        return;
    }
    constexpr int kLoraKeys = 100000;   // the LoRA kernels' graphs: keys of their own, above every row count's
    graph_run(row_graphs[key + (lora_live ? kLoraKeys : 0)], body);
}

void Engine::run_rows(const Group* gr, int G, bool verify) {
    CK(cudaStreamSynchronize(st));   // the pinned staging is free again
    int64_t pmax = 0;
    int T = 0;
    int row_sess[kVerify];
    for (int g = 0; g < G; ++g) {
        const Sess& ss = sess[(size_t) gr[g].slot];
        hrow[40 + g] = gr[g].slot;
        hrow[48 + g] = T;
        hrow[56 + g] = gr[g].n;
        for (int j = 0; j < gr[g].n; ++j) {
            hrow[T] = gr[g].tok[j];
            hrow[8 + T] = (int32_t) (ss.pos + j);
            hrow[16 + T] = gr[g].slot;
            hrow[24 + T] = ss.rdelta;
            row_sess[T] = gr[g].slot;
            ++T;
        }
        pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
    }
    lora_rows(row_sess, T);   // each row its own request's adapters
    CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
    mtab_now = nullptr;
    map_on = false;
    rows_mode = true;
    rows_G = G;
    rows_deferred = true;
    run_graph_key((verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
    rows_deferred = false;
    rows_mode = false;
    CK(cudaMemcpyAsync(hrow + 32, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int r = 0; r < T; ++r) rows_pick[r] = hrow[32 + r];
    if (!verify)
        for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
    rows_G_last = G;
    if (m->hybrid) {
        count_rows(T);
        if (++win_count % kRebalanceEvery == 0) rebalance(8);
    }
}

void Engine::step_rows(const Row* rows, int nb) {
    Group gr[kVerify];
    for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
    run_rows(gr, nb, false);
}

void Engine::copy_session(int src, int dst) {
    for_each([&](Engine& e) { e.copy_session_own(src, dst); });
}

void Engine::copy_session_own(int src, int dst) {
    if (src == dst) return;
    const auto& g = m->g;
    const Sess& a = sess[(size_t) src];
    Sess& b = sess[(size_t) dst];
    const size_t C = (size_t) g.ssm_conv_channels;
    const size_t row = (size_t) ctx * m->kv_row(), used = (size_t) a.pos * m->kv_row();   // a KV head's cells
    for (size_t l = 0; l < a.conv.size(); ++l) {
        if (a.conv[l]) {
            CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                               cudaMemcpyDeviceToDevice, st));
        }
        if (a.kc[l] && a.pos > 0) {
            CK(cudaMemcpy2DAsync(b.kc[l], row, a.kc[l], row, used, (size_t) g.n_head_kv, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpy2DAsync(b.vc[l], row, a.vc[l], row, used, (size_t) g.n_head_kv, cudaMemcpyDeviceToDevice, st));
        }
    }
    CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaStreamSynchronize(st));
    b.pos = a.pos;
    b.rdelta = a.rdelta;
    b.live = a.live;
    b.imgs = a.imgs;
    b.lora = a.lora;
    if (dst == cur) load_cur();
}

uint64_t Engine::state_bytes_own() const {
    const auto& g = m->g;
    uint64_t n = (uint64_t) g.n_embd * 4 + out_bytes();
    for (size_t l = 0; l < conv.size(); ++l)
        if (conv[l])
            n += (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4 +
                 (uint64_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
    return n;
}

uint64_t Engine::state_bytes() const {
    uint64_t n = 0;
    for (const Engine* e = this; e != nullptr; e = e->nxt) n += e->state_bytes_own();
    return n;
}

bool Engine::state_copy_own(uint8_t* host, bool to_host) {
    const auto& g = m->g;
    bool ok = true;
    auto part = [&](void* d, size_t n) {
        ok = ok && soft(to_host ? cudaMemcpyAsync(host, d, n, cudaMemcpyDeviceToHost, st)
                                : cudaMemcpyAsync(d, host, n, cudaMemcpyHostToDevice, st));
        host += n;
    };
    for (size_t l = 0; l < conv.size(); ++l)
        if (conv[l]) {
            part(conv[l], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
            part(S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4);
        }
    part(hlast, (size_t) g.n_embd * 4);
    if (out_bytes() > 0) {   // the last stage: an image loaded brings its output back; a state saved here has none
        const size_t V4 = (size_t) g.n_vocab * 4;
        int32_t held = 0;
        if (!to_host) std::memcpy(&held, host + V4 + 4, 4);
        if (held == 1) {
            part(logits, V4);
            part(pick, 4);
        }
        ok = soft(cudaStreamSynchronize(st)) && ok;
        if (to_host) std::memset(host + V4, 0, 8);
        return ok;
    }
    return soft(cudaStreamSynchronize(st)) && ok;   // (a pageable buffer's copy has landed too)
}

bool Engine::state_copy(uint8_t* host, bool to_host) {
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        ok = e->state_copy_own(host, to_host) && ok;
        host += e->state_bytes_own();
    }
    on();
    return ok;
}

int Engine::ring_take() {
    const int s = ring_next;
    ring_next = (ring_next + 1) % kRingSlots;
    if (ring_used[s]) CK(cudaStreamWaitEvent(st, ev_ring_free[s], 0));
    return s;
}

void Engine::ring_out(int s, uint8_t* host, size_t bytes, const uint8_t* buf) {
    CK(cudaEventRecord(ev_ring_in, st));
    CK(cudaStreamWaitEvent(st_snap, ev_ring_in, 0));
    if (!soft(cudaMemcpyAsync(host, ring + (size_t) s * ring_slot, bytes, cudaMemcpyDeviceToHost, st_snap)))
        marks_lost.push_back(buf);
    CK(cudaEventRecord(ev_ring_free[s], st_snap));
    ring_used[s] = true;
}

void Engine::snap_rows(int r) {
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->snap_row = r;
        if (r > 0) {
            e->on();
            CK(cudaStreamWaitEvent(e->st, e->ev_landed, 0));
        }
    }
    if (r > 0) on();
}

void Engine::mark_rows(const std::vector<Mark>& ms) {
    uint64_t at = 0;   // (a stage's part of the buffer)
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->marks.clear();
        for (const Mark& k : ms) e->marks.push_back({k.row, k.host + at, k.host});
        at += e->state_bytes_own();
    }
}

void Engine::mark_tails() {
    const size_t N4 = (size_t) m->g.n_embd * 4, V4 = (size_t) m->g.n_vocab * 4;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        if (e->marks.empty()) continue;
        e->on();
        if (e->tail_used) CK(cudaStreamWaitEvent(e->st, e->ev_tail_free, 0));
        for (size_t k = 0; k < e->marks.size(); ++k)
            CK(cudaMemcpyAsync(e->tail + k * e->tail_slot,
                               e == lst ? e->hmain + (size_t) (e->marks[k].row - 1) * m->g.n_embd : e->hlast, N4,
                               cudaMemcpyDeviceToDevice, e->st));
        CK(cudaEventRecord(e->ev_ring_in, e->st));
        CK(cudaStreamWaitEvent(e->st_snap, e->ev_ring_in, 0));
        const size_t out = (size_t) e->state_bytes_own() - e->out_bytes();   // (where its output starts)
        for (size_t k = 0; k < e->marks.size(); ++k) {
            uint8_t* const host = e->marks[k].host;
            const uint8_t* const t = e->tail + k * e->tail_slot;
            bool ok = soft(cudaMemcpyAsync(host + out - N4, t, N4, cudaMemcpyDeviceToHost, e->st_snap));
            if (e->out_bytes() > 0)
                ok = soft(cudaMemcpyAsync(host + out + V4 + 4, t + N4, 4, cudaMemcpyDeviceToHost, e->st_snap)) && ok;
            if (!ok) e->marks_lost.push_back(e->marks[k].buf);
        }
        CK(cudaEventRecord(e->ev_tail_free, e->st_snap));
        e->tail_used = true;
        e->marks.clear();
    }
    on();
}

bool Engine::snap_state(uint8_t* host, bool pinned, bool end) {
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        ok = ok && soft(cudaStreamWaitEvent(e->st, end ? e->ev_landed_end : e->ev_landed, 0));
        uint8_t* at = end ? e->snap_end : e->snap;
        auto part = [&](const void* d, size_t n) {
            ok = ok && soft(cudaMemcpyAsync(at, d, n, cudaMemcpyDeviceToDevice, e->st));
            at += n;
        };
        const auto& g = m->g;
        for (size_t l = 0; l < e->conv.size(); ++l)
            if (e->conv[l]) {
                part(e->conv[l], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
                part(e->S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4);
            }
        part(e->hlast, (size_t) g.n_embd * 4);
    }
    on();
    return snap_send(host, 0, pinned, end) && ok;
}

void Engine::snap_wait() {
    if (snap == nullptr) return;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        if (e->split) (void) cudaSetDevice(e->dev);
        (void) cudaStreamSynchronize(e->st_snap);
    }
    if (split) (void) cudaSetDevice(dev);
    (void) cudaGetLastError();
    for (int i = 0; i < 2; ++i) {
        if (snap_to[i] != nullptr) std::memcpy(snap_to[i], snap_via[i], (size_t) state_bytes());
        snap_to[i] = nullptr;
    }
}

void Engine::snap_flush() {
    if (snap_to[0] != nullptr || snap_to[1] != nullptr) snap_wait();
}

void Engine::set_cells(int64_t p) {
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->sess[(size_t) e->cur].pos = p;
    }
}

uint64_t Engine::kv_bytes(int64_t cells) const {
    uint64_t n = 0;
    for (const Engine* e = this; e != nullptr; e = e->nxt)
        for (size_t l = 0; l < e->kc.size(); ++l)
            if (e->kc[l]) n += 2 * (uint64_t) m->g.n_head_kv * (uint64_t) cells * m->kv_row();
    return n;
}

bool Engine::kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) {
    return kv_range(0, cells, held, host, to_host);
}

bool Engine::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    const size_t H = (size_t) m->g.n_head_kv, kr = m->kv_row();
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        for (size_t l = 0; l < e->kc.size(); ++l) {
            if (!e->kc[l]) continue;
            for (__half* d : {e->kc[l], e->vc[l]})
                ok = ok && lamina::core::kv_rows_copy(d, H, (size_t) e->ctx, kr, lo, hi, held, host, to_host, e->st);
        }
        ok = soft(cudaStreamSynchronize(e->st)) && ok;
    }
    on();
    return ok;
}

void Engine::kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    size_t rows = 0;   // a KV head's cells of a layer's K or V
    for (const Engine* e = this; e != nullptr; e = e->nxt)
        for (size_t l = 0; l < e->kc.size(); ++l)
            if (e->kc[l]) rows += 2 * (size_t) m->g.n_head_kv;
    lamina::core::kv_rows_pack(copy, rows, m->kv_row(), lo, hi, held, out);
}

bool Engine::kv_from(int src, int64_t cells) {
    const size_t H = (size_t) m->g.n_head_kv, w = (size_t) cells * m->kv_row();
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        const Sess& a = e->sess[(size_t) src];
        const size_t row = (size_t) e->ctx * m->kv_row();
        for (size_t l = 0; l < e->kc.size() && src != e->cur && w > 0; ++l) {
            if (!e->kc[l]) continue;
            ok = ok && soft(cudaMemcpy2DAsync(e->kc[l], row, a.kc[l], row, w, H, cudaMemcpyDeviceToDevice, e->st)) &&
                 soft(cudaMemcpy2DAsync(e->vc[l], row, a.vc[l], row, w, H, cudaMemcpyDeviceToDevice, e->st));
        }
        ok = soft(cudaStreamSynchronize(e->st)) && ok;
    }
    on();
    return ok;
}

int Engine::spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                      const std::atomic<bool>* cancel, const lamina::kernels::SamplerParams* sp,
                      const std::vector<int32_t>* hist, const std::vector<int32_t>* look, const int32_t* follow) {
    const int N = (int) m->g.n_embd;
    Engine& L = *lst;   // the MTP block, the picks and hlast are the last stage's
    lora_rows(nullptr, 0);
    const bool lk = look != nullptr && !look->empty();
    const bool mtp = m->has_mtp && mtp_d > 0;
    if (lk) D = (int) look->size();
    if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos() % kRebalanceEvery) - 1);
    const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
    sync_all();
    L.on();
    L.draft_wide = since_out < kWideSpan;   // (the text's last tokens left the draft head's subset)
    float* seeds = L.mtp_seed();
    if (mtp) {
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at
        // pos
        for (int i = 0; i < (int) fix.size(); ++i) L.hpin[16 + i] = fix[(size_t) i];
        L.hpin[16 + fix.size()] = x_tok;
        L.hpin[1] = (int32_t) (pos() - (int64_t) fix.size());
        CK(cudaMemcpyAsync(L.tok_m, L.hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, L.st));
        CK(cudaMemcpyAsync(L.pos0_m, L.hpin + 1, 4, cudaMemcpyHostToDevice, L.st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, L.hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, L.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        L.forward_mtp(T0, pos() - (int64_t) fix.size(), seeds, D > 0 && !lk, false);   // (lk: its cache alone)
    }
    drafts.assign((size_t) D, 0);
    // a draft's pick, and with --spec-min-p whether the drafts so far are together sure enough (the product of
    // their probabilities under the draft head) to keep it, else the drafts end before it
    float joint = 1.f;
    auto take = [&](int d) {
        CK(cudaMemcpyAsync(L.hpin + 2, L.pick_m, 4, cudaMemcpyDeviceToHost, L.st));
        if (draft_min_p > 0.f) CK(cudaMemcpyAsync(L.hpin + 11, L.p_draft, 4, cudaMemcpyDeviceToHost, L.st));
        CK(cudaStreamSynchronize(L.st));
        drafts[(size_t) d] = L.hpin[2];
        if (draft_min_p <= 0.f) return;
        float p = 0.f;
        std::memcpy(&p, L.hpin + 11, 4);
        joint *= p;
        if (joint < draft_min_p) D = d;
    };
    if (lk) {   // the lookup's drafts: the chain skipped
        std::copy(look->begin(), look->begin() + D, drafts.begin());
        ++looked;
    } else if (D > 0) {
        take(0);
    }
    int last_row = T0 - 1;                 // the row of the previous MTP call whose output seeds the next draft
    for (int d = 1; d < D && !lk; ++d) {   // chained: (the block's own output, the last draft) at the next position
        L.hpin[0] = drafts[(size_t) d - 1];
        L.hpin[1] = (int32_t) (pos() + d);
        CK(cudaMemcpyAsync(L.tok_m, L.hpin, 4, cudaMemcpyHostToDevice, L.st));
        CK(cudaMemcpyAsync(L.pos0_m, L.hpin + 1, 4, cudaMemcpyHostToDevice, L.st));
        CK(cudaMemcpyAsync(seeds, L.hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        last_row = 0;
        if (L.mtp_graph)
            L.graph_run(L.draft_wide ? L.gs().gm1w : L.gs().gm1,
                        [&] { L.forward_mtp(1, pos() + d, seeds, true, L.use_graph); });
        else L.forward_mtp(1, pos() + d, seeds, true, false);
        take(d);
    }
    drafts.resize((size_t) D);
    on();
    // the verify window
    const int T = D + 1;
    hpin[16] = x_tok;
    for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
    CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    put_pos(pos());
    rows_deferred = true;
    pass([T](Engine& e) -> cudaGraphExec_t& { return e.gs().gv[T]; }, true, T, pos(), T, true);
    rows_deferred = false;
    L.on();
    if (sp == nullptr) {
        CK(cudaMemcpyAsync(L.hpin + 2, L.pick, (size_t) T * 4, cudaMemcpyDeviceToHost, L.st));
        CK(cudaStreamSynchronize(L.st));
    } else {   // (the tail: the text before x; hpin + 16 holds the window's tokens)
        L.sampler.pick(*sp, L.logits, T, (int) m->g.n_vocab, pos() + 1, hist->data(), (int64_t) hist->size() - 1,
                       hpin + 16, L.st, L.hpin + 2);
    }
    if (follow != nullptr) std::copy(follow, follow + T, L.hpin + 2);
    int a = 0;
    while (a < D && L.hpin[2 + a] == drafts[(size_t) a]) ++a;
    if (cancel != nullptr && cancel->load()) a = 0;
    for (int i = 0; i <= a; ++i) picks[i] = L.hpin[2 + i];
    on();
    note_token(x_tok);   // the rows kept join the text
    for (int i = 0; i < a; ++i) note_token(drafts[(size_t) i]);
    commit(a + 1);
    if (mtp) {   // (the seed of the block's next call)
        L.on();
        CK(cudaMemcpyAsync(L.hlast, L.hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        on();
    }
    advance(a + 1);
    after_rows(a + 1);
    return a;
}

void Engine::plan_ramp(const std::vector<float>& ms) {
    ramp.clear();
    const auto slow = std::max_element(ms.begin(), ms.end());
    const double g = slow == ms.begin() ? 1.0 : *slow / *std::max_element(ms.begin(), slow);
    const double least = kRampTile / (g - 1);   // a chunk under it grows by less than a tile (g 1: none grows)
    if (least < tmax)
        for (int r = std::max(kRampFirst, (int) std::ceil(least / kRampTile) * kRampTile); r < tmax;
             r = (int) (r * g) / kRampTile * kRampTile)
            ramp.push_back(r);
    std::string at, rows;
    for (const float t : ms) at += (at.empty() ? "" : " / ") + std::to_string((int) std::lround(t));
    for (const int r : ramp) rows += (rows.empty() ? "" : ", ") + std::to_string(r);
    std::fprintf(stderr, "lamina: a prompt chunk takes %s ms over the stages: %s\n", at.c_str(),
                 ramp.empty() ? "chunks of the same size" : ("the first chunks of " + rows + " rows").c_str());
}

void Engine::warmup() {
    const auto t0 = Clock::now();
    warming = true;
    const int32_t filler = 198;   // a newline: any token works
    // a split's stages timed on a chunk of tmax rows behind one of kRampFirst that loads their kernels, when the cache
    // holds both and the steps below: the ramp of a prompt's chunks; the ids spread over the vocabulary, so the
    // experts' routes spread as a text's do
    const bool timed = split && (int64_t) kRampFirst + tmax + kGemmT + 2 + kVerify <= ctx;
    std::vector<int32_t> toks((size_t) tmax + (timed ? kRampFirst : 0), filler);
    constexpr size_t kSpread = 7919;   // a prime
    if (timed)
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) (i * kSpread % (size_t) m->g.n_vocab);
    const std::function<Chunk(int64_t, int)> lead = [](int64_t i, int most) {
        Chunk c;
        c.T = i == 0 ? std::min(most, kRampFirst) : most;
        return c;
    };
    // with adapters, the steps twice: without them and with them (their graphs are others; the scales --lora gave,
    // or 1 each where they start at 0)
    const std::vector<float> keep = sess[(size_t) cur].lora;
    for (int round = 0; round < (n_ad > 0 ? 2 : 1); ++round) {
        if (n_ad > 0) {
            std::vector<float> w((size_t) n_ad, 0.f);
            if (round == 1)
                for (int a = 0; a < n_ad; ++a)
                    w[(size_t) a] = lora_default[(size_t) a] != 0.f ? lora_default[(size_t) a] : 1.f;
            sess[(size_t) cur].lora = w;
            reset();
        }
        timing = timed && round == 0;
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {}, timed ? &lead : nullptr);
        if (timing) {
            std::vector<float> ms;
            for_each([&](Engine& e) {
                float t = 0;
                CK(cudaEventElapsedTime(&t, e.ev_tb, e.ev_te));
                ms.push_back(t);
            });
            timing = false;
            plan_ramp(ms);
        }
        if (tmax > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
    }
    sess[(size_t) cur].lora = keep;
    sync_all();
    warming = false;
    for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
    hy_cpu = hy_gpu = hy_swaps = 0;
    hy_cpu_ms = 0;
    reset();
    std::fprintf(stderr, "lamina: warmed up in %.1f s (%s, a decode step%s%s)\n", ms_since(t0) / 1000.0,
                 timed ? "two prompt chunks" : "one prompt chunk", mtp_d > 0 ? ", a speculative step" : "",
                 n_ad > 0 ? "; without the LoRA adapters and with them" : "");
}

bool Engine::bias_row(const std::vector<lamina::program::TokenBias>& bias, const float*& row, std::string& err) {
    Engine& L = *lst;
    L.on();
    const bool ok = L.logit_bias.set(bias, m->g.n_vocab, row, err);
    on();
    return ok;
}

int Engine::greedy() {
    Engine& L = *lst;
    L.on();
    CK(cudaMemcpyAsync(L.hpin + 2, L.pick, 4, cudaMemcpyDeviceToHost, L.st));
    CK(cudaStreamSynchronize(L.st));
    on();
    return L.hpin[2];
}

int Engine::sampled(const lamina::kernels::SamplerParams& sp, const std::vector<int32_t>& hist) {
    Engine& L = *lst;
    L.on();
    int32_t t = -1;
    L.sampler.pick(sp, L.logits, 1, (int) m->g.n_vocab, pos(), hist.data(), (int64_t) hist.size(), nullptr, L.st, &t);
    on();
    return t;
}

void Engine::host_logits(std::vector<float>& out) {
    Engine& L = *lst;
    out.resize((size_t) m->g.n_vocab);
    L.on();
    CK(cudaMemcpyAsync(out.data(), L.logits, out.size() * 4, cudaMemcpyDeviceToHost, L.st));
    CK(cudaStreamSynchronize(L.st));
    on();
}

namespace {

/// Every expert of `L` in VRAM: its blobs taken from the model's weight range and zeroed, each expert's three parts
/// queued in `jobs` straight from the mapping to their places in its blob (expert_blob's layout) for upload_parallel
void in_vram(Model& m, Layer& L, int64_t ne, std::vector<lamina::core::Upload>& jobs) {
    L.blobs = m.weights.take(L.stride * (size_t) ne + kWeightPad);
    CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kWeightPad));
    for (int64_t e = 0; e < ne; ++e) {
        uint8_t* b = L.blobs + (size_t) e * L.stride;
        jobs.push_back({b, L.src_g + (size_t) e * L.src_gsz, L.src_gsz});
        jobs.push_back({b + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz});
        jobs.push_back({b + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz});
    }
    L.n_slots = (int) ne;
}

}   // namespace

bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, bool serve,
                   std::string& err) {
    if (!m.moe) return true;   // a dense FFN: no experts to place
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;   // the stage's layers (and the MTP block on the last)
    for (size_t l = E.l0; l < E.l1; ++l) all.push_back(&m.layers[l]);
    if (m.has_mtp && E.lst == &E) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kWeightPad;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const size_t reserve = vram_reserve(E.dev);
    // A loan asked of this card (kVramReserve, above) never changes where the experts go: an engine pushed into the
    // hybrid mode by the encoder's memory would write all its text slower for the pictures' sake.  With every
    // expert in VRAM the loan is of the VRAM left free, as much as that is.  In the hybrid mode it is the streamed
    // prompt path's staging buffers, or, without that path, VRAM the slots leave free past the reserve (loan_room).
    const size_t loan = (size_t) lamina::core::gpu_loan_asked(E.dev);
    const size_t loan_room = vram_gib >= 0 ? 0 : loan_keep(E.dev);
    const size_t budget =
        vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30)) : (fr > reserve ? fr - reserve : 0);
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the reserve at 256 MiB instead of 768, the desktop's share kept (said in the
    // log; --expert-vram sets the budget instead).  LAMINA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (size_t l = E.l0; l < E.l1; ++l) total_main += m.layers[l].stride * (size_t) ne + kWeightPad;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("LAMINA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t small_reserve = reserve > kVramReserve ? ((size_t) 256 << 20) + (reserve - kVramReserve)
                                                            : std::min(reserve, (size_t) 256 << 20);
        const size_t room = fr > small_reserve ? fr - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            budget2 = room;
            mtp_only = true;
            std::fprintf(stderr,
                         "lamina: the experts nearly fit: the VRAM reserve at %zu MiB (instead of %zu) so that "
                         "every main layer's experts fit; a driver or another program needing more VRAM later can "
                         "make it fail - --expert-vram GiB sets the experts' budget instead\n",
                         small_reserve >> 20, reserve >> 20);
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<lamina::core::Upload> jobs;
        for (Layer* L : all) in_vram(m, *L, ne, jobs);
        if (!lamina::core::upload_parallel(jobs, "the routed experts' upload", err)) return false;
        std::fprintf(stderr, "lamina: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
    namespace C = lamina::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    // (MMQ takes a batch of more than kGemmT rows: a --hybrid-rows under that streams from there too)
    E.hybrid_t = std::max(Engine::kGemmT, std::min(hybrid_t, E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    // the streamed prompt path's two staging buffers, a layer's experts each, in one block: idle between prompts, so
    // the block is what the image encoder borrows, as large as its loan where two layers are less
    const size_t stage_one = (max_layer + kWeightPad + 255) & ~(size_t) 255;
    size_t staging = E.use_mmq && E.main_hybrid ? 2 * stage_one : 0;
    if (loan > 0 && E.main_hybrid) {
        if (staging > 0) staging = std::max(staging, (loan + 255) & ~(size_t) 255);
        else if (budget2 > loan_room) budget2 -= loan_room;
    }
    size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
    if (slot_bytes + staging + ((size_t) 256 << 20) > fr)
        slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    }
    {   // what the hybrid mode allocates next (the staging pair, the CPU part's
        // outputs, the slots) against the VRAM the sessions and the context left: said
        // with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = staging + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) need += L->stride * (size_t) ne + kWeightPad;
            else need += (S > 0 ? (size_t) S * L->stride + kWeightPad : 0);
        }
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) +
                  " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies), first
    // checked against the RAM
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kWeightPad;
    {
        const lamina::platform::RamFit ram = lamina::platform::ram_fit(host);
        const std::string what = mtp_only ? "the MTP block's routed experts" : "the routed experts (in RAM, every one)";
        if (ram.total > 0)
            std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                         (double) host / kGiB, (double) ram.available / kGiB, (double) ram.total / kGiB);
        if (ram.too_much()) {
            err =
                ram.say(what, "with the layers over more GPUs (--second-gpu) or a shorter --max-context, every expert "
                              "fits in VRAM and none takes RAM");
            return false;
        }
        if (ram.tight())
            lamina::program::serve_warn(serve, ram.say(what, "close other programs, or fit every expert in VRAM (more "
                                                             "GPUs through --second-gpu, a shorter --max-context)"));
    }
    uint8_t* arena = nullptr;
    bool pinned = hmalloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (!pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) heap_new(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    std::vector<lamina::core::Upload> main_jobs;   // (the main layers' experts where they are all in VRAM)
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            in_vram(m, L, ne, main_jobs);
            continue;
        }
        L.hblobs = arena + off;
        off += L.stride * (size_t) ne + kWeightPad;
        std::memset(L.hblobs, 0, L.stride * (size_t) ne + kWeightPad);
        for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
        L.n_slots = S;
        if (S > 0) {
            L.blobs = m.weights.take(L.stride * (size_t) S + kWeightPad);
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kWeightPad));
            CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            H.slot_of[(size_t) s] = s;
            H.exp_in_slot[(size_t) s] = s;
        }
        H.score.assign((size_t) ne, 0.0);
        CK(dmalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    if (!main_jobs.empty()) {
        if (!lamina::core::upload_parallel(main_jobs, "the main layers' routed experts' upload", err)) return false;
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(hmalloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    E.cpu_out = lamina::core::hmapped<float>(T * Kp * N, &E.cpu_out_d);
    CK(hmalloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    E.h_miss = lamina::core::hmapped<int32_t>(T * Kp, &E.h_miss_d);
    CK(hmalloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    E.acts = (uint8_t*) heap_new(T * C::kNativeActBytes + 64);
    E.ev_route = event_new();
    if (staging) {
        E.cst = stream_new();
        CK(dmalloc(&E.stage[0], staging));
        CK(cudaMemset(E.stage[0], 0, staging));
        E.stage[1] = E.stage[0] + stage_one;
        E.stage_bytes = staging;
        for (int b = 0; b < 2; ++b) {
            E.ev_copy[b] = event_new();
            E.ev_used[b] = event_new();
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    E.host_pin = std::make_unique<C::HostPin>(C::CorePlacement(false).host());
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr,
                     "lamina: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only); %.1f s\n",
                     (double) total_main / (1 << 30), S, (long long) ne, ms_since(t0) / 1000.0);
    else
        std::fprintf(
            stderr,
            "lamina: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
            "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
            "staging); %.1f s\n",
            S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
            pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->threads(), (double) staging / (1 << 30),
            ms_since(t0) / 1000.0);
    return true;
}

}   // namespace lamina::qwen35
