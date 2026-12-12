// src/gemma4/gemma4_engine.cpp - the Gemma 4 engine's host methods (gemma4_engine.hpp): its buffers and cells, the
// prompt's read, the picks, the drafter's chain and the speculative window, the state the conversation cache keeps.
#include "gemma4_engine.hpp"

#include "lamina/core/device_memory.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace lamina::gemma4 {

using lamina::core::dalloc;
using lamina::core::dzero;

/// Every matrix of the model on MMQ: its format covered and its rows within the card's tiles (else a prompt chunk's
/// products stay on the MMVQ, in pieces of kMaxT rows)
bool mmq_takes(const Model& m) {
    if (!MMQ::built()) return false;
    auto ok = [](const Mat& w) { return w.d == nullptr || (MMQ::supported(w.type) && MMQ::fits(w.type, w.n_out)); };
    for (const Layer& L : m.layers) {
        for (const Mat* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down})
            if (!ok(*w)) return false;
        if (L.experts != nullptr && !(MMQ::supported(L.gl.gu_type) && MMQ::supported(L.gl.d_type) &&
                                      MMQ::fits(L.gl.gu_type, 2 * m.g.n_ff_exp) && MMQ::fits(L.gl.d_type, m.g.n_embd)))
            return false;
    }
    return true;
}

void Engine::init(Model& model, int64_t max_ctx, int prefill, uint64_t reserve) {
    m = &model;
    const Geometry& g = m->g;
    st = lamina::core::stream_new();
    tmax = std::max(kMaxT, prefill);   // (a picture's rows in one chunk: one more than --prefill's needs it raised)
    ring = g.n_swa + kMaxT;
    chunks_swa = (int) ((ring + kSwaChunkCells - 1) / kSwaChunkCells) + 1;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd;
    size_t q_w = 0, kv_w = 0, kv_swa = 0, ff = 0, hd_most = 0;
    for (const Layer& L : m->layers) {
        q_w = std::max(q_w, (size_t) L.n_head * L.hd);
        kv_w = std::max(kv_w, (size_t) L.n_kv * L.hd);
        if (!L.full) kv_swa = std::max(kv_swa, (size_t) L.n_kv * L.hd);
        ff = std::max(ff, (size_t) L.gate.n_out);
        hd_most = std::max(hd_most, (size_t) L.hd);
    }
    const Drafter& D = m->drafter;
    for (const Layer& L : D.layers) {
        q_w = std::max(q_w, (size_t) L.n_head * L.hd);
        ff = std::max(ff, (size_t) L.gate.n_out);
    }
    const size_t Kp = (size_t) std::max<int64_t>(1, g.top_k);
    for (float** b : {&x, &h, &h2, &ri, &o, &mlp, &moe, &hfin}) *b = dzero<float>(T * N);
    qp = dzero<float>(T * q_w);
    qr = dzero<float>(T * q_w);
    att = dzero<float>(T * q_w);
    kp = dzero<float>(T * kv_w);
    vp = dzero<float>(T * kv_w);
    fg = dzero<float>(T * ff);
    fu = dzero<float>(T * ff);
    hlast = dzero<float>(N);
    logits = dzero<float>((size_t) kMaxT * g.n_vocab);
    const int max_in = (int) std::max({N * 2, q_w, ff});                   // (the drafter's input: two rows' width)
    CK(lamina::core::dmalloc(&xq, K::native_q8_1_bytes(max_in, 1) * T));   // (a chunk's rows on the MMVQ too)
    CK(lamina::core::dmalloc(&xil, K::native_q8_1_il_bytes(max_in, kMaxT)));
    tok_pos = dzero<int32_t>(T + 1);
    pos0 = tok_pos;
    tok = tok_pos + 1;
    pick = dzero<int32_t>(kMaxT);
    CK(lamina::core::hmalloc(&hpin, (T + 1) * 4, cudaHostAllocDefault));
    argmax_scratch = dzero<uint8_t>(K::argmax_rows_scratch_bytes(kMaxT));
    if (g.moe()) {
        lg_r = dzero<float>(T * (size_t) g.n_expert);
        erows = dzero<float>(T * Kp * N);
        ewts = dzero<float>(T * Kp);
        ids = dzero<int32_t>(T * Kp);
        grp_ptr = dzero<unsigned long long>(T * Kp + 1);
        grp_start = dzero<int32_t>(T * Kp + 1);
        n_groups = dzero<int32_t>(1);
        ent_dst = dzero<int32_t>(T * Kp);
        ent_tok = dzero<int32_t>(T * Kp);
        CK(lamina::core::dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (kMaxT * Kp), g.n_ff_exp)));
    }
    if (tmax > kMaxT) {   // a prompt chunk's: the window layers' own K and V, MMQ's images and the experts' rows
        sk = dzero<__half>(T * kv_swa);
        sv = dzero<__half>(T * kv_swa);
        use_mmq = mmq_takes(*m);
        const size_t FE = (size_t) g.n_ff_exp, ne = T * Kp;
        if (use_mmq) {
            mctx = std::make_unique<MMQ::Context>();
            CK(lamina::core::dmalloc(&mq_x, std::max(MMQ::q8_bytes((int64_t) T, max_in),
                                                     g.moe() ? MMQ::q8_bytes((int64_t) ne, (int64_t) N) : 0)));
        }
        if (use_mmq && g.moe()) {
            const int E = (int) g.n_expert;
            rcnt = dzero<int32_t>((size_t) E);
            rcur = dzero<int32_t>((size_t) E);
            rbounds = dzero<int32_t>((size_t) E + 1);
            rmax = dzero<int32_t>(1);
            ident_rows = MMQ::ids_table_rows((int64_t) ne);
            ident = dzero<int32_t>((size_t) ident_rows);
            rinv = dzero<int32_t>(ne);
            CK(lamina::core::hmalloc(&hroute, ((size_t) E + 2) * 4, cudaHostAllocDefault));
            mq_gu = dzero<float>(ne * 2 * FE);
            mq_h = dzero<float>(ne * FE);
            CK(lamina::core::dmalloc(&mq_hq, MMQ::q8_bytes((int64_t) ne, (int64_t) FE)));
            gscr.bytes = K::gemm_scratch_bytes((int64_t) T, E);
            if (gscr.bytes > 0) gscr.p = dzero<uint8_t>(gscr.bytes);
            CK(cudaDeviceSynchronize());   // (ident's memset, on the legacy stream, before the iota on st)
            MMQ::iota(ident, ident_rows, st);
        }
        std::fprintf(stderr, "lamina: prompt chunks of %d rows, their products on %s\n", tmax,
                     use_mmq ? "MMQ (int8)" : "the MMVQ (a format or width MMQ does not take)");
    }
    // the context: --max-context's, else what the free VRAM above the reserve holds, up to the trained context (a
    // chunk's cells are the full layers' K and V and the decode attention's partials over it)
    size_t cell_bytes = 0;
    for (const Layer& L : m->layers)
        if (L.full) cell_bytes += 2 * (size_t) L.n_kv * L.hd * sizeof(__half);
    const size_t part_bytes = (size_t) kMaxT * g.n_head * (hd_most + 2) * sizeof(float);   // (a chunk's)
    if (max_ctx <= 0) {
        size_t fr = 0, tot = 0;
        CK(cudaDeviceSynchronize());
        CK(lamina::core::device_mem_info(&fr, &tot));
        const size_t ring_bytes = [&] {
            size_t b = (size_t) chunks_swa * part_bytes;
            for (const Layer& L : m->layers)
                if (!L.full) b += 2 * (size_t) L.n_kv * ring * L.hd * sizeof(__half);
            return b;
        }();
        const size_t room = fr > reserve + ring_bytes ? fr - reserve - ring_bytes : 0;
        max_ctx = std::min<int64_t>(g.n_ctx, (int64_t) (room / (kChunkCells * cell_bytes + part_bytes)) * kChunkCells);
        if (max_ctx < kChunkCells) {
            std::fprintf(stderr,
                         "lamina: the free VRAM (%.2f GiB above the %.2f GiB reserve) holds no context's cells "
                         "(--max-context N sets one)\n",
                         (double) room / (1ull << 30), (double) reserve / (1ull << 30));
            throw lamina::core::Fatal{1};
        }
    }
    ctx = std::max<int64_t>(kChunkCells, (max_ctx + kChunkCells - 1) / kChunkCells * kChunkCells);
    chunks_full = (int) (ctx / kChunkCells);
    if (vision) {
        d_map = dalloc<int32_t>((size_t) 2 * tmax);
        CK(lamina::core::hmalloc(&h_map, (size_t) 2 * tmax * sizeof(int32_t), cudaHostAllocDefault));
    }
    // the decode attention's partials: a window's rows' heads over the most chunks
    const size_t parts = (size_t) kMaxT * g.n_head * std::max(chunks_full, chunks_swa);
    pacc = dzero<float>(parts * hd_most);
    pm = dzero<float>(parts);
    pl = dzero<float>(parts);
    // the cells: a full layer's over the context, a window layer's ring
    cells.resize(m->layers.size());
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        LayerCells& c = cells[li];
        c.cap = (int) (L.full ? ctx : ring);
        c.ring = L.full ? 0 : (int) ring;
        const size_t n = (size_t) L.n_kv * c.cap * L.hd;
        c.k = dzero<__half>(n);
        c.v = dzero<__half>(n);
    }
    if (D.on) {
        const size_t DN = (size_t) D.g.n_embd;
        d_x = dzero<float>(DN);
        d_hn = dzero<float>(DN);
        d_h = dzero<float>(N);
        d_in = dzero<float>(2 * N);
        d_emb = dzero<float>(N);
        d_logits = dzero<float>((size_t) D.g.n_vocab);
        d_pick = dzero<int32_t>(1);
        d_pos = dzero<int32_t>(2);
        CK(lamina::core::hmalloc(&h_dpos, 4 * sizeof(int32_t), cudaHostAllocDefault));
    }
    CK(cudaDeviceSynchronize());
    std::fprintf(stderr, "lamina: %lld cells of context (the window layers' rings: %lld)\n", (long long) ctx,
                 (long long) ring);
}

void Engine::reset() {
    pos = 0;
    seq.clear();
}

int Engine::chunk_rows(int T) const {
    if (img == nullptr) return T;
    for (const auto& pc : img->pictures)
        if (pc.cell > pos && pc.cell < pos + T && pc.cell + pc.n > pos + T) return (int) (pc.cell - pos);
    return T;
}

void Engine::stage_pictures(int T) {
    map_on = false;
    if (img == nullptr || img->pictures.empty()) return;
    CK(cudaStreamSynchronize(st));   // (h_map's last copy read, d_img's last forward done)
    if (!img_held) {                 // the request's rows
        if (img->rows.size() > img_cap) {
            if (d_img != nullptr) CK(lamina::core::dfree(d_img));
            img_cap = img->rows.size();
            d_img = dalloc<float>(img_cap);
        }
        CK(cudaMemcpyAsync(d_img, img->rows.data(), img->rows.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        img_held = true;
    }
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos + t;
        h_map[t] = img->row(p);
        h_map[tmax + t] = (int32_t) p;
        map_on = map_on || h_map[t] >= 0;
    }
    for (const auto& pc : img->pictures)
        for (int64_t p = std::max(pc.cell, pos); p < std::min(pc.cell + pc.n, pos + T); ++p)
            h_map[tmax + (p - pos)] = (int32_t) (pc.cell + pc.n - 1);
    if (map_on) CK(cudaMemcpyAsync(d_map, h_map, (size_t) 2 * tmax * 4, cudaMemcpyHostToDevice, st));
}

int64_t Engine::feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk) {
    int64_t done = 0;
    img_held = false;
    while (done < n) {
        const int T = chunk_rows((int) std::min<int64_t>(tmax, n - done));
        put_tokens(toks + done, T);
        stage_pictures(T);
        forward(T, done + T == n ? 1 : 0);
        seq.insert(seq.end(), toks + done, toks + done + T);
        advance(T);
        done += T;
        if (on_chunk && !on_chunk(done)) break;
    }
    map_on = false;   // (the decode's forwards are text)
    return done;
}

void Engine::host_logits(int r, std::vector<float>& out) {
    const int64_t V = m->g.n_vocab;
    out.resize((size_t) V);
    CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * V, (size_t) V * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::host_picks(int n, int32_t* out) {
    CK(cudaMemcpyAsync(out, pick, (size_t) n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

int32_t Engine::pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist) {
    int32_t t = -1;
    const int64_t V = m->g.n_vocab;
    sampler.pick(sp, logits + (size_t) r * V, 1, (int) V, pos, hist.data(), (int64_t) hist.size(), nullptr, st, &t);
    return t;
}

std::vector<int32_t> Engine::draft(int32_t tok_x, const float* hn, int n) {
    std::vector<int32_t> out;
    if (!m->drafter.on || n <= 0 || pos <= 0) return out;
    CK(cudaStreamSynchronize(st));   // (h_dpos' last copy read)
    h_dpos[0] = (int32_t) pos;
    h_dpos[1] = (int32_t) pos - 1;
    h_dpos[2] = tok_x;
    CK(cudaMemcpyAsync(d_pos, h_dpos, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pick, h_dpos + 2, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_h, hn, (size_t) m->g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
    for (int i = 0; i < n; ++i) {
        if (use_graphs) {
            if (!gdraft) gdraft = lamina::core::graph_capture(st, [&] { draft_step(); });
            CK(cudaGraphLaunch(gdraft, st));
        } else {
            draft_step();
        }
        int32_t t = -1;
        CK(cudaMemcpyAsync(&h_dpos[3], d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        t = h_dpos[3];
        if (t < 0) break;
        out.push_back(t);
    }
    return out;
}

void Engine::keep_rows(const std::vector<int32_t>& win, int n) {
    seq.insert(seq.end(), win.begin(), win.begin() + n);
    advance(n);
    CK(cudaMemcpyAsync(hlast, hfin + (size_t) (n - 1) * m->g.n_embd, (size_t) m->g.n_embd * 4, cudaMemcpyDeviceToDevice,
                       st));
}

// ---- the state the conversation cache keeps: each window layer's ring (K then V), then hlast, then the logits of a
// prompt's end and whether they are there
uint64_t Engine::state_bytes() const {
    uint64_t b = 0;
    for (size_t li = 0; li < m->layers.size(); ++li)
        if (cells[li].ring) b += 2ull * m->layers[li].n_kv * cells[li].cap * m->layers[li].hd * sizeof(__half);
    return b + (uint64_t) m->g.n_embd * 4 + (uint64_t) m->g.n_vocab * 4 + 8;
}

bool Engine::state_out(uint8_t* host) {
    uint8_t* p = host;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (!c.ring) continue;
        const size_t n = (size_t) m->layers[li].n_kv * c.cap * m->layers[li].hd * sizeof(__half);
        CK(cudaMemcpyAsync(p, c.k, n, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(p + n, c.v, n, cudaMemcpyDeviceToHost, st));
        p += 2 * n;
    }
    CK(cudaMemcpyAsync(p, hlast, (size_t) m->g.n_embd * 4, cudaMemcpyDeviceToHost, st));
    p += (size_t) m->g.n_embd * 4;
    int64_t flag = 0;
    if (end_logits != nullptr) {
        std::memcpy(p, end_logits->data(), end_logits->size() * 4);
        flag = 1;
    }
    CK(cudaStreamSynchronize(st));
    std::memcpy(p + (size_t) m->g.n_vocab * 4, &flag, 8);
    return true;
}

bool Engine::state_in(int64_t p_at, const uint8_t* host) {
    const uint8_t* p = host;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (!c.ring) continue;
        const size_t n = (size_t) m->layers[li].n_kv * c.cap * m->layers[li].hd * sizeof(__half);
        CK(cudaMemcpyAsync(c.k, p, n, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(c.v, p + n, n, cudaMemcpyHostToDevice, st));
        p += 2 * n;
    }
    CK(cudaMemcpyAsync(hlast, p, (size_t) m->g.n_embd * 4, cudaMemcpyHostToDevice, st));
    p += (size_t) m->g.n_embd * 4;
    int64_t flag = 0;
    std::memcpy(&flag, p + (size_t) m->g.n_vocab * 4, 8);
    logits_held = flag != 0;
    if (logits_held) held_logits.assign((const float*) p, (const float*) p + m->g.n_vocab);
    CK(cudaStreamSynchronize(st));
    pos = p_at;
    return true;
}

// ---- the full layers' cells: a copy of cells [lo, held) holds each full layer's K then V, a KV head's cells each
uint64_t Engine::kv_bytes(int64_t n) const {
    uint64_t b = 0;
    for (size_t li = 0; li < m->layers.size(); ++li)
        if (!cells[li].ring) b += 2ull * m->layers[li].n_kv * (uint64_t) n * m->layers[li].hd * sizeof(__half);
    return b;
}

bool Engine::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    bool ok = true;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (c.ring) continue;
        const Layer& L = m->layers[li];
        const size_t cell = (size_t) L.hd * sizeof(__half), row = (size_t) c.cap * cell, w = (size_t) (hi - lo) * cell,
                     mine = (size_t) (held - lo) * cell;
        for (__half* d : {c.k, c.v}) {
            uint8_t* const at = reinterpret_cast<uint8_t*>(d) + (size_t) lo * cell;
            if (w > 0)
                ok = ok && lamina::core::soft(
                               to_host ? cudaMemcpy2DAsync(host, mine, at, row, w, L.n_kv, cudaMemcpyDeviceToHost, st)
                                       : cudaMemcpy2DAsync(at, row, host, mine, w, L.n_kv, cudaMemcpyHostToDevice, st));
            host += (size_t) L.n_kv * mine;
        }
    }
    return lamina::core::soft(cudaStreamSynchronize(st)) && ok;
}

void Engine::kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    for (size_t li = 0; li < m->layers.size(); ++li) {
        if (cells[li].ring) continue;
        const Layer& L = m->layers[li];
        const size_t cell = (size_t) L.hd * sizeof(__half), w = (size_t) (hi - lo) * cell, mine = (size_t) held * cell;
        for (int r = 0; r < 2 * L.n_kv; ++r) std::memcpy(out + (size_t) r * w, copy + (size_t) r * mine + lo * cell, w);
        out += (size_t) 2 * L.n_kv * w;
        copy += (size_t) 2 * L.n_kv * mine;
    }
}

}   // namespace lamina::gemma4
