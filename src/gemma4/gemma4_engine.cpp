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
    if (!ok(m.ple_model)) return false;
    for (const Layer& L : m.layers) {
        for (const Mat* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.ple_gate, &L.ple_proj})
            if (!ok(*w)) return false;
        if (L.experts != nullptr && !(MMQ::supported(L.gl.gu_type) && MMQ::supported(L.gl.d_type) &&
                                      MMQ::fits(L.gl.gu_type, 2 * m.g.n_ff_exp) && MMQ::fits(L.gl.d_type, m.g.n_embd)))
            return false;
    }
    return true;
}

namespace {

constexpr size_t kAllocGrain = 2u << 20;   // cudaMalloc's granularity: a counted buffer's bytes rounded up to it

/// The widest rows the model's layers and the drafter's take (ff: fg's, which holds the per-layer inputs' projection
/// too)
struct Widths {
    size_t q = 0, kv = 0, kv_swa = 0, ff = 0, hd = 0, in = 0;
};
Widths widths(const Model& m) {
    Widths w;
    for (const Layer& L : m.layers) {
        w.q = std::max(w.q, (size_t) L.n_head * L.hd);
        w.kv = std::max(w.kv, (size_t) L.n_kv * L.hd);
        if (!L.full) w.kv_swa = std::max(w.kv_swa, (size_t) L.n_kv * L.hd);
        w.ff = std::max(w.ff, (size_t) L.gate.n_out);
        w.hd = std::max(w.hd, (size_t) L.hd);
    }
    for (const Layer& L : m.drafter.layers) {
        w.q = std::max(w.q, (size_t) L.n_head * L.hd);
        w.ff = std::max(w.ff, (size_t) L.gate.n_out);
    }
    w.ff = std::max(w.ff, (size_t) m.ple_model.n_out);
    w.in = std::max({(size_t) m.g.n_embd * 2, w.q, w.ff});   // (the drafter's input: two rows' width)
    return w;
}

/// Engine::row_buffers' passes: the bytes the buffers would take, or the buffers allocated and zeroed
struct CountBytes {
    size_t bytes = 0;
    void add(size_t b) { bytes += (std::max<size_t>(b, 256) + kAllocGrain - 1) / kAllocGrain * kAllocGrain; }
    template <class T> void operator()(T*& /*p*/, size_t n) { add(n * sizeof(T)); }
    void operator()(void*& /*p*/, size_t n) { add(n); }
};
struct AllocZero {
    template <class T> void operator()(T*& p, size_t n) { p = dzero<T>(n); }
    void operator()(void*& p, size_t n) { p = dzero<uint8_t>(n); }
};

}   // namespace

template <class Take> void Engine::row_buffers(int T, Take& take) {
    const Geometry& g = m->g;
    const Widths w = widths(*m);
    const size_t t = (size_t) T, N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, g.top_k), ne = t * Kp;
    for (float** b : {&x, &h, &h2, &ri, &o, &mlp, &moe, &hfin}) take(*b, t * N);
    for (float** b : {&qp, &qr, &att}) take(*b, t * w.q);
    for (float** b : {&kp, &vp}) take(*b, t * w.kv);
    for (float** b : {&fg, &fu}) take(*b, t * w.ff);
    take(xq, K::native_q8_1_bytes((int) w.in, 1) * t);   // (a chunk's rows on the MMVQ too)
    take(tok_pos, t + 1);
    if (m->ple.d != nullptr) {
        take(ple_in, t * (size_t) m->ple_model.n_out);
        take(ple_tok, t);
    }
    if (g.moe()) {
        take(lg_r, t * (size_t) g.n_expert);
        take(erows, ne * N);
        take(ewts, ne);
        for (int32_t** b : {&ids, &ent_dst, &ent_tok}) take(*b, ne);
        take(grp_ptr, ne + 1);
        take(grp_start, ne + 1);
    }
    if (T <= kMaxT) return;
    // a prompt chunk's: the window layers' own K and V, MMQ's images and the experts' rows
    take(sk, t * w.kv_swa);
    take(sv, t * w.kv_swa);
    if (!use_mmq) return;
    take(mq_x, std::max(MMQ::q8_bytes(T, (int64_t) w.in), g.moe() ? MMQ::q8_bytes((int64_t) ne, (int64_t) N) : 0));
    if (!g.moe()) return;
    const size_t FE = (size_t) g.n_ff_exp;
    ident_rows = MMQ::ids_table_rows((int64_t) ne);
    take(ident, (size_t) ident_rows);
    take(rinv, ne);
    take(mq_gu, ne * 2 * FE);
    take(mq_h, ne * FE);
    take(mq_hq, MMQ::q8_bytes((int64_t) ne, (int64_t) FE));
    gscr.bytes = K::gemm_scratch_bytes((int64_t) T, (int) g.n_expert);
    if (gscr.bytes > 0) take(gscr.p, gscr.bytes);
}

void Engine::init(Model& model, int64_t max_ctx, int prefill, int prefill_max, uint64_t reserve) {
    m = &model;
    const Geometry& g = m->g;
    const Widths w = widths(*m);
    st = lamina::core::stream_new();
    tmax = std::max(kMaxT, prefill);   // (a picture's rows in one chunk: one more than --prefill's needs it raised)
    ring = g.n_swa + kMaxT;
    chunks_swa = (int) ((ring + kSwaChunkCells - 1) / kSwaChunkCells) + 1;
    const size_t N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, g.top_k);
    use_mmq = tmax > kMaxT && mmq_takes(*m);
    hlast = dzero<float>(N);
    logits = dzero<float>((size_t) kMaxT * g.n_vocab);
    CK(lamina::core::dmalloc(&xil, K::native_q8_1_il_bytes((int) w.in, kMaxT)));
    pick = dzero<int32_t>(kMaxT);
    argmax_scratch = dzero<uint8_t>(K::argmax_rows_scratch_bytes(kMaxT));
    if (g.moe()) {
        n_groups = dzero<int32_t>(1);
        CK(lamina::core::dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (kMaxT * Kp), g.n_ff_exp)));
    }
    if (use_mmq) mctx = std::make_unique<MMQ::Context>();
    if (use_mmq && g.moe()) {
        const int E = (int) g.n_expert;
        rcnt = dzero<int32_t>((size_t) E);
        rcur = dzero<int32_t>((size_t) E);
        rbounds = dzero<int32_t>((size_t) E + 1);
        rmax = dzero<int32_t>(1);
        CK(lamina::core::hmalloc(&hroute, ((size_t) E + 2) * 4, cudaHostAllocDefault));
    }
    // the context's bytes: a full layer's cells and the decode attention's partials over them, a chunk of cells at a
    // time; the window layers' rings
    size_t cell_bytes = 0, ring_bytes = 0;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        if (!own_cells(li)) continue;
        if (L.full) cell_bytes += 2 * (size_t) L.n_kv * L.hd * sizeof(__half);
        else ring_bytes += 2 * (size_t) L.n_kv * ring * L.hd * sizeof(__half);
    }
    const size_t part_bytes = (size_t) kMaxT * g.n_head * (w.hd + 2) * sizeof(float),
                 chunk_bytes = kChunkCells * cell_bytes + part_bytes;
    ring_bytes += (size_t) chunks_swa * part_bytes;
    auto free_vram = [] {
        size_t fr = 0, tot = 0;
        CK(cudaDeviceSynchronize());
        CK(lamina::core::device_mem_info(&fr, &tot));
        return fr;
    };
    // a prompt chunk's rows double up to prefill_max while the VRAM above the reserve still holds the whole context
    // (--max-context's, else the trained) beside their buffers: on a card the context leaves room on
    if (use_mmq && prefill_max > tmax) {
        const int64_t cap = max_ctx > 0 ? max_ctx : g.n_ctx;
        const size_t keep = reserve + ring_bytes + (size_t) ((cap + kChunkCells - 1) / kChunkCells) * chunk_bytes,
                     fr = free_vram();
        for (int t = tmax * 2; t <= prefill_max; t *= 2) {
            CountBytes c;
            row_buffers(t, c);
            if (fr < keep + c.bytes) break;
            tmax = t;
        }
    }
    AllocZero alloc;
    row_buffers(tmax, alloc);
    pos0 = tok_pos;
    tok = tok_pos + 1;
    CK(lamina::core::hmalloc(&hpin, ((size_t) tmax + 1) * 4, cudaHostAllocDefault));
    if (use_mmq && g.moe()) {
        CK(cudaDeviceSynchronize());   // (ident's memset, on the legacy stream, before the iota on st)
        MMQ::iota(ident, ident_rows, st);
    }
    if (tmax > kMaxT)
        std::fprintf(stderr, "lamina: prompt chunks of %d rows, their products on %s\n", tmax,
                     use_mmq ? "MMQ (int8)" : "the MMVQ (a format or width MMQ does not take)");
    // the context: --max-context's, else what the free VRAM above the reserve holds, up to the trained context
    if (max_ctx <= 0) {
        const size_t fr = free_vram(), room = fr > reserve + ring_bytes ? fr - reserve - ring_bytes : 0;
        max_ctx = std::min<int64_t>(g.n_ctx, (int64_t) (room / chunk_bytes) * kChunkCells);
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
    pacc = dzero<float>(parts * w.hd);
    pm = dzero<float>(parts);
    pl = dzero<float>(parts);
    // the cells: a full layer's over the context, a window layer's ring; a shared layer's those of the layer it reads
    cells.resize(m->layers.size());
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        LayerCells& c = cells[li];
        if (!own_cells(li)) {
            c = cells[(size_t) L.kv_layer];
            continue;
        }
        c.cap = (int) (L.full ? ctx : ring);
        c.ring = L.full ? 0 : (int) ring;
        const size_t n = (size_t) L.n_kv * c.cap * L.hd;
        c.k = dzero<__half>(n);
        c.v = dzero<__half>(n);
    }
    if (const Drafter& D = m->drafter; D.on) {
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
        CK(cudaStreamSynchronize(st));   // (the chunk read: on_chunk's progress and the read's time count it)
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
        if (cells[li].ring && own_cells(li))
            b += 2ull * m->layers[li].n_kv * cells[li].cap * m->layers[li].hd * sizeof(__half);
    return b + (uint64_t) m->g.n_embd * 4 + (uint64_t) m->g.n_vocab * 4 + 8;
}

bool Engine::state_out(uint8_t* host) {
    uint8_t* p = host;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (!c.ring || !own_cells(li)) continue;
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
        if (!c.ring || !own_cells(li)) continue;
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
        if (!cells[li].ring && own_cells(li))
            b += 2ull * m->layers[li].n_kv * (uint64_t) n * m->layers[li].hd * sizeof(__half);
    return b;
}

bool Engine::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    bool ok = true;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (c.ring || !own_cells(li)) continue;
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
        if (cells[li].ring || !own_cells(li)) continue;
        const Layer& L = m->layers[li];
        const size_t cell = (size_t) L.hd * sizeof(__half), w = (size_t) (hi - lo) * cell, mine = (size_t) held * cell;
        for (int r = 0; r < 2 * L.n_kv; ++r) std::memcpy(out + (size_t) r * w, copy + (size_t) r * mine + lo * cell, w);
        out += (size_t) 2 * L.n_kv * w;
        copy += (size_t) 2 * L.n_kv * mine;
    }
}

}   // namespace lamina::gemma4
