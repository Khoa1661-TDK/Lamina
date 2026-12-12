// src/gemma4/gemma4_engine.cpp - the Gemma 4 engine's host methods (gemma4_engine.hpp): its cards, buffers and cells,
// the prompt's read, the picks, the drafter's chain and the speculative window, the state the conversation cache
// keeps.
#include "gemma4_engine.hpp"

#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/gemma4/split.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace lamina::gemma4 {

using lamina::core::dalloc;
using lamina::core::dzero;

namespace {

/// Every matrix of the model on MMQ: its format covered and its rows within the card's tiles (else a prompt chunk's
/// products stay on the MMVQ, in pieces of kMaxT rows)
bool mmq_takes(const Model& m) {
    if (!MMQ::built()) return false;
    auto ok = [](const Mat& w) {   // (an F16 or BF16 matrix on the tensor cores: mm_float)
        return w.d == nullptr || float_matrix(w) || (MMQ::supported(w.type) && MMQ::fits(w.type, w.n_out));
    };
    if (!ok(m.ple_model)) return false;
    for (const Layer& L : m.layers) {
        for (const Mat* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.ple_gate, &L.ple_proj})
            if (!ok(*w)) return false;
        if (L.experts != nullptr && L.gl.gu_type != lamina::GgmlType::BF16 &&   // (BF16's: experts_gemm)
            !(MMQ::supported(L.gl.gu_type) && MMQ::supported(L.gl.d_type) &&
              MMQ::fits(L.gl.gu_type, 2 * m.g.n_ff_exp) && MMQ::fits(L.gl.d_type, m.g.n_embd)))
            return false;
    }
    return true;
}

/// A matrix of the model's or the drafter's is F16 or BF16
bool has_float_matrix(const Model& m) {
    auto any = [](const Layer& L) {
        for (const Mat* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.ple_gate, &L.ple_proj})
            if (w->d != nullptr && float_matrix(*w)) return true;
        return false;
    };
    if (float_matrix(m.embd) || float_matrix(m.ple_model) || float_matrix(m.drafter.pre) ||
        float_matrix(m.drafter.post) || float_matrix(m.drafter.head))
        return true;
    return std::any_of(m.layers.begin(), m.layers.end(), any) ||
           std::any_of(m.drafter.layers.begin(), m.drafter.layers.end(), any);
}

constexpr size_t kAllocGrain = 2u << 20;        // cudaMalloc's granularity: a counted buffer's bytes rounded up to it
constexpr uint64_t kCardSlack = 256ull << 20;   // a card's VRAM past what card_bytes counts (MMQ's pool, the scratch
                                                // of a fixed size, the allocations' rounding)

/// The widest rows the model's layers (by the geometry: before they load too) and the drafter's take (ff: fg's, which
/// holds the per-layer inputs' projection too)
struct Widths {
    size_t q = 0, kv = 0, kv_swa = 0, ff = 0, hd = 0, in = 0;
};
Widths widths(const Model& m) {
    const Geometry& g = m.g;
    Widths w;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        w.q = std::max(w.q, (size_t) g.q_width(l));
        w.kv = std::max(w.kv, (size_t) g.kv_width(l));
        if (!g.full(l)) w.kv_swa = std::max(w.kv_swa, (size_t) g.kv_width(l));
        w.ff = std::max(w.ff, (size_t) g.n_ff[(size_t) l]);
        w.hd = std::max(w.hd, (size_t) g.head_dim(l));
    }
    for (const Layer& L : m.drafter.layers) {
        w.q = std::max(w.q, (size_t) L.n_head * L.hd);
        w.ff = std::max(w.ff, (size_t) L.gate.n_out);
    }
    w.ff = std::max(w.ff, (size_t) (g.n_ple * g.n_layers));
    w.in = std::max({(size_t) g.n_embd * 2, w.q, w.ff});   // (the drafter's input: two rows' width)
    return w;
}

/// The decode attention's partials over `ctx` cells: [kMaxT rows][heads][chunks] of the widest head and two floats
uint64_t partial_bytes(const Model& m, int64_t ctx, int chunks_swa) {
    const int64_t chunks = std::max<int64_t>((ctx + kChunkCells - 1) / kChunkCells, chunks_swa);
    return (uint64_t) kMaxT * m.g.n_head * chunks * (widths(m).hd + 2) * sizeof(float);
}

/// Engine::row_buffers' passes: the bytes the buffers would take, or the buffers allocated and zeroed
struct CountBytes {
    size_t bytes = 0;
    void add(size_t b) {
        bytes += (std::max(b, lamina::core::kMinAllocBytes) + kAllocGrain - 1) / kAllocGrain * kAllocGrain;
    }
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
    if (g.n_ple > 0) {
        take(ple_in, t * (size_t) (g.n_ple * g.n_layers));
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
    if (g.moe() && bf16_experts) {   // the BF16 experts' gate+up and GEGLU rows, a window's too
        take(mq_gu, ne * 2 * (size_t) g.n_ff_exp);
        take(mq_h, ne * (size_t) g.n_ff_exp);
    }
    if (T <= kMaxT) return;
    // a prompt chunk's: the window layers' own K and V, the F16 and BF16 matrices' input, MMQ's images and the
    // experts' rows
    take(sk, t * w.kv_swa);
    take(sv, t * w.kv_swa);
    // the tensor cores' split sums: the F16 and BF16 matrices' products, the router's
    gscr.bytes = float_mats ? K::gemm_scratch_bytes((int64_t) T, (int64_t) std::max({w.q, w.ff, N})) : 0;
    if (use_mmq && g.moe()) gscr.bytes = std::max(gscr.bytes, K::gemm_scratch_bytes((int64_t) T, (int) g.n_expert));
    if (bf16_experts)   // (an expert's rows: T at most)
        gscr.bytes =
            std::max(gscr.bytes, K::gemm_scratch_bytes((int64_t) T, std::max<int64_t>(2 * g.n_ff_exp, g.n_embd)));
    if (gscr.bytes > 0) take(gscr.p, gscr.bytes);
    if (float_mats) take(x16, t * w.in);
    if (!use_mmq) return;
    take(mq_x, std::max(MMQ::q8_bytes(T, (int64_t) w.in), g.moe() ? MMQ::q8_bytes((int64_t) ne, (int64_t) N) : 0));
    if (!g.moe()) return;
    const size_t FE = (size_t) g.n_ff_exp;
    ident_rows = MMQ::ids_table_rows((int64_t) ne);
    take(ident, (size_t) ident_rows);
    take(rinv, ne);
    if (bf16_experts) take(ex16, ne * std::max(N, FE));
    else {
        take(mq_gu, ne * 2 * FE);
        take(mq_h, ne * FE);
    }
    take(mq_hq, MMQ::q8_bytes((int64_t) ne, (int64_t) FE));
}

uint64_t Engine::card_bytes(const Model& m, int rows, int64_t ctx, bool float_mats, bool bf16_experts) {
    Engine probe;
    probe.m = const_cast<Model*>(&m);   // (row_buffers reads it alone)
    probe.use_mmq = rows > kMaxT && MMQ::built();
    probe.float_mats = float_mats;
    probe.bf16_experts = bf16_experts;
    CountBytes c;
    probe.row_buffers(rows, c);
    const int64_t ring = ring_cells(m.g);
    return c.bytes + partial_bytes(m, ctx, (int) ((ring + kSwaChunkCells - 1) / kSwaChunkCells) + 1) + kCardSlack;
}

void Engine::use_card(int s) {
    if (s == cur) return;
    std::swap(static_cast<Card&>(*this), cards[(size_t) cur]);
    std::swap(static_cast<Card&>(*this), cards[(size_t) s]);
    cur = s;
    CK(cudaSetDevice(dev));
}

void Engine::init(Model& model, int64_t max_ctx, int prefill, int prefill_max, const std::vector<uint64_t>& reserve) {
    m = &model;
    const Geometry& g = m->g;
    const Widths w = widths(*m);
    const int S = (int) m->stage_dev.size();
    dev = m->stage_dev[0];
    if (S > 1) {   // (the current card's slot stays empty: use_card)
        cards.resize((size_t) S);
        for (int s = 1; s < S; ++s) cards[(size_t) s].dev = m->stage_dev[(size_t) s];
    }
    tmax = std::max(kMaxT, prefill);   // (a picture's rows in one chunk: one more than --prefill's needs it raised)
    ring = ring_cells(g);
    chunks_swa = (int) ((ring + kSwaChunkCells - 1) / kSwaChunkCells) + 1;
    const size_t N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, g.top_k);
    use_mmq = tmax > kMaxT;
    each_card([&](int) { use_mmq = use_mmq && mmq_takes(*m); });   // (MMQ's tiles are each card's)
    float_mats = has_float_matrix(*m);
    bf16_experts = std::any_of(m->layers.begin(), m->layers.end(),
                               [](const Layer& L) { return L.experts && L.gl.gu_type == lamina::GgmlType::BF16; });
    // each card's stream and the buffers of a fixed size; the head's on the last
    each_card([&](int s) {
        st = lamina::core::stream_new();
        if (S > 1) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        CK(lamina::core::dmalloc(&xil, K::native_q8_1_il_bytes((int) w.in, kMaxT)));
        pick = dzero<int32_t>(kMaxT);
        argmax_scratch = dzero<uint8_t>(K::argmax_rows_scratch_bytes(kMaxT));
        if (s + 1 == S) {
            hlast = dzero<float>(N);
            logits = dzero<float>((size_t) kMaxT * g.n_vocab);
        }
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
            CK(lamina::core::hmalloc(&hroute, ((size_t) E + 2) * sizeof(int32_t), cudaHostAllocDefault));
        }
    });
    // each card's context bytes: its full layers' cells and the decode attention's partials over them, a chunk of
    // cells at a time; its window layers' rings
    std::vector<size_t> chunk_bytes((size_t) S, 0), ring_bytes((size_t) S, 0);
    const size_t part_bytes = partial_bytes(*m, kChunkCells, 1);   // (a chunk's)
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        if (!own_cells(li)) continue;
        const size_t s = (size_t) m->stage_of((int64_t) li);
        if (L.full) chunk_bytes[s] += kChunkCells * 2 * (size_t) L.n_kv * L.hd * sizeof(__half);
        else ring_bytes[s] += 2 * (size_t) L.n_kv * ring * L.hd * sizeof(__half);
    }
    for (int s = 0; s < S; ++s) {
        chunk_bytes[(size_t) s] += part_bytes;
        ring_bytes[(size_t) s] += (size_t) chunks_swa * part_bytes;
    }
    const auto rsv = [&](int s) { return reserve[(size_t) s]; };
    auto free_vram = [] {
        size_t fr = 0, tot = 0;
        CK(cudaDeviceSynchronize());
        CK(lamina::core::device_mem_info(&fr, &tot));
        return fr;
    };
    // a prompt chunk's rows double up to prefill_max while each card's VRAM above its reserve still holds the whole
    // context (--max-context's, else the trained) beside their buffers: on cards the context leaves room on
    if (use_mmq && prefill_max > tmax) {
        const int64_t cap = max_ctx > 0 ? max_ctx : g.n_ctx;
        for (int t = tmax * 2; t <= prefill_max; t *= 2) {
            CountBytes c;
            row_buffers(t, c);
            bool fits = true;
            each_card([&](int s) {
                const size_t keep = rsv(s) + ring_bytes[(size_t) s] +
                                    (size_t) ((cap + kChunkCells - 1) / kChunkCells) * chunk_bytes[(size_t) s];
                fits = fits && free_vram() >= keep + c.bytes;
            });
            if (!fits) break;
            tmax = t;
        }
    }
    each_card([&](int) {
        AllocZero alloc;
        row_buffers(tmax, alloc);
        pos0 = tok_pos;
        tok = tok_pos + 1;
        CK(lamina::core::hmalloc(&hpin, ((size_t) tmax + 1) * sizeof(int32_t), cudaHostAllocDefault));
        if (use_mmq && g.moe()) MMQ::iota(ident, ident_rows, st);   // (after ident's zeros: dzero's landed)
    });
    if (tmax > kMaxT)
        std::fprintf(stderr, "lamina: prompt chunks of %d rows, their products on %s%s\n", tmax,
                     use_mmq ? "MMQ (int8)" : "the MMVQ (a format or width MMQ does not take)",
                     float_mats || bf16_experts ? ", the F16 and BF16 weights' on the tensor cores in FP16 and BF16"
                                                : "");
    // the context: --max-context's, else what each card's free VRAM above its reserve holds, up to the trained context
    if (max_ctx <= 0) {
        max_ctx = g.n_ctx;
        each_card([&](int s) {
            const size_t fr = free_vram(), keep = rsv(s) + ring_bytes[(size_t) s], room = fr > keep ? fr - keep : 0;
            max_ctx = std::min<int64_t>(max_ctx, (int64_t) (room / chunk_bytes[(size_t) s]) * kChunkCells);
            if (max_ctx >= kChunkCells) return;
            std::fprintf(stderr,
                         "lamina: the free VRAM of GPU %d (%.2f GiB above the %.2f GiB reserve) holds no context's "
                         "cells (--max-context N sets one)\n",
                         dev, (double) room / lamina::kGiB, (double) rsv(s) / lamina::kGiB);
            throw lamina::core::Fatal{1};
        });
    }
    ctx = std::max<int64_t>(kChunkCells, (max_ctx + kChunkCells - 1) / kChunkCells * kChunkCells);
    chunks_full = (int) (ctx / kChunkCells);
    // each card's map of a forward's pictures and the decode attention's partials: a window's rows' heads over the
    // most chunks
    const size_t parts = (size_t) kMaxT * g.n_head * std::max(chunks_full, chunks_swa);
    each_card([&](int) {
        if (vision) {
            d_map = dalloc<int32_t>((size_t) 2 * tmax);
            CK(lamina::core::hmalloc(&h_map, (size_t) 2 * tmax * sizeof(int32_t), cudaHostAllocDefault));
        }
        pacc = dzero<float>(parts * w.hd);
        pm = dzero<float>(parts);
        pl = dzero<float>(parts);
    });
    // the cells on each layer's card: a full layer's over the context, a window layer's ring; a shared layer's those of
    // the layer it reads
    cells.resize(m->layers.size());
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& L = m->layers[li];
        LayerCells& c = cells[li];
        if (!own_cells(li)) {
            c = cells[(size_t) L.kv_layer];
            continue;
        }
        use_card(m->stage_of((int64_t) li));
        c.cap = (int) (L.full ? ctx : ring);
        c.ring = L.full ? 0 : (int) ring;
        const size_t n = (size_t) L.n_kv * c.cap * L.hd;
        c.k = dzero<__half>(n);
        c.v = dzero<__half>(n);
    }
    use_card(S - 1);   // the drafter's, on the last card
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
        CK(lamina::core::hmalloc(&h_draft, sizeof(DraftWords), cudaHostAllocDefault));
    }
    each_card([&](int) {
        const size_t fr = free_vram();
        if (S > 1) std::fprintf(stderr, "lamina: GPU %d: %.2f GiB free\n", dev, (double) fr / lamina::kGiB);
    });
    if (S > 1) {   // (the hand-offs' peer copies: the pairs' access by --p2p)
        std::vector<std::pair<int, int>> crossings{{m->stage_dev.back(), m->stage_dev.front()}};
        for (int s = 0; s + 1 < S; ++s) crossings.emplace_back(m->stage_dev[(size_t) s], m->stage_dev[(size_t) s + 1]);
        lamina::core::PeerLinks::get().setup(crossings, "the layer split's hand-offs between them");
    }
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
    each_card([&](int s) {   // (the first card's embedding takes the rows, every card's window layers the map)
        map_on = false;
        if (img == nullptr || img->pictures.empty()) return;
        CK(cudaStreamSynchronize(st));   // (h_map's last copy read, d_img's last forward done)
        if (s == 0 && !img_held) {       // the request's rows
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
        if (map_on) CK(cudaMemcpyAsync(d_map, h_map, (size_t) 2 * tmax * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    });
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
        CK(cudaStreamSynchronize(st));   // (the chunk read, the last card's done after the others': on_chunk's
                                         // progress and the read's time count it)
        if (on_chunk && !on_chunk(done)) break;
    }
    each_card([&](int) { map_on = false; });   // (the decode's forwards are text)
    return done;
}

void Engine::host_logits(int r, std::vector<float>& out) {
    const int64_t V = m->g.n_vocab;
    out.resize((size_t) V);
    CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * V, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::host_picks(int n, int32_t* out) {
    CK(cudaMemcpyAsync(out, pick, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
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
    CK(cudaStreamSynchronize(st));   // (h_draft's last copy read)
    h_draft->pos[0] = (int32_t) pos;
    h_draft->pos[1] = (int32_t) pos - 1;
    h_draft->tok = tok_x;
    CK(cudaMemcpyAsync(d_pos, h_draft->pos, sizeof(h_draft->pos), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pick, &h_draft->tok, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_h, hn, (size_t) m->g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
    for (int i = 0; i < n; ++i) {
        if (use_graphs) {
            if (!gdraft) gdraft = lamina::core::graph_capture(st, [&] { draft_step(); });
            CK(cudaGraphLaunch(gdraft, st));
        } else {
            draft_step();
        }
        CK(cudaMemcpyAsync(&h_draft->pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const int32_t t = h_draft->pick;
        if (t < 0) break;
        out.push_back(t);
    }
    return out;
}

void Engine::keep_rows(const std::vector<int32_t>& win, int n) {
    seq.insert(seq.end(), win.begin(), win.begin() + n);
    advance(n);
    CK(cudaMemcpyAsync(hlast, hfin + (size_t) (n - 1) * m->g.n_embd, (size_t) m->g.n_embd * sizeof(float),
                       cudaMemcpyDeviceToDevice, st));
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

bool Engine::sync_cards() {
    bool ok = true;
    each_card([&](int) { ok = lamina::core::soft(cudaStreamSynchronize(st)) && ok; });
    return ok;
}

bool Engine::state_out(uint8_t* host) {
    uint8_t* p = host;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (!c.ring || !own_cells(li)) continue;
        use_card(m->stage_of((int64_t) li));
        const size_t n = (size_t) m->layers[li].n_kv * c.cap * m->layers[li].hd * sizeof(__half);
        CK(cudaMemcpyAsync(p, c.k, n, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(p + n, c.v, n, cudaMemcpyDeviceToHost, st));
        p += 2 * n;
    }
    use_card(n_cards() - 1);
    CK(cudaMemcpyAsync(p, hlast, (size_t) m->g.n_embd * sizeof(float), cudaMemcpyDeviceToHost, st));
    p += (size_t) m->g.n_embd * sizeof(float);
    int64_t flag = 0;
    if (end_logits != nullptr) {
        std::memcpy(p, end_logits->data(), end_logits->size() * sizeof(float));
        flag = 1;
    }
    if (!sync_cards()) throw lamina::core::Fatal{1};
    std::memcpy(p + (size_t) m->g.n_vocab * sizeof(float), &flag, sizeof(flag));
    return true;
}

bool Engine::state_in(int64_t p_at, const uint8_t* host) {
    const uint8_t* p = host;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const LayerCells& c = cells[li];
        if (!c.ring || !own_cells(li)) continue;
        use_card(m->stage_of((int64_t) li));
        const size_t n = (size_t) m->layers[li].n_kv * c.cap * m->layers[li].hd * sizeof(__half);
        CK(cudaMemcpyAsync(c.k, p, n, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(c.v, p + n, n, cudaMemcpyHostToDevice, st));
        p += 2 * n;
    }
    use_card(n_cards() - 1);
    CK(cudaMemcpyAsync(hlast, p, (size_t) m->g.n_embd * sizeof(float), cudaMemcpyHostToDevice, st));
    p += (size_t) m->g.n_embd * sizeof(float);
    int64_t flag = 0;
    std::memcpy(&flag, p + (size_t) m->g.n_vocab * sizeof(float), sizeof(flag));
    logits_held = flag != 0;
    if (logits_held) held_logits.assign((const float*) p, (const float*) p + m->g.n_vocab);
    if (!sync_cards()) throw lamina::core::Fatal{1};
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
        use_card(m->stage_of((int64_t) li));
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
    return sync_cards() && ok;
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
