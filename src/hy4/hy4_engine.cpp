// src/hy4/hy4_engine.cpp - the Hy4-flash engine's host methods (hy4_engine.hpp) but the expert slots'
// (hy4_slots.cpp): its buffers, caches and their growth, the state the conversation cache keeps, a forward's host
// part and the CPU's experts, the drafters' host part; the prompt path's plans and buffers; Engram's hash.
#include "hy4_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/platform/cpu_arch.hpp"

namespace lamina::hy4 {

void engram_ids(const lamina::hy4::Geometry& g, const std::vector<int32_t>& seq, int64_t pos, uint32_t* ids,
                float& valid) {
    const int64_t n_gram = g.ngram, n_head = g.heads_per_ngram, n_cols = g.eng_heads();
    const int64_t pad = g.eng_map[(size_t) g.eng_pad];
    auto cid = [&](int64_t p) -> int64_t {
        if (p < 0) return -1;
        const int32_t t = seq[(size_t) p];
        return t < 0 || t >= (int32_t) g.eng_map.size() ? -1 : g.eng_map[(size_t) t];
    };
    const int64_t c0 = cid(pos);
    valid = c0 < 0 ? 0.f : 1.f;
    uint64_t toks[8];
    toks[0] = (uint64_t) (c0 < 0 ? pad : c0);
    for (int64_t s = 1; s < n_gram; ++s) {
        const int64_t c = cid(pos - s);
        toks[s] = (uint64_t) (c < 0 ? pad : c);
    }
    for (size_t e = 0; e < g.eng_layers.size(); ++e) {
        const uint64_t* mult = g.eng_mult.data() + e * (size_t) n_gram;
        const uint64_t* prime = g.eng_prime.data() + e * (size_t) n_cols;
        const uint64_t* off = g.eng_off.data() + e * (size_t) n_cols;
        uint64_t rolling = toks[0] * mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1) * n_head + h;
                ids[e * (size_t) n_cols + (size_t) col] = (uint32_t) (rolling % prime[col] + off[col]);
            }
        }
    }
}

CopyQueue::CopyQueue(int d, cudaStream_t s, size_t blob) : dev(d), st(s), stage_bytes(blob) {
    th = std::thread([this] { run(); });
}

CopyQueue::~CopyQueue() {
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv.notify_all();
    th.join();
    for (int i = 0; i < kStage; ++i) {
        if (staged[i] != nullptr) {
            (void) cudaEventSynchronize(staged[i]);
            (void) cudaEventDestroy(staged[i]);
        }
        if (stage[i] != nullptr) (void) cudaFreeHost(stage[i]);
    }
}

void Engine::dump_route(int32_t kind, int32_t layer, int32_t rows, const int32_t* ids_) {
    if (!route_dump) return;
    const int32_t hdr[3] = {kind, layer, rows};
    std::fwrite(hdr, 4, 3, route_dump);
    if (rows > 0) std::fwrite(ids_, 4, (size_t) rows * (size_t) m->g.top_k, route_dump);
    if (kind >= 2) std::fflush(route_dump);
}

void Engine::ph(int k) {
    if (trace < 3 || ph_rows == 0) return;
    CK(cudaStreamSynchronize(st));
    tr.phase[ph_rows][k] += ms_since(ph_t);
    ph_t = Clock::now();
}

double Engine::ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void Engine::trace_print(const char* what) {
    if (!trace) return;
    Trace::Part all;
    auto line = [&](const char* rows, const Trace::Part& x) {
        const double f = 1.0 / (double) x.n, L = x.layers ? 1.0 / (double) x.layers : 0.0;
        std::fprintf(stderr,
                     "lamina: trace (%s): %s: %lld forwards, %.2f ms each: the table %.2f, the waits for a "
                     "layer's routing %.2f, the holders %.2f, the tiers' launches %.2f, the pool %.2f (in %.0f%% of "
                     "the layers, %.1f experts, %.1f entries), the tiers' rows after it %.2f (a tier in %.0f%%), the "
                     "main GPU after them %.2f, the segments' launches %.2f\n",
                     what, rows, (long long) x.n, x.ms * f, x.table * f, x.route * f, x.scan * f, x.tier_launch * f,
                     x.pool * f, 100.0 * (double) x.pool_layers * L, (double) x.cpu_experts * f,
                     (double) x.cpu_entries * f, x.tier_wait * f, 100.0 * (double) x.tier_layers * L, x.main_tail * f,
                     x.launch * f);
    };
    for (int t = 1; t <= kMaxT; ++t) {
        const Trace::Part& x = tr.by[t];
        if (x.n == 0) continue;
        line((std::to_string(t) + (t == 1 ? " row" : " rows")).c_str(), x);
        all.ms += x.ms, all.table += x.table, all.route += x.route, all.scan += x.scan;
        all.tier_launch += x.tier_launch, all.pool += x.pool, all.tier_wait += x.tier_wait;
        all.main_tail += x.main_tail, all.launch += x.launch;
        all.n += x.n, all.layers += x.layers, all.pool_layers += x.pool_layers, all.tier_layers += x.tier_layers;
        all.cpu_experts += x.cpu_experts, all.cpu_entries += x.cpu_entries;
    }
    if (all.n > 0) {
        line("all", all);
        if (trace >= 3)
            for (int t = 1; t <= kMaxT; ++t) {
                if (tr.by[t].n == 0) continue;
                std::string txt;
                double sum = 0;
                for (int k = 0; k < kPhases; ++k) {
                    char b[96];
                    std::snprintf(b, sizeof b, "%s%s %.2f", k ? ", " : "", kPhaseNames[k],
                                  tr.phase[t][k] / (double) tr.by[t].n);
                    txt += b;
                    sum += tr.phase[t][k];
                }
                std::fprintf(stderr, "lamina: trace (%s): the main GPU's ms a forward of %d row%s, %.2f: %s\n", what, t,
                             t == 1 ? "" : "s", sum / (double) tr.by[t].n, txt.c_str());
            }
        std::fprintf(stderr, "lamina: trace (%s): a forward's logits waited for %.2f ms, its drafts took %.2f\n", what,
                     tr.logits / (double) all.n, tr.draft / (double) all.n);
        std::string by_layer;
        for (int i = 0; i < 64; ++i) {
            if (tr.l_ent[i] == 0) continue;
            char b[32];
            std::snprintf(b, sizeof b, " %d:%.0f", i, 100.0 * (double) tr.l_cpu[i] / (double) tr.l_ent[i]);
            by_layer += b;
        }
        std::fprintf(stderr, "lamina: trace (%s): the CPU's %% of the routed entries by layer:%s\n", what,
                     by_layer.c_str());
    }
    tr = Trace{};
}

int Engine::n_chunks_max() const {
    const auto chunks = [](int64_t cells) { return (int) ((cells + hy4k::kAttnChunk - 1) / hy4k::kAttnChunk); };
    return std::max({chunks(m->g.idx_top_k), chunks(m->g.n_swa), chunks(dfly_ld)});
}

void Engine::init(Model& model, int64_t max_ctx, int threads) {
    m = &model;
    {   // the main GPU's reserve before the K/V's first cells take the free VRAM (place_slots keeps it)
        int dev = 0;
        CK(cudaGetDevice(&dev));
        kReserve = (size_t) lamina::core::gpu_default_reserve(dev);
    }
    if (m->dfly.on)
        dfly_ld = (int) ((m->g.idx_top_k + m->dfly.width + hy4k::kAttnChunk - 1) / hy4k::kAttnChunk * hy4k::kAttnChunk);
    const auto& g = m->g;
    ctx = (max_ctx + g.idx_pool - 1) / g.idx_pool * g.idx_pool;
    ring = g.n_swa + kMaxT;
    make_streams();
    make_buffers();
    const size_t kv_bytes = make_caches();
    attention_smem();
    drafter_buffers();
    std::fprintf(stderr, "lamina: %lld cells of context: K/V (%s) and pooled keys %.2f GiB%s\n", (long long) ctx,
                 kv_q8 ? "q8_0" : "fp16", (double) kv_bytes / (double) (1ull << 30),
                 elastic ? ", mapped as the context grows (the main GPU's expert slots give way)" : "");
    pool = std::make_unique<C::ExpertPool>(threads);
    std::string err;
    if (!reader.open(m->table_path, m->table_off, m->g.eng_rows, 256, (uint64_t) 1 << 20, err, true,
                     (uint32_t) m->g.eng_dim)) {
        std::fprintf(stderr, "lamina: the Engram table: %s\n", err.c_str());
        throw Fatal{1};
    }
    if (ssd_keepalive) reader.set_keepalive(100.0, 30.0);
}

void Engine::make_streams() {
    st = stream_new();
    ev = event_new();
    ev_mtp = event_new();
    for (cudaStream_t* b : {&sb1, &sb2}) {
        *b = stream_new();
    }
    for (cudaEvent_t* e : {&ev_fork, &ev_j1, &ev_j2, &ev_q}) {
        *e = event_new();
    }
    ev_moe = ev;
}

void Engine::make_buffers() {
    const auto& g = m->g;
    const size_t T = kMaxT, N = (size_t) g.n_embd, hc = (size_t) g.hc;
    size_t hmax = 0;
    for (const Layer& ly : m->layers) hmax = std::max<size_t>(hmax, (size_t) ly.H);
    const size_t QH = hmax * (size_t) g.k_head, VH = hmax * (size_t) g.v_head;
    const size_t q81 = kQ8_1Bytes;
    const size_t widest = std::max<size_t>({N, (size_t) g.n_ff, QH, VH});
    X = dalloc<float>(T * hc * N);
    xh = dalloc<float>(T * N);
    xn = dalloc<float>(T * N);
    y = dalloc<float>(T * N);
    sy = dalloc<float>(T * N);
    emb = dalloc<float>(T * N);
    post = dalloc<float>(T * hc);
    hc_part = dalloc<float>(T * hy4k::kHcSlices * 9);
    xq = dalloc<uint8_t>(T * widest / 32 * q81);
    qa = dalloc<float>(T * (size_t) g.q_lora);
    qrq = dalloc<uint8_t>(T * (size_t) g.q_lora / 32 * q81);
    q = dalloc<float>(T * QH);
    qnope = dalloc<float>(T * hmax * (size_t) g.nope());
    qnq = dalloc<uint8_t>(T * hmax * (size_t) g.nope() / 32 * q81);
    qabs = dalloc<float>(T * hmax * (size_t) hy4k::kKvRow);
    kva = dalloc<float>(T * (size_t) g.kv_row());
    gt = dalloc<float>(T * VH);
    part = dalloc<float>(T * (size_t) n_chunks_max() * hmax * (hy4k::kLatent + 2));
    att = dalloc<float>(T * hmax * hy4k::kLatent);
    attq = dalloc<uint8_t>(T * hmax * hy4k::kLatent / 32 * q81);
    o = dalloc<float>(T * VH);
    oq = dalloc<uint8_t>(T * VH / 32 * q81);
    fg = dalloc<float>(T * (size_t) g.n_ff);
    fu = dalloc<float>(T * (size_t) g.n_ff);
    fh = dalloc<float>(T * (size_t) g.n_ff);
    hq = dalloc<uint8_t>(T * (size_t) std::max(g.n_ff, g.n_ff_exp) / 32 * q81);
    logits_r = dalloc<float>(T * (size_t) g.n_expert);
    ids = dalloc<int32_t>(T * (size_t) g.top_k);
    wts = dalloc<float>(T * (size_t) g.top_k);
    rin = dalloc<float>(T * (size_t) g.n_latent);
    sg = dalloc<float>(T * (size_t) g.n_ff_exp);
    su = dalloc<float>(T * (size_t) g.n_ff_exp);
    sh = dalloc<float>(T * (size_t) g.n_ff_exp);
    parts = dalloc<float>(T * (size_t) g.top_k * (size_t) g.n_latent);
    moe = dalloc<float>(T * (size_t) g.n_latent);
    moeq = dalloc<uint8_t>(T * (size_t) g.n_latent / 32 * q81);
    const size_t n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    eraw = dalloc<uint8_t>(n_mod * T * eh * ed);
    erows = dalloc<float>(T * eh * ed);
    erq = dalloc<uint8_t>(T * eh * ed / 32 * q81);
    ekv = dalloc<float>(T * (hc + 1) * N);
    evalid = dalloc<float>(T);
    const size_t ih = (size_t) g.idx_heads, idd = (size_t) g.idx_dim;
    iq = dalloc<float>(T * ih * idd);
    ik = dalloc<float>(T * idd);
    ikq = dalloc<uint8_t>(T * idd / 32 * q81);
    ivg = dalloc<float>(T * 2 * idd);
    iw = dalloc<float>(T * ih);
    scores = dalloc<float>(T * (size_t) (ctx / g.idx_pool));
    cells_swa = dalloc<int32_t>(T * (size_t) g.n_swa);
    cells_sel = dalloc<int32_t>(T * (size_t) g.idx_top_k);
    n_swa = dalloc<int32_t>(T);
    n_sel = dalloc<int32_t>(T);
    logits = dalloc<float>(T * (size_t) g.n_vocab);
    tok_d = dalloc<int32_t>(T);
    pos_d = dalloc<int32_t>(T);
    h_rin = halloc<float>(T * (size_t) g.n_latent);
    h_out = hmapped<float>(T * (size_t) g.top_k * (size_t) g.n_latent, &h_out_d);
    h_valid = halloc<float>(T);
    h_ids = halloc<int32_t>(T * (size_t) g.top_k);
    h_tok = halloc<int32_t>(T);
    pick_d = dalloc<int32_t>(2);
    h_pick = halloc<int32_t>(2);
    h_pos = halloc<int32_t>(T);
    if (vision) {
        img_rows_d = dalloc<float>(T * N);
        img_slot_d = dalloc<int32_t>(T);
        h_img = halloc<float>(T * N);
        h_slot = halloc<int32_t>(T);
        mrope_d = dalloc<int32_t>((size_t) ctx * 3);
        mr.s1 = (int) g.mrope[1];
        mr.s2 = (int) g.mrope[2];
        mrope_identity = false;
        mrope_set(nullptr);
        mr.tab = mrope_d;
    }
    for (size_t li = 0; li < m->layers.size(); ++li)
        if (!m->layers[li].dense) moe_layers.push_back((int) li);
    h_raw = halloc<uint8_t>(n_mod * T * eh * ed);
    h_rows = halloc<uint32_t>(n_mod * T * eh);
    acts = (uint8_t*) heap_new(T * C::kNativeActBytes);
    const size_t n_ent = T * (size_t) g.top_k;
    grp_ptr = dalloc<unsigned long long>(n_ent + 1);
    grp_start = dalloc<int32_t>(n_ent + 2);
    n_groups = dalloc<int32_t>(1);
    ent_dst = dalloc<int32_t>(n_ent);
    ent_tok = dalloc<int32_t>(n_ent);
    h_miss = hmapped<int32_t>(n_ent, &h_miss_d);
    rinq = dalloc<uint8_t>(T * (size_t) g.n_latent / 32 * q81);
    escr = dalloc<uint8_t>(K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff_exp));
}

size_t Engine::make_caches() {
    const auto& g = m->g;
    const size_t idd = (size_t) g.idx_dim;
    // the caches: the window layers' rings; the sparse layers' cells and pooled keys for the whole context, or
    // (grown) address ranges for it that ensure() maps as the positions come
    elastic = elastic && lamina::core::vmm_available();
    cl.assign(m->layers.begin(), m->layers.end());
    if (m->has_mtp) cl.push_back(std::ref(m->mtp));
    size_t kv_bytes = 0;
    for (Layer& l : cl) {
        l.kv_cells = l.swa ? ring : ctx;
        l.kv_q8 = kv_q8 && !l.swa;   // the window layers' rings stay halves (512 cells each)
        const size_t kb = (size_t) l.kv_cells * l.kv_row(), pb = (size_t) (ctx / g.idx_pool) * idd * 4;
        if (!l.swa && elastic) {
            l.kv_vm = std::make_shared<lamina::core::VmmRange>();
            l.pooled_vm = std::make_shared<lamina::core::VmmRange>();
            if (!l.kv_vm->reserve(kb) || !l.pooled_vm->reserve(pb)) {
                std::fprintf(stderr, "lamina: the K/V's address range could not be reserved\n");
                throw Fatal{1};
            }
            l.kv = l.kv_vm->base();
            l.pooled = (float*) l.pooled_vm->base();
        } else {
            l.kv = dalloc<uint8_t>(kb);
            if (l.has_idx) l.pooled = dalloc<float>((size_t) (ctx / g.idx_pool) * idd);
        }
        kv_bytes += kb + (l.has_idx ? pb : 0);
        if (l.has_idx) l.tail = dalloc<float>((size_t) kTail * 2 * idd);
    }
    if (elastic) ensure(std::min<int64_t>(ctx, kKvStep));
    return kv_bytes;
}

void Engine::drafter_buffers() {
    const auto& g = m->g;
    const size_t T = kMaxT, N = (size_t) g.n_embd;
    const size_t q81 = kQ8_1Bytes;
    if (m->dfly.on) {
        const size_t nl = m->dfly.layers.size(), W = (size_t) m->dfly.width;
        snap_cells = dalloc<int32_t>(nl * T * (size_t) g.idx_top_k);
        snap_n = dalloc<int32_t>(nl * T);
        dfly_cells = dalloc<int32_t>(nl * W * (size_t) dfly_ld);
        dfly_n = dalloc<int32_t>(nl * W);
        dfly_h = dalloc<float>(W * N);
        dfly_res = dalloc<float>(W * N);
        dfly_out = dalloc<float>(W * N);
        dfly_cat = dalloc<float>(2 * N);
        dfly_catq = dalloc<uint8_t>(2 * N / 32 * q81);
        dfly_d = dalloc<float>(N);
        dfly_lg = dalloc<float>((size_t) g.n_vocab);
        dfly_prm_d = dalloc<int32_t>(4);
        h_dfly_prm = halloc<int32_t>(4);
        dfly_ring = dalloc<float>(N);
        for (size_t i = 0; i < nl; ++i) {   // the K/V of its trunk layer; its cells from the block's pass
            Layer& d = m->dfly.layers[i];
            d.kv = m->layers[(size_t) m->dfly.target[i]].kv;
            d.kv_q8 = m->layers[(size_t) m->dfly.target[i]].kv_q8;
            d.ext_cells = dfly_cells + i * W * (size_t) dfly_ld;
            d.ext_n = dfly_n + i * W;
            d.ext_ld = dfly_ld;
        }
    }
    if (m->has_mtp || m->dfly.on) {
        hring = dalloc<float>((size_t) kHRing * N);
        CK(cudaMemset(hring, 0, (size_t) kHRing * N * 4));
    }
    if (m->has_mtp) {
        mtp_cat = dalloc<float>(T * 2 * N);
        mtp_catq = dalloc<uint8_t>(T * 2 * N / 32 * q81);
        mtp_x = dalloc<float>(T * N);
        mtp_hs = dalloc<float>(T * N);
        mtp_h = dalloc<float>(T * N);
        mtp_lg = dalloc<float>((size_t) g.n_vocab);
        mtp_src = dalloc<int32_t>(T);
        h_src = halloc<int32_t>(T);
        m->mtp.use.assign((size_t) g.n_expert, 0.f);
        m->mtp.total.assign((size_t) g.n_expert, 0.f);
    }
}

int Engine::dfly_slot(int il) const {
    for (size_t i = 0; i < m->dfly.target.size(); ++i)
        if (m->dfly.target[i] == il) return (int) i;
    return -1;
}

Engine::~Engine() {   // (the ranges free their own chunks with the model)
    if (route_dump) std::fclose(route_dump);
    spare.release_all();
}

int64_t Engine::kv_need(int64_t cells) const {
    const uint64_t G = lamina::core::vmm_granularity();
    int64_t n = 0;
    for (const Layer& l : cl) {
        if (!l.kv_vm) continue;
        const int64_t kc = (int64_t) (((uint64_t) cells * l.kv_row() + G - 1) / G);
        const int64_t pc = (int64_t) (((uint64_t) (cells / m->g.idx_pool) * (uint64_t) m->g.idx_dim * 4 + G - 1) / G);
        for (int64_t c = 0; c < std::min(kc, l.kv_vm->chunks()); ++c) n += l.kv_vm->mapped(c) ? 0 : 1;
        for (int64_t c = 0; c < std::min(pc, l.pooled_vm->chunks()); ++c) n += l.pooled_vm->mapped(c) ? 0 : 1;
    }
    return n;
}

void Engine::ensure(int64_t cells) {
    if (!elastic || cells <= kv_mapped) return;
    const int64_t target = std::min<int64_t>(ctx, (cells + kKvStep - 1) / kKvStep * kKvStep);
    const int64_t need = kv_need(target);
    CK(cudaStreamSynchronize(st));
    const uint64_t G = lamina::core::vmm_granularity();
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const int64_t free_chunks = fr > kReserve ? (int64_t) ((fr - kReserve) / G) : 0;
    if ((int64_t) spare.size() + free_chunks < need) {
        settle(true);   // no copy in flight into a slot that moves or goes
        shrink_main(need - (int64_t) spare.size() - free_chunks);
    }
    auto take = [&] { return spare.take(); };
    for (Layer& l : cl) {
        if (!l.kv_vm) continue;
        const int64_t kc = (int64_t) (((uint64_t) target * l.kv_row() + G - 1) / G);
        const int64_t pc = (int64_t) (((uint64_t) (target / m->g.idx_pool) * (uint64_t) m->g.idx_dim * 4 + G - 1) / G);
        if (!l.kv_vm->map_range(0, kc, take) || !l.pooled_vm->map_range(0, pc, take)) {
            std::fprintf(stderr, "lamina: no VRAM for %lld cells of context\n", (long long) target);
            throw Fatal{1};
        }
    }
    kv_mapped = target;
}

void Engine::shrink_main(int64_t chunks) {
    if (gpus.empty() || gpus[0].S <= 0) {
        std::fprintf(stderr, "lamina: no VRAM left for the context\n");
        throw Fatal{1};
    }
    const uint64_t G = lamina::core::vmm_granularity();
    int S = gpus[0].S;
    auto freed = [&](int s2) {   // chunks past s2 slots in every layer
        int64_t n = 0;
        for (const Layer& l : m->layers)
            if (l.slot_vm)
                for (int64_t c = (int64_t) (((uint64_t) s2 * l.stride + G - 1) / G); c < l.slot_vm->chunks(); ++c)
                    n += l.slot_vm->mapped(c) ? 1 : 0;
        return n;
    };
    int s2 = S;
    while (s2 > 0 && freed(s2) < chunks) --s2;
    if (freed(s2) < chunks) {
        std::fprintf(stderr, "lamina: no VRAM left for the context\n");
        throw Fatal{1};
    }
    int moved = 0, gone = 0;
    for (Layer& l : m->layers) {
        if (l.dense || l.held.empty() || !l.slot_vm) continue;
        SlotSet& sl = l.held[0];
        std::vector<int32_t> res;   // the residents, most used first
        for (int k = 0; k < sl.n; ++k)
            if (sl.slot_expert[(size_t) k] >= 0) res.push_back(sl.slot_expert[(size_t) k]);
        std::stable_sort(res.begin(), res.end(),
                         [&](int32_t a, int32_t b) { return l.use[(size_t) a] > l.use[(size_t) b]; });
        std::vector<char> keep(l.use.size(), 0);
        for (size_t i = 0; i < res.size() && (int) i < s2; ++i) keep[(size_t) res[i]] = 1;
        std::vector<int> holes;   // slots that stay, not holding a kept expert
        for (int k = 0; k < s2; ++k) {
            const int32_t e = sl.slot_expert[(size_t) k];
            if (e < 0 || !keep[(size_t) e]) holes.push_back(k);
        }
        size_t hi = 0;
        for (int k = s2; k < sl.n; ++k) {   // a kept expert above the line moves into a hole
            const int32_t e = sl.slot_expert[(size_t) k];
            if (e < 0) continue;
            if (keep[(size_t) e] && hi < holes.size()) {
                const int h = holes[hi++];
                if (sl.slot_expert[(size_t) h] >= 0) {
                    sl.slot_of[(size_t) sl.slot_expert[(size_t) h]] = -1;
                    ++gone;
                }
                CK(cudaMemcpyAsync(sl.slots + (size_t) h * l.stride, sl.slots + (size_t) k * l.stride, l.fmt.bytes,
                                   cudaMemcpyDeviceToDevice, st));
                sl.slot_expert[(size_t) h] = e;
                sl.slot_of[(size_t) e] = h;
                ++moved;
            } else {
                sl.slot_of[(size_t) e] = -1;
                ++gone;
            }
            sl.slot_expert[(size_t) k] = -1;
        }
        sl.n = s2;
        sl.slot_expert.resize((size_t) s2);
        upload_table(l, 0);
    }
    CK(cudaStreamSynchronize(st));
    for (Layer& l : m->layers)
        if (l.slot_vm)
            spare.unmap_from(*l.slot_vm, (int64_t) (((uint64_t) s2 * l.stride + G - 1) / G), l.slot_vm->chunks());
    gpus[0].S = s2;
    std::fprintf(stderr,
                 "lamina: the context takes the main GPU's expert slots %d -> %d a layer (%d experts moved "
                 "down, %d gone)\n",
                 S, s2, moved, gone);
}

int Engine::lent_layers() const {
    int n = 0;
    for (const Layer& l : m->layers) n += l.slot_vm ? 1 : 0;
    return n;
}

bool Engine::lend_chunks(int64_t n) {
    if (!elastic) return false;
    if ((int64_t) spare.size() >= n) return true;
    const uint64_t G = lamina::core::vmm_granularity();
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const int64_t free_chunks = fr > kReserve ? (int64_t) ((fr - kReserve) / G) : 0;
    const int64_t short_by = n - (int64_t) spare.size() - free_chunks;
    if (short_by <= 0) return true;
    if (gpus.empty() || gpus[0].S <= 0) return false;
    {   // the slots' chunks past their first quarter at most (a smaller card keeps some of its slots, or declines)
        int64_t can = 0;
        for (const Layer& l : m->layers)
            if (l.slot_vm)
                for (int64_t c = (int64_t) (((uint64_t) (gpus[0].S / 4) * l.stride + G - 1) / G);
                     c < l.slot_vm->chunks(); ++c)
                    can += l.slot_vm->mapped(c) ? 1 : 0;
        if (short_by > can) return false;
    }
    CK(cudaStreamSynchronize(st));
    settle(true);                             // no copy in flight into a slot that moves or goes
    lent_from.assign(m->layers.size(), {});   // the residents, for queue_restore
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& l = m->layers[li];
        if (l.dense || l.held.empty()) continue;
        for (const int32_t e : l.held[0].slot_expert)
            if (e >= 0) lent_from[li].push_back(e);
    }
    shrink_main(short_by);
    return true;
}

int Engine::queue_restore() {
    restore.clear();
    restore_next = 0;
    for (size_t li = 0; li < lent_from.size() && li < m->layers.size(); ++li) {
        Layer& l = m->layers[li];
        if (lent_from[li].empty() || l.held.empty()) continue;
        std::vector<int32_t> back;
        for (const int32_t e : lent_from[li]) {
            bool held = l.moving[(size_t) e] != 0;
            for (const SlotSet& hs : l.held) held = held || (hs.n > 0 && hs.slot_of[(size_t) e] >= 0);
            if (!held) back.push_back(e);
        }
        std::stable_sort(back.begin(), back.end(),
                         [&](int32_t a, int32_t b) { return l.use[(size_t) a] > l.use[(size_t) b]; });
        const SlotSet& s0 = l.held[0];
        size_t bi = 0;
        for (int k = 0; k < s0.n && bi < back.size(); ++k)
            if (s0.slot_expert[(size_t) k] == -1) restore.push_back({1e9f, (int) li, 0, k, back[bi++], -1});
    }
    lent_from.clear();
    const int n = (int) restore.size();
    pump();
    if (!adapt) drain();
    return n;
}

int64_t Engine::slot_chunks_lacking(int n) const {
    const uint64_t G = lamina::core::vmm_granularity();
    int64_t k = 0;
    for (const Layer& l : m->layers)
        if (l.slot_vm) {
            const int64_t hi = (int64_t) (((uint64_t) n * l.stride + G - 1) / G);
            for (int64_t c = 0; c < std::min(hi, l.slot_vm->chunks()); ++c) k += l.slot_vm->mapped(c) ? 0 : 1;
        }
    return k;
}

void Engine::grow_slots(int s2) {
    const int S = gpus[0].S;
    const uint64_t G = lamina::core::vmm_granularity();
    auto take = [&] { return spare.take(); };
    for (Layer& l : m->layers) {
        if (!l.slot_vm) continue;
        const int64_t hi = (int64_t) (((uint64_t) s2 * l.stride + G - 1) / G);
        if (!l.slot_vm->map_range(0, hi, take)) {
            std::fprintf(stderr, "lamina: the main GPU's slots could not grow back past %d\n", S);
            return;
        }
    }
    for (Layer& l : m->layers) {
        if (!l.slot_vm) continue;
        l.held[0].n = s2;
        l.held[0].slot_expert.resize((size_t) s2, -1);
    }
    gpus[0].S = s2;
    std::fprintf(stderr, "lamina: the main GPU's expert slots back %d -> %d a layer\n", S, s2);
}

void Engine::slots_back() {
    const int top = s_max + (base_lent ? lend_slots : 0);
    if (!elastic || gpus.empty() || gpus[0].S >= top) return;
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const int64_t avail = spare.room(fr, kReserve);
    const int S = gpus[0].S;
    int s2 = S;
    while (s2 < top && slot_chunks_lacking(s2 + 1) <= avail) ++s2;
    if (s2 > S) grow_slots(s2);
}

void Engine::relax() {
    if (!elastic || gpus.empty()) return;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t target = std::min<int64_t>(ctx, (pos() + 2 * kKvStep + kKvStep - 1) / kKvStep * kKvStep);
    if (kv_mapped <= target || gpus[0].S >= s_max) return;
    {
        const WarmPause wp(*this);
        CK(cudaDeviceSynchronize());
    }
    for (Layer& l : cl) {
        if (!l.kv_vm) continue;
        const int64_t kc = (int64_t) (((uint64_t) target * l.kv_row() + G - 1) / G);
        const int64_t pc = (int64_t) (((uint64_t) (target / m->g.idx_pool) * (uint64_t) m->g.idx_dim * 4 + G - 1) / G);
        spare.unmap_from(*l.kv_vm, kc, l.kv_vm->chunks());
        spare.unmap_from(*l.pooled_vm, pc, l.pooled_vm->chunks());
    }
    kv_mapped = target;
    // the slots back while the spare chunks cover a whole slot more in every layer
    const int S = gpus[0].S;
    int s2 = S;
    while (s2 < s_max && slot_chunks_lacking(s2 + 1) <= (int64_t) spare.size()) ++s2;
    if (s2 > S) grow_slots(s2);
    spare.release_all();
}

size_t Engine::snap_bytes() const {
    size_t n = 0;
    for (const Layer& l : cl) {
        if (l.swa) n += (size_t) l.kv_cells * l.kv_row();
        if (l.has_idx) n += (size_t) kTail * 2 * (size_t) m->g.idx_dim * 4;
    }
    if (hring) n += (size_t) kHRing * (size_t) m->g.n_embd * 4;   // the MTP block's states
    return n;
}

bool Engine::state_out(uint8_t* host) {
    size_t at = 0;
    for (const Layer& l : cl) {
        if (l.swa) {
            const size_t n = (size_t) l.kv_cells * l.kv_row();
            CK(cudaMemcpyAsync(host + at, l.kv, n, cudaMemcpyDeviceToHost, st));
            at += n;
        }
        if (l.has_idx) {
            const size_t n = (size_t) kTail * 2 * (size_t) m->g.idx_dim * 4;
            CK(cudaMemcpyAsync(host + at, l.tail, n, cudaMemcpyDeviceToHost, st));
            at += n;
        }
    }
    if (hring) CK(cudaMemcpyAsync(host + at, hring, (size_t) kHRing * m->g.n_embd * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    lamina::core::end_logits_out(host + snap_bytes(), end_logits, m->g.n_vocab);
    return true;
}

bool Engine::state_in(int64_t p, const uint8_t* host) {
    size_t at = 0;
    for (const Layer& l : cl) {
        if (l.swa) {
            const size_t n = (size_t) l.kv_cells * l.kv_row();
            CK(cudaMemcpyAsync(l.kv, host + at, n, cudaMemcpyHostToDevice, st));
            at += n;
        }
        if (l.has_idx) {
            const size_t n = (size_t) kTail * 2 * (size_t) m->g.idx_dim * 4;
            CK(cudaMemcpyAsync(l.tail, host + at, n, cudaMemcpyHostToDevice, st));
            at += n;
        }
    }
    if (hring) CK(cudaMemcpyAsync(hring, host + at, (size_t) kHRing * m->g.n_embd * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    logits_held = lamina::core::end_logits_in(host + snap_bytes(), m->g.n_vocab, held_logits);
    seq.resize((size_t) p);   // (the tokens: the request's, set once the cache has chosen)
    snap_base = -1;           // DFly's picks are not a checkpoint's
    return true;
}

void Engine::state_reset() {
    seq.clear();
    sfx_ok = 0;
    snap_base = -1;
    logits_held = false;
}

void Engine::cut(int64_t keep) {
    seq.resize((size_t) std::min<int64_t>(keep, pos()));
    sfx_ok = std::min(sfx_ok, seq.size());
}

bool Engine::cells_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    const int64_t per = m->g.idx_pool, g0 = lo / per, gn = hi / per - g0, gheld = held / per - g0;
    const size_t pk = (size_t) m->g.idx_dim * 4;
    const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    bool ok = true;
    for (const Layer& l : cl) {
        if (l.swa) continue;
        const size_t kr = l.kv_row(), kb = (size_t) (hi - lo) * kr;
        uint8_t* const dk = l.kv + (size_t) lo * kr;
        uint8_t* const dp = reinterpret_cast<uint8_t*>(l.pooled) + (size_t) g0 * pk;
        if (kb > 0) ok = ok && soft(cudaMemcpyAsync(to_host ? host : dk, to_host ? dk : host, kb, kind, st));
        host += (size_t) (held - lo) * kr;
        if (gn > 0)
            ok = ok && soft(cudaMemcpyAsync(to_host ? host : dp, to_host ? dp : host, (size_t) gn * pk, kind, st));
        host += (size_t) gheld * pk;
    }
    return soft(cudaStreamSynchronize(st)) && ok;
}

uint64_t Engine::cells_bytes(int64_t lo, int64_t held) const {
    const int64_t per = m->g.idx_pool;
    uint64_t n = 0;
    for (const Layer& l : cl)
        if (!l.swa) n += (uint64_t) (held - lo) * l.kv_row() + (uint64_t) (held / per - lo / per) * m->g.idx_dim * 4;
    return n;
}

void Engine::cells_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    const int64_t per = m->g.idx_pool, gn = hi / per - lo / per;
    const size_t pk = (size_t) m->g.idx_dim * 4;
    for (const Layer& l : cl) {
        if (l.swa) continue;
        const size_t kr = l.kv_row();
        std::memcpy(out, copy + (size_t) lo * kr, (size_t) (hi - lo) * kr);
        out += (size_t) (hi - lo) * kr;
        copy += (size_t) held * kr;
        std::memcpy(out, copy + (size_t) (lo / per) * pk, (size_t) gn * pk);
        out += (size_t) gn * pk;
        copy += (size_t) (held / per) * pk;
    }
}

void Engine::quant(const float* x, int64_t rows, int64_t n, uint8_t* out, cudaStream_t s_) {
    K::quantize_q8_1_rows(x, rows, n, out, s_ ? s_ : st);
}

void Engine::fork(cudaStream_t a, cudaStream_t b) {
    CK(cudaEventRecord(ev_fork, st));
    CK(cudaStreamWaitEvent(a, ev_fork, 0));
    if (b) CK(cudaStreamWaitEvent(b, ev_fork, 0));
}

void Engine::join(cudaStream_t a, cudaStream_t b) {
    CK(cudaEventRecord(ev_j1, a));
    CK(cudaStreamWaitEvent(st, ev_j1, 0));
    if (b) {
        CK(cudaEventRecord(ev_j2, b));
        CK(cudaStreamWaitEvent(st, ev_j2, 0));
    }
}

void Engine::mmvq(const Mat& w, const uint8_t* xq_, float* y_, int T, cudaStream_t s_) {
    K::native_mmvq(w.type, w.d, xq_, y_, w.n_in, w.n_out, T, s_);
}

void Engine::mmvq(const Mat& w, const uint8_t* xq_, float* y_, int T) {
    K::native_mmvq(w.type, w.d, xq_, y_, w.n_in, w.n_out, T, st);
}

void Engine::mrope_set(const ImgReq* ir) {
    if (mrope_d == nullptr || (ir == nullptr && mrope_identity)) return;
    mrope_h.resize((size_t) ctx * 3);
    const int64_t n = ir != nullptr ? (int64_t) ir->mrope.size() / 3 : 0;
    if (ir != nullptr) std::copy(ir->mrope.begin(), ir->mrope.end(), mrope_h.begin());
    for (int64_t c = n; c < ctx; ++c) {
        const int32_t p = (int32_t) (ir != nullptr ? ir->next + (c - n) : c);
        mrope_h[(size_t) c * 3] = mrope_h[(size_t) c * 3 + 1] = mrope_h[(size_t) c * 3 + 2] = p;
    }
    CK(cudaMemcpyAsync(mrope_d, mrope_h.data(), mrope_h.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    mrope_identity = ir == nullptr;
}

void Engine::forward(const int32_t* toks, int T) {
    const auto& g = m->g;
    ensure(pos() + T);
    const int64_t p0 = pos();
    snap_base = p0;
    snap_rows = T;
    for (int t = 0; t < T; ++t) seq.push_back(toks[t]);
    // Engram's rows: hashed now, read from the SSD while this forward's inputs go to the GPU
    const auto tt = Clock::now();
    const size_t n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    for (int t = 0; t < T; ++t) {
        std::vector<uint32_t> r(n_mod * eh);
        engram_ids(g, seq, p0 + t, r.data(), h_valid[t]);
        for (size_t e = 0; e < n_mod; ++e)
            std::memcpy(h_rows + (e * (size_t) T + (size_t) t) * eh, r.data() + e * eh, eh * 4);
        h_pos[t] = (int32_t) (p0 + t);
        h_tok[t] = toks[t];
    }
    const lamina::ngram::PleReader::Ticket ticket = reader.issue(h_rows, n_mod * (size_t) T * eh, h_raw);
    CK(cudaMemcpyAsync(tok_d, h_tok, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(pos_d, h_pos, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    if (vision) {   // the forward's image cells: their rows staged, the others' slots -1
        const int N = (int) g.n_embd;
        int any = 0;
        for (int t = 0; t < T; ++t) {
            const int32_t r = img ? img->row(p0 + t) : -1;
            h_slot[t] = r >= 0 ? t : -1;
            if (r >= 0) {
                std::memcpy(h_img + (size_t) t * N, img->rows.data() + (size_t) r * N, (size_t) N * 4);
                any = t + 1;
            }
        }
        CK(cudaMemcpyAsync(img_slot_d, h_slot, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        if (any) CK(cudaMemcpyAsync(img_rows_d, h_img, (size_t) any * N * 4, cudaMemcpyHostToDevice, st));
    }
    std::string err;
    if (!reader.collect(ticket, err)) {
        std::fprintf(stderr, "lamina: the Engram table: %s\n", err.c_str());
        throw Fatal{1};
    }
    table_ms += ms_since(tt);
    if (trace) tr.by[T].table += ms_since(tt);
    CK(cudaMemcpyAsync(eraw, h_raw, n_mod * (size_t) T * eh * ed, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(evalid, h_valid, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    const int n_seg = (int) moe_layers.size() + 1;
    if (trace >= 3) {
        CK(cudaStreamSynchronize(st));
        ph_rows = T;
        ph_t = Clock::now();
    }
    const bool doors = tier_doorbell && use_graphs && trace < 3 && gpus.size() > 1 && n_seg <= 128;
    if (doors) door_launch(n_seg, T);
    for (int s = 0; s < n_seg; ++s) {
        if (s > 0) {
            door_seg = doors ? s : -1;
            cpu_part(m->layers[(size_t) moe_layers[(size_t) s - 1]], T);
            door_seg = -1;
            ph_t = Clock::now();   // the host's part is not the GPU's time
        }
        const auto tl = Clock::now();
        run_segment(s, T);
        if (trace) tr.by[T].launch += ms_since(tl);
    }
    ++forwards;
    ph(13);
    ph_rows = 0;
    if (trace) {
        ++tr.by[T].n;
        tr.by[T].ms += ms_since(tt);
    }
}

void Engine::run_segment(int s, int T) {
    if (!use_graphs) {
        enqueue_segment(s, T);
        return;
    }
    const int key = s * 16 + T;
    auto it = graphs.find(key);
    if (it == graphs.end()) it = graphs.emplace(key, graph_capture(st, [&] { enqueue_segment(s, T); })).first;
    CK(cudaGraphLaunch(it->second, st));
}

void Engine::cpu_part(Layer& l, int T) {
    const auto& g = m->g;
    const int Kk = (int) g.top_k, Ld = (int) g.n_latent;
    const auto tw = Clock::now();
    CK(cudaEventSynchronize(ev_moe));
    const auto t0 = Clock::now();
    if (!l.mtp) dump_route(0, l.il, T, h_ids);
    std::fill(tier_used.begin(), tier_used.end(), (char) 0);
    int n_miss = 0;
    for (int e = 0; e < T * Kk; ++e) {
        const int ex = h_ids[e];
        l.use[(size_t) ex] += 1.f;
        l.total[(size_t) ex] += 1.f;
        int holder = -1;
        for (size_t gi = 0; gi < l.held.size() && holder < 0; ++gi)
            if (l.held[gi].n > 0 && l.held[gi].slot_of[(size_t) ex] >= 0) holder = (int) gi;
        // (a tier with peer access stored its rows into `parts` itself: not merged from h_out)
        h_miss[e] = holder != 0 && !(holder > 0 && gpus[(size_t) holder].peer_rows);
        if (holder >= 0) ++gpus[(size_t) holder].hits;
        if (holder > 0) tier_used[(size_t) holder] = 1;
        if (holder < 0) ++n_miss;
    }
    const auto t1 = Clock::now();
    for (size_t gi = 1; gi < tier_used.size(); ++gi)
        if (door_seg > 0) {   // every tier's share is queued: its doorbell (its inputs are in)
            std::atomic_thread_fence(std::memory_order_seq_cst);
            lamina::platform::device_store_fence();
            reinterpret_cast<volatile uint32_t*>(gpus[gi].door)[door_seg] = 1u;
        } else if (tier_used[gi]) {
            tier_launch((int) gi, l, T);
        }
    const auto t2 = Clock::now();
    miss.begin(T, (int) g.n_expert, l.fmt, h_rin, Ld, acts);
    for (int e = 0; e < T * Kk; ++e) {
        const int ex = h_ids[e], t = e / Kk;
        bool held = false;
        for (const SlotSet& s : l.held) held = held || (s.n > 0 && s.slot_of[(size_t) ex] >= 0);
        if (held) continue;
        miss.add(t, ex, l.blob[(size_t) ex], h_out + (size_t) e * Ld);
    }
    lookups += T * Kk;
    hits += T * Kk - n_miss;
    if (n_miss > 0) pool->run_native(l.fmt, miss.jobs.data(), (int) miss.jobs.size());
    const auto t3 = Clock::now();
    bool tiers = false;
    for (size_t gi = 1; gi < tier_used.size(); ++gi)
        if (tier_used[gi] || door_seg > 0) {   // a rung share reads the routing's host copies: done before the next
            lamina::core::OnDevice ds(gpus[gi].dev);
            CK(cudaEventSynchronize(door_seg > 0 ? gpus[gi].door_ev[(size_t) door_seg] : gpus[gi].ev));
            tiers = tiers || tier_used[gi];
        }
    cpu_ms += ms_since(t0);
    if (trace) {
        const auto t4 = Clock::now();
        Trace::Part& x = tr.by[T];
        x.route += ms_between(tw, t0);
        x.scan += ms_between(t0, t1);
        x.tier_launch += ms_between(t1, t2);
        x.pool += ms_between(t2, t3);
        x.tier_wait += ms_between(t3, t4);
        ++x.layers;
        x.pool_layers += n_miss > 0;
        x.tier_layers += tiers;
        x.cpu_experts += (int64_t) miss.jobs.size();
        x.cpu_entries += n_miss;
        if (l.il < 64) {
            tr.l_ent[l.il] += T * Kk;
            tr.l_cpu[l.il] += n_miss;
        }
        if (trace > 1) {
            CK(cudaStreamSynchronize(st));
            x.main_tail += ms_since(t4);
        }
    }
}

void Engine::dfly_dump(int64_t anchor, int32_t bonus, int W, int64_t src) {
    const auto& g = m->g;
    const auto& d = m->dfly;
    const int N = (int) g.n_embd;
    CK(cudaStreamSynchronize(st));
    std::FILE* f = std::fopen(dfly_dump_path, "wb");
    dfly_dump_path = nullptr;
    if (!f) return;
    const int32_t head[12] = {N,
                              W,
                              (int32_t) d.layers.size(),
                              d.layers[0].H,
                              (int32_t) g.nope(),
                              (int32_t) g.n_rot,
                              (int32_t) g.v_head,
                              hy4k::kLatent,
                              (int32_t) anchor,
                              bonus,
                              d.mask,
                              hy4k::kKvRow};
    std::fwrite(head, 4, 12, f);
    std::vector<float> h((size_t) N);
    CK(cudaMemcpy(h.data(), hring + (size_t) ((anchor - 1) % kHRing) * N, (size_t) N * 4, cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 4, h.size(), f);
    std::fwrite(dfly_dump_emb.data(), 4, dfly_dump_emb.size(), f);
    for (size_t i = 0; i < d.layers.size(); ++i) {
        int32_t n = 0;
        CK(cudaMemcpy(&n, snap_n + i * kMaxT + src, 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> picks((size_t) n);
        CK(cudaMemcpy(picks.data(), snap_cells + (i * kMaxT + (size_t) src) * g.idx_top_k, (size_t) n * 4,
                      cudaMemcpyDeviceToHost));
        const Layer& dl = d.layers[i];
        const size_t cells = (size_t) (anchor + W);
        std::vector<uint8_t> raw(cells * dl.kv_row());
        CK(cudaMemcpy(raw.data(), dl.kv, raw.size(), cudaMemcpyDeviceToHost));
        std::vector<__half> kv(cells * hy4k::kKvRow);   // the rows as halves (q8_0 ones
                                                        // widened as the attention does)
        if (!dl.kv_q8) std::memcpy(kv.data(), raw.data(), raw.size());
        else
            for (size_t c = 0; c < cells; ++c) {
                const uint8_t* r = raw.data() + c * hy4k::kKvQ8Row;
                for (int j = 0; j < hy4k::kKvRow; ++j) {
                    __half dh;
                    std::memcpy(&dh, r + hy4k::kKvRow + 2 * (j / 32), 2);
                    kv[c * hy4k::kKvRow + (size_t) j] = __float2half((float) (int8_t) r[j] * __half2float(dh));
                }
            }
        const int32_t t = d.target[i];
        std::fwrite(&t, 4, 1, f);
        std::fwrite(&n, 4, 1, f);
        std::fwrite(picks.data(), 4, picks.size(), f);
        std::fwrite(kv.data(), 2, kv.size(), f);
    }
    std::vector<float> rows((size_t) W * N);
    CK(cudaMemcpy(rows.data(), dfly_out, rows.size() * 4, cudaMemcpyDeviceToHost));
    std::fwrite(rows.data(), 4, rows.size(), f);
    CK(cudaMemcpy(h.data(), dfly_d, (size_t) N * 4, cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "lamina: DFly's pass at %lld written for its reference\n", (long long) anchor);
}

void Engine::mtp_catch_up(const int32_t* toks, int64_t n, int64_t p0) {
    std::vector<int32_t> src;
    for (int64_t i = 0; i < n; i += kMaxT) {
        const int T = (int) std::min<int64_t>(kMaxT, n - i);
        src.resize((size_t) T);
        for (int t = 0; t < T; ++t) src[(size_t) t] = ring_src(p0 + i + t);
        mtp_forward(toks + i, src.data(), T, p0 + i, false);
    }
}

std::vector<int32_t> Engine::look_up(int32_t x, int n) {
    std::vector<int32_t> out;
    if (!sfx || n <= 0) return out;
    sfx->sync(seq.data(), seq.size(), sfx_ok);
    sfx->append(x);   // not in the state yet: the next sync takes it out
    out.resize(kMaxT - 1);
    const int k = sfx->propose(kMaxT - 1, out.data());
    out.resize(k > n ? (size_t) k : 0);
    return out;
}

void Engine::pick_rows(const lamina::kernels::SamplerParams& sp, int row0, int rows, int64_t at, const int32_t* tail,
                       int64_t n_tail, const int32_t* win, int32_t* out) {
    sampler.pick(sp, logits + (size_t) row0 * m->g.n_vocab, rows, (int) m->g.n_vocab, at, tail, n_tail, win, st, out);
}

int32_t Engine::pick_next(const lamina::kernels::SamplerParams& sp, int row, const std::vector<int32_t>& hist) {
    int32_t t = -1;
    pick_rows(sp, row, 1, pos(), hist.data(), (int64_t) hist.size(), nullptr, &t);
    return t;
}

void Engine::logits_in(const std::vector<float>& lg) {
    CK(cudaMemcpyAsync(logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice, st));
}

std::vector<int32_t> Engine::draft(const std::vector<int32_t>& rows, int64_t p0, int n) {
    std::vector<int32_t> out, src(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) src[i] = ring_src(p0 + (int64_t) i);
    mtp_forward(rows.data(), src.data(), (int) rows.size(), p0, true);
    int64_t at = p0 + (int64_t) rows.size();
    double joint = 1.0;
    for (int i = 0; i < n; ++i) {
        const int32_t pick = pick_draft(mtp_lg, joint);
        if (pick < 0) break;
        out.push_back(pick);
        if (i + 1 == n) break;
        const int32_t tok = out.back(), own = -1;   // mtp_h row 0
        mtp_forward(&tok, &own, 1, at++, true);
    }
    return out;
}

std::vector<int32_t> Engine::ranking(const Layer& l) const {
    std::vector<int32_t> order(l.use.size());
    for (size_t e = 0; e < order.size(); ++e) order[e] = (int32_t) e;
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return l.use[(size_t) a] > l.use[(size_t) b]; });
    return order;
}

void Engine::host_logits(int r, std::vector<float>& out) {
    const auto& g = m->g;
    const auto t0 = Clock::now();
    out.resize((size_t) g.n_vocab);
    CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * g.n_vocab, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost,
                       st));
    CK(cudaStreamSynchronize(st));
    if (trace) tr.logits += ms_since(t0);
}

int Engine::feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on, const Snaps* snaps) {
    int64_t done = 0;
    int last = 0;
    while (done < n) {
        // the prompt path: the rest in pieces as even as chunk_cap allows, a piece that crosses a multiple of
        // snap_every taking its checkpoint there; the decode's forwards: a segment up to the next multiple (a
        // checkpoint there) or the end
        const int64_t p = pos();
        const bool chunks = prompt != nullptr && n - done >= chunk_min;
        if (chunks && base_lent) prompt->base_take();
        const int64_t seg = chunks ? n - done : std::min<int64_t>(n - done, (p / snap_every + 1) * snap_every - p);
        const bool passes = chunks && pass_cap > chunk_cap && seg >= 2 * chunk_cap && prompt->pass_begin();
        const int64_t step = passes   ? pass_cap
                             : chunks ? chunk_cap
                                      : kMaxT,
                      pieces = (seg + step - 1) / step, size = (seg + pieces - 1) / pieces;
        struct PassEnd {   // the pass's buffers back however the part ends
            Prompt* p;
            ~PassEnd() {
                if (p) p->pass_end();
            }
        } pass_end{passes ? prompt : nullptr};
        for (int64_t sd = 0; sd < seg;) {
            const int T = (int) std::min<int64_t>(size, seg - sd);
            settle(false);
            if (moves_waiting()) {   // the slots it empties idle first: the last piece's work done
                CK(cudaStreamSynchronize(st));
                pump();
            }
            if (chunks) {
                const int64_t p0 = pos();
                chunk_snaps.clear();
                if (snaps) {
                    for (int64_t mk = (p0 / snap_every + 1) * snap_every; mk < p0 + T; mk += snap_every)
                        chunk_snaps.push_back(mk);
                    for (const int64_t w : snaps->wanted)
                        if (w > p0 && w < p0 + T && w % snap_every != 0) chunk_snaps.push_back(w);
                    std::sort(chunk_snaps.begin(), chunk_snaps.end());
                }
                prompt->run(toks + done + sd, T, snaps);
                chunk_snaps.clear();
                for (const auto& [at, buf] : inside) snaps->take(at, buf);   // (in order)
                inside.clear();
                // the piece ends at a multiple, or where a wanted one is
                if (snaps && (pos() % snap_every == 0 || snaps->wants(pos())) && done + sd + T < n)
                    snaps->take(pos(), nullptr);
            } else {
                const int64_t p0 = pos();
                forward(toks + done + sd, T);
                if (drafts_on && m->has_mtp) mtp_catch_up(toks + done + sd, T, p0);
            }
            sd += T;
            last = chunks ? 0 : T - 1;
            if (on && !on(done + sd) && done + sd < n) return -1;
        }
        done += seg;
        if (snaps && !chunks && pos() % snap_every == 0 && done < n) snaps->take(pos(), nullptr);
    }
    return last;
}

void Engine::maybe_lend(int64_t produced) {
    if (lend_after > 0 && !base_lent && produced >= lend_after && prompt) prompt->base_give();
}

void Prompt::base_commit() {
    if (!lend_base) return;
    size_t total = 0;
    for (const auto& [pp, z] : lend_plan) total += z;
    base_vm = std::make_unique<lamina::core::VmmRange>();
    if (!base_vm->reserve(total) ||
        !base_vm->map_range(0, base_vm->chunks(), [] { return (lamina::core::VmmChunk) 0; })) {
        std::fprintf(stderr, "lamina: the prompt path's buffers could not be mapped\n");
        throw Fatal{1};
    }
    size_t at = 0;
    for (const auto& [pp, z] : lend_plan) {
        *pp = base_vm->base() + at;
        at += z;
    }
    E.lend_bytes = (size_t) base_vm->chunks() * lamina::core::vmm_granularity();
}

void Prompt::base_give() {
    if (!base_vm || !base_mapped) return;
    CK(cudaStreamSynchronize(st));
    E.spare.unmap_from(*base_vm, 0, base_vm->chunks());
    base_mapped = false;
    E.base_lent = true;
    E.slots_back();
    if (E.adapt) E.plan_moves(512, false);   // the new slots filled by the ranking now, not 32 copies per 128 tokens
}

void Prompt::base_take() {
    if (!base_vm || base_mapped) return;
    const int64_t n = base_vm->chunks();
    E.base_lent = false;
    if (!E.lend_chunks(n)) {
        std::fprintf(stderr, "lamina: the prompt path's buffers could not be taken back from the slots\n");
        throw Fatal{1};
    }
    auto take = [&] { return E.spare.take(); };
    if (!base_vm->map_range(0, n, take)) {
        std::fprintf(stderr, "lamina: the prompt path's buffers could not be mapped again\n");
        throw Fatal{1};
    }
    base_mapped = true;
}

void Prompt::mark(int k) {
    if (!trace) return;
    for (const MoeDev& d : devs) {
        lamina::core::OnDevice ds(d.dev, d.gi > 0);
        CK(cudaDeviceSynchronize());
    }
    ph[k] += ms_since(ph_t);
    ph_t = Clock::now();
}

bool Prompt::init(int rows, const std::vector<int>& tier_devs, int pass_rows) {
    if (const char* v = std::getenv("LAMINA_HY4_SUM_F16")) sum_f16 = std::atoi(v) != 0;
    if (const char* v = std::getenv("LAMINA_HY4_HALVES")) halves_on = std::atoi(v) != 0;
    lend_base = E.lend_after > 0 && E.elastic;
    cap = std::max(kMaxT + 1, rows);
    pass = std::max(cap, pass_rows);
    if (!products_fit()) return false;
    CK(cudaGetDevice(&main_dev));
    st = E.st;
    for (cudaEvent_t* e : {&routed, &routed2}) {
        *e = event_new();
    }
    make_buffers();
    if (!snapshot_layout()) return false;
    base_commit();
    make_devs(tier_devs);
    const double best = place_streamer();
    attention_smem();
    base = take();
    rows_now = cap;
    if (pass > cap && E.elastic) {
        lent_vm = std::make_unique<lamina::core::VmmRange>();
        if (!lent_vm->reserve(lent_total())) lent_vm.reset();
    }
    if (pass > cap && !lent_vm) pass = cap;   // no VMM: no passes
    char lend_note[192] = "";
    if (pass > cap)
        std::snprintf(lend_note, sizeof lend_note,
                      " (a part of two or more: of up to %d, the experts' pass over them "
                      "all, %.2f GiB of the main GPU's slots lent to it)",
                      pass, (double) lent_total() / (double) (1ull << 30));
    std::fprintf(stderr, "lamina: prompts in chunks of up to %d rows%s; the experts no GPU holds on GPU %d%s\n", cap,
                 lend_note, devs[(size_t) streamer].dev,
                 devs.size() > 1 ? (" (" + std::to_string((int) best) + " GB/s from pinned memory)").c_str() : "");
    ok = true;
    return true;
}

bool Prompt::products_fit() const {
    const auto& g = m->g;
    std::vector<const Layer*> checked;
    for (const Layer& l : m->layers) checked.push_back(&l);
    if (m->has_mtp) checked.push_back(&m->mtp);
    if (m->has_mtp && !MMQ::fits(8, m->eh_proj.n_out)) {
        std::fprintf(stderr, "lamina: no MMQ for the MTP block's eh_proj: prompts read %d rows a forward\n", kMaxT);
        return false;
    }
    for (const Layer* lp : checked) {
        const Layer& l = *lp;
        // every product's (type, rows) as the chunk runs it: the head-group slices, the per-head matrices
        std::vector<std::pair<int, int64_t>> need{{l.q_a.type, l.q_a.n_out},    {l.q_b.type, kG * g.k_head},
                                                  {l.kv_a.type, l.kv_a.n_out},  {l.wo.type, l.wo.n_out},
                                                  {l.gate.type, kG * g.v_head}, {l.k_b.type, hy4k::kLatent},
                                                  {l.v_b.type, g.v_head}};
        for (const Mat* w : {&l.iq_b, &l.ik, &l.icv, &l.icg, &l.e_kv, &l.f_gate, &l.f_up, &l.f_down, &l.r_down, &l.r_up,
                             &l.s_gate, &l.s_up, &l.s_down})
            if (w->d) need.emplace_back(w->type, w->n_out);
        for (const auto& [t, r] : need)
            if (!MMQ::fits(t, r)) {
                std::fprintf(stderr,
                             "lamina: no MMQ for a [%lld rows] product of type %d: prompts read %d rows a "
                             "forward\n",
                             (long long) r, t, kMaxT);
                return false;
            }
        if (!l.dense && (!MMQ::fits(l.fmt.gu_type, 2 * g.n_ff_exp) || !MMQ::fits(l.fmt.d_type, g.n_latent))) {
            std::fprintf(stderr,
                         "lamina: no MMQ for the routed experts' types (%d, %d): prompts read %d rows a "
                         "forward\n",
                         l.fmt.gu_type, l.fmt.d_type, kMaxT);
            return false;
        }
    }
    return true;
}

void Prompt::make_buffers() {
    const auto& g = m->g;
    const size_t T = (size_t) cap, N = (size_t) g.n_embd, hc = (size_t) g.hc, Ld = (size_t) g.n_latent,
                 F = (size_t) g.n_ff_exp, Ex = (size_t) g.n_expert, K = (size_t) g.top_k;
    const size_t PR = (size_t) pass;   // a pass's rows: the streams' buffers and the MoE pass's
    size_t hmax = 0;
    for (const Layer& l : m->layers) hmax = std::max<size_t>(hmax, (size_t) l.H);
    lalloc(X, T * hc * N);
    lalloc(xh, T * N);
    lalloc(xn, T * N);
    lalloc(y, T * N);
    lalloc(sy, T * N);
    lalloc(emb, T * N);
    lalloc(post, T * hc);
    lalloc(xq, MMQ::q8_bytes((int64_t) T, (int64_t) N));
    lalloc(qa, T * (size_t) g.q_lora);
    lalloc(qrq, MMQ::q8_bytes((int64_t) T, g.q_lora));
    lalloc(kva, T * (size_t) g.kv_row());
    lalloc(qg, T * kG * (size_t) g.k_head);
    lalloc(ql, T * kG * hy4k::kLatent);
    lalloc(gt, T * kG * (size_t) g.v_head);
    lalloc(hdq, MMQ::q8_bytes((int64_t) (kG * T), hy4k::kLatent));
    lalloc(oq, MMQ::q8_bytes((int64_t) T, (int64_t) (hmax * g.v_head)));
    hids_rows = MMQ::ids_table_rows((int64_t) (kG * T));
    hids = dalloc<int32_t>((size_t) hids_rows);
    CK(cudaMemset(hids, 0, (size_t) hids_rows * 4));
    hb = dalloc<int32_t>(kG + 1);
    lalloc(lin, ((size_t) g.n_swa + T) * hy4k::kKvRow);
    const size_t ih = (size_t) g.idx_heads, idd = (size_t) g.idx_dim, ld = (size_t) (E.ctx / g.idx_pool);
    lalloc(iq, T * ih * idd);
    lalloc(ik, T * idd);
    lalloc(ikq, MMQ::q8_bytes((int64_t) T, (int64_t) idd));
    lalloc(iv, T * idd);
    lalloc(ig, T * idd);
    lalloc(iw, T * ih);
    R = (int) std::max<size_t>(8, std::min<size_t>(T, ((size_t) 128 << 20) / (ld * 4)));
    lalloc(scores, (size_t) R * ld);
    lalloc(cells, T * (size_t) g.idx_top_k);
    lalloc(ncells, T);
    const size_t n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    lalloc(eraw, n_mod * T * eh * ed);
    lalloc(erows, T * eh * ed);
    lalloc(evalid, T);
    const size_t sub = std::min<size_t>(T, kSub);
    size_t widest = std::max<size_t>(eh * ed, N);
    lalloc(subq, MMQ::q8_bytes((int64_t) sub, (int64_t) std::max<size_t>(widest, (size_t) g.n_ff)));
    lalloc(ekv, sub * (hc + 1) * N);
    lalloc(fg, sub * (size_t) g.n_ff);
    lalloc(fu, sub * (size_t) g.n_ff);
    lalloc(fh, sub * (size_t) g.n_ff);
    lalloc(logits_r, T * Ex);
    gsc_bytes = lamina::kernels::gemm_scratch_bytes((int64_t) T, (int64_t) Ex);
    lalloc(gsc, gsc_bytes);
    lalloc(ids, T * K);
    lalloc(wts, T * K);
    lalloc(rin, T * Ld);
    lalloc(sg, T * F);
    lalloc(su, T * F);
    lalloc(sh, T * F);
    lalloc(shq, MMQ::q8_bytes((int64_t) T, (int64_t) F));
    lalloc(mq, MMQ::q8_bytes((int64_t) T, (int64_t) Ld));
    lalloc(tmp, T * Ld);
    lalloc(tok_d, T);
    lalloc(pos_d, T);
    h_ids = halloc<int32_t>(PR * K);
    h_wts = halloc<float>(PR * K);
    h_tok = halloc<int32_t>(PR);
    h_pos = halloc<int32_t>(PR);
    h_valid = halloc<float>(PR);
    h_rows = halloc<uint32_t>(n_mod * PR * eh);
    h_raw = halloc<uint8_t>(n_mod * PR * eh * ed);
    tq_h = halloc<uint8_t>(MMQ::q8_bytes((int64_t) PR, (int64_t) Ld));
    if (pass > cap) tq_h2 = halloc<uint8_t>(MMQ::q8_bytes((int64_t) PR, (int64_t) Ld));
    for (const Layer& l : m->layers) stage_bytes = std::max(stage_bytes, l.stride);
}

bool Prompt::snapshot_layout() {
    const auto& g = m->g;
    const size_t PR = (size_t) pass;
    ring_off.assign((size_t) g.n_layers + 1, 0);
    tail_off.assign((size_t) g.n_layers + 1, 0);
    size_t at = 0;
    for (const Layer& l : E.cl) {
        const size_t li = l.mtp ? (size_t) g.n_layers : (size_t) l.il;
        if (l.swa) {
            ring_off[li] = at;
            at += (size_t) l.kv_cells * l.kv_row();
        }
        if (l.has_idx) {
            tail_off[li] = at;
            at += (size_t) kTail * 2 * (size_t) g.idx_dim * 4;
        }
    }
    hring_off = at;
    if (E.hring) at += (size_t) Engine::kHRing * (size_t) g.n_embd * 4;
    snap_size = at;
    if (snap_size != E.snap_bytes()) {
        std::fprintf(stderr, "lamina: the snapshot's layout differs from the engine's\n");
        return false;
    }
    // the multiples of snap_every a chunk can hold inside it
    for (int64_t k = 0; k < ((int64_t) PR - 1) / E.snap_every + 1; ++k) snap_devs.push_back(dalloc<uint8_t>(snap_size));
    return true;
}

void Prompt::make_devs(const std::vector<int>& tier_devs) {
    const auto& g = m->g;
    const size_t T = (size_t) cap, Ld = (size_t) g.n_latent, F = (size_t) g.n_ff_exp, K = (size_t) g.top_k;
    const size_t PR = (size_t) pass;
    // a tier's rows at once: a half's (Prompt::run's halves, one after the other on its stream), else the pass's
    const size_t TR =
        pass > cap && halves_on && !trace ? (size_t) (((pass + cap - 1) / cap + 1) / 2) * (size_t) cap : PR;
    // the GPUs' shares: the main GPU, then the tiers
    std::vector<int> all{main_dev};
    all.insert(all.end(), tier_devs.begin(), tier_devs.end());
    const size_t plan_n = PR * K * 6 + 16384;
    for (size_t i = 0; i < all.size(); ++i) {
        lamina::core::OnDevice ds(all[i], i > 0);
        MoeDev d;
        d.gi = (int) i;
        d.dev = all[i];
        if (i == 0) {
            d.st = st;
        } else {
            d.st = stream_new();
        }
        d.cst = stream_new();
        for (cudaEvent_t* e : {&d.done, &d.done2, &d.copied[0], &d.copied[1], &d.used[0], &d.used[1]}) {
            *e = event_new();
        }
        CK(cudaEventRecord(d.used[0], d.st));
        CK(cudaEventRecord(d.used[1], d.st));
        d.mmq = std::make_unique<MMQ::Context>();
        d.tq = dalloc<uint8_t>(MMQ::q8_bytes((int64_t) (i == 0 ? T : TR), (int64_t) Ld));
        d.eq = dalloc<uint8_t>(MMQ::q8_bytes(kEmax, (int64_t) Ld));
        d.gu = dalloc<float>((size_t) kEmax * 2 * F);
        d.h = dalloc<float>((size_t) kEmax * F);
        d.hq = dalloc<uint8_t>(MMQ::q8_bytes(kEmax, (int64_t) F));
        d.rows = dalloc<float>((size_t) kEmax * Ld);
        d.acc = dalloc<float>((i == 0 ? T : TR) * Ld);
        d.ident_rows = MMQ::ids_table_rows(kEmax);
        d.ident = dalloc<int32_t>((size_t) d.ident_rows);
        MMQ::iota(d.ident, d.ident_rows, d.st);
        d.plan = dalloc<int32_t>(plan_n);
        d.plan_h = halloc<int32_t>(plan_n);
        if (pass > cap) d.plan_h2 = halloc<int32_t>(plan_n);
        if (i > 0) d.acc_h = halloc<float>(PR * Ld);
        if (i > 0 && sum_f16) d.acc16 = dalloc<__half>(TR * Ld);
        devs.push_back(std::move(d));
    }
}

double Prompt::place_streamer() {
    // the experts no GPU holds go to the GPU whose link copies fastest (core::probe_gpus: the links woken first)
    double best = 0;
    if (devs.size() > 1) {
        std::vector<int> ords;
        for (const MoeDev& d : devs) ords.push_back(d.dev);
        const std::vector<lamina::core::GpuProbe> pr = lamina::core::probe_gpus(ords, main_dev);
        for (size_t i = 0; i < pr.size(); ++i)
            if (pr[i].h2d_gbps > best) {
                best = pr[i].h2d_gbps;
                streamer = (int) i;
            }
    }
    {
        lamina::core::OnDevice ds(devs[(size_t) streamer].dev, streamer > 0);
        for (uint8_t*& s : devs[(size_t) streamer].stage) s = dalloc<uint8_t>((size_t) kStage * stage_bytes + 4096);
    }
    for (const MoeDev& d : devs) {
        lamina::core::OnDevice ds(d.dev, d.gi > 0);
        CK(cudaDeviceSynchronize());
    }
    return best;
}

Prompt::Bufs Prompt::take() const {
    Bufs b;
    b.X = X;
    b.y = y;
    b.sy = sy;
    b.post = post;
    b.evalid = evalid;
    b.wts = wts;
    b.rin = rin;
    b.tmp = tmp;
    b.acc = devs[0].acc;
    b.eraw = eraw;
    b.mq = mq;
    b.tq = devs[0].tq;
    b.ids = ids;
    b.tok_d = tok_d;
    b.pos_d = pos_d;
    return b;
}

void Prompt::use(const Bufs& b, int rows) {
    X = b.X;
    y = b.y;
    sy = b.sy;
    post = b.post;
    evalid = b.evalid;
    wts = b.wts;
    rin = b.rin;
    tmp = b.tmp;
    devs[0].acc = b.acc;
    eraw = b.eraw;
    mq = b.mq;
    devs[0].tq = b.tq;
    ids = b.ids;
    tok_d = b.tok_d;
    pos_d = b.pos_d;
    rows_now = rows;
}

std::vector<size_t> Prompt::lent_sizes() const {
    const auto& g = m->g;
    const size_t Rp = (size_t) pass, N = (size_t) g.n_embd, hc = (size_t) g.hc, Ld = (size_t) g.n_latent,
                 K = (size_t) g.top_k, n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(),
                 ed = (size_t) g.eng_dim;
    return {Rp * hc * N * 4,
            Rp * N * 4,
            Rp * N * 4,
            Rp * hc * 4,
            Rp * 4,
            Rp * K * 4,
            Rp * Ld * 4,
            Rp * Ld * 4,
            Rp * Ld * 4,
            n_mod * Rp * eh * ed,
            MMQ::q8_bytes((int64_t) Rp, (int64_t) Ld),
            MMQ::q8_bytes((int64_t) Rp, (int64_t) Ld),
            Rp * K * 4,
            Rp * 4,
            Rp * 4};
}

size_t Prompt::lent_total() const {
    size_t t = 0;
    for (const size_t z : lent_sizes()) t += (z + 511) / 512 * 512;
    return t;
}

bool Prompt::pass_begin() {
    if (pass <= cap || !lent_vm) return false;
    if (lent_live) return true;
    const auto t0 = Clock::now();
    const int64_t n = lent_vm->chunks();
    if (!E.lend_chunks(n)) return false;
    auto take = [&] { return E.spare.take(); };
    if (!lent_vm->map_range(0, n, take)) {
        E.spare.unmap_from(*lent_vm, 0, n);
        E.slots_back();
        return false;
    }
    const std::vector<size_t> z = lent_sizes();
    size_t at = 0;
    auto carve = [&](size_t i) {
        uint8_t* q = lent_vm->base() + at;
        at += (z[i] + 511) / 512 * 512;
        return q;
    };
    lent.X = (float*) carve(0);
    lent.y = (float*) carve(1);
    lent.sy = (float*) carve(2);
    lent.post = (float*) carve(3);
    lent.evalid = (float*) carve(4);
    lent.wts = (float*) carve(5);
    lent.rin = (float*) carve(6);
    lent.tmp = (float*) carve(7);
    lent.acc = (float*) carve(8);
    lent.eraw = carve(9);
    lent.mq = carve(10);
    lent.tq = carve(11);
    lent.ids = (int32_t*) carve(12);
    lent.tok_d = (int32_t*) carve(13);
    lent.pos_d = (int32_t*) carve(14);
    use(lent, pass);
    lent_live = true;
    lend_ms = ms_since(t0);
    return true;
}

void Prompt::pass_end() {
    if (!lent_live) return;
    CK(cudaStreamSynchronize(st));
    use(base, cap);
    const auto t0 = Clock::now();
    E.spare.unmap_from(*lent_vm, 0, lent_vm->chunks());
    lent_live = false;
    E.slots_back();
    const int q = E.queue_restore();
    std::fprintf(stderr,
                 "lamina: the prompt's pass buffers %.2f GiB lent by the main GPU's slots (%.0f ms, back %.0f "
                 "ms, %d residents queued back)\n",
                 (double) lent_total() / (double) (1ull << 30), lend_ms, ms_since(t0), q);
}

void Prompt::dense(const Mat& w, const uint8_t* x, int T, float* out, int64_t rows, size_t row0, int64_t ld) {
    const int64_t r = rows ? rows : w.n_out;
    const size_t row_bytes = (size_t) w.n_in / 32 * kQ8_0Bytes;
    devs[0].mmq->run_dense(w.d + row0 * row_bytes, w.type, r, w.n_in, x, T, out, ld ? ld : r, st);
}

void Prompt::q8(const float* x, int64_t rows, int64_t cols, uint8_t* out, int type, const int32_t* map, int64_t ld) {
    MMQ::quantize(x, map, out, type, cols, ld ? ld : cols, rows, st);
}

void Prompt::more_snap_devs() {
    auto& v = E.chunk_snaps;
    while (v.size() > snap_devs.size()) {
        void* b = nullptr;
        if (soft(dmalloc(&b, snap_size))) {
            snap_devs.push_back(static_cast<uint8_t*>(b));
            continue;
        }
        const auto w = std::find_if(v.rbegin(), v.rend(), [&](int64_t p) { return p % E.snap_every != 0; });
        if (w == v.rend()) break;   // (init() made the multiples' buffers)
        v.erase(std::next(w).base());
        if (!snap_dev_failed)
            std::fprintf(stderr, "lamina: no VRAM for a snapshot inside a chunk (%.1f MiB): not taken there\n",
                         (double) snap_size / (double) (1 << 20));
        snap_dev_failed = true;
    }
}

void Prompt::add_groups(DevPlan& dp, const uint8_t* blob0, size_t stride,
                        const std::vector<std::pair<int, const std::vector<int32_t>*>>& seq, const float* wts_h) {
    const int K = (int) m->g.top_k;
    std::vector<int32_t>& P = dp.P;
    size_t i = 0, off = 0;
    std::vector<int32_t> ents, cnt;
    std::vector<int> loc;
    while (i < seq.size()) {
        ents.clear();
        cnt.clear();
        const int ja = seq[i].first;
        while (i < seq.size() && (int) ents.size() < kEmax) {
            const int j = seq[i].first;
            const std::vector<int32_t>& v = *seq[i].second;
            const size_t take = std::min<size_t>((size_t) kEmax - ents.size(), v.size() - off);
            cnt.resize((size_t) (j - ja + 1), 0);
            cnt[(size_t) (j - ja)] += (int32_t) take;
            ents.insert(ents.end(), v.begin() + (ptrdiff_t) off, v.begin() + (ptrdiff_t) (off + take));
            off += take;
            if (off < v.size()) break;   // the rest of this expert's entries: the next group
            ++i;
            off = 0;
        }
        Group gr;
        gr.w = blob0 + (size_t) ja * stride;
        gr.n = (int) cnt.size();
        gr.n_ent = (int) ents.size();
        gr.max_rows = *std::max_element(cnt.begin(), cnt.end());
        gr.o_bounds = (int) P.size();
        int32_t acc = 0;
        P.push_back(0);
        for (const int32_t c : cnt) P.push_back(acc += c);
        gr.o_tok = (int) P.size();
        for (const int32_t e : ents) P.push_back(e / K);
        // the runs: the group's entries by token, in pick order
        loc.resize(ents.size());
        for (size_t k = 0; k < loc.size(); ++k) loc[k] = (int) k;
        std::sort(loc.begin(), loc.end(), [&](int a, int b) { return ents[(size_t) a] < ents[(size_t) b]; });
        std::vector<int32_t> rtok, rstart;
        for (size_t k = 0; k < loc.size(); ++k) {
            const int32_t tk = ents[(size_t) loc[k]] / K;
            if (rtok.empty() || rtok.back() != tk) {
                rtok.push_back(tk);
                rstart.push_back((int32_t) k);
            }
        }
        rstart.push_back((int32_t) loc.size());
        gr.n_runs = (int) rtok.size();
        gr.o_rtok = (int) P.size();
        P.insert(P.end(), rtok.begin(), rtok.end());
        gr.o_rstart = (int) P.size();
        P.insert(P.end(), rstart.begin(), rstart.end());
        gr.o_rent = (int) P.size();
        for (const int k : loc) P.push_back(k);
        gr.o_rw = (int) P.size();
        for (const int k : loc) {
            int32_t bits;
            std::memcpy(&bits, &wts_h[ents[(size_t) k]], 4);
            P.push_back(bits);
        }
        dp.groups.push_back(gr);
    }
}

void Prompt::plan_layer(Layer& l, int T, int hf, const int32_t* ids_h, const float* wts_h) {
    const auto& g = m->g;
    const int K = (int) g.top_k, nE = (int) g.n_expert;
    const size_t nd = devs.size();
    auto& plans = ps[hf].plans;
    auto& slot_ents = ps[hf].slot_ents;
    auto& free_ents = ps[hf].free_ents;
    plans.assign(nd, DevPlan{});
    slot_ents.resize(nd);
    for (size_t d = 0; d < nd; ++d) {
        slot_ents[d].resize((size_t) l.held[d].n);
        for (auto& v : slot_ents[d]) v.clear();
    }
    free_ents.resize((size_t) nE);
    for (auto& v : free_ents) v.clear();
    E.dump_route(1, l.il, T, ids_h);
    int64_t on_gpus = 0;
    for (int e = 0; e < T * K; ++e) {
        const int x = ids_h[e];
        l.use[(size_t) x] += 1.f;
        l.total[(size_t) x] += 1.f;
        int holder = -1;
        for (size_t d = 0; d < nd && holder < 0; ++d)
            if (l.held[d].n > 0 && l.held[d].slot_of[(size_t) x] >= 0) holder = (int) d;
        if (holder >= 0) {
            slot_ents[(size_t) holder][(size_t) l.held[(size_t) holder].slot_of[(size_t) x]].push_back(e);
            ++E.gpus[(size_t) holder].hits;
            ++on_gpus;
        } else {
            free_ents[(size_t) x].push_back(e);
        }
    }
    E.lookups += (int64_t) T * K;
    E.hits += on_gpus;
    std::vector<std::pair<int, const std::vector<int32_t>*>> seq;
    for (size_t d = 0; d < nd; ++d) {
        DevPlan& dp = plans[d];
        if ((int) d == streamer) {   // the experts no GPU holds, kStage a staging buffer
            std::vector<int32_t> used;
            for (int x = 0; x < nE; ++x)
                if (!free_ents[(size_t) x].empty()) used.push_back(x);
            for (size_t b0 = 0; b0 < used.size(); b0 += kStage) {
                Batch bt;
                bt.experts.assign(used.begin() + (ptrdiff_t) b0,
                                  used.begin() + (ptrdiff_t) std::min(used.size(), b0 + kStage));
                seq.clear();
                for (size_t j = 0; j < bt.experts.size(); ++j)
                    seq.emplace_back((int) j, &free_ents[(size_t) bt.experts[j]]);
                bt.g0 = (int) dp.groups.size();
                add_groups(dp, devs[d].stage[dp.batches.size() % 2], l.stride, seq, wts_h);
                bt.g1 = (int) dp.groups.size();
                dp.batches.push_back(std::move(bt));
            }
        }
        seq.clear();
        for (int s = 0; s < l.held[d].n; ++s)
            if (!slot_ents[d][(size_t) s].empty()) seq.emplace_back(s, &slot_ents[d][(size_t) s]);
        const size_t g_before = dp.groups.size();
        add_groups(dp, l.held[d].slots, l.stride, seq, wts_h);
        dp.n_slot_groups = (int) (dp.groups.size() - g_before);
    }
}

void Prompt::route_out(Layer& l, int T, int r0, int hf) {
    const auto& g = m->g;
    const int K = (int) g.top_k, Ld = (int) g.n_latent;
    MoeDev& d0 = devs[0];
    q8(rin + (size_t) r0 * Ld, T, Ld, d0.tq, l.fmt.gu_type);
    CK(cudaMemcpyAsync(h_ids + (size_t) r0 * K, ids + (size_t) r0 * K, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_wts + (size_t) r0 * K, wts + (size_t) r0 * K, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st));
    if (devs.size() > 1)
        CK(cudaMemcpyAsync(hf ? tq_h2 : tq_h, d0.tq, MMQ::q8_bytes(T, Ld), cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(hf ? routed2 : routed, st));
}

void Prompt::start_moe(Layer& l, int T, int r0, int hf) {
    const int K = (int) m->g.top_k;
    CK(cudaEventSynchronize(hf ? routed2 : routed));
    mark(1);
    plan_layer(l, T, hf, h_ids + (size_t) r0 * K, h_wts + (size_t) r0 * K);
    mark(2);
    if (streamer != 0) enqueue(devs[0], l, T, hf, r0);
    for (size_t d = 1; d < devs.size(); ++d)
        if ((int) d != streamer) enqueue(devs[d], l, T, hf, r0);
    enqueue(devs[(size_t) streamer], l, T, hf, r0);
}

void Prompt::moe_b(Layer& l, int T, bool shared_done) {
    route_out(l, T, 0, 0);
    const auto t0 = Clock::now();
    start_moe(l, T, 0, 0);
    if (!shared_done) shared_expert(l, T, sy);
    finish_moe(l, T, 0, 0);
    ms_moe += ms_since(t0);
}

}   // namespace lamina::hy4
