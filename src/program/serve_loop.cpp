// src/program/serve_loop.cpp - Flash-Next's persistent engine (serve_loop.hpp): the loop's start up to READY, its
// requests and their steps.

#include "serve_loop.hpp"

#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/session.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/sampling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace lamina::program {

namespace {

/// A serve request that failed on a CUDA fault (an illegal address: the context is lost for the whole process) hands
/// it on at once (#224), the clock locks released first: the server gives the engine up, a standalone engine ends
/// (destructors run on the lost context can hang).  An out-of-memory (a window's graph that did not fit) loses nothing:
/// it is taken off the thread and the engine ends the ordinary way, so the request's ERR reaches the client and the
/// next request starts the engine again (#37).  cudaGetLastError() clears a fault from the thread too: the probe asks
/// each context (cudaMemGetInfo, which does not wait for queued work).
void hand_on_cuda_fault() {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void) cudaGetLastError();
    (void) lamina::core::failed_call_code();
}

}   // namespace

ServeLoop::Request::Request(ServeLoop& s)
    : dr(s.ver, s.drafter, s.drive, *s.lookup, s.rounds, s.o, s.rv.eos_ids, s.rv.max_context, s.rv.adapt_every),
      dprob((size_t) s.W, 0.0f) {}

int ServeLoop::run() {
    if (const int rc = start(); rc != 0) return rc;
    std::string line;
    while (next_line(line)) {
        if (line == proto::kQuit) break;
        if (loan_line(line)) continue;
        if (const int rc = request(line); rc != 0) return rc;
    }
    if (profile_dirty) save_profile("exit");   // QUIT, Ctrl+C, or the server closed stdin
    return 0;
}

int ServeLoop::start() {
    if (o.spec < 2 || rv.prefill_chunk <= 0 || thits.d_res == nullptr || host_res.empty()) {
        std::fprintf(stderr, "lamina serve: needs --spec T, --prefill CHUNK, --expert-profile P and --expert-cache\n");
        return 2;
    }
    use_mtp = !rv.mtp.empty();
    use_dflash = !rv.dflash.empty();
    drafter = eng.drafter();
    if (!use_mtp && !o.dump_draft_data.empty()) {
        std::fprintf(stderr, "lamina serve: --dump-draft-data needs the draft layer (--drafter FILE)\n");
        return 2;
    }
    ddump.dir = o.dump_draft_data;
    if (!ddump.dir.empty()) {
        rv.feed_max = 0;
        rv.prompt_split = 0;
    }
    if (!pp.setup(o, rv, eng.prompt_inputs(), err)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    if (pbuf.lend || pbuf.lend2)
        std::fprintf(stderr,
                     "lamina serve: the prompt path borrows up to %lld cache slots (%.2f GiB), %lld (%.2f GiB) "
                     "on the second GPU\n",
                     (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / kGiB, (long long) pbuf.loan2.slots(),
                     (double) pbuf.loan2.bytes() / kGiB);
    else
        std::fprintf(stderr,
                     "lamina serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
    mem_mark("the head and the prompt path");
    // ---- the elastic K/V (--kv-grow, kv_grow.hpp).  The slots it takes must stay below every loan the prompt path
    // can take.  Its buffers grow with the experts the cache does NOT hold (the prefetch area holds a layer's
    // streamed experts, Prefill::bytes_for), and every slot given up adds one: so the bound is the loan for the
    // longest chunk with a whole layer streamed, not the loan at start (that one let a later, larger loan reach the
    // given-up slots).
    {
        int64_t top = xcache.slots();
        if (pbuf.lend) {
            SlotLoan probe;
            probe.cache = &xcache;
            top = probe.plan(eng.worst_loan(pbuf.offload != nullptr))
                      ? std::min<int64_t>(probe.first, pbuf.loan.first >= 0 ? pbuf.loan.first : top)
                      : 0;   // no room for the worst loan: nothing can be given up
        }
        KvGrow::Home home;
        home.cache = &xcache;
        home.res = &host_res;
        home.d_res = d_res;
        home.profile = &profile;
        home.usage = &drive.d.usage;
        home.src = srcp;
        home.lay = &xlay;
        home.n_expert = g.n_expert;
        home.tier = &tier;
        home.quiesce = [&] {
            drive.join_adapt();
            cudaDeviceSynchronize();
            land_moves();
            cudaDeviceSynchronize();
        };
        if (!kvg.init(home, top, (int64_t) pin1.size(), rv.max_context, rv.vram_reserve_mib, o.max_context_fit))
            return 1;
        rv.max_context = kvg.context();
    }
    // Windows' VRAM budget (platform/vram_budget.hpp): the slots the K/V may take give VRAM back while it is short
    if (const lamina::core::OnDevice on(rv.main_gpu); kvg.on && vram.open(rv.main_gpu))
        std::fprintf(stderr,
                     "lamina serve: Windows' VRAM budget for GPU %d watched: the expert cache gives VRAM back while "
                     "other programs need it\n",
                     rv.main_gpu);
    if (!eng.make_verifier(ver)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    mem_mark("the verifier and the drafter's binding");
    eng.hook_verifier(ver);
    prefill.draft = use_mtp ? &mtp : nullptr;
    prefill.taps = use_dflash ? &dflash.prompt_taps() : nullptr;
    if (!o.expert_profile_save.empty()) {
        if (drive.d.usage.empty())
            std::fprintf(stderr, "lamina serve: --expert-profile-save needs the adaptive tiers (--adapt-every and "
                                 "--adapt-swaps above 0): nothing will be saved\n");
        else {
            drive.d.routed.assign(drive.d.usage.size(), 0);
            prompt_heat.assign(drive.d.usage.size(), 0.0);
        }
    }
    profile_saved_at = Clock::now();
    // ---- the prompt cache (lamina/core/prompt_cache.hpp)
    std::vector<lamina::core::QsaState*> kv_states;
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) kv_states.push_back(&ss.qsa_states[i]);
    if (use_mtp) kv_states.push_back(&mtp.kv_state());
    pcache.emplace(g, ss, kv_states, main_cs, o.cache);
    // the elastic K/V: a parked conversation's restore (or the live one's park) copies all its cells
    if (kvg.on) pcache->ensure_kv = [&](int64_t cells) { return kvg.ensure(cells + 256); };
    // --ram-reserve-mib: the expert arena is pinned, so the parked conversations are what the RAM gives way to.
    // A 16 GiB park beside a 101 GiB arena on a 125 GiB PC swapped the rest of the system to a halt for hours.
    pcache->open(o.cache);
    in.emplace(true);
    const char* replace_env = std::getenv("LAMINA_ARENA_REPLACE");   // =0: the A/B arm without it
    replace = o.arena_place && srcp == &arena_src && !profile_rank.empty() &&
              !(replace_env != nullptr && std::atoi(replace_env) == 0);
    // A throw-away part of one chunk through the prompt path before READY: a fresh engine's first prompt loads
    // each kernel it launches on each GPU (CUDA's lazy loading: a first 2K-token part 0.5 s slower than the next
    // on IQ3_S), so the first request does not.  The lent slots come back from the arena as they were (not by the
    // part's routing), the session is as at load, and the tiers and the learned profile do not count its routing.
    if (!o.no_warmup) {
        const Clock::time_point w0 = Clock::now();
        const int64_t wn = std::min<int64_t>(2048, rv.prefill_chunk);
        const std::vector<int64_t> wtok((size_t) wn, 198);   // newlines: any token does
        land_moves();
        pbuf.use_helper(true);
        if ((kvg.on && !kvg.ensure(wn + 256)) || !pbuf.take(wn, err) || !prefill.run(wtok.data(), wn, 0, err) ||
            !pbuf.give_back(*srcp, err)) {
            std::fprintf(stderr, "lamina serve: the warm-up: %s\n",
                         err.empty() ? "no VRAM for its cells" : err.c_str());
            return 1;
        }
        prefill.clear_routed();
        lamina::core::session_zero(ss, g, main_cs);
        cudaStreamSynchronize((cudaStream_t) main_cs);
        std::fprintf(stderr, "lamina serve: warmed up in %.0f ms (a prompt part of %lld tokens)\n",
                     std::chrono::duration<double, std::milli>(Clock::now() - w0).count(), (long long) wn);
    }
    pp_t0 = Clock::now();
    trace = std::getenv("LAMINA_TRACE") != nullptr;
    trace_t0 = Clock::now();
    prefill.on_progress = [&](double done) {
        if (!lead_split) lead_tick(((double) (pp_at - lead_from) + done * (double) lead_seg) / (double) lead_total);
    };
    psplit.on_progress = [&](int64_t p0, int64_t T, double done) {
        if (lead_split) lead_tick(((double) (p0 - lead_from) + done * (double) T) / (double) lead_total);
    };
    prefill.should_stop = [&] {
        pp_line(pp_at + prefill.processed());
        if (pp_at + pp_chunks++ * pp_chunk >= hold_from) clocks.hold();
        return in->stop.load();
    };
    {
        // every verify window's graph and the draft layer's, captured now rather than by the first request that
        // needs each: the VRAM line below counts their instantiates and the kernels they load
        const Clock::time_point c0 = Clock::now();
        if (!ver.capture_all(err) || (drafter != nullptr && !drafter->capture_all(err))) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "lamina serve: the windows' graphs captured in %.0f ms\n",
                     std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
    }
    {
        // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
        // and a page-in while the verify graph spins on a host flag stalls the request for good
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        std::string others;
        for (int t = 0; t < n_tiers; ++t) {
            size_t free_t = 0, total_t = 0;
            {
                const lamina::core::OnDevice on(rv.tier_gpus[(size_t) t]);
                lamina::core::device_mem_info(&free_t, &total_t);
            }
            others += ", " + std::to_string(free_t >> 20) + " MiB on the " + kTierName[t] + " GPU";
        }
        std::fprintf(stderr, "lamina serve: %lld MiB of VRAM free with everything loaded%s%s\n",
                     (long long) (free_b >> 20), others.c_str(),
                     free_b < ((size_t) 128 << 20)
                         ? " - LOW: requests may stall; lower --max-context or raise --vram-reserve-mib"
                         : "");
    }
    constexpr size_t kHistSlots = (size_t) lamina::program::kPenaltyWindow * (size_t) lamina::kernels::kVerifyMaxT;
    if (!hist_buf.alloc(kHistSlots * sizeof(int32_t)) || !hist_rows.alloc(kHistSlots * sizeof(int32_t))) {
        std::fprintf(stderr, "lamina serve: the penalty-history allocation failed\n");
        return 1;
    }
    d_hist = (int32_t*) hist_buf.get();
    {
        // what the server's Monitor tab shows; the experts in VRAM are every GPU's, as its VRAM figures
        size_t free_b = 0, total_b = 0;
        lamina::core::device_mem_info(&free_b, &total_b);
        int64_t vram_slots = xcache.slots(), vram_bytes = xcache.bytes();
        for (int t = 0; t < n_tiers; ++t) {
            vram_slots += tiers[(size_t) t].gpu.cache().slots();
            vram_bytes += tiers[(size_t) t].gpu.cache().bytes();
        }
        serve_print("INFO context=%lld kv=%s kv_resident=0 expert_slots=%lld expert_cache_mib=%lld spec=%d "
                    "mtp_max=%d lookup=%d vram_free_mib=%lld arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                    "spec_min_p=%.2f second_gpu=%d tail_role_token=%lld engine=" LAMINA_VERSION " fork=lamina\n",
                    (long long) rv.max_context, o.kv.c_str(), (long long) vram_slots, (long long) (vram_bytes >> 20),
                    o.spec, o.spec, o.spec_lookup, (long long) (free_b >> 20), (long long) (xlay.total >> 20),
                    pool.workers(), rv.pcie_frac, o.spec_min_p, rv.second_gpu, (long long) o.cache.tail_role);
    }
    print_cache();
    // --ple-io ram: READY only once the table is in RAM.  While it loads, its 28.8 GB of reads compete with the
    // requests and the rows still come from the SSD: a first chat right after READY decoded at ~21 tok/s instead
    // of ~95 and a 32K prompt read 13% slower.  LAMINA_PLE_RAM_NOWAIT=1: before.
    if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready() &&
        !std::getenv("LAMINA_PLE_RAM_NOWAIT")) {
        const auto w0 = std::chrono::steady_clock::now();
        ple_table.wait_ram_load();
        std::fprintf(stderr, "lamina serve: waited %.1f s for the PLE table before READY (%s)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     ple_table.ram_ready() ? "in RAM" : "its rows stay on the SSD");
    }
    serve_print("READY %lld stop\n", (long long) rv.max_context);   // "stop": this engine honours STOP
    lookup.emplace(o.spec_lookup, 32, o.spec_lookup > 0 ? (size_t) rv.max_context + 16 : 16);
    return 0;
}

void ServeLoop::save_profile(const char* why) {
    if (prompt_heat.empty()) return;
    const auto t0 = Clock::now();
    std::vector<double> heat(prompt_heat.size());
    for (size_t i = 0; i < heat.size(); ++i) heat[i] = (double) drive.d.routed[i] + prompt_heat[i];
    const auto ranked = lamina::core::blend_learned_profile(g.n_layers, g.n_expert, heat, profile);
    std::string e;
    if (lamina::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        std::fprintf(stderr, "lamina serve: expert profile saved to %s (%s, %.0f ms)\n", o.expert_profile_save.c_str(),
                     why, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    else std::fprintf(stderr, "lamina serve: the expert profile was not saved: %s\n", e.c_str());
    profile_saved_at = Clock::now();
    profile_dirty = false;
}

void ServeLoop::print_cache() {
    if (!pcache->enabled()) return;
    serve_print("%s\n", pcache->cache_line().c_str());
}

void ServeLoop::replan() {
    const auto sync_on = [](int dev) {
        const lamina::core::OnDevice on(dev);
        cudaDeviceSynchronize();
    };
    sync_on(rv.main_gpu);
    for (const int d : rv.tier_gpus) sync_on(d);
    // the CPU's experts the most routed lately first (the tiers' counts), the profile's order between equals
    const size_t n = profile_rank.size();
    std::vector<int32_t> order(n), rank(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int32_t) i;
    const std::vector<float>& u = drive.d.usage;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const float ua = u.empty() ? 0.0f : u[(size_t) a], ub = u.empty() ? 0.0f : u[(size_t) b];
        return ua != ub ? ua > ub : profile_rank[(size_t) a] < profile_rank[(size_t) b];
    });
    for (size_t k = 0; k < n; ++k) rank[(size_t) order[k]] = (int32_t) k;
    replace_planned = replace_left = arena_src.replan(rank, eng.arena_on_gpu());
    replace_t0 = Clock::now();
}

bool ServeLoop::next_line(std::string& out) {
    while (replace_left > 0 && !in->ready()) {
        replace_left = arena_src.replace_some(16);
        if (replace_left == 0)
            std::fprintf(stderr, "lamina serve: --arena-place: %zu swaps between requests in %.0f ms\n",
                         replace_planned, std::chrono::duration<double, std::milli>(Clock::now() - replace_t0).count());
    }
    if (replace_left > 0)
        std::fprintf(stderr, "lamina serve: --arena-place: %zu of %zu swaps made before the request\n",
                     replace_planned - replace_left, replace_planned);
    // the parked conversations the next park would evict, written to the disk tier ahead
    while (!in->ready() && pcache->write_ahead()) {}
    // the learned profile, while no request waits, once its interval has passed since the last save
    const bool periodic = !prompt_heat.empty() && o.expert_profile_save_min > 0;
    const auto every =
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(o.expert_profile_save_min * 60.0));
    while (periodic && profile_dirty && !in->ready()) {
        if (Clock::now() >= profile_saved_at + every) save_profile("between requests");
        else in->wait_until(profile_saved_at + every);
    }
    return in->next(out);
}

void ServeLoop::pp_line(int64_t done) {
    if (pp_total <= 0) return;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
    serve_print("PP %lld %lld %.0f %.1f\n", (long long) (done - pp_from), (long long) pp_total, ms,
                ms > 0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
}

void ServeLoop::land_moves() {
    tier.apply_pending(true);
    for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
}

void ServeLoop::tr(const char* what, long long a, long long b) {
    if (!trace) return;
    std::fprintf(stderr, "lamina trace: %s %lld %lld (%.1f ms)\n", what, a, b,
                 std::chrono::duration<double, std::milli>(Clock::now() - trace_t0).count());
    std::fflush(stderr);
}

void ServeLoop::lead_tick(double all) {
    if (!lead_on.load(std::memory_order_relaxed)) return;
    const Clock::time_point now = Clock::now();
    if (lead_t0 == Clock::time_point{}) lead_t0 = now;
    if (all < 0.02 || std::chrono::duration<double>(now - lead_t0).count() * (1.0 - all) / all > o.clocks_lead) return;
    lead_on.store(false);
    clocks.hold();
    tr("clocks asked for, at this 1/1000 of the part", (long long) (1000.0 * all));
}

ServeLoop::TierCounters ServeLoop::tier_counters() {
    TierCounters c{tier.swaps, tier.fills, tier.dropped, drive.d.tier_skipped, {}};
    for (int t = 0; t < n_tiers; ++t) {
        const lamina::core::TierGpu& gp = tiers[(size_t) t].gpu;
        const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
        const Drive::TierPower& pw = drive.power[t];
        c.gpu[t] = {gp.entries_done, gp.experts,         gp.layers,        ad.swaps,  ad.fills,
                    ad.dropped,      gp.prefetch_copied, gp.prefetch_used, pw.rounds, pw.rounds_asleep,
                    pw.sleeps,       pw.us_awake,        pw.us_asleep};
    }
    return c;
}

bool ServeLoop::enc_unlend(std::string& why) {
    if (enc_loan.cache == nullptr) return true;
    const bool ok = enc_loan.give_back(*srcp, g.n_expert, why);
    enc_loan = SlotLoan{};
    return ok;
}

bool ServeLoop::vram_check(std::string& e, bool settle, bool may_take) {
    lamina::platform::VramReading r;
    if (settle) {
        const lamina::core::OnDevice on(rv.main_gpu);
        if (!vram.read_settled(r)) return true;
    } else if (!vram.read(r)) {
        return true;
    }
    const double now_s = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    const lamina::platform::VramStep s = vram_policy.step(r, kvg.lent_bytes(), now_s);
    const double budget_mib = (double) r.budget / kMiB, use_mib = (double) r.usage / kMiB;
    tr("VRAM budget, use (MiB)", (long long) budget_mib, (long long) use_mib);
    if (s.give > 0) {
        uint64_t freed = 0;
        int64_t slots = 0, moved = 0;
        if (!kvg.give_vram(s.give, freed, slots, moved)) {
            e = "giving VRAM back to other programs failed";
            return false;
        }
        if (freed > 0) {
            vram_floor_said = false;
            std::fprintf(stderr,
                         "lamina serve: other programs need GPU %d's VRAM (Windows' budget for the engine %.0f MiB, "
                         "its use %.0f): the expert cache gave %.0f MiB back, %lld slots (%lld hotter experts moved "
                         "to colder ones' slots)\n",
                         rv.main_gpu, budget_mib, use_mib, (double) freed / kMiB, (long long) slots, (long long) moved);
        } else if (!vram_floor_said) {
            vram_floor_said = true;
            std::fprintf(stderr,
                         "lamina serve: other programs need GPU %d's VRAM (Windows' budget for the engine %.0f MiB, "
                         "its use %.0f) and the expert cache is at its floor: Windows moves the rest to system RAM, "
                         "which slows generation\n",
                         rv.main_gpu, budget_mib, use_mib);
        }
    } else if (s.take > 0 && may_take) {
        uint64_t got = 0;
        int64_t slots = 0;
        if (!kvg.take_vram(s.take, got, slots)) {
            e = "taking VRAM back from other programs failed";
            return false;
        }
        if (got > 0) {
            vram_floor_said = false;
            std::fprintf(stderr,
                         "lamina serve: GPU %d's VRAM has room again (Windows' budget for the engine %.0f MiB, its use "
                         "%.0f): the expert cache took %.0f MiB back, %lld slots refilled with the hottest experts\n",
                         rv.main_gpu, budget_mib, use_mib, (double) got / kMiB, (long long) slots);
        }
    }
    return true;
}

bool ServeLoop::loan_line(const std::string& line) {
    if (proto::has_fields(line, proto::kLend)) {
        long long dev = -1;
        unsigned long long bytes = 0;
        std::string why;
        if (std::sscanf(line.c_str() + 5, "%lld %llu", &dev, &bytes) != 2 || bytes == 0) {
            why = "expected LEND <device> <bytes>";
        } else if (!io.in_process) {
            why = "a loan is memory of the engine's own process";
        } else if (enc_loan.cache != nullptr) {
            why = "a loan is out already";
        } else if (srcp == nullptr) {
            why = "the experts have no arena to come back from";
        } else {
            SlotLoan l;
            if (dev == rv.main_gpu && d_res != nullptr && !host_res.empty()) {
                l.cache = &xcache;
                l.res = &host_res;
                l.d_res = d_res;
                l.keep = (int64_t) pin1.size();
            }
            for (int t = 0; t < n_tiers && l.cache == nullptr; ++t)
                if (tiers[(size_t) t].gpu.device() == dev && !tiers[(size_t) t].res.empty()) {
                    l.cache = &tiers[(size_t) t].gpu.cache();
                    l.res = &tiers[(size_t) t].res;
                    l.keep = (int64_t) work_pins[(size_t) t].size();
                }
            l.device = (int) dev;
            l.main_device = rv.main_gpu;
            if (l.cache == nullptr) {
                why = "the engine has no expert cache on GPU " + std::to_string(dev);
            } else {
                land_moves();
                if (!l.plan((bytes + 255) & ~255ull)) {
                    why = "GPU " + std::to_string(dev) + "'s expert cache cannot spare " + std::to_string(bytes >> 20) +
                          " MiB";
                } else if (kvg.reaches(l)) {
                    // (the slots below the prompt path's worst loan are the elastic K/V's to take)
                    why = "the main GPU's cache lends " +
                          std::to_string(((uint64_t) xcache.bytes() - l.offset(kvg.top)) >> 20) +
                          " MiB above the slots the K/V may take, less than the " + std::to_string(bytes >> 20) +
                          " asked for";
                } else {
                    l.lend();
                    enc_loan = l;
                }
            }
        }
        if (why.empty())
            serve_print("LENT %llu %llu %lld %zu\n", (unsigned long long) (uintptr_t) enc_loan.base(),
                        (unsigned long long) enc_loan.bytes(), (long long) enc_loan.slots(), enc_loan.lent.size());
        else serve_print("ERR no loan: %s\n", why.c_str());
        return true;
    }
    if (line == proto::kUnlend) {
        std::string why;
        if (enc_unlend(why)) serve_print("UNLENT\n");
        else serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
        return true;
    }
    return false;
}

void ServeLoop::report(const std::string& e) {
    std::fprintf(stderr, "lamina serve: %s\n", e.c_str());
    hand_on_cuda_fault();   // (a fault's FAULT first: lamina's read of the request ends at an ERR)
    serve_print("ERR %s\n", e.c_str());
}

int ServeLoop::request(const std::string& line) {
    Request rq(*this);
    if (enc_loan.cache != nullptr) {   // a request while a loan is out: the slots come back first
        std::string why;
        std::fprintf(stderr, "lamina serve: a request came while the image encoder's loan was out: taken back\n");
        if (!enc_unlend(why)) {
            serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
            return 1;
        }
    }
    in->start_request();   // a STOP that arrived between requests is stale; one after the line is this request's
    err.clear();           // a stopped request's "cancelled" is stale
    const bool geni = proto::has_fields(line, proto::kGenI);
    if (!geni && !proto::has_fields(line, proto::kGen)) {
        serve_print("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
        return 0;
    }
    // optional keys between max_new and the ids: the sampler's (temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N, bias=ID:F,...), img_keys (each
    // picture's key from the server, its normalized bytes' hash, in prompt order: the conversation cache then
    // matches a picture by key and grid, not by its embedding floats), and this path's spec_min_p=F (this
    // request's draft floor) and score=ID:ID:... (an `LP` line with those ids' log-probabilities after the
    // prompt, before the first `T`); unknown keys are skipped.  Absent keys: greedy, no penalties.
    lamina::program::GenRequest gq;
    rq.spec_min_p = o.spec_min_p;
    std::string bad = lamina::program::parse_gen_line(line, geni, gq, [&](const std::string& key, const char* v) {
        if (key == "spec_min_p") rq.spec_min_p = std::clamp((double) std::strtof(v, nullptr), 0.0, 1.0);
    });
    // the room: before a cell's position is written (the image path's table holds max_context + 64 of them)
    if (bad.empty()) bad = lamina::program::gen_fits(gq, n_vocab, rv.max_context - 8);
    if (!bad.empty()) {
        serve_print("ERR %s\n", bad.c_str());
        return 0;
    }
    rq.max_new = gq.max_new;
    rq.score = std::move(gq.score);
    const lamina::program::Sampling& req_smp = gq.smp;   // the sampler's keys
    const std::vector<uint64_t>& req_img_keys = gq.img_keys;
    const std::string& emb_path = gq.emb;
    rq.ids.assign(gq.ids.begin(), gq.ids.end());
    rq.n = (int64_t) rq.ids.size();
    req_imgs.clear();
    if (geni && !o.vision) {
        serve_print("ERR this engine was started without --vision\n");
        return 0;
    }
    if (geni || !mrope_identity) {
        // positions for every cell this request can reach; the identity again for a text request
        std::string ve;
        row_ptr.assign((size_t) rq.n, nullptr);
        const int64_t cells = (int64_t) mrope_host.size() / 3;
        auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
            mrope_host[(size_t) c * 3] = (int32_t) t;
            mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
            mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
        };
        if (!geni) {
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
        } else {
            lamina::program::ImageCells ic;
            ve = lamina::program::picture_cells(emb_path, rq.ids,
                                                {(int32_t) rv.chat.image_pad, (int32_t) rv.chat.video_pad}, g.n_embd,
                                                req_img_keys, ic);
            if (ve.empty()) {
                img_rows = std::move(ic.rows);
                for (const auto& pic : ic.pictures) req_imgs.push_back({pic.cell, pic.key});
                for (int64_t c = 0; c < rq.n; ++c) {
                    put(c, ic.mrope[(size_t) c * 3], ic.mrope[(size_t) c * 3 + 1], ic.mrope[(size_t) c * 3 + 2]);
                    if (ic.cell_row[(size_t) c] >= 0)
                        row_ptr[(size_t) c] = img_rows.data() + (size_t) ic.cell_row[(size_t) c] * (size_t) g.n_embd;
                }
                for (int64_t c = rq.n; c < cells; ++c)
                    put(c, ic.next + (c - rq.n), ic.next + (c - rq.n), ic.next + (c - rq.n));
            }
        }
        tr("positions built", (long long) img_rows.size());
        cudaDeviceSynchronize();
        tr("device idle");
        if (ve.empty() && !mrope.upload(mrope_host)) ve = "the image position upload failed";
        if (!ve.empty()) {
            // leave the table as the identity so the next text request is untouched
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
            mrope.upload(mrope_host);
            mrope_identity = true;
            serve_print("ERR %s\n", ve.c_str());
            return 0;
        }
        mrope_identity = !geni;
    }
    prefill.embd_rows = geni ? row_ptr.data() : nullptr;
    // Windows' VRAM budget (settled: the card idle since the last request), then the elastic K/V: room for this
    // prompt (KvGrow::fit)
    if (!vram_check(err, true)) {
        serve_print("ERR %s\n", err.c_str());
        return 1;
    }
    if (const char* no = kvg.fit(rq.n, pcache->live_cells())) {
        serve_print("ERR %s\n", no);
        return 1;
    }
    lamina::kernels::SamplerParams req_sp = lamina::program::sampler_params(req_smp);
    if (const lamina::core::OnDevice on(rv.main_gpu);   // the head's GPU, the verifier's sampling
        !bias_row.set(req_smp.bias, n_vocab, req_sp.logit_bias, err)) {
        serve_print("ERR %s\n", err.c_str());
        return 0;
    }
    ver.set_sampling(req_sp);
    if (drafter != nullptr) drafter->set_sampling(req_sp);   // a sampled request's drafts: by their chance to pass
    rq.hist_n = req_sp.penalty_last_n;                       // (kPenaltyWindow at most)
    ver.set_history(hist_rows.d, d_hist, rq.hist_n);
    req_tiers = tier_counters();
    rq.r0 = Clock::now();
    // ---- the prompt cache: continue from the longest prefix it holds (or start from an empty sequence).
    // GENI requests are cacheable too, but only after the parser has supplied embedding/grid identities.
    rq.track = pcache->enabled();
    rq.reuse = pcache->begin(rq.ids, req_imgs);
    tr("request", rq.n, rq.reuse);
    if (!ddump.dir.empty()) {
        if (!ddump.open(err)) {
            report(err);
            return 1;
        }
        const int64_t HCN = g.hc * g.n_embd;
        prefill.on_final = [this, &rq, HCN](const float* R, int64_t T, int64_t p0, void* s) {
            cudaStreamSynchronize((cudaStream_t) s);
            ddump.put_rows(R, T, HCN);
            for (int64_t t = 0; t < T; ++t)
                ddump.put_meta((int32_t) (p0 + t), (int32_t) rq.ids[(size_t) (p0 + t)], -1, nullptr, 0);
        };
    }
    if (drafter != nullptr) drafter->set_prompt(rq.ids.data(), rq.reuse, rq.n);
    // ---- the rest of the prompt, [reuse, n - 1): its batched part, the checkpoints on the way
    // (prompt_plan.hpp)
    rq.plan = plan_prompt(
        rq.ids, req_imgs, prev_prompt, prev_imgs, rq.reuse,
        {rq.track, o.cache.tail_role, rv.feed_max, rv.prefill_chunk, lamina::prefill::Prefill::kMarkGrid}, rv.chat);
    prev_prompt.assign(rq.ids.begin(), rq.ids.end());
    prev_imgs = req_imgs;
    rq.batched_end = rq.plan.batched_end;
    if (const int rc = prompt_part(rq); rc != 0) return rc;
    if (const int rc = feed_prompt(rq); rc != 0) return rc;
    if (const int rc = decode(rq); rc != 0) return rc;
    answer(rq);
    return 0;
}

int ServeLoop::prompt_part(Request& rq) {
    if (rq.batched_end > rq.reuse) {
        tr("prompt tiers", rq.batched_end - rq.reuse);
        land_moves();
        tr("prompt tiers landed");
        // --prompt-split: a prompt of more than one chunk, when the stages' caches can lend the split's bytes.
        // The checkpoints every --prompt-cache-every cells fall at the chunks' ends.
        // --prompt-split-from: a part of one chunk in two, where it is long enough for the stages to pay.
        const int64_t part = rq.batched_end - rq.reuse;
        if (!pp.take_for(part, rq.batched_end, err)) {
            report(err);
            return 1;
        }
        const bool halves = pp.halves, split_on = pp.split_on();
        const int64_t chunk = pp.chunk;
        if (pp.split_try && !split_on) tr("prompt split: the stages' caches cannot lend its bytes");
        // (a part in two halves keeps its one checkpoint, at its end)
        const int64_t step = halves && split_on ? part : std::max<int64_t>(1, o.cache.every / rv.prefill_chunk) * chunk;
        pp_chunk = chunk;
        tr("prompt slots lent", chunk);
        // (a later tier that computes its experts in the prompt, or runs a stage of it, works from its first
        // chunk on; a part in two halves is held from its start, as in one chunk)
        const bool tier_in_prompt = pbuf.helping || (split_on && pbuf.mid);
        hold_from = tier_in_prompt || halves ? rq.reuse : rq.batched_end - chunk;
        lead_on.store(false);
        if (tier_in_prompt) {
            clocks.sleep(rv.tier_gpus[1], false);   // (a tier that sleeps wakes for a prompt it computes in)
        } else if (o.clocks_lead >= 0) {
            hold_from = INT64_MAX;
            lead_split = split_on;
            lead_from = rq.reuse;
            lead_total = part;
            lead_t0 = Clock::time_point{};
            lead_on.store(true);
        }
        // a return on an error below lets the second stage end first: its worker writes checkpoints into
        // pcache's buffers, which go before psplit (finish after a finish does nothing)
        struct SplitEnd {
            lamina::prefill::PromptSplit* s = nullptr;
            ~SplitEnd() {
                std::string e;
                if (s != nullptr) s->finish(e);
            }
        } split_end;
        if (split_on) {
            if (!psplit.begin(pbuf.split_regions, chunk, rq.reuse, rq.batched_end, rq.track, err)) {
                report(err);
                return 1;
            }
            split_end.s = &psplit;
            pcache->split_from = psplit.at();
            pcache->split_save = [this](int64_t pos, void* host) { psplit.checkpoint(pos, host); };
        }
        prefill.clear_routed();
        // --prefill-profile: this part's sections (the stats count from the start)
        prefill.profile = o.prefill_profile;
        if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
        const lamina::prefill::PrefillStats prof0 = prefill.stats();
        std::vector<lamina::prefill::PrefillStats> prof0_st;
        for (int st = 0; o.prefill_profile && split_on && st < psplit.stages(); ++st)
            prof0_st.push_back(psplit.stats(st));
        if (pbuf.lend && kvg.reaches(pbuf.loan) && kvg.lo < kvg.top) {
            report("the prompt path's loan reached the slots the elastic K/V took (a bug: --no-kv-grow)");
            return 1;
        }
        tr("prompt start", rq.reuse, rq.batched_end);
        pp_from = rq.reuse;
        pp_total = rq.n - 1 - rq.reuse;
        pp_t0 = rq.r0;
        for (int64_t a0 = rq.reuse; a0 < rq.batched_end;) {
            // Windows' VRAM budget between runs, gives alone while the slots are lent (those given up are below the
            // loan; a prompt in stages, whose stages borrow the tiers' slots, is checked at its start alone)
            if (a0 > rq.reuse && !split_on && !vram_check(err, false, false)) {
                report(err);
                return 1;
            }
            int64_t b0 = rq.track ? std::min(rq.batched_end, a0 + step) : rq.batched_end;
            // the run fills the checkpoint at its end as it goes (Prefill::set_checkpoint), and the `wanted`
            // ones inside it (Prefill::set_marks; a split prompt's stages theirs), each into a pinned buffer of
            // its own: the run ends at one that gets none, or at the first if the marks' device buffers are
            // not there (its checkpoint then the run's end); the `optional` one is left out there instead
            void* const ck = rq.track ? pcache->prepare() : nullptr;
            std::vector<std::pair<int64_t, void*>> marks;
            bool cut = false;
            for (auto c = rq.plan.wanted.begin(); c != rq.plan.wanted.end();) {
                if (*c <= a0 || *c >= b0) {
                    ++c;
                    continue;
                }
                void* const h = pcache->prepare_more();
                if (h == nullptr && *c == rq.plan.optional) {
                    c = rq.plan.wanted.erase(c);
                    continue;
                }
                if (h == nullptr) {
                    b0 = *c;
                    cut = true;
                    break;
                }
                marks.emplace_back(*c, h);
                ++c;
            }
            if ((split_on && !psplit.set_marks(marks)) || !prefill.set_marks(marks)) {
                rq.plan.wanted.erase(std::remove(rq.plan.wanted.begin(), rq.plan.wanted.end(), rq.plan.optional),
                                     rq.plan.wanted.end());
                for (const auto& mk : marks)   // (set_marks fails with marks alone; they ascend)
                    if (mk.first != rq.plan.optional) {
                        b0 = mk.first;
                        cut = true;
                        break;
                    }
                marks.clear();   // (their buffers go back at the next prepare())
                prefill.set_marks({});
                if (split_on) psplit.set_marks({});
            }
            // a short piece after such a cut goes through verify windows, as a short last chunk
            if (cut && b0 >= rq.plan.media_end && rq.batched_end - b0 <= rv.feed_max) rq.batched_end = b0;
            prefill.set_checkpoint(b0, ck);
            tr("prompt run begins", a0, b0);   // (its checkpoints' buffers ready)
            pp_at = a0;
            pp_chunks = 0;
            lead_seg = b0 - a0;
            if (!prefill.run(rq.ids.data() + a0, b0 - a0, a0, err)) {
                prefill.checkpoint_wait();   // (its copies land before the buffers go back)
                // an error while a STOP is set is still an error: the states may have gone past the chunks
                if (!prefill.stopped()) {
                    report(err);
                    return 1;
                }
                // STOP: the session holds the chunks read before it
                if (rq.track && prefill.processed() > 0) pcache->set(a0, rq.ids.data() + a0, prefill.processed());
                break;
            }
            tr("prompt run", a0, b0);
            const bool filled = prefill.checkpoint_wait();
            if (rq.track) {
                int64_t at = a0;
                for (const auto& [pos, host] : marks) {
                    pcache->set(at, rq.ids.data() + at, pos - at);
                    if (filled) pcache->checkpoint(pos, host);
                    tr("prompt checkpoint inside the run", pos);
                    at = pos;
                }
                pcache->set(at, rq.ids.data() + at, b0 - at);
                pcache->checkpoint(b0, filled ? ck : nullptr);
                tr("prompt checkpoint", b0);
            }
            if (split_on) psplit.ran(b0);
            a0 = b0;
        }
        if (split_on) {   // the second stage's last chunk, and its layers' state back in the session
            pcache->split_from = 0;
            pcache->split_save = nullptr;
            if (!psplit.finish(err)) {
                report(err);
                return 1;
            }
            tr("prompt split done");
        }
        // the tiers' moves (deterministic modes: refilled before the windows, as they were)
        if (!pp.give_back(err)) {
            report("refilling a lent slot failed: " + err);
            return 1;
        }
        add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
        add_prompt_usage(prompt_heat, prefill.routed(), g.n_expert);   // (empty: no learned profile)
        tr("prompt done (slots refilled)");
        // the DFlash2 drafter's context: the part's positions its first block reaches (a stopped part's are left)
        if (use_dflash && !prefill.stopped() && !dflash.inject_prompt(rq.batched_end, err)) {
            report(err);
            return 1;
        }
        if (o.prefill_profile) {
            std::fprintf(stderr,
                         "lamina serve: a batched part of %lld tokens at %lld, %.1f ms; its PLE rows "
                         "waited for %.1f ms\n",
                         (long long) (rq.batched_end - rq.reuse), (long long) rq.reuse,
                         prefill.stats().ms_total - prof0.ms_total, prefill.stats().ms_ple - prof0.ms_ple);
            print_sections("", prefill.stats(), &prof0);
            for (size_t st = 0; st < prof0_st.size(); ++st)
                print_sections(st == 0 ? " (the second stage)" : " (the third stage)", psplit.stats((int) st),
                               &prof0_st[st]);
            std::fflush(stderr);
        }
        if (trace) {   // the runners' totals since the start (a request's: the difference from the line before)
            const lamina::prefill::PrefillStats& ps = prefill.stats();
            std::fprintf(stderr,
                         "lamina trace: prompt experts so far: %lld chunks in %.0f ms; main GPU streamed %lld, "
                         "resident %lld, %.1f ms queuing",
                         (long long) ps.chunks, ps.ms_total, (long long) ps.experts_streamed,
                         (long long) ps.experts_resident, ps.ms_experts_host);
            if (pbuf.offload != nullptr)
                std::fprintf(stderr,
                             "; second GPU streamed %lld (%lld ahead), resident %lld, %.1f ms queuing, %.1f "
                             "ms GPU",
                             (long long) offload.experts_streamed, (long long) offload.experts_prefetched,
                             (long long) offload.experts_resident, offload.ms_host, offload.ms_gpu);
            if (pbuf.help)
                std::fprintf(stderr, "; %s GPU resident %lld, %.1f ms queuing, %.1f ms GPU", kTierName[1],
                             (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
            for (int st = 0; pbuf.split != nullptr && st < psplit.stages(); ++st) {
                const lamina::prefill::PrefillStats& p2 = psplit.stats(st);
                std::fprintf(stderr,
                             "; stage %d %lld chunks in %.0f ms, streamed %lld (%lld ahead), resident %lld, "
                             "%.1f ms queuing",
                             st + 2, (long long) p2.chunks, p2.ms_total, (long long) p2.experts_streamed,
                             (long long) p2.experts_prefetched, (long long) p2.experts_resident, p2.ms_experts_host);
                if (pbuf.mid && st == 0)
                    std::fprintf(stderr,
                                 ", its share on the second GPU streamed %lld (%lld ahead), resident %lld, "
                                 "%.1f ms queuing, %.1f ms GPU",
                                 (long long) pbuf.offload_mid.experts_streamed,
                                 (long long) pbuf.offload_mid.experts_prefetched,
                                 (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                                 pbuf.offload_mid.ms_gpu);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
    }
    return 0;
}

int ServeLoop::feed_prompt(Request& rq) {
    DecodeRound& dr = rq.dr;
    // prompt tokens through verify windows as wide as the verifier's: each window is committed whole, and the
    // draft layer catches up on the same cells (its front alone: no draft, the prompt's own tokens come next)
    auto feed = [&](int64_t from, int64_t to) -> bool {
        for (int64_t j = from; j < to;) {
            const int T = (int) std::min<int64_t>(W, to - j);
            for (int i = 0; i < T; ++i) dr.window[(size_t) i] = (int32_t) rq.ids[(size_t) (j + i)];
            if (dr.run_window(T, j, true, err) != DecodeRound::Fail::None) {
                if (drive.d.failed && drive.d.fail) err = drive.d.fail;
                return false;
            }
            if (const int r = ver.nonfinite(T); r >= 0) {
                rq.poison_at = j + r;
                return true;
            }
            if (!ver.commit(T, err, false)) return false;   // beside the draft
            for (int i = 0; i < T; ++i) dr.outv[(size_t) i] = (int32_t) rq.ids[(size_t) (j + i + 1)];
            if ((drafter != nullptr && !drafter->catch_up(dr.outv.data(), j, T, err)) || !ver.wait_commit(err))
                return false;
            if (rq.track) pcache->set(j, rq.ids.data() + j, T);
            j += T;
        }
        return true;
    };
    rq.merge_from = rq.n - 1;
    clocks.hold();
    if (!in->stop.load()) {
        struct NoHeadSampling {   // every token is committed and the picks are discarded
            lamina::core::Verifier& v;
            explicit NoHeadSampling(lamina::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
            ~NoHeadSampling() { v.set_head_sampling(true); }
        } no_head_sampling(ver);
        if (pp_total == 0) {
            pp_from = rq.reuse;
            pp_total = rq.n - 1 - rq.reuse;
            pp_t0 = rq.r0;
        }
        auto feed_to = [&](int64_t from, int64_t to) -> bool {   // with the `wanted` checkpoints on the way
            for (int64_t c : rq.plan.wanted)
                if (rq.track && c > from && c < to) {
                    if (!feed(from, c)) return false;
                    if (rq.poison_at >= 0) return true;
                    pcache->checkpoint(c);
                    from = c;
                }
            return feed(from, to);
        };
        // the turn's checkpoint, and the last feed window as the first decode window where it has room
        const MergePoint mp = merge_point(rq.n, rq.plan.q, rq.batched_end, rq.plan.wanted, rq.track, W,
                                          rq.max_new > 0 && rq.score.empty() && !ddump.on());
        const int64_t split = mp.split;
        rq.merge_from = mp.merge_from;
        if (!feed_to(rq.batched_end, split)) {
            report(err);
            return 1;
        }
        if (split > rq.batched_end) pp_line(split);
        if (rq.track && split == rq.plan.q && rq.poison_at < 0) pcache->checkpoint(rq.plan.q);
        if (rq.poison_at < 0 && !feed_to(split, rq.merge_from)) {
            report(err);
            return 1;
        }
        if (rq.merge_from > split) pp_line(rq.merge_from);
        if (rq.track && rq.poison_at < 0) pcache->checkpoint(rq.merge_from);
    }
    pp_total = 0;
    rq.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - rq.r0).count();
    return 0;
}

int ServeLoop::decode(Request& rq) {
    DecodeRound& dr = rq.dr;
    // the verify windows: the first holds the prompt's tokens from merge_from on (its last alone when the last
    // feed window was full, or none ran)
    rq.finish = rq.poison_at >= 0 ? proto::kFinishNonfinite : proto::kFinishLength;
    rq.d0 = Clock::now();
    // the expert-cache hits of the decode: rows a GPU computes from its VRAM cache, of all routed rows, and those
    // the main GPU read over PCIe
    rq.hits0 = drive.d.vram_entries();
    rq.look0 = drive.d.routed_entries();
    rq.pcie0 = drive.d.pcie_entries;
    std::vector<int32_t> consumed;   // what the state has read, for the penalties
    if (rq.hist_n > 0)
        for (int64_t i = 0; i < rq.merge_from; ++i) consumed.push_back((int32_t) rq.ids[(size_t) i]);
    if (o.spec_lookup > 0) {
        ids32.resize((size_t) rq.n);
        for (int64_t i = 0; i < rq.n; ++i) ids32[(size_t) i] = (int32_t) rq.ids[(size_t) i];
        lookup->assign(ids32.data(), ids32.size());
    }
    // the client's next turn continues from the committed cells: the windows stop at max_new and at a drafted
    // end-of-turn token, and at the context's end the decode does
    dr.begin(rq.merge_from, (int32_t) rq.ids[(size_t) rq.merge_from], rq.max_new,
             {.first_T = (int) (rq.n - rq.merge_from),
              .first = rq.ids.data() + rq.merge_from,
              .cut = true,
              .nonfinite = true,
              .dprob = rq.dprob.data(),
              .min_p = (float) rq.spec_min_p});
    ver.set_logits_wanted(!rq.score.empty() || ddump.on());   // score=: a split head's first row whole
    std::vector<float> dd_logits(ddump.on() ? (size_t) W * (size_t) n_vocab : 0);
    dr.before_run = [&](int T, std::string& e) {
        if (!vram_check(e)) return false;   // Windows' VRAM budget
        // the elastic K/V: the window's cells and the drafter's beyond them
        if (kvg.on && dr.p + T + 64 > kvg.cells && !kvg.ensure(dr.p + T + 64)) {
            e = "the K/V cannot grow: no VRAM is left";
            return false;
        }
        if (rq.hist_n > 0)   // row t counts what plain decode would have: the state's tokens, then window[0..t]
            lamina::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), dr.window.data(), T, rq.hist_n,
                                          hist_rows.h);
        tr("window", dr.p, T);
        return true;
    };
    dr.after_run = [&](int, std::string& e) {
        // score=: the first window's row is the distribution right after the prompt; the candidates'
        // log-probabilities go out as one `LP id:logprob ...` line before the first `T` (an `LP` alone when
        // the row cannot be read: the request fails, the engine goes on)
        if (dr.first_window && !rq.score.empty()) {
            std::vector<float> row((size_t) n_vocab);
            const bool read = ver.copy_logits(1, row.data(), e);
            if (!read) std::fprintf(stderr, "lamina serve: score=: %s\n", e.c_str());
            lamina::program::print_logprobs(rq.score, read ? row.data() : nullptr, n_vocab);
            ver.set_logits_wanted(false);
        }
        return true;
    };
    dr.on_commit = [&](int T, int a) {
        if (rq.track) pcache->set(dr.p, dr.window.data(), a + 1);   // the committed cells p .. p + a
        if (rq.hist_n > 0) consumed.insert(consumed.end(), dr.window.begin(), dr.window.begin() + a + 1);
        if (!dr.first_window) {
            rq.draft_offered += T - 1;
            rq.draft_accepted += a;
        }
    };
    dr.on_token = [](int, int32_t t) { serve_print("T %d\n", (int) t); };
    dr.after_drafts = [&](int T, int a, bool eos, std::string& e) {
        if (!ddump.on()) return true;
        // the window's committed positions: rows, logits, and the drafts made after them
        if (!ver.copy_logits(a + 1, dd_logits.data(), e)) return false;
        ddump.put_rows(ver.final_R_all(), a + 1, g.hc * g.n_embd);
        for (int i = 0; i <= a; ++i)
            ddump.put_meta((int32_t) (dr.p + i), dr.window[(size_t) i], dr.outv[(size_t) i],
                           dd_logits.data() + (size_t) i * (size_t) n_vocab, n_vocab);
        const bool none = eos || dr.produced >= rq.max_new;
        const float* ch = mtp.chances();
        const int32_t d3[3] = {none ? -1 : dr.drafts[0], none || W < 3 ? -1 : dr.drafts[1],
                               none || W < 4 ? -1 : dr.drafts[2]};
        const float p3[3] = {none ? 0.0f : rq.dprob[0], none || W < 3 ? 0.0f : rq.dprob[1],
                             none || W < 4 ? 0.0f : rq.dprob[2]};
        const float c3[3] = {none ? 0.0f : ch[0], none || W < 3 ? 0.0f : ch[1], none || W < 4 ? 0.0f : ch[2]};
        ddump.put_round((int32_t) dr.p, T, a, d3, p3, c3, none ? 0 : dr.kept);
        return true;
    };
    while (rq.poison_at < 0 && dr.produced < rq.max_new) {
        if (in->stop.load()) {
            rq.finish = proto::kFinishCancel;
            break;
        }   // the client went away
        const DecodeRound::Step s = dr.step(err);
        if (s == DecodeRound::Step::Go) continue;
        if (s == DecodeRound::Step::Failed) {
            using Fail = DecodeRound::Fail;
            if (dr.fail == Fail::Adapt) report("an adaptive refill failed: " + drive.adapt_err);
            else if ((dr.fail == Fail::Run || dr.fail == Fail::Pool) && drive.d.failed && drive.d.fail)
                report(drive.d.fail);
            else report(err);
            return 1;
        }
        if (s == DecodeRound::Step::Nonfinite) {
            rq.poison_at = dr.nonfinite_at;
            rq.finish = proto::kFinishNonfinite;
        } else if (s == DecodeRound::Step::Eos) {
            rq.finish = proto::kFinishStop;
        }
        break;   // (or the context's end)
    }
    // max_new reached where the client stopped too: "cancel", as finish_of has it on the other paths (a
    // stop is looked at a window's start)
    if (std::strcmp(rq.finish, proto::kFinishLength) == 0 && in->stop.load()) rq.finish = proto::kFinishCancel;
    ver.set_logits_wanted(false);
    if (ddump.on()) {
        prefill.on_final = nullptr;
        ddump.close();
        if (ddump.overflow > 0)
            std::fprintf(stderr, "lamina serve: --dump-draft-data: %lld values past FP16's range so far\n",
                         (long long) ddump.overflow);
    }
    if (rq.poison_at >= 0) {
        std::fprintf(stderr,
                     "lamina serve: non-finite logits at position %lld: the request ends, and the next "
                     "one reads its prompt from the start\n",
                     (long long) rq.poison_at);
        pcache->poison(0);
    }
    return 0;
}

void ServeLoop::answer(Request& rq) {
    const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - rq.d0).count();
    const int64_t hits1 = drive.d.vram_entries(), look1 = drive.d.routed_entries(), pcie1 = drive.d.pcie_entries;
    const TierCounters t1 = tier_counters(), &t0 = req_tiers;
    std::string per_tier;
    for (int t = 0; t < std::max(n_tiers, 1); ++t) {   // the first tier's fields even without one
        const TierCounters::Gpu &a = t0.gpu[t], &b = t1.gpu[t];
        const std::string nm = kTierName[t];
        auto field = [&](const char* key, int64_t v) { per_tier += " " + nm + "_" + key + "=" + std::to_string(v); };
        field("entries", b.entries - a.entries);
        field("experts", b.experts - a.experts);
        field("layers", b.layers - a.layers);
        if (t == 0) per_tier += " second_cpu_layers=" + std::to_string(t1.cpu_layers - t0.cpu_layers);
        field("swaps", b.swaps - a.swaps);
        field("fills", b.fills - a.fills);
        field("dropped", b.dropped - a.dropped);
        field("empty_slots", tiers[(size_t) t].adapt.free_slots());
        field("prefetched", b.prefetched - a.prefetched);
        field("prefetch_used", b.prefetch_used - a.prefetch_used);
        if (drive.power[t].sleep_us > 0) {   // a card's sleep=: the rounds it slept through
            field("rounds", b.rounds - a.rounds);
            field("asleep_rounds", b.rounds_asleep - a.rounds_asleep);
            field("sleeps", b.sleeps - a.sleeps);
            // the measure its threshold is held against, the pool's us a layer without the tier: predicted
            // over the request's rounds awake, measured over its rounds asleep (no rounds: no field)
            const int64_t asleep = b.rounds_asleep - a.rounds_asleep, awake = b.rounds - a.rounds - asleep;
            if (awake > 0) field("awake_us", std::llround((b.us_awake - a.us_awake) / (double) awake));
            if (asleep > 0) field("asleep_us", std::llround((b.us_asleep - a.us_asleep) / (double) asleep));
        }
    }
    serve_print("TIERS main_swaps=%lld main_fills=%lld main_dropped=%lld%s deterministic_adapt=%d\n",
                (long long) (t1.main_swaps - t0.main_swaps), (long long) (t1.main_fills - t0.main_fills),
                (long long) (t1.main_dropped - t0.main_dropped), per_tier.c_str(), o.deterministic_adapt ? 1 : 0);
    pcache->shed();
    print_cache();
    // (the whole prompt is read: a stop is looked at in the decode)
    lamina::program::print_done({(long long) rq.dr.produced, (size_t) rq.n, rq.prompt_ms, decode_ms, rq.finish,
                                 (long long) rq.draft_accepted, (long long) rq.draft_offered, (size_t) rq.reuse,
                                 (long long) (hits1 - rq.hits0), (long long) (look1 - rq.look0),
                                 (long long) (rq.n - rq.reuse), (long long) (pcie1 - rq.pcie0)});
    clocks.release_after(o.clocks_hold);
    lamina::program::print_request_line((size_t) rq.n, (size_t) rq.reuse, rq.prompt_ms, (long long) rq.dr.produced,
                                        decode_ms, rq.finish, "");
    if (pcache->enabled()) pcache->log_summary();
    pcache->spare();   // (the next run's checkpoint buffers, pinned, after the answer)
    check_stack_limit(rv.main_gpu);
    for (const int d : rv.tier_gpus) check_stack_limit(d);
    if (replace) replan();
    profile_dirty = true;
}

}   // namespace lamina::program
