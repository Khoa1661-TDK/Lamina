// src/kernels/cpu/pool.cpp - the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include "lamina/platform/cpu_arch.hpp"
#include "swiglu.hpp"

#include <algorithm>
#include <chrono>
#if LAMINA_X86 && defined(_MSC_VER)
#include <intrin.h>
#elif LAMINA_X86
#include <x86intrin.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <exception>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>

#include <fstream>
#include <map>
#include <string>
#endif

namespace lamina::kernels::cpu {

namespace {

/// physical_cores' lists with each core's performance class (higher: faster; one class on a CPU of one kind)
struct CoreList {
    std::vector<std::vector<int>> cores;
    std::vector<int> classes;
};

#if !defined(_WIN32)
/// A sysfs list of logical processors ("0-7,16,18-19") as their numbers
std::vector<int> cpu_list(const std::string& text) {
    std::vector<int> out;
    for (size_t at = 0; at < text.size();) {
        const size_t comma = std::min(text.find(',', at), text.size());
        const std::string part = text.substr(at, comma - at);
        at = comma + 1;
        const size_t dash = part.find('-');
        const int a = std::atoi(part.c_str()), b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
        for (int i = a; i <= b && i - a < 4096; ++i) out.push_back(i);
    }
    return out;
}

std::string first_line(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    return f && std::getline(f, line) ? line : std::string();
}
#endif

CoreList cores_and_classes() {
    CoreList out;
    auto& cores = out.cores;
    auto& classes = out.classes;
#if defined(_WIN32)
    // Ask the OS rather than assuming a layout.  `hardware_concurrency()` returns LOGICAL processors, and on
    // every SMT machine half of them are siblings - pinning one worker to each of the first N would put two
    // workers on each physical core and halve the bandwidth the expert kernel is bound by.  A hybrid CPU's cores
    // differ in EfficiencyClass (a P-core's higher).  A process limited to some processors of one group (start
    // /affinity, a job object) keeps to them.
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    USHORT groups[8] = {};
    USHORT n_groups = 8;
    const bool one_group = GetProcessGroupAffinity(GetCurrentProcess(), &n_groups, groups) && n_groups == 1 &&
                           GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore,
                                                    (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        for (const char* p = buf.data(); p < buf.data() + len;) {
            const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
            if (e->Relationship == RelationProcessorCore) {
                const GROUP_AFFINITY& g = e->Processor.GroupMask[0];
                std::vector<int> core;
                for (int bit = 0; bit < 64; ++bit)
                    if ((g.Mask & (1ull << bit)) &&
                        (!one_group || (g.Group == groups[0] && (proc_mask & ((DWORD_PTR) 1 << bit)))))
                        core.push_back((int) (g.Group * 64 + bit));
                if (!core.empty()) {
                    cores.push_back(core);
                    classes.push_back((int) e->Processor.EfficiencyClass);
                }
            }
            p += e->Size;
        }
    }
#else
    // The same grouping as Windows', from sysfs: the logical processors this process may run on, grouped by their
    // core's sibling list ("0,8" or "0-1"), in the order of each core's first processor.  Treating every logical
    // processor as a core put two workers on each core and the spinning host thread beside a worker: on a Ryzen 7
    // 5700X (8 cores, 16 threads, UD-Q4_K_XL on an RTX 3090) 15 workers decoded 51.3 tok/s, 7 on 7 cores 58.4.
    // Without sysfs (a container hiding it) each processor stays a core of its own, as before.  The classes: a
    // processor's cpu_capacity (Arm's big and little cores; some x86 hybrids), else Intel's hybrid lists (the E-cores
    // in /sys/devices/cpu_atom/cpus); within one, the firmware's ranking of the cores (ACPI CPPC's highest_perf:
    // AMD's preferred cores, Intel's favored ones, a Ryzen AI 300's Zen 5 cores over its Zen 5c ones), whose best
    // boost highest.  All alike, every core had one class and the host went to the last: on a Ryzen 7 9700X the
    // least of its cores (highest_perf 166 against 196 for cores 0 and 2).  LAMINA_CORE_RANK=0: no ranking.
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> atom;
    for (const int i : cpu_list(first_line("/sys/devices/cpu_atom/cpus"))) atom.push_back(i);
    static const bool ranked = [] {
        const char* v = std::getenv("LAMINA_CORE_RANK");
        return v == nullptr || std::atoi(v) != 0;
    }();
    auto class_of = [&](int i) {
        const std::string cpu = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        int kind = std::find(atom.begin(), atom.end(), i) != atom.end() ? 0 : 1;
        if (const std::string cap = first_line(cpu + "/cpu_capacity"); !cap.empty()) kind = std::atoi(cap.c_str());
        const int rank =
            ranked ? std::clamp(std::atoi(first_line(cpu + "/acpi_cppc/highest_perf").c_str()), 0, 65535) : 0;
        return kind * 65536 + rank;   // (cpu_capacity is at most 1024)
    };
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        std::map<std::string, size_t> core_at;
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &set)) continue;
            const std::string siblings =
                first_line("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/thread_siblings_list");
            const auto it = siblings.empty() ? core_at.end() : core_at.find(siblings);
            if (it == core_at.end()) {
                if (!siblings.empty()) core_at.emplace(siblings, cores.size());
                cores.push_back({i});
                classes.push_back(class_of(i));
            } else {
                cores[it->second].push_back(i);
            }
        }
    }
#endif
    if (cores.empty())
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) cores.push_back({(int) i});
    classes.resize(cores.size(), 0);
    return out;
}

}   // namespace

std::vector<std::vector<int>> physical_cores() { return cores_and_classes().cores; }

Placement place_threads(const std::vector<std::vector<int>>& cores, const std::vector<int>& classes, bool spare_first) {
    Placement p;
    if (cores.empty()) return p;
    // the host: the last core of the fastest class (the last core, where all are alike)
    auto cls = [&](size_t c) { return c < classes.size() ? classes[c] : 0; };
    size_t host = 0;
    for (size_t c = 1; c < cores.size(); ++c)
        if (cls(c) >= cls(host)) host = c;
    p.host = cores[host].front();
    for (size_t c = spare_first && cores.size() > 4 ? 1 : 0; c < cores.size(); ++c)
        if (c != host) p.workers.push_back(cores[c].front());
    return p;
}

namespace {

#if defined(_WIN32)
// Each logical processor's time in interrupts and DPCs so far (100 ns units), from NtQuerySystemInformation's
// processor performance information (winternl.h names its DpcTime and InterruptTime Reserved1); the kernel adds to
// them at each clock tick, so over a second they resolve ~1.6%.  Indexed as the cores' processors are, a group's
// number times 64 plus its processor's: past 64 logical processors (several groups) each group is asked on its own
// (NtQuerySystemInformationEx with the group), where the plain query answers for the calling thread's group alone.
std::vector<uint64_t> interrupt_times() {
    struct Info {
        LARGE_INTEGER idle, kernel, user, dpc, interrupt;
        ULONG interrupts;
    };
    using Query = LONG(WINAPI*)(int, void*, ULONG, ULONG*);
    using QueryEx = LONG(WINAPI*)(int, void*, ULONG, void*, ULONG, ULONG*);
    static const HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    static const Query query =
        reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(ntdll, "NtQuerySystemInformation")));
    static const QueryEx query_ex =
        reinterpret_cast<QueryEx>(reinterpret_cast<void*>(GetProcAddress(ntdll, "NtQuerySystemInformationEx")));
    const WORD groups = GetActiveProcessorGroupCount();
    std::vector<uint64_t> t;
    for (WORD g = 0; g < groups; ++g) {
        std::vector<Info> v(GetActiveProcessorCount(g));
        ULONG len = 0;
        USHORT group = g;
        const ULONG bytes = (ULONG) (v.size() * sizeof(Info));
        const LONG r = groups == 1           ? (query != nullptr ? query(8, v.data(), bytes, &len) : -1)
                       : query_ex != nullptr ? query_ex(8, &group, sizeof group, v.data(), bytes, &len)
                                             : -1;
        if (r != 0) return {};
        t.resize((size_t) g * 64, 0);   // (a group of fewer than 64: the numbers past it unused)
        for (const Info& i : v) t.push_back((uint64_t) (i.dpc.QuadPart + i.interrupt.QuadPart));
    }
    return t;
}

constexpr double kBusy = 0.05;   // a processor over this share of a second in interrupts and DPCs takes them
#endif
constexpr double kQuiet = 0.02;   // one below it may take a thread

}   // namespace

CorePlacement::CorePlacement(bool spare_first) {
    const CoreList list = cores_and_classes();
    cores_ = list.cores;
    for (size_t c = 0; c < cores_.size(); ++c)
        for (int p : cores_[c]) {
            if (p >= (int) core_of_.size()) core_of_.resize((size_t) p + 1, -1);
            core_of_[(size_t) p] = (int) c;
        }
#if defined(_WIN32)
    Placement p = place_threads(cores_, list.classes, spare_first);   // (Windows sends interrupts there first)
#else
    (void) spare_first;   // no such first processor, nor tick's moves: every core takes a thread
    Placement p = place_threads(cores_, list.classes, false);
#endif
    host_ = p.host;
    workers_ = std::move(p.workers);
}

// A quiet processor for a thread on `from`: the first of the quietest free core whose processors are all quiet, else
// the other processor of `from`'s own core, or -1.  The host and the first `n_workers` workers take their cores.
int CorePlacement::quiet_processor(int from, const std::vector<double>& load, int n_workers) const {
    auto quiet = [&](int p) { return p < (int) load.size() && load[(size_t) p] < kQuiet && hot_[(size_t) p] == 0; };
    std::vector<char> taken(cores_.size(), 0);
    for (int i = 0; i < n_workers; ++i) taken[(size_t) core_of_[(size_t) workers_[(size_t) i]]] = 1;
    taken[(size_t) core_of_[(size_t) host_]] = 1;
    int best = -1;
    double best_load = 0;
    for (size_t c = 0; c < cores_.size(); ++c) {
        if (taken[c]) continue;
        bool ok = true;
        double sum = 0;
        for (int p : cores_[c]) {
            ok = ok && quiet(p);
            sum += p < (int) load.size() ? load[(size_t) p] : 0.0;
        }
        if (ok && (best < 0 || sum < best_load)) {
            best = cores_[c].front();
            best_load = sum;
        }
    }
    if (best >= 0) return best;
    for (int p : cores_[(size_t) core_of_[(size_t) from]])
        if (p != from && quiet(p)) return p;
    return -1;
}

std::string CorePlacement::tick(ExpertPool& pool) {
#if defined(_WIN32)
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - at_).count();
    // once a second after the first sample, a failed query too (it answers nothing: busy_ stays empty)
    if (at_ != std::chrono::steady_clock::time_point{} && s < 1.0) return {};
    std::vector<uint64_t> cur = interrupt_times();
    // a first sample, or the engine idle since the last one (between requests): a new start, nothing to judge
    const bool fresh = busy_.empty() || s > 3.0 || cur.size() != busy_.size();
    std::vector<double> load(cur.size(), 0.0);
    if (!fresh)
        for (size_t p = 0; p < cur.size(); ++p) load[p] = (double) (cur[p] - busy_[p]) / 1e7 / s;
    busy_ = std::move(cur);
    at_ = now;
    hot_.resize(busy_.size(), 0);
    for (size_t p = 0; p < hot_.size(); ++p) hot_[p] = !fresh && load[p] > kBusy ? hot_[p] + 1 : 0;
    std::string moved;
    const int n_workers = std::min((int) workers_.size(), pool.workers());   // (fewer with --pool-workers)
    for (int t = -1; t < n_workers; ++t) {                                   // the host, then the workers
        int& at = t < 0 ? host_ : workers_[(size_t) t];
        // (-1: no processor known for the host, which HostPin leaves unpinned)
        if (at < 0 || at >= (int) hot_.size() || hot_[(size_t) at] < 2) continue;
        const int to = quiet_processor(at, load, n_workers);
        if (to < 0) continue;
        if (t < 0) pin_current_thread(to);
        else pool.pin_worker(t, to);
        char line[160];
        std::snprintf(line, sizeof line,
                      "%slogical processor %d spent %.0f%% of the last second in interrupts and DPCs: "
                      "the %s moved to %d",
                      moved.empty() ? "" : "; ", at, 100.0 * load[(size_t) at], t < 0 ? "host thread" : "pool worker",
                      to);
        moved += line;
        hot_[(size_t) at] = 0;
        at = to;
        ++moves;
    }
    return moved;
#else
    (void) pool;
    return {};
#endif
}

namespace {

// `state_`: the epoch in the high half, then the closed bit, then the parked workers
constexpr uint64_t kClosed = 1ull << 31;
constexpr uint64_t kParked = kClosed - 1;
constexpr uint64_t kEpoch = 1ull << 32;

#if defined(_WIN32)
/// a processor as physical_cores numbers it (Group * 64 + bit): its group and bit; with more than 64 logical
/// processors SetThreadAffinityMask would set that bit in the thread's own group, another processor
GROUP_AFFINITY group_affinity(int core) {
    GROUP_AFFINITY g{};
    g.Group = (WORD) (core / 64);
    g.Mask = (KAFFINITY) 1 << (core % 64);
    return g;
}
#endif

// MONITORX arms a monitor on `word`'s cache line; MWAITX then waits, in C1, until a store to that line, an interrupt
// or `ticks` of the TSC (ECX bit 1: EBX is a timer).  Only where cpu_mwaitx_ok(), which arm64 never is.  MSVC takes
// the intrinsics; GCC and clang, clang-cl too (_MSC_VER, but its intrinsics want a non-const pointer and a function of
// their target), the instructions' bytes.
#if LAMINA_X86
#if defined(_MSC_VER) && !defined(__clang__)
#define LAMINA_WAIT_INTRINSICS 1
#else
#define LAMINA_WAIT_INTRINSICS 0
#endif
inline uint64_t tsc() { return __rdtsc(); }
inline void monitorx(const void* word) {
#if LAMINA_WAIT_INTRINSICS
    _mm_monitorx(word, 0, 0);
#else
    __asm__ volatile(".byte 0x0f, 0x01, 0xfa" : : "a"(word), "c"(0u), "d"(0u));
#endif
}
inline void mwaitx(uint32_t ticks) {
#if LAMINA_WAIT_INTRINSICS
    _mm_mwaitx(2, 0, ticks);
#else
    __asm__ volatile(".byte 0x0f, 0x01, 0xfb" : : "a"(0u), "b"(ticks), "c"(2u));
#endif
}
// UMONITOR / UMWAIT, Intel's: the same arming, then a wait in C0.1 (the lighter state, the quicker wake: control bit
// 0) until a store to the line, an interrupt, the TSC reaching `deadline` or the OS's limit (IA32_UMWAIT_CONTROL).
// Only where cpu_waitpkg_ok().
inline void umonitor(const void* word) {
#if LAMINA_WAIT_INTRINSICS
    _umonitor(const_cast<void*>(word));
#else
    __asm__ volatile(".byte 0xf3, 0x0f, 0xae, 0xf0" : : "a"(word));   // umonitor %rax
#endif
}
inline void umwait(uint64_t deadline) {
#if LAMINA_WAIT_INTRINSICS
    (void) _umwait(1, deadline);
#else
    __asm__ volatile(".byte 0xf2, 0x0f, 0xae, 0xf1"   // umwait %ecx, the deadline in edx:eax
                     :
                     : "c"(1u), "a"((uint32_t) deadline), "d"((uint32_t) (deadline >> 32))
                     : "cc");
#endif
}
#else
inline uint64_t tsc() { return 0; }
inline void monitorx(const void*) {}
inline void mwaitx(uint32_t) {}
inline void umonitor(const void*) {}
inline void umwait(uint64_t) {}
#endif
using platform::cpu_relax;

void pin_this_thread(int core) {
    if (core < 0) return;
#if defined(_WIN32)
    const GROUP_AFFINITY g = group_affinity(core);
    SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

// every job a group its parts' arrays hold, checked on the host before a worker reads one
void check_jobs(const ExpertJobMulti* jobs, int n) {
    for (int e = 0; e < n; ++e) check_group(jobs[e].nt, "a pool job");
}

}   // namespace

ThreadAffinity pin_current_thread(int core) {
    ThreadAffinity prev;
    if (core < 0) return prev;
#if defined(_WIN32)
    const GROUP_AFFINITY g = group_affinity(core);
    GROUP_AFFINITY old{};
    if (!SetThreadGroupAffinity(GetCurrentThread(), &g, &old)) return prev;
    prev.group = old.Group;
    prev.mask = {(uint64_t) old.Mask};
#else
    cpu_set_t old;
    CPU_ZERO(&old);
    if (pthread_getaffinity_np(pthread_self(), sizeof old, &old) != 0) return prev;
    prev.mask.assign(CPU_SETSIZE / 64, 0);
    for (int i = 0; i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &old)) prev.mask[(size_t) i / 64] |= 1ull << (i % 64);
    pin_this_thread(core);
#endif
    prev.valid = true;
    return prev;
}

void restore_thread_affinity(const ThreadAffinity& previous) {
    if (!previous.valid || previous.mask.empty()) return;
#if defined(_WIN32)
    GROUP_AFFINITY g{};
    g.Group = previous.group;
    g.Mask = (KAFFINITY) previous.mask[0];
    SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (size_t w = 0; w < previous.mask.size(); ++w)
        for (int b = 0; b < 64; ++b)
            if ((previous.mask[w] >> b) & 1) CPU_SET((int) (w * 64 + (size_t) b), &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

ExpertPool::ExpertPool(int n_workers, std::vector<int> cores)
    : wait_(cpu_mwaitx_ok()    ? ParkWait::Mwaitx
            : cpu_waitpkg_ok() ? ParkWait::Umwait
                               : ParkWait::Spin) {
    if (cores.empty()) cores = CorePlacement(false).workers();
    n_ = n_workers > 0 ? n_workers : (int) cores.size();
    if (n_ < 1) n_ = 1;
    state_.store(kClosed | (uint64_t) n_, std::memory_order_relaxed);   // epoch 0, closed, everyone parked
    split_multi_.resize((size_t) kMaxSplitMulti);
    fstate_.reset(new FusedState[(size_t) kMaxSplitMulti]);
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        const int core = i < (int) cores.size() ? cores[(size_t) i] : -1;
        threads_.emplace_back([this, core] {
            pin_this_thread(core);
            worker();
        });
    }
}

void ExpertPool::pin_worker(int i, int core) {
    if (i < 0 || i >= (int) threads_.size() || core < 0) return;
#if defined(_WIN32)
    const GROUP_AFFINITY g = group_affinity(core);
    SetThreadGroupAffinity((HANDLE) threads_[(size_t) i].native_handle(), &g, nullptr);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(threads_[(size_t) i].native_handle(), sizeof set, &set);
#endif
}

ExpertPool::~ExpertPool() {
    stop_.store(true, std::memory_order_seq_cst);
    // a new value, so a sleeping worker's wait returns and it sees the stop flag
    state_.fetch_add(kEpoch, std::memory_order_seq_cst);
    state_.notify_all();
    for (auto& t : threads_) t.join();
}

void ExpertPool::worker() {
    uint32_t seen = 0;   // the last epoch this worker joined
    for (;;) {
        // Park: wait for an open phase this worker has not joined.  `cpu_relax` (PAUSE) rather than a bare spin
        // because it yields the pipeline to the sibling hyperthread; past `kParkSpinTicks`, MWAITX where the CPU has
        // it (pool.hpp).  The loop writes nothing shared (see the note on the atomics in pool.hpp) until it joins, or
        // goes to sleep after `kIdleSpin` without work.
        uint64_t s = state_.load(std::memory_order_acquire);
        auto idle_from = std::chrono::steady_clock::now();
        const uint64_t parked_at = wait_ != ParkWait::Spin ? tsc() : 0;
        for (uint32_t spins = 1;; ++spins) {
            if (stop_.load(std::memory_order_relaxed)) return;
            if (!(s & kClosed) && (uint32_t) (s >> 32) != seen) {
                // join; fails when the host has closed this phase or other workers joined since `s` was read
                if (state_.compare_exchange_weak(s, s - 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
                continue;
            }
            bool waited = false;
            if (wait_ != ParkWait::Spin && tsc() - parked_at > kParkSpinTicks) {
                // a store between the read of `s` and the monitor's arming would be waited out: read again
                if (wait_ == ParkWait::Mwaitx) {
                    monitorx(&state_);
                    if (state_.load(std::memory_order_acquire) == s) mwaitx(kWaitTicks);
                } else {
                    umonitor(&state_);
                    if (state_.load(std::memory_order_acquire) == s) umwait(tsc() + kWaitTicks);
                }
                waited = true;
            } else {
                cpu_relax();
            }
            // a wait returns at a store or at its timer, far apart when idle: the clock is read after each
            if ((waited || spins % 1024 == 0) && std::chrono::steady_clock::now() - idle_from > kIdleSpin) {
                // seq_cst, against open_phase's store then load: the host sees this sleeper or this worker's
                // wait sees the new epoch
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                sleeps_.fetch_add(1, std::memory_order_relaxed);
                state_.wait(s, std::memory_order_seq_cst);
                sleepers_.fetch_sub(1, std::memory_order_seq_cst);
                idle_from = std::chrono::steady_clock::now();
            }
            s = state_.load(std::memory_order_acquire);
        }
        seen = (uint32_t) (s >> 32);

        // Drain: one claim per iteration, so a slow worker takes fewer tasks and a fast one takes more.
        // A phase's tasks are row ranges of about the same size, so there is nothing to schedule.
        drain();
        state_.fetch_add(1, std::memory_order_release);   // parked again
    }
}

void ExpertPool::open_phase() {
    // The previous phase is closed, so no worker is inside a drain and none can join until this store.
    const uint64_t s = state_.load(std::memory_order_relaxed);
    state_.store(((s >> 32) + 1) << 32 | (uint64_t) n_, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) state_.notify_all();
}

void ExpertPool::close_phase() {
    // Every job is done; wait for the workers that joined to park again, and shut the phase in the same step,
    // so a worker that notices it late cannot join it.
    const uint64_t open = (state_.load(std::memory_order_relaxed) & ~kParked) | (uint64_t) n_;
    for (uint64_t s = open;
         !state_.compare_exchange_weak(s, open | kClosed, std::memory_order_acq_rel, std::memory_order_relaxed);
         s = open)
        cpu_relax();
}

void ExpertPool::drain() noexcept {
    for (;;) {
        const uint32_t i = head_.fetch_add(1, std::memory_order_relaxed);
        if (i >= (uint32_t) njobs_) break;
        if (mode_ == 7) {
            // the fused native layer (run_fused_native): every expert's gate/up parts, then every expert's down
            // parts, claimed in that order; a down part waits (spins) for its expert's h, which the thread that
            // finishes the expert's last gate/up part quantizes.  Every gate/up part is claimed before any down
            // part, so a waiting down part only waits for work already running.
            const int na = fn_ * fa_;
            if ((int) i < na) {
                const int e = (int) i / fa_, part = (int) i % fa_, ff = (int) nfmt_->n_ff;
                native_gu_part(e, ff * part / fa_, ff * (part + 1) / fa_);
                if (fstate_[(size_t) e].gu_done.fetch_add(1, std::memory_order_acq_rel) + 1 == fa_) {
                    native_quant_part(e);
                    fstate_[(size_t) e].ready.store(1, std::memory_order_release);
                }
            } else {
                const int j = (int) i - na, e = j / fb_, part = j % fb_, he = (int) nfmt_->n_embd;
                while (fstate_[(size_t) e].ready.load(std::memory_order_acquire) == 0) cpu_relax();
                native_down_part(e, he * part / fb_, he * (part + 1) / fb_);
            }
        } else {
            // native layers, 5 = gate/up rows, 6 = down rows (the layer's own n_ff / n_embd: Flash-Next's
            // FF / H, or Qwen3.6's smaller expert)
            const int per = mode_ == 5 ? (int) nfmt_->n_ff : (int) nfmt_->n_embd;
            const int64_t g0 = mrows_ * (int64_t) i / mtasks_, g1 = mrows_ * (int64_t) (i + 1) / mtasks_;
            for (int64_t r = g0; r < g1;) {
                const int e = (int) (r / per), r0 = (int) (r % per);
                const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                if (mode_ == 5) native_gu_part(e, r0, r1);
                else native_down_part(e, r0, r1);
                r += r1 - r0;
            }
        }
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::run_phase(int mode, int n_tasks, void (*first)(void*), void* ctx) {
    mode_ = mode;
    njobs_ = n_tasks;
    head_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    // The host claims through the same `head_` as the workers (pool.hpp: the constructor), so a thread that arrives
    // late simply claims nothing; `done_` stays the completion signal, a release from whichever thread ran a task,
    // since the outputs are read after the phase.
    open_phase();
    std::exception_ptr failed;   // (the workers run on: the phase ends before the error reaches the caller)
    if (first != nullptr) {
        try {
            first(ctx);
        } catch (...) {
            failed = std::current_exception();
        }
    }
    drain();
    while (done_.load(std::memory_order_acquire) != (uint32_t) n_tasks) cpu_relax();
    // Closed, not only done: see pool.hpp's phase protocol.
    close_phase();
    if (failed) std::rethrow_exception(failed);
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, void (*first)(void*),
                                        void* ctx) {
    if (n <= 0) {
        if (first != nullptr) first(ctx);
        return;
    }
    check_jobs(jobs, n);
    const auto t0 = std::chrono::steady_clock::now();
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = std::min(kMaxSplitMulti, n - b0);
        mjobs_ = jobs + b0;
        nfmt_ = &f;
        mtasks_ = kPartsPerThread * threads();
        mrows_ = (int64_t) nb * f.n_ff;
        const auto a = std::chrono::steady_clock::now();
        run_phase(5, mtasks_, b0 == 0 ? first : nullptr, ctx);
        const auto b = std::chrono::steady_clock::now();
        for (int e = 0; e < nb; ++e) native_quant_part(e);
        const auto c = std::chrono::steady_clock::now();
        mrows_ = (int64_t) nb * f.n_embd;
        run_phase(6, mtasks_);
        const auto d = std::chrono::steady_clock::now();
        ms_multi_gu += std::chrono::duration<double, std::milli>(b - a).count();
        ms_multi_q += std::chrono::duration<double, std::milli>(c - b).count();
        ms_multi_down += std::chrono::duration<double, std::milli>(d - c).count();
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ExpertPool::native_gu_part(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    if (q2_native_kernels(nfmt_->gu_type, nfmt_->n_embd) && nfmt_->act == ExpertAct::swiglu &&
        mjobs_[e].act[0] != nullptr) {
        // a native Q2_0 pack whose jobs carry the Q2_0 kernels' activations (expert_source's): gate and up rows on
        // the Q2_0 kernels, the gate rows into the expert's intermediate and the up rows beside them, as wide as
        // native_fmt lets a layer be, then SwiGLU.  Jobs with the native activations alone (MissJobs': the qwen35
        // path, Hy4-flash) take ggml-cpu's dot below.
        thread_local float ubuf[MAXT][kNativeFF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) {
            gp[t] = sb.ff[t];
            up[t] = ubuf[t];
        }
        const int nbk = (int) (nfmt_->n_embd / QK);
        q2_rows_any(mjobs_[e].blob, nfmt_->gu_row, nbk, mjobs_[e].act, mjobs_[e].nt, gp, r0, r1);
        q2_rows_any(mjobs_[e].blob + nfmt_->up_off, nfmt_->gu_row, nbk, mjobs_[e].act, mjobs_[e].nt, up, r0, r1);
        for (int t = 0; t < mjobs_[e].nt; ++t)
            for (int r = r0; r < r1; ++r) sb.ff[t][r] = swiglu(sb.ff[t][r], ubuf[t][r]);
    } else {
        float* ff[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) ff[t] = sb.ff[t];
        native_gu_rows(*nfmt_, mjobs_[e].blob, mjobs_[e].nact, mjobs_[e].nt, ff, r0, r1);
    }
}

void ExpertPool::native_quant_part(int e) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const bool q2 = q2_native_kernels(nfmt_->d_type, nfmt_->n_ff);
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (q2) act_quant_any(sb.ff[t], (int) nfmt_->n_ff, sb.a2[t]);
        else native_quant_h(*nfmt_, sb.ff[t], sb.hq[t]);
}

void ExpertPool::native_down_part(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    if (q2_native_kernels(nfmt_->d_type, nfmt_->n_ff)) {
        // Q2_0 down (most IQ layers): Lamina's Q2_0 rows (q2_rows_any), ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(mjobs_[e].blob + nfmt_->down_off, nfmt_->d_row, (int) (nfmt_->n_ff / QK), a2, mjobs_[e].nt,
                    mjobs_[e].out, r0, r1);
    } else {
        const void* hq[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) hq[t] = sb.hq[t];
        native_down_rows(*nfmt_, mjobs_[e].blob, hq, mjobs_[e].nt, mjobs_[e].out, r0, r1);
    }
}

void ExpertPool::run_fused_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, void (*first)(void*), void* ctx) {
    if (n <= 0 || n > kMaxSplitMulti) {
        run_split_multi_native(f, jobs, n, first, ctx);
        return;
    }
    check_jobs(jobs, n);
    const auto t0 = std::chrono::steady_clock::now();
    mjobs_ = jobs;
    nfmt_ = &f;
    fn_ = n;
    // kPartsPerThread over the layer's experts in each half, as the two-phase path cuts them
    fa_ = std::max(1, (kPartsPerThread * threads() + n - 1) / n);
    fb_ = fa_;
    for (int e = 0; e < n; ++e) {   // every worker is parked (the previous phase closed): published by open_phase
        fstate_[(size_t) e].gu_done.store(0, std::memory_order_relaxed);
        fstate_[(size_t) e].ready.store(0, std::memory_order_relaxed);
    }
    run_phase(7, n * fa_ + n * fb_, first, ctx);
    ms_multi_fused += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ExpertPool::run_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, void (*first)(void*), void* ctx) {
    static const bool fused = [] {
        const char* v = std::getenv("LAMINA_POOL_FUSED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (fused) run_fused_native(f, jobs, n, first, ctx);
    else run_split_multi_native(f, jobs, n, first, ctx);
}

}   // namespace lamina::kernels::cpu
