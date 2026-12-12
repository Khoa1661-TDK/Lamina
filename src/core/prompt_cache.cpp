// src/core/prompt_cache.cpp - the --serve prompt cache (see include/lamina/core/prompt_cache.hpp).
#include "lamina/core/prompt_cache.hpp"

#include "lamina/kernels/qsa.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/spill.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>

namespace lamina::core {

namespace {
using lamina::platform::spill_align_up;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
double mib(uint64_t b) { return (double) b / kMiB; }
}   // namespace

// ---- the disk tier (lamina/core/disk_tier.hpp): the files' folder, budget and stage are the tier's; the cache says
// which conversations go there and when, and the engine copies a range of cells at a time (kv_range).

void SequenceCache::kv_settle() { (void) cudaDeviceSynchronize(); }

bool SequenceCache::open_disk(const std::string& root, uint64_t budget, std::string& msg) {
    if (!enabled()) {
        msg = "the prompt cache is off";
        return false;
    }
    if (!disk_ready()) {
        msg = "this engine keeps no K/V in files";
        return false;
    }
    auto d = std::make_unique<DiskTier>();
    if (!d->open(root, budget, ckpt_alloc_, msg)) return false;
    disk_ = std::move(d);
    return true;
}

void SequenceCache::open(const CacheOptions& o, const std::string& per_conversation, const std::string& per_park) {
    uint64_t ram_now = 0;   // (the experts the paths pin cannot be swapped: the park is what gives way)
    const bool ram_known = reserve_ram(o.ram_reserve_mib, &ram_now);
    if (enabled())
        std::fprintf(stderr,
                     "lamina serve: prompt cache on: up to %d checkpoints of %.1f MiB per conversation%s, %lld MiB for "
                     "the conversations requests replace%s%s%s\n",
                     o.chain, mib(ckpt_bytes()), per_conversation.c_str(), (long long) o.park_mib, per_park.c_str(),
                     o.park_slots > 0 ? (", at most " + std::to_string(o.park_slots) + " of them").c_str() : "",
                     ram_known ? (", above a RAM reserve of " + std::to_string(o.ram_reserve_mib) + " MiB (" +
                                  std::to_string(ram_now >> 20) + " MiB available now)")
                                     .c_str()
                               : "");
    open_disk(o.spill_dir, o.spill_mib);   // the disk tier below the park
}

void SequenceCache::open_disk(const std::string& dir, int64_t mib) {
    if (!enabled() || dir.empty() || mib == 0) return;
    std::string m;
    if (open_disk(dir, mib > 0 ? (uint64_t) mib << 20 : 0, m))
        std::fprintf(stderr, "lamina serve: prompt cache: the conversations the RAM does not hold go to %s\n",
                     m.c_str());
    else std::fprintf(stderr, "lamina serve: prompt cache: no disk tier: %s\n", m.c_str());
}

std::unique_ptr<DiskFile, FileFree> SequenceCache::new_file() {
    return std::unique_ptr<DiskFile, FileFree>(
        disk_->make().release(),
        FileFree{[](void* who, DiskFile* f) { static_cast<SequenceCache*>(who)->drop_file(f); }, this});
}

void SequenceCache::drop_file(DiskFile* f) {
    disk_->remove(*f);
    delete f;
}

bool SequenceCache::disk_room(uint64_t bytes, const Seq* keep, uint64_t outside, uint64_t before) {
    uint64_t phys = disk_->room(), kept = live_files() + outside;
    auto short_of = [&] {
        return parked_.disk_bytes() + ahead_files() + kept + bytes > disk_->budget() || bytes > phys;
    };
    // The files written ahead give way first (their conversations stay in RAM), then the cells of the files the
    // sessions keep (losing them costs a whole write at the next park, a parked file its conversation read anew), but
    // `keep`'s, which a park appends to; their checkpoints stay.
    const uint64_t freed = drop_ahead([&](uint64_t f) {
        return parked_.disk_bytes() + ahead_files() + kept + bytes > disk_->budget() ||
               (phys != UINT64_MAX && bytes > phys + f);
    });
    if (phys != UINT64_MAX) phys += freed;
    for (Seq& c : lives_) {
        if (!short_of()) break;
        if (!c.file || &c == keep) continue;
        const uint64_t b = c.file->kv_size;
        drop_cells_of(c);
        kept -= b;
        if (phys != UINT64_MAX) phys += b;
    }
    kept += ahead_files();   // (none left where it is still short)
    const uint64_t room = phys == UINT64_MAX ? UINT64_MAX : parked_.disk_bytes() + phys;
    const uint64_t limit = std::min(disk_->budget() > kept ? disk_->budget() - kept : 0, room);
    std::vector<Seq> gone;
    if (!parked_.make_disk_room(bytes, limit, gone, before)) return false;
    for (Seq& s : gone) {
        std::fprintf(stderr, "lamina serve: prompt cache: a parked conversation of %zu cells evicted from the disk\n",
                     s.tokens.size());
        release(s, -1);
    }
    return true;
}

void SequenceCache::fit_lives() {
    // the files the sessions keep within what the budget leaves beside the parked ones (a conversation taken back
    // brings its file; the one parked meanwhile wrote beside it): the files written ahead go first, then the
    // sessions' cells, then their checkpoints
    const auto over = [&] { return parked_.disk_bytes() + ahead_files() + live_files() > disk_->budget(); };
    drop_ahead([&](uint64_t) { return over(); });
    for (Seq& c : lives_)
        if (c.file && over()) drop_cells_of(c);
    for (Seq& c : lives_)
        if (c.file && over()) drop_file_of(c);
}

uint64_t SequenceCache::ahead_files() const {
    uint64_t n = 0;
    for (const Seq& s : parked_.entries()) n += s.kv && s.file ? disk_->bytes(*s.file) : 0;
    return n;
}

uint64_t SequenceCache::drop_ahead(const std::function<bool(uint64_t freed)>& over) {
    uint64_t freed = 0;
    auto& e = parked_.entries();
    // (the park's order: the least recently used first)
    for (auto it = e.rbegin(); it != e.rend() && over(freed); ++it)
        if (it->kv && it->file) {
            freed += disk_->bytes(*it->file);
            it->file.reset();
        }
    return freed;
}

bool SequenceCache::lacks(const Seq& s) const {
    if (!s.file || s.file->cells < s.kv_cells) return true;
    return std::any_of(s.ckpts.begin(), s.ckpts.end(), [&](const Ckpt& c) { return s.file->slot(c.pos) == nullptr; });
}

int64_t SequenceCache::file_from(const DiskFile* f, int64_t cells) const {
    const int64_t have = f != nullptr ? f->cells : 0, unit = kv_unit();
    return have >= cells ? cells : have / unit * unit;
}

uint64_t SequenceCache::ahead_need(const Seq& s, int64_t from) const {
    return file_growth(s.file.get(), s.ckpts, from, s.kv_cells);
}

uint64_t SequenceCache::file_growth(const DiskFile* had, const std::vector<Ckpt>& ckpts, int64_t from, int64_t cells,
                                    uint64_t* block) const {
    const DiskFile none;
    const DiskFile& f = had != nullptr ? *had : none;
    size_t fresh = 0;
    for (const Ckpt& c : ckpts) fresh += f.slot(c.pos) == nullptr;
    const uint64_t bytes = disk_->size_of(from, cells, kv_unit(), range_bytes());   // (its blocks, whole pages each)
    if (block != nullptr) *block = bytes;
    return disk_->growth(f, from, bytes, fresh);
}

Seq* SequenceCache::ahead_next() {
    // the RAM the next park takes: the conversation's of the session a new conversation takes, every park being that
    // session's (choose_start), with no session decoding between requests; one with a file from the disk tier parks
    // there
    const int at = new_session(lives_, 0);
    const Seq* const c = at < 0 ? nullptr : &lives_[(size_t) at];
    const uint64_t incoming =
        c != nullptr && (!c->file || c->ahead) && parked_.wants((int64_t) c->tokens.size()) ? park_bytes(*c, 0) : 0;
    std::vector<size_t> v;
    if (incoming == 0 || !parked_.victims(incoming, ram_spare ? ram_spare() : ConversationCache::kNoRamLimit, v))
        return nullptr;   // (one the RAM does not take goes to the disk tier, and evicts nothing from RAM)
    // (a copy an engine holds in part on its device is left to its eviction: completed for its file now, it would
    // come back through RAM where it stays parked until it is taken back, as one in turns does)
    for (size_t i : v) {
        Seq& s = parked_.entries()[i];
        if (s.kv && lacks(s) && parked_.in_ram(s)) return &s;
    }
    return nullptr;
}

bool SequenceCache::ahead_fits(uint64_t need) const {
    return parked_.disk_bytes() + ahead_files() + live_files() + need <= disk_->budget() && need <= disk_->room();
}

bool SequenceCache::parks_on_disk(const Seq& c) const {
    std::vector<size_t> v;
    return (c.file && !c.ahead) || !parked_.wants((int64_t) c.tokens.size()) ||
           !parked_.victims(park_bytes(c, 0), ram_spare ? ram_spare() : ConversationCache::kNoRamLimit, v);
}

bool SequenceCache::live_ahead(int at) {
    Seq& c = lives_[(size_t) at];
    const int64_t L = (int64_t) c.tokens.size(), from = file_from(c.file.get(), L);
    if (L < parked_.min_tokens() || from >= L || !ahead_fits(file_growth(c.file.get(), {}, from, L)) ||
        (ensure_kv && !ensure_kv(L)))
        return false;
    if (!c.file) {
        if (!(c.file = new_file())) return false;
        c.ahead = true;   // (it parks in RAM where that takes it then, its file along)
    }
    session_select(at);
    kv_settle();
    const bool ok = disk_put_kv(*c.file, from, from + disk_->block_cells(from, L, kv_unit(), range_bytes()));
    session_select(cur_);
    if (!ok) std::fprintf(stderr, "lamina serve: prompt cache: a conversation's cells not written ahead\n");
    return ok;
}

bool SequenceCache::write_ahead() {
    if (disk_ == nullptr) return false;
    Seq* const s = ahead_next();
    if (s == nullptr) {   // the next park's own conversation, where it goes to the disk tier
        const int at = new_session(lives_, 0);
        return at >= 0 && parked_.size() > 0 && parks_on_disk(lives_[(size_t) at]) && live_ahead(at);
    }
    // what its file lacks, where the tier has room for all of it with nothing going
    const int64_t from = file_from(s->file.get(), s->kv_cells);
    if (!ahead_fits(ahead_need(*s, from)) || !(s->file || (s->file = new_file()))) return false;
    kv_settle();
    bool ok = kv_complete(s->kv.get());
    DiskFile& f = *s->file;
    if (ok && from < s->kv_cells) {   // a block of its cells
        const int64_t hi = from + disk_->block_cells(from, s->kv_cells, kv_unit(), range_bytes());
        ok = disk_put_copy(f, from, hi, s->kv.get(), s->kv_cells);
    } else if (ok) {   // a checkpoint
        const auto c =
            std::find_if(s->ckpts.begin(), s->ckpts.end(), [&](const Ckpt& k) { return f.slot(k.pos) == nullptr; });
        ok = c != s->ckpts.end() && c->host != nullptr && disk_put_ckpt(f, c->pos, c->host);
    }
    if (!ok) {   // its file goes, the conversation stays in RAM
        std::fprintf(stderr, "lamina serve: prompt cache: a parked conversation's file not written ahead\n");
        s->file.reset();
    } else if (!lacks(*s)) {
        std::fprintf(stderr,
                     "lamina serve: prompt cache: a parked conversation of %zu cells written to the disk ahead of its "
                     "eviction (its file %.0f MiB)\n",
                     s->tokens.size(), mib(disk_->bytes(f)));
    }
    return ok;
}

DiskTier::Bytes SequenceCache::range_bytes() const {
    return [this](int64_t a, int64_t held) { return kv_range_bytes(a, held); };
}

bool SequenceCache::disk_put_kv(DiskFile& f, int64_t lo, int64_t hi) {
    return disk_->put_cells(f, lo, hi, kv_unit(), range_bytes(),
                            [this](int64_t a, int64_t b, int64_t held, uint8_t* host, bool out) {
                                return kv_range(a, b, held, host, out);
                            });
}

bool SequenceCache::disk_put_copy(DiskFile& f, int64_t lo, int64_t hi, const uint8_t* copy, int64_t held) {
    return disk_->put_copy(f, lo, hi, kv_unit(), range_bytes(),
                           [&](int64_t a, int64_t b, uint8_t* out) { kv_pack(a, b, copy, held, out); });
}

bool SequenceCache::disk_get_kv(const DiskFile& f, int64_t cells) {
    return disk_->get_cells(f, cells, [this](int64_t a, int64_t b, int64_t held, uint8_t* host, bool out) {
        return kv_range(a, b, held, host, out);
    });
}

bool SequenceCache::disk_put_ckpt(DiskFile& f, int64_t pos, const void* host) {
    return disk_->put_record(f, pos, host, ckpt_bytes_, true);   // (the cache's buffers: whole pages)
}

bool SequenceCache::disk_get_ckpt(const DiskFile& f, int64_t pos, void* host) {
    return disk_->get_record(f, pos, host, ckpt_bytes_, true);
}

bool SequenceCache::load_ckpt(Seq& s, int64_t pos) {
    Ckpt* c = s.find(pos);
    if (c == nullptr || c->host != nullptr) return c != nullptr;
    const Buffer h = s.file ? take_buffer() : Buffer{};
    if (h.p == nullptr || !disk_get_ckpt(*s.file, pos, h.p)) {
        give_back(h);
        return false;
    }
    c->host = h.p;
    c->pinned = h.pinned;
    return true;
}

bool SequenceCache::load_chain(Seq& s, int64_t upto) {
    for (const Ckpt& c : s.ckpts)
        if (c.pos <= upto && !load_ckpt(s, c.pos)) return false;
    return true;
}

void SequenceCache::cut(Seq& s, int64_t cells) {
    if (s.file) s.file->cut(cells);
}

void SequenceCache::forget_slot(Seq& s, int64_t pos) {
    if (s.file) s.file->forget(pos);
}

void SequenceCache::drop_cells_of(Seq& s) {
    if (s.file && s.file->kv_size > 0) disk_->drop_cells(*s.file);
}

void SequenceCache::drop_file_of(Seq& s) {
    // its checkpoints there without a buffer go with it
    if (s.file)
        s.ckpts.erase(std::remove_if(s.ckpts.begin(), s.ckpts.end(), [](const Ckpt& c) { return c.host == nullptr; }),
                      s.ckpts.end());
    s.file.reset();
    s.disk_bytes = 0;
    s.ahead = false;
}

uint64_t SequenceCache::live_files() const {
    uint64_t n = 0;
    for (const Seq& c : lives_) n += c.file && disk_ ? disk_->bytes(*c.file) : 0;
    return n;
}

void SequenceCache::evict(std::vector<Seq>& evicted, const char* why) {
    // (a tier that holds some of them keeps the most recently used, the others let go unwritten: written first, an
    // older one's room would evict a newer one just written)
    std::sort(evicted.begin(), evicted.end(), [](const Seq& a, const Seq& b) { return a.stamp > b.stamp; });
    uint64_t rest = 0;   // the files written ahead of those still to go
    for (const Seq& s : evicted) rest += s.file ? disk_->bytes(*s.file) : 0;
    for (Seq& s : evicted) {
        rest -= s.file ? disk_->bytes(*s.file) : 0;
        evict_one(std::move(s), why, rest);
    }
    evicted.clear();
}

void SequenceCache::evict_one(Seq&& s, const char* why, uint64_t others) {
    // its copy in RAM to the disk tier (what a file written ahead lacks), the RAM back; the room asked first: the copy
    // is completed (an engine's cells still on its device, GBs of them) for a tier that takes it, and where the RAM
    // above the reserve takes the cells it brings in (below it, they would push the system further down)
    const uint64_t rest = s.kv ? s.kv_bytes - std::min(s.kv_bytes, kv_in_ram(s.kv.get(), s.kv_bytes)) : 0;
    const bool ram_takes = rest == 0 || !ram_spare || ram_spare() >= (int64_t) rest;
    if (disk_ != nullptr && s.kv && ram_takes) {
        const auto t0 = Clock::now();
        const uint64_t ahead = s.file ? disk_->bytes(*s.file) : 0;
        const int64_t from = file_from(s.file.get(), s.kv_cells);
        const uint64_t need = ahead_need(s, from);
        const bool room = disk_room(need, nullptr, ahead + others, s.stamp) && (s.file || (s.file = new_file()));
        if (room) kv_settle();
        if (room && kv_complete(s.kv.get()) &&
            (from >= s.kv_cells || disk_put_copy(*s.file, from, s.kv_cells, s.kv.get(), s.kv_cells)) &&
            disk_put_chain(*s.file, s)) {
            s.kv.reset();
            unbuffer(s);
            s.disk_bytes = disk_->bytes(*s.file);
            char before[64] = "";
            if (ahead > 0) std::snprintf(before, sizeof before, ", %.0f MiB written ahead", mib(ahead));
            std::fprintf(stderr,
                         "lamina serve: prompt cache: a parked conversation of %zu cells moved to the disk "
                         "(%.0f MiB in %.0f ms%s)%s\n",
                         s.tokens.size(), mib(s.disk_bytes - ahead), ms_since(t0), before, why);
            parked_.readmit(std::move(s));
            return;
        }
    }
    std::fprintf(stderr, "lamina serve: prompt cache: a parked conversation of %zu cells evicted%s\n", s.tokens.size(),
                 why);
    release(s, -1);
}

void SequenceCache::park_on_disk(int64_t keep_upto) {
    Seq& live_ = live();
    const int64_t L = (int64_t) live_.tokens.size();
    const auto t0 = Clock::now();
    // A start the live sequence keeps (keep_upto > 0) keeps its checkpoints in buffers of their own: the file goes
    // with the parked copy.  One that cannot be read is no checkpoint of it any more.
    if (live_.file && keep_upto > 0 && !load_chain(live_, keep_upto))
        live_.ckpts.erase(std::remove_if(live_.ckpts.begin(), live_.ckpts.end(),
                                         [&](const Ckpt& c) { return c.pos <= keep_upto && c.host == nullptr; }),
                          live_.ckpts.end());
    // its chain: the checkpoints after `keep_upto` and one at its end, capped (as stash_live's)
    const bool has_end = live_.find(L) != nullptr;
    Seq s;
    take_chain(s, keep_upto, L, has_end);
    // What a file the sequence came back with or wrote ahead lacks: its cells from where it no longer holds them
    // (the blocks past there go), the checkpoints without a slot; without one, all of it.
    const int64_t from = file_from(live_.file.get(), L);
    uint64_t block = 0;
    const uint64_t need = file_growth(live_.file.get(), s.ckpts, from, L, &block);
    // the room made while its file counts as the session's; then the file moves to the parked copy, the slots of the
    // checkpoints the live sequence keeps going with it, and the cap's checkpoints free theirs
    const bool room = disk_room(need, &live_);
    s.file = std::move(live_.file);
    if (s.file) s.file->retain([&](int64_t pos) { return s.find(pos) != nullptr; });
    enforce_cap(s);
    size_t wrote_ckpts = 0;
    const bool ok = room && !s.ckpts.empty() && write_file(s, from, L, &wrote_ckpts);
    unbuffer(s);   // written or not, their buffers go back
    if (!ok) {
        if (!s.ckpts.empty())
            std::fprintf(stderr,
                         "lamina serve: prompt cache: a conversation of %lld cells (%.0f MiB more) not parked: "
                         "%s\n",
                         (long long) L, mib(need), room ? "its file could not be written" : "no room on the disk tier");
        return;
    }
    take_record(s, L);
    s.kv_cells = L;
    s.kv_bytes = kv_bytes(L);
    s.disk_bytes = disk_->bytes(*s.file);
    const uint64_t wrote = block + wrote_ckpts * disk_->slot_bytes();
    const double ms = ms_since(t0);
    std::fprintf(stderr,
                 "lamina serve: prompt cache: a conversation of %lld cells parked on the disk (%.0f MiB written "
                 "in %.0f ms, %.2f GiB/s; its file %.0f MiB, from cell %lld)\n",
                 (long long) L, mib(wrote), ms, ms > 0 ? (double) wrote / kGiB / (ms / 1000.0) : 0.0, mib(s.disk_bytes),
                 (long long) from);
    parked_.park(std::move(s));
}

bool SequenceCache::write_file(Seq& s, int64_t from, int64_t L, size_t* wrote) {
    kv_settle();
    if (!s.file && !(s.file = new_file())) return false;
    return (from >= L || disk_put_kv(*s.file, from, L)) && disk_put_chain(*s.file, s, wrote);
}

bool SequenceCache::disk_put_chain(DiskFile& f, const Seq& s, size_t* wrote) {
    for (const Ckpt& c : s.ckpts) {
        if (f.slot(c.pos) != nullptr) continue;
        if (wrote != nullptr) ++*wrote;
        if (c.host == nullptr || !disk_put_ckpt(f, c.pos, c.host)) return false;
    }
    return true;
}

void SequenceCache::unbuffer(Seq& s) {
    for (Ckpt& c : s.ckpts) {
        give_back({c.host, c.pinned});
        c.host = nullptr;
    }
}

// ---- the cache

SequenceCache::SequenceCache(int chain_cap, uint64_t ckpt_bytes, uint64_t park_budget, size_t park_slots,
                             int64_t min_tokens, int sessions)
    : chain_cap_(chain_cap), ckpt_bytes_(ckpt_bytes), ckpt_alloc_(spill_align_up(ckpt_bytes)),
      lives_((size_t) std::max(1, sessions)), parked_(park_budget, park_slots, min_tokens, ckpt_bytes) {
    if (sessions > kMaxSessions)
        throw std::invalid_argument("prompt cache: " + std::to_string(sessions) + " sessions, more than the " +
                                    std::to_string(kMaxSessions) + " its busy mask holds");
    parked_.copy_in_ram = [this](const Seq& s) { return s.kv ? kv_in_ram(s.kv.get(), s.kv_bytes) : s.kv_bytes; };
}

SequenceCache::SequenceCache(const CacheOptions& o, uint64_t ckpt_bytes, int sessions)
    : SequenceCache(o.chain, ckpt_bytes, (uint64_t) std::max<int64_t>(0, o.park_mib) << 20,
                    (size_t) std::max<int64_t>(0, o.park_slots), o.min_tokens, sessions) {}

PromptCache::PromptCache(const ModelGeometry& g, SessionState& ss, std::vector<QsaState*> kv, void* stream,
                         const CacheOptions& o)
    : SequenceCache(o, session_ckpt_bytes(g)), g_(g), ss_(ss), kv_(std::move(kv)), stream_(stream) {}

SequenceCache::~SequenceCache() {
    // the conversations' copies, files and chains go while the disk tier is there, before the buffers; the copies
    // without the engine's kv_drop (the base's here: see its declaration)
    for (Seq& s : parked_.drain()) release(s, -1);
    for (Seq& c : lives_) {
        release(c, -1);
        drop_file_of(c);
    }
    disk_.reset();
    for (const Buffer& b : prepared_) give_back(b);   // (no kv_settle: the engine ends with its cache)
    free_idle();
}

SequenceCache::Buffer SequenceCache::take_buffer() {
    for (const bool pinned : {true, false}) {
        std::vector<void*>& idle = pinned ? idle_pinned_ : idle_pageable_;
        if (idle.empty()) continue;
        void* const h = idle.back();
        idle.pop_back();
        return {h, pinned};
    }
    // Pinned for the live chain and its end; past that pageable: slower copies, same result.  Pinned memory is the
    // expert arena's too, and near the driver's limit even a pageable copy can fail.  Whole pages either way: the
    // disk tier writes a buffer whole.
    if (void* const h = pin_buffer()) return {h, true};
    return {lamina::platform::spill_alloc(ckpt_alloc_), false};
}

void* SequenceCache::pin_buffer() {
    if (pinned_ > chain_cap_) return nullptr;
    void* h = nullptr;
    if (cudaMallocHost(&h, (size_t) ckpt_alloc_) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    ++pinned_;
    return h;
}

void SequenceCache::give_back(Buffer b) {
    if (b.p != nullptr) (b.pinned ? idle_pinned_ : idle_pageable_).push_back(b.p);
}

void SequenceCache::free_idle() {
    for (void* h : idle_pinned_) cudaFreeHost(h);
    pinned_ -= (int) idle_pinned_.size();
    for (void* h : idle_pageable_) lamina::platform::spill_free(h);
    idle_pinned_.clear();
    idle_pageable_.clear();
}

void SequenceCache::trim() {
    // idle, a buffer is outside the park's budget: no more are kept than a live chain can take at once (its chain
    // and its end, the pinned ones), the pageable rest goes back to the system
    while (idle_pinned_.size() + idle_pageable_.size() > (size_t) chain_cap_ + 1 && !idle_pageable_.empty()) {
        lamina::platform::spill_free(idle_pageable_.back());
        idle_pageable_.pop_back();
    }
}

void SequenceCache::release(Seq& seq, int64_t keep_upto) {
    for (size_t i = 0; i < seq.ckpts.size();) {
        if (seq.ckpts[i].pos > keep_upto) drop_ckpt(seq, i);
        else ++i;
    }
}

void SequenceCache::drop_ckpt(Seq& seq, size_t i) {
    give_back({seq.ckpts[i].host, seq.ckpts[i].pinned});
    forget_slot(seq, seq.ckpts[i].pos);
    seq.ckpts.erase(seq.ckpts.begin() + (ptrdiff_t) i);
}

void SequenceCache::enforce_cap(Seq& seq) {
    std::vector<int64_t> pos;
    while ((int64_t) seq.ckpts.size() > chain_cap_) {
        pos.clear();
        for (const Ckpt& c : seq.ckpts) pos.push_back(c.pos);
        drop_ckpt(seq, chain_victim(pos.data(), pos.size()));
    }
}

SequenceCache::Buffer SequenceCache::save(int64_t pos, Buffer filled) {
    const Buffer h = filled.p != nullptr ? filled : take_buffer();
    if (h.p == nullptr) return {};
    if (!state_save(pos, h.p, filled.p != nullptr)) {
        give_back(h);
        return {};
    }
    return h;
}

bool PromptCache::state_save(int64_t pos, void* host, bool filled) {
    const bool split = split_from > 0 && split_save;
    if (filled) {   // the run copied the device state in; the token window: the tokens before `pos`
        const std::vector<int64_t>& t = live_tokens();
        const auto tok = [&](int64_t i) { return i >= 0 && i < (int64_t) t.size() ? (int32_t) t[(size_t) i] : -1; };
        session_ckpt_put_window(g_, host, tok(pos - 2), tok(pos - 1));
    } else {
        cudaDeviceSynchronize();
        if (!(split ? session_ckpt_save_layers(ss_, g_, host, stream_, 0, split_from, 0)
                    : session_ckpt_save(ss_, g_, host, stream_)))
            return false;
    }
    if (split) split_save(pos, host);
    return true;
}

bool PromptCache::state_load(int64_t, const void* host) { return session_ckpt_load(ss_, g_, host, stream_); }

void PromptCache::state_zero() {
    session_zero(ss_, g_, stream_);
    cudaStreamSynchronize((cudaStream_t) stream_);
}

uint64_t PromptCache::kv_bytes(int64_t cells) const { return kv_range_bytes(0, cells); }

uint64_t PromptCache::kv_range_bytes(int64_t lo, int64_t held) const {
    uint64_t bytes = 0;
    for (const Part& p : kv_parts(lo, held)) bytes += p.bytes;
    return bytes;
}

void PromptCache::kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    // each part of the range is where the same device region's bytes are in the copy: its offset there is the regions'
    const std::vector<Part> whole = kv_parts(0, held), part = kv_parts(lo, hi);
    for (size_t i = 0; i < part.size(); ++i) {
        std::memcpy(out, copy + ((const uint8_t*) part[i].dev - (const uint8_t*) whole[i].dev), (size_t) part[i].bytes);
        out += part[i].bytes;
        copy += whole[i].bytes;
    }
}

int64_t PromptCache::kv_unit() const {
    const lamina::kernels::QsaShapes sh = lamina::kernels::qsa_shapes(g_);   // a page, an indexer block
    return std::lcm(sh.page_size, sh.idx_block);
}

void* SequenceCache::prepare(bool* pageable, bool end) {
    drop_prepared();
    if (!enabled()) return nullptr;
    if (end) drop_end();
    const Buffer h = take_buffer();
    if (h.p == nullptr) return nullptr;
    if (!h.pinned && pageable == nullptr) {   // pageable: a copy into it waits for the run (checkpoint copies then)
        give_back(h);
        return nullptr;
    }
    if (pageable != nullptr) *pageable = !h.pinned;
    prepared_.push_back(h);
    return h.p;
}

void* SequenceCache::prepare_more() {
    if (!enabled()) return nullptr;
    Buffer h = take_buffer();
    if (h.p == nullptr) return nullptr;
    if (!h.pinned) {   // a pageable one: no copy into it runs beside the run
        void* const p = pinned_from_held(h.p);
        if (p == nullptr) {
            give_back(h);
            return nullptr;
        }
        h = {p, true};
    }
    prepared_.push_back(h);
    return h.p;
}

void* SequenceCache::pinned_from_held(void* pageable) {
    Ckpt* from = nullptr;
    uint64_t oldest = UINT64_MAX;
    for (Seq& s : parked_.entries())
        for (Ckpt& c : s.ckpts)
            if (s.stamp < oldest && c.host != nullptr && c.pinned) {
                from = &c;
                oldest = s.stamp;
                break;
            }
    for (Ckpt& c : live().ckpts)
        if (from == nullptr && c.pos <= begun_ && c.host != nullptr && c.pinned) from = &c;
    if (from == nullptr) return nullptr;
    std::memcpy(pageable, from->host, (size_t) ckpt_bytes_);
    void* const pinned = from->host;
    from->host = pageable;
    from->pinned = false;
    return pinned;
}

void SequenceCache::spare() {
    if (!enabled()) return;
    while (idle_pinned_.size() < (size_t) kSpares) {
        // (a buffer more in RAM either way: a pinned one, or the pageable one a held checkpoint moves to)
        if (ram_spare && ram_spare() < (int64_t) ckpt_alloc_) return;
        void* h = pin_buffer();
        if (h == nullptr) {
            const bool idle = !idle_pageable_.empty();
            void* const pageable = idle ? idle_pageable_.back() : lamina::platform::spill_alloc(ckpt_alloc_);
            if (pageable == nullptr) return;
            if (idle) idle_pageable_.pop_back();
            h = pinned_from_held(pageable);
            if (h == nullptr) {
                idle_pageable_.push_back(pageable);
                return;
            }
        }
        idle_pinned_.push_back(h);
    }
}

void SequenceCache::drop_end() {
    Seq& live_ = live();
    for (size_t i = 0; i < live_.ckpts.size(); ++i)
        if (live_.ckpts[i].end) {
            if (keep_ends) {
                live_.ckpts[i].end = false;
                continue;
            }
            drop_ckpt(live_, i);
            return;
        }
}

void SequenceCache::drop_prepared() {
    if (prepared_.empty()) return;
    kv_settle();   // (an engine that lost a checkpoint may still be copying into its buffer)
    for (const Buffer& b : prepared_) give_back(b);
    prepared_.clear();
}

std::vector<PromptCache::Part> PromptCache::kv_parts(int64_t lo, int64_t hi) const {
    // [page][kv_head][page_size][head_dim] with an identity page table: a run of pages is one range of each pool.
    // The indexer's pooled rows: those of the blocks the range's cells complete (an open block's is not read: its
    // key is the checkpoint's).
    const lamina::kernels::QsaShapes sh = lamina::kernels::qsa_shapes(g_);
    const uint64_t row = (uint64_t) g_.idx_key_dim * sizeof(float);
    const uint64_t page = (uint64_t) g_.n_head_kv * (uint64_t) sh.page_size;   // rows a page
    std::vector<Part> parts;
    for (QsaState* st : kv_) {
        const int64_t p0 = std::min<int64_t>(st->n_pages, lo / sh.page_size);
        const int64_t p1 = std::min<int64_t>(st->n_pages, (hi + sh.page_size - 1) / sh.page_size);
        for (const KvArray& a : qsa_kv_arrays(*st, g_))
            parts.push_back({(uint8_t*) a.data + (uint64_t) p0 * page * a.row_bytes,
                             (uint64_t) std::max<int64_t>(0, p1 - p0) * page * a.row_bytes});
        const int64_t rows = st->max_cells / sh.idx_block;
        const int64_t r0 = std::min(rows, lo / sh.idx_block), r1 = std::min(rows, hi / sh.idx_block);
        parts.push_back(
            {(uint8_t*) st->idx_pooled + (uint64_t) r0 * row, (uint64_t) std::max<int64_t>(0, r1 - r0) * row});
    }
    return parts;
}

bool PromptCache::kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) {
    return kv_range(0, cells, held, host, to_host);
}

bool PromptCache::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    cudaStream_t cs = (cudaStream_t) stream_;
    const std::vector<Part> parts = kv_parts(lo, hi), layout = kv_parts(lo, held);
    for (size_t i = 0; i < parts.size(); ++i) {
        const Part& p = parts[i];
        const cudaError_t e = to_host ? cudaMemcpyAsync(host, p.dev, (size_t) p.bytes, cudaMemcpyDeviceToHost, cs)
                                      : cudaMemcpyAsync(p.dev, host, (size_t) p.bytes, cudaMemcpyHostToDevice, cs);
        if (e != cudaSuccess) return session_copy_failed(stream_);
        host += layout[i].bytes;
    }
    return cudaStreamSynchronize(cs) == cudaSuccess || session_copy_failed(stream_);
}

void SequenceCache::stash_live(int64_t keep_upto) {
    Seq& live_ = live();
    const int64_t L = (int64_t) live_.tokens.size();
    // an empty conversation offers no cell to reuse (choose_start never takes one): parked, it would only hold a
    // checkpoint buffer, a pinned one first
    if (L == 0) return;
    const bool ram = parked_.wants(L), disk = disk_ != nullptr && L >= parked_.min_tokens();
    if (!ram && !disk) return;
    if (ensure_kv && !ensure_kv(L)) return;
    if (disk && live_.file && !live_.ahead) {   // back from the disk tier: its file holds most of it, the rest there
        park_on_disk(keep_upto);
        return;
    }
    const uint64_t bytes = kv_bytes(L), incoming = park_bytes(live_, keep_upto);
    const bool has_end = live_.find(L) != nullptr;
    std::vector<Seq> evicted;
    const int64_t spare = ram_spare ? ram_spare() : ConversationCache::kNoRamLimit;
    if (!ram || !parked_.make_room(incoming, evicted, spare)) {
        if (disk) {   // the RAM does not hold it: the disk tier does
            park_on_disk(keep_upto);
            return;
        }
        // logged when the RAM's limit is the lower one: the budget, or a conversation that lends its start, also
        // turn one away (as before the reserve, silently)
        if (incoming <= parked_.budget() && parked_.ram_bound(spare))
            std::fprintf(stderr,
                         "lamina serve: prompt cache: a conversation of %lld cells (%.0f MiB) not parked: the "
                         "system's available RAM is %.0f MiB %s the reserve\n",
                         (long long) L, (double) incoming / kMiB, (double) (spare < 0 ? -spare : spare) / kMiB,
                         spare < 0 ? "below" : "above");
        return;
    }
    evict(evicted, "");   // to the disk tier where there is one, else gone: their K/V copies before this one's
    Seq s;                // (its copy's deleter tells the engine, except from ~SequenceCache: kv_drop's declaration)
    s.kv = std::unique_ptr<uint8_t[], KvFree>((uint8_t*) lamina::platform::spill_alloc(spill_align_up(bytes)),
                                              KvFree{[](void* who, uint8_t* host) {
                                                         static_cast<SequenceCache*>(who)->kv_drop(host);
                                                         lamina::platform::spill_free(host);
                                                     },
                                                     this});
    if (!s.kv) {   // (the system's commit limit: what the reserve counts as available need not all be given)
        std::fprintf(stderr,
                     "lamina serve: prompt cache: a conversation of %lld cells: no RAM for its copy (%.0f MiB)%s\n",
                     (long long) L, mib(bytes), disk ? ", to the disk tier" : ", not parked");
        if (disk) park_on_disk(keep_upto);
        return;
    }
    if (!kv_copy(L, L, s.kv.get(), true)) return;
    take_chain(s, keep_upto, L, has_end);
    if (s.ckpts.empty()) return;
    if (live_.file) {   // one written ahead goes along: the cells it holds, the slots of the chain's checkpoints
        s.file = std::move(live_.file);
        s.file->retain([&](int64_t pos) { return s.find(pos) != nullptr; });
        live_.ahead = false;
    }
    enforce_cap(s);
    take_record(s, L);
    s.kv_cells = L;
    s.kv_bytes = bytes;
    parked_.park(std::move(s));
}

uint64_t SequenceCache::park_bytes(const Seq& c, int64_t keep_upto) const {
    // its chain: the checkpoints after `keep_upto` and one at its end, capped
    const int64_t L = (int64_t) c.tokens.size();
    int64_t chain = c.find(L) != nullptr ? 0 : 1;
    for (const Ckpt& k : c.ckpts) chain += k.pos > keep_upto;
    return kv_bytes(L) + (uint64_t) std::min<int64_t>(chain, chain_cap_) * ckpt_bytes_;
}

void SequenceCache::take_chain(Seq& s, int64_t keep_upto, int64_t L, bool has_end) {
    Seq& live_ = live();
    for (size_t i = 0; i < live_.ckpts.size();) {
        if (live_.ckpts[i].pos > keep_upto) {
            s.ckpts.push_back(live_.ckpts[i]);
            live_.ckpts.erase(live_.ckpts.begin() + (ptrdiff_t) i);
        } else {
            ++i;
        }
    }
    if (!has_end)
        if (const Buffer h = save(L, {}); h.p != nullptr)
            s.ckpts.push_back({L, h.p, false, h.pinned});   // (at L still)
}

void SequenceCache::take_record(Seq& s, int64_t L) const {
    const Seq& live_ = live();
    s.tokens = live_.tokens;
    s.tag = live_.tag;
    for (const ImgKey& image : live_.imgs)
        if (image.start < L) s.imgs.push_back(image);
}

bool SequenceCache::restore(Seq& seq, int64_t pos, bool prefix, bool parked, bool keep) {
    Ckpt* ck = seq.find(pos);
    if (ck == nullptr) return false;
    if (parked) {   // its cells: from its copy in RAM, or from its file
        const int64_t cells = prefix ? pos : seq.kv_cells;
        const bool copy = seq.kv != nullptr, file = !copy && seq.file != nullptr;
        if ((copy || file) && ensure_kv && !ensure_kv(cells)) return false;
        if (copy && !kv_copy(cells, seq.kv_cells, seq.kv.get(), false)) return false;
        if (file && !disk_get_kv(*seq.file, cells)) return false;
    }
    if (ck->host != nullptr) return state_load(pos, ck->host);
    // a checkpoint in the conversation's file: read into a buffer it keeps, or one that goes back after the load
    if (keep) return load_ckpt(seq, pos) && state_load(pos, ck->host);
    const Buffer h = seq.file ? take_buffer() : Buffer{};
    const bool ok = h.p != nullptr && disk_get_ckpt(*seq.file, pos, h.p) && state_load(pos, h.p);
    give_back(h);
    return ok;
}

int64_t SequenceCache::begin(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs, uint64_t tag,
                             uint64_t busy, int* session) {
    if (poisoned_) {
        poisoned_ = false;
        clear(busy);
    }
    begun_ = begin_from(ids, imgs, tag, busy, session);
    return begun_;
}

int64_t SequenceCache::begin_from(const std::vector<int64_t>& ids, const std::vector<ImgKey>& imgs, uint64_t tag,
                                  uint64_t busy, int* session) {
    drop_prepared();
    trim();
    // (a conversation of another tag holds another state for the same tokens: it is not continued)
    Start st;
    if (enabled()) st = choose_start(lives_, busy, parked_.entries(), ids, imgs, tag, whole_prompt, free_rewind);
    else st.session = cur_;
    if (st.session < 0) return -1;
    if (session != nullptr) *session = st.session;
    if (!enabled()) return restart(tag);
    switch (st.kind) {
        case Start::kFresh: return start_fresh(st, imgs, tag);
        case Start::kContinue: return start_continue(st, (int64_t) ids.size(), imgs, tag);
        case Start::kBorrowSession: return start_borrow_session(st, imgs, tag);
        case Start::kBorrowParked: return start_borrow_parked(st, imgs, tag);
        case Start::kTake: break;
    }
    return start_take(st, imgs, tag);
}

int64_t SequenceCache::restart(uint64_t tag) {
    Seq& c = live();
    release(c, 0);
    drop_file_of(c);
    c.tokens.clear();
    c.imgs.clear();
    c.tag = tag;
    state_zero();
    return 0;
}

void SequenceCache::vacate() {
    stash_live(0);
    release(live(), 0);
    drop_file_of(live());   // (where it was not parked with it)
    live().tokens.clear();
}

int64_t SequenceCache::started(const Seq& lender, int64_t cells, const std::vector<ImgKey>& imgs, uint64_t tag) {
    Seq& c = live();
    c.tokens.assign(lender.tokens.begin(), lender.tokens.begin() + cells);
    c.imgs = imgs;
    c.tag = tag;
    return cells;
}

int64_t SequenceCache::start_fresh(const Start& st, const std::vector<ImgKey>& imgs, uint64_t tag) {
    use(st.session);
    stash_live(0);
    restart(tag);
    live().imgs = imgs;
    return 0;
}

// The session's conversation continues: from its end, or from a checkpoint with what came after given up.  Another
// conversation that shares its start and has no other session to take continues in place too, the session's own
// parked first when the prompt drops more of it than it keeps.
int64_t SequenceCache::start_continue(const Start& st, int64_t n_ids, const std::vector<ImgKey>& imgs, uint64_t tag) {
    use(st.session);
    Seq& c = live();
    const int64_t L = (int64_t) c.tokens.size(), best = st.cells;
    if (st.park_rest) stash_live(best);
    if (!resume(c, L, best, n_ids)) return restart(tag);
    release(c, best);
    cut(c, best);
    c.tokens.resize((size_t) best);
    c.imgs = imgs;
    return best;
}

bool SequenceCache::resume(Seq& c, int64_t L, int64_t best, int64_t n_ids) {
    if (best < L && L - best <= free_rewind && best < n_ids) return state_rewind(best);
    if (best < L || best == n_ids) return restore(c, best, false, false, true);
    return true;
}

// Another conversation that shares the start of one a session holds: it takes a session of its own, the cells before
// `best` copied from the lender's, which stays as it is (it may be decoding).
int64_t SequenceCache::start_borrow_session(const Start& st, const std::vector<ImgKey>& imgs, uint64_t tag) {
    const int64_t best = st.cells;
    Seq& lender = lives_[(size_t) st.from];
    touch(st.from);   // (the lender's stamp before the session's)
    use(st.session);
    vacate();
    const Ckpt* const ck = load_ckpt(lender, best) ? lender.find(best) : nullptr;
    if (ck == nullptr || !kv_from(st.from, best) || !state_load(best, ck->host)) return restart(tag);
    return started(lender, best, imgs, tag);
}

// Another conversation that shares the parked one's start: it borrows the cells before `best`, and the parked
// conversation stays whole.  Pinned while the session's own is parked beside it: no eviction takes it, and parking
// reorders the park, where its pin finds it again.
int64_t SequenceCache::start_borrow_parked(const Start& st, const std::vector<ImgKey>& imgs, uint64_t tag) {
    const int64_t best = st.cells;
    parked_.entries()[(size_t) st.from].pin = best;
    use(st.session);
    vacate();
    auto donor =
        std::find_if(parked_.entries().begin(), parked_.entries().end(), [](const Seq& s) { return s.pin >= 0; });
    if (donor == parked_.entries().end()) return restart(tag);
    const auto t0 = Clock::now();
    const bool ok = restore(*donor, best, true, true, false);
    donor->pin = -1;
    if (!ok) return restart(tag);
    if (donor->on_disk())
        std::fprintf(stderr,
                     "lamina serve: prompt cache: the first %lld cells of a conversation on the disk lent (%.0f ms)\n",
                     (long long) best, ms_since(t0));
    donor->stamp = parked_.tick();
    return started(*donor, best, imgs, tag);
}

// The parked conversation continues: the session's own is parked and the chosen one becomes live - from its end, or
// cut at `best` where its own next request parts from it there (the cells after, and their checkpoints, go).  One from
// the disk tier keeps its file, its other checkpoints there until a request needs one.  It leaves the park before the
// session's own is parked: out of the park's reach, its bytes no longer counted.
int64_t SequenceCache::start_take(const Start& st, const std::vector<ImgKey>& imgs, uint64_t tag) {
    const int64_t best = st.cells;
    const bool whole = best >= parked_.entries()[(size_t) st.from].ckpts.back().pos;
    Seq chosen = parked_.take((size_t) st.from);
    use(st.session);
    vacate();
    const bool from_ram = chosen.kv != nullptr;   // (with a file written ahead, which it keeps)
    if (from_ram) kv_take(chosen.kv.get());
    const auto t0 = Clock::now();
    if (!restore(chosen, best, !whole, true, true)) {
        release(chosen, -1);
        return restart(tag);
    }
    if (!from_ram)
        std::fprintf(stderr, "lamina serve: prompt cache: a conversation of %lld cells back from the disk (%.0f ms)\n",
                     (long long) best, ms_since(t0));
    started(chosen, best, imgs, tag);
    live().ckpts = std::move(chosen.ckpts);
    live().file = std::move(chosen.file);
    live().ahead = from_ram;
    release(live(), best);
    cut(live(), best);
    if (disk_) fit_lives();
    return best;
}

template <class T> void SequenceCache::set_ids(int64_t pos, const T* tokens, int64_t n) {
    if (!enabled()) return;
    Seq& live_ = live();
    release(live_, pos);
    cut(live_, pos);
    live_.tokens.resize((size_t) pos);
    live_.tokens.insert(live_.tokens.end(), tokens, tokens + n);
}

void SequenceCache::set(int64_t pos, const int64_t* tokens, int64_t n) { set_ids(pos, tokens, n); }

void SequenceCache::append(int s, int64_t token) {
    if (enabled()) lives_[(size_t) s].tokens.push_back(token);
}

void SequenceCache::drop(int s) {
    Seq& c = lives_[(size_t) s];
    release(c, -1);
    drop_file_of(c);
    c.tokens.clear();
    c.imgs.clear();
}

void SequenceCache::touch(int s) { lives_[(size_t) s].stamp = parked_.tick(); }

void SequenceCache::use(int s) {
    cur_ = s;
    session_select(s);
    touch(s);
}

void SequenceCache::set(int64_t pos, const int32_t* tokens, int64_t n) { set_ids(pos, tokens, n); }

void SequenceCache::checkpoint(int64_t pos, void* filled, bool end) {
    Buffer f;   // this call takes it, or gives it back
    const auto it = std::find_if(prepared_.begin(), prepared_.end(), [&](const Buffer& b) { return b.p == filled; });
    if (filled != nullptr && it != prepared_.end()) {
        f = *it;
        prepared_.erase(it);
    }
    Seq& live_ = live();
    if (!enabled() || pos <= 0 || pos != (int64_t) live_.tokens.size() || live_.find(pos) != nullptr) {
        give_back(f);
        return;
    }
    if (end) drop_end();   // a conversation keeps its last prompt's end: the one before goes
    const Buffer h = save(pos, f);
    if (h.p == nullptr) return;
    live_.ckpts.push_back({pos, h.p, end, h.pinned});   // the newest: positions stay ascending
    enforce_cap(live_);
}

void SequenceCache::clear(uint64_t busy) {
    drop_prepared();
    for (size_t s = 0; s < lives_.size(); ++s) {
        if (((busy >> s) & 1) == 0) {
            drop((int) s);
            continue;
        }
        release(lives_[s], -1);   // (a session that decodes goes on: its cells and their pictures stay known)
        drop_file_of(lives_[s]);
    }
    for (Seq& s : parked_.drain()) release(s, -1);
}

void SequenceCache::poison(int s) {
    drop(s);
    poisoned_ = true;
}

size_t SequenceCache::shed() {
    if (!ram_spare || (parked_.size() == 0 && idle_pinned_.empty() && idle_pageable_.empty())) return 0;
    const int64_t spare = ram_spare();
    static_assert(ConversationCache::kNoRamLimit >= 0, "the RAM unread passes as above the reserve");
    if (spare >= 0) return 0;
    std::vector<Seq> evicted;
    const size_t n = parked_.shed(spare, evicted);
    char why[96];
    std::snprintf(why, sizeof why, ": the system's available RAM is %.0f MiB below the reserve",
                  (double) -spare / kMiB);
    evict(evicted, why);
    // The evicted chains' buffers went to the idle lists, which keep the pinned ones for the next chains: below the
    // reserve no idle buffer is kept, so the RAM the evictions counted goes back to the system.
    free_idle();
    return n;
}

SequenceCache::State SequenceCache::state() const {
    State s;
    for (const Seq& c : lives_) {
        s.live_cells += (int64_t) c.tokens.size();
        s.checkpoints += c.ckpts.size();
        s.held += !c.tokens.empty();
    }
    s.parked = parked_.size();
    s.parked_bytes = parked_.bytes();
    s.parked_budget = parked_.budget();
    s.slots = parked_.slots();
    s.evictions = parked_.evictions();
    s.disk = parked_.disk_size();
    s.disk_bytes = parked_.disk_bytes() + live_files() + (disk_ ? ahead_files() : 0);
    s.disk_budget = disk_ ? disk_->budget() : 0;
    return s;
}

bool CacheOptions::parse(const std::string& a, const std::function<std::string()>& next, bool tail) {
    auto i64 = [&](int64_t lo) { return std::max<int64_t>(lo, std::atoll(next().c_str())); };
    if (a == "--prompt-cache") chain = std::max(0, std::atoi(next().c_str()));
    else if (a == "--prompt-cache-every") every = i64(1);
    else if (a == "--conversation-cache-mib") park_mib = i64(0);
    else if (a == "--conversation-cache-slots") park_slots = i64(0);
    else if (a == "--conversation-cache-min-tokens") min_tokens = i64(0);
    else if (a == "--ram-reserve-mib") ram_reserve_mib = i64(0);
    else if (a == "--conversation-spill-dir") spill_dir = next();
    else if (a == "--conversation-spill-mib") spill_mib = i64(0);
    else if (tail && a == "--tail-role-token") tail_role = std::atoll(next().c_str());
    else return false;
    return true;
}

bool SequenceCache::reserve_ram(int64_t reserve_mib, uint64_t* avail) {
    uint64_t now = 0;
    const bool known = reserve_mib > 0 && lamina::platform::available_ram(now);
    if (avail) *avail = now;
    if (known)
        ram_spare = [reserve = reserve_mib << 20]() -> int64_t {
            uint64_t a = 0;
            if (!lamina::platform::available_ram(a)) return ConversationCache::kNoRamLimit;
            return (int64_t) a - reserve;
        };
    return known;
}

std::string SequenceCache::cache_line() const {
    const State cs = state();
    char b[512];
    std::snprintf(b, sizeof b,
                  "CACHE live=%lld checkpoints=%zu parked=%zu parked_bytes=%llu parked_budget=%llu slots=%zu "
                  "evictions=%zu held=%zu sessions=%d disk=%zu disk_bytes=%llu disk_budget=%llu",
                  (long long) cs.live_cells, cs.checkpoints, cs.parked, (unsigned long long) cs.parked_bytes,
                  (unsigned long long) cs.parked_budget, cs.slots, cs.evictions, cs.held, (int) lives_.size(), cs.disk,
                  (unsigned long long) cs.disk_bytes, (unsigned long long) cs.disk_budget);
    return b;
}

std::string SequenceCache::summary() const {
    const State s = state();
    char in[64] = "", disk[128] = "";
    if (lives_.size() > 1) std::snprintf(in, sizeof in, " in %zu of %zu sessions", s.held, lives_.size());
    if (disk_)
        std::snprintf(disk, sizeof disk, ", %zu of them on the disk; files %.0f of %.0f MiB", s.disk, mib(s.disk_bytes),
                      mib(s.disk_budget));
    size_t in_ram = 0;   // (a conversation back from the disk tier keeps the others in its file)
    for (const Seq& c : lives_)
        for (const Ckpt& k : c.ckpts) in_ram += k.host != nullptr;
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "live %lld cells%s, %zu checkpoints (%.0f MiB in RAM); %zu parked conversations (%.0f MiB, %zu "
                  "evicted)%s; %zu idle checkpoint buffers",
                  (long long) s.live_cells, in, s.checkpoints, (double) in_ram * (double) ckpt_bytes_ / kMiB, s.parked,
                  mib(s.parked_bytes), s.evictions, disk, idle_pinned_.size() + idle_pageable_.size());
    return buf;
}

void SequenceCache::log_summary() const { std::fprintf(stderr, "lamina serve: prompt cache: %s\n", summary().c_str()); }

void log_cache_off() {
    std::fprintf(stderr,
                 "lamina serve: prompt cache: off (the held conversation continues when a request extends it)\n");
}

std::string kib_a_token(double bytes) {
    char buf[64];
    std::snprintf(buf, sizeof buf, " (%.1f KiB a token)", bytes / 1024.0);
    return buf;
}

}   // namespace lamina::core
