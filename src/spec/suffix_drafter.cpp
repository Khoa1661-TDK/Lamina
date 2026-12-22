// src/spec/suffix_drafter.cpp - see include/lamina/spec/suffix_drafter.hpp.
#include "lamina/spec/suffix_drafter.hpp"
#include "lamina/core/hash.hpp"

#include <algorithm>

namespace lamina::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}   // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 16;
    while (cap < capacity_tokens * 2) cap <<= 1;   // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
    prev_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    prev_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    used_ = 0;
    last_match_ = 0;
}

uint64_t SuffixDrafter::hash_trigram(int32_t a, int32_t b, int32_t c) {
    const uint64_t ua = (uint32_t) a, ub = (uint32_t) b, uc = (uint32_t) c;
    return mix(ua * core::kGolden64 ^ mix(ub + 0x632BE59BD9B4E019ull) ^ (uc << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return hash_trigram(hist_[end - 2], hist_[end - 1], hist_[end]);
}

size_t SuffixDrafter::memory_bytes() const {
    return hist_.capacity() * sizeof(int32_t) + prev_.capacity() * sizeof(int32_t) + table_.capacity() * sizeof(Slot);
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_const(uint64_t key) const {
    if (table_.empty()) return nullptr;
    for (size_t i = key & mask_;; i = (i + 1) & mask_) {
        const Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_;; i = (i + 1) & mask_) {   // never full: rebuilt at half load
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            ++used_;
            return &s;
        }
    }
}

void SuffixDrafter::link(size_t end) {
    int32_t before = -1;
    if (end >= 2 && hist_[end - 2] >= 0 && hist_[end - 1] >= 0 && hist_[end] >= 0) {
        Slot* s = find_slot(key_at(end), true);
        before = s->last;
        s->last = (int32_t) end;
    }
    prev_.push_back(before);
}

// The indexed positions again, without the slots of undone ones, in a table that holds them at a quarter load.
void SuffixDrafter::rebuild() {
    const size_t n = prev_.size();
    size_t cap = table_.size();
    while (cap < 4 * n) cap <<= 1;
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    used_ = 0;
    prev_.clear();
    for (size_t e = 0; e < n; ++e) link(e);
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (2 * (used_ + 1) > table_.size()) rebuild();
        hist_.push_back(tokens[i]);
        link(hist_.size() - 1);
    }
}

void SuffixDrafter::assign(const int32_t* tokens, size_t n) {
    size_t keep = 0;
    const size_t common = std::min(n, hist_.size());
    while (keep < common && hist_[keep] == tokens[keep]) ++keep;
    truncate(keep);
    append(tokens + keep, n - keep);
}

void SuffixDrafter::sync(const int32_t* seq, size_t n, size_t& ok) {
    ok = std::min(ok, n);
    if (hist_.size() > ok) truncate(ok);
    if (n > ok) {
        append(seq + ok, n - ok);
        ok = n;
    }
}

void SuffixDrafter::truncate(size_t keep) {
    if (keep >= hist_.size()) return;
    for (size_t e = hist_.size(); e-- > std::max<size_t>(keep, 2);)   // newest first: each trigram's last goes back
        if (hist_[e - 2] >= 0 && hist_[e - 1] >= 0 && hist_[e] >= 0)
            if (Slot* s = find_slot(key_at(e), false)) s->last = prev_[e];
    hist_.resize(keep);
    prev_.resize(keep);
    last_match_ = 0;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;
    int32_t p = prev_[cur];   // the current trigram's earlier occurrences, newest first
    for (int w = 0; w < WAYS && p >= 0; ++w, p = prev_[(size_t) p]) {
        int len = 0;
        while (len < max_match_ && len <= p && hist_[(size_t) (p - len)] == hist_[cur - len]) ++len;
        if (len > best_len) {
            best_len = len;
            best_end = (size_t) p;
        }   // most recent first, so ties keep the newer
        if (best_len == max_match_) break;
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_for(const int32_t* query, size_t query_len, int max_k, int32_t* out,
                               int32_t stop_tok) const {
    if (!query || query_len < (size_t) min_match_ || query_len < 3 || max_k <= 0 || hist_.empty()) return 0;
    const size_t qcur = query_len - 1;
    if (query[qcur - 2] < 0 || query[qcur - 1] < 0 || query[qcur] < 0) return 0;
    const Slot* s = find_slot_const(hash_trigram(query[qcur - 2], query[qcur - 1], query[qcur]));
    if (!s || s->last < 0) return 0;
    const int limit = (int) std::min<size_t>((size_t) max_match_, query_len);
    size_t best_end = 0;
    int best_len = 0;
    int32_t p = s->last;
    for (int w = 0; w < WAYS && p >= 0; ++w, p = prev_[(size_t) p]) {
        int len = 0;
        while (len < limit && len <= p) {
            const int32_t ht = hist_[(size_t) (p - len)];
            const int32_t qt = query[qcur - (size_t) len];
            if (ht < 0 || qt < 0 || ht != qt) break;
            ++len;
        }
        if (len > best_len) {
            best_len = len;
            best_end = (size_t) p;
        }
        if (best_len == limit) break;
    }
    if (best_len < min_match_) return 0;
    int k = 0;
    const size_t hn = hist_.size();
    for (size_t q = best_end + 1; q < hn && k < max_k; ++q) {
        const int32_t t = hist_[q];
        if (t < 0 || (stop_tok >= 0 && t == stop_tok)) break;
        out[k++] = t;
    }
    return k;
}

}   // namespace lamina::spec
