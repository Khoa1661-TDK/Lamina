// tests/spec/accept_drafts_test.cpp - a verify window's drafts held against the model's picks
// (lamina/spec/accept_drafts.hpp): kept while they match, the token after them, a stop from the caller.
#include "../server/check.hpp"

#include "lamina/spec/accept_drafts.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using lamina::spec::accept_drafts;
using lamina::spec::Accepted;

int main() {
    std::vector<int32_t> seen;
    auto keep_all = [&](int32_t t, int) {
        seen.push_back(t);
        return true;
    };
    {   // every draft matches: all kept, the last row's pick next
        const int32_t picks[] = {5, 6, 7, 8};
        const Accepted a = accept_drafts(picks, {5, 6, 7}, keep_all);
        CHECK(a.kept == 3 && a.next == 8 && !a.stopped);
        CHECK((seen == std::vector<int32_t>{5, 6, 7}));
    }
    {   // the second draft differs: one kept, row 1's pick next
        seen.clear();
        const int32_t picks[] = {5, 9, 7, 8};
        const Accepted a = accept_drafts(picks, {5, 6, 7}, keep_all);
        CHECK(a.kept == 1 && a.next == 9 && !a.stopped && seen.size() == 1);
    }
    {   // no drafts: the one row's pick
        const int32_t picks[] = {4};
        const Accepted a = accept_drafts(picks, {}, keep_all);
        CHECK(a.kept == 0 && a.next == 4 && !a.stopped);
    }
    {   // a non-finite row (-1) matches no draft and is next
        const int32_t picks[] = {-1, 6};
        const Accepted a = accept_drafts(picks, {5}, keep_all);
        CHECK(a.kept == 0 && a.next == -1 && !a.stopped);
    }
    {   // the caller stops at the second kept draft: it counts, nothing next
        int calls = 0;
        const int32_t picks[] = {5, 6, 7, 8};
        const Accepted a = accept_drafts(picks, {5, 6, 7}, [&](int32_t, int k) {
            ++calls;
            return k < 1;
        });
        CHECK(a.kept == 2 && a.stopped && a.next == -1 && calls == 2);
    }
    if (fails) std::fprintf(stderr, "accept_drafts_test: %d failed\n", fails);
    else std::fprintf(stderr, "accept_drafts_test: ok\n");
    return fails ? 1 : 0;
}
