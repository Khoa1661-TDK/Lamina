// tests/core/gemma4_split_test.cpp - Gemma 4's layer split over GPUs (lamina/gemma4/split.hpp): the fewest cards that
// hold the layers, each card's bytes in proportion to its room, the drafter's layers on the last card, and on random
// layers and rooms the spread within every card's room on fill_stages' cards; the rings, cells, one-card rule and
// --layer-split counts both plans size it by.  CPU only.
#include "lamina/gemma4/split.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using lamina::gemma4::fill_stages;
using lamina::gemma4::split_stages;

namespace {

using Ends = std::vector<int>;
using Bytes = std::vector<uint64_t>;

/// Every card's bytes within its room, at least a layer each, the last from `last_from` at the latest
bool fits(const Ends& ends, const Bytes& cost, const Bytes& room, uint64_t last, int last_from) {
    int lo = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        uint64_t used = i + 1 == ends.size() ? last : 0;
        if (ends[i] <= lo) return false;
        for (int l = lo; l < ends[i]; ++l) used += cost[(size_t) l];
        if (used > room[i]) return false;
        lo = ends[i];
    }
    const int last_start = ends.size() < 2 ? 0 : ends[ends.size() - 2];
    return lo == (int) cost.size() && (ends.size() < 2 || last_start <= last_from);
}

}   // namespace

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += !ok;
    };
    const Bytes ten(10, 1);
    check(split_stages(ten, {12, 12}, 2, 9) == Ends{10}, "one card that holds the model: no split");
    check(fill_stages(ten, {8, 8}, 0, 9) == Ends({8, 10}), "fill_stages: the first card full, the rest on the last");
    check(split_stages(ten, {8, 8}, 0, 9) == Ends({5, 10}), "two cards of the same room: half each");
    check(split_stages(Bytes(12, 1), {11, 6}, 0, 11) == Ends({8, 12}), "each card's share by its room: 11 to 6");
    check(split_stages(ten, {10, 10}, 2, 9) == Ends({6, 10}), "the last card's embedding counted in its share");
    check(split_stages(ten, {8, 4, 8}, 0, 9) == Ends({7, 10}), "the fewest cards: two of three, spread by room");
    check(split_stages(ten, {8, 8}, 0, 3) == Ends({3, 10}), "the drafter's layers from 3 on the last card");
    check(split_stages(ten, {4, 4}, 0, 9).empty() && fill_stages(ten, {4, 4}, 0, 9).empty(),
          "cards that do not hold the layers: none");
    check(split_stages(ten, {0, 12}, 0, 9).empty(), "a first card that holds no layer: none");

    // the facts both plans size a split by: six layers, a full one in three, 2 K/V heads of 256 (full) and 128 wide
    lamina::gemma4::Geometry g;
    g.n_layers = g.n_kv_layers = 6;
    g.swa = {1, 1, 0, 1, 1, 0};
    g.n_head_kv.assign(6, 2);
    g.dim_full = 256;
    g.dim_swa = 128;
    g.n_swa = 512;
    const int64_t ring = 512 + lamina::gemma4::sizes::kMaxT;
    check(lamina::gemma4::ring_cells(g) == ring, "a window layer's ring: its window and a window's rows");
    check(lamina::gemma4::cell_bytes(g, 2) == 2 * 2 * 256 * 2 &&
              lamina::gemma4::cell_bytes(g, 0) == 2 * 2 * 128 * 2 * ring,
          "a full layer's K and V a cell, a window layer's over its ring");
    check(lamina::gemma4::last_card_from(g, true) == 4 && lamina::gemma4::last_card_from(g, false) == 5,
          "the last card: from the drafter's layers with one, else the last layer");
    check(!lamina::gemma4::one_card(g), "a model without per-layer inputs or shared cells splits");
    g.n_kv_layers = 4;   // (E2B's and E4B's last layers read others' cells)
    check(lamina::gemma4::one_card(g) && lamina::gemma4::cell_bytes(g, 4) == 0,
          "shared cells: one card, no cells of the readers' own");
    std::string err;
    check(lamina::gemma4::counted_stages({2, 4}, 2, 6, 4, err) == Ends({2, 6}) && err.empty(), "--layer-split 2,4");
    check(lamina::gemma4::counted_stages({5, 1}, 2, 6, 4, err).empty() && !err.empty(),
          "--layer-split: the drafter's layers off the last card refused");
    err.clear();
    check(lamina::gemma4::counted_stages({2, 3}, 2, 6, 5, err).empty() && !err.empty(), "--layer-split: 5 of 6 layers");
    err.clear();
    check(lamina::gemma4::counted_stages({6}, 2, 6, 5, err).empty() && !err.empty(), "--layer-split: a count short");

    // random layers and rooms: the spread on fill_stages' cards, within each card's room
    std::mt19937 rng(7);
    int spread = 0, cases = 0;
    bool same_cards = true, within = true;
    for (int k = 0; k < 20000; ++k) {
        const int nl = 2 + (int) (rng() % 40), cards = 1 + (int) (rng() % 4);
        Bytes cost((size_t) nl), room((size_t) cards);
        uint64_t total = 0;
        for (uint64_t& c : cost) total += c = 1 + rng() % 100;
        for (uint64_t& r : room) r = rng() % (2 * total / (uint64_t) cards + 1);
        const uint64_t last = rng() % 50;
        const int last_from = (int) (rng() % (uint64_t) nl);
        const Ends filled = fill_stages(cost, room, last, last_from), ends = split_stages(cost, room, last, last_from);
        if (filled.empty()) {
            same_cards = same_cards && ends.empty();
            continue;
        }
        ++cases;
        spread += ends != filled;
        same_cards = same_cards && ends.size() == filled.size();
        within = within && fits(filled, cost, room, last, last_from) && fits(ends, cost, room, last, last_from);
    }
    std::printf("random: %d splits, %d spread past fill_stages' ends\n", cases, spread);
    check(same_cards, "random: split_stages on fill_stages' cards, none where it finds none");
    check(within, "random: every card within its room, the drafter's layers on the last");
    // the engine's sizing: a prompt chunk's rows doubled while every card holds them, the context in whole chunks
    {
        const auto bytes = [](int t) { return (uint64_t) t * 100; };
        check(lamina::gemma4::grown_rows(1024, 4096, {500000, 900000}, {50000, 100000}, bytes) == 4096, "rows: room");
        check(lamina::gemma4::grown_rows(1024, 4096, {500000, 300000}, {50000, 100000}, bytes) == 1024,
              "rows: a card short of 2,048");
        check(lamina::gemma4::grown_rows(1024, 8192, {500000, 900000}, {50000, 100000}, bytes) == 4096,
              "rows: 8,192 past the first card");
        check(lamina::gemma4::grown_rows(1024, 1024, {1, 1}, {0, 0}, bytes) == 1024, "rows: no doubling asked");
        int short_card = 0;
        check(lamina::gemma4::context_cells(131072, 256, {10000, 20000}, {1000, 2000}, {100, 200}, short_card) ==
                      90 * 256 &&
                  short_card == -1,
              "context: the smaller card's chunks");
        check(lamina::gemma4::context_cells(4096, 256, {10000}, {1000}, {100}, short_card) == 4096 && short_card == -1,
              "context: the trained context");
        check(lamina::gemma4::context_cells(131072, 256, {10000, 2000}, {1000, 2000}, {100, 200}, short_card) == 0 &&
                  short_card == 1,
              "context: a card without room");
    }
    std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
