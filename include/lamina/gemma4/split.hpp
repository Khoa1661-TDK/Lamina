// include/lamina/gemma4/split.hpp - Gemma 4's layer split over GPUs: the fewest cards that hold the layers, each
// card's share in proportion to its room (the engine's plan, src/gemma4/gemma4_load.cpp, and lamina check's,
// src/server/model_config.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace lamina::gemma4 {

/// The stages' ends (the layer after each card's last) on the fewest of the cards, in order, whose room (bytes) holds
/// the layers, layer l taking cost[l]: each card but the last filled in turn while a layer remains for every card
/// after it, the last taking the rest, `last` bytes besides and at least the layers from `last_from` (those whose
/// cells the drafter reads).  Empty: they do not hold them.  (A card filled to its room reads most of a token's
/// weights: the 31B's Q8_0 over three cards decoded 21.0 tok/s so, 23.9 spread by split_stages.)
inline std::vector<int> fill_stages(const std::vector<uint64_t>& cost, const std::vector<uint64_t>& room, uint64_t last,
                                    int last_from) {
    const int nl = (int) cost.size();
    const int last_start = std::min(last_from, nl - 1);   // the last card's first layer, at the latest
    for (size_t n = 1; n <= room.size() && (int) n <= nl; ++n) {
        std::vector<int> ends;
        int l = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            const int most = last_start - (int) (n - 2 - i);   // (a layer left for each card before the last)
            uint64_t used = 0;
            const int first = l;
            while (l < most && used + cost[(size_t) l] <= room[i]) used += cost[(size_t) l++];
            if (l == first) return {};   // a card that holds no layer: more cards do not help
            ends.push_back(l);
        }
        uint64_t need = last;
        for (int k = l; k < nl; ++k) need += cost[(size_t) k];
        if (need <= room[n - 1]) {
            ends.push_back(nl);
            return ends;
        }
    }
    return {};
}

/// fill_stages' cards, each card's bytes (the last's `last` among them) in proportion to its room, a layer on the card
/// where most of it falls; fill_stages' ends where the layers' sizes do not allow it
inline std::vector<int> split_stages(const std::vector<uint64_t>& cost, const std::vector<uint64_t>& room,
                                     uint64_t last, int last_from) {
    const std::vector<int> filled = fill_stages(cost, room, last, last_from);
    const size_t n = filled.size();
    if (n < 2) return filled;
    const int nl = (int) cost.size();
    const int last_start = std::min(last_from, nl - 1);
    double total = (double) last, rooms = 0;
    for (const uint64_t c : cost) total += (double) c;
    for (size_t i = 0; i < n; ++i) rooms += (double) room[i];
    std::vector<int> ends;
    int l = 0;
    double done = 0, room_before = 0;
    for (size_t i = 0; i + 1 < n; ++i) {
        room_before += (double) room[i];
        const double target = total * room_before / rooms;   // the bytes the cards up to this one take
        const int most = last_start - (int) (n - 2 - i);
        const int first = l;
        uint64_t used = 0;
        while (l < most && used + cost[(size_t) l] <= room[i] &&
               (l == first || done + (double) cost[(size_t) l] / 2 <= target)) {
            used += cost[(size_t) l];
            done += (double) cost[(size_t) l++];
        }
        if (l == first) return filled;
        ends.push_back(l);
    }
    uint64_t need = last;
    for (int k = l; k < nl; ++k) need += cost[(size_t) k];
    if (need > room[n - 1]) return filled;
    ends.push_back(nl);
    return ends;
}

}   // namespace lamina::gemma4
