// include/lamina/spec/accept_drafts.hpp - a drafted window's picks held against its drafts: the drafts the model's own
// picks confirm, kept in order, and the token after them (the engine paths' verify windows).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::spec {

/// What a window kept: its drafts kept, the token after them, and whether `keep` stopped it (next then -1)
struct Accepted {
    int kept = 0;
    int32_t next = -1;
    bool stopped = false;
};

/// A window of rows [x, drafts...] and `picks`, the token each row's logits give (drafts.size() + 1 of them; a
/// non-finite row's -1 matches no draft): draft k is kept while it is row k's pick, each kept one passed to
/// `keep(token, k)`, which stops the window by returning false; `next` is the first pick that is no draft (the last
/// row's when every draft is kept)
template <class Keep> Accepted accept_drafts(const int32_t* picks, const std::vector<int32_t>& drafts, Keep&& keep) {
    Accepted a;
    for (size_t k = 0; k <= drafts.size(); ++k) {
        const int32_t t = picks[k];
        if (k == drafts.size() || t != drafts[k]) {
            a.next = t;
            break;
        }
        ++a.kept;
        if (!keep(t, (int) k)) {
            a.stopped = true;
            break;
        }
    }
    return a;
}

}   // namespace lamina::spec
