// include/lamina/program/sampling.hpp - a request's sampling keys (GEN ... temperature= top_p= bias= ...) as the engine
// paths read them, the seed its draws start from, the device sampler's chain they make (lamina/kernels/sampler.hpp:
// llama.cpp's order), and the id lists of the paths' command lines and requests.  The paths sample their head's rows
// on the GPU (head_sampler.hpp; Flash-Next's verifier after its graph).
#pragma once

#include "lamina/kernels/sampler.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace lamina::program {

/// A reference run's greedy pick from a row of logits on the host: the first of its largest values (NaN never taken),
/// -1 where none is above -inf (a non-finite row)
inline int argmax_row(const std::vector<float>& lg) {
    int best = -1;
    float bv = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < lg.size(); ++i)
        if (lg[i] > bv) {
            bv = lg[i];
            best = (int) i;
        }
    return best;
}

/// The seed a request's draws start from: its own, or the clock's when it gave none (0), so an unseeded sampled
/// request sent again draws another text.  Every path's rule.
inline unsigned long long draw_seed(unsigned long long seed) {
    return seed != 0 ? seed : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
}

/// The penalties' window at most: the history a row's pick counts (the device holds that many tokens a row)
constexpr int kPenaltyWindow = 4096;

/// A token's logit_bias: added to its logit before the penalties and filters; -inf bans it
using TokenBias = std::pair<int32_t, float>;

/// The bias key's value, "<id>:<bias>,...": ids decimal in [0, 2^31), biases finite or -inf.  False (out cleared) for
/// anything else, an empty list among it.
inline bool parse_bias(const char* s, std::vector<TokenBias>& out) {
    out.clear();
    for (;;) {   // an entry, then the end or a comma and the next one
        const char* colon = std::strchr(s, ':');
        int32_t id = 0;
        const std::from_chars_result r = colon != nullptr ? std::from_chars(s, colon, id) : std::from_chars_result{};
        char* e = nullptr;
        const float b = colon != nullptr ? std::strtof(colon + 1, &e) : 0.f;
        if (colon == nullptr || r.ec != std::errc{} || r.ptr != colon || id < 0 || e == colon + 1 ||
            (*e != ',' && *e != '\0') || std::isnan(b) || b == std::numeric_limits<float>::infinity()) {
            out.clear();
            return false;
        }
        out.emplace_back(id, b);
        if (*e == '\0') return true;
        s = e + 1;
    }
}

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;   // 0: none given (draw_seed: the clock's)
    std::vector<TokenBias> bias;   // logit_bias (bias=), the request's tokens in its order
    bool bias_bad = false;         // a bias= value parse_bias refused
    /// a request's key=value: true when it is one of the sampler's
    bool set(const std::string& key, const char* v) {
        if (key == "temperature") temperature = std::strtof(v, nullptr);
        else if (key == "top_p") top_p = std::strtof(v, nullptr);
        else if (key == "top_k") top_k = std::atoi(v);
        else if (key == "min_p") min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") last_n = std::atoi(v);
        else if (key == "penalty_repeat") repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") present = std::strtof(v, nullptr);
        else if (key == "seed") seed = std::strtoull(v, nullptr, 10);
        else if (key == "bias") bias_bad = !parse_bias(v, bias);
        else return false;
        return true;
    }
};

/// A request's bias against a vocabulary of n_vocab: "" or what is wrong with it - a value parse_bias refused, a token
/// outside the vocabulary or given twice, every token banned
inline std::string bias_problem(const Sampling& q, int64_t n_vocab) {
    if (q.bias_bad) return "bad request: logit_bias";
    std::vector<int32_t> ids;
    int64_t bans = 0;
    for (const TokenBias& b : q.bias) {
        if (b.first >= n_vocab) return "a logit_bias token is outside the vocabulary";
        ids.push_back(b.first);
        bans += b.second == -std::numeric_limits<float>::infinity();
    }
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) return "a logit_bias token is given twice";
    if (bans > 0 && bans == n_vocab) return "logit_bias bans every token";
    return "";
}

/// A request's keys as the device sampler's chain, every path's one rule: greedy at a temperature of 0 or below; top_k
/// as given (the chain keeps 1 to 64 candidates: 0 or more than 64 keep 64); min_p within 0 .. 1; the penalties counted
/// over the last penalty_last_n tokens (kPenaltyWindow at most) where one of them is set and the window is above 0
/// (llama.cpp's sampler takes a window below 1 as none); the seed draw_seed's.  The bias is the path's to add: a device
/// row (head_sampler.hpp's BiasRow) in logit_bias.
inline lamina::kernels::SamplerParams sampler_params(const Sampling& q) {
    lamina::kernels::SamplerParams p;
    p.greedy = q.temperature <= 0.f;
    p.temperature = q.temperature;
    p.top_k = q.top_k;
    p.top_p = q.top_p;
    p.min_p = std::clamp(q.min_p, 0.f, 1.f);
    const bool pen = q.repeat != 1.f || q.freq != 0.f || q.present != 0.f;
    p.penalty_last_n = pen && q.last_n > 0 ? std::min(q.last_n, kPenaltyWindow) : 0;
    p.penalty_repeat = q.repeat;
    p.penalty_freq = q.freq;
    p.penalty_present = q.present;
    p.seed = draw_seed(q.seed);
    return p;
}

/// A request's ids, strictly: decimal integers in [0, 2^31) separated by commas or spaces; anything else, a value out
/// of that range or no id at all refuses them (false, why in `err`)
inline bool parse_id_list(const char* s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    auto sep = [](char c) { return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (*s) {
        while (*s && sep(*s)) ++s;
        if (!*s) break;
        const char* e = s;
        while (*e && !sep(*e)) ++e;
        int32_t id = 0;
        const std::from_chars_result r = std::from_chars(s, e, id);
        if (r.ec != std::errc{} || r.ptr != e || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
        s = e;
    }
    if (out.empty()) {
        err = "token list was empty";
        return false;
    }
    return true;
}

/// The penalties' history of a prompt: its text's ids, not a picture's cells (their ids negative), as llama.cpp's
/// sampler counts them
inline std::vector<int32_t> penalty_history(const std::vector<int32_t>& ids) {
    std::vector<int32_t> hist;
    for (const int32_t t : ids)
        if (t >= 0) hist.push_back(t);
    return hist;
}

/// "1,2,3" (or space-separated) -> ids, up to the first character that is not part of the list (the GPU lists the
/// family switch writes)
inline std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ' || *s == '\n' || *s == '\r') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

}   // namespace lamina::program
