#include "service.hpp"

#include "family.hpp"
#include "images.hpp"
#include "keepawake.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/platform/units.hpp"
#include "log.hpp"
#include "params.hpp"
#include "prometheus.hpp"
#include "telemetry.hpp"
#include "unicode.hpp"   // code point classes and lower case (the loop check's words)
#include "vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <unordered_map>

namespace lamina {

double now_s() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

double mono_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

namespace {

/// Python's repr of a str, as the log lines quote text
std::string py_repr_str(const std::string& s) {
    const bool dq = s.find('\'') != std::string::npos && s.find('"') == std::string::npos;
    const char q = dq ? '"' : '\'';
    std::string out(1, q);
    char buf[16];
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        const uint32_t c = utf8_at(s, i, &n);
        if (c == '\\') out += "\\\\";
        else if (c == (uint32_t) q) out += std::string("\\") + q;
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7F) {
            std::snprintf(buf, sizeof buf, "\\x%02x", c);
            out += buf;
        } else {
            out.append(s, i, n);
        }
        i += n;
    }
    return out + q;
}

std::string py_list_repr(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) out += (i ? ", " : "") + py_repr_str(items[i]);
    return out + "]";
}

const std::map<std::string, std::string> kEffortText = {
    {"low", "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
            "without unnecessary elaboration."},
    {"medium", "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary elaboration."},
    // the template's own xhigh sentence, which the loop recovery swaps for the low one
    {"xhigh", "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
              "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final "
              "answer."}};

}   // namespace

// ---------------------------------------------------------------------------------------------- helpers
std::vector<std::string> stop_strings(const json& req) {
    json stop;
    if (!jget(req, "stop").is_null()) {
        stop = req["stop"];
        if (stop.is_string()) stop = json::array({stop});
        bool ok = stop.is_array();
        if (ok)
            for (const auto& x : stop) ok = ok && x.is_string();
        if (!ok) throw RequestError("stop must be a string or a list of strings");
        if (stop.size() > 4) throw RequestError("stop takes at most 4 strings");
    } else if (!jget(req, "stop_sequences").is_null()) {
        stop = req["stop_sequences"];
        bool ok = stop.is_array();
        if (ok)
            for (const auto& x : stop) ok = ok && x.is_string();
        if (!ok) throw RequestError("stop_sequences must be a list of strings");
    } else {
        return {};
    }
    std::vector<std::string> out;
    for (const auto& x : stop)
        if (!x.get_ref<const std::string&>().empty()) out.push_back(x.get<std::string>());
    return out;
}

std::string StopMatcher::push(const std::string& text) {
    if (hit.has_value()) return "";
    const std::string buf = held_ + text;
    std::optional<std::pair<size_t, std::string>> first;
    for (const auto& s : stops_) {
        const size_t i = buf.find(s);
        if (i != std::string::npos && (!first || i < first->first)) first = std::make_pair(i, s);
    }
    if (first) {
        held_.clear();
        hit = first->second;
        return buf.substr(0, first->first);
    }
    size_t keep = 0;   // the longest end of buf that a stop string starts with
    for (const auto& s : stops_)
        for (size_t k = std::min(s.size() - 1, buf.size()); k > keep; --k)
            if (ends_with(buf, std::string_view(s).substr(0, k))) {
                keep = k;
                break;
            }
    held_ = keep ? buf.substr(buf.size() - keep) : "";
    return buf.substr(0, buf.size() - keep);
}

std::string StopMatcher::flush() {
    std::string h;
    h.swap(held_);
    return h;
}

void check_request_sampling(json& req) {
    if (req.is_object()) {   // #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
        if (!jget(req, "repeat_penalty").is_null() && jget(req, "repetition_penalty").is_null())
            req["repetition_penalty"] = req["repeat_penalty"];
        const json& rl = jget(req, "repeat_last_n");
        if (jget(req, "penalty_last_n").is_null() && is_int(rl)) req["penalty_last_n"] = rl;
    }
    for (const SettingRule& rule : kSamplingRules) {
        const char* key = rule.key.c_str();
        const bool integer = rule.integer;
        const json value = jget(req, key);
        if (value.is_null()) continue;
        const std::string what = std::string(key) + ": " + (integer ? "an integer" : "a number");
        if (value.is_string() && !strip(value.get_ref<const std::string&>()).empty()) {
            // some clients send numbers as strings: read and used
            const std::string s(strip(value.get<std::string>()));
            char* end = nullptr;
            const double num = std::strtod(s.c_str(), &end);
            if (end == s.c_str() || *end != '\0' || std::isnan(num) || std::isinf(num)) throw RequestError(what);
            const bool whole = num == std::floor(num) && num >= -kTwoPow63 && num < kTwoPow63;
            if (integer) {
                if (!whole) throw RequestError(what);
                req[key] = (int64_t) num;
            } else {
                bool int_text = !s.empty();
                for (size_t i = (s[0] == '+' || s[0] == '-') ? 1 : 0; i < s.size(); ++i)
                    int_text = int_text && std::isdigit((unsigned char) s[i]);
                req[key] = int_text && whole ? json((int64_t) num) : json(num);
            }
        } else if (value.is_boolean() || !(integer ? value.is_number_integer() : value.is_number())) {
            throw RequestError(what);
        }
        // the setting's one range (the sampler divides the repeated tokens' logits by repetition_penalty: 0 made them
        // infinite)
        if (!setting_ok(rule, req[key])) throw RequestError(std::string(key) + ": " + rule.says);
    }
}

json clean_shared_defaults(const json& d) {
    if (d.is_null()) return json::object();
    if (!d.is_object()) throw RequestError("defaults must be an object");
    json out = json::object();
    for (auto it = d.begin(); it != d.end(); ++it) {
        const std::string& key = it.key();
        json value = it.value();
        if (value.is_null() || (value.is_string() && value.get_ref<const std::string&>().empty())) continue;
        const bool number = value.is_number();
        const double v = number ? value.get<double>() : 0.0;
        if (key == "reasoning_effort") {
            const std::string e = value.is_string() ? value.get<std::string>() : "";
            if (e != "none" && e != "low" && e != "medium" && e != "high")
                throw RequestError("reasoning_effort: none, low, medium or high");
        } else if (const SettingRule* rule = setting_rule(key); rule != nullptr && rule->shared) {
            if (!setting_ok(*rule, value)) throw RequestError(key + ": " + rule->says);
            value = rule->integer ? json(clamp_i64(v)) : json(v);
        } else if (key == "max_tokens") {
            if (!number || v != std::floor(v) || v <= 0) throw RequestError(key + ": a positive integer");
            value = (int64_t) v;
        } else {
            throw RequestError("unknown setting '" + key + "'");
        }
        out[key] = value;
    }
    return out;
}

json sampling_defaults_from_config(const json& cfg) {
    json out = json::object();
    json block = jget(cfg, "sampling").is_object() ? cfg["sampling"] : json::object();
    for (const auto& [alias, canon] : {std::pair<const char*, const char*>{"repeat_penalty", "repetition_penalty"},
                                       {"repeat_last_n", "penalty_last_n"}}) {
        if (!jget(block, alias).is_null()) {
            if (!jget(block, canon).is_null())
                throw std::runtime_error(std::string("config sampling: both '") + alias + "' and '" + canon +
                                         "' are set; they are the same setting, keep one");
            block[canon] = block[alias];
            block.erase(alias);
        }
    }
    for (auto it = block.begin(); it != block.end(); ++it) {
        const std::string& key = it.key();
        const json& value = it.value();
        if (value.is_null()) continue;
        const bool number = value.is_number();
        const double v = number ? value.get<double>() : 0.0;
        const std::string shown = "config sampling." + key + "=" + py_repr_value(value);
        auto bad = [&](const std::string& want) { throw std::runtime_error(shown + ": " + want); };
        if (const SettingRule* rule = sampling_rule(key)) {
            if (!setting_ok(*rule, value)) bad("expected " + rule->says);
            out[key] = rule->integer ? json(clamp_i64(v)) : json(v);
        } else {
            log_line(shown + ": unknown key, ignored");
        }
    }
    return out;
}

json model_card_sampling(const std::string& arch, bool thinking) {
    const FamilyFacts& f = family_facts(arch);
    return thinking ? f.sampling_thinking : f.sampling_plain;
}

std::string default_model_name(const json& cfg, const std::string& arch) {
    if (!jstr(cfg, "model_name").empty()) return jstr(cfg, "model_name");
    return family_facts(arch).served_name;
}

double reasoning_repeat_coverage(const std::string& text) {
    // coverage of the recent words by 12-word passages seen at least three times; #1753: a tail of at most 64
    // repeating characters (one long word cycling a pattern) is full coverage
    constexpr size_t kTailChars = 2048, kTailPeriod = 64, kHistoryWords = 30000, kWidth = 12, kWindow = 2000;
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < text.size();) {
        size_t n = 1;
        cps.push_back(cp_lower(utf8_at(text, i, &n)));
        i += n;
    }
    if (cps.size() >= kTailChars) {
        const std::vector<uint32_t> tail(cps.end() - (ptrdiff_t) kTailChars, cps.end());
        for (size_t p = 1; p <= kTailPeriod; ++p)
            if (std::equal(tail.begin() + (ptrdiff_t) p, tail.end(), tail.begin())) return 1.0;
    }
    // re.findall(r"\w+|[^\w\s]"): runs of word characters, else one character that is not whitespace
    std::vector<std::string> words;
    std::string cur;
    auto word_char = [](uint32_t c) { return c == '_' || (cp_class(c) & (kCpLetter | kCpNumber)) != 0; };
    auto flush = [&] {
        if (!cur.empty()) words.push_back(std::move(cur));
        cur.clear();
    };
    for (const uint32_t c : cps) {
        if (word_char(c)) {
            utf8_append(cur, c);
        } else {
            flush();
            if (!py_isspace(c)) {
                std::string one;
                utf8_append(one, c);
                words.push_back(std::move(one));
            }
        }
    }
    flush();
    if (words.size() > kHistoryWords) words.erase(words.begin(), words.end() - (ptrdiff_t) kHistoryWords);
    if (words.size() < kWindow) return 0.0;
    std::unordered_map<std::string, int32_t> word_id;
    std::vector<int32_t> ids;
    for (const auto& w : words) ids.push_back(word_id.emplace(w, (int32_t) word_id.size()).first->second);
    const size_t ng = ids.size() - kWidth + 1;
    std::unordered_map<std::string, int> counts;
    std::vector<std::string> grams(ng);
    for (size_t i = 0; i < ng; ++i) {
        grams[i].assign((const char*) &ids[i], kWidth * sizeof(int32_t));
        ++counts[grams[i]];
    }
    const size_t start = ids.size() > kWindow ? ids.size() - kWindow : 0;
    std::vector<uint8_t> covered(ids.size(), 0);
    for (size_t i = start; i < ng; ++i)
        if (counts[grams[i]] >= 3)
            for (size_t k = i; k < i + kWidth; ++k) covered[k] = 1;
    size_t c = 0;
    for (size_t k = 0; k < covered.size(); ++k) c += covered[k];
    return (double) c / (double) (ids.size() - start);
}

std::optional<std::vector<int32_t>> focused_recovery_prompt(const Tokenizer& tok, const std::vector<int32_t>& ids,
                                                            const std::vector<int32_t>& generated,
                                                            const ChatTemplate* tpl) {
    // the prompt with the top effort's sentence of the first system message (the template's own at xhigh, high or its
    // default: Qwen4's "Reasoning effort is set to high."; else Flash-Next's xhigh one) replaced by the low one, then
    // every token generated so far: a splice of ids, so the prompt is never decoded and encoded again
    const std::vector<int32_t> end = tok.encode(kImEnd, true);
    if (end.size() != 1) return std::nullopt;
    const auto at = std::find(ids.begin(), ids.end(), end[0]);
    if (at == ids.end()) return std::nullopt;
    const std::vector<int32_t> head(ids.begin(), at);
    if (!starts_with(tok.decode(head), "<|im_start|>system\n")) return std::nullopt;
    auto own = [&](const char* level) { return tpl != nullptr ? tpl->effort_sentence(level) : std::string(); };
    const std::string low = own("low");
    const std::vector<int32_t> neu = tok.encode(low.empty() ? kEffortText.at("low") : low);
    for (const std::string& top : {own("xhigh"), own("high"), own(""), kEffortText.at("xhigh")}) {
        const std::vector<int32_t> old = tok.encode(top);
        for (size_t i = 0; !top.empty() && i + old.size() <= head.size(); ++i)
            if (std::equal(old.begin(), old.end(), head.begin() + (ptrdiff_t) i)) {
                std::vector<int32_t> out(ids.begin(), ids.begin() + (ptrdiff_t) i);
                out.insert(out.end(), neu.begin(), neu.end());
                out.insert(out.end(), ids.begin() + (ptrdiff_t) (i + old.size()), ids.end());
                out.insert(out.end(), generated.begin(), generated.end());
                return out;
            }
    }
    return std::nullopt;
}

std::optional<std::string> held_departure(const Tokenizer& tok, const Held& held, const std::vector<int32_t>& ids,
                                          int64_t reused) {
    // a prompt that leaves what the engine held kReadAgainMin tokens or more after where it resumed: they were read
    // again (the note shows the kBefore tokens before the point, kPieces token pieces of each side)
    constexpr int64_t kReadAgainMin = 256;
    constexpr size_t kBefore = 24, kPieces = 8;
    const size_t plen = held.prompt_len;
    const std::vector<int32_t>& h = held.ids;
    const size_t lim = std::min(h.size(), ids.size());
    size_t m = 0;
    while (m < lim && h[m] == ids[m]) ++m;
    if (m + 1 >= h.size() || (int64_t) m - reused < kReadAgainMin) return std::nullopt;
    const std::string where =
        m >= plen ? std::to_string(m - plen) + " tokens into its reply of " + std::to_string(h.size() - plen)
                  : std::to_string(plen - m) + " before its end";
    auto pieces = [&](const std::vector<int32_t>& v, size_t from) {
        std::vector<std::string> out;
        for (size_t k = from; k < std::min(v.size(), from + kPieces); ++k) out.push_back(tok.decode({v[k]}));
        return py_list_repr(out);
    };
    const std::vector<int32_t> before(h.begin() + (ptrdiff_t) (m > kBefore ? m - kBefore : 0),
                                      h.begin() + (ptrdiff_t) m);
    return "[lamina] prompt cache: this prompt leaves the engine's last request at token " + std::to_string(m) + " (" +
           where + "); it resumed at " + std::to_string(reused) + ", so " + std::to_string((int64_t) m - reused) +
           " tokens were read again. Before: " + py_repr_str(tok.decode(before)) + "; held " + pieces(h, m) +
           "; prompt " + pieces(ids, m);
}

namespace {
json opt(const std::optional<int64_t>& v) { return v ? json(*v) : json(nullptr); }
json opt(const std::optional<double>& v) { return v ? json(*v) : json(nullptr); }
}   // namespace

int64_t prompt_tokens_seen(int64_t prompt_tokens, const DoneFigures& last) {
    if (!last.prompt_read || last.finish != "cancel") return prompt_tokens;
    return std::min(prompt_tokens, last.reused.value_or(0) + *last.prompt_read);
}

json request_timings(int64_t prompt_tokens, int64_t generated, const DoneFigures& last) {
    if (!last.prompt_ms) return nullptr;
    int64_t cache_n = last.reused.value_or(0);
    if (last.prompt_read && last.finish != "cancel")
        cache_n = std::max(cache_n, std::max<int64_t>(0, prompt_tokens - *last.prompt_read));
    const int64_t prompt_n = std::max<int64_t>(0, prompt_tokens - cache_n);
    const double prompt_ms = *last.prompt_ms;
    const double decode_ms = last.decode_ms.value_or(0.0);
    const int64_t decoded = last.generated.value_or(0) ? *last.generated : generated;
    json t = {{"cache_n", cache_n},
              {"prompt_n", prompt_n},
              {"prompt_ms", py_round(prompt_ms, 1)},
              {"prompt_per_token_ms", prompt_n ? json(py_round(prompt_ms / (double) prompt_n, 3)) : json(nullptr)},
              {"prompt_per_second",
               prompt_n && prompt_ms > 0 ? json(py_round(per_second((double) prompt_n, prompt_ms), 1)) : json(nullptr)},
              {"predicted_n", generated},
              {"predicted_ms", py_round(decode_ms, 1)},
              {"predicted_per_token_ms", decoded ? json(py_round(decode_ms / (double) decoded, 3)) : json(nullptr)},
              {"predicted_per_second",
               decoded && decode_ms > 0 ? json(py_round(per_second((double) decoded, decode_ms), 1)) : json(nullptr)}};
    if (last.drafts_offered) {
        t["draft_n"] = *last.drafts_offered;
        t["draft_n_accepted"] = opt(last.drafts_accepted);
    }
    if (truthy(last.expert_tiers)) t["expert_tiers"] = last.expert_tiers;
    return t;
}

DoneFigures request_stats(const std::vector<DoneFigures>& segments) {
    // input and cache accounting at the API request's boundary, the native work summed across continuations
    if (segments.empty()) return {};
    DoneFigures r = segments.back();
    r.reused = segments.front().reused;
    r.prompt_read = segments.front().prompt_read;
    auto sum = [&]<class T>(std::optional<T> DoneFigures::* field) {   // a figure any pass gave, summed in order
        auto& out = r.*field;
        out.reset();
        for (const DoneFigures& s : segments)
            if (const auto& v = s.*field) out = out.value_or(0) + *v;
    };
    sum(&DoneFigures::prompt_ms);
    sum(&DoneFigures::decode_ms);
    sum(&DoneFigures::generated);
    sum(&DoneFigures::drafts_offered);
    sum(&DoneFigures::drafts_accepted);
    sum(&DoneFigures::hits);
    sum(&DoneFigures::lookups);
    sum(&DoneFigures::offloaded);
    sum(&DoneFigures::ram_blobs);
    sum(&DoneFigures::file_blobs);
    sum(&DoneFigures::file_mb);
    std::vector<const json*> tiers;
    for (const DoneFigures& s : segments)
        if (truthy(s.expert_tiers)) tiers.push_back(&s.expert_tiers);
    if (tiers.size() > 1) {
        json t = json::object();
        for (auto it = tiers.back()->begin(); it != tiers.back()->end(); ++it) {
            if (it.key() == "second_empty_slots" || it.key() == "deterministic_adapt") {
                t[it.key()] = it.value();
            } else {
                int64_t total = 0;
                for (const json* x : tiers) total += is_int(jget(*x, it.key())) ? (*x)[it.key()].get<int64_t>() : 0;
                t[it.key()] = total;
            }
        }
        r.expert_tiers = t;
    }
    return r;
}

json hit_rate_of(const DoneFigures& last) {
    return last.lookups.value_or(0) ? json(py_round((double) last.hits.value_or(0) / (double) *last.lookups, 3))
                                    : json(nullptr);
}

json pcie_share_of(const DoneFigures& last) {
    // the lookups the GPU read over PCIe: misses of the expert caches, in the lookups as the hits are
    const int64_t routed = last.lookups.value_or(0);
    return last.offloaded && routed ? json(py_round((double) *last.offloaded / (double) routed, 3)) : json(nullptr);
}

json history_row(const RequestOutcome& o, const DoneFigures& last) {
    json h = {{"id", o.id},
              {"time", o.started},
              {"duration_s", py_round(o.duration_s, 1)},
              {"finish", o.finish},
              {"prompt_tokens", o.prompt_tokens},
              {"reused", opt(last.reused)},
              {"output_tokens", o.output_tokens},
              {"first_engine_token_s", o.first_engine_token_s ? json(*o.first_engine_token_s) : json(nullptr)},
              {"prompt_total", o.prompt_total},
              {"prompt_read", opt(last.prompt_read)},
              {"reasoning_recoveries", o.reasoning_recoveries},
              {"reasoning_repeat_coverage", py_round(o.reasoning_repeat_coverage, 3)},
              {"engine_generated", opt(last.generated)},
              {"prompt_ms", opt(last.prompt_ms)},
              {"decode_ms", opt(last.decode_ms)},
              {"decode_tok_s", o.output_tokens && last.generated.value_or(0) && last.decode_ms.value_or(0.0) > 0
                                   ? json(py_round(per_second((double) *last.generated, *last.decode_ms), 1))
                                   : json(nullptr)},
              {"hit_rate", hit_rate_of(last)},
              {"pcie_share", pcie_share_of(last)},
              {"ram_blobs", opt(last.ram_blobs)},
              {"file_blobs", opt(last.file_blobs)},
              {"file_mb", opt(last.file_mb)},
              {"drafts_offered", opt(last.drafts_offered)},
              {"drafts_accepted", opt(last.drafts_accepted)}};
    if (truthy(last.expert_tiers)) h["expert_tiers"] = last.expert_tiers;
    return h;
}

json LiveStatus::to_json() const {
    json s = {{"busy", cur.busy}, {"queued", queued}};
    auto or_null = [](const auto& v) { return v ? json(*v) : json(nullptr); };
    if (const auto& r = cur.req) {
        s["phase"] = r->phase;
        s["prompt_tokens"] = or_null(r->prompt_tokens);
        s["generated"] = or_null(r->generated);
        s["started"] = r->started;
        s["first_token"] = or_null(r->first_token);
        s["max_tokens"] = or_null(r->max_tokens);
        s["reasoning_recoveries"] = r->reasoning_recoveries;
        s["thinking_budget"] = or_null(r->thinking_budget);
    }
    if (const auto& a = cur.answer) {
        s["tool"] = or_null(a->tool);
        s["tail"] = a->tail;
    }
    return s;
}

void Totals::add(int64_t seen, int64_t n, const DoneFigures& last) {
    requests += 1;
    prompt_tokens += seen;
    reused += last.reused.value_or(0);
    output_tokens += n;
    prompt_ms += last.prompt_ms.value_or(0.0);
    decode_ms += last.decode_ms.value_or(0.0);
    drafts_offered += last.drafts_offered.value_or(0);
    drafts_accepted += last.drafts_accepted.value_or(0);
}

json Totals::to_json() const {
    json t = {{"since", since},
              {"requests", requests},
              {"prompt_tokens", prompt_tokens},
              {"reused", reused},
              {"output_tokens", output_tokens},
              {"prompt_ms", prompt_ms},
              {"decode_ms", decode_ms},
              {"drafts_offered", drafts_offered},
              {"drafts_accepted", drafts_accepted}};
    if (tool_calls_from_reasoning) t["tool_calls_from_reasoning"] = *tool_calls_from_reasoning;
    return t;
}

namespace {
constexpr int kVramPollMs = 500;          // the start's wait for the VRAM another program gives back
constexpr int kUnloadPollMs = 250;        // an unload's wait for the turn, the idle unload's step
constexpr double kIdleCheckMaxS = 30.0;   // the idle unload looks at least this often
constexpr size_t kRecentRequests = 12;    // /metrics' requests (all with ?all=1)
constexpr size_t kRateSamples = 32;       // the live rate's token times
constexpr size_t kTailBytes = 600;        // the live answer's end the Monitor shows
}   // namespace

// ---------------------------------------------------------------------------------------------- Service
thread_local json* Service::trace = nullptr;

Service::Service(std::shared_ptr<Engine> engine_, const Tokenizer& tok_, std::shared_ptr<ChatTemplate> tpl_,
                 std::string model_, std::shared_ptr<Vision> vision_, json sampling_defaults_, bool fit_max_tokens_)
    : fit_max_tokens(fit_max_tokens_), engine(std::move(engine_)), tok(tok_), tpl(std::move(tpl_)),
      model(std::move(model_)), vision(std::move(vision_)), sampling_defaults_(std::move(sampling_defaults_)) {
    literals = literal_tags(tok.control_tokens());
    // the turn's end: the GGUF's eos and eot, and the chat form's markers where they are one token of this vocabulary
    for (const std::string_view s : tok.form.stop_texts())
        if (const std::vector<int32_t> t = tok.encode(s, true); t.size() == 1) stop_ids.insert(t[0]);
    for (const char* k : {"eos", "eot"})
        if (const auto e = tok.special_ids.find(k); e != tok.special_ids.end() && e->second >= 0)
            stop_ids.insert((int32_t) e->second);
    prompts = std::make_unique<PromptEncoder>(tok);
    started_at = now_s();
    instance_id = random_hex(32);
    totals.since = started_at;
    opt.host_names = {"localhost", "127.0.0.1", "::1"};
}

Service::~Service() {
    if (telemetry != nullptr) telemetry->close();   // its extra() reads this Service
    stopping_ = true;
    if (idle_thread_.joinable()) idle_thread_.join();
}

bool Service::loaded() { return engine->alive(); }

std::optional<int64_t> Service::admission_limit() {
    if (!opt.max_queue) return std::nullopt;
    return std::max(1, engine->batch()) + *opt.max_queue;
}

std::optional<bool> Service::reserve_inference() {
    std::lock_guard<std::mutex> lk(status_mu);
    if (draining) return std::nullopt;
    const auto limit = admission_limit();
    if (limit && admission_reserved >= *limit) return false;
    ++admission_reserved;
    return true;
}

void Service::release_inference() {
    std::lock_guard<std::mutex> lk(status_mu);
    --admission_reserved;
    admission_changed.notify_all();
}

int64_t Service::begin_drain() {
    // new inference is refused from here on; -> the calls still to drain
    std::lock_guard<std::mutex> lk(status_mu);
    draining = true;
    admission_changed.notify_all();
    return admission_reserved;
}

int64_t Service::wait_for_drain(double timeout_s) {
    std::unique_lock<std::mutex> lk(status_mu);
    admission_changed.wait_for(lk, std::chrono::duration<double>(std::max(0.0, timeout_s)),
                               [&] { return admission_reserved == 0; });
    return admission_reserved;
}

int64_t Service::cancel_owned_requests() {
    // only the requests this server admitted, never other GPU work
    std::vector<Cancel*> active;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        active.assign(active_cancels.begin(), active_cancels.end());
    }
    for (Cancel* c : active) c->set();
    return (int64_t) active.size();
}

void Service::set_aliases(const json& value) {
    // #297: the config's aliases, a list of names (or one comma-separated string), like llama-server's --alias
    std::vector<std::string> items;
    if (value.is_string()) {
        items = split(value.get<std::string>(), ",");
    } else if (value.is_array() &&
               std::all_of(value.begin(), value.end(), [](const json& x) { return x.is_string(); })) {
        for (const auto& x : value) items.push_back(x.get<std::string>());
    } else if (!value.is_null()) {
        throw std::invalid_argument("aliases=" + py_repr_value(value) + ": expected a list of model names");
    }
    std::vector<std::string> out;
    for (const auto& raw : items) {
        const std::string x(strip(raw));
        if (!x.empty() && x != model && std::find(out.begin(), out.end(), x) == out.end()) out.push_back(x);
    }
    std::lock_guard<std::mutex> lk(live_mu_);
    aliases_ = std::move(out);
}

// ---- LoRA adapters: the engine's (its ADAPTER lines, INFO "adapters"), llama.cpp's API over them
json Service::lora_sync() {
    // (lora_mu_ held) a list other than the last one (the engine started with other adapters): their start's scales
    const json now = jget(engine->info(), "adapters");
    const json list = now.is_array() ? now : json::array();
    if (list != lora_list_) {
        lora_list_ = list;
        lora_scales_.clear();
        for (const auto& a : list)
            lora_scales_.push_back(jget(a, "scale").is_number() ? a["scale"].get<double>() : 0.0);
    }
    return lora_list_;
}

namespace {
/// [{"id": N, "scale": X}, ...] -> every adapter's scale, the ones left out 0 (llama.cpp's); RequestError otherwise
std::vector<double> lora_entries(const json& v, size_t n, const std::string& what) {
    if (n == 0) throw RequestError(what + ": this model runs without LoRA adapters (--lora)");
    if (!v.is_array()) throw RequestError(what + ": a list of {\"id\": N, \"scale\": X}");
    std::vector<double> out(n, 0.0);
    for (const auto& e : v) {
        const json& id = jget(e, "id");
        const json& sc = jget(e, "scale");
        if (!e.is_object() || !is_int(id) || id.get<int64_t>() < 0 || id.get<int64_t>() >= (int64_t) n)
            throw RequestError(what + ": each entry an \"id\" from 0 to " + std::to_string(n - 1));
        if (!sc.is_number() || !std::isfinite(sc.get<double>()))
            throw RequestError(what + ": each entry a number as its \"scale\"");
        out[(size_t) id.get<int64_t>()] = sc.get<double>();
    }
    return out;
}
}   // namespace

json Service::lora_adapters() {
    std::lock_guard<std::mutex> lk(lora_mu_);
    const json list = lora_sync();
    json out = json::array();
    for (size_t i = 0; i < list.size(); ++i)
        out.push_back({{"id", (int64_t) i},
                       {"path", jget(list[i], "path")},
                       {"scale", lora_scales_[i]},
                       {"task_name", jstr(list[i], "task_name")},
                       {"prompt_prefix", jstr(list[i], "prompt_prefix")}});
    return out;
}

void Service::set_lora(const json& body) {
    std::lock_guard<std::mutex> lk(lora_mu_);
    lora_scales_ = lora_entries(body, lora_sync().size(), "lora-adapters");
}

void Service::check_lora(const json& req) {
    const json& v = jget(req, "lora");
    const json named = v.is_null() ? jget(lora_models_now(), jstr(req, "model")) : json();
    if ((v.is_null() && named.is_null()) || !engine->alive()) return;   // (an engine still to start: when it runs)
    std::lock_guard<std::mutex> lk(lora_mu_);
    (void) lora_entries(v.is_null() ? named : v, lora_sync().size(),
                        v.is_null() ? "lora_models." + jstr(req, "model") : "lora");
}

std::vector<double> Service::lora_for(const json& req) {
    const json named = jget(lora_models_now(), jstr(req, "model"));   // the request's model name's adapters, if any
    std::lock_guard<std::mutex> lk(lora_mu_);
    const json list = lora_sync();
    const json& v = jget(req, "lora");
    if (list.empty()) {
        if (!v.is_null()) (void) lora_entries(v, 0, "lora");
        return {};
    }
    if (!v.is_null()) return lora_entries(v, list.size(), "lora");
    if (!named.is_null()) return lora_entries(named, list.size(), "lora_models." + jstr(req, "model"));
    return lora_scales_;
}

void Service::set_lora_models(const json& value) {
    json out = json::object();
    if (!value.is_null()) {
        if (!value.is_object())
            throw std::invalid_argument("lora_models: an object of model names, each a list of "
                                        "{\"id\": N, \"scale\": X}");
        for (auto it = value.begin(); it != value.end(); ++it) {
            const std::string name(strip(it.key()));
            if (name.empty() || name == model)
                throw std::invalid_argument("lora_models: a name other than the model's own (" + model + ")");
            bool ok = it.value().is_array();
            for (const auto& e : ok ? it.value() : json::array())
                ok = ok && e.is_object() && is_int(jget(e, "id")) && jget(e, "id").get<int64_t>() >= 0 &&
                     jget(e, "scale").is_number();
            if (!ok) throw std::invalid_argument("lora_models." + name + ": a list of {\"id\": N, \"scale\": X}");
            out[name] = it.value();
        }
    }
    std::lock_guard<std::mutex> lk(live_mu_);
    lora_models_ = std::move(out);
}

json Service::lora_models_now() const {
    std::lock_guard<std::mutex> lk(live_mu_);
    return lora_models_;
}

std::vector<std::string> Service::aliases_now() const {
    std::lock_guard<std::mutex> lk(live_mu_);
    return aliases_;
}

void Service::set_reasoning_budget_tokens(json v) {
    std::lock_guard<std::mutex> lk(live_mu_);
    reasoning_budget_tokens_ = std::move(v);
}

json Service::sampling_defaults_now() const {
    std::lock_guard<std::mutex> lk(live_mu_);
    return sampling_defaults_;
}

void Service::apply_setting(const std::string& key, const json& v) {
    if (const auto field = after_prefix(key, "sampling.")) {
        std::lock_guard<std::mutex> lk(live_mu_);
        if (v.is_null()) sampling_defaults_.erase(std::string(*field));
        else sampling_defaults_[std::string(*field)] = v;
    } else if (key == "reasoning_budget_tokens") {
        set_reasoning_budget_tokens(v.is_null() ? json(0) : v);
    } else if (key == "fit_max_tokens") {
        fit_max_tokens = v != false;
    } else if (key == "anthropic_thinking") {
        anthropic_think_unasked = v.is_null() || v == "model";
    } else if (key == "aliases") {
        set_aliases(v);
    } else if (key == "idle_unload_s") {
        idle_unload_s = v.is_number() ? v.get<double>() : 0.0;
        start_idle_unload();
    } else if (key == "engine_silence_s") {
        engine->set_silence_s(v.is_number() ? v.get<double>() : kEngineSilenceDefaultS);
    } else if (key == "api_monitor") {
        api_monitor = v == true;
        if (!api_monitor) {   // the prompts and answers it kept go with it
            std::lock_guard<std::mutex> lk(status_mu);
            api_requests.clear();
        }
    }
}

void Service::note_client_disconnect(Cancel& cancel) {
    cancel.set();   // the client left: its request stops, queued or at its next step
}

std::vector<std::string> Service::model_names() const {
    std::vector<std::string> out{model};
    const std::vector<std::string> a = aliases_now();
    out.insert(out.end(), a.begin(), a.end());
    const json lm = lora_models_now();
    for (auto it = lm.begin(); it != lm.end(); ++it) out.push_back(it.key());
    return out;
}

std::string Service::model_for(const json& req) const {
    // the request's own name when it is an alias (#297) or a LoRA model name, else the model's; other names are still
    // served
    const std::string asked = jstr(req, "model");
    const std::vector<std::string> a = aliases_now();
    return std::find(a.begin(), a.end(), asked) != a.end() || lora_models_now().contains(asked) ? asked : model;
}

int64_t Service::reported_ctx() {
    // the engine's context, or the last one it reported while it restarts (#351)
    const int64_t c = engine->max_context();
    return c > 0 ? c : engine->known_ctx();
}

std::optional<int64_t> Service::reasoning_budget(const json& req) const {
    json value = req.is_object() ? jget(req, "reasoning_budget_tokens") : json(nullptr);
    if (value.is_null()) {
        std::lock_guard<std::mutex> lk(live_mu_);
        value = reasoning_budget_tokens_;
    }
    const SettingRule& rule = *setting_rule("reasoning_budget_tokens");
    if (!setting_ok(rule, value))
        throw RequestError("reasoning_budget_tokens=" + py_repr_value(value) + ": expected " + rule.says);
    if (value.is_number_float()) value = clamp_i64(value.get<double>());
    const int64_t v = value.get<int64_t>();
    return v > 0 ? std::optional<int64_t>(v) : std::nullopt;
}

std::optional<int64_t> Service::free_vram_mib() { return free_vram_mib(opt.gpu_index); }

std::optional<int64_t> Service::free_vram_mib(int index) {
    const int64_t f = Telemetry::free_vram_mib(index);
    return f < 0 ? std::nullopt : std::optional<int64_t>(f);
}

std::string Service::say_died(const std::exception& e) {
    if (const std::string why = engine->given_up(); !why.empty()) {   // (no new engine: its words say so)
        log_line(why);
        return "[lamina] " + why;
    }
    const std::string note = engine->death_note();
    const std::string line =
        "[lamina] " + std::string(e.what()) + ". " + note + " The next request starts the engine again.";
    say(line);
    return line;
}

void Service::ensure_loaded() {
    // start the engine if it is not running (unloaded, or it died), after the before_load hook and the free-VRAM check;
    // the caller holds the turn
    const bool vision_down = vision != nullptr && !vision->alive();
    if (loaded() && !vision_down) return;
    std::string hook_failed;
    if (truthy(opt.before_load)) {
        std::string cmd;
        if (opt.before_load.is_string()) {
            cmd = opt.before_load.get<std::string>();
        } else {
            for (const auto& x : opt.before_load)
                cmd += (cmd.empty() ? "" : " ") + (x.is_string() ? x.get<std::string>() : py_dumps(x));
        }
        log_line("before loading: " + cmd);
        std::string why;
        const int64_t rc = run_command(opt.before_load, opt.before_load_timeout_s, why);
        if (why.empty() && rc != 0) why = "it exited with code " + std::to_string(rc);
        if (!why.empty()) {
            // a failing hook may mean the GPU was not given back; the free VRAM decides (min_free_vram_mib below),
            // "strict" always refuses, "ignore" always loads
            if (opt.before_load_strict && !opt.before_load_ignore_failure) {
                log_line("the before_load command failed (" + why +
                         "); the model stays unloaded and this request "
                         "is answered 503 - try again (before_load_strict)");
                throw GpuBusy("the before_load command failed (" + why +
                                  "): the GPU was not given back, so the model "
                                  "was not loaded; try again in a moment",
                              kGpuBusyRetryS);
            }
            hook_failed = why;
            if (opt.before_load_ignore_failure || !opt.min_free_vram_mib) {
                log_line("the before_load command failed (" + why + "); loading anyway" +
                         (opt.before_load_ignore_failure ? ""
                                                         : " (set min_free_vram_mib to have the free VRAM checked, or "
                                                           "before_load_strict to refuse)"));
            } else {
                log_line("the before_load command failed (" + why + "); checking the free VRAM");
            }
        }
    }
    if (opt.min_free_vram_mib && !(!hook_failed.empty() && opt.before_load_ignore_failure)) {
        auto free = free_vram_mib();
        const double deadline = now_s() + opt.vram_free_wait_s;   // memory another process gave back can take a moment
        while (free && *free < opt.min_free_vram_mib && now_s() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kVramPollMs));
            free = free_vram_mib();
        }
        if (free && *free < opt.min_free_vram_mib) {
            if (!hook_failed.empty() && !opt.before_load_ignore_failure)
                log_line("the before_load command failed (" + hook_failed + ") and only " + std::to_string(*free) +
                         " MiB of VRAM is free (the model needs " + std::to_string(opt.min_free_vram_mib) +
                         "): not loading; 503");
            throw GpuBusy("the GPU is in use by another program: " + std::to_string(*free) +
                              " MiB of VRAM free, the model "
                              "needs " +
                              std::to_string(opt.min_free_vram_mib) +
                              " (min_free_vram_mib) - it stays unloaded until "
                              "that is free" +
                              (hook_failed.empty() ? "" : "; the before_load command failed (" + hook_failed + ")"),
                          kGpuBusyRetryS);
        }
        if (!hook_failed.empty() && !opt.before_load_ignore_failure)
            log_line("the before_load command failed (" + hook_failed + "), but " + std::to_string(free.value_or(0)) +
                     " MiB of VRAM is free: loading");
    }
    bool vision_started = false;
    if (vision != nullptr && !vision->alive()) {
        log_line("starting the vision encoder ...");
        try {
            vision->restart();
        } catch (const std::exception& e) {
            throw EngineDied(std::string("the vision encoder failed to start: ") + e.what());
        }
        vision_started = true;
    }
    if (loaded()) return;
    if (const std::string why = engine->given_up(); !why.empty()) throw EngineGivenUp(why);
    if (engine->unloaded()) {
        log_line("loading the model again (it was unloaded) ...");
    } else {
        log_line("the engine had stopped; starting it again (a minute or two) ...");
    }
    try {
        engine->load();
    } catch (...) {
        if (vision_started) vision->unload();
        throw;
    }
    log_line("the engine is running again");
}

void Service::load() {
    // POST /load and every generation request: start the engine now if it is unloaded (GpuBusy)
    {
        std::lock_guard<std::mutex> lk(status_mu);
        last_request_at = now_s();   // the idle thread must not unload between this and the request's own start
    }
    if (loaded() && !(vision != nullptr && !vision->alive())) return;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        ++status.queued;
    }
    bool counted = true;
    try {
        const Hold held = turn();   // (in the requests' line)
        {
            std::lock_guard<std::mutex> lk(status_mu);
            --status.queued;
        }
        counted = false;
        ensure_loaded();
    } catch (...) {
        if (counted) {
            std::lock_guard<std::mutex> lk(status_mu);
            --status.queued;
        }
        throw;
    }
}

UnloadResult Service::unload(std::optional<double> idle_for) {
    // stop the engine between requests
    const Hold held = try_turn();   // (busy while a request waits for the turn, too)
    if (!held) return UnloadResult::kBusy;
    return unload_held(idle_for, true);
}

// the turn held: the engine stopped unless a request still runs (a batch slot's), is queued (where `queued_busy`), or
// the idle time asked for has not passed
UnloadResult Service::unload_held(std::optional<double> idle_for, bool queued_busy) {
    if (!engine->alive()) return UnloadResult::kNotLoaded;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        if (status.cur.busy || (queued_busy && status.queued)) return UnloadResult::kBusy;
        if (idle_for && now_s() - last_request_at.value_or(started_at) < *idle_for) return UnloadResult::kBusy;
    }
    engine->unload();
    if (vision != nullptr) vision->unload();
    log_line(std::string("model unloaded") + (idle_for ? " after " + std::to_string((int) *idle_for) + " s idle" : "") +
             "; the next request loads it again");
    return UnloadResult::kUnloaded;
}

UnloadResult Service::unload_waiting(double wait_s) {
    // #1997: a running or queued request is waited for (up to wait_s) instead of answering "busy": the unload takes a
    // place in the engine turn's line behind the requests that came before it, and those that come after it wait for
    // it.  (A poll of a free turn lost it to every later request under a steady load, try_turn stepping over no one
    // waiting: busy at the deadline.)
    const double deadline = mono() + std::max(0.0, wait_s);
    Ticket place{engine_turn_, deadline, 0, true, turn_tickets.fetch_add(1), mono_s()};
    const Hold held = engine_turn_.acquire(place).first;
    if (!held) return UnloadResult::kBusy;
    while (true) {   // the turn held: a batch slot's request still running is waited for
        const UnloadResult r = unload_held(std::nullopt, false);
        if (r != UnloadResult::kBusy || mono() >= deadline) return r;
        std::this_thread::sleep_for(std::chrono::milliseconds(kUnloadPollMs));
    }
}

void Service::start_idle_unload() {
    // at the start, and again when the Settings view sets the time: one thread, which reads the time as it goes
    const double idle = idle_unload_s;
    if (idle > 0) log_line("the model unloads after " + std::to_string((int) idle) + " s without requests");
    if (idle <= 0 || idle_thread_.joinable()) return;
    idle_thread_ = std::thread([this] {
        while (!stopping_.load()) {
            const double every = std::max(1.0, std::min(kIdleCheckMaxS, idle_unload_s / 4));
            for (const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(every);
                 !stopping_.load() && std::chrono::steady_clock::now() < until;)
                std::this_thread::sleep_for(std::chrono::milliseconds(kUnloadPollMs));
            if (stopping_.load()) break;
            const double now = idle_unload_s;
            if (now <= 0) continue;   // turned off (0: never)
            try {
                unload(now);
            } catch (const std::exception& e) {
                log_line(std::string("idle unload: ") + e.what());
            }
        }
    });
}

json Service::shared() const {
    std::lock_guard<std::mutex> lk(shared_mu_);
    return shared_;
}

json Service::set_shared(const json& defaults, bool save) {
    // the Chat settings every client gets for what it leaves out; {} / null: clients use their own again
    const json shared = clean_shared_defaults(defaults);
    {
        std::lock_guard<std::mutex> lk(shared_mu_);
        shared_ = shared;
    }
    if (save && !opt.shared_path.empty()) {
        try {
            if (!shared.empty()) {
                std::ofstream f(opt.shared_path, std::ios::binary);
                f << py_dumps(shared, true, false, 1);
            } else {
                std::remove(opt.shared_path.c_str());
            }
        } catch (const std::exception& e) {
            log_line(std::string("could not save the shared settings: ") + e.what());
        }
    }
    return shared;
}

std::string Service::effort_default() const {
    // the thinking level of a request that names none: the shared Chat settings, then the config's (#1641)
    const std::string s = jstr(shared(), "reasoning_effort");
    return !s.empty() ? s : opt.config_effort;
}

json Service::with_shared(const json& req0, const std::string& api) const {
    const std::string effort = effort_default();
    const json shared = this->shared();
    if (shared.empty() && effort.empty()) return req0;
    json req = req0;
    if (shared.contains("max_tokens") && !truthy(jget(req, "max_tokens")) &&
        !truthy(jget(req, "max_completion_tokens")))
        req["max_tokens"] = shared["max_tokens"];
    if (!effort.empty()) {
        if (api == "openai") {
            const json& ctk = jget(req, "chat_template_kwargs");
            const json& re = jget(req, "reasoning_effort");
            if ((re.is_null() || (re.is_string() && re.get_ref<const std::string&>().empty())) &&
                !truthy(jget(req, "reasoning")) && !ctk.contains("enable_thinking") &&
                !ctk.contains("reasoning_effort"))
                req["reasoning_effort"] = effort;
        } else if (!truthy(jget(req, "thinking")) && !truthy(jget(req, "output_config"))) {
            if (effort == "none") req["thinking"] = {{"type", "disabled"}};
            else req["output_config"] = {{"effort", effort}};
        }
    }
    return req;
}

double Service::rate_of(const RequestLive& s, const std::deque<std::pair<double, int64_t>>& rt) {
    if (!s.busy || !s.req || !s.req->first_token) return 0.0;
    const double now = now_s();
    if (!rt.empty()) {
        const auto& newest = rt.back();
        for (const auto& r : rt)
            if (now - r.first <= kRateWindowS) {
                if (newest.first - r.first >= kRateFloorS)
                    return std::max(0.0, (double) (newest.second - r.second) / (newest.first - r.first));
                break;
            }
    }
    return (double) s.req->generated.value_or(0) / std::max(kRateFloorS, now - *s.req->first_token);
}

LiveStatus Service::live_view_locked() const {
    LiveStatus s = status;
    if (!live_reqs_.empty()) s.cur = *live_reqs_.rbegin()->second.first;
    return s;
}

LiveStatus Service::live_view() {
    std::lock_guard<std::mutex> lk(status_mu);
    return live_view_locked();
}

double Service::tok_s() {
    std::lock_guard<std::mutex> lk(status_mu);
    if (!live_reqs_.empty()) {
        double sum = 0;
        for (const auto& [k, v] : live_reqs_) sum += rate_of(*v.first, *v.second);
        return sum;
    }
    return rate_of(status.cur, rate);
}

double Service::tok_s_mean() {
    std::lock_guard<std::mutex> lk(status_mu);
    double sum = 0;
    auto one = [&](const RequestLive& s) {
        if (s.busy && s.req && s.req->first_token)
            sum += (double) s.req->generated.value_or(0) / std::max(kRateFloorS, now_s() - *s.req->first_token);
    };
    if (!live_reqs_.empty())
        for (const auto& [k, v] : live_reqs_) one(*v.first);
    else one(status.cur);
    return sum;
}

json Service::prefill_tok_s_mean() {
    bool reading;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        reading = status.cur.reading();
    }
    if (!reading) return 0.0;
    const double mean = engine->progress().tok_s_mean;
    return mean >= 0 ? json(mean) : json(nullptr);
}

std::shared_ptr<json> Service::begin_request(const std::string& path, const json& req) {
    // #332: a monitor record for this request, or null when the monitor is off (nothing is kept then)
    if (!api_monitor) return nullptr;
    const std::string raw = py_dumps(req, false, false, 2);
    const json& rf = jget(req, "response_format");
    json record = {{"id", random_hex(12)},
                   {"path", path},
                   {"model", truthy(jget(req, "model")) ? req["model"] : json(model)},
                   {"started_at", now_s()},
                   {"state", "queued"},
                   {"stream", truthy(jget(req, "stream"))},
                   {"response_format", rf.is_object() ? jget(rf, "type") : json(nullptr)},
                   {"input", head_chars(raw, kRecordMax)},
                   {"input_truncated", utf8_len(raw) > kRecordMax},
                   {"output", ""},
                   {"reasoning", ""},
                   {"output_truncated", false},
                   {"reasoning_truncated", false},
                   {"queue_s", 0.0},
                   {"load_s", 0.0},
                   {"first_token_s", nullptr},
                   {"_clock", mono_s()}};
    auto kept = std::make_shared<json>(std::move(record));
    std::lock_guard<std::mutex> lk(status_mu);
    api_requests.push_back(kept);
    while (api_requests.size() > kApiMonitorKeep) api_requests.pop_front();
    trace = kept.get();
    return kept;
}

void Service::end_request() { trace = nullptr; }

json Service::request_records(const std::string& request_id) {
    std::lock_guard<std::mutex> lk(status_mu);
    auto visible = [](const json& r, bool all) {
        json out = json::object();
        for (auto it = r.begin(); it != r.end(); ++it) {
            if (starts_with(it.key(), "_")) continue;
            if (!all &&
                (it.key() == "input" || it.key() == "output" || it.key() == "reasoning" || it.key() == "response"))
                continue;
            out[it.key()] = it.value();
        }
        return out;
    };
    if (!request_id.empty()) {
        for (const auto& r : api_requests)
            if (jstr(*r, "id") == request_id) return visible(*r, true);
        return nullptr;
    }
    json out = json::array();
    for (auto it = api_requests.rbegin(); it != api_requests.rend(); ++it) {
        const json& r = **it;
        json v = visible(r, false);
        v["wallclock_s"] =
            r.contains("wallclock_s") ? r["wallclock_s"] : json(py_round(mono_s() - r["_clock"].get<double>(), 3));
        out.push_back(v);
    }
    return out;
}

json Service::metrics(bool all_requests) {
    // GET /metrics: what the Monitor shows - the engine's facts, what it is doing, the last requests, the hardware
    LiveStatus s;
    json hist = json::array(), tot;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        s = status;
        s = live_view_locked();
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            if (!all_requests && hist.size() >= kRecentRequests) break;
            hist.push_back(*it);
        }
        tot = totals.to_json();
    }
    const double now = now_s();
    const bool busy = s.cur.busy;
    const RequestStatus* r = busy && s.cur.req ? &*s.cur.req : nullptr;
    auto or_null = [](const auto& v) { return v ? json(*v) : json(nullptr); };
    const LiveState state = s.cur.reading() ? LiveState::kReading
                            : busy          ? LiveState::kGenerating
                            : !loaded()     ? LiveState::kUnloaded
                                            : LiveState::kIdle;
    const Engine::Progress pr = engine->progress();
    json live = {{"state", live_state_name(state)},
                 {"queued", s.queued},
                 {"phase", r ? json(r->phase) : json(nullptr)},
                 {"prompt_tokens", r ? or_null(r->prompt_tokens) : json(nullptr)},
                 {"prompt_read", nullptr},
                 {"prompt_total", nullptr},
                 {"generated", r ? or_null(r->generated) : json(nullptr)},
                 {"max_tokens", r ? or_null(r->max_tokens) : json(nullptr)},
                 {"elapsed_s", r ? json(py_round(now - r->started, 1)) : json(nullptr)},
                 {"tok_s", state == LiveState::kGenerating ? json(py_round(tok_s(), 1)) : json(nullptr)},
                 {"tok_s_mean", state == LiveState::kGenerating ? json(py_round(tok_s_mean(), 1)) : json(nullptr)},
                 {"prefill_tok_s_mean", busy && pr.tok_s_mean >= 0 ? json(pr.tok_s_mean) : json(nullptr)},
                 {"tok_s_window_s", state == LiveState::kGenerating ? json(kRateWindowS) : json(nullptr)}};
    if (state == LiveState::kReading && pr.read) {
        live["prompt_read"] = pr.read->first;
        live["prompt_total"] = pr.read->second;
    }
    if (const int par = engine->batch()) {
        size_t running;
        {
            std::lock_guard<std::mutex> lk(status_mu);
            running = live_reqs_.size();
        }
        // #465: the requests running together, slot by slot; the ones not in a slot run alone on the solo path or
        // wait their turn
        json slots = engine->slots_view();
        if (!slots.is_array()) slots = json::array();
        const size_t in_slots = (size_t) std::count_if(slots.begin(), slots.end(),
                                                       [](const json& x) { return jstr(x, "state") != kSlotIdle; });
        const auto [waiting, admitting] = engine->admission();
        live["parallel"] = par;
        live["running"] = running;
        live["slots"] = slots;
        live["outside_slots"] = running > in_slots ? running - in_slots : 0;
        live["waiting"] = waiting;
        live["admitting"] = admitting;
        if (running && state == LiveState::kIdle) live["state"] = live_state_name(LiveState::kGenerating);
    }
    if (const json cv = engine->cache_view(); !cv.is_null()) live["cache"] = cv;   // the Conversation cache card
    json eng = {{"model", model}, {"max_context", reported_ctx()}, {"images", vision != nullptr}};
    const json facts = engine->info();
    for (auto it = facts.begin(); it != facts.end(); ++it) eng[it.key()] = it.value();
    const json tel = telemetry != nullptr
                         ? telemetry->snapshot()
                         : json{{"now", json::object()}, {"history", json::object()}, {"static", json::object()}};
    size_t kept;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        kept = history.size();
    }
    return {{"engine", eng},
            {"live", live},
            {"requests", hist},
            {"requests_kept", kept},
            {"totals", tot},
            {"hardware", tel["now"]},
            {"hardware_static", tel["static"]},
            {"history", tel["history"]},
            {"time", now}};
}

std::string Service::prometheus() {
    // GET /metrics/prometheus: the totals and what runs under llama-server's names (llamacpp:*), the drafts and
    // requests as lamina:*; the two throughput gauges over the window between two scrapes, as llama.cpp keeps them
    LiveStatus s;
    Totals t;
    size_t running;
    double d_prompt_n, d_prompt_s, d_pred_n, d_decode_s;
    int64_t prompt_n;
    double prompt_s, decode_s;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        s = status;
        t = totals;
        running = live_reqs_.size() ? live_reqs_.size() : (size_t) s.cur.busy;
        prompt_n = t.prompt_tokens - t.reused;
        prompt_s = t.prompt_ms / 1000;
        decode_s = t.decode_ms / 1000;
        const auto [wpn, wps, wpred, wds] = scrape_bucket;
        scrape_bucket = {prompt_n, prompt_s, t.output_tokens, decode_s};
        d_prompt_n = (double) (prompt_n - wpn);
        d_prompt_s = prompt_s - wps;
        d_pred_n = (double) (t.output_tokens - wpred);
        d_decode_s = decode_s - wds;
    }
    auto num = [](double v) { return py_repr(v); };
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>> rows = {
        {"llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", std::to_string(prompt_n)},
        {"llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
         std::to_string(t.reused)},
        {"llamacpp:prompt_seconds_total", "counter", "Prompt read time", num(prompt_s)},
        {"llamacpp:tokens_predicted_total", "counter", "Tokens generated", std::to_string(t.output_tokens)},
        {"llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", num(decode_s)},
        {"llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
         d_prompt_s > 0 ? num(d_prompt_n / d_prompt_s) : "0"},
        {"llamacpp:predicted_tokens_seconds", "gauge",
         "Average generation throughput in tokens/s, since the last scrape",
         d_decode_s > 0 ? num(d_pred_n / d_decode_s) : "0"},
        {"llamacpp:requests_processing", "gauge", "Requests running", std::to_string(running)},
        {"llamacpp:requests_deferred", "gauge", "Requests waiting their turn", std::to_string(s.queued)},
        {"lamina:requests_total", "counter", "Requests finished", std::to_string(t.requests)},
        {"lamina:drafts_offered_total", "counter", "Speculative draft tokens offered",
         std::to_string(t.drafts_offered)},
        {"lamina:drafts_accepted_total", "counter", "Speculative draft tokens accepted",
         std::to_string(t.drafts_accepted)},
        {"lamina:model_loaded", "gauge", "1 while the model is loaded", loaded() ? "1" : "0"},
    };
    std::string out;
    for (const auto& [name, kind, help, value] : rows) {
        prometheus::put_family(out, name, kind, help);
        out += name + " " + value + "\n";
    }
    return out;
}

json Service::v1_status() {
    // GET /v1/status: what this server is and does, for a client that would rather ask than guess
    LiveStatus s;
    json tot, last_t;
    std::optional<double> last_at;
    size_t running;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        s = status;
        tot = totals.to_json();
        last_t = last_timings;
        last_at = last_request_at;
        running = live_reqs_.size() ? live_reqs_.size() : (size_t) s.cur.busy;
    }
    const json tel =
        telemetry != nullptr ? telemetry->snapshot() : json{{"now", json::object()}, {"static", json::object()}};
    const json& hw = tel["now"];
    const json& st = tel["static"];
    auto scaled = [](const json& v, double unit, int digits) -> json {
        return v.is_number() ? json(py_round(v.get<double>() / unit, digits)) : json(nullptr);
    };
    const int64_t ctx = reported_ctx();
    const bool img = vision != nullptr;
    json machine = {{"at", (int64_t) now_s()}};
    machine["gpu"] = truthy(jget(st, "gpu_name")) ? json{{"name", st["gpu_name"]},
                                                         {"used_mib", scaled(jget(hw, kGpuMemUsed), kMiB, 0)},
                                                         {"total_mib", scaled(jget(hw, kGpuMemTotal), kMiB, 0)},
                                                         {"util_pct", jget(hw, kGpuUtil)},
                                                         {"temp_c", jget(hw, kGpuTemp)},
                                                         {"power_w", jget(hw, kGpuPower)}}
                                                  : json(nullptr);
    machine["ram"] = truthy(jget(hw, "ram_total")) ? json{{"used_gib", scaled(jget(hw, "ram_used"), kGiB, 1)},
                                                          {"total_gib", scaled(jget(hw, "ram_total"), kGiB, 1)}}
                                                   : json(nullptr);
    const int serving = std::max(1, engine->batch());
    return {{"service", "lamina"},
            {"model", model},
            {"loaded", loaded()},
            {"auto_load", engine->auto_load()},
            {"structured_output",
             {{"formats", {"json_object", "json_schema"}},
              {"method", "prompt_and_validate"},
              {"constrained_decoding", false},
              {"stream_buffered", true}}},
            {"engine", jget(engine->info(), "version")},
            {"started", (int64_t) started_at},
            {"uptime_s", (int64_t) (now_s() - started_at)},
            {"cache_max_tokens", ctx},
            {"context", {{"native", ctx}, {"max_positions", ctx}}},
            {"concurrency",
             {{"serving", serving}, {"requested", opt.requested_slots > 0 ? opt.requested_slots : (int64_t) serving}}},
            {"dialects", {"/v1/chat/completions", "/v1/messages", "/v1/responses"}},
            {"vision", {{"enabled", img}, {"available", img}, {"error", nullptr}}},
            {"image_generation", images != nullptr ? images->status() : json{{"enabled", false}}},
            {"activity",
             {{"requests", tot["requests"].get<int64_t>() + (int64_t) running},
              {"in_flight", (int64_t) running + s.queued},
              {"last_request_at", last_at ? json((int64_t) *last_at) : json(nullptr)}}},
            {"last_timings", last_t},
            {"machine", machine}};
}

bool Service::short_opening(const json& messages) const {
    // the only user message so far, of text alone, too short to hold a task
    const json* user = nullptr;
    for (const auto& m : messages) {
        const std::string role = jstr(m, "role");
        if (role == "system") continue;
        if (user != nullptr || role != "user") return false;
        user = &m;
    }
    if (user == nullptr) return false;
    const json& content = jget(*user, "content");
    std::string text;
    if (content.is_string()) text = content.get<std::string>();
    else if (content.is_array())
        for (const auto& part : content) {
            if (jstr(part, "type") != "text") return false;
            text += jstr(part, "text");
        }
    return (int64_t) tok.encode(text, false).size() <= opt.short_opening_tokens;
}

std::string Service::render_prompt(const json& messages, const json& tools, const json& request_kwargs) {
    const json kwargs = tok.form.kwargs(request_kwargs);                       // the template's own effort levels
    if (!tok.form.qwen()) return tpl->render(messages, tools, true, kwargs);   // no workarounds
    // #458: with effort_end, a request with a non-default effort is rendered as a default one up to the answer (the
    // same prompt start, so the conversation cache keeps it) and its effort follows in a short system turn
    const json& effort = jget(kwargs, "reasoning_effort");
    const bool off = jget(kwargs, "enable_thinking").is_boolean() && !kwargs["enable_thinking"].get<bool>();
    const std::string e = effort.is_string() ? effort.get<std::string>() : "";
    const bool top = !off && (effort.is_null() || e.empty() || e == "xhigh" || e == "high");
    if (top && opt.short_opening_tokens > 0 && !opt.effort_end && short_opening(messages)) {
        // the top effort's sentence on a message with no task: the model goes looking for one and invents instructions
        json medium = kwargs;
        medium["reasoning_effort"] = "medium";
        return tpl->render(messages, tools, true, tok.form.kwargs(medium));
    }
    if (!opt.effort_end || top) return tpl->render(messages, tools, true, kwargs);
    json base = json::object();
    for (auto it = kwargs.begin(); it != kwargs.end(); ++it)
        if (it.key() != "reasoning_effort" && it.key() != "enable_thinking") base[it.key()] = it.value();
    const std::string history_text = tpl->render(messages, tools, false, base);
    const std::string full = tpl->render(messages, tools, true, kwargs);
    const std::string mine = tpl->render(messages, tools, false, kwargs);
    if (!starts_with(full, mine)) return full;   // a template this cannot take apart: rendered as asked
    // the effort's sentence: the template's own (Qwen4's "Reasoning effort is set to low."), else Flash-Next's
    const std::string& own = tpl->effort_sentence(e);
    const auto text = kEffortText.find(e);
    const std::string tail = off ? ""
                                 : "<|im_start|>system\n" +
                                       (!own.empty()                ? own
                                        : text != kEffortText.end() ? text->second
                                                                    : kEffortText.at("medium")) +
                                       "<|im_end|>\n";
    return history_text + tail + full.substr(mine.size());
}

std::vector<int32_t> Service::encode_prompt(const json& messages, const json& tools, const json& kwargs, bool store,
                                            const std::vector<std::string>* videos) {
    // #537: a literal tag (and a control token's text) inside a message is encoded as the text it is
    const Marked m = mark_think_literals(messages, tools, literals);
    std::string prompt = render_prompt(m.messages, m.tools, kwargs);
    std::vector<Span> plain;
    if (m.changed) {
        auto [p, spans] = unmark_think_literals(prompt, literals);
        prompt = std::move(p);
        for (const auto& [a, b] : spans) plain.push_back({a, b});
    }
    if (videos != nullptr && !videos->empty()) {
        // each video's marker, as its template writes it (not a message's literal text), becomes its groups' text
        const std::string marker = tok.form.video_marker();
        size_t k = 0, at = 0;
        while ((at = prompt.find(marker, at)) != std::string::npos) {
            const bool literal =
                std::any_of(plain.begin(), plain.end(), [&](const Span& s) { return at >= s.a && at < s.b; });
            if (literal) {
                at += marker.size();
                continue;
            }
            if (k == videos->size()) throw RequestError("the prompt and its videos do not match");
            const std::string& text = (*videos)[k++];
            prompt.replace(at, marker.size(), text);
            for (Span& s : plain)
                if (s.a >= at) {
                    s.a = s.a + text.size() - marker.size();
                    s.b = s.b + text.size() - marker.size();
                }
            at += text.size();
        }
        if (k != videos->size()) throw RequestError("the prompt and its videos do not match");
    }
    return prompts->encode(prompt, plain, store);   // #567: only what follows the last
                                                    // literal shared with a recent prompt
}

void Service::forget_prompt(const std::vector<int32_t>& ids) { prompts->forget(ids); }

Media::~Media() {
    // the list of image files prepare() wrote when no run() took it over, and its files' hold
    if (!path.empty()) std::remove(path.c_str());
    if (!parts.empty() && vision) vision->release(parts);
}

void Service::note(int64_t n, const std::vector<Event>& evs, RequestLive& st,
                   std::deque<std::pair<double, int64_t>>& rt) {
    std::lock_guard<std::mutex> lk(status_mu);
    RequestStatus& r = st.req ? *st.req : st.req.emplace();
    r.generated = n;
    if (!r.first_token) r.first_token = now_s();
    rt.emplace_back(now_s(), n);
    while (rt.size() > kRateSamples) rt.pop_front();
    AnswerLive& a = st.answer ? *st.answer : st.answer.emplace();
    for (const Event& ev : evs) {
        if (ev.kind == EventKind::kReasoning) r.phase = "thinking";
        else if (ev.kind == EventKind::kContent) r.phase = "answering";
        else if (ev.kind == EventKind::kToolStart) {
            r.phase = "writing a tool call: " + ev.call->name;
            a.tool = ev.call->name;
        } else if (ev.kind == EventKind::kToolCall) {
            r.phase = "tool call complete";
        }
        std::string tail = a.tail + ev.text;
        if (tail.size() > kTailBytes) tail = tail.substr(tail.size() - kTailBytes);
        // a character cut at the start is dropped (the Python tail counted characters)
        size_t i = 0;
        while (i < tail.size() && ((unsigned char) tail[i] & 0xC0) == 0x80) ++i;
        a.tail = tail.substr(i);
    }
}

double Service::progress_line(double last_print, const RequestLive& st, double every) {
    // a progress line in the server window every `every` seconds while a request runs
    const double now = now_s();
    if (now - last_print < every) return last_print;
    RequestStatus s;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        if (st.req) s = *st.req;
        else s.started = now;
    }
    const double el = now - s.started;
    char buf[256];
    if (!s.first_token) {
        auto with_commas = [](int64_t v) {
            std::string d = std::to_string(v), out;
            for (size_t i = 0; i < d.size(); ++i) {
                if (i && (d.size() - i) % 3 == 0) out += ',';
                out += d[i];
            }
            return out;
        };
        const auto pr = engine->progress().read;
        const std::string done = pr && pr->second ? with_commas(pr->first) + " of " + with_commas(pr->second)
                                                  : with_commas(s.prompt_tokens.value_or(0));
        std::snprintf(buf, sizeof buf, "[lamina] reading the prompt: %s tokens, %.0f s so far", done.c_str(), el);
    } else {
        const int64_t gen = s.generated.value_or(0);
        // the span floored as the live rate floors it: at the first token the rate is not a rate yet
        const double r = (double) gen / std::max(kRateFloorS, now - *s.first_token);
        const json max_tokens = s.max_tokens ? json(*s.max_tokens) : json(nullptr);
        const std::string limit =
            s.phase == "thinking" && s.thinking_budget.value_or(0)
                ? "budget " + py_repr_value(json(*s.thinking_budget)) + " (max " + py_repr_value(max_tokens) + ")"
                : "max " + py_repr_value(max_tokens);
        std::snprintf(buf, sizeof buf, "[lamina] %s: %lld of %s tokens, %.1f tok/s, %.0f s", s.phase.c_str(),
                      (long long) gen, limit.c_str(), r, el);
    }
    say(buf);
    return now;
}

}   // namespace lamina
