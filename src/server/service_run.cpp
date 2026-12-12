// src/server/service_run.cpp - Service::prepare, choose and run: a request's prompt, and its generation as events.
#include "dialect.hpp"
#include "keepawake.hpp"
#include "log.hpp"
#include "service.hpp"
#include "unicode.hpp"
#include "vision.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace lamina {
namespace {

constexpr double kQueueBeatS = kBeatS;   // a request waiting for the single turn sends a keep-alive this often
constexpr double kKeepaliveS = kBeatS;   // a held-back tool argument leaves the stream quiet: ping at least this often
constexpr int64_t kAnswerRoomMinCap = 1024, kAnswerReserveMin = 512;
constexpr int64_t kAnswerRoomSayMax = 32768;   // a thinking limit for the answer's room is said for caps up to this
constexpr size_t kHistoryKeep = 500;           // /v1/history's finished requests, the newest
constexpr double kTurnPollS = 0.25;            // a request waiting for the turn looks at its cancel this often
constexpr int kJobSlotsPollMs = 250;           // an exclusive job's wait for the batch slots' requests
constexpr int64_t kLoopCheckEvery = 512;
constexpr double kLoopCoverage = 0.25;
const char* kReasoningClose = "\n</think>\n\n";
const char* kReasoningWrapUp = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
const char* kPrefixEnd = "\x01lamina-prefix-end\x01";   // where a message's shared part ends in the rendered prompt
constexpr int kMarkerNames = 64;                        // the stop markers a reply may name
                                                        // in its text before one ends it

/// a picture's source to download: Python's src.startswith(("http://", "https://")), case-sensitive (unlike a model's
/// URL, remote_model.hpp's is_url)
bool is_url(const std::string& s) { return starts_with(s, "http://") || starts_with(s, "https://"); }

/// the answer's part of a max_tokens cap a thinking limit leaves: a quarter, at least kAnswerReserveMin, at most half
int64_t answer_reserve(int64_t max_new) { return std::min(std::max(kAnswerReserveMin, max_new / 4), max_new / 2); }

constexpr size_t kPromptEndTokens = 32;   // the prompt's last tokens a reply's start is read from (a forced call's
                                          // opening among them)
/// the text of a prompt's last tokens (where Gemma 4's chat form reads a reply's start)
std::string last_tokens_text(const Tokenizer& tok, const std::vector<int32_t>& ids) {
    const size_t n = std::min(ids.size(), kPromptEndTokens);
    return tok.decode(std::vector<int32_t>(ids.end() - (ptrdiff_t) n, ids.end()));
}

}   // namespace

Hold Service::turn(Cancel* cancel) {
    // a request's picture encoded before its generation waits from when the request came, as its generation does
    const auto [seq, at] = cancel != nullptr ? cancel->turn_place(turn_tickets, mono_s(), false)
                                             : std::pair<uint64_t, double>(turn_tickets.fetch_add(1), mono_s());
    Ticket place{engine_turn_, std::nullopt, 0, true, seq, at};
    if (cancel == nullptr) return engine_turn_.acquire(place).first;
    // (.beat named: GCC 11 warns of a member left out past the last one named)
    auto [held, why] = engine_turn_.acquire(
        place, FifoGate::Hooks{.tick_s = kTurnPollS, .tick = [&] { return !cancel->is_set(); }, .beat = nullptr});
    if (why != Abort::kNone) throw ClientGone();
    return std::move(held);
}

bool Service::slots_busy() {
    std::lock_guard<std::mutex> lk(status_mu);
    return !live_reqs_.empty();
}

void Service::exclusive_job(Cancel* cancel, const std::string& phase, const std::function<void()>& work) {
    {
        std::lock_guard<std::mutex> lk(status_mu);
        ++status.queued;
    }
    bool queued = true;
    auto unqueue = [&] {
        if (!queued) return;
        queued = false;
        std::lock_guard<std::mutex> lk(status_mu);
        --status.queued;
    };
    try {
        const auto held = turn(cancel);
        unqueue();
        while (slots_busy()) {   // running parallel requests finish first
            if (cancel != nullptr && cancel->is_set()) throw ClientGone();
            std::this_thread::sleep_for(std::chrono::milliseconds(kJobSlotsPollMs));
        }
        {
            std::lock_guard<std::mutex> lk(status_mu);
            status.cur.busy = true;
            RequestStatus& job = status.cur.req ? *status.cur.req : status.cur.req.emplace();
            job.phase = phase;
            job.started = now_s();
            job.first_token.reset();
            job.prompt_tokens.reset();
            job.generated.reset();
            job.max_tokens.reset();
        }
        auto idle = [&] {
            std::lock_guard<std::mutex> lk(status_mu);
            status.cur.busy = false;
            last_request_at = now_s();
        };
        try {
            work();
        } catch (...) {
            idle();
            throw;
        }
        idle();
    } catch (...) {
        unqueue();
        throw;
    }
}

bool Service::load_idle() {
    const Hold held = try_turn();
    if (!held) return false;
    {
        std::lock_guard<std::mutex> lk(status_mu);
        if (status.cur.busy || status.queued) return false;
    }
    ensure_loaded();
    std::lock_guard<std::mutex> lk(status_mu);
    last_request_at = now_s();
    return true;
}

void Service::hold_earlier_pictures(json& messages, std::map<std::string, Medium>& fetched) {
    // an earlier turn's picture by URL is never fetched again (the model answered it; the history holds that): its
    // rows where this server holds them, held for the request, else its URL as text in its place; an upload's
    // reference the same, where this server has neither its rows nor the upload (a chat app's saved chat names it
    // after a restart)
    if (vision == nullptr) return;
    const size_t last = last_turn_start(messages);
    for (size_t i = 0; i < last; ++i) {
        if (!jget(messages[i], "content").is_array()) continue;
        for (auto& item : messages[i]["content"]) {
            if (!item.is_object() || jstr(item, "type") != "image") continue;
            const std::string src = jstr(item, "source");
            const bool upload = starts_with(src, kMediaScheme);
            if (!is_url(src) && !upload) continue;
            try {
                fetched["earlier " + src] = upload ? vision->earlier_upload(src) : vision->fetch_picture(src, true);
            } catch (const MediaNotHeld& e) {
                log_line(std::string("a picture of an earlier turn was left out of the prompt: ") + e.what());
                item = {{"type", "text"}, {"text", src}};   // (its URL or reference: what it was)
            }
        }
    }
}

void Service::note_unreadable_tool_images(json& messages, Cancel* cancel, std::map<std::string, Medium>& fetched) {
    // a picture a tool returned that this server cannot read becomes a short note in its place instead of a 400:
    // clients resend the whole history every turn, so one unreadable tool picture would fail every later request.
    // A picture that encodes stays in the encoder's cache, so the prompt's own encode below finds it.
    // (a URL's picture kept in `fetched`, so prepare() does not ask for it again; an earlier turn's taken as
    // unchanged)
    const size_t last = last_turn_start(messages);
    for (size_t i = 0; i < messages.size(); ++i) {
        json& m = messages[i];
        if (jstr(m, "role") != "tool" || !jget(m, "content").is_array()) continue;
        for (auto& item : m["content"]) {
            if (!item.is_object() || jstr(item, "type") != "image") continue;
            std::string why = vision == nullptr ? "this server has no image encoder" : "";
            if (why.empty()) {
                const std::string src = jstr(item, "source");
                try {
                    if (cancel != nullptr && cancel->is_set()) throw ClientGone();
                    if (fetched.count((i < last ? "earlier " : "last ") + src)) continue;   // (held: it reads)
                    if (opt.offline && is_url(src))
                        throw std::invalid_argument("offline mode cannot download an image URL");
                    if (is_url(src)) {
                        Medium f = vision->fetch_picture(src, i < last);   // outside the turn, as in prepare()
                        if (!f.cached) {                                   // (one whose rows are cached reads)
                            const auto held = turn(cancel);
                            vision->encode(f.source, true);
                        }
                        fetched[(i < last ? "earlier " : "last ") + src] = std::move(f);
                    } else {
                        const auto held = turn(cancel);
                        vision->encode(src);
                    }
                } catch (const ClientGone&) {
                    throw;
                } catch (const std::exception& e) {
                    why = e.what();
                }
            }
            if (!why.empty()) {
                log_line("a picture a tool returned was left out of the prompt: " + why);
                item = {{"type", "text"}, {"text", "[image omitted: " + why + "]"}};
            }
        }
    }
}

std::shared_ptr<VideoJob> Service::plan_video_part(const json& item, bool earlier) {
    const std::string src = jstr(item, "source");
    // a part of it: qwen-vl-utils' video_start and video_end, seconds
    double range[2] = {-1, -1};
    for (int k = 0; k < 2; ++k) {
        const char* key = k ? "video_end" : "video_start";
        const json& v = jget(item, key);
        if (v.is_null()) continue;
        if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() < 0)
            throw std::invalid_argument(std::string(key) + " must be a number of seconds, 0 or more");
        range[k] = v.get<double>();
    }
    if (range[0] >= 0 && range[1] >= 0 && range[1] <= range[0])
        throw std::invalid_argument("video_end must be after video_start");
    if (vision == nullptr)
        throw std::invalid_argument("this server was started without the vision encoder (an image projector beside the "
                                    "model, or the config's vision section), so it cannot read videos");
    if (tok.form.media_tags().video_pad.empty())
        throw std::invalid_argument("this model's chat template has no place for a video");
    if (opt.offline && is_url(src) && !earlier)
        throw std::invalid_argument("offline mode cannot download a video URL; send a data: video or a local file "
                                    "instead");
    // (a URL downloaded outside the turn; an earlier turn's never)
    return vision->plan_video(src, false, range[0], range[1], earlier);
}

std::vector<std::shared_ptr<VideoJob>> Service::plan_videos(json& messages, Cancel* cancel) {
    std::vector<std::shared_ptr<VideoJob>> out;
    const size_t last = last_turn_start(messages);   // (an earlier turn's URL is taken as unchanged)
    for (size_t i = 0; i < messages.size(); ++i) {
        json& m = messages[i];
        if (!jget(m, "content").is_array()) continue;
        for (auto& item : m["content"]) {
            if (!item.is_object() || jstr(item, "type") != "video") continue;
            if (cancel != nullptr && cancel->is_set()) throw ClientGone();
            std::string why;
            try {
                out.push_back(plan_video_part(item, i < last));
                continue;
            } catch (const MediaNotHeld& e) {
                log_line(std::string("a video of an earlier turn was left out of the prompt: ") + e.what());
                item = {{"type", "text"}, {"text", jstr(item, "source")}};   // (its URL or reference: what it was)
                continue;
            } catch (const std::invalid_argument& e) {
                why = e.what();
            }
            if (jstr(m, "role") != "tool") throw RequestError(why);
            log_line("a video a tool returned was left out of the prompt: " + why);
            item = {{"type", "text"}, {"text", "[video omitted: " + why + "]"}};
        }
    }
    return out;
}

Prepared Service::prepare(json& messages, const json& tools, const json& kwargs, std::optional<int64_t> max_new0,
                          const std::optional<std::string>& force, json* req, Cancel* cancel) {
    // -> (ids, thinking, max_new); an unset or non-positive max_new means the rest of the context. `force`: without
    // thinking the reply starts with the forced call's opening, so it ends the prompt
    std::map<std::string, Medium> fetched;
    hold_earlier_pictures(messages, fetched);
    note_unreadable_tool_images(messages, cancel, fetched);
    // the videos, planned before the prompt is written: each one's groups and their times are text of it
    const std::vector<std::shared_ptr<VideoJob>> videos = plan_videos(messages, cancel);
    std::vector<std::string> vtext;
    for (const auto& v : videos) vtext.push_back(tok.form.video_text(v->groups(), v->times));
    const std::vector<int32_t> encoded_ids = encode_prompt(messages, tools, kwargs, true, &vtext);
    std::vector<int32_t> ids = encoded_ids;
    // the prompt's end says, where a template decides for itself (a <|think_off|> or <|think_low|> in a message): a
    // thinking closed there ("</think>\n\n"; the compact flavor's "<think></think>") is none, one opened thinks
    const std::string prompt_end = ids.size() >= 2 ? tok.decode(std::vector<int32_t>(ids.end() - 2, ids.end())) : "";
    const std::string_view end = rstrip(prompt_end);
    bool thinking_off =
        ends_with(end, kThinkEnd) || (!ends_with(end, kThinkStart) && jget(kwargs, "enable_thinking").is_boolean() &&
                                      !kwargs["enable_thinking"].get<bool>());
    if (!ids.empty())
        if (const std::optional<bool> thinks = tok.form.thinks_after(tok.token_bytes(ids.back())))
            thinking_off = !*thinks;
    if (force && thinking_off) {
        const std::vector<int32_t> f = tok.encode(tok.form.to_model(*force, false), true);
        ids.insert(ids.end(), f.begin(), f.end());
    }
    const std::vector<MediaRef> media = media_of(messages);
    std::vector<EncodedMedium> encoded;
    if (!media.empty()) {
        const bool pictures = std::any_of(media.begin(), media.end(), [](const MediaRef& m) { return !m.video; });
        if (opt.offline && std::any_of(media.begin(), media.end(),
                                       [](const MediaRef& m) { return !m.video && !m.earlier && is_url(m.source); }))
            throw RequestError("offline mode cannot download an image URL; send a data: image instead");
        if (vision == nullptr)
            throw RequestError(
                "this server was started without the vision encoder (an image projector beside the model, or the "
                "config's vision section), so it cannot read images");
        // a picture's tags and a video group's pad, as the model's chat form writes them
        const ChatForm::MediaTags tags = tok.form.media_tags();
        if (pictures && tags.image_pad.empty())
            throw RequestError("this model's chat template has no place for a picture");
        const int32_t pad = tags.image_pad.empty() ? -1 : tok.encode(tags.image_pad, true)[0],
                      start = tok.encode(tags.image_start, true)[0],
                      vpad = tags.video_pad.empty() ? -1 : tok.encode(tags.video_pad, true)[0],
                      ending = tags.image_end.empty() ? -1 : tok.encode(tags.image_end, true)[0];
        // an image URL is downloaded first, outside the turn: under it, a slow server held every other request; so
        // are a video's frames read
        std::vector<Medium> items;
        size_t v = 0;
        for (const MediaRef& m : media) {
            if (cancel != nullptr && cancel->is_set()) throw ClientGone();
            Medium it;
            if (m.video) {
                if (v == videos.size()) throw RequestError("the prompt and its videos do not match");
                it.video = videos[v++];
            } else if (const auto f = fetched.find((m.earlier ? "earlier " : "last ") + m.source); f != fetched.end()) {
                it = f->second;
            } else if (is_url(m.source)) {   // its bytes, or its rows where its server says it is unchanged
                it = vision->fetch_picture(m.source, m.earlier);
            } else {
                it.source = m.source;
            }
            items.push_back(std::move(it));
        }
        for (const Medium& it : items)
            if (it.video != nullptr) vision->read_video(*it.video, cancel);
        {
            // the engine and the image encoder must not work at the same time: encoding takes its turn as requests do
            const auto held = turn(cancel);
            encoded = vision->encode_all(items, cancel);
        }
        // the records in prompt order: a picture's one, a video's one a group
        std::vector<int64_t> rows;
        for (const EncodedMedium& e : encoded) rows.insert(rows.end(), e.rows.begin(), e.rows.end());
        // one pad per picture or video group -> one per row; only the markers the template (and
        // ChatForm::video_text) write (right after their start tag, or a pad the form wraps) are media, the same text
        // inside a message stays text
        const std::vector<int32_t> literal = pad < 0 ? std::vector<int32_t>() : tok.encode(tags.image_pad, false),
                                   vliteral = vpad < 0 ? std::vector<int32_t>() : tok.encode(tags.video_pad, false);
        std::vector<int32_t> out;
        size_t k = 0;
        for (size_t j = 0; j < ids.size(); ++j) {
            const int32_t t = ids[j];
            const bool media_pad = t == pad || t == vpad;
            if (media_pad && (ending >= 0 || (j > 0 && ids[j - 1] == start))) {
                if (k == rows.size()) throw RequestError("the prompt and its images do not match");
                if (ending >= 0) out.push_back(start);
                out.insert(out.end(), (size_t) rows[k], t);
                if (ending >= 0) out.push_back(ending);
                ++k;
            } else if (t == pad) {
                out.insert(out.end(), literal.begin(), literal.end());
            } else if (t == vpad) {
                out.insert(out.end(), vliteral.begin(), vliteral.end());
            } else {
                out.push_back(t);
            }
        }
        if (k != rows.size()) throw RequestError("the prompt and its images do not match");
        ids = std::move(out);
    }
    int64_t ctx = engine->max_context();
    if (ctx <= 0) {
        if (engine->starting()) throw EngineStarting("the engine is starting (a minute or two); try again shortly");
        // a failed restart leaves max_context 0: the last known context, so the request reaches run(), which starts
        // the engine again
        ctx = engine->known_ctx();
        if (ctx <= 0) throw EngineStarting("the engine is starting (a minute or two); try again shortly");
    }
    const int64_t room = ctx - kCtxSlack - (int64_t) ids.size();
    int64_t max_new = max_new0.value_or(0);
    if (max_new <= 0 || (fit_max_tokens && room < 1)) {
        if (room < 1) {
            forget_prompt(encoded_ids);   // a prompt refused for the context is not kept (#567)
            throw RequestError("request exceeds the context window: prompt (" + std::to_string(ids.size()) +
                               " tokens) leaves no room to answer in the context (" + std::to_string(ctx) +
                               "); requests are never truncated");
        }
        max_new = room;
    } else if (max_new > room) {
        if (!fit_max_tokens) {
            forget_prompt(encoded_ids);
            throw RequestError("request exceeds the context window: prompt (" + std::to_string(ids.size()) +
                               " tokens) + max tokens (" + std::to_string(max_new) + ") exceeds the context (" +
                               std::to_string(ctx) +
                               "); requests are never truncated. Send a smaller max_tokens (at "
                               "most " +
                               std::to_string(std::max<int64_t>(0, room)) +
                               " here), or add \"fit_max_tokens\": "
                               "true to the config to shorten it to the room left (#545)");
        }
        log_line("max_tokens " + std::to_string(max_new) + " shortened to " +
                 std::to_string(std::max<int64_t>(1, room)) + ": the prompt (" + std::to_string(ids.size()) +
                 " tokens) leaves that much of the context (" + std::to_string(ctx) +
                 "); \"fit_max_tokens\": false answers 400 instead");
        max_new = std::max<int64_t>(1, room);   // a shorter completion beats a 400 (the default)
    }
    std::shared_ptr<Media> media_files;
    if (!encoded.empty()) {
        // the request's pictures and videos for GENI: a list of the encoder's files, written once nothing above
        // refuses the request, the files held in its caches until the request ends (a video's rows are read in
        // place, not copied: 578 MB took 2.7 s)
        media_files = std::make_shared<Media>();
        media_files->vision = vision;
        std::vector<std::string> parts;
        for (const EncodedMedium& e : encoded) {
            parts.push_back(e.file);
            // #2228: a record's key: a picture's normalized bytes' hash (the encoder's file name), a video group's
            media_files->keys.insert(media_files->keys.end(), e.keys.begin(), e.keys.end());
        }
        media_files->path = media_list_path(vision->dir);
        write_media_list(media_files->path, parts);
        vision->hold(parts);
        media_files->parts = std::move(parts);
    }
    if (req != nullptr && !jget(*req, "lamina_prefix").is_null())
        (*req)["lamina_prefix"] =
            resolve_prefix((*req)["lamina_prefix"], messages, tools, kwargs, ids, !encoded.empty());
    return {ids, !thinking_off, max_new, media_files};
}

json Service::resolve_prefix(const json& spec, const json& messages, const json& tools, const json& kwargs,
                             const std::vector<int32_t>& ids, bool has_images) {
    // "lamina_prefix" marks the start of the prompt as a shared read-only prefix (a long document many short
    // questions follow): {"messages": K}, {"message": I, "chars": N} or {"tokens": N} -> {"tokens": N}, or {} when the
    // prefix cannot be marked (said in the log); a malformed field is a 400
    const std::set<std::string> keys = {"messages", "message", "chars", "tokens"};
    std::set<std::string> given;
    bool ok = spec.is_object() && !spec.empty();
    if (ok)
        for (auto it = spec.begin(); it != spec.end(); ++it) {
            ok = ok && keys.count(it.key());
            given.insert(it.key());
        }
    if (!ok || !(given == std::set<std::string>{"messages"} || given == std::set<std::string>{"tokens"} ||
                 given == std::set<std::string>{"message", "chars"}))
        throw RequestError(
            "lamina_prefix: {\"messages\": K} (the first K messages), {\"message\": I, \"chars\": N} (the "
            "first N characters of message I) or {\"tokens\": N}");
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        const int64_t lo = it.key() == "message" ? 0 : 1;
        if (!is_int(it.value()) || it.value().get<int64_t>() < lo)
            throw RequestError("lamina_prefix." + it.key() + ": a whole number (" + std::to_string(lo) + " or more)");
    }
    if (has_images) {
        log_line("lamina_prefix ignored: the request has images");
        return json::object();
    }
    std::string what;
    for (auto it = spec.begin(); it != spec.end(); ++it)
        what += (what.empty() ? "" : ",") + it.key() + "=" + std::to_string(it.value().get<int64_t>());
    auto lcp = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    };
    auto head_ids = [&](const json& msgs) {
        const Marked m = mark_think_literals(msgs, tools, literals);
        const std::string effort = jstr(kwargs, "reasoning_effort");
        const bool off = jget(kwargs, "enable_thinking").is_boolean() && !kwargs["enable_thinking"].get<bool>();
        json kw = json::object();
        // the kwargs as render_prompt gives them: effort_end's (Qwen's form) without a non-default effort, the form's
        // own effort levels
        const bool strip_effort =
            tok.form.qwen() && opt.effort_end && (off || !(effort.empty() || effort == "xhigh" || effort == "high"));
        for (auto it = kwargs.begin(); it != kwargs.end(); ++it)
            if (!strip_effort || (it.key() != "reasoning_effort" && it.key() != "enable_thinking"))
                kw[it.key()] = it.value();
        std::string text = tpl->render(m.messages, m.tools, false, tok.form.kwargs(kw));
        const size_t cut = text.find(kPrefixEnd);
        if (cut != std::string::npos) text = text.substr(0, cut);
        if (m.changed) {
            auto [t, spans] = unmark_think_literals(text, literals);
            std::vector<Span> plain;
            for (const auto& [a, b] : spans) plain.push_back({a, b});
            return tok.encode(t, true, plain);
        }
        return tok.encode(text, true);
    };
    int64_t n;
    if (spec.contains("tokens")) {
        n = spec["tokens"].get<int64_t>();
    } else if (spec.contains("messages")) {
        const int64_t k = spec["messages"].get<int64_t>();
        if (k >= (int64_t) messages.size()) {
            log_line("lamina_prefix.messages=" + std::to_string(k) + " ignored: the request has " +
                     std::to_string(messages.size()) + " message(s) and the prefix must leave at least the last one");
            return json::object();
        }
        n = lcp(head_ids(json(std::vector<json>(messages.begin(), messages.begin() + k))), ids);
    } else {
        const int64_t i = spec["message"].get<int64_t>(), chars = spec["chars"].get<int64_t>();
        const json text =
            i >= 0 && i < (int64_t) messages.size() ? jget(messages[(size_t) i], "content") : json(nullptr);
        if (!text.is_string() || chars > (int64_t) utf8_len(text.get_ref<const std::string&>())) {
            log_line("lamina_prefix ignored: message " + std::to_string(i) + " has no text of " +
                     std::to_string(chars) + " characters");
            return json::object();
        }
        json cut(std::vector<json>(messages.begin(), messages.begin() + i));
        json last = messages[(size_t) i];
        const std::string& s = text.get_ref<const std::string&>();
        size_t b = 0;
        for (int64_t c = 0; c < chars && b < s.size(); ++c) {
            size_t k = 1;
            utf8_at(s, b, &k);
            b += k;
        }
        last["content"] = s.substr(0, b) + kPrefixEnd;
        cut.push_back(last);
        n = lcp(head_ids(cut), ids);
    }
    if (n < 1 || n >= (int64_t) ids.size() - 1) {
        log_line("lamina_prefix " + what + " ignored: it leaves no usable prefix of the " + std::to_string(ids.size()) +
                 "-token prompt (common start " + std::to_string(n) + ")");
        return json::object();
    }
    return {{"tokens", n}};
}

json Service::choose(const json& req, Cancel& cancel) {
    // POST /v1/choose: one decision in one forward pass, nothing generated; the chat rendered as for chat completions
    // with thinking off, `answer_prefix` after the assistant header, each option's log-probability from the head
    const json& options = jget(req, "options");
    bool ok = options.is_array() && !options.empty();
    if (ok)
        for (const auto& o : options) ok = ok && o.is_string() && !o.get_ref<const std::string&>().empty();
    if (!ok) throw RequestError("choose: `options` must be a non-empty list of strings");
    std::set<std::string> uniq;
    for (const auto& o : options) uniq.insert(o.get<std::string>());
    if (uniq.size() != options.size()) throw RequestError("choose: `options` repeat");
    std::vector<int32_t> cand;
    for (const auto& o : options) {
        const std::vector<int32_t> t = tok.encode(o.get<std::string>(), false);
        if (t.size() != 1)
            throw RequestError("choose: option '" + o.get<std::string>() + "' is " + std::to_string(t.size()) +
                               " tokens; options must be single tokens (A, B, ...)");
        cand.push_back(t[0]);
    }
    const json& prefix_v = jget(req, "answer_prefix");
    if (!prefix_v.is_null() && !prefix_v.is_string()) throw RequestError("choose: `answer_prefix` must be a string");
    const std::string prefix = prefix_v.is_string() ? prefix_v.get<std::string>() : "";
    Converted c = openai_to_messages(req, convert_options());
    load();
    Prepared p = prepare(c.messages, c.tools, json{{"enable_thinking", false}}, 1);
    // a block form (Inkling 2's) thinks whatever its effort says, and its prompt opens no reply: the assistant header
    // up to its answer is an empty thinking block and a text block's opening
    std::string header;
    if (const BlockTags* b = tok.form.blocks()) header = b->model + b->think + b->end + b->model + b->text;
    const std::vector<int32_t> pre = tok.encode(header + prefix, false);
    p.ids.insert(p.ids.end(), pre.begin(), pre.end());
    if ((int64_t) p.ids.size() + 1 + kCtxSlack > engine->max_context())
        throw RequestError("choose: the prompt (" + std::to_string(p.ids.size()) +
                           " tokens) does not fit the context (" + std::to_string(engine->max_context()) + ")");
    const double t0 = now_s();
    json done = json::object();
    json score = json::array();
    for (const int32_t t : cand) score.push_back(t);
    p.thinking = false;
    p.max_new = 1;
    run(p, nullptr, json{{"score", score}}, cancel, std::nullopt, [&](SinkKind kind, const json& value, const Event*) {
        if (kind == SinkKind::kDone) done = value;
        return true;
    });
    const json& lp = jget(done, "scores");
    bool all = lp.is_object();
    for (const int32_t t : cand) all = all && lp.contains(std::to_string(t));
    if (jstr(done, "finish") == "cancel" || !all)
        throw RequestError(std::string("choose: the engine returned no log-probabilities for the options") +
                           (jstr(done, "finish") == "cancel" ? " (cancelled)" : ""));
    json logprobs = json::object(), probs = json::object();
    double top = -INFINITY;
    for (size_t k = 0; k < cand.size(); ++k) {
        const double v = lp[std::to_string(cand[k])].get<double>();
        logprobs[options[k].get<std::string>()] = v;
        top = std::max(top, v);
    }
    double total = 0, mass = 0;
    for (auto it = logprobs.begin(); it != logprobs.end(); ++it) {
        total += std::exp(it.value().get<double>() - top);
        mass += std::exp(it.value().get<double>());
    }
    std::string choice;
    double best = -1;
    for (auto it = logprobs.begin(); it != logprobs.end(); ++it) {
        const double pr = std::exp(it.value().get<double>() - top) / total;
        probs[it.key()] = pr;
        if (pr > best) {
            best = pr;
            choice = it.key();
        }
    }
    return {{"probs", probs},
            {"logprobs", logprobs},
            {"mass", mass},
            {"choice", choice},
            {"confidence", best},
            {"prompt_tokens", p.ids.size()},
            {"reused", jget(done, "reused")},
            {"seconds", py_round(now_s() - t0, 3)}};
}

void Service::run(const Prepared& p, const json& tools, json sampling, Cancel& cancel, std::optional<std::string> force,
                  const Sink& sink) {
    // the request's events; with "prevent_sleep" the PC stays awake while it runs or waits
    if (keep_awake != nullptr) keep_awake->acquire();
    struct Release {
        std::shared_ptr<KeepAwake> k;
        ~Release() {
            if (k != nullptr) k->release();
        }
    } release{keep_awake};
    run_inner(p, tools, std::move(sampling), cancel, std::move(force), sink);
}

// ---------------------------------------------------------------------------------------------- one generation
/// One request's generation (run_inner): its state, and its steps - the wait for the turn, the live status's start,
/// the engine's passes and what follows each (a non-finite retry, the loop recovery, a marker the reply named, the
/// thinking closed once, a thinking budget's wrap-up or a forced call's opening), the records, the reply's end
class Service::Generation {
public:
    Generation(Service& svc, const Prepared& p, const json& tools, json sampling, Cancel& cancel,
               std::optional<std::string> force, const Sink& sink);
    void run();

private:
    enum class Next { kOn, kContinue, kBreak };   // after a step: the next step, another pass, the end of the passes
    Service& s;
    const std::vector<int32_t>& ids;
    const bool thinking;
    const int64_t max_new;
    json sampling;
    Cancel& cancel;
    std::optional<std::string> force;
    const Sink& sink;
    std::optional<int64_t> budget;
    std::unique_ptr<OutputParser> parser;
    Detokenizer detok;
    int64_t n = 0;
    std::string finish = "length";
    int32_t run_tok = -1;
    int64_t run_len = 0;
    bool repeated = false;
    int64_t thinking_n = 0;
    std::optional<StopMatcher> stops;
    std::vector<Event> opening;   // without thinking the prompt ends with the forced opening: parsed as the model's
    std::string tail;             // the last characters written (the newlines before a call)
    bool answered = false, close_retried = false, nf_retried = false, leaving = false, timed_out = false;
    json timings = nullptr;
    int recovery_count = 0, marker_names = 0;
    std::string reasoning_text;
    double repeat_coverage = 0.0;
    bool looped = false;
    int64_t next_loop_check = kLoopCheckEvery;
    std::vector<int32_t> raw_ids;
    std::string emb;
    std::vector<std::string> img_keys, emb_parts;
    std::vector<DoneFigures> segments;   // each pass's own DONE (a reasoning-budget continuation is another pass)
    json* tr;
    const double waiting;
    std::optional<double> first_engine_token_s;
    bool first_token_noted = false;   // the record's first_token_s: read and written under status_mu, once
    const bool par;
    RequestLive own_st;
    std::deque<std::pair<double, int64_t>> own_rate;
    RequestLive& st;
    std::deque<std::pair<double, int64_t>>& rt;
    const std::string request_id;
    std::optional<double> deadline;
    bool queued_counted = true;
    Hold turn;   // the engine's single turn (solo): given back once the request's records are written (run())
    double last_print = 0;
    std::vector<int32_t> prompt;
    int64_t thought = 0;   // the reasoning tokens so far (the budget's count)
    std::optional<Held> held_before;
    // a pass's
    uint64_t dones_before = 0;
    size_t segments_before = 0;
    std::optional<std::vector<int32_t>> recover_prompt;
    std::optional<int32_t> named_marker;
    std::vector<int32_t> seg;
    bool wrap = false, nonfinite = false, opens = false;
    double last_out = 0;

    std::string to_model(const std::string& text);
    std::vector<Event> cut(std::vector<Event> evs);
    void outer_finally();
    bool wait_turn();
    void bookkeeping();
    void start();
    bool on_token(int32_t t);
    bool on_beat();
    void after_pass();
    void feed(const std::vector<int32_t>& tokens, bool own);
    void pass();
    Next after_nonfinite();
    Next after_loop();
    Next after_marker();
    Next after_close();
    Next after_wrap();
    void end_note();
    void reply_end();
};

Service::Generation::Generation(Service& svc, const Prepared& p, const json& tools_, json sampling_, Cancel& cancel_,
                                std::optional<std::string> force_, const Sink& sink_)
    : s(svc), ids(p.ids), thinking(p.thinking), max_new(p.max_new), sampling(std::move(sampling_)), cancel(cancel_),
      force(std::move(force_)), sink(sink_),
      parser(make_output_parser(svc.tok.form.blocks() != nullptr, p.thinking, tools_, true, svc.opt.tool_call_recovery,
                                svc.tok.form.compact_think())),
      detok(svc.tok, last_tokens_text(svc.tok, p.ids), p.thinking), tr(trace), waiting(mono_s()),
      par(svc.engine->batch() > 0), st(par ? own_st : svc.status.cur), rt(par ? own_rate : svc.rate),
      request_id(random_hex(12)) {
    // the model card's sampling for this thinking state, then the config's block, then the Chat settings shared with
    // apps; the request's own fields win over all of them (a scored one, /v1/choose, reads the model's own logits)
    json defaults = model_card_sampling(s.opt.model_arch, thinking);
    const json config_defaults = s.sampling_defaults_now();
    for (auto it = config_defaults.begin(); it != config_defaults.end(); ++it) defaults[it.key()] = it.value();
    const json shared = s.shared();
    for (auto it = shared.begin(); it != shared.end(); ++it) defaults[it.key()] = it.value();
    if (!defaults.empty() && !truthy(jget(sampling, "score"))) {
        json merged = defaults;
        if (sampling.is_object())
            for (auto it = sampling.begin(); it != sampling.end(); ++it)
                if (!it.value().is_null()) merged[it.key()] = it.value();
        sampling = std::move(merged);
    }
    if (!s.tok.suppress.empty() && s.engine->batch() == 0) {   // the file's never-sampled tokens, the client's bias
                                                               // first
        if (!sampling.is_object()) sampling = json::object();
        json& bias = sampling[LaminaEngine::kBiasKey];
        if (!bias.is_object()) bias = json::object();
        for (const int32_t id : s.tok.suppress)
            if (!bias.contains(std::to_string(id))) bias[std::to_string(id)] = -LaminaEngine::kBiasMax;
    }
    budget = thinking ? s.reasoning_budget(sampling) : std::nullopt;
    if (thinking && !budget && s.opt.answer_room && max_new && max_new >= kAnswerRoomMinCap) {
        // max_tokens counts the thinking too: thinking is closed
        // early enough to leave the answer its quarter of the cap
        budget = max_new - answer_reserve(max_new);
        if (max_new <= kAnswerRoomSayMax)
            log_line("thinking limited to " + std::to_string(*budget) + " of max_tokens " + std::to_string(max_new) +
                     " so the answer has room (\"answer_room\": false in the config turns this off)");
    }
    if (budget && max_new > 0) {
        // #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking
        const int64_t reserve = answer_reserve(max_new);
        if (*budget > max_new - reserve) {
            log_line("thinking capped at " + std::to_string(max_new - reserve) + " of max_tokens " +
                     std::to_string(max_new) + " to leave room for the answer (budget " + std::to_string(*budget) +
                     ")");
            budget = std::max<int64_t>(1, max_new - reserve);
        }
    }
    const std::vector<std::string> stop_list = stop_strings(sampling);
    if (!stop_list.empty()) stops.emplace(stop_list);
    if (force && !thinking) {
        opening = parser->feed(s.tok.form.to_parser(*force));
        force.reset();
    }
    if (p.media) {   // the request's pictures, taken over (outer_finally gives them back)
        emb = std::exchange(p.media->path, {});
        img_keys = std::exchange(p.media->keys, {});
        emb_parts = std::exchange(p.media->parts, {});
    }
    if (!emb.empty() && !img_keys.empty()) {
        if (!sampling.is_object()) sampling = json::object();
        sampling[LaminaEngine::kImgKeysKey] = img_keys;   // #2228: sent beside the embeddings file
    }
    // the LoRA adapters' scales: the request's "lora", else the server's (every adapter's, in their order)
    if (const std::vector<double> ls = s.lora_for(sampling.is_object() ? sampling : json::object()); !ls.empty()) {
        if (!sampling.is_object()) sampling = json::object();
        sampling[LaminaEngine::kLoraKey] = ls;
    }
    deadline = s.opt.queue_timeout_s ? std::optional<double>(mono_s() + *s.opt.queue_timeout_s) : std::nullopt;
    cancel.queue_deadline = deadline;   // with batch slots the engine waits for its turn, and keeps the deadline
    cancel.queue_started = [svc_ = &s, id = request_id] {
        std::lock_guard<std::mutex> lk(svc_->status_mu);
        const auto it = svc_->terminal_requests.find(id);
        if (it != svc_->terminal_requests.end() && jstr(it->second, "state") != "reading")
            it->second["state"] = "reading";
    };
    std::lock_guard<std::mutex> lk(s.status_mu);
    ++s.status.queued;
    cancel.request_id = request_id;   // (the client watch reads it under the lock)
    s.terminal_requests[request_id] = {{"id", request_id},
                                       {"state", "queued"},
                                       {"queued_at", now_s()},
                                       {"admitted_at", nullptr},
                                       {"prompt_tokens", ids.size()}};
    s.active_cancels.insert(&cancel);
}

std::string Service::Generation::to_model(const std::string& text) {
    // the server's own Qwen-form text (a close of thinking, a forced call's opening) in the model's form
    return s.tok.form.to_model(text, parser->in_block());
}

std::vector<Event> Service::Generation::cut(std::vector<Event> evs) {
    // the answer's text cut at a stop string; nothing after it is sent
    if (!stops) return evs;
    std::vector<Event> out;
    for (auto& ev : evs) {
        if (stops->hit) break;
        if (ev.kind == EventKind::kContent) {
            const std::string text = stops->push(ev.text);
            if (!text.empty()) out.push_back({EventKind::kContent, text, nullptr});
            continue;
        }
        const std::string held = stops->flush();   // a stop string does not run across a tool call or thinking
        if (!held.empty()) out.push_back({EventKind::kContent, held, nullptr});
        out.push_back(std::move(ev));
    }
    return out;
}

void Service::Generation::outer_finally() {
    std::lock_guard<std::mutex> lk(s.status_mu);
    if (queued_counted) --s.status.queued;
    s.terminal_requests.erase(request_id);
    s.active_cancels.erase(&cancel);
    if (!emb.empty()) std::remove(emb.c_str());
    if (!emb_parts.empty()) s.vision->release(emb_parts);
    emb_parts.clear();
}

bool Service::Generation::wait_turn() {
    if (par) return true;
    // the single turn, in the order the requests came (the route's stamp: its first round; a later round of a tool
    // loop at the line's back). #1619: a keep-alive every kQueueBeatS meanwhile; a client that left while queued
    // gives its place up
    const auto [seq, at] = cancel.turn_place(s.turn_tickets, mono_s(), true);
    Ticket place{s.engine_turn_, deadline, 0, true, seq, at};
    auto [held, why] =
        s.engine_turn_.acquire(place, FifoGate::Hooks{.tick_s = kQueueBeatS,
                                                      .beat_s = kQueueBeatS,
                                                      .tick = [&] { return !cancel.is_set(); },
                                                      .beat = [&] { return sink(SinkKind::kPing, nullptr, nullptr); }});
    turn = std::move(held);
    if (why == Abort::kNone) return true;
    outer_finally();
    if (why == Abort::kExpired) throw QueueWaitExpired();
    if (!cancel.is_set()) {   // the keep-alive found the client gone
        leaving = true;
        return false;
    }
    sink(SinkKind::kDone,
         json{{"finish", "cancel"},
              {"completion_tokens", 0},
              {"reused", 0},
              {"timings", nullptr},
              {"reasoning_tokens", 0},
              {"reasoning_recoveries", 0}},
         nullptr);
    return false;
}

void Service::Generation::bookkeeping() {
    // #266: this request's status, history and totals while still holding the turn
    std::lock_guard<std::mutex> lk(s.status_mu);
    if (st.busy && !timed_out) {
        const DoneFigures last = request_stats(segments);   // only this request's own DONEs count
        const double started = st.req ? st.req->started : now_s();
        const json hit_rate = hit_rate_of(last), pcie_share = pcie_share_of(last);
        const int64_t seen = prompt_tokens_seen((int64_t) ids.size(), last);
        RequestOutcome o;
        o.id = request_id;
        o.started = started;
        o.duration_s = now_s() - started;
        o.finish = finish;
        o.prompt_tokens = seen;
        o.output_tokens = n;
        o.first_engine_token_s = first_engine_token_s;
        o.prompt_total = ids.size();
        o.reasoning_recoveries = recovery_count;
        o.reasoning_repeat_coverage = repeat_coverage;
        s.history.push_back(history_row(o, last));
        while (s.history.size() > kHistoryKeep) s.history.pop_front();
        s.totals.add(seen, n, last);
        // the first token's time as a flag and a value: GCC 14 takes an optional's value read under its own check for
        // "maybe uninitialized"
        const bool has_ft0 = st.req && st.req->first_token.has_value();
        const double ft0 = has_ft0 ? *st.req->first_token : 0.0;
        if (s.observe_latencies)
            s.observe_latencies(has_ft0 ? std::optional<double>(ft0 - started) : std::nullopt, n,
                                last.decode_ms.value_or(0.0) / 1000, now_s() - started);
        if (!segments.empty()) {   // the engine's clock for THIS request
            timings = request_timings(seen, n, last);
            if (timings.is_object()) {
                s.last_timings = timings;
                s.last_timings["at"] = (int64_t) now_s();
            } else {
                s.last_timings = nullptr;
            }
        }
        s.last_request_at = now_s();
        const double now = now_s();
        const double el = now - started;
        const double r = has_ft0 ? (double) n / std::max(kRateFloorS, now - ft0) : 0.0;   // floored as the live rate is
        std::string hit_msg;
        if (hit_rate.is_number()) {
            char hb[96];
            std::snprintf(hb, sizeof hb, ", expert cache %.1f%% hit", hit_rate.get<double>() * 100);
            hit_msg = hb;
            if (pcie_share.is_number() && pcie_share.get<double>() > 0) {
                std::snprintf(hb, sizeof hb, " (+%.1f%% of the routed experts over PCIe)",
                              pcie_share.get<double>() * 100);
                hit_msg += hb;
            }
        }
        char buf[256];
        std::snprintf(buf, sizeof buf, LAMINA_DONE_LINE " %lld tokens in %.0f s (%.1f tok/s) (%s, cancel=%s)",
                      (long long) n, el, r, finish.c_str(), cancel.is_set() ? "True" : "False");
        say(std::string(buf) + hit_msg);
        if (finish == "length" && (parser->state() == ParseState::kReasoning || parser->state() == ParseState::kRcall))
            log_line(
                "the reply reached max tokens while still thinking, so it has no answer: a thinking budget "
                "(reasoning_budget_tokens, in the request or in the config for every request) leaves room to answer");
        if (std::getenv("LAMINA_DEBUG") != nullptr && !raw_ids.empty())
            log_line("raw: " + py_repr_value(json(s.tok.decode(raw_ids))));
    }
    st.busy = false;
    st.answer.reset();   // #212: the answer's end is not kept once it is done
    if (par) {
        s.live_reqs_.erase(&st);
        s.status.cur = s.live_reqs_.empty() ? st : *s.live_reqs_.rbegin()->second.first;   // (st: as it ended)
    }
}

void Service::Generation::start() {
    {
        std::lock_guard<std::mutex> lk(s.status_mu);
        if (tr != nullptr) {
            (*tr)["queue_s"] = py_round(jget(*tr, "queue_s").get<double>() + mono_s() - waiting, 3);
            (*tr)["state"] = "generating";
        }
        if (!par) {
            --s.status.queued;
            queued_counted = false;
            s.terminal_requests[request_id]["state"] = "admitted";
            s.terminal_requests[request_id]["admitted_at"] = now_s();
        }
    }
    // issue #27: it died in an earlier request (or was unloaded): start it again instead of failing
    if (!par) {
        s.ensure_loaded();
    } else if (!(s.loaded() && !(s.vision != nullptr && !s.vision->alive()))) {
        const Hold load_turn = s.turn();
        s.ensure_loaded();
    }
    {
        std::lock_guard<std::mutex> lk(s.status_mu);
        if (par) {
            --s.status.queued;
            queued_counted = false;
            s.terminal_requests[request_id]["state"] = "waiting";
            s.terminal_requests[request_id]["admitted_at"] = now_s();
        }
        st.busy = true;
        RequestStatus& started_req = st.req.emplace();
        started_req.phase = "reading the prompt";
        started_req.prompt_tokens = (int64_t) ids.size();
        started_req.generated = 0;
        started_req.started = now_s();
        started_req.max_tokens = max_new;
        started_req.thinking_budget = budget;
        st.answer.emplace();
        if (par) {
            s.live_reqs_[&st] = {&st, &rt};
            s.status.cur = st;
        }
        s.last_request_at = now_s();
        rt.clear();   // the previous request's samples must not leak into this one
    }
    last_print = now_s();
    prompt = ids;
    held_before = par || !emb.empty() ? std::nullopt : s.engine->held;
}

bool Service::Generation::on_token(int32_t t) {
    ++n;
    if (!first_engine_token_s) {
        first_engine_token_s = py_round(mono_s() - waiting, 3);
        std::lock_guard<std::mutex> lk(s.status_mu);
        const auto it = s.terminal_requests.find(request_id);
        if (it != s.terminal_requests.end()) it->second["first_engine_token_s"] = *first_engine_token_s;
    }
    if (tr != nullptr && !first_token_noted) {   // (the client watch writes the record meanwhile)
        first_token_noted = true;
        std::lock_guard<std::mutex> lk(s.status_mu);
        if (jget(*tr, "first_token_s").is_null())
            (*tr)["first_token_s"] = py_round(mono_s() - (*tr)["_clock"].get<double>(), 3);
    }
    if (s.stop_ids.count(t)) {
        if (force && parser->state() == ParseState::kReasoning && parser->buf() == kThinkEnd) {
            opens = true;   // #537: the held </think> was the end: the call opens there
            return false;
        }
        if (s.opt.literal_markers && marker_names < kMarkerNames && parser->buf() != kThinkEnd &&
            names_stop_marker(s.tok.form.qwen_text(s.tok.decode(raw_ids)), parser->state(), s.tok.form.blocks())) {
            --n;   // its text comes in plain tokens
            named_marker = t;
            return false;
        }
        finish = "stop";
        raw_ids.push_back(t);
        return false;
    }
    raw_ids.push_back(t);
    seg.push_back(t);
    thinking_n += parser->state() == ParseState::kReasoning || parser->state() == ParseState::kRcall;
    run_len = t == run_tok ? run_len + 1 : 1;
    run_tok = t;
    if (s.opt.repeat_stop_tokens && run_len >= s.opt.repeat_stop_tokens) {
        repeated = true;   // #606: a degenerate output, not an answer: end it here
        return false;
    }
    const std::string piece = detok.push(t);
    tail = (tail + piece);
    if (tail.size() > 2) tail = tail.substr(tail.size() - 2);
    std::vector<Event> evs = cut(parser->feed(piece));
    s.note(n, evs, st, rt);
    last_print = s.progress_line(last_print, st);
    for (const Event& ev : evs) {
        if (!s.opt.reasoning_loop_recovery.empty() && ev.kind == EventKind::kReasoning) reasoning_text += ev.text;
        if (ev.kind == EventKind::kContent || ev.kind == EventKind::kToolStart || ev.kind == EventKind::kToolCall)
            answered = true;
        if (!sink(SinkKind::kEvent, nullptr, &ev)) {
            leaving = true;
            return false;
        }
    }
    if (!evs.empty()) {
        last_out = mono_s();
    } else if (mono_s() - last_out >= kKeepaliveS) {
        last_out = mono_s();
        if (!sink(SinkKind::kPing, nullptr, nullptr)) {
            leaving = true;
            return false;
        }
    }
    if (stops && stops->hit) {
        finish = "stop";   // the engine is stopped, as for a stop token
        return false;
    }
    if (!s.opt.reasoning_loop_recovery.empty() && !recovery_count && parser->state() == ParseState::kReasoning &&
        n >= next_loop_check && parser->buf().empty() && !parser->has_pending() && !detok.pending()) {
        next_loop_check = n + kLoopCheckEvery;
        repeat_coverage = reasoning_repeat_coverage(reasoning_text);
        if (repeat_coverage >= kLoopCoverage) {
            if (s.opt.reasoning_loop_recovery == "stop") {
                looped = true;   // #728: end the reply here, as for a repeated token
                return false;
            }
            if (emb.empty()) {   // "recover": not for a request with pictures
                recover_prompt = focused_recovery_prompt(s.tok, ids, raw_ids, s.tpl.get());
                if (recover_prompt) return false;
            }
        }
    }
    if (budget && parser->state() == ParseState::kReasoning) {
        ++thought;
        // at a clean point: no tag held back, no character split across tokens
        if (thought >= *budget && parser->buf().empty() && !detok.pending()) {
            wrap = true;
            return false;
        }
    }
    if (force) {
        if (std::any_of(evs.begin(), evs.end(), [](const Event& e) {
                return e.kind == EventKind::kToolStart || e.kind == EventKind::kToolCall;
            })) {
            force.reset();   // the model is writing a call of its own
        } else if (parser->state() == ParseState::kContent && parser->buf().empty() && !detok.pending()) {
            opens = true;
            return false;
        }
    }
    return true;
}

bool Service::Generation::on_beat() {
    last_print = s.progress_line(last_print, st);
    last_out = mono_s();
    if (!sink(SinkKind::kPing, nullptr, nullptr)) {
        leaving = true;
        return false;
    }
    return true;
}

void Service::Generation::after_pass() {
    if (s.engine->done_count() != dones_before) segments.push_back(s.engine->last_figures());
    if (held_before && !segments.empty()) {
        const auto departed = held_departure(s.tok, *held_before, prompt, segments[0].reused.value_or(0));
        held_before.reset();
        if (departed) say(*departed);
    }
}

void Service::Generation::feed(const std::vector<int32_t>& tokens, bool own) {
    // tokens the engine did not draw this pass join the reply: `own` the model's (a marker's text in plain tokens, a
    // budget's spill: the next pass's prompt takes them), else the server's (a close of thinking, a wrap-up, a call's
    // opening: the prompt takes them apart)
    for (const int32_t t : tokens) {
        ++n;
        raw_ids.push_back(t);
        if (own) seg.push_back(t);
        thinking_n += parser->state() == ParseState::kReasoning || parser->state() == ParseState::kRcall;
        const std::string piece = detok.push(t);
        if (own) {
            tail = tail + piece;
            if (tail.size() > 2) tail = tail.substr(tail.size() - 2);
        }
        std::vector<Event> evs = cut(parser->feed(piece));
        s.note(n, evs, st, rt);
        for (const Event& ev : evs) {
            if (own) {
                if (!s.opt.reasoning_loop_recovery.empty() && ev.kind == EventKind::kReasoning)
                    reasoning_text += ev.text;
                if (ev.kind == EventKind::kContent || ev.kind == EventKind::kToolStart ||
                    ev.kind == EventKind::kToolCall)
                    answered = true;
            }
            if (!sink(SinkKind::kEvent, nullptr, &ev)) leaving = true;
        }
    }
}

void Service::Generation::pass() {
    dones_before = s.engine->done_count();
    segments_before = segments.size();
    recover_prompt.reset();
    named_marker.reset();
    seg.clear();
    wrap = nonfinite = opens = false;
    last_out = mono_s();
    try {
        s.engine->generate(
            prompt, max_new - n, sampling, cancel, emb, [this](int32_t t) { return on_token(t); },
            [this] { return on_beat(); });
    } catch (const EngineNonFinite&) {
        nonfinite = true;
    } catch (const QueueWaitExpired&) {   // the engine's queue (batch slots) kept the deadline: nothing ran
        finish = "error";
        timed_out = true;   // not a request of the history and totals
        throw;
    } catch (const EngineSilent& e) {   // #481: the STOP was never acknowledged: the engine was given up
        finish = "error";
        s.say_died(e);
        if (!leaving && !cancel.is_set()) {
            after_pass();
            throw;
        }
    } catch (const EngineDied& e) {
        finish = "error";
        s.say_died(e);
        after_pass();
        throw;
    } catch (const EngineError& e) {   // the engine's ERR line
        finish = "error";
        log_line(std::string("the engine reported an error: ") + e.what());
        after_pass();
        throw;
    }
    after_pass();
}

Service::Generation::Next Service::Generation::after_nonfinite() {
    if (!nonfinite || cancel.is_set()) return Next::kOn;
    // #879: the engine emitted none of the poisoned window's tokens and reads its next prompt from token 0
    if (n == 0 && !nf_retried) {
        nf_retried = true;
        segments.resize(segments_before);   // the retry's DONE, not this one's, says what was reused
        log_line("the engine's logits became non-finite before the first token (#879); it dropped its "
                 "cached state: sending the request again once");
        return Next::kContinue;
    }
    if (n == 0) {
        finish = "error";
        log_line("the engine's logits became non-finite again on the retry (#879): the request ends "
                 "with an error");
        throw EngineNonFinite("the model's output became non-finite (NaN) twice in a row (#879); the engine "
                              "has dropped its cached state - send the request again");
    }
    log_line("the engine's logits became non-finite after " + std::to_string(n) +
             " tokens (#879): the "
             "reply ends here as \"length\"; the engine dropped its cached state, so the next request reads its "
             "prompt from the start");
    finish = "length";
    return Next::kBreak;
}

Service::Generation::Next Service::Generation::after_loop() {
    if (!recover_prompt || cancel.is_set() || n >= max_new) return Next::kOn;
    ++recovery_count;
    // only the two settings that keep the same words coming are raised: temperature to at least 1.0,
    // presence penalty to at least 1.5
    const double t0 = jget(sampling, "temperature").is_number() ? sampling["temperature"].get<double>() : 0.0;
    const double p0 = jget(sampling, "presence_penalty").is_number() ? sampling["presence_penalty"].get<double>() : 0.0;
    if (std::max(1.0, t0) != t0 || std::max(1.5, p0) != p0) {
        sampling["temperature"] = std::max(1.0, t0);
        sampling["presence_penalty"] = std::max(1.5, p0);
    }
    prompt = *recover_prompt;
    {
        std::lock_guard<std::mutex> lk(s.status_mu);
        if (st.req) st.req->reasoning_recoveries = recovery_count;
        if (tr != nullptr) {
            (*tr)["reasoning_recoveries"] = recovery_count;
            (*tr)["reasoning_repeat_coverage"] = py_round(repeat_coverage, 3);
        }
    }
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "[lamina] repeated reasoning detected at %lld tokens (coverage=%.3f); "
                  "resuming the same output with the low-effort instruction (reasoning_loop_recovery)",
                  (long long) n, repeat_coverage);
    say(buf);
    return Next::kContinue;
}

Service::Generation::Next Service::Generation::after_marker() {
    if (!named_marker || cancel.is_set()) return Next::kOn;
    // the marker's text in plain tokens, as a message's text
    // reads it; the engine continues from what it holds
    const std::vector<int32_t> extra = s.tok.encode(s.tok.decode({*named_marker}), false);
    if (max_new - n - (int64_t) extra.size() < 1) return Next::kBreak;   // no room left: "length"
    ++marker_names;
    log_line("the reply named " + s.tok.decode({*named_marker}) + " in its text: continuing past it (literal_markers)");
    feed(extra, true);
    if (stops && stops->hit) {
        finish = "stop";
        return Next::kBreak;
    }
    prompt.insert(prompt.end(), seg.begin(), seg.end());
    return Next::kContinue;
}

Service::Generation::Next Service::Generation::after_close() {
    if (!(s.opt.reasoning_close_retry && thinking && finish == "stop" && !close_retried && !answered && !wrap &&
          !opens && parser->state() == ParseState::kReasoning && parser->buf() != kThinkEnd && !(stops && stops->hit) &&
          !cancel.is_set()))
        return Next::kOn;
    // #1053: the model wrote its reasoning and stopped before
    // </think>: close the thinking once and let it answer
    close_retried = true;
    const std::vector<int32_t> extra = s.tok.encode(to_model(kReasoningClose), true);
    if (max_new - n - (int64_t) extra.size() < 1) return Next::kOn;
    log_line("the reply ended inside its thinking with no answer: closing the thinking once and "
             "continuing (reasoning_close_retry)");
    feed(extra, false);
    prompt.insert(prompt.end(), seg.begin(), seg.end());
    prompt.insert(prompt.end(), extra.begin(), extra.end());
    finish = "length";
    return Next::kContinue;
}

Service::Generation::Next Service::Generation::after_wrap() {
    if (!(wrap || opens) || cancel.is_set()) return Next::kBreak;
    // #123: the thinking reached its budget: close it the way the model would (a short wrap-up and </think>)
    // and let it answer; the next pass's prompt is this one plus what was generated plus the wrap-up, so the
    // engine continues from the prefix it already holds. A forced call opens the same way.
    const std::vector<int32_t> spill = wrap ? s.engine->drained_tokens() : std::vector<int32_t>{};
    const std::string spill_text = spill.empty() ? "" : s.tok.decode(spill);
    if (!spill.empty() &&
        std::none_of(spill.begin(), spill.end(), [&](int32_t t) { return s.stop_ids.count(t) > 0; }) &&
        spill_text.find('<') == std::string::npos && spill_text.find(kReplacementUtf8) == std::string::npos &&
        max_new - n - (int64_t) spill.size() > 1) {
        // the engine generated these past the budget's stop before the STOP reached it, and its session holds
        // them: they join the thinking, so the wrap-up continuation extends the engine's state
        feed(spill, true);
    }
    std::string text;
    if (wrap) {
        budget.reset();
        {
            std::lock_guard<std::mutex> lk(s.status_mu);
            if (st.req) st.req->thinking_budget.reset();
        }
        text = std::string(kReasoningWrapUp) + force.value_or("");
    } else {
        // the answer's start after </think>: a blank line (none in the compact flavor)
        const size_t blank = s.tok.form.compact_think() ? 0 : 2;
        size_t nl = 0;
        for (auto it = tail.rbegin(); it != tail.rend() && *it == '\n'; ++it) ++nl;
        text = std::string(blank - std::min(blank, nl), '\n') + force.value_or("");
    }
    force.reset();
    const std::vector<int32_t> extra = s.tok.encode(to_model(text), true);
    if (max_new - n - (int64_t) extra.size() < 1) return Next::kBreak;   // no room left to answer: "length"
    if (wrap) log_line("thinking budget reached (" + std::to_string(thought) + " tokens): wrapping up the thinking");
    feed(extra, false);
    if (stops && stops->hit) {
        finish = "stop";
        return Next::kBreak;
    }
    prompt.insert(prompt.end(), seg.begin(), seg.end());
    prompt.insert(prompt.end(), extra.begin(), extra.end());
    return Next::kContinue;
}

void Service::Generation::end_note() {
    // the engine holds this prompt and every token it sent: the next turn's prompt takes those ids up to where its
    // text differs (PromptEncoder.remember_reply)
    if (!par && emb.empty() && s.engine->held && s.engine->held->ids.size() >= ids.size() &&
        std::equal(ids.begin(), ids.end(), s.engine->held->ids.begin()))
        s.prompts->remember_reply(
            ids, std::vector<int32_t>(s.engine->held->ids.begin() + (ptrdiff_t) ids.size(), s.engine->held->ids.end()));
    if (leaving) {
        finish = "disconnect";   // the client disconnected mid-stream
    } else if (cancel.is_set()) {
        finish = "cancel";
    } else if (looped) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "[lamina] the thinking repeated the same passages (coverage=%.3f) at %lld tokens: "
                      "ended as \"length\" (reasoning_loop_recovery: \"stop\" in the config; remove it to turn "
                      "this off)",
                      repeat_coverage, (long long) n);
        say(buf);
    } else if (repeated) {
        log_line("the reply repeated one token (" + py_repr_value(json(s.tok.decode({run_tok}))) + ") " +
                 std::to_string(run_len) +
                 " times in a row: ended as \"length\" (repeat_stop_tokens in the config; 0 turns this off). If a "
                 "new request with a short prompt does the same, restart the server and report it (#606)");
    }
}

void Service::Generation::reply_end() {
    for (const Event& ev : cut(parser->finish(finish)))
        if (!sink(SinkKind::kEvent, nullptr, &ev)) return;
    if (parser->rescued || parser->refused) {
        {
            std::lock_guard<std::mutex> lk(s.status_mu);
            s.totals.tool_calls_from_reasoning = s.totals.tool_calls_from_reasoning.value_or(0) + parser->rescued;
        }
        log_line("tool calls inside the thinking: " + std::to_string(parser->rescued) + " read as calls, " +
                 std::to_string(parser->refused) + " kept as reasoning (quoted, or the turn did not end on a stop)");
    }
    if (stops && !stops->hit && !stops->held().empty()) {
        const Event ev{EventKind::kContent, stops->flush(), nullptr};   // the held tail was not a stop string after all
        if (!sink(SinkKind::kEvent, nullptr, &ev)) return;
    }
    json done = {{"finish", finish},   {"completion_tokens", n},         {"reused", jint(jget(timings, "cache_n"))},
                 {"timings", timings}, {"reasoning_tokens", thinking_n}, {"reasoning_recoveries", recovery_count}};
    if (!segments.empty() && !segments.back().scores.is_null()) done["scores"] = segments.back().scores;
    if (stops && stops->hit) done["stop_sequence"] = *stops->hit;
    sink(SinkKind::kDone, done, nullptr);
}

void Service::Generation::run() {
    if (!wait_turn()) return;
    // ---- the turn is held (one at a time), or not needed (batch slots)
    try {
        start();
        for (const Event& ev : opening)
            if (!sink(SinkKind::kEvent, nullptr, &ev)) {
                leaving = true;
                break;
            }
        while (!leaving) {
            pass();
            if (leaving) break;
            Next next = after_nonfinite();
            if (next == Next::kOn) next = after_loop();
            if (next == Next::kOn) next = after_marker();
            if (next == Next::kOn) next = after_close();
            if (next == Next::kOn) next = after_wrap();
            if (next == Next::kBreak) break;
        }
        end_note();
    } catch (...) {
        if (finish == "length") finish = "error";
        bookkeeping();
        turn.release();
        outer_finally();
        throw;
    }
    // the turn given back where the engine is done with the request: after its records (solo, `st` is the shared
    // status the next request rewrites), before the reply's end goes to the client (a slow reader holds no one up)
    bookkeeping();
    turn.release();
    outer_finally();
    if (leaving) return;   // nothing more is sent to a client that left
    reply_end();
}

void Service::run_inner(const Prepared& p, const json& tools, json sampling, Cancel& cancel,
                        std::optional<std::string> force, const Sink& sink) {
    Generation(*this, p, tools, std::move(sampling), cancel, std::move(force), sink).run();
}

}   // namespace lamina
