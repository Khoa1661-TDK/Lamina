// src/server/dialect.cpp - Hy4-flash's, Inkling 2's and Gemma 4's chat forms against Qwen's, ChatForm (dialect.hpp).
#include "dialect.hpp"
#include "frontend.hpp"
#include "lamina/gemma4/chat_tags.hpp"

#include <algorithm>
#include <cstdio>

namespace lamina {

namespace {
// Qwen's form: a call's start (its tag, then the function's), a thinking block's end before the answer
const std::string kQwenCallOpen = std::string(kCallStart) + "\n" + std::string(kFuncStart);
const std::string kQwenThinkClose = std::string(kThinkEnd) + "\n\n";
// Qwen's effort levels, lowest first (effort_kwargs')
const char* const kQwenEfforts[] = {"low", "medium", "high", "xhigh"};
// Qwen's vision tags: a picture's start and its pad, a video group's pad, their end; a video group as its processor
// writes it
const std::string kQwenVisionStart = "<|vision_start|>", kQwenImagePad = "<|image_pad|>",
                  kQwenVideoPad = "<|video_pad|>", kQwenVisionEnd = "<|vision_end|>";
const std::string kQwenVideoGroup = kQwenVisionStart + kQwenVideoPad + kQwenVisionEnd;

/// a named call's opening "<tool_call>\n<function=NAME>\n" in the server's Qwen-form text
struct CallOpening {
    std::string name;
    size_t end;   ///< where the opening ends
};
/// the named call's opening at `at` in `s`, or nullopt where none starts there
std::optional<CallOpening> call_opening_at(std::string_view s, size_t at) {
    if (s.compare(at, kQwenCallOpen.size(), kQwenCallOpen) != 0) return std::nullopt;
    const size_t name = at + kQwenCallOpen.size(), gt = s.find(">\n", name);
    if (gt != std::string_view::npos && s.find('<', name) > gt)
        return CallOpening{std::string(s.substr(name, gt - name)), gt + 2};
    return std::nullopt;
}

/// the line breaks Qwen's form has before its tags, which another form's text does not
void drop_trailing_newlines(std::string& out) {
    while (!out.empty() && out.back() == '\n') out.pop_back();
}

/// whether a request's template kwargs turn thinking off (enable_thinking false)
bool thinking_off(const json& kwargs) {
    const json& et = jget(kwargs, "enable_thinking");
    return et.is_boolean() && !et.get<bool>();
}
}   // namespace

std::optional<Hy4Tags> Hy4Tags::from_template(std::string_view src) {
    // {%- set HYTK = ':6124c78e' %} ... '<｜hy_start{}｜>'.format(HYTK)
    const size_t at = src.find("set HYTK = ");
    if (at == std::string_view::npos || src.find("hy_start") == std::string_view::npos) return std::nullopt;
    const size_t q = src.find_first_of("'\"", at);
    if (q == std::string_view::npos) return std::nullopt;
    const size_t e = src.find(src[q], q + 1);
    if (e == std::string_view::npos || e - q > 64) return std::nullopt;
    const std::string k(src.substr(q + 1, e - q - 1));
    Hy4Tags t;
    t.think_open = "<think" + k + ">";
    t.think_close = "</think" + k + ">";
    t.calls_open = "<tool_calls" + k + ">";
    t.calls_close = "</tool_calls" + k + ">";
    t.call_open = "<tool_call" + k + ">";
    t.call_close = "</tool_call" + k + ">";
    t.key_open = "<arg_key" + k + ">";
    t.key_close = "</arg_key" + k + ">";
    t.val_open = "<arg_value" + k + ">";
    t.val_close = "</arg_value" + k + ">";
    t.image_start = "<｜hy_image▁start" + k + "｜>";
    t.image_pad = "<｜hy_image▁pad" + k + "｜>";
    t.image_end = "<｜hy_image▁end" + k + "｜>";
    t.video_start = "<｜hy_video▁start" + k + "｜>";
    t.video_pad = "<｜hy_video▁pad" + k + "｜>";
    t.video_end = "<｜hy_video▁end" + k + "｜>";
    return t;
}

std::optional<std::string> TagTranslator::tag(std::string_view s) {
    const auto close_name = [&] {
        const bool was = name_;
        name_ = false;
        return std::string(was ? ">\n" : "");
    };
    if (s == t_.think_open) return std::string(kThinkStart) + "\n";
    if (s == t_.think_close) return kQwenThinkClose;
    if (s == t_.calls_open || s == t_.calls_close) return std::string();
    if (s == t_.call_open) {
        name_ = true;
        return kQwenCallOpen;
    }
    if (s == t_.key_open) return close_name() + std::string(kParamStart);
    if (s == t_.key_close) return std::string(">\n");
    if (s == t_.val_open) return std::string();
    if (s == t_.val_close) return std::string("\n</parameter>\n");
    if (s == t_.call_close) return close_name() + "</function>\n</tool_call>";
    return std::nullopt;
}

std::string TagTranslator::piece(std::string_view s) {
    if (s.size() > 4 && s.front() == '<' && s.back() == '>')
        if (std::optional<std::string> r = tag(s)) return *r;
    return std::string(s);
}

std::string TagTranslator::text(std::string_view s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t lt = s.find('<', i);
        if (lt == std::string_view::npos) break;
        const size_t gt = s.find('>', lt);
        if (gt == std::string_view::npos) break;
        if (std::optional<std::string> r = tag(s.substr(lt, gt + 1 - lt))) {
            out.append(s.substr(i, lt - i));
            out += *r;
            i = gt + 1;
        } else {
            out.append(s.substr(i, lt + 1 - i));
            i = lt + 1;
        }
    }
    out.append(s.substr(i));
    return out;
}

std::string qwen_to_hy4(std::string_view s, const Hy4Tags& t) {
    std::string out(s);
    auto replace = [&](std::string_view from, const std::string& to) {
        for (size_t at = 0; (at = out.find(from, at)) != std::string::npos; at += to.size())
            out.replace(at, from.size(), to);
    };
    // a call's opening: Hy4's call opening and the name (a malformed one's: Hy4's opening alone)
    for (size_t at = 0; (at = out.find(kQwenCallOpen, at)) != std::string::npos;) {
        const std::optional<CallOpening> call = call_opening_at(out, at);
        const size_t end = call ? call->end : at + kQwenCallOpen.size();
        const std::string to = t.calls_open + t.call_open + (call ? call->name : std::string());
        out.replace(at, end - at, to);
        at += to.size();
    }
    replace(kQwenThinkClose, t.think_close);
    replace(std::string(kThinkEnd), t.think_close);
    return out;
}

json hy4_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("enable_thinking");
    if (thinking_off(kwargs)) {
        out["reasoning_effort"] = "no_think";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string()) {
        const std::string v = e.get<std::string>();
        if (v == "medium" || v == "xhigh") out["reasoning_effort"] = "high";   // Qwen's levels: Hy4 has low, high, max
    }
    return out;
}

std::optional<BlockTags> BlockTags::from_template(std::string_view src) {
    BlockTags t;
    for (const std::string* tag : {&t.model, &t.think, &t.text, &t.end})
        if (src.find(*tag) == std::string_view::npos) return std::nullopt;
    // a picture's marker: the tag the template writes right after <|content_image|>
    if (const size_t at = src.find(t.image + "<|"); at != std::string_view::npos) {
        const size_t from = at + t.image.size(), to = src.find("|>", from);
        if (to != std::string_view::npos && to - from < 64) t.image_pad = std::string(src.substr(from, to + 2 - from));
    }
    return t;
}

std::string block_piece(std::string_view s, const BlockTags& t) {
    if (s == t.model) return std::string(1, kBlkModel);
    if (s == t.think) return std::string(1, kBlkThink);
    if (s == t.text) return std::string(1, kBlkText);
    if (s == t.call) return std::string(1, kBlkCall);
    if (s == t.end) return std::string(1, kBlkEnd);
    // a block of another kind (a tag the template writes for no reply, <|content_invoke_tool_text|>): its text is
    // the reply's
    if (s.size() > 12 && s.compare(0, 10, "<|content_") == 0 && s.compare(s.size() - 2, 2, "|>") == 0)
        return std::string(1, kBlkText);
    std::string out(s);
    out.erase(std::remove_if(out.begin(), out.end(), is_block_control), out.end());
    return out;
}

std::string blocks_control(std::string_view s, const BlockTags& t) {
    std::string out;
    const std::pair<const std::string*, char> tags[] = {
        {&t.model, kBlkModel}, {&t.think, kBlkThink}, {&t.text, kBlkText}, {&t.call, kBlkCall}, {&t.end, kBlkEnd}};
    for (size_t i = 0; i < s.size();) {
        bool hit = false;
        for (const auto& [tag, c] : tags)
            if (s.compare(i, tag->size(), *tag) == 0) {
                out.push_back(c);
                i += tag->size();
                hit = true;
                break;
            }
        if (hit) continue;
        if (!is_block_control(s[i])) out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string qwen_to_blocks(std::string_view s, const BlockTags& t, bool in_block) {
    std::string out;
    const std::string_view think = kThinkEnd;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, think.size(), think) == 0) {
            drop_trailing_newlines(out);
            if (in_block) out += t.end;
            in_block = false;
            i += think.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        if (const std::optional<CallOpening> call = call_opening_at(s, i)) {
            drop_trailing_newlines(out);
            if (in_block) out += t.end;
            out += t.model + call->name + t.call;
            in_block = true;
            i = call->end;
            continue;
        }
        out.push_back(s[i++]);
    }
    if (!in_block) drop_trailing_newlines(out);   // text outside a block is no part of the form
    return out;
}

json block_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("enable_thinking");
    if (thinking_off(kwargs)) {
        out["reasoning_effort"] = "none";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string() && e.get_ref<const std::string&>() == "xhigh")
        out["reasoning_effort"] = "high";   // Qwen's top level
    return out;
}

// ---- Gemma 4's form
namespace {
namespace g4 = gemma4;
// the tags Gemma4Translator reads as whole tokens in a text
constexpr std::string_view kG4Tags[] = {g4::kChannelOpen, g4::kChannelClose, g4::kCallOpen,
                                        g4::kCallClose,   g4::kQuote,        g4::kTurnOpen,
                                        g4::kTurnClose,   g4::kResponseOpen, g4::kResponseClose};
// a call's opening up to its name: "<|tool_call>call:"
const std::string kG4CallHead = std::string(g4::kCallOpen) + std::string(g4::kCallName);
const std::string kQwenParamClose = "\n</parameter>\n";
const std::string kQwenCallClose = std::string(kFuncEnd) + "\n" + std::string(kCallEnd);

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

/// a character inside a JSON string
void json_char(char c, std::string& out) {
    switch (c) {
        case '"': out += "\\\""; return;
        case '\\': out += "\\\\"; return;
        case '\n': out += "\\n"; return;
        case '\r': out += "\\r"; return;
        case '\t': out += "\\t"; return;
        default: break;
    }
    if ((unsigned char) c < 0x20) {
        char b[8];
        std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
        out += b;
    } else {
        out += c;
    }
}
}   // namespace

Gemma4Translator::Start Gemma4Translator::start_of(std::string_view end, bool thinking) {
    // a forced call's opening "<|tool_call>call:NAME{" ends the prompt: the reply starts at its first key
    if (const size_t call = end.rfind(g4::kCallOpen); call != std::string_view::npos && !end.empty() &&
                                                      end.back() == '{' &&
                                                      end.find(g4::kCallClose, call) == std::string_view::npos)
        return Start::kCallKey;
    if (ends_with(end, std::string(g4::kChannelOpen) + std::string(g4::kThought) + "\n")) return Start::kThought;
    return thinking ? Start::kMayOpen : Start::kText;
}

Gemma4Translator::Gemma4Translator(Start start) : st_(St::kText) {
    switch (start) {
        case Start::kText: break;
        case Start::kMayOpen: st_ = St::kMayOpen; break;
        case Start::kThought: st_ = St::kThought; break;
        case Start::kCallKey: st_ = St::kKey; break;
    }
}

std::string Gemma4Translator::text(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const std::string_view* hit = nullptr;
        if (s[i] == '<')
            for (const std::string_view& t : kG4Tags)
                if (s.compare(i, t.size(), t) == 0) {
                    hit = &t;
                    break;
                }
        if (hit == nullptr) {
            ch(s[i++], out);
            continue;
        }
        tag(*hit, out);
        i += hit->size();
    }
    return out;
}

void Gemma4Translator::end_call(std::string& out, bool in_param) {
    if (in_param) out += kQwenParamClose;
    out += kQwenCallClose;
    buf_.clear();
    stack_.clear();
    nkey_ = key_quote_ = key_quoted_ = nstr_ = false;
    st_ = St::kText;
}

void Gemma4Translator::open_call(std::string& out) {
    // its head "call:NAME", read up to the arguments' brace
    std::string_view name = strip(buf_);
    if (starts_with(name, g4::kCallName)) name.remove_prefix(g4::kCallName.size());
    out += kQwenCallOpen + std::string(strip(name)) + ">\n";
    buf_.clear();
}

/// no thought where one may open: the reasoning is empty
void Gemma4Translator::no_thought(std::string& out) {
    out += kQwenThinkClose;
    st_ = St::kText;
}

/// a channel's name follows; `first`: the reply's first channel, whose thought is the reasoning the parser reads
void Gemma4Translator::open_channel(bool first) {
    st_ = St::kChanHead;
    buf_.clear();
    swallow_ = first;
}

/// a channel no thought's: its tag dropped, its name so far read as it would be without it
void Gemma4Translator::channel_as_text(std::string& out) {
    const std::string held = std::exchange(buf_, {});
    st_ = std::exchange(swallow_, false) ? St::kMayOpen : St::kText;
    for (const char c : held) ch(c, out);
}

void Gemma4Translator::tag(std::string_view t, std::string& out) {
    switch (st_) {
        case St::kText: text_tag(t, out); return;
        case St::kMayOpen:
            if (t == g4::kChannelOpen) {
                open_channel(true);
                return;
            }
            no_thought(out);
            text_tag(t, out);
            return;
        case St::kChanHead: chan_head_tag(t, out); return;
        case St::kThought: thought_tag(t, out); return;
        case St::kDropChan:
            if (t == g4::kChannelClose) st_ = St::kText;
            return;
        case St::kNested: nested_tag(t, out); return;
        case St::kCallHead:
        case St::kKey:
        case St::kValue:
        case St::kStr:
        case St::kScalar:
        case St::kAfterValue:
        case St::kCallEnd: call_tag(t, out); return;
    }
}

/// a tag in the answer: a channel's or a call's opening; another tag (a turn's, a tool response's, a quote) its text,
/// a stray channel close dropped
void Gemma4Translator::text_tag(std::string_view t, std::string& out) {
    if (t == g4::kChannelOpen) {
        open_channel(false);
    } else if (t == g4::kCallOpen) {
        st_ = St::kCallHead;
        buf_.clear();
    } else if (t != g4::kChannelClose) {
        out += t;
    }
}

/// a tag right after a channel's name: an empty thought, else the channel no thought's
void Gemma4Translator::chan_head_tag(std::string_view t, std::string& out) {
    if (buf_ == g4::kThought && t == g4::kChannelClose) {
        buf_.clear();
        if (std::exchange(swallow_, false)) out += kQwenThinkClose;
        st_ = St::kText;
        return;
    }
    channel_as_text(out);
    tag(t, out);
}

/// a tag inside a thought: its close or a call ends it; another tag its text, a channel's opening dropped
void Gemma4Translator::thought_tag(std::string_view t, std::string& out) {
    if (t == g4::kChannelClose || t == g4::kCallOpen) {
        out += kQwenThinkClose;
        st_ = St::kText;
        if (t == g4::kCallOpen) tag(t, out);
    } else if (t != g4::kChannelOpen) {
        out += t;
    }
}

/// a tag in a call outside a nested value: a string's quotes, the call's close; inside a string its text, elsewhere
/// another tag dropped
void Gemma4Translator::call_tag(std::string_view t, std::string& out) {
    if (st_ == St::kKey && (t == g4::kQuote || key_quote_)) {   // a quoted key's quotes, a tag's text inside them
        if (t == g4::kQuote) key_quote_tag();
        else buf_ += t;
        return;
    }
    if (st_ == St::kStr) {
        if (t == g4::kQuote) st_ = St::kAfterValue;
        else out += t;
    } else if (st_ == St::kValue && t == g4::kQuote) {
        st_ = St::kStr;
    } else if (t == g4::kCallClose) {
        if (st_ == St::kCallHead) open_call(out);   // a head closed without its brace: a call without arguments
        end_call(out, st_ == St::kValue || st_ == St::kScalar || st_ == St::kAfterValue);
    }
}

/// a tag inside a nested value: a quote opens or closes a key or a string; inside them another tag is their text
void Gemma4Translator::nested_tag(std::string_view t, std::string& out) {
    if (t == g4::kQuote && nkey_) {
        key_quote_tag();
    } else if (nkey_ && key_quote_) {
        buf_ += t;
    } else if (t == g4::kQuote) {
        out += '"';
        nstr_ = !nstr_;
    } else if (nstr_) {
        for (const char c : t) json_char(c, out);
    } else if (t == g4::kCallClose) {
        end_call(out, true);
    }
}

void Gemma4Translator::chan_head(char c, std::string& out) {
    buf_ += c;
    const std::string_view th = g4::kThought;
    if (buf_.size() <= th.size() && th.compare(0, buf_.size(), buf_) == 0) return;   // "thought" so far
    if (buf_.size() == th.size() + 1 && starts_with(buf_, th) && is_space(c)) {
        // a thought: the reply's first is the reasoning the parser reads already; one after the answer began is
        // dropped
        buf_.clear();
        st_ = std::exchange(swallow_, false) ? St::kThought : St::kDropChan;
        return;
    }
    channel_as_text(out);
}

void Gemma4Translator::open_nested(char c, std::string& out) {
    stack_ += c;
    nkey_ = c == '{';   // a dict's key comes first
    out += c;
}

void Gemma4Translator::nested(char c, std::string& out) {
    const auto close = [&] {
        out += c;
        stack_.pop_back();
        nkey_ = key_quoted_ = false;
        if (stack_.empty()) st_ = St::kAfterValue;
    };
    if (nstr_) {
        json_char(c, out);
        return;
    }
    if (nkey_) {   // a dict's bare (or quoted) key, up to its colon
        if (key_quote_) {
            buf_ += c;
        } else if (is_space(c) && (buf_.empty() || key_quoted_)) {   // (around the key)
        } else if (buf_.empty() && !key_quoted_ && c == '}') {
            close();
        } else if (c != ':') {
            buf_ += c;
        } else {
            out += '"';
            for (const char k : key_quoted_ ? buf_ : strip(buf_)) json_char(k, out);
            out += "\":";
            buf_.clear();
            nkey_ = key_quoted_ = false;
        }
        return;
    }
    switch (c) {
        case '{':
        case '[': open_nested(c, out); return;
        case '}':
        case ']': close(); return;
        case ',':
            out += c;
            nkey_ = stack_.back() == '{';
            return;
        default:
            if (!is_space(c)) out += c;   // a number, a boolean or null
    }
}

/// a top-level key's character, up to its colon (a quoted key's text as it is, a bare one's stripped); '}' before
/// one: the arguments end
void Gemma4Translator::key(char c, std::string& out) {
    if (key_quote_) {
        buf_ += c;
    } else if (buf_.empty() && !key_quoted_ && c == '}') {
        st_ = St::kCallEnd;
    } else if (is_space(c) && (buf_.empty() || key_quoted_)) {   // (around the key)
    } else if (c == ',' && buf_.empty() && !key_quoted_) {       // (the value's comma before it)
    } else if (c != ':') {
        buf_ += c;
    } else {
        out += std::string(kParamStart) + (key_quoted_ ? buf_ : std::string(strip(buf_))) + ">\n";
        buf_.clear();
        key_quoted_ = false;
        st_ = St::kValue;
    }
}

/// a key's quote tag: it opens or closes the key's text
void Gemma4Translator::key_quote_tag() {
    key_quote_ = !key_quote_;
    key_quoted_ = true;
}

/// a top-level value's first character: a nested value's bracket, else a scalar's (a string opens with a quote tag)
void Gemma4Translator::value_start(char c, std::string& out) {
    if (is_space(c)) return;
    if (c == '{' || c == '[') {
        st_ = St::kNested;
        open_nested(c, out);
        return;
    }
    st_ = St::kScalar;
    scalar(c, out);
}

/// a number's, a boolean's or null's character, up to the value's end
void Gemma4Translator::scalar(char c, std::string& out) {
    if (!close_value(c, out) && !is_space(c)) out += c;
}

/// whether `c` ends a top-level value, its parameter closed: ',' (a key follows) or '}' (the arguments end)
bool Gemma4Translator::close_value(char c, std::string& out) {
    if (c != ',' && c != '}') return false;
    out += kQwenParamClose;
    st_ = c == ',' ? St::kKey : St::kCallEnd;
    return true;
}

void Gemma4Translator::ch(char c, std::string& out) {
    switch (st_) {
        case St::kText:
        case St::kThought:
        case St::kStr: out += c; return;
        case St::kMayOpen:
            no_thought(out);
            out += c;
            return;
        case St::kChanHead: chan_head(c, out); return;
        case St::kDropChan:
        case St::kCallEnd: return;
        case St::kCallHead:
            if (c == '{') {
                open_call(out);
                st_ = St::kKey;
            } else {
                buf_ += c;
            }
            return;
        case St::kKey: key(c, out); return;
        case St::kValue: value_start(c, out); return;
        case St::kScalar: scalar(c, out); return;
        case St::kAfterValue: close_value(c, out); return;
        case St::kNested: nested(c, out); return;
    }
}

std::string qwen_to_gemma4(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (const std::optional<CallOpening> call = call_opening_at(s, i)) {
            drop_trailing_newlines(out);   // (the blank line Qwen's form has)
            out += kG4CallHead + call->name + "{";
            i = call->end;
            continue;
        }
        if (s.compare(i, kThinkEnd.size(), kThinkEnd) == 0) {   // the close of thinking, "\n<channel|>" as the
                                                                // template writes it
            if (out.empty() || out.back() != '\n') out += '\n';
            out += g4::kChannelClose;
            i += kThinkEnd.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        out += s[i++];
    }
    return out;
}

json gemma4_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("reasoning_effort");
    out["enable_thinking"] = !thinking_off(kwargs);
    return out;
}

// ---- the template's form
namespace {
/// a Gemma 4 template: it writes a call's opening
bool is_gemma4_template(std::string_view source) { return source.find(kG4CallHead) != std::string_view::npos; }

/// Qwen's form's text in its compact flavor: the close of thinking "\n</think>\n\n" as "</think>" alone
std::string compact_think_close(std::string_view text) {
    std::string out(text);
    const std::string close = "\n" + kQwenThinkClose;
    for (size_t at = out.find(close); at != std::string::npos; at = out.find(close, at + kThinkEnd.size()))
        out.replace(at, close.size(), kThinkEnd);
    return out;
}

/// a request's template kwargs in Qwen's form: an effort level the template refuses (`refused_levels`) as the next one
/// up it takes, else the next one down
json qwen_kwargs(const json& kwargs, const std::vector<std::string>& refused_levels) {
    const json& e = jget(kwargs, "reasoning_effort");
    auto refused = [&](std::string_view level) {
        return std::find(refused_levels.begin(), refused_levels.end(), level) != refused_levels.end();
    };
    if (!e.is_string() || !refused(e.get_ref<const std::string&>())) return kwargs;
    const size_t n = std::size(kQwenEfforts);
    size_t at = 0;
    while (at < n && e.get_ref<const std::string&>() != kQwenEfforts[at]) ++at;
    std::optional<size_t> take;
    for (size_t k = at + 1; k < n && !take; ++k)
        if (!refused(kQwenEfforts[k])) take = k;
    for (size_t k = at; k-- > 0 && !take;)
        if (!refused(kQwenEfforts[k])) take = k;
    json out = kwargs;
    if (take) out["reasoning_effort"] = kQwenEfforts[*take];
    return out;
}
}   // namespace

ChatForm ChatForm::of_template(std::string_view source) {
    ChatForm f;
    if (std::optional<Hy4Tags> hy4_tags = Hy4Tags::from_template(source)) {
        f.kind_ = Kind::kHy4;
        f.hy4_ = std::move(*hy4_tags);
    } else if (std::optional<BlockTags> block_tags = BlockTags::from_template(source)) {
        f.kind_ = Kind::kBlocks;
        f.blocks_ = std::move(*block_tags);
    } else if (is_gemma4_template(source)) {
        f.kind_ = Kind::kGemma4;
    } else {   // Qwen's: its flavor and the effort levels its template refuses, by renders of it
        const std::optional<std::string> off = probe_generation_prompt(source, {{"enable_thinking", false}});
        f.compact_ = off && ends_with(*off, std::string(kThinkStart) + std::string(kThinkEnd));
        for (const char* level : kQwenEfforts)
            if (!probe_generation_prompt(source, {{"reasoning_effort", level}})) f.refused_.emplace_back(level);
        if (f.refused_.size() == std::size(kQwenEfforts)) f.refused_.clear();   // it renders none: as it is
    }
    return f;
}

std::string ChatForm::to_model(std::string_view text, bool in_block) const {
    switch (kind_) {
        case Kind::kHy4: return qwen_to_hy4(text, hy4_);
        case Kind::kBlocks: return qwen_to_blocks(text, blocks_, in_block);
        case Kind::kGemma4: return qwen_to_gemma4(text);
        case Kind::kQwen: break;
    }
    return compact_ ? compact_think_close(text) : std::string(text);
}

std::string ChatForm::to_parser(std::string_view text) const {
    // Hy4's and Gemma 4's replies reach the parser in Qwen's form already (Pieces)
    if (kind_ == Kind::kBlocks) return blocks_control(qwen_to_blocks(text, blocks_, false), blocks_);
    return std::string(text);
}

std::string ChatForm::qwen_text(std::string_view text) const {
    switch (kind_) {
        case Kind::kHy4: return TagTranslator(hy4_).text(text);
        case Kind::kGemma4: return Gemma4Translator().text(text);
        case Kind::kBlocks:
        case Kind::kQwen: break;
    }
    return std::string(text);
}

std::vector<std::string_view> ChatForm::stop_texts() const {
    if (kind_ == Kind::kGemma4)
        return std::vector<std::string_view>(std::begin(g4::kReplyEnds), std::end(g4::kReplyEnds));
    return {kImEnd, kEndOfText};
}

json ChatForm::kwargs(const json& kwargs) const {
    switch (kind_) {
        case Kind::kHy4: return hy4_kwargs(kwargs);
        case Kind::kBlocks: return block_kwargs(kwargs);
        case Kind::kGemma4: return gemma4_kwargs(kwargs);
        case Kind::kQwen: break;
    }
    return qwen_kwargs(kwargs, refused_);
}

ChatForm::MediaTags ChatForm::media_tags() const {
    switch (kind_) {
        case Kind::kHy4: return {hy4_.image_start, hy4_.image_pad, hy4_.video_pad, ""};
        // a block form's picture block and the marker its template writes after the block's tag, no place for a video
        case Kind::kBlocks: return {blocks_.image, blocks_.image_pad, "", ""};
        case Kind::kGemma4:
            return {std::string(g4::kImageStart), std::string(g4::kImagePad), "", std::string(g4::kImageEnd)};
        case Kind::kQwen: break;
    }
    return {kQwenVisionStart, kQwenImagePad, kQwenVideoPad, ""};
}

std::string ChatForm::video_marker() const {
    return kind_ == Kind::kHy4 ? hy4_.video_start + hy4_.video_pad + hy4_.video_end : kQwenVideoGroup;
}

std::string ChatForm::video_text(int groups, const std::vector<double>& times) const {
    // Qwen3VLProcessor's: "<1.5 seconds><|vision_start|>" pads "<|vision_end|>" a pair of frames; the HunYuan team's
    // HY4 processor's: "<1.5 seconds><｜hy_image▁start｜>" pads "<｜hy_image▁end｜>" a frame, inside the video's own
    // tags
    const bool is_hy4 = kind_ == Kind::kHy4;
    const std::string group = is_hy4 ? hy4_.image_start + hy4_.video_pad + hy4_.image_end : kQwenVideoGroup;
    std::string out = is_hy4 ? hy4_.video_start : std::string();
    for (int g = 0; g < groups; ++g) {
        char t[64];
        std::snprintf(t, sizeof t, "<%.1f seconds>", g < (int) times.size() ? times[(size_t) g] : 0.0);
        out += t;
        out += group;
    }
    if (is_hy4) out += hy4_.video_end;
    return out;
}

std::optional<bool> ChatForm::thinks_after(std::string_view last_piece) const {
    switch (kind_) {
        case Kind::kHy4: return last_piece == hy4_.think_open;   // its last tag says
        case Kind::kGemma4:
            if (last_piece == g4::kChannelClose || last_piece == g4::kResponseClose) return false;
            break;
        case Kind::kBlocks:
        case Kind::kQwen: break;
    }
    return std::nullopt;
}

ChatForm::Pieces::Pieces(const ChatForm& form, std::string_view prompt_end, bool thinking)
    : kind_(form.kind_), blocks_(form.blocks()) {
    if (kind_ == Kind::kHy4) hy4_.emplace(form.hy4_);
    if (kind_ == Kind::kGemma4) gemma4_.emplace(Gemma4Translator::start_of(prompt_end, thinking));
}

std::string ChatForm::Pieces::piece(std::string_view s) {
    switch (kind_) {
        case Kind::kHy4: return hy4_->piece(s);
        case Kind::kBlocks: return block_piece(s, *blocks_);
        case Kind::kGemma4: return gemma4_->text(s);
        case Kind::kQwen: break;
    }
    return std::string(s);
}

std::vector<int32_t> expand_media_pads(const std::vector<int32_t>& ids, const MediaTokens& media,
                                       const std::vector<int64_t>& rows) {
    const char* const mismatch = "the prompt and its images do not match";
    const bool wrapped = media.end >= 0;   // each pad between the start and the end (Gemma 4's)
    std::vector<int32_t> out;
    size_t k = 0;
    for (size_t j = 0; j < ids.size(); ++j) {
        const int32_t t = ids[j];
        const bool pad = t == media.pad || t == media.video_pad;
        if (pad && (wrapped || (j > 0 && ids[j - 1] == media.start))) {
            if (k == rows.size()) throw RequestError(mismatch);
            if (wrapped) out.push_back(media.start);
            out.insert(out.end(), (size_t) rows[k++], t);
            if (wrapped) out.push_back(media.end);
        } else if (t == media.pad) {
            out.insert(out.end(), media.pad_text.begin(), media.pad_text.end());
        } else if (t == media.video_pad) {
            out.insert(out.end(), media.video_pad_text.begin(), media.video_pad_text.end());
        } else {
            out.push_back(t);
        }
    }
    if (k != rows.size()) throw RequestError(mismatch);
    return out;
}

}   // namespace lamina
