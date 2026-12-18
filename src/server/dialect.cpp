// src/server/dialect.cpp - Hy4-flash's and Inkling 2's chat forms against Qwen's, ChatForm (dialect.hpp).
#include "dialect.hpp"
#include "frontend.hpp"

#include <algorithm>
#include <cstdio>

namespace lamina {

namespace {
// Qwen's form: a call's start (its tag, then the function's), a thinking block's end before the answer
const std::string kQwenCallOpen = std::string(kCallStart) + "\n" + std::string(kFuncStart);
const std::string kQwenThinkClose = std::string(kThinkEnd) + "\n\n";
// Qwen's effort levels, lowest first (effort_kwargs')
const char* const kQwenEfforts[] = {"low", "medium", "high", "xhigh"};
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
    // a named call's opening "<tool_call>\n<function=NAME>\n": Hy4's call opening and the name
    const std::string_view fs = kQwenCallOpen;
    for (size_t at = 0; (at = out.find(fs, at)) != std::string::npos;) {
        size_t end = at + fs.size();
        const size_t gt = out.find(">\n", end);
        std::string name;
        if (gt != std::string::npos && out.find('<', end) > gt) {
            name = out.substr(end, gt - end);
            end = gt + 2;
        }
        const std::string to = t.calls_open + t.call_open + name;
        out.replace(at, end - at, to);
        at += to.size();
    }
    replace(kQwenThinkClose, t.think_close);
    replace(std::string(kThinkEnd), t.think_close);
    return out;
}

json hy4_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    const json& et = jget(out, "enable_thinking");
    const bool off = et.is_boolean() && !et.get<bool>();
    if (out.is_object() && out.contains("enable_thinking")) out.erase("enable_thinking");
    if (off) {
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
    const std::string_view think = kThinkEnd, call = kQwenCallOpen;
    auto drop_newlines = [&] {   // the newlines Qwen's form has around its tags are not this form's
        while (!out.empty() && out.back() == '\n') out.pop_back();
    };
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, think.size(), think) == 0) {
            drop_newlines();
            if (in_block) out += t.end;
            in_block = false;
            i += think.size();
            while (i < s.size() && s[i] == '\n') ++i;
            continue;
        }
        if (s.compare(i, call.size(), call) == 0) {
            const size_t name = i + call.size(), gt = s.find(">\n", name);
            if (gt != std::string_view::npos && s.find('<', name) > gt) {
                drop_newlines();
                if (in_block) out += t.end;
                out += t.model + std::string(s.substr(name, gt - name)) + t.call;
                in_block = true;
                i = gt + 2;
                continue;
            }
        }
        out.push_back(s[i++]);
    }
    if (!in_block) drop_newlines();   // text outside a block is no part of the form
    return out;
}

json block_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    const json& et = jget(out, "enable_thinking");
    const bool off = et.is_boolean() && !et.get<bool>();
    if (out.contains("enable_thinking")) out.erase("enable_thinking");
    if (off) {
        out["reasoning_effort"] = "none";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string() && e.get_ref<const std::string&>() == "xhigh")
        out["reasoning_effort"] = "high";   // Qwen's top level
    return out;
}

// ---- the template's form
ChatForm ChatForm::of_template(std::string_view source) {
    ChatForm f;
    f.hy4_ = Hy4Tags::from_template(source);
    if (!f.hy4_) f.blocks_ = BlockTags::from_template(source);
    if (f.qwen()) {
        const std::optional<std::string> off = probe_generation_prompt(source, {{"enable_thinking", false}});
        f.bracket_think_ = source.find("[THINK]") != std::string_view::npos &&
                           source.find("[/THINK]") != std::string_view::npos &&
                           source.find("[/INST]") != std::string_view::npos;
        f.nemo_tools_ = f.bracket_think_ && source.find(kNemoCalls) != std::string_view::npos &&
                        source.find(kNemoArgs) != std::string_view::npos;
        f.compact_ = f.bracket_think_ || (off && ends_with(*off, std::string(kThinkStart) + std::string(kThinkEnd)));
        for (const char* level : kQwenEfforts)
            if (!probe_generation_prompt(source, {{"reasoning_effort", level}})) f.refused_.emplace_back(level);
        if (f.refused_.size() == std::size(kQwenEfforts)) f.refused_.clear();   // it renders none: as it is
    }
    return f;
}

std::string ChatForm::to_model(std::string_view text, bool in_block) const {
    if (blocks_) return qwen_to_blocks(text, *blocks_, in_block);
    if (hy4_) return qwen_to_hy4(text, *hy4_);
    std::string out(text);
    if (!compact_) return out;
    const std::string close = "\n" + kQwenThinkClose;   // the close of thinking: "\n</think>\n\n"
    for (size_t at = out.find(close); at != std::string::npos; at = out.find(close, at + kThinkEnd.size()))
        out.replace(at, close.size(), bracket_think_ ? "[/THINK]" : kThinkEnd);
    if (nemo_tools_) {
        // forced_call opens either a named call or just the list of choices.
        const size_t at = out.find(kQwenCallOpen);
        if (at != std::string::npos) {
            std::string name = out.substr(at + kQwenCallOpen.size());
            out.resize(at);
            out += kNemoCalls;
            if (name.ends_with(">\n")) {
                name.resize(name.size() - 2);
                out += name;
                out += kNemoArgs;
            }
        }
    }
    return out;
}

std::string ChatForm::to_parser(std::string_view text) const {
    // Hy4's reply reaches the parser in Qwen's form already (Pieces)
    return blocks_ ? blocks_control(qwen_to_blocks(text, *blocks_, false), *blocks_) : std::string(text);
}

std::string ChatForm::qwen_text(std::string_view text) const {
    return hy4_ ? TagTranslator(*hy4_).text(text) : std::string(text);
}

json ChatForm::kwargs(const json& kwargs) const {
    if (hy4_) return hy4_kwargs(kwargs);
    if (blocks_) return block_kwargs(kwargs);
    const json& e = jget(kwargs, "reasoning_effort");
    auto refused = [&](std::string_view level) {
        return std::find(refused_.begin(), refused_.end(), level) != refused_.end();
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

ChatForm::MediaTags ChatForm::media_tags() const {
    // a block form's picture block and the marker its template writes after the block's tag, no place for a video
    if (blocks_) return {blocks_->image, blocks_->image_pad, ""};
    if (hy4_) return {hy4_->image_start, hy4_->image_pad, hy4_->video_pad};
    return {"<|vision_start|>", "<|image_pad|>", "<|video_pad|>"};
}

std::string ChatForm::video_marker() const {
    return hy4_ ? hy4_->video_start + hy4_->video_pad + hy4_->video_end
                : std::string("<|vision_start|><|video_pad|><|vision_end|>");
}

std::string ChatForm::video_text(int groups, const std::vector<double>& times) const {
    // Qwen3VLProcessor's: "<1.5 seconds><|vision_start|>" pads "<|vision_end|>" a pair of frames; the HunYuan team's
    // HY4 processor's: "<1.5 seconds><｜hy_image▁start｜>" pads "<｜hy_image▁end｜>" a frame, inside the video's own
    // tags
    std::string out = hy4_ ? hy4_->video_start : std::string();
    for (int g = 0; g < groups; ++g) {
        char t[64];
        std::snprintf(t, sizeof t, "<%.1f seconds>", g < (int) times.size() ? times[(size_t) g] : 0.0);
        out += t;
        out += hy4_ ? hy4_->image_start + hy4_->video_pad + hy4_->image_end
                    : std::string("<|vision_start|><|video_pad|><|vision_end|>");
    }
    if (hy4_) out += hy4_->video_end;
    return out;
}

std::optional<bool> ChatForm::thinks_after(std::string_view last_piece) const {
    // The template has no enable_thinking switch. The first reply token decides.
    if (bracket_think_ && (last_piece == "[/INST]" || last_piece == "[/TOOL_RESULTS]")) return true;
    if (hy4_) return last_piece == hy4_->think_open;   // its last tag says
    return std::nullopt;
}

ChatForm::Pieces::Pieces(const ChatForm& form)
    : blocks_(form.blocks()), bracket_think_(form.bracket_think_ && !form.nemo_tools_) {
    if (form.hy4_) tr_.emplace(*form.hy4_);
}

std::string ChatForm::Pieces::piece(std::string_view s) {
    if (bracket_think_ && !s.empty()) {
        // The parser starts in reasoning. Only the first token may open it.
        if (first_) {
            first_ = false;
            if (s == "[THINK]") return {};
            if (s != "[/THINK]") return std::string(kThinkEnd) + std::string(s);
        }
        if (s == "[/THINK]") return kQwenThinkClose;
    }
    if (blocks_) return block_piece(s, *blocks_);
    return tr_ ? tr_->piece(s) : std::string(s);
}

}   // namespace lamina
