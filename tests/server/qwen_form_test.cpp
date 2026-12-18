// tests/server/qwen_form_test.cpp - Qwen's chat form under templates of its two kinds, small ones written here: Qwen4's
// compact flavor ("<think>" + reasoning + "</think>" + answer; with thinking off "<think></think>") and effort levels
// (xhigh, high its default, low, off; medium refused), Qwen3.5's line breaks around the tags and levels (low, medium,
// xhigh its default, high read as xhigh): the flavor found, a request's effort as the template takes it, rendered, the
// server's close of thinking in the flavor, replies of the compact flavor through the output parser, whole and a
// character at a time, a system message after the first, kept in place where the compact flavor's template takes
// it, and each template's own effort sentences. (CPU only.)
#include "check.hpp"
#include "dialect.hpp"
#include "frontend.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using lamina::Event;
using lamina::EventKind;
using lamina::json;

namespace {

// Qwen4's: the levels it takes, thinking off as effort off, the system turn saying the effort
const char* const kQwen4 = R"({%- set effort = reasoning_effort | default('high') -%}
{%- if enable_thinking is defined and enable_thinking is false -%}{%- set effort = 'off' -%}{%- endif -%}
{%- if effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ effort ~ '.') -}}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%})";

// Qwen3.5's (Qwen3.8-Flash-Next's): high read as xhigh
const char* const kQwen35 = R"({%- set effort = reasoning_effort | default('xhigh') -%}
{%- if effort == 'high' -%}{%- set effort = 'xhigh' -%}{%- endif -%}
{%- if effort not in ('xhigh', 'medium', 'low') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ effort ~ '.') -}}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' -}}
    {%- else -%}{{- '<think>\n' -}}{%- endif -%}
{%- endif -%})";

// one that takes low and medium alone: a level above them is the nearest below
const char* const kLowMedium = R"({%- if reasoning_effort is defined and reasoning_effort not in ('low', 'medium') -%}
    {{- raise_exception('no') -}}
{%- endif -%}
{{- reasoning_effort | default('none') -}})";

const json kUser = json::array({{{"role", "user"}, {"content", "Hi"}}});

/// the prompt for a request's reasoning_effort, its kwargs through the form as the server's
std::string prompt(const char* source, const json& effort) {
    const lamina::ChatForm form = lamina::ChatForm::of_template(source);
    const lamina::ChatTemplate tpl(source, form);
    return tpl.render(kUser, nullptr, true, form.kwargs(lamina::effort_kwargs(effort)));
}

bool ends_with(const std::string& s, const std::string& end) {
    return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

const json kTools = json::parse(R"([{"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}}}])");
const std::string kParis =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
const std::string kRome =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n2"
    "\n</parameter>\n</function>\n</tool_call>";

struct Got {
    std::string reasoning, content;
    std::vector<json> calls;   ///< {"name", "arguments"} each
    bool operator==(const Got&) const = default;
};

/// a reply through the output parser `step` bytes at a time (ASCII here), streamed calls on
Got parse(const std::string& reply, bool compact, bool thinking, size_t step) {
    const std::unique_ptr<lamina::OutputParser> p =
        lamina::make_output_parser(false, thinking, kTools, true, false, compact);
    Got g;
    auto take = [&](const std::vector<Event>& evs) {
        for (const Event& e : evs) {
            if (e.kind == EventKind::kReasoning) g.reasoning += e.text;
            else if (e.kind == EventKind::kContent) g.content += e.text;
            else if (e.kind == EventKind::kToolCall)
                g.calls.push_back({{"name", e.call->name}, {"arguments", e.call->arguments}});
        }
    };
    for (size_t i = 0; i < reply.size(); i += step) take(p->feed(std::string_view(reply).substr(i, step)));
    take(p->finish("stop"));
    return g;
}

/// the reply gives `want` whole and a character at a time
bool parses(const std::string& reply, bool compact, bool thinking, const Got& want) {
    for (const size_t step : {reply.size(), (size_t) 1}) {
        const Got g = parse(reply, compact, thinking, step);
        if (g == want) continue;
        std::fprintf(stderr, "%s (step %zu): reasoning %s content %s calls %s\n", reply.c_str(), step,
                     json(g.reasoning).dump().c_str(), json(g.content).dump().c_str(), json(g.calls).dump().c_str());
        return false;
    }
    return true;
}

}   // namespace

int main() {
    const auto nemo = lamina::ChatForm::of_template("[INST]x[/INST][THINK]y[/THINK]");
    CHECK(nemo.thinks_after("[/INST]") == true);
    CHECK(nemo.to_model("\n</think>\n\n", false) == "[/THINK]");
    lamina::ChatForm::Pieces pieces(nemo), direct(nemo);
    std::string reply;
    for (const char* token : {"[THINK]", "steps", "[/THINK]", "answer"}) reply += pieces.piece(token);
    CHECK(parses(reply, nemo.compact_think(), true, {"steps", "answer", {}}));
    CHECK(parses(direct.piece("answer"), nemo.compact_think(), true, {"", "answer", {}}));

    // NemoChonk reads wrapped schemas and emits individual special tokens.
    const char* native = R"({% for t in tools or [] %}[AVAILABLE_TOOLS]{{ t.function | tojson }}{% endfor %}
[INST]x[/INST][THINK]y[/THINK][TOOL_CALLS][ARGS])";
    const auto nf = lamina::ChatForm::of_template(native);
    CHECK(nf.nemo_tools());
    CHECK(nf.thinks_after("[/TOOL_RESULTS]") == true);
    CHECK(nf.to_model("<tool_call>\n<function=", false) == "[TOOL_CALLS]");
    CHECK(nf.to_model("\n</think>\n\n<tool_call>\n<function=Bash>\n", false) == "[/THINK][TOOL_CALLS]Bash[ARGS]");
    const auto shell = json::parse(R"([{"name":"Bash","parameters":{"properties":{"command":{"type":"string"}}}}])");
    const auto rendered = lamina::ChatTemplate(native, nf).render(kUser, shell);
    CHECK(rendered.find("Bash") != std::string::npos && rendered.find("command") != std::string::npos);
    auto native_parse = [&](const std::vector<std::string>& tokens, const json& tools, std::string_view reason) {
        auto parser = lamina::make_output_parser(nf, true, tools, true, false);
        lamina::ChatForm::Pieces detok(nf);
        Got g;
        auto accept = [&](const std::vector<Event>& events) {
            for (const auto& e : events) {
                if (e.kind == EventKind::kContent) g.content += e.text;
                else if (e.kind == EventKind::kReasoning) g.reasoning += e.text;
                else if (e.kind == EventKind::kToolCall)
                    g.calls.push_back({{"name", e.call->name}, {"arguments", e.call->arguments}});
                else CHECK(false);   // never forward incomplete JSON to a client
            }
        };
        for (const auto& token : tokens) accept(parser->feed(detok.piece(token)));
        accept(parser->finish(reason));
        return g;
    };
    const std::vector<std::string> bash = {"[TOOL_CALLS]", "Ba", "sh", "[ARGS]", R"({"command":)",
                                           R"("grep -n \"base\\s\\*=\" file"})"};
    const Got command = native_parse(bash, shell, "stop");
    CHECK(command.content.empty() && command.reasoning.empty() && command.calls.size() == 1);
    if (!command.calls.empty())
        CHECK(command.calls[0]["arguments"]["command"] == R"(grep -n "base\s\*=" file)");
    CHECK(native_parse(bash, shell, "length").calls.empty());
    CHECK(native_parse(bash, nullptr, "stop").content.starts_with("[TOOL_CALLS]Bash[ARGS]"));
    CHECK(native_parse({"[TOOL_", "CALLS]", "Bash", "[ARGS]", "{}"}, shell, "stop").calls.empty());
    const auto two = native_parse({"[THINK]", "plan", "[/THINK]", "Checking.", "[TOOL_CALLS]", "Bash", "[ARGS]",
                                   R"({"nested":[1,{"a":"}"}]})", "[TOOL_CALLS]", "Bash", "[ARGS]", "{}"},
                                  shell, "stop");
    CHECK(two.reasoning == "plan" && two.content == "Checking." && two.calls.size() == 2);
    CHECK(native_parse({"[THINK]", "[TOOL_CALLS]", "Bash", "[ARGS]", "{}", "[/THINK]"}, shell, "stop").calls.empty());
    for (const auto& bad : std::vector<std::vector<std::string>>{
             {"[TOOL_CALLS]", "Bash", "[ARGS]", R"({"command":"grep -n "base\s\*=" file"})"},
             {"[TOOL_CALLS]", "Bash", "[ARGS]", R"({"command":"grep \s"})"},
             {"[TOOL_CALLS]", "Bash", "[ARGS]", "[]"},
             {"[TOOL_CALLS]", "unknown", "[ARGS]", "{}"}}) {
        try {
            native_parse(bad, shell, "stop");
            CHECK(false);
        } catch (const lamina::ToolCallError&) {}
    }

    // a request's levels as Qwen's: high is high (Qwen4's own), off and none are no thinking
    CHECK(lamina::effort_kwargs("off") == json({{"enable_thinking", false}}));
    CHECK(lamina::effort_kwargs("none") == json({{"enable_thinking", false}}));
    CHECK(lamina::effort_kwargs("medium") == json({{"reasoning_effort", "medium"}}));
    CHECK(lamina::effort_kwargs("high") == json({{"reasoning_effort", "high"}}));
    CHECK(lamina::effort_kwargs("xhigh") == json({{"reasoning_effort", "xhigh"}}));
    CHECK(lamina::effort_kwargs("max") == json({{"reasoning_effort", "xhigh"}}));
    CHECK(lamina::budget_effort(1000) == json({{"reasoning_effort", "low"}}));
    CHECK(lamina::budget_effort(4000) == json({{"reasoning_effort", "medium"}}));
    CHECK(lamina::budget_effort(32000) == json({{"reasoning_effort", "high"}}));

    // Qwen4's: medium, which it refuses, is its high; its own levels as they are
    const lamina::ChatForm q4 = lamina::ChatForm::of_template(kQwen4);
    CHECK(q4.qwen());
    CHECK(q4.kwargs({{"reasoning_effort", "medium"}}) == json({{"reasoning_effort", "high"}}));
    for (const char* level : {"low", "high", "xhigh"})
        CHECK(q4.kwargs({{"reasoning_effort", level}}) == json({{"reasoning_effort", level}}));
    CHECK(q4.kwargs({{"enable_thinking", false}}) == json({{"enable_thinking", false}}));
    CHECK(q4.kwargs(json::object()) == json::object());
    const std::string sys = "<|im_start|>system\nReasoning effort is set to ";
    CHECK(prompt(kQwen4, "medium").find(sys + "high.") == 0);
    CHECK(prompt(kQwen4, "high").find(sys + "high.") == 0);
    CHECK(prompt(kQwen4, "xhigh").find(sys + "xhigh.") == 0);
    CHECK(prompt(kQwen4, "low").find(sys + "low.") == 0);
    CHECK(prompt(kQwen4, nullptr).find(sys + "high.") == 0);
    for (const char* off : {"off", "none"}) {
        const std::string p = prompt(kQwen4, off);
        CHECK(p.find(sys + "off.") == 0 && ends_with(p, "<|im_start|>assistant\n<think></think>"));
    }

    // Qwen3.5's: every level taken, high as the template reads it
    const lamina::ChatForm q35 = lamina::ChatForm::of_template(kQwen35);
    for (const char* level : {"low", "medium", "high", "xhigh"})
        CHECK(q35.kwargs({{"reasoning_effort", level}}) == json({{"reasoning_effort", level}}));
    CHECK(prompt(kQwen35, "high").find(sys + "xhigh.") == 0);
    CHECK(prompt(kQwen35, "medium").find(sys + "medium.") == 0);
    CHECK(ends_with(prompt(kQwen35, "off"), "<think>\n\n</think>\n\n"));

    // nothing above the level taken: the nearest below; a template that renders none of them keeps them
    const lamina::ChatForm lm = lamina::ChatForm::of_template(kLowMedium);
    CHECK(lm.kwargs({{"reasoning_effort", "xhigh"}}) == json({{"reasoning_effort", "medium"}}));
    CHECK(lm.kwargs({{"reasoning_effort", "high"}}) == json({{"reasoning_effort", "medium"}}));
    CHECK(lm.kwargs({{"reasoning_effort", "low"}}) == json({{"reasoning_effort", "low"}}));
    const lamina::ChatForm broken = lamina::ChatForm::of_template("{{ raise_exception('never') }}");
    CHECK(broken.kwargs({{"reasoning_effort", "medium"}}) == json({{"reasoning_effort", "medium"}}));
    CHECK(lamina::ChatForm::of_template("").kwargs({{"reasoning_effort", "xhigh"}}) ==
          json({{"reasoning_effort", "xhigh"}}));

    // the flavor: Qwen4's generation prompt with thinking off ends "<think></think>", Qwen3.5's "</think>\n\n"
    CHECK(q4.compact_think());
    CHECK(!q35.compact_think() && !lm.compact_think() && !broken.compact_think());
    // the server's close of thinking (a budget's wrap-up, a forced call after it) without the line breaks
    CHECK(q4.to_model("\n</think>\n\n", false) == "</think>");
    CHECK(q4.to_model("\n\nEnough.\n</think>\n\n<tool_call>\n<function=f>\n", false) ==
          "\n\nEnough.</think><tool_call>\n<function=f>\n");
    CHECK(q35.to_model("\n</think>\n\n", false) == "\n</think>\n\n");
    CHECK(q4.to_model("<tool_call>\n<function=f>\n", false) == "<tool_call>\n<function=f>\n");

    // replies of the compact flavor: the answer right after </think>, a quote or backtick before it included
    CHECK(parses("I'm\nthinking</think>Hello, world!\nWhat's up?", true, true,
                 {"I'm\nthinking", "Hello, world!\nWhat's up?", {}}));
    CHECK(parses("Hello, world!", true, false, {"", "Hello, world!", {}}));
    CHECK(parses("The command is `ls`</think>Run `ls`.", true, true, {"The command is `ls`", "Run `ls`.", {}}));
    CHECK(parses("He said \"hi\"</think>Hi!", true, true, {"He said \"hi\"", "Hi!", {}}));
    CHECK(parses("It's 'x'</think>x.", true, true, {"It's 'x'", "x.", {}}));
    CHECK(parses("The tag `</think>` ends it.</think>Done.", true, true, {"The tag `</think>` ends it.", "Done.", {}}));
    // Qwen3.5's reads a quote right before a </think> with text after it as quoted (its end has a line break after it)
    CHECK(
        parses("The command is `ls`</think>Run `ls`.", false, true, {"The command is `ls`</think>Run `ls`.", "", {}}));
    const json paris = {{"name", "get_weather"}, {"arguments", {{"city", "Paris"}}}},
               rome = {{"name", "get_weather"}, {"arguments", {{"city", "Rome"}, {"days", 2}}}};
    CHECK(parses("Need Paris.</think>" + kParis, true, true, {"Need Paris.", "", {paris}}));
    CHECK(parses("Need both.</think>" + kParis + kRome, true, true, {"Need both.", "", {paris, rome}}));
    CHECK(parses("Need Paris.</think>Checking." + kParis, true, true, {"Need Paris.", "Checking.", {paris}}));
    CHECK(parses(kParis, true, false, {"", "", {paris}}));

    // a system message after the first: Qwen4's template renders it, Flash-Next's refuses it, Qwen3.6's leaves it out
    const char* const kRefuses = R"({%- for m in messages -%}
{%- if m.role == 'system' and not loop.first -%}{{- raise_exception('System message must be at the beginning.') -}}
{%- endif -%}{{- m.role + ': ' + m.content + '\n' -}}{%- endfor -%})";
    const char* const kLeavesOut = R"({%- for m in messages -%}
{%- if m.role != 'system' or loop.first -%}{{- m.role + ': ' + m.content + '\n' -}}{%- endif -%}{%- endfor -%})";
    CHECK(lamina::ChatTemplate(kQwen4, q4).takes_late_system());
    CHECK(!lamina::ChatTemplate(kRefuses, lamina::ChatForm::of_template(kRefuses)).takes_late_system());
    CHECK(!lamina::ChatTemplate(kLeavesOut, lamina::ChatForm::of_template(kLeavesOut)).takes_late_system());
    const json late_req = {{"messages", json::array({{{"role", "system"}, {"content", "S"}},
                                                     {{"role", "user"}, {"content", "U"}},
                                                     {{"role", "assistant"}, {"content", "A"}},
                                                     {{"role", "developer"}, {"content", "D"}},
                                                     {{"role", "user"}, {"content", "U2"}}})}};
    auto roles = [](const json& messages) {
        std::string out;
        for (const json& m : messages) out += m.value("role", "") + " ";
        return out;
    };
    CHECK(roles(lamina::openai_to_messages(late_req, {true, false, true}).messages) ==
          "system user assistant system user ");
    CHECK(roles(lamina::openai_to_messages(late_req, {true, false, false}).messages) ==
          "system user assistant user user ");

    // the effort sentences each template opens its system turn with (effort_position end's, the loop recovery's)
    const lamina::ChatTemplate t4(kQwen4, q4), t35(kQwen35, q35);
    CHECK(t4.effort_sentence("") == "Reasoning effort is set to high." &&
          t4.effort_sentence("high") == "Reasoning effort is set to high." &&
          t4.effort_sentence("xhigh") == "Reasoning effort is set to xhigh." &&
          t4.effort_sentence("low") == "Reasoning effort is set to low." && t4.effort_sentence("medium").empty());
    CHECK(t35.effort_sentence("") == "Reasoning effort is set to xhigh." &&
          t35.effort_sentence("high") == "Reasoning effort is set to xhigh." &&
          t35.effort_sentence("medium") == "Reasoning effort is set to medium.");
    CHECK(lamina::ChatTemplate(kRefuses, lamina::ChatForm::of_template(kRefuses)).effort_sentence("low").empty());

    if (fails == 0) std::printf("qwen_form_test: OK\n");
    return fails == 0 ? 0 : 1;
}
