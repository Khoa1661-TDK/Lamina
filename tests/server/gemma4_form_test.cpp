// tests/server/gemma4_form_test.cpp - Gemma 4's chat form: replies as the model writes them (its tags single tokens,
// its call language) through ChatForm::Pieces into the output parser, whole and a character at a time - a thought
// opened or not at the reply's start, a reply that starts inside a thought, an empty thought, a channel no thought's,
// a thought after the answer, calls with strings, numbers, nested values and none, two calls, a call that ends the
// thought, a forced call's arguments - and the form's other translations: the server's Qwen-form text for a prompt,
// a rendered call as Qwen's, the template's kwargs, where a prompt's end says thinking stops. (CPU only.)
#include "check.hpp"
#include "dialect.hpp"
#include "frontend.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using lamina::Event;
using lamina::EventKind;
using lamina::json;

namespace {

const lamina::ChatForm kForm = lamina::ChatForm::of_template("{{- '<|tool_call>call:' -}}");
const std::string kQ = "<|\"|>";   // the call language's string quote, one token
const json kTools = json::parse(R"([
  {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"},
    "days": {"type": "integer"}, "opts": {"type": "object"}, "tags": {"type": "array"}}}},
  {"name": "ping", "parameters": {"type": "object", "properties": {}}}])");

struct Got {
    std::string reasoning, content;
    std::vector<std::pair<std::string, json>> calls;
};

void take(Got& g, const std::vector<Event>& evs) {
    for (const Event& e : evs) {
        if (e.kind == EventKind::kReasoning) g.reasoning += e.text;
        else if (e.kind == EventKind::kContent) g.content += e.text;
        else if (e.kind == EventKind::kToolCall) g.calls.emplace_back(e.call->name, e.call->arguments);
    }
}

/// a reply's tokens after a prompt ending `prompt_end`, each token's text split into pieces of `step` characters
/// unless it is a tag; `opening`: the parser's text before them (a forced call's Qwen-form opening)
Got run(const std::vector<std::string>& tokens, const std::string& prompt_end, bool thinking, size_t step,
        const std::string& opening = "") {
    lamina::ChatForm::Pieces pieces(kForm, prompt_end, thinking);
    const std::unique_ptr<lamina::OutputParser> p = lamina::make_output_parser(false, thinking, kTools, true, false);
    Got g;
    take(g, p->feed(opening));
    for (const std::string& t : tokens) {
        const bool tag = t.size() > 2 && t.front() == '<' && t.back() == '>';
        for (size_t i = 0; i < t.size(); i += tag ? t.size() : step)
            take(g, p->feed(pieces.piece(t.substr(i, tag ? t.size() : step))));
    }
    take(g, p->finish("stop"));
    return g;
}

const std::string kAsked = "<|turn>model\n";                          // thinking on: a thought may open
const std::string kInThought = "<|turn>model\n<|channel>thought\n";   // after a tool's result, thinking on
const std::string kOff = "<|turn>model\n<|channel>thought\n<channel|>";

}   // namespace

int main() {
    for (const size_t step : {(size_t) 1, (size_t) 3, (size_t) 4096}) {
        {   // a thought, then the answer
            const Got g =
                run({"<|channel>", "thought", "\n", "Let me ", "think.", "\n", "<channel|>", "Hello", " world"}, kAsked,
                    true, step);
            CHECK(g.reasoning == "Let me think.\n" || g.reasoning == "Let me think.");
            CHECK(g.content == "Hello world");
        }
        {   // no thought: the reasoning is empty
            const Got g = run({"Hi", " there"}, kAsked, true, step);
            CHECK(g.reasoning.empty() && g.content == "Hi there");
        }
        {   // an empty thought
            const Got g = run({"<|channel>", "thought\n", "<channel|>", "Hi"}, kAsked, true, step);
            CHECK(g.reasoning.empty() && g.content == "Hi");
        }
        {   // the reply starts inside the thought
            const Got g = run({"Need ", "x.", "\n", "<channel|>", "Done"}, kInThought, true, step);
            CHECK(g.reasoning == "Need x.\n" || g.reasoning == "Need x.");
            CHECK(g.content == "Done");
        }
        {   // a channel no thought's: its tag dropped, its text the answer's
            const Got g = run({"<|channel>", "final", "\n", "Hi"}, kAsked, true, step);
            CHECK(g.reasoning.empty() && g.content == "final\nHi");
        }
        {   // thinking off: an empty thought, then one after the answer, dropped
            const Got g = run({"Answer", "<|channel>", "thought\n", "<channel|>", ".", "<|channel>", "thought\n",
                               "late", "<channel|>"},
                              kOff, false, step);
            CHECK(g.reasoning.empty() && g.content == "Answer.");
        }
        {   // a call: a string, a number, a nested dict with a quoted string, an array; then a second, empty one
            const Got g = run({"<|tool_call>",
                               "call",
                               ":",
                               "get_weather",
                               "{",
                               "city",
                               ":",
                               kQ,
                               "Paris",
                               kQ,
                               ",",
                               "days",
                               ":",
                               "3",
                               ",",
                               "opts",
                               ":{",
                               "hourly",
                               ":",
                               "true",
                               ",",
                               "note",
                               ":",
                               kQ,
                               "a \"q\"\n{x}",
                               kQ,
                               "}",
                               ",",
                               "tags",
                               ":[",
                               kQ,
                               "x",
                               kQ,
                               ",1.5,",
                               "null",
                               "]",
                               "}",
                               "<tool_call|>",
                               "<|tool_call>",
                               "call:ping{}",
                               "<tool_call|>"},
                              kOff, false, step);
            // (the raw string outside CHECK: MSVC does not stringize one)
            const json want = json::parse(R"({"city": "Paris", "days": 3, "opts": {"hourly": true,
              "note": "a \"q\"\n{x}"}, "tags": ["x", 1.5, null]})");
            CHECK(g.calls.size() == 2);
            if (g.calls.size() == 2) {
                CHECK(g.calls[0].first == "get_weather");
                CHECK(g.calls[0].second == want);
                CHECK(g.calls[1].first == "ping" && g.calls[1].second == json::object());
            }
            CHECK(g.content.find_first_not_of(" \n") == std::string::npos);
        }
        {   // a call in a thought left open ends it
            const Got g = run({"<|channel>", "thought\n", "Calling.", "<|tool_call>", "call:ping{}", "<tool_call|>"},
                              kAsked, true, step);
            CHECK(g.reasoning == "Calling.");
            CHECK(g.calls.size() == 1 && g.calls[0].first == "ping");
        }
        {   // a forced call: the prompt ends at its first key, the parser read its opening
            const Got g =
                run({"city", ":", kQ, "Rome", kQ, "}", "<tool_call|>"}, kOff + "<|tool_call>call:get_weather{", false,
                    step, "<tool_call>\n<function=get_weather>\n");
            const json want = {{"city", "Rome"}};
            CHECK(g.calls.size() == 1 && g.calls[0].first == "get_weather" && g.calls[0].second == want);
        }
    }

    // the server's Qwen-form text for a prompt
    CHECK(kForm.to_model("\n</think>\n\n", false) == "\n<channel|>");
    CHECK(kForm.to_model("Done.</think>", false) == "Done.\n<channel|>");
    CHECK(kForm.to_model("\n\n<tool_call>\n<function=ping>\n", false) == "<|tool_call>call:ping{");
    // a rendered call and its result as Qwen's form (the template's probes)
    CHECK(kForm.qwen_text("<|tool_call>call:f{a:" + kQ + "b" + kQ +
                          ",n:2}<tool_call|><|tool_response>x<tool_response|>") ==
          "<tool_call>\n<function=f>\n<parameter=a>\nb\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n"
          "</tool_call><|tool_response>x<tool_response|>");
    // the template's kwargs: thinking on unless turned off, no effort levels
    CHECK(kForm.kwargs(json::object()) == json({{"enable_thinking", true}}));
    CHECK(kForm.kwargs({{"enable_thinking", false}, {"reasoning_effort", "low"}}) ==
          json({{"enable_thinking", false}}));
    CHECK(kForm.kwargs({{"reasoning_effort", "high"}}) == json({{"enable_thinking", true}}));
    // a closed thought or a tool's response ends the prompt: no thinking; elsewhere the kwargs say
    CHECK(kForm.thinks_after("<channel|>") == false && kForm.thinks_after("<tool_response|>") == false);
    CHECK(!kForm.thinks_after("\n").has_value());
    CHECK(kForm.gemma4() && !kForm.qwen());
    const std::vector<std::string_view> stops = kForm.stop_texts();
    CHECK(stops.size() == 3);

    std::printf(fails == 0 ? "gemma4_form_test: ok\n" : "gemma4_form_test: %d failed\n", fails);
    return fails == 0 ? 0 : 1;
}
