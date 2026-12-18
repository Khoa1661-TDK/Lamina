// src/server/frontend.hpp - the request/response layer between API clients and the engine (a port of upstream's
// serve/frontend.py).
//
// Text only: no model, no GPU. It normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat
// template's message form, renders the model's own Jinja chat template as Hugging Face does, and parses the streamed
// output into reasoning (<think>...</think>), content and tool calls in the template's XML form
// (<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>), never emitting a partial tag.
#pragma once

#include "dialect.hpp"
#include "json.hpp"

#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace jinja {
struct program;
}

namespace lamina {

/// the template refused the request's messages (raise_exception): a 400 with its message
struct TemplateRequestError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
/// a request field that is not what it must be: a 400 naming it
struct RequestError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
/// a tool call the model wrote that does not parse (tool_call_recovery off): the server's failure, never a 400
struct ToolCallError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

class ChatTemplate {
public:
    /// a template and its chat form (Tokenizer::set_chat_template reads both from the source)
    ChatTemplate(std::string source, ChatForm form);
    ~ChatTemplate();
    /// messages, tools (null: none), add_generation_prompt, the template's other variables (an object)
    std::string render(const json& messages, const json& tools = nullptr, bool add_generation_prompt = true,
                       const json& kwargs = json::object()) const;
    const std::string& source() const { return source_; }
    /// llama.cpp's capability names: rendering hints checked once against this template
    const json& caps() const { return caps_; }
    /// a system message after the first renders (in place, as llama.cpp hands it on): Qwen4's, Hy4-flash's, Inkling
    /// 2's and the froggeric template take one; Qwen3.8-Flash-Next's refuses it, Qwen3.6's leaves it out
    bool takes_late_system() const { return late_system_; }
    /// the effort sentence a Qwen-form template opens its system turn with at this reasoning_effort ("": at the
    /// template's default), as its render of one user message has it ("Reasoning effort is set to ..."); "" where it
    /// writes none (Flash-Next's at medium) or refuses the level (Qwen4's medium)
    const std::string& effort_sentence(const std::string& level) const;

private:
    json detect_caps() const;
    std::string source_;
    ChatForm form_;   ///< the probes read Hy4-flash's renders translated, a block form's calls as their JSON
    std::unique_ptr<jinja::program> prog_;
    json caps_;
    bool late_system_ = false;
    std::map<std::string, std::string> effort_sentences_;   ///< by level, "" the default's
};

/// the generation prompt a template writes after one user message under these kwargs, or nullopt where it refuses
/// them (raise_exception) or does not render: ChatForm::of_template's probes
std::optional<std::string> probe_generation_prompt(std::string_view source, const json& kwargs);

// ---- requests
extern const std::vector<std::string_view> kTextParts;    ///< "text", "input_text" (and a part without a type)
extern const std::vector<std::string_view> kImageParts;   ///< "image_url", "input_image", "image"
/// "video_url" (vLLM's), "input_video" (llama.cpp's: {"data" or "url": ...}), "video" (an image block's shape)
extern const std::vector<std::string_view> kVideoParts;
std::string text_of(const json& content);
/// a content list with a picture or a video part
bool has_media(const json& content);
std::string image_source(const json& part);
std::string video_source(const json& part);
/// a video part's range (qwen-vl-utils' "video_start" and "video_end", seconds) onto `to`, where it has one
void copy_video_range(const json& from, json& to);
/// a request's content as the template reads it: text alone as a string, else its text, {"type": "image", "source"}
/// and {"type": "video", "source"} items in order (a video's with its range)
json parts_of(const json& content);
/// a picture or a video of the rendered conversation
struct MediaRef {
    bool video = false;
    std::string source;
    bool earlier = false;   ///< in a turn before the last (last_turn_start)
};
/// the pictures and videos of the rendered conversation, in prompt order
std::vector<MediaRef> media_of(const json& messages);
/// where the conversation's last turn starts: the message after its last assistant message (0 without one); the
/// messages before it are earlier turns, whose remote pictures and videos are taken as unchanged
size_t last_turn_start(const json& messages);
/// a reasoning effort as a client gives it -> the template's kwargs (RequestError for an unknown one)
json effort_kwargs(const json& value);
json budget_effort(const json& tokens);
json tool_arguments(const json& raw);

/// the literal tags kept as text inside a message: (tag, its private-use mark), in matching order
using LiteralTags = std::vector<std::pair<std::string, std::string>>;
const LiteralTags& default_literal_tags();
/// default_literal_tags plus a mark for each control token's text, longest first
LiteralTags literal_tags(const std::vector<std::string>& controls);
/// (messages, tools) with each literal tag in their text swapped for its mark; `changed` false: the same values back
struct Marked {
    json messages, tools;
    bool changed = false;
};
Marked mark_think_literals(const json& messages, const json& tools, const LiteralTags& tags);
/// the rendered prompt with the marks turned back into their tags' text, and the byte spans of those tags in it
std::pair<std::string, std::vector<std::pair<size_t, size_t>>> unmark_think_literals(const std::string& prompt,
                                                                                     const LiteralTags& tags);

/// how a request's messages are written for the template: the server's choices, read for each request
struct ConvertOptions {
    /// Anthropic's: a request without "thinking", an effort or a budget gets the template's default (it thinks); false
    /// renders it without thinking
    bool think_unasked = true;
    /// the config's "env_to_user": opencode's <env> block moved from the system message to the first user message
    bool env_to_user = false;
    /// a system message after the first stays one, in place (the compact flavor's template takes it: Qwen4's); else
    /// it becomes a user message (late_system_to_user)
    bool late_system = false;
};
struct Converted {
    json messages = json::array();
    json tools = nullptr;
    json kwargs = json::object();
};
/// the template takes a system message only at the start (Qwen3.8-Flash-Next's): later ones (Claude Code's hook
/// context, a late "developer" message) become user messages in place
json late_system_to_user(json messages);
Converted openai_to_messages(const json& req, const ConvertOptions& opt);
std::string pin_billing_stamp(std::string system);
/// May set req["reasoning_budget_tokens"] from Anthropic's budget_tokens.
Converted anthropic_to_messages(json& req, const ConvertOptions& opt);

// ---- the output parser
struct ToolCall {
    std::string name;
    json arguments = json::object();
    std::string id = "call_" + random_hex(24);
};

/// what an answer's piece is: its reasoning, its text, a tool call whole, or one streamed: its start, its args
enum class EventKind { kReasoning, kContent, kToolCall, kToolStart, kToolArgs };
const char* event_kind_name(EventKind k);   ///< "reasoning", "content", "tool_call", "tool_start", "tool_args"
/// where the output parser is: the reasoning, the text, a tool call (an XML one, inside the reasoning, a JSON one)
enum class ParseState { kReasoning, kContent, kCall, kRcall, kJson };

struct Event {
    EventKind kind;
    std::string text;
    std::shared_ptr<ToolCall> call;
};

inline constexpr std::string_view kThinkStart = "<think>";
inline constexpr std::string_view kThinkEnd = "</think>";
inline constexpr std::string_view kCallStart = "<tool_call>";
inline constexpr std::string_view kCallEnd = "</tool_call>";
inline constexpr std::string_view kParamEnd = "</parameter>";
inline constexpr std::string_view kParamStart = "<parameter=";
inline constexpr std::string_view kFuncStart = "<function=";
inline constexpr std::string_view kFuncEnd = "</function>";
// Qwen's chat markers: a turn's start and end, the text's end (special tokens of its vocabulary)
inline constexpr std::string_view kImStart = "<|im_start|>";
inline constexpr std::string_view kImEnd = "<|im_end|>";
inline constexpr std::string_view kEndOfText = "<|endoftext|>";

/// where a parameter value ends (-1: none yet; -2: a candidate whose follower has not arrived, `final` accepts it)
long param_end(std::string_view text, bool final = false);
/// Whether a stop token drawn now names the marker in the reply's text rather than ending the turn: the vocabulary
/// has the marker as that one token, so a model quoting it draws the id that ends a turn.  `text`: the reply so far,
/// `state`: the output parser's.  A turn does not end inside a code span or fence, after an opening quote, in a chat
/// turn the text opened, in a call's open parameter, nor, while thinking, anywhere but after a sentence or a line.
/// `blocks`: a block form's tags: the open block's text alone is read, and with none open (after a block's end, in a
/// block's header) the token is the turn's end.
bool names_stop_marker(std::string_view text, ParseState state, const BlockTags* blocks = nullptr);
/// where a tool call's body ends (the </tool_call> after its own </function>); -1: not complete
long call_end(std::string_view text);
/// where a <function=NAME>...</function> at the start of `text` ends; -1: not complete or not that form
long function_end(std::string_view text);
/// tool_choice in either API's shape -> ("auto" | "none" | "required" | "named" | "unknown", name)
std::pair<std::string, std::string> tool_choice_of(const json& tool_choice);
/// the text that opens the call a reply must make, or nullopt (the model decides)
std::optional<std::string> forced_call(const json& tool_choice, const json& tools);
/// {"name": N, "arguments": {...}} of a declared tool -> its call (or none)
std::shared_ptr<ToolCall> json_tool_call(std::string_view body, const json& schemas);
/// <function=NAME><parameter=P>VALUE</parameter>...</function> -> its call; std::invalid_argument when malformed
ToolCall parse_tool_call(std::string_view body, const json& schema = nullptr);

/// The output parser: a reply's text as it arrives (a token's text at a time) -> its events, a tag never split
/// between them. A chat form's own: QwenParser, BlockParser (make_output_parser).
class OutputParser {
public:
    virtual ~OutputParser() = default;
    virtual std::vector<Event> feed(std::string_view delta) = 0;
    /// the end of generation: whatever is held; `reason` is how the turn ended (empty or "stop": a natural stop)
    virtual std::vector<Event> finish(std::string_view reason) = 0;
    ParseState state() const { return state_; }
    virtual std::string_view buf() const { return {}; }   ///< text held back (a tag still arriving)
    virtual bool has_pending() const { return false; }    ///< calls from the reasoning waiting to settle
    virtual bool in_block() const { return false; }       ///< a block form's block is open
    int rescued = 0;                                      ///< calls delivered from the reasoning
    int refused = 0;                                      ///< declared calls kept as reasoning text

protected:
    OutputParser(bool thinking, const json& tools, bool stream_tools, bool recover);
    ParseState state_;
    json schemas_ = json::object();   ///< name -> tool
    bool stream_tools_ = false, recover_ = false;
};

/// Production dispatch uses the template, including native NemoChonk tool calls.
std::unique_ptr<OutputParser> make_output_parser(const ChatForm& form, bool thinking, const json& tools,
                                                 bool stream_tools, bool recover);

/// the output parser of a reply in a block form (`blocks`) or in Qwen's (`compact`: its compact flavor, ChatForm's)
std::unique_ptr<OutputParser> make_output_parser(bool blocks, bool thinking, const json& tools, bool stream_tools,
                                                 bool recover, bool compact = false);

/// A reply in Qwen's form: the tags above, as text; `compact`: the answer right after </think> (Qwen4's)
class QwenParser final : public OutputParser {
public:
    QwenParser(bool thinking = true, const json& tools = nullptr, bool stream_tools = false, bool recover = false,
               bool compact = false);
    std::vector<Event> feed(std::string_view delta) override;
    std::vector<Event> finish(std::string_view reason) override;
    std::string_view buf() const override { return buf_; }
    bool has_pending() const override { return !pending_.empty(); }

private:
    bool ok_at(size_t p);
    std::string follower(std::string_view after) const;
    std::pair<long, bool> bare_opener();
    std::string track(std::string text);
    bool opener_ok() const;
    bool in_code() const;
    std::optional<bool> quoted_think_end(size_t i) const;
    std::vector<Event> release(bool deliver);
    void reset_scan();
    long wrapped_call_end();
    std::vector<Event> scan();
    std::vector<Event> close_scan();
    std::vector<Event> finish_call(std::string body);

    std::string buf_;
    bool compact_ = false;
    bool lead_ = false;
    bool bare_ = false, batch_ = false;
    struct Pending {
        std::string raw;
        std::shared_ptr<ToolCall> call;
    };
    std::vector<Pending> pending_;
    std::string fence_, line_;
    long ticks_ = 0;
    // the streaming view of a call body (stream_tools)
    long call_end_checked_ = 0;
    size_t sp_ = 0;
    std::string ss_;
    std::shared_ptr<ToolCall> scall_;
    bool sfirst_ = true, sval_started_ = false;
    json sdeclared_ = json::object();
    std::string sparam_;   ///< the parameter being streamed
};

/// A reply in a block form (dialect.hpp, BlockTags): the model's tags as control characters, a block of thinking, of
/// text or of a call's JSON between them.
class BlockParser final : public OutputParser {
public:
    BlockParser(bool thinking = true, const json& tools = nullptr, bool stream_tools = false, bool recover = false);
    std::vector<Event> feed(std::string_view delta) override;
    std::vector<Event> finish(std::string_view reason) override;
    bool in_block() const override { return bk_ == Blk::Think || bk_ == Blk::Text || bk_ == Blk::Call; }

private:
    void block_text(std::string& text, std::vector<Event>& out);
    void block_close(std::vector<Event>& out);
    enum class Blk { None, Header, Think, Text, Call } bk_ = Blk::None;
    std::shared_ptr<ToolCall> scall_;      ///< the call being streamed
    std::string hdr_, body_;               ///< a block's header (a call's name), a call's JSON so far
    bool texts_ = false;                   ///< a text block has written something: the next one starts a paragraph
    bool sep_ = false;                     ///< that paragraph break is due
    bool thinks_ = false, tsep_ = false;   ///< the same for the thinking blocks
    bool args_sent_ = false;               ///< a piece of the call's arguments went out
    /// where a call's JSON {"name": ..., "args": {...}} holds its arguments' object, found as the text arrives
    struct ArgScan {
        int st = 0, depth = 0;
        bool esc = false, in_str = false, is_args = false, streams = false, done = false;
        char kind = 0;
        std::string key;
        bool push(char c);
        void end_value();
    } as_;
};

}   // namespace lamina
