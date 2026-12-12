// include/lamina/gemma4/chat_tags.hpp - Gemma 4's chat language as its vocabulary spells it, each tag a special token:
// what the server writes into a prompt and reads from a reply (its ChatForm), and what the engine looks up by text.
#pragma once

#include <string_view>

namespace lamina::gemma4 {

inline constexpr std::string_view kBos = "<bos>", kEos = "<eos>";
inline constexpr std::string_view kTurnOpen = "<|turn>", kTurnClose = "<turn|>";
/// a channel, a thought's: "<|channel>thought\n", its reasoning, "<channel|>"
inline constexpr std::string_view kChannelOpen = "<|channel>", kChannelClose = "<channel|>", kThought = "thought";
/// a call: "<|tool_call>call:NAME{KEY:VALUE,...}<tool_call|>", its strings between quotes
inline constexpr std::string_view kCallOpen = "<|tool_call>", kCallClose = "<tool_call|>",
                                  kCallName = "call:", kQuote = "<|\"|>";
inline constexpr std::string_view kResponseOpen = "<|tool_response>", kResponseClose = "<tool_response|>";
/// a picture: its start, a pad a row, its end
inline constexpr std::string_view kImageStart = "<|image>", kImagePad = "<|image|>", kImageEnd = "<image|>";
/// the tokens a reply ends with besides the file's end ids: the text's end, the turn's close, and a tool's response
/// (a turn that calls a tool ends there, the tool's answer coming in its place)
inline constexpr std::string_view kReplyEnds[] = {kEos, kTurnClose, kResponseOpen};

}   // namespace lamina::gemma4
