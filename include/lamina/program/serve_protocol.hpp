// include/lamina/program/serve_protocol.hpp - the --serve loop's line protocol: every kind of line, a verb and its
// fields separated by spaces, DONE's and BDONE's fields by position, the finish words.  The engine reads the requests
// (serve_loop.cpp and each path's loop) and writes the replies (serve_io.cpp's printers and the paths'); lamina's
// engine adapter (src/server/engine.cpp, engine_batch.cpp) writes the requests and reads the replies.  A writer spells
// its line in its printf format; a reader matches it through these names.
#pragma once

#include <cstddef>
#include <string_view>

namespace lamina::program::proto {

// ---- the requests, to the engine
inline constexpr std::string_view kGen = "GEN";     // GEN <max_new> [key=value ...] <id> ... (parse_gen)
inline constexpr std::string_view kGenI = "GENI";   // GENI <max_new> [key=value ...] <rows file> <id> ...: pictures
inline constexpr std::string_view kBGen = "BGEN";   // BGEN / BGENI <slot> ...: a batch slot's (the qwen35 path)
inline constexpr std::string_view kBGenI = "BGENI";
inline constexpr std::string_view kStop = "STOP";       // the request before it ends at its next step ("cancel")
inline constexpr std::string_view kBStop = "BSTOP";     // BSTOP <slot>
inline constexpr std::string_view kLend = "LEND";       // LEND <device> <bytes>: VRAM for the image encoder
inline constexpr std::string_view kUnlend = "UNLEND";   // the loan given back
inline constexpr std::string_view kQuit = "QUIT";       // the engine ends

// ---- the replies, from the engine
inline constexpr std::string_view kReady = "READY";       // READY <context> stop [eos=<id>,... turn=<id>]: loaded
inline constexpr std::string_view kInfo = "INFO";         // INFO key=value ...: the engine's setup, before READY
inline constexpr std::string_view kAdapter = "ADAPTER";   // ADAPTER <json>: a LoRA adapter loaded, before READY
inline constexpr std::string_view kWarn = "WARN";         // WARN <text>: a warning for the user
inline constexpr std::string_view kToken = "T";           // T <id>: the answer's next token
inline constexpr std::string_view kBToken = "BT";         // BT <slot> <id>
inline constexpr std::string_view kDone = "DONE";         // DONE <fields, DoneField> [key=value ...]: the request's end
inline constexpr std::string_view kBDone = "BDONE";       // BDONE <slot> <produced> <finish> <ms> (BdoneField)
inline constexpr std::string_view kBAdmit = "BADM";       // BADM <slot> <1: admitted to its slot, 0: refused>
inline constexpr std::string_view kPrompt = "PP";         // PP <read> <of> <ms> <tok/s>: the prompt's progress
inline constexpr std::string_view kResume = "RESUME";     // RESUME <tokens>: reused, the first chunk starts after them
inline constexpr std::string_view kLogprobs = "LP";       // LP [<id>:<logprob> ...]: score='s candidates, before T
inline constexpr std::string_view kCache = "CACHE";       // CACHE key=value ...: the prompt cache's state
inline constexpr std::string_view kTiers = "TIERS";       // TIERS key=value ...: the expert tiers' counters
inline constexpr std::string_view kLent = "LENT";         // LENT <address> <bytes> [<slots> <experts out>] [words]
inline constexpr std::string_view kUnlent = "UNLENT";     // the loan is back
inline constexpr std::string_view kErr = "ERR";           // ERR <text>: refused, or failed
inline constexpr std::string_view kNoLoan = "no loan: ";   // an ERR's text when a LEND is refused
// an ERR's text for a line that is no request the engine knows
inline constexpr std::string_view kExpectedGen =
    "expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [key=value ...] <file> <id,id,...>";
inline constexpr std::string_view kFault = "FAULT";   // FAULT <text>: a CUDA fault, the engine is gone

/// DONE's fields by position (print_done): the tokens generated, the prompt's tokens, its and the answer's
/// milliseconds, the finish word, the drafts accepted and offered, the prompt's tokens reused, the expert caches' hits
/// and lookups (every routed entry), three of upstream's (0), the prompt's tokens read, the lookups the GPU read over
/// PCIe; key=value words after them
enum DoneField : size_t {
    kDoneGenerated = 1,
    kDonePrompt,
    kDonePromptMs,
    kDoneDecodeMs,
    kDoneFinish,
    kDoneAccepted,
    kDoneOffered,
    kDoneReused,
    kDoneHits,
    kDoneLookups,
    kDoneRamBlobs,
    kDoneFileBlobs,
    kDoneFileMb,
    kDonePromptRead,
    kDoneOffloaded,
    kDoneWords,   ///< the first key=value word
};
/// BDONE's fields by position
enum BdoneField : size_t { kBdoneSlot = 1, kBdoneProduced, kBdoneFinish, kBdoneMs };
/// BT's and BADM's
enum BtField : size_t { kBtSlot = 1, kBtToken };
enum BadmField : size_t { kBadmSlot = 1, kBadmAdmitted };
static_assert(size_t(kBtSlot) == kBdoneSlot && size_t(kBadmSlot) == kBdoneSlot, "a slot's lines name it first");

/// The finish words, DONE's and BDONE's: the end-of-text token, a stop the client asked for, max_new or the context, a
/// forward whose logits were not finite
inline constexpr const char* kFinishStop = "stop";
inline constexpr const char* kFinishCancel = "cancel";
inline constexpr const char* kFinishLength = "length";
inline constexpr const char* kFinishNonfinite = "nonfinite";

/// `line` is a `verb` line with fields: the verb, a space, the rest
constexpr bool has_fields(std::string_view line, std::string_view verb) {
    return line.size() > verb.size() && line.substr(0, verb.size()) == verb && line[verb.size()] == ' ';
}
/// `line` is a `verb` line: the verb alone or with fields
constexpr bool is_line(std::string_view line, std::string_view verb) { return line == verb || has_fields(line, verb); }
/// A `verb` line's fields: what follows the verb and its space ("" when it has none)
constexpr std::string_view fields_of(std::string_view line, std::string_view verb) {
    return line.size() > verb.size() ? line.substr(verb.size() + 1) : std::string_view{};
}

}   // namespace lamina::program::proto
