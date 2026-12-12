// src/server/tokenizer.hpp - the model's tokenizer, from its GGUF: byte-level BPE after the model's pre-tokenizer, or
// Gemma 4's BPE over characters.
//
// A port of tools/lamina_tokenizer.py (checked against llama.cpp's tokenizer as its oracle): the pre-tokenizer splits
// as llama.cpp's does (pretokenize.hpp), the merges are applied lowest rank first (for inkling2 and qwen4 a piece that
// is a token is that token, as llama.cpp's ignore_merges has it, where the merges would build it of others), and the
// literals (GGUF token types 3 CONTROL and 4 USER_DEFINED) are matched on the raw text first: type 4 always, type 3
// with parse_special. Gemma 4's (tokenizer.ggml.model "gemma4"): a space is U+2581, a piece is a line or a run of line
// breaks (a run that is a token is that token), its symbols are characters, and a character outside the vocabulary
// is its bytes' <0xNN> tokens. Text positions are byte offsets into UTF-8 text.
#pragma once

#include "dialect.hpp"
#include "pretokenize.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

struct gguf_context;

namespace lamina {

/// [a, b) byte offsets of a text
struct Span {
    size_t a = 0, b = 0;
    bool operator==(const Span&) const = default;
    bool operator<(const Span& o) const { return a != o.a ? a < o.a : b < o.b; }
};

/// (end of a literal match, ids so far): where the encoding of a longer text with the same start can resume
struct Mark {
    size_t end = 0, count = 0;
};

class Tokenizer {
public:
    /// the vocabulary, merges and token types of a GGUF (its first shard); throws std::runtime_error
    static std::unique_ptr<Tokenizer> from_gguf(const std::string& path);

    /// `parse_special`: the CONTROL literals (<|im_start|> ...); the USER_DEFINED ones (<think> ...) are matched either
    /// way. `plain`: spans that are ordinary text even where they spell a literal; they are tokenized with the text
    /// around them. `marks` (optional) receives the resume points.
    std::vector<int32_t> encode(std::string_view text, bool parse_special = false, const std::vector<Span>& plain = {},
                                std::vector<Mark>* marks = nullptr) const;
    /// one token's raw bytes (a character can be split across tokens)
    const std::string& token_bytes(int32_t id) const;
    /// the text of these ids, an invalid UTF-8 sequence as U+FFFD (as Python's errors="replace")
    std::string decode(const std::vector<int32_t>& ids) const;
    int32_t n_vocab() const { return (int32_t) bytes_.size(); }
    /// the id of a literal's text, or -1
    int32_t literal_id(std::string_view text) const;
    /// the CONTROL literals' texts, in id order
    const std::vector<std::string>& control_tokens() const { return control_; }
    /// every literal's text (types 3 and 4)
    const std::vector<std::string>& literals() const { return literal_texts_; }
    size_t max_special_len() const { return max_special_len_; }
    /// the chat template (the GGUF's, or a config's file in its place) and the chat form its tags make
    void set_chat_template(std::string source);

    std::string chat_template;                    ///< tokenizer.chat_template
    std::string pre;                              ///< tokenizer.ggml.pre
    std::map<std::string, int64_t> special_ids;   ///< tokenizer.ggml.<name>_token_id
    std::vector<int32_t> suppress;                ///< tokenizer.ggml.suppress_tokens: never sampled
    std::string architecture;                     ///< general.architecture
    int64_t embedding_length = 0;                 ///< <architecture>.embedding_length (0: none): family_key's
    ChatForm form;                                ///< the chat form the template's tags make (dialect.hpp)

private:
    void add_literal(int32_t id, const std::string& text, int32_t type);
    void index_literals();   ///< by_first_ of lits_
    void chars_vocab(const std::vector<std::string>& texts, const std::vector<int32_t>& types);
    void merges_from(gguf_context* g, int64_t km, const std::unordered_map<std::string, int32_t>& ids);
    void encode_plain(std::string_view text, std::vector<int32_t>& out) const;
    /// a piece's ids (cached by encode_plain): its symbols merged, a chars_ piece's run of line breaks whole
    std::vector<int32_t> piece_ids(const std::string& piece) const;
    void bpe(const std::string& piece, std::vector<int32_t>& out) const;

    struct Literal {
        int32_t id;
        std::string text;   ///< as written: matched on the raw text
        bool always;        ///< type 4: matched without parse_special
    };
    std::vector<std::string> bytes_;   ///< each token's raw bytes
    std::unordered_map<std::string, int32_t> literal_ids_;
    std::vector<std::string> literal_texts_, control_;
    std::vector<Literal> lits_;
    std::array<std::vector<uint32_t>, 256> by_first_;                    ///< lits_ by their first byte, longest first
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;   ///< (left, right) -> (rank, merged id)
    std::array<int32_t, 256> byte_token_{};                              ///< a byte's single-symbol token
    bool chars_ = false;   ///< Gemma 4's: symbols are characters, a space is U+2581 (the class comment)
    /// chars_: each single-character token and each line-break run token by its text, a space as U+2581
    std::unordered_map<std::string, int32_t> symbol_ids_;
    size_t max_special_len_ = 1;
    PreTokenizer split_ = PreTokenizer::Qwen35;   ///< `pre`'s
    /// inkling2's and qwen4's: each token's bytes (a view of bytes_) -> the token, which such a piece is without its
    /// merges
    std::unordered_map<std::string_view, int32_t> whole_;

    mutable std::mutex cache_mu_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> piece_cache_;
    mutable size_t piece_cache_bytes_ = 0;
};

/// UTF-8 decoding in pieces: complete characters out, a character split across pieces held until it completes, an
/// invalid sequence as U+FFFD (Python's incremental decoder with errors="replace")
class Utf8Decoder {
public:
    std::string push(std::string_view bytes, bool final = false);
    bool pending() const { return !held_.empty(); }

private:
    std::string held_;
};

/// the text of ids one at a time
class Detokenizer {
public:
    /// `prompt_end` (the prompt's last tokens' text) and `thinking`: where the reply starts (ChatForm::Pieces)
    explicit Detokenizer(const Tokenizer& tok, std::string_view prompt_end = {}, bool thinking = false)
        : tok_(tok), pieces_(tok.form, prompt_end, thinking) {}
    /// the token's text as the output parser reads it (ChatForm::Pieces)
    std::string push(int32_t id) { return pieces_.piece(dec_.push(tok_.token_bytes(id))); }
    bool pending() const { return dec_.pending(); }

private:
    const Tokenizer& tok_;
    Utf8Decoder dec_;
    ChatForm::Pieces pieces_;
};

/// `tok.encode(text, true, plain)` for chat prompts, reusing the ids of an earlier prompt up to a literal boundary
/// both share, and a reply's own ids (remember_reply). See tools/lamina_tokenizer.py's PromptEncoder for why it is
/// exact.
class PromptEncoder {
public:
    explicit PromptEncoder(const Tokenizer& tok, size_t keep = 4) : tok_(tok), keep_(keep) {}
    std::vector<int32_t> encode(const std::string& text, std::vector<Span> plain = {}, bool store = true);
    /// the engine holds `prompt_ids` (a prompt this encoder gave) and then `gen_ids`: that prompt's entry becomes
    /// one of both, its cuts the reply's token boundaries where no character is split
    bool remember_reply(const std::vector<int32_t>& prompt_ids, const std::vector<int32_t>& gen_ids);
    /// the prompt with these ids was refused: it is not kept
    void forget(const std::vector<int32_t>& ids);
    size_t last_reused() const { return last_reused_; }

private:
    struct Entry {
        std::string text;
        std::vector<Span> plain;
        std::vector<int32_t> ids;
        std::vector<size_t> ends, counts;
        size_t reply_at = SIZE_MAX;   ///< where a remembered reply starts in the text (SIZE_MAX: none)
    };
    bool straddles(const std::string& text, size_t c) const;

    const Tokenizer& tok_;
    size_t keep_;
    std::mutex mu_;
    std::vector<std::shared_ptr<const Entry>> entries_;
    size_t last_reused_ = 0;
};

size_t common_prefix_len(std::string_view a, std::string_view b);
/// the first position below `limit` where the plain spans of two texts differ, or `limit`
size_t plain_agree_until(const std::vector<Span>& a, const std::vector<Span>& b, size_t limit);

}   // namespace lamina
