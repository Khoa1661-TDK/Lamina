// tests/server/tokenizer_test.cpp - the tokenizer on synthetic vocabularies (CPU only, no model): the 256 byte tokens
// (ids the bytes), "ab" (the one merge, a b) and "abc" (no merge makes it). Under inkling2 and qwen4 a piece that is a
// token is that token, as llama.cpp's ignore_merges has it; under qwen35 the merges' tokens. Gemma 4's (model gemma4):
// the <0xNN> tokens (ids the bytes), U+2581 as a space, characters merged, a run of line breaks a token whole.
#include "tokenizer.hpp"

#include "../core/gguf_fixture.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(const std::string& what, const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
    if (got == want) return;
    std::string g, w;
    for (const int32_t x : got) g += std::to_string(x) + " ";
    for (const int32_t x : want) w += std::to_string(x) + " ";
    std::printf("%s: %s, expected %s\n", what.c_str(), g.c_str(), w.c_str());
    ++failures;
}

/// a GGUF INT32 array
fixture::Kv i32s(const std::string& k, const std::vector<int32_t>& v) {
    std::vector<uint8_t> b;
    auto put = [&](uint64_t x, int n) {
        for (int i = 0; i < n; ++i) b.push_back((uint8_t) (x >> (8 * i)));
    };
    put(5, 4);   // INT32
    put(v.size(), 8);
    for (const int32_t x : v) put((uint32_t) x, 4);
    return fixture::raw(k, 9, b);
}

void gemma4(const std::filesystem::path& dir) {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (int b = 0; b < 256; ++b) {
        char name[8];
        std::snprintf(name, sizeof name, "<0x%02X>", b);
        tokens.push_back(name);
        types.push_back(6);
    }
    const std::string mark = "\xE2\x96\x81";
    const int32_t sp = 256, a = 257, b = 258, ab = 259, nl = 260, nl2 = 261, sp_a = 262, turn = 263, quote = 264;
    for (const std::string& t : {mark, std::string("a"), std::string("b"), std::string("ab"), std::string("\n"),
                                 std::string("\n\n"), mark + "a"}) {
        tokens.push_back(t);
        types.push_back(1);
    }
    tokens.push_back("<|turn>");
    types.push_back(3);
    tokens.push_back("<|\"|>");
    types.push_back(4);
    const std::filesystem::path path = dir / "lamina_tokenizer_test_gemma4.gguf";
    fixture::write(path,
                   {fixture::str("tokenizer.ggml.model", "gemma4"), fixture::strs("tokenizer.ggml.tokens", tokens),
                    i32s("tokenizer.ggml.token_type", types), i32s("tokenizer.ggml.suppress_tokens", {turn, 9999}),
                    fixture::strs("tokenizer.ggml.merges", {"a b", "\n \n", mark + " a"})},
                   {});
    const auto tok = lamina::Tokenizer::from_gguf(path.string());
    std::filesystem::remove(path);
    expect("gemma4 \"ab\"", tok->encode("ab"), {ab});
    expect("gemma4 \"a b\"", tok->encode("a b"), {a, sp, b});
    expect("gemma4 \" a\"", tok->encode(" a"), {sp_a});
    expect("gemma4 \"\n\n\"", tok->encode("\n\n"), {nl2});
    expect("gemma4 five line breaks", tok->encode("\n\n\n\n\n"), {nl2, nl2, nl});
    expect("gemma4 \"a\xC3\xA9\"", tok->encode("a\xC3\xA9"), {a, 0xC3, 0xA9});
    expect("gemma4 <|turn> special", tok->encode("<|turn>a", true), {turn, a});
    expect("gemma4 <|turn> plain", tok->encode("<|turn>a"), {'<', '|', 't', 'u', 'r', 'n', '>', a});
    expect("gemma4 <|\"|>", tok->encode("<|\"|>"), {quote});
    expect("gemma4 suppress", tok->suppress, {turn});
    const std::string text = tok->decode({sp_a, sp, 0xC3, 0xA9, turn});
    if (text != " a \xC3\xA9<|turn>") {
        std::printf("gemma4 decode: \"%s\"\n", text.c_str());
        ++failures;
    }
}

}   // namespace

int main() {
    // the GPT-2 byte alphabet: bytes 33..126, 161..172 and 174..255 as themselves, the others as 256 + n (below 0x800)
    std::vector<std::string> tokens;
    for (uint32_t b = 0, n = 0; b < 256; ++b) {
        const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        const uint32_t c = direct ? b : 256 + n++;
        tokens.push_back(c < 0x80 ? std::string(1, (char) c)
                                  : std::string{(char) (0xC0 | (c >> 6)), (char) (0x80 | (c & 0x3F))});
    }
    const int32_t ab = 256, abc = 257, a = 'a', c = 'c', d = 'd', space = ' ';
    tokens.push_back("ab");
    tokens.push_back("abc");
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    for (const char* name : {"inkling2", "qwen4", "qwen35"}) {
        const std::string pre = name;
        const std::filesystem::path path = dir / ("lamina_tokenizer_test_" + pre + ".gguf");
        fixture::write(path,
                       {fixture::str("tokenizer.ggml.model", "gpt2"), fixture::str("tokenizer.ggml.pre", pre),
                        fixture::strs("tokenizer.ggml.tokens", tokens),
                        fixture::strs("tokenizer.ggml.merges", {"a b"})},
                       {});
        const auto tok = lamina::Tokenizer::from_gguf(path.string());
        std::filesystem::remove(path);
        const bool whole = pre != "qwen35";
        expect(pre + " \"ab\"", tok->encode("ab"), {ab});
        expect(pre + " \"abc\"", tok->encode("abc"), whole ? std::vector<int32_t>{abc} : std::vector<int32_t>{ab, c});
        expect(pre + " \"abc\" again", tok->encode("abc"),
               whole ? std::vector<int32_t>{abc} : std::vector<int32_t>{ab, c});
        expect(pre + " \"abcd\"", tok->encode("abcd"), {ab, c, d});
        expect(pre + " \"a abc abc\"", tok->encode("a abc abc"),
               whole ? std::vector<int32_t>{a, space, ab, c, space, ab, c}
                     : std::vector<int32_t>{a, space, ab, c, space, ab, c});
        expect(pre + " \"abc\\nabc\"", tok->encode("abc\nabc"),
               whole ? std::vector<int32_t>{abc, '\n' + 0, abc} : std::vector<int32_t>{ab, c, '\n' + 0, ab, c});
    }
    gemma4(dir);
    std::printf(failures == 0 ? "tokenizer_test: ok\n" : "tokenizer_test: %d failed\n", failures);
    return failures == 0 ? 0 : 1;
}
