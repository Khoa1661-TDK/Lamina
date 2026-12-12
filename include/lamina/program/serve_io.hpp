// include/lamina/program/serve_io.hpp - the --serve loop's line protocol, wherever it travels.
//
// The engine binary (`lamina-engine --serve`) reads requests on stdin and writes its replies on stdout. lamina
// runs the same loop on a thread of its own process, with in-process channels set here before lamina::program::run.
#pragma once

#include "lamina/platform/console_quit.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_protocol.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace lamina::program {

struct ServeIo {
    /// the next line, without its line end; false once the input has ended
    std::function<bool(std::string&)> read_line;
    /// text of whole lines, written at once
    std::function<void(std::string_view)> write;
    /// in-process: the serve loop ends the input (end_input) and joins its reader thread before it returns (the
    /// reader's state is the loop's), and leaves Ctrl+C to the host process; stdin's reader ends with the process
    bool in_process = false;
    std::function<void()> end_input;
};

/// the channels the next run() uses (default: stdin and stdout)
void set_serve_io(ServeIo io);
const ServeIo& serve_io();
/// printf through serve_io().write
void serve_print(const char* fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
void serve_vprint(const char* fmt, va_list ap);
/// A warning for whoever runs the engine, one line: on stderr, and with --serve (`serving`) also a WARN line, which
/// lamina shows in its window
void serve_warn(bool serving, const std::string& text);

/// The serve loop's input.  A thread of its own reads the lines (serve_io()'s, a line's CR dropped), so a STOP line
/// reaches a request that is still running: it sets `stop` at once (a request looks at it between its steps), and
/// every other line is queued for the loop with the count of STOP lines read before it.  A request's start clears
/// `stop` unless a STOP came after its line (start_request): one before the line, between requests, is stale; one
/// after it is the request's, though read before the loop took the line.  Out of the process and with `console_quit`
/// (a loop with exit work), Ctrl+C in the console stands for a QUIT ahead of every line queued, a STOP too; in-process
/// the host handles it.  At its end the input is ended and the reader joined in-process; stdin's reader ends with the
/// process.
class ServeInput {
public:
    /// A queued line and the STOP lines read before it
    struct Line {
        std::string text;
        uint64_t stops = 0;
    };

private:
    struct Queue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Line> lines;
        bool eof = false;
        uint64_t stops = 0;   // the STOP lines read (and Ctrl+C's)
        std::atomic<bool> stop{false};
    };
    std::shared_ptr<Queue> q_;   // the reader's too: a reader left to the process's end reads no freed memory
    uint64_t taken_stops_ = 0;   // the STOPs read before the line next() or poll() gave last

public:
    explicit ServeInput(bool console_quit);
    ~ServeInput();
    ServeInput(const ServeInput&) = delete;
    ServeInput& operator=(const ServeInput&) = delete;

    std::atomic<bool>& stop;   ///< set by a STOP line (and a Ctrl+C)
    /// A request's start, on the line next() or poll() gave last: `stop` cleared unless a STOP came after that line
    void start_request();

    /// The next line, waited for; false once the input has ended with no line queued
    bool next(std::string& line);
    /// The same, `idle`'s steps run first while no line is queued (each returns whether work is left)
    bool next(std::string& line, const std::function<bool()>& idle);
    /// The next line where one is queued, else false at once
    bool poll(std::string& line);
    /// Whether a line is queued or the input has ended
    bool ready();
    /// Waits until ready() or `until`, and says which
    bool wait_until(std::chrono::steady_clock::time_point until);
    /// A QUIT line's work: the input ends there, the lines queued behind it dropped
    void quit();

    /// The queue under its lock (`eof`: the input has ended), for a loop that takes lines out of turn; `wait_for` waits
    /// there up to `d` for the reader's next line, the lock let go meanwhile
    struct Held {
        std::deque<Line>& lines;
        const bool& eof;
        std::unique_lock<std::mutex>& lk;
        std::condition_variable& cv;
        void wait_for(std::chrono::milliseconds d) { cv.wait_for(lk, d); }
    };
    template <class F> decltype(auto) locked(F&& f) {
        std::unique_lock<std::mutex> lk(q_->mu);
        Held held{q_->lines, q_->eof, lk, q_->cv};
        return f(held);
    }

private:
    std::thread reader_;
    std::optional<platform::ConsoleQuit> console_quit_;
};

/// A LEND line's device and bytes, and the refusals every path's loan starts with (a malformed line, a loan out of the
/// engine's process - `in_process` - or one while another is out - `out`): "" where the path's own checks come next,
/// else why not
std::string lend_refusal(const std::string& line, bool in_process, bool out, long long& dev, unsigned long long& bytes);
/// A loan's answer: "LENT <address> <bytes> <a> <b>[ <words>]" (the path's counts: kLent's), or a refusal's ERR
void print_lent(const void* base, unsigned long long bytes, long long a, long long b, const std::string& words = {});
void print_no_loan(const std::string& why);

/// A single-request serve loop's lines (the Gemma 4, Hy4-flash and Inkling 2 paths'), each as it comes: GEN and GENI
/// to request(line, geni), LEND to lend(line), UNLEND to unlend() (where set) and its UNLENT, QUIT the input's end (the
/// lines behind it dropped), another line an ERR; idle() while none is queued (true: work left).  0 at the input's end.
struct ServeLines {
    std::function<void(const std::string& line, bool geni)> request;
    std::function<void(const std::string& line)> lend;
    std::function<void()> unlend;
    std::function<bool()> idle;
};
int serve_lines(ServeInput& in, const ServeLines& h);

/// A picture of a GENI request's embeddings file: its rows (n = nx x ny) and where they start in the rows read.
struct VisionImage {
    int64_t n, nx, ny;
    size_t off;
};
/// Reads the image encoder's file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, a
/// picture each, in prompt order), or a list of such files ("SVL1", then a path a line, in prompt order: the server's
/// for a request, its encoder's files in place), appending the rows to `rows` and the pictures to `imgs`: "" or the
/// error.
std::string read_vision_records(const std::string& path, int64_t n_embd, std::vector<float>& rows,
                                std::vector<VisionImage>& imgs);
/// What the conversation cache compares: a picture is its grid and the server's key for it (`key`), or else its
/// embeddings (FNV-1a, with the seed and byte order of upstream's conversation cache).
uint64_t vision_image_key(const VisionImage& im, const uint64_t* key, const float* rows, int64_t n_embd);
/// A request's pictures over its cells (a model whose picture rows take one cell each): the image encoder's rows in
/// prompt order and each prompt cell's row (-1: text)
struct ImageCells {
    std::vector<float> rows;
    std::vector<int32_t> cell_row;
    /// each prompt cell's M-RoPE position [cell][3] (t, h, w): text counts up by one; a record's cell (p, p + row, p +
    /// column) of its grid, the text after it from p + max(nx, ny); `next`: the first cell after the prompt's
    std::vector<int32_t> mrope;
    int64_t next = 0;
    /// each record's run: its first cell, its cells and its key (`keys`' or the rows' hash: vision_image_key)
    struct Picture {
        int64_t cell = 0, n = 0;
        uint64_t key = 0;
    };
    std::vector<Picture> pictures;
    int32_t row(int64_t p) const { return p >= 0 && p < (int64_t) cell_row.size() ? cell_row[(size_t) p] : -1; }
};
/// A GEN / GENI request's parts: max_new, the sampler's keys, the pictures' keys, GENI's file of picture rows, the ids
struct GenRequest {
    long long max_new = 0;
    Sampling smp;
    std::vector<uint64_t> img_keys;   ///< img_keys=<hex>,..: each picture's key from the server, in prompt order
    std::vector<int32_t> score;   ///< score=<id>:<id>..: an `LP` line of these ids after the prompt (print_logprobs)
    std::string emb;              ///< GENI: the file of the pictures' rows (the image encoder's)
    std::vector<int32_t> ids;
};
/// The line after GEN / GENI (and BGEN's slot) into `r`: "" or the ERR text.  max_new, then the key=value words up to
/// the first without '=' (the sampler's keys, img_keys, score, the others to `own`: the path's own keys, else left),
/// GENI's file, then the ids (parse_id_list's rule)
std::string parse_gen(const char* p, bool geni, GenRequest& r,
                      const std::function<void(const std::string& key, const char* value)>& own = nullptr);
/// parse_gen over a GEN line's fields (`geni`: a GENI line's)
inline std::string parse_gen_line(const std::string& line, bool geni, GenRequest& r,
                                  const std::function<void(const std::string& key, const char* value)>& own = nullptr) {
    return parse_gen(proto::fields_of(line, geni ? proto::kGenI : proto::kGen).data(), geni, r, own);
}
/// The request's ids and its logit_bias inside the vocabulary (bias_problem), and its prompt with max_new inside `room`
/// tokens of context (the room left, not the sum, which overflows for a huge max_new): "" or the ERR text
std::string gen_fits(const GenRequest& r, int64_t n_vocab, int64_t room);

/// Generate mode's inputs (--tokens, --force, --n): the prompt's and the forced continuation's ids (parse_id_list's
/// rule), n_gen the forced ids' count + 1 where they are given, every id inside the vocabulary and the prompt with
/// n_gen inside `room` tokens of context; "" or the message
std::string gen_inputs(const std::string& tokens, const std::string& force, int64_t n_vocab, int64_t room,
                       std::vector<int32_t>& prompt, std::vector<int32_t>& forced, int& n_gen);
/// --tokens-file: the file's text in `text`, read as --tokens' list (a prompt past a command line's length): "" or the
/// message (a file that cannot be read, or one holding a NUL byte, where the list would end unseen)
std::string read_tokens_file(const std::string& path, std::string& text);
/// A flag's value, the argument after argv[i] (`i` moved to it): where none follows, "lamina: <flag> needs a value"
/// and core::Fatal{2}
const char* flag_value(int argc, char** argv, int& i);
/// Generate mode's flags, every engine path's: --tokens and --tokens-file (the last of the two is the prompt), --n,
/// --force, --dump-full-logits, --emb (the pictures' rows, the image encoder's file)
struct GenModeArgs {
    std::string tokens, force, dump_full, emb;
    int n_gen = 64;
    /// `a` with its value from next(), where it is one of these: true (a --tokens-file that cannot be read: its
    /// message and core::Fatal{2})
    bool parse(const std::string& a, const std::function<std::string()>& next);
};
/// Generate mode's answer: "gen: <id> <id> ..." on the serve output (stdout)
void print_gen(const std::vector<int32_t>& gen);
/// Generate mode's numbers on stderr, the line scripts read: "lamina: prompt N tokens in X ms (R tok/s), G generated in
/// Y ms (S tok/s)" and the path's own `tail`
void print_gen_times(size_t prompt, double pp_ms, size_t generated, double gen_ms, const std::string& tail = {});
/// score='s answer, before the request's first `T`: "LP <id>:<log-probability> ..." of the ids in `row`, the logits
/// right after the prompt (each logit less the log-sum-exp of the row's finite ones; -inf for an id outside it or a
/// non-finite logit), or "LP" alone where the row could not be read (null): the request fails, the engine goes on
void print_logprobs(const std::vector<int32_t>& ids, const float* row, int64_t n_vocab);

/// Why an answer ends after the token just out, every path's rule: the end-of-text token ("stop"), a stop the client
/// asked for ("cancel", where the length is reached too), the request's max_new or the context ("length"); null: it
/// goes on.
inline const char* finish_of(bool eos, bool stopped, bool at_length) {
    return eos ? proto::kFinishStop : stopped ? proto::kFinishCancel : at_length ? proto::kFinishLength : nullptr;
}

/// A request's DONE line, the server's fields in their order (parse_done): the tokens generated, the prompt's tokens,
/// its and the answer's milliseconds, the finish word, the drafts accepted and offered, the prompt's tokens reused, the
/// expert caches' hits and lookups (every routed entry), three of upstream's (0), the prompt's tokens read, the
/// lookups the GPU read over PCIe.
struct DoneLine {
    long long produced = 0;
    size_t prompt = 0;
    double prompt_ms = 0.0, decode_ms = 0.0;
    const char* finish = proto::kFinishLength;
    long long accepted = 0, offered = 0;
    size_t reused = 0;
    long long hits = 0, lookups = 0, read = 0, offloaded = 0;
};
void print_done(const DoneLine& d);
/// A PP line: `read` of `of` prompt tokens read in `ms`, and their rate
void print_progress(int64_t read, int64_t of, double ms);
/// A prompt read's PP lines, the milliseconds since `t0`: one each kEveryMs at most, and the read's last
class ProgressLines {
public:
    static constexpr double kEveryMs = 250;
    ProgressLines(int64_t of, std::chrono::steady_clock::time_point t0) : of_(of), t0_(t0) {}
    void at(int64_t read);

private:
    int64_t of_;
    std::chrono::steady_clock::time_point t0_, last_ = std::chrono::steady_clock::now();
};
/// The DONE of a request whose prompt's read ended it (a STOP; `finish`): no answer, `read` of the prompt's tokens read
inline void print_read_ended(size_t prompt, size_t reused, double prompt_ms, long long read,
                             const char* finish = proto::kFinishCancel) {
    print_done({0, prompt, prompt_ms, 0.0, finish, 0, 0, reused, 0, 0, read, 0});
}
/// A request's line on stderr, the one the tools that follow a server's log read: "lamina serve: N prompt tokens (R
/// reused) in X ms (S tok/s), G generated in Z ms (W tok/s), <finish><tail>" - the prompt's rate over the tokens read
/// (N - R); `tail` the path's own facts, each after ", " or "; "
void print_request_line(size_t prompt, size_t reused, double prompt_ms, long long generated, double gen_ms,
                        const char* finish, const std::string& tail);
/// print_request_line's tail for a request's drafts: ", drafts <kept> of <offered>" ("" where none were offered)
std::string drafts_tail(long long kept, long long offered);
/// The note of a request ended by non-finite logits: the state is not continued
void log_nonfinite();

/// The length of `a`'s and `b`'s common start, `limit` at most
inline size_t same_start(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t limit = SIZE_MAX) {
    const size_t end = std::min({a.size(), b.size(), limit});
    size_t n = 0;
    while (n < end && a[n] == b[n]) ++n;
    return n;
}
/// Without the prompt cache, where a prompt resumes the held tokens: all of them where the prompt goes on past them,
/// else none (read from the start)
inline size_t held_extends(const std::vector<int32_t>& held, const std::vector<int32_t>& ids) {
    return !held.empty() && held.size() < ids.size() && same_start(held, ids) == held.size() ? held.size() : 0;
}

/// Reads the image encoder's file (read_vision_records) and lays the pictures over the prompt's runs of a pad (`pads`:
/// a picture's, a video group's), a record a run, a row a cell, the ids as they are; `keys`: the server's for each
/// record (img_keys=), else the rows' hash.  "" or the error.  Ids outside int32 (a 64-bit list) are no pad.
std::string picture_cells(const std::string& path, const std::vector<int32_t>& ids, const std::vector<int32_t>& pads,
                          int64_t n_embd, const std::vector<uint64_t>& keys, ImageCells& r);
std::string picture_cells(const std::string& path, const std::vector<int64_t>& ids, const std::vector<int32_t>& pads,
                          int64_t n_embd, const std::vector<uint64_t>& keys, ImageCells& r);
/// picture_cells, and then each picture cell's id made negative, from its record's key and its row (the paths whose
/// prompt cache tells pictures apart by their cells' ids).  "" or the error.
std::string image_cells(const std::string& path, std::vector<int32_t>& ids, const std::vector<int32_t>& pads,
                        int64_t n_embd, const std::vector<uint64_t>& keys, ImageCells& r);

}   // namespace lamina::program
