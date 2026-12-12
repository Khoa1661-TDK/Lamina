// src/server/params.cpp - lamina's commands, settings table and command line (params.hpp).
#include "params.hpp"

#include "config.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/program/options.hpp"
#include "remote_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <stdexcept>

namespace lamina {

using K = ParamKind;

// The keys and their options.  Named alike: an option is its key with "-" for "_" (a section's key after the section's
// name: vision.max_tokens is --vision-max-tokens), but for the sampling defaults (llama.cpp's names) and the spellings
// kept from before (--lazy, --idle-unload, --open, --mcp-config).
const std::vector<SettingRule> kSamplingRules = {
    {"temperature", false, std::nullopt, std::nullopt, false, "a number (0 or below: greedy)", true},
    {"top_p", false, 0.0, 1.0, false, "0 <= top_p <= 1", true},
    {"min_p", false, 0.0, std::nullopt, false, "a number >= 0 (0, or above 1: off)"},
    {"presence_penalty", false, -2.0, 2.0, false, "-2 <= presence_penalty <= 2"},
    {"frequency_penalty", false, -2.0, 2.0, false, "-2 <= frequency_penalty <= 2"},
    {"repetition_penalty", false, 0.0, std::nullopt, true, "a number > 0 (1 = off)"},
    {"top_k", true, -1.0, std::nullopt, false,
     "an integer >= -1 (0 or -1: off; the engine keeps " + std::to_string(kernels::kTopKMax) + " at most)", true},
    {"penalty_last_n", true, std::nullopt, std::nullopt, false, "an integer (0: off, below 0: the whole history)"},
    {"seed", true, std::nullopt, std::nullopt, false, "an integer (0 or below: random)", true},
};

const std::vector<SettingRule> kSettingRules = {
    {"reasoning_budget_tokens", true, -1.0, std::nullopt, false, "a whole number of tokens (0 or -1: no budget)", true},
    {"idle_unload_s", false, 0.0, std::nullopt, false, "a number of seconds >= 0 (0 = never)"},
    {"engine_silence_s", false, 0.0, std::nullopt, false, "a number of seconds >= 0 (0 = no limit)"},
};

const SettingRule* sampling_rule(std::string_view key) {
    for (const SettingRule& r : kSamplingRules)
        if (r.key == key) return &r;
    return nullptr;
}

const SettingRule* setting_rule(std::string_view key) {
    if (const SettingRule* r = sampling_rule(key)) return r;
    for (const SettingRule& r : kSettingRules)
        if (r.key == key) return &r;
    return nullptr;
}

bool setting_ok(const SettingRule& r, const json& v) {
    if (!v.is_number()) return false;   // (a bool is none)
    const double d = v.get<double>();
    if (!std::isfinite(d) || (r.integer && d != std::floor(d))) return false;
    if (r.lo && (r.lo_open ? !(d > *r.lo) : !(d >= *r.lo))) return false;
    return !r.hi || d <= *r.hi;
}

const std::vector<Param> kParams = {
    {"", "", "", K::Str, "", "The model"},
    {"--model", "-m", "model", K::Path, "GGUF",
     "a GGUF model; any shard of a split model works. Without config args, its built-in preset selects the engine "
     "settings, GPUs and related files. lamina check also accepts a Hugging Face or GGUF URL"},
    {"--model-name", "", "model_name", K::Str, "NAME", "the model's name in the API (with -m: the file's)"},
    {"--aliases", "--alias", "aliases", K::List, "A,B", "other names the model answers to"},
    {"--lora-models", "", "lora_models", K::Value, "JSON",
     "API model names mapped to LoRA adapter ids and scales, for example "
     "{\"NAME\": [{\"id\": 0, \"scale\": 1}]}"},
    {"--arch", "", "arch", K::Str, "ARCH",
     "the architecture whose model card supplies default sampling (default: the file's)"},
    {"--chat-template-file", "", "chat_template_file", K::Path, "FILE", "a chat template in place of the model file's"},

    {"", "", "", K::Str, "", "Vision"},
    {"--mmproj", "", "vision.mmproj", K::Path, "FILE",
     "the image projector (with -m: a matching *mmproj*.gguf beside the model)"},
    {"--no-mmproj", "", "vision", K::Off, "", "no pictures"},
    {"--vision-gpu", "", "vision.gpu", K::Bool, "",
     "run the image encoder on a GPU (with -m: on; --no-vision-gpu: use the CPU)"},
    {"--vision-cuda-device", "", "vision.cuda_device", K::Str, "UUID", "that GPU (nvidia-smi -L lists the UUIDs)"},
    {"--vision-lend", "", "vision.lend", K::Bool, "",
     "release the encoder's VRAM between pictures and borrow it from the engine when needed (with -m: on)"},
    {"--vision-q8", "", "vision.q8", K::Str, "mmq|fp16",
     "multiply a Q8_0 projector with quantized inputs (mmq, default) or FP16 inputs"},
    {"--vision-threads", "", "vision.threads", K::Int, "N", "the encoder's CPU threads (with -m: the logical cores)"},
    {"--vision-max-tokens", "", "vision.max_tokens", K::Int, "N", "a picture's tokens at most"},
    {"--vision-min-tokens", "", "vision.min_tokens", K::Int, "N", "a picture's tokens at least"},
    {"--vision-ffmpeg", "", "vision.ffmpeg", K::Path, "FILE",
     "ffmpeg 5.1 or newer for reading video frames (default: from PATH)"},
    {"--vision-ffprobe", "", "vision.ffprobe", K::Path, "FILE",
     "ffprobe for reading video metadata (default: beside --vision-ffmpeg, then from PATH)"},
    {"--vision-video-max", "", "vision.video_max", K::Str, "SIZE",
     "largest video downloaded from an http(s) URL (default 1G; held in RAM without --vision-temp-dir)"},
    {"--vision-temp-dir", "", "vision.temp_dir", K::Path, "DIR",
     "stream media downloads to this folder instead of RAM; also use it for temporary media files"},
    {"--vision-cache-dir", "", "vision.cache_dir", K::Path, "DIR",
     "cache uploaded and downloaded media in this folder, including across restarts"},
    {"--vision-cache-dir-max-size", "", "vision.cache_dir_max_size", K::Str, "SIZE",
     "that folder's files at most (default 1G): the least recently used leave first"},
    {"--media-path", "", "media_path", K::Path, "DIR",
     "limit local media requests to this folder (/: any file); required for local files when serving a network"},
    {"--media-allow-private-urls", "", "media_allow_private_urls", K::Bool, "",
     "picture and video URLs may name this computer's or a private network's addresses (refused by default)"},
    {"--vision-model", "", "vision.model", K::Path, "GGUF", "accepted for compatibility; no effect"},

    {"", "", "", K::Str, "", "Running the engine"},
    {"--gpu", "", "gpu", K::Many, "CARD[,key=value...]",
     "a GPU and optional settings; repeat in role order. CARD may be a unique name, UUID prefix, PCI bus id, "
     "nvidia-smi index, or auto"},
    {"--p2p", "", "p2p", K::Value, "auto|off|RULES",
     "GPU peer access: auto (default), off, or comma-separated CARD+CARD=MODE rules; lamina check shows the result"},
    {"--parallel", "", "parallel", K::Int, "N", "requests decoding together in the engine's batch slots"},
    {"--expert-profile-save", "", "expert_profile_save", K::Path, "FILE",
     "save learned expert usage for future starts (with -m: beside the program)"},
    {"--expert-profile-save-every", "", "expert_profile_save_every", K::Num, "MIN",
     "minutes between those saves (0: at exit only)"},
    {"--engine-silence-s", "", "engine_silence_s", K::Num, "S",
     "a request ends when the engine says nothing this long (default 300; 0: no limit)"},
    {"--effort-position", "", "effort_position", K::Str, "start|end",
     "where a request's non-default reasoning effort goes: end keeps the cached conversation when it changes"},
    {"--log", "--log-file", "log", K::Path, "FILE", "the engine's log (with -m: beside the program)"},
    {"--cwd", "", "cwd", K::Path, "DIR",
     "the engine's working folder and base for relative config paths (default: the config's folder)"},
    {"--env", "", "env", K::Pairs, "NAME=VALUE", "a variable of the engine's environment (again for more)"},
    {"--lib-dirs", "", "lib_dirs", K::List, "D1,D2", "accepted for compatibility; no effect"},

    {"", "", "", K::Str, "", "The network and access"},
    {"--host", "", "host", K::Str, "HOST",
     "address to listen on (default 127.0.0.1); non-loopback addresses require an API key"},
    {"--port", "", "port", K::Int, "N", "the port (default 8095, with -m the preset's; 0: one the system picks)"},
    {"--api-key", "", "api_key", K::Str, "KEY", "require one of these comma-separated API keys (also $LAMINA_API_KEY)"},
    {"--cors-origins", "", "cors_origins", K::List, "O1,O2", "web pages' origins allowed to call /v1/* (*: any)"},
    {"--trusted-origins", "", "trusted_origins", K::List, "O1,O2", "origins trusted as this server's own pages"},
    {"--allowed-hosts", "", "allowed_hosts", K::List, "H1,H2",
     "other host names it answers to (*: any; also $LAMINA_ALLOWED_HOSTS)"},
    {"--offline", "", "offline", K::Bool, "", "no image URLs fetched, no MCP servers or before_load commands"},
    {"--api-monitor", "", "api_monitor", K::Bool, "",
     "the request monitor at /api-monitor (the last 100 requests in "
     "memory)"},
    {"--mcp-servers", "", "mcp_servers", K::Value, "JSON",
     "MCP servers for web chat, as a Claude Desktop-style JSON object"},
    {"--mcp-config", "", "mcp_config", K::Path, "FILE", "MCP servers from a Claude Desktop-style config file"},
    {"--mcp-timeout-s", "", "mcp.timeout_s", K::Num, "S", "an MCP tool call's time limit"},
    {"--mcp-start-timeout-s", "", "mcp.start_timeout_s", K::Num, "S", "an MCP server's time to start"},
    {"--mcp-max-result-chars", "", "mcp.max_result_chars", K::Int, "N", "a tool result's characters at most"},
    {"--mcp-max-rounds", "", "mcp.max_rounds", K::Int, "N", "tool-call rounds of one chat reply at most"},

    {"", "", "", K::Str, "", "Loading and stopping"},
    {"--lazy-load", "--lazy", "lazy_load", K::Bool, "", "start unloaded: the first request loads the model"},
    {"--idle-unload-s", "--idle-unload", "idle_unload_s", K::Num, "S",
     "unload the model after this long without requests (0: never)"},
    {"--min-free-vram-mib", "", "min_free_vram_mib", K::Int, "N",
     "load an unloaded model only when this much VRAM is free, else 503"},
    {"--before-load", "", "before_load", K::Value, "CMD",
     "run this command before loading the model (use a JSON list for a program and arguments)"},
    {"--before-load-timeout-s", "", "before_load_timeout_s", K::Num, "S", "that command's time limit"},
    {"--before-load-ignore-failure", "", "before_load_ignore_failure", K::Bool, "",
     "load the model even when that command fails"},
    {"--before-load-strict", "", "before_load_strict", K::Bool, "", "answer 503 when that command fails"},
    {"--max-queue", "", "max_queue", K::Int, "N",
     "inference calls that may wait beyond the slots (0: refuse overload)"},
    {"--queue-timeout", "", "queue_timeout", K::Num, "S",
     "the longest wait for the first engine turn, 0.1..600 (needs max_queue)"},
    {"--shutdown-timeout", "", "shutdown_timeout", K::Num, "S",
     "on a stop, running requests may finish for up to S seconds (0..300)"},
    {"--ready-file", "", "ready_file", K::Str, "FILE",
     "write this new absolute-path JSON file when the server is ready"},
    {"--open-browser", "--open", "open_browser", K::Bool, "",
     "open the web app in the browser once the model is ready"},
    {"--prevent-sleep", "", "prevent_sleep", K::Bool, "", "Windows: the PC stays awake while a request runs or waits"},

    {"", "", "", K::Str, "", "Request defaults"},
    {"--temperature", "--temp", "sampling.temperature", K::Num, "T", "the temperature (0: greedy)"},
    {"--top-p", "", "sampling.top_p", K::Num, "P", "top_p"},
    {"--top-k", "", "sampling.top_k", K::Int, "K", "top_k (0 or -1: off; 64 at most)"},
    {"--min-p", "", "sampling.min_p", K::Num, "P", "min_p"},
    {"--presence-penalty", "", "sampling.presence_penalty", K::Num, "X", "presence_penalty"},
    {"--frequency-penalty", "", "sampling.frequency_penalty", K::Num, "X", "frequency_penalty"},
    {"--repetition-penalty", "--repeat-penalty", "sampling.repetition_penalty", K::Num, "X",
     "repetition_penalty (1: off)"},
    {"--penalty-last-n", "--repeat-last-n", "sampling.penalty_last_n", K::Int, "N",
     "the tokens the penalties look back over (default 64; 0: off; -1: the whole history, 4096 at most)"},
    {"--seed", "", "sampling.seed", K::Int, "N", "the seed (0 or below: random)"},
    {"--reasoning-effort", "", "reasoning_effort", K::Str, "LEVEL", "the thinking level"},
    {"--reasoning-budget-tokens", "--reasoning-budget", "reasoning_budget_tokens", K::Int, "N",
     "a request's thinking at most (0 or -1: no cap)"},
    {"--answer-room", "", "answer_room", K::Bool, "",
     "finish reasoning with a quarter of max_tokens left for the answer (default on)"},
    {"--fit-max-tokens", "", "fit_max_tokens", K::Bool, "",
     "shorten max_tokens to the remaining context (default on; off: return 400)"},
    {"--anthropic-thinking", "", "anthropic_thinking", K::Str, "model|on_request",
     "when an Anthropic request omits thinking, follow the model or require the request to enable it"},
    {"--tool-call-recovery", "", "tool_call_recovery", K::Bool, "",
     "also read tool calls written in a few other forms"},
    {"--repeat-stop-tokens", "", "repeat_stop_tokens", K::Int, "N",
     "a reply repeating one token this many times ends (default 256; 0: off)"},
    {"--reasoning-close-retry", "", "reasoning_close_retry", K::Bool, "",
     "a thinking that ended with no answer is closed and the reply goes on once"},
    {"--literal-markers", "", "literal_markers", K::Bool, "",
     "treat a quoted end-of-turn marker as text instead of ending the reply (default on)"},
    {"--short-opening-tokens", "", "short_opening_tokens", K::Int, "N",
     "a conversation's only message of up to N tokens is read as at the medium effort"},
    {"--reasoning-loop-recovery", "", "reasoning_loop_recovery", K::Value, "stop|recover|false",
     "stop or restart a reply whose reasoning repeats whole passages"},
    {"--codex-compaction-cache", "", "codex_compaction_cache", K::Bool, "", "Codex's compaction requests from a cache"},
    {"--codex-thread-titles", "", "codex_thread_titles", K::Bool, "",
     "Codex's thread-title requests answered without the engine"},
    {"--env-to-user", "", "env_to_user", K::Bool, "",
     "move OpenCode's <env> block to the first user message to keep the system prompt cacheable"},

    {"", "", "", K::Str, "", "Image generation (the images section: docs/USING.md, Image generation)"},
    {"--images-exe", "", "images.exe", K::Path, "FILE", "sd-cli"},
    {"--images-diffusion-model", "", "images.diffusion_model", K::Path, "FILE", "the denoiser"},
    {"--images-vae", "", "images.vae", K::Path, "FILE", "the VAE"},
    {"--images-llm", "", "images.llm", K::Path, "FILE", "the text encoder"},
    {"--images-model-name", "", "images.model_name", K::Str, "NAME", "the image model's name in the API"},
    {"--images-backend", "", "images.backend", K::Str, "NAME", "sd-cli's backend"},
    {"--images-quant", "", "images.quant", K::Str, "Q", "the denoiser's quant"},
    {"--images-args", "", "images.args", K::List, "A,B", "sd-cli's own options (a JSON list for ones with commas)"},
    {"--images-native", "", "images.native", K::Bool, "", "Lamina's DiT runner inside sd-cli (CUDA builds)"},
    {"--images-gpu", "", "images.gpu", K::Value, "N", "the GPU sd-cli runs on"},
    {"--images-gpu-policy", "", "images.gpu_policy", K::Str, "auto|keep|unload",
     "keep or unload the text model during image jobs, or decide from free VRAM"},
    {"--images-reload", "", "images.reload", K::Str, "lazy|eager",
     "reload an unloaded text model on the next request or when the image job ends"},
    {"--images-need-mib", "", "images.need_mib", K::Int, "N", "the VRAM a job takes (auto: by its size)"},
    {"--images-out-dir", "", "images.out_dir", K::Path, "DIR", "where the images go (default: a temporary folder)"},
    {"--images-keep-files", "", "images.keep_files", K::Int, "N", "the newest images kept there (default 64)"},
    {"--images-steps", "", "images.steps", K::Int, "N", "the denoising steps a request leaves out"},
    {"--images-sigmas", "", "images.sigmas", K::Str, "S", "the schedule's sigmas"},
    {"--images-max-n", "", "images.max_n", K::Int, "N", "images a request at most (default 4)"},
    {"--images-max-side", "", "images.max_side", K::Int, "N", "an image's side at most (default 2048)"},
    {"--images-timeout-s", "", "images.timeout_s", K::Num, "S", "a job's time limit (default 3600)"},
    {"--images-lib-dirs", "", "images.lib_dirs", K::List, "D1,D2", "folders searched first for sd-cli's libraries"},
    {"--images-env", "", "images.env", K::Pairs, "NAME=VALUE", "a variable of sd-cli's environment (again for more)"},

    {"", "", "", K::Str, "", "The tests' scripted engine"},
    {"--engine", "", "engine", K::Str, "lamina|mock", "lamina (the default) or mock: the scripted engine"},
    {"--tokenizer", "", "tokenizer", K::Path, "GGUF", "the mock engine's tokenizer and chat template (a model's file)"},
    {"--script", "", "scripts", K::Many, "TEXT", "the mock engine's answer (again: requests get them in turn)"},
    {"--script-cycle", "", "script_cycle", K::Bool, "", "the scripts again from the first, not the last repeated"},
    {"--script-delay", "", "script_delay", K::Num, "S", "seconds between the mock engine's tokens"},
};

namespace {

std::vector<std::string_view> words(std::string_view s) {
    std::vector<std::string_view> out;
    for (size_t at = 0; at < s.size();) {
        const size_t sp = s.find(' ', at);
        const size_t end = sp == std::string_view::npos ? s.size() : sp;
        if (end > at) out.push_back(s.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

bool names(const Param& p, std::string_view flag) {
    if (p.flag.empty()) return false;
    if (p.flag == flag) return true;
    for (const std::string_view a : words(p.aliases))
        if (a == flag) return true;
    return false;
}

[[noreturn]] void bad(const std::string& flag, const std::string& what) {
    throw std::invalid_argument("argument " + flag + ": " + what);
}

json parse_value(const Param& p, const std::string& flag, const std::string& v) {
    switch (p.kind) {
        case K::Int: {
            try {
                size_t used = 0;
                const long long n = std::stoll(v, &used);
                if (used == v.size()) return json((int64_t) n);
            } catch (const std::exception&) {}
            bad(flag, "expected a whole number, not '" + v + "'");
        }
        case K::Num: {
            try {
                size_t used = 0;
                const double d = std::stod(v, &used);
                if (used == v.size()) {
                    if (v.find_first_of(".eEnN") == std::string::npos) return json((int64_t) std::stoll(v));
                    return json(d);
                }
            } catch (const std::exception&) {}
            bad(flag, "expected a number, not '" + v + "'");
        }
        case K::Bool: {
            const std::string l = lower(v);
            if (l == "true" || l == "1" || l == "yes" || l == "on") return true;
            if (l == "false" || l == "0" || l == "no" || l == "off") return false;
            bad(flag, "expected true or false, not '" + v + "'");
        }
        case K::List: {
            if (starts_with(strip(v), "[")) {
                json a;
                if (!py_loads(v, a) || !a.is_array()) bad(flag, "expected a JSON list or comma-separated values");
                return a;
            }
            json a = json::array();
            for (const auto& x : split(v, ","))
                if (!strip(x).empty()) a.push_back(std::string(strip(x)));
            return a;
        }
        case K::Many: return json::array({v});
        case K::Pairs: {
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0) bad(flag, "expected NAME=VALUE, not '" + v + "'");
            return json{{v.substr(0, eq), v.substr(eq + 1)}};
        }
        case K::Value: {
            json j;
            if (py_loads(v, j) && !j.is_string()) return j;
            return v;
        }
        case K::Path:
            // (-m URL: check reads it; a lone "/" or "\\" kept: --media-path's any file, which absolute() would make
            // the current drive's root on Windows)
            if (is_url(v) || v == "/" || v == "\\") return v;
            return u8_str(std::filesystem::absolute(u8_path(v)).lexically_normal());
        case K::Str:
        case K::Off: break;
    }
    return v;
}

}   // namespace

const Param* find_param(std::string_view flag, bool* negated) {
    if (negated != nullptr) *negated = false;
    for (const Param& p : kParams)
        if (names(p, flag)) return &p;
    if (const auto rest = after_prefix(flag, "--no-")) {   // a switch's off form
        const std::string on = "--" + std::string(*rest);
        for (const Param& p : kParams)
            if (p.kind == K::Bool && names(p, on)) {
                if (negated != nullptr) *negated = true;
                return &p;
            }
    }
    return nullptr;
}

void set_setting(json& cfg, std::string_view key, json v) {
    const size_t dot = key.find('.');
    if (dot == std::string_view::npos) {
        cfg[std::string(key)] = std::move(v);
        return;
    }
    json& section = cfg[std::string(key.substr(0, dot))];
    if (!section.is_object()) section = json::object();
    set_setting(section, key.substr(dot + 1), std::move(v));
}

namespace {

/// the value at `key` in `cfg`, or nullptr
json* setting_at(json& cfg, std::string_view key) {
    const size_t dot = key.find('.');
    const std::string head(key.substr(0, dot));
    if (!cfg.is_object() || !cfg.contains(head)) return nullptr;
    json& v = cfg[head];
    return dot == std::string_view::npos ? &v : setting_at(v, key.substr(dot + 1));
}

}   // namespace

const std::vector<Command> kCommands = {
    {"serve", "serve a model through the web app and OpenAI, Anthropic and Responses APIs"},
    {"check", "show available hardware and whether a local or remote model can run, without loading it"},
    {"bench", "benchmark a model through Lamina's API and create a shareable report"},
    {"write-config", "write the effective command-line configuration to a file"},
    {"version", "the program's version (also -v, --version)"},
    {"help", "these commands; help COMMAND: its options (also -h, --help)"},
};

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine cl;
    const std::string first = argc > 1 ? argv[1] : "";
    if (first != "serve" && first != "check" && first != "bench" && first != "write-config")
        throw std::invalid_argument(first.empty() || starts_with(first, "-") ? "a command comes first"
                                                                             : "'" + first + "' is no command");
    cl.command = first;
    cl.check = first == "check";
    const bool bench = first == "bench";
    int i = 2;
    if (first == "write-config" && argc > 2 && !starts_with(argv[2], "-")) cl.write_config = argv[i++];
    for (; i < argc; ++i) {
        std::string o = argv[i], v;
        const size_t eq = o.find('=');
        const bool inline_value = starts_with(o, "--") && eq != std::string::npos;
        if (inline_value) {
            v = o.substr(eq + 1);
            o = o.substr(0, eq);
        }
        auto value = [&]() -> std::string {
            if (inline_value) return v;
            if (i + 1 >= argc) bad(o, "expected one argument");
            return argv[++i];
        };
        if (o == "-h" || o == "--help") {
            cl.help = true;
            continue;
        }
        if (o == "-v" || o == "--version") {
            cl.version = true;
            continue;
        }
        if (o == "--config") {
            cl.config = value();
            continue;
        }
        if (o == "--verbose" && cl.check) {
            if (inline_value) bad(o, "takes no value");
            cl.verbose = true;
            continue;
        }
        static const char* const bench_flags[] = {"--url",   "--runs", "--clients", "--long",
                                                  "--think", "--out",  "--compare"};
        if (bench && std::find(std::begin(bench_flags), std::end(bench_flags), o) != std::end(bench_flags)) {
            // the benchmark's (src/server/bench.hpp): command-line options, no config keys
            auto whole = [&](int lo, int hi) {
                const std::string v = value();
                try {
                    size_t used = 0;
                    const long long n = std::stoll(v, &used);
                    if (used == v.size() && n >= lo && n <= hi) return (int) n;
                } catch (const std::exception&) {}
                bad(o, "expected a whole number in " + std::to_string(lo) + ".." + std::to_string(hi) + ", not '" + v +
                           "'");
            };
            auto absolute = [](const std::string& p) {
                return u8_str(std::filesystem::absolute(u8_path(p)).lexically_normal());
            };
            if (o == "--long" || o == "--think") {
                if (inline_value) bad(o, "takes no value");
                (o == "--long" ? cl.bench_long : cl.bench_think) = true;
                cl.bench_options = true;
                continue;
            }
            if (o == "--url") {
                cl.bench_url = value();
                continue;
            }
            if (o == "--runs" || o == "--clients") {
                (o == "--runs" ? cl.bench_runs : cl.bench_clients) = o == "--runs" ? whole(1, 100) : whole(0, 256);
                cl.bench_options = true;
                continue;
            }
            if (o == "--out") {
                cl.bench_out = absolute(value());
                cl.bench_options = true;
                continue;
            }
            if (o == "--compare") {   // OLD, and NEW when the next word is no option
                cl.bench_compare.push_back(absolute(value()));
                if (!inline_value && i + 1 < argc && !starts_with(argv[i + 1], "--"))
                    cl.bench_compare.push_back(absolute(argv[++i]));
                if (cl.bench_compare.size() > 2) bad(o, "takes one report (OLD) or two (OLD NEW)");
                continue;
            }
        }
        bool negated = false;
        if (const Param* p = find_param(o, &negated)) {
            if (p->kind == K::Off) {
                if (inline_value) bad(o, "takes no value");
                set_setting(cl.settings, p->key, false);
            } else if (p->kind == K::Bool) {
                if (negated && inline_value) bad(o, "takes no value");
                set_setting(cl.settings, p->key,
                            negated        ? json(false)
                            : inline_value ? parse_value(*p, o, v)
                                           : json(true));
            } else {
                json x = parse_value(*p, o, value());
                json* now = setting_at(cl.settings, p->key);
                if ((p->kind == K::List || p->kind == K::Many) && now != nullptr && now->is_array()) {
                    for (auto& e : x) now->push_back(std::move(e));   // given again: appended
                } else if (p->kind == K::Pairs && now != nullptr && now->is_object()) {
                    for (auto it = x.begin(); it != x.end(); ++it) (*now)[it.key()] = it.value();
                } else {
                    set_setting(cl.settings, p->key, std::move(x));
                }
            }
            continue;
        }
        if (starts_with(o, "--") && o.size() > 2) {   // the engine's, with the values after it
            EngineOption eo{o};
            if (inline_value) eo.push_back(v);
            else
                while (i + 1 < argc && !starts_with(argv[i + 1], "--")) eo.push_back(argv[++i]);
            cl.engine.push_back(std::move(eo));
            continue;
        }
        throw std::invalid_argument("unrecognized arguments: " + std::string(argv[i]));
    }
    if (first == "write-config" && cl.write_config.empty() && !cl.help && !cl.version)
        throw std::invalid_argument("the file to write comes first: lamina write-config FILE [options]");
    cl.bench = bench && cl.bench_url.empty() && cl.bench_compare.size() != 2;
    if (json* g = setting_at(cl.settings, "gpu")) *g = gpu_canonical(*g);   // --gpu 0,2: [0, 2]; cards: one item each
    return cl;
}

void merge_settings(json& base, const json& over) {
    if (!over.is_object()) return;
    for (auto it = over.begin(); it != over.end(); ++it) {
        json& b = base[it.key()];
        if (it.value().is_object() && b.is_object()) merge_settings(b, it.value());
        else b = it.value();
    }
}

std::vector<std::string> unknown_keys(const json& cfg) {
    std::vector<std::string> out;
    if (!cfg.is_object()) return out;
    for (auto it = cfg.begin(); it != cfg.end(); ++it) {
        const std::string& k = it.key();
        if (k == "args" || k == "mcpServers") continue;
        bool known = false;
        for (const Param& p : kParams) {
            const std::string_view top = p.key.substr(0, p.key.find('.'));
            if (!p.flag.empty() && top == k) {
                known = true;
                break;
            }
        }
        if (!known) out.push_back(k);
    }
    return out;
}

namespace {

constexpr size_t kWidth = 118, kCol = 36;

using Lines = std::initializer_list<std::pair<const char*, const char*>>;

std::string help_lines(Lines lines) {
    std::string out;
    for (const auto& [left, help] : lines) out += program::help_line(left, help, kWidth, kCol);
    return out;
}

/// a command's help but serve's: what it does, its forms, its own options, then the options of serve's it takes
std::string other_help(std::string_view what, std::initializer_list<const char*> forms, Lines options) {
    std::string out = program::wrapped(what, 0, kWidth, 0) + "\n";
    for (const char* form : forms) out += std::string("  ") + form + "\n";
    out += "\nOptions\n" + help_lines(options) + program::help_line("-h, --help", "this text", kWidth, kCol);
    return out + "\n" +
           program::wrapped("This command also accepts the model, server and engine options listed by "
                            "lamina serve --help.",
                            0, kWidth, 0);
}

}   // namespace

std::string command_usage(std::string_view command) {
    if (command == "serve") return "lamina serve -m MODEL.gguf | --config FILE [options] [engine options]";
    if (command == "check") return "lamina check [-m MODEL.gguf | -m URL | --config FILE] [options] [engine options]";
    if (command == "bench")
        return "lamina bench -m MODEL.gguf | --config FILE [options] [engine options] | --url URL | --compare OLD NEW";
    if (command == "write-config")
        return "lamina write-config FILE -m MODEL.gguf | --config FILE [options] [engine options]";
    return "lamina <command> [options]";
}

std::string commands_help() {
    std::string out = "Lamina v" LAMINA_VERSION ", an inference engine\n"
                      "\n"
                      "  lamina <command> [options]\n"
                      "\n"
                      "Commands\n";
    for (const Command& c : kCommands) out += program::help_line(c.name, c.what, kWidth, 16);
    return out + "\n" +
           program::wrapped(
               "lamina <command> --help lists a command's options; docs/PARAMETERS.md describes every one.", 0, kWidth,
               0);
}

std::string command_help(std::string_view command) {
    using program::help_line;
    using program::wrapped;
    if (command == "check")
        return other_help(
            "lamina check reports the available hardware and, for a model, its requirements, placement and whether "
            "it can start. It reads metadata only and exits with 1 when the model cannot run. -m also accepts a "
            "Hugging Face repository, folder or file URL, or any GGUF URL.",
            {"lamina check", "lamina check -m MODEL.gguf [options] [engine options]",
             "lamina check --config FILE [options] [engine options]", "lamina check -m URL [options]"},
            {{"--verbose", "explain each file when a URL contains several"}});
    if (command == "bench")
        return other_help(
            "lamina bench runs a practical API suite: short questions, 4K and 16K prompts, and a coding-agent "
            "session. It usually takes 3-10 minutes and writes a shareable report. --url benchmarks an existing "
            "server; --compare compares reports without running a model.",
            {"lamina bench -m MODEL.gguf [options] [engine options]",
             "lamina bench --config FILE [options] [engine options]", "lamina bench --url URL [options]",
             "lamina bench --compare OLD NEW"},
            {{"--url URL", "the suite against a Lamina server that runs (http://127.0.0.1:8081)"},
             {"--runs N", "runs per test (default 3)"},
             {"--clients N", "also test N simultaneous requests"},
             {"--long", "also test a prompt of about 32K tokens"},
             {"--think", "enable thinking (off by default for short, comparable answers)"},
             {"--out DIR", "where the report's folder goes (default: bench-results beside the program)"},
             {"--compare OLD [NEW]", "compare this run with OLD, or compare OLD with NEW without running tests"}});
    if (command == "write-config")
        return other_help(
            "lamina write-config writes the effective preset, config-file and command-line settings to FILE. It "
            "keeps an existing file as FILE.bak and preserves custom keys. Run the result with lamina serve --config "
            "FILE.",
            {"lamina write-config FILE -m MODEL.gguf [options] [engine options]",
             "lamina write-config FILE --config OLD.json [options] [engine options]"},
            {});
    std::string out = "lamina serve runs a model behind the web app and OpenAI, Anthropic and Responses APIs.\n"
                      "\n"
                      "  lamina serve -m MODEL.gguf [options] [engine options]\n"
                      "  lamina serve --config FILE [options] [engine options]\n"
                      "\n";
    out += wrapped("Names in [brackets] are config keys; engine options belong in the config's \"args\" object. "
                   "Command-line values override the config, which overrides the model preset. Use --no-<name> to "
                   "disable a switch. See docs/PARAMETERS.md for defaults, examples and trade-offs.",
                   0, kWidth, 0);
    out += "\nThe config\n" +
           help_lines({{"--config FILE", "the run config to start from (lamina write-config writes one)"},
                       {"-h, --help", "this text"}});
    for (const Param& p : kParams) {
        if (p.flag.empty()) {
            out += "\n" + std::string(p.help) + "\n";
            continue;
        }
        std::string l;
        for (const std::string_view a : words(p.aliases))
            if (a.size() == 2) l += std::string(a) + ", ";   // a short one first: -m, --model
        l += std::string(p.flag);
        for (const std::string_view a : words(p.aliases))
            if (a.size() > 2) l += ", " + std::string(a);
        if (!p.arg.empty()) l += " " + std::string(p.arg);
        out += help_line(l, "[" + std::string(p.key) + "] " + std::string(p.help), kWidth, kCol);
    }
    out += "\n\nEngine options (config key: args)\n" +
           wrapped("The model preset may change these defaults. lamina check -m MODEL.gguf shows the effective "
                   "settings.",
                   0, kWidth, 0);
    out += program::options_help(program::kListServed, true, kWidth, kCol);
    return out;
}

}   // namespace lamina
