// src/server/main.cpp - lamina: the OpenAI, Anthropic and Responses APIs and the web app in front of the engine,
// which runs on a thread of this process (upstream's main, serve/server.py), and the commands that check and measure
// it.
//
//   lamina serve -m MODEL.gguf                      a model file, its config built from the preset for it
//   lamina serve --config FILE                      the model a run config names
//   lamina serve --engine mock --tokenizer <gguf>   a scripted engine (the tests')
//   lamina check -m MODEL.gguf                      this PC and the model, nothing loaded (model_check.hpp)
//   lamina bench -m MODEL.gguf                      the model measured through this server's API (bench.hpp)
//   lamina write-config FILE -m MODEL.gguf          the config the command line runs, written
#include "bench.hpp"
#include "config.hpp"
#include "engine.hpp"
#include "family.hpp"
#include "frontend.hpp"
#include "http_server.hpp"
#include "images.hpp"
#include "keepawake.hpp"
#include "log.hpp"
#include "mcp.hpp"
#include "model_config.hpp"
#include "net.hpp"
#include "params.hpp"
#include "process.hpp"
#include "prometheus.hpp"
#include "remote_model.hpp"
#include "runconfig.hpp"
#include "service.hpp"
#include "telemetry.hpp"
#include "vision.hpp"

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/program/engine.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <thread>
#include <tuple>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

using namespace lamina;

namespace {
constexpr auto kConsoleCloseWait = std::chrono::milliseconds(4500);   // the system ends the process soon after
constexpr double kCancelledDrainS = 5;   // a drain's cancelled requests (or a stop's at once) ending

// a config or a command line that asks for replicas (an engine on each group of the cards) is refused
constexpr const char* kOneEngine = "replicas are no longer supported, a server runs one engine";

std::atomic<int> g_stops{0};   // stop requests so far (a second Ctrl+C ends the engine at once)
std::atomic<const char*> g_reason{"sigint"};
std::atomic<bool> g_finished{false};   // the clean stop is over (a Windows console event waits for it)

void request_stop(const char* reason) {
    g_reason = reason;
    if (g_stops.fetch_add(1) >= 1) std::_Exit(kExitInterrupted);   // no waiting for the engine to free its memory
}

#ifdef _WIN32
BOOL WINAPI on_console(DWORD event) {
    switch (event) {
        case CTRL_C_EVENT: request_stop("sigint"); return TRUE;
        case CTRL_BREAK_EVENT: request_stop("sigbreak"); return TRUE;
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            // the system ends the process a few seconds after this returns: wait for the clean stop (up to 4.5 s)
            request_stop(event == CTRL_CLOSE_EVENT    ? "console-close"
                         : event == CTRL_LOGOFF_EVENT ? "logoff"
                                                      : "shutdown");
            for (const auto until = std::chrono::steady_clock::now() + kConsoleCloseWait;
                 !g_finished && std::chrono::steady_clock::now() < until;)
                Sleep(100);
            return TRUE;
        default: return FALSE;
    }
}
#else
void on_signal(int sig) { request_stop(sig == SIGTERM ? "sigterm" : sig == SIGHUP ? "sighup" : "sigint"); }
#endif

void install_stop_handlers() {
    // every ordinary way of being asked to stop takes Ctrl+C's path (QUIT to the engine, then exit), installed before
    // anything slow starts
#ifdef _WIN32
    SetConsoleCtrlHandler(on_console, TRUE);
#else
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    struct sigaction old{};
    sigaction(SIGHUP, nullptr, &old);
    if (old.sa_handler != SIG_IGN) std::signal(SIGHUP, on_signal);   // nohup: a hangup ignored at start stays ignored
#endif
}

std::string g_command;   // the command line's command ("": none yet)

void say_usage_error(const std::string& msg) {
    say_err("usage: " + command_usage(g_command) + " (lamina " + (g_command.empty() ? "help" : g_command + " --help") +
            " lists them)");
    say_err("lamina: error: " + msg);
}

/// a command line or a config lamina refuses: main says it under the command's usage line, exit code 2 (no
/// std::exception, which a step's own catch would take for its failure)
struct UsageError {
    std::string message;
};
[[noreturn]] void usage_error(const std::string& msg) { throw UsageError{msg}; }

void open_browser(const std::string& url) {
#ifdef _WIN32
    ShellExecuteW(nullptr, L"open", widen(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
    try {
        SpawnOptions o;
        o.args = {"xdg-open", url};
        o.in = SpawnOptions::null;
        o.out = SpawnOptions::null;
        o.err = SpawnOptions::null;
        o.contain = false;
        Process p(o);
        p.wait(-1);
    } catch (const std::exception&) {}
#endif
}

long self_pid() {
#ifdef _WIN32
    return (long) GetCurrentProcessId();
#else
    return (long) getpid();
#endif
}

/// a file removed when it goes out of scope, however the run ends (bench's copy of the expert profile, which the
/// engine saves into at its close: declared before the engine, so removed after it)
struct RemovedAtEnd {
    std::string path;
    RemovedAtEnd() = default;
    RemovedAtEnd(const RemovedAtEnd&) = delete;
    RemovedAtEnd& operator=(const RemovedAtEnd&) = delete;
    ~RemovedAtEnd() {
        if (path.empty()) return;
        std::error_code ec;
        std::filesystem::remove(u8_path(path), ec);
    }
};

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (const auto& s : v) out += (out.empty() ? "" : sep) + s;
    return out;
}

std::string server_names(const McpHub& hub) {
    std::string out;
    for (const auto& srv : hub.servers) out += (out.empty() ? "" : ", ") + srv->name;
    return out;
}

/// "k=v, ..." as Python prints a dict's items
std::string items(const json& d) {
    std::string out;
    for (auto it = d.begin(); it != d.end(); ++it)
        out += (out.empty() ? "" : ", ") + it.key() + "=" +
               (it.value().is_string() ? it.value().get<std::string>() : py_repr_value(it.value()));
    return out;
}

/// the command line's engine options as the engine's own parser reads them, for the family of the config's model:
/// false when it refuses one (said, the engine's line above it)
bool engine_options_ok(const json& cfg, const std::vector<EngineOption>& opts) {
    std::vector<std::string> line{"lamina-engine", "--serve", "--native", model_file(cfg)};
    for (const EngineOption& o : opts) line.insert(line.end(), o.begin(), o.end());
    std::vector<char*> argv;
    for (std::string& w : line) argv.push_back(w.data());
    argv.push_back(nullptr);
    if (lamina::program::check_args((int) line.size(), argv.data()) == 0) return true;
    log_err("the engine of this model does not take an option of the command line (above)");
    return false;
}

/// -m: the GPU the engine runs on, as the args name it now (an engine option may have named another)
void say_main_gpu(const json& cfg, const std::vector<GpuInfo>& gpus) {
    const std::vector<int> on = engine_gpus(cfg, gpus);
    for (const GpuInfo& g : gpus)
        if (!on.empty() && g.index == on.front())
            log_line("it runs on GPU " + std::to_string(g.index) + ", " + g.name + " (--gpu names another)");
}

/// a model the file or the command line names for a config with its own engine options: in place of their --native,
/// and of the vision section's model
void use_model(json& cfg, const std::string& model) {
    json args = jget(cfg, "args").is_array() ? cfg["args"] : json::array();
    bool named = false;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == "--native") {
            args[i + 1] = model;
            named = true;
        }
    if (!named) {
        args.push_back("--native");
        args.push_back(model);
    }
    cfg["args"] = std::move(args);
    if (jget(cfg, "vision").is_object()) cfg["vision"]["model"] = model;
}

/// the pictures as the merged settings have them: "vision" false (--no-mmproj) takes --vision out of the engine's args;
/// a section that names no model file reads the model's, one without a projector is refused
void settle_vision(json& cfg) {
    const json& v = jget(cfg, "vision");
    if (v.is_object()) {
        if (jstr(v, "mmproj").empty())
            usage_error("the vision section (--vision-*) names no image projector: --mmproj FILE, or --no-mmproj");
        if (jstr(v, "model").empty()) cfg["vision"]["model"] = model_file(cfg);
        return;
    }
    if (!cfg.contains("vision") || !jget(cfg, "args").is_array()) return;
    json args = json::array();
    for (const auto& x : cfg["args"])
        if (x != "--vision") args.push_back(x);
    cfg["args"] = std::move(args);
}

/// Why the image encoder cannot borrow the engine's VRAM for its pictures (the vision section's "lend"), "" when it
/// can: the loan is memory of an engine in this process, on a card the engine works on (Flash-Next lends a card's
/// expert cache, the main GPU's or a tier's; Hy4-flash its main GPU's slots; the qwen35 path its prompt path's
/// staging buffers, or VRAM it leaves free - with batch slots too, beside the requests that decode).  `arch`: the
/// model's ("": not read).
std::string no_lending(const json& cfg, const std::string& arch, std::vector<GpuInfo>& gpus) {
    const json& v = jget(cfg, "vision");
    if (!truthy(jget(v, "gpu"))) return "the encoder runs on the CPU";
    const json& dev = jget(v, "cuda_device");
    if (dev.is_null()) return "";
    if (gpus.empty()) gpus = nvidia_gpus();
    const std::vector<int> on = engine_gpus(cfg, gpus);
    const int card = find_gpu(dev.is_string() ? dev.get<std::string>() : py_dumps(dev), gpus);
    if (card < 0 || on.empty()) return "";   // (nvidia-smi lists nothing: the engine answers when asked)
    if (std::find(on.begin(), on.end(), card) == on.end()) return "the engine does not work on the encoder's card";
    if (const char* why = lamina::family_facts(arch).lends_main_only; *why != '\0' && card != on.front()) return why;
    return "";
}

/// a vision section that asks for a GPU and names none: the card pick_vision_gpu chooses, by its UUID, said in the
/// window (the encoder would otherwise take CUDA's first); one that names its card by nvidia-smi's number: that
/// card's UUID (the encoder finds its card among this process's CUDA devices, whose order is another).  With
/// "lend", a section that names no card gets the engine's main GPU, where every engine lends; for one that names its
/// card `lend_no` is why the engine cannot lend there (no_lending; "": it can), and the encoder then keeps its VRAM
/// on that card.  `tell`: the card picked said (not where check's pictures line names it).
void settle_vision_gpu(json& cfg, std::vector<GpuInfo>& gpus, const std::string& arch, std::string& lend_no,
                       bool tell = true) {
    lend_no.clear();
    // "gpu" naming a card (a name, a UUID's start, a PCI bus id, a number): the encoder on it, by its UUID
    if (const json& g = jget(jget(cfg, "vision"), "gpu"); g.is_string() && !strip(g.get<std::string>()).empty()) {
        if (gpus.empty()) gpus = nvidia_gpus();
        std::string why;
        const int i = find_gpu(g.get<std::string>(), gpus, &why);
        if (i < 0) usage_error("vision.gpu " + g.get<std::string>() + ": " + why);
        for (const GpuInfo& x : gpus)
            if (x.index == i) cfg["vision"]["cuda_device"] = x.uuid;
        cfg["vision"]["gpu"] = true;
    }
    const json& v = jget(cfg, "vision");
    const json& dev = jget(v, "cuda_device");
    const bool named = !dev.is_null() && !(dev.is_string() && strip(dev.get<std::string>()).empty());
    if (!v.is_object() || !truthy(jget(v, "gpu"))) return;
    const char* lends_none = lamina::family_facts(arch).lends_none;
    if (*lends_none != '\0' && truthy(jget(v, "lend"))) lend_no = lends_none;
    const bool lend_asked = truthy(jget(v, "lend")) && *lends_none == '\0';
    if (named) {
        const std::string spec(strip(dev.is_string() ? dev.get<std::string>() : py_dumps(dev)));
        if (const std::optional<int> k = lamina::core::card_number(spec)) {
            if (gpus.empty()) gpus = nvidia_gpus();
            for (const GpuInfo& g : gpus)
                if (g.index == *k && !g.uuid.empty()) cfg["vision"]["cuda_device"] = g.uuid;
        }
        if (lend_asked) lend_no = no_lending(cfg, arch, gpus);
        return;
    }
    if (gpus.empty()) gpus = nvidia_gpus();
    const std::vector<int> engine = engine_gpus(cfg, gpus);
    // "lend": the engine's main GPU, where every engine lends; without it a card beside that one
    const bool lend = lend_asked && !engine.empty();
    const int pick = lend ? engine.front() : pick_vision_gpu(gpus, engine.empty() ? -1 : engine.front());
    for (const GpuInfo& g : gpus)
        if (g.index == pick) {
            cfg["vision"]["cuda_device"] = g.uuid;
            if (tell)
                log_line("the image encoder on GPU " + std::to_string(g.index) + ", " + g.name +
                         (lend ? ", the engine's main one, which lends it VRAM for a picture" : "") +
                         " (--vision-cuda-device names another)");
        }
}

/// a line on the console as say() writes it, past a SayRedirect
void print_line(std::FILE* f, std::string_view text) {
    std::fwrite(text.data(), 1, text.size(), f);
    if (text.empty() || text.back() != '\n') std::fputc('\n', f);
    std::fflush(f);
}

/// what check -m URL read: the URL, the commit, the files and bytes, the time
std::string remote_read(const RemoteModels& r) {
    char secs[32];
    std::snprintf(secs, sizeof secs, "%.1f", r.seconds);
    char mb[32];
    std::snprintf(mb, sizeof mb, "%.1f", (double) r.copies->bytes_read() / 1e6);
    const size_t files = r.copies->files_read();
    return r.listing.url + (r.listing.commit.empty() ? "" : " at commit " + r.listing.commit.substr(0, 12)) +
           ": the headers of " + std::to_string(files) + (files == 1 ? " file, " : " files, ") + mb + " MB, read in " +
           secs + " s";
}

/// where a run config's settings come from
struct RunSources {
    bool from_preset = false;   // -m, or a config's "model" when it has no "args": the preset's config under the rest
    std::string model;          // the model's file (-m's, the file's, a download's copy)
    std::string mmproj;         // the vision section's projector ("": the one beside the model)
    bool no_mmproj = false;     // --no-mmproj
    std::string written;        // the config file that describes the run: what it writes goes beside it
    std::vector<int> allowed_gpus;                       // --gpu: the cards the engine sees
    const json* file = nullptr;                          // the config file's settings
    const json* settings = nullptr;                      // the command line's
    const std::vector<EngineOption>* engine = nullptr;   // the command line's engine options
};

/// what a start, a check or write-config runs
struct RunConfig {
    json cfg = json::object();
    std::string model_arch;                 // the preset's model's general.architecture
    std::vector<std::string> preset_keys;   // its keys, which write-config renews
    std::vector<std::string> notes;         // the preset's lines for the window: the model, the pictures, the log
    json preset_base = json::object();      // the preset's settings, under the file's (the Settings view compares)
    bool options_ok = true;                 // the engine of this model takes the command line's options (else said)
};

/// a run config: the preset's (from_preset), the file's settings over it, the command line's over both; its args in
/// one form; the command line's engine options in place of the preset's or the config's, read as the engine reads them;
/// the vision section settled. ConfigError
/// Whether the run names a PLE table's file (--ple-gguf: the command line's, the config file's or the settings' args)
bool names_ple_table(const RunSources& s) {
    for (const EngineOption& o : *s.engine)
        if (!o.empty() && o[0] == "--ple-gguf") return true;
    for (const json* j : {s.file, s.settings})
        if (j != nullptr)
            for (const std::string& a : config_args(*j))
                if (a == "--ple-gguf") return true;
    return false;
}

RunConfig build_run_config(const RunSources& s, std::vector<GpuInfo>& gpus) {
    RunConfig rc;
    json& cfg = rc.cfg;
    if (s.from_preset) {
        ModelOptions mo;
        mo.model = s.model;
        mo.no_mmproj = s.no_mmproj;
        mo.mmproj = s.mmproj;
        mo.written = s.written;
        mo.allowed_gpus = s.allowed_gpus;
        mo.table_apart = names_ple_table(s);
        ModelConfig mc = config_from_model(mo, gpus);
        cfg = std::move(mc.cfg);
        rc.preset_base = cfg;
        rc.model_arch = mc.model.arch;
        rc.preset_keys = std::move(mc.preset_keys);
        rc.notes = std::move(mc.notes);
    }
    merge_settings(cfg, *s.file);
    merge_settings(cfg, *s.settings);
    // -m with "gpu" numbers (the cards it may use): the preset's cards as config_from_model picked them among those
    if (s.from_preset && !gpu_list(cfg).empty() && gpu_cards(rc.preset_base)) cfg["gpu"] = rc.preset_base["gpu"];
    if (!s.from_preset && !s.model.empty()) use_model(cfg, s.model);
    split_joined_args(cfg);
    lift_reasoning_effort_arg(cfg);
    if (!s.engine->empty()) {
        apply_engine_options(cfg, *s.engine);
        rc.options_ok = engine_options_ok(cfg, *s.engine);
        if (!rc.options_ok) return rc;
    }
    settle_vision(cfg);
    return rc;
}

/// write-config: the run config in the form a config is written in now (its cards, its options past the engine's
/// defaults, an object; an earlier file kept as <path>.bak), and the draft layer or the drafter as a start would find
/// them said; the exit code
int write_config_file(const std::string& path, const json& cfg, const RunConfig& rc) {
    json out;
    std::string arch = rc.model_arch;   // (a config's own args: its model file's)
    try {
        if (arch.empty()) arch = read_model(model_file(cfg), true).arch;
        out = modern_config(cfg, arch == "qwen4exp");
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
    try {
        const std::vector<std::string> kept = write_config(path, out, rc.preset_keys);
        json probe = cfg;   // the draft layer, or the drafter, as a start would find it
        if (const std::string w = resolve_draft_layer(probe, arch); !w.empty()) say(w);
        if (const std::string w = resolve_drafter(probe, arch); !w.empty()) say(w);
        log_line("wrote " + path +
                 (kept.empty() ? "" : " (kept from the earlier file, now " + path + ".bak: " + join(kept, ", ") + ")") +
                 "; start it with  lamina serve --config " + path);
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
    return 0;
}

/// check -m URL where the URL holds several models: this PC, then a row of each model - whether the engine reads its
/// files, whether it would start here once downloaded (its config built as -m builds one, with the file's and the
/// command line's settings) - and why not.  0 when one can start.
int check_table(const RemoteModels& r, const json& file_cfg, const json& given, const CommandLine& cl,
                std::vector<GpuInfo>& gpus) {
    const std::vector<std::string> pc_stops = check_pc(gpus, false);   // (said in the verdict alone)
    const std::vector<const RemoteFound*> models = r.models();
    say(remote_read(r));
    json settings = cl.settings, file = file_cfg;   // the model each row's own
    settings.erase("model");
    file.erase("model");
    const bool from_preset = !jget(file_cfg, "args").is_array();
    struct Row {
        std::string path, kind, arch;   // the file (a split model's first shard), what it is, its architecture
        size_t shards = 0;
        uint64_t bytes = 0;
        std::string reads = "-";        // "yes", "no": the engine, the drafter's path or the image encoder reads it
        std::string here = "-";         // a model's: "can start", "would not start"
        std::vector<std::string> why;   // said with --verbose
    };
    // a file's general.architecture, from its copy
    auto arch_of = [&](const std::string& local) -> std::string {
        try {
            const GgufFile g(local);
            const MetaValue* a = g.get("general.architecture");
            return a != nullptr && a->type == MetaType::STRING && !a->s.empty() ? a->s : "-";
        } catch (const std::exception&) {
            return "-";
        }
    };
    std::vector<Row> rows;
    size_t can = 0, models_n = 0;
    std::set<int64_t> widths;                                                     // the models' that the engine reads
    std::set<std::string> folders;                                                // their folders
    std::vector<std::tuple<std::string, std::string, std::string>> read_models;   // their architectures, copies, paths
    for (const RemoteFound* f : models) {
        Row row;
        row.path = f->model.path;
        row.kind = "model";
        row.shards = f->model.shards.size();
        row.bytes = f->model.bytes;
        ++models_n;
        const std::string local = r.copies->local(f->model.path);
        row.arch = local.empty() ? "-" : arch_of(local);
        auto plain = [&](std::string why) {   // without the copy's path before it, the download's paths in it
            if (!local.empty() && starts_with(why, local + ": ")) why = why.substr(local.size() + 2);
            return shown_remote(r, why);
        };
        if (!f->error.empty() || local.empty()) {
            row.reads = "no";
            row.why.push_back(plain(f->error.empty() ? "not read" : f->error));
            rows.push_back(std::move(row));
            continue;
        }
        std::string why;
        ModelCheck mc;
        {
            // the model's lines: none, its verdict in the row (an error's line, a usage error's before it exits, said)
            const SayRedirect quiet([](std::string_view text, bool err) {
                if (err) print_line(stderr, text);
            });
            try {
                RunSources s;
                s.from_preset = from_preset;
                s.model = local;
                const json& v = jget(given, "vision");
                s.no_mmproj = v.is_boolean() && !v.get<bool>();
                s.mmproj = v.is_object() ? jstr(v, "mmproj") : "";
                s.written = cl.config;
                s.allowed_gpus = gpu_list(given);
                s.file = &file;
                s.settings = &settings;
                s.engine = &cl.engine;
                RunConfig rc = build_run_config(s, gpus);
                if (!rc.options_ok) {
                    why = "the engine of this model does not take an option of the command line";
                } else {
                    std::string lend_no;
                    settle_vision_gpu(rc.cfg, gpus, read_model(local).arch, lend_no, false);
                    mc = check_model(rc.cfg, gpus);
                }
            } catch (const std::exception& e) {   // (ConfigError: a model no preset is for, one the guard refuses)
                mc.refused = e.what();
            }
        }
        const bool reads = mc.refused.empty();
        row.reads = reads ? "yes" : "no";
        if (reads) {   // (its width and folder: which projectors are made for it, and beside it; its LoRAs)
            try {
                widths.insert(read_model(local).n_embd);
            } catch (const std::exception&) {}
            read_models.emplace_back(row.arch, local, f->model.path);
            folders.insert(f->model.path.rfind('/') == std::string::npos
                               ? std::string()
                               : f->model.path.substr(0, f->model.path.rfind('/')));
        }
        for (const std::string& n : f->notes) row.why.push_back(n);
        if (!reads) {
            row.why.push_back(plain(mc.refused));
        } else {
            if (!why.empty()) mc.stops.push_back(why);
            const bool starts = mc.stops.empty() && pc_stops.empty();
            row.here = starts ? "can start" : "would not start";
            can += starts;
            for (const std::string& s : mc.stops) row.why.push_back(plain(s));
        }
        rows.push_back(std::move(row));
    }
    // the other GGUF files beside them in the table: drafters, projectors, adapters, control vectors, Engram tables ...
    // (what each is, how Lamina reads it or why not: --verbose)
    for (const RemoteFound& f : r.found) {
        if (f.kind == "model") continue;
        Row row;
        row.path = f.model.path;
        row.kind = f.kind;
        row.shards = f.model.shards.size();
        row.bytes = f.model.bytes;
        const std::string local = r.copies->local(f.model.path);
        row.arch = local.empty() ? "-" : arch_of(local);
        std::string what = f.what, problem = f.problem, use = f.use;
        if (f.kind == "drafter") {   // (its architecture is the row's own column: "DFly drafter")
            if (const std::string tail = ", architecture " + row.arch; ends_with(what, tail)) {
                what.resize(what.size() - tail.size());
                if (what.find("drafter") == std::string::npos) what += " drafter";
            }
        } else if (f.kind == "projector") {   // the image encoder's verdict, and the models it is made for
            int64_t width = 0;
            problem = local.empty() ? (f.error.empty() ? "not read" : f.error) : projector_check(local, &width);
            if (problem.empty()) {
                const std::string folder = f.model.path.rfind('/') == std::string::npos
                                               ? std::string()
                                               : f.model.path.substr(0, f.model.path.rfind('/'));
                std::string list;   // the models' widths
                for (const int64_t each : widths) list += (list.empty() ? "" : ", ") + std::to_string(each);
                what = widths.empty() ? "made for a model " + std::to_string(width) + " wide"
                       : widths.count(width) == 0
                           ? "made for another model, " + std::to_string(width) + " wide; these are " + list
                       : widths.size() == 1 ? "made for these models"
                                            : "made for the models " + std::to_string(width) + " wide";
                if (widths.count(width) != 0 && folders.count(folder) == 0)
                    what += "; in no model's folder: pictures take one beside the model";
                use.clear();
            }
        } else if (f.kind == "LoRA" && problem.empty() && !local.empty()) {   // against a model here
                                                                              // of its architecture
            for (const auto& [arch, model_local, model_path] : read_models) {
                if (arch != row.arch) continue;
                try {
                    const GgufModel model = GgufModel::open(model_local);
                    problem = core::lora_file_problem(GgufFile(local), &model);
                    what += problem.empty() ? "; made for " + model_path : "";
                    if (!problem.empty()) problem = "for " + model_path + ": " + problem;
                } catch (const std::exception& e) {
                    problem = e.what();
                }
                break;
            }
        }
        const bool judged = f.kind == "drafter" || f.kind == "projector" || f.kind == "LoRA" ||
                            f.kind == "control vector" || f.kind == "engram";
        if (judged) row.reads = problem.empty() ? "yes" : "no";
        row.why.push_back(what + (!problem.empty() ? "; Lamina does not read it: " + problem
                                  : !use.empty()   ? "; Lamina reads it: " + use
                                                   : ""));
        for (const std::string& n : f.notes) row.why.push_back(n);
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.path < b.path; });
    // the table: a file a row, by path
    size_t w_path = 4, w_kind = 4, w_arch = 12;
    for (const Row& row : rows) {
        w_path = std::max(w_path, row.path.size());
        w_kind = std::max(w_kind, row.kind.size());
        w_arch = std::max(w_arch, row.arch.size());
    }
    auto pad = [](std::string s, size_t n) {
        if (s.size() < n) s.append(n - s.size(), ' ');
        return s;
    };
    auto gb = [](uint64_t b) {   // GB, MB under one, KB under one of those
        char buf[32];
        if (b >= 1000000000ull) std::snprintf(buf, sizeof buf, "%.1f GB", (double) b / 1e9);
        else if (b >= 1000000ull) std::snprintf(buf, sizeof buf, "%.1f MB", (double) b / 1e6);
        else std::snprintf(buf, sizeof buf, "%.1f KB", (double) b / 1e3);
        return std::string(buf);
    };
    size_t w_here = 7;   // "this PC"
    for (const Row& row : rows) w_here = std::max(w_here, row.here.size());
    say("");   // (an empty line before the table and after it)
    say("  " + pad("file", w_path) + "  " + pad("kind", w_kind) + "  Lamina  " + pad("this PC", w_here) + "  " +
        pad("architecture", w_arch) + "  shards  size");
    bool why_models = false, what_files = false;   // what --verbose would add
    for (const Row& row : rows) {
        const std::string shards = std::to_string(row.shards);
        say("  " + pad(row.path, w_path) + "  " + pad(row.kind, w_kind) + "  " + pad(row.reads, 6) + "  " +
            pad(row.here, w_here) + "  " + pad(row.arch, w_arch) + "  " +
            std::string(shards.size() < 6 ? 6 - shards.size() : 0, ' ') + shards + "  " + gb(row.bytes));
        if (cl.verbose)
            for (const std::string& y : row.why) say("      " + y);
        else if (!row.why.empty()) (row.kind == "model" ? why_models : what_files) = true;
    }
    say("");
    const std::string more = why_models && what_files
                                 ? " --verbose says why the rest cannot, and what the other files are."
                             : !why_models && what_files && models_n == 0 ? " --verbose says what each is."
                             : why_models                                 ? " --verbose says why the rest cannot."
                             : what_files                                 ? " --verbose says what the other files are."
                                                                          : "";
    if (models_n == 0) {   // the files a model is run with: 0 where Lamina reads one
        const bool any = std::any_of(rows.begin(), rows.end(), [](const Row& row) { return row.reads == "yes"; });
        say(std::string("No model here; Lamina reads ") +
            (any ? "the files marked yes beside one." : "none of these files.") + more);
        return any ? 0 : 1;
    }
    if (!pc_stops.empty()) {
        say("This PC would start none of them:");
        for (const std::string& s : pc_stops) say("  - " + s);
    } else {
        say(std::to_string(can) + " of the " + std::to_string(models_n) + " models can start once downloaded." + more +
            " lamina check -m <a model's URL> says more of one.");
    }
    return can > 0 ? 0 : 1;
}

// ============================================================================================ a run's steps
/// lamina's end after what ended it was said: run() returns its code
struct Exit {
    int code;
};

/// the answers before a command line is read: the commands (none given too), a command's options, the version;
/// else the command named, for the usage line before an error of its command line
std::optional<int> answer_early(int argc, char** argv) {
    const std::string first = argc > 1 ? argv[1] : "help";
    if (first == "help" || first == "-h" || first == "--help") {
        const std::string of = argc > 2 ? argv[2] : "";
        if (of.empty()) {
            std::fputs(commands_help().c_str(), stdout);
            return 0;
        }
        if (of != "serve" && of != "check" && of != "bench" && of != "write-config")
            usage_error("help " + of + ": '" + of + "' is no command with options");
        std::fputs(command_help(of).c_str(), stdout);
        return 0;
    }
    if (first == "version" || first == "-v" || first == "--version") {
        std::fputs(LAMINA_VERSION "\n", stdout);
        return 0;
    }
    for (const Command& c : kCommands)
        if (c.name == first) g_command = first;
    return std::nullopt;
}

/// bench's options from the command line, and the command its report names
bench::Options bench_options(const CommandLine& cl) {
    bench::Options o;
    o.runs = cl.bench_runs;
    o.clients = cl.bench_clients;
    o.long_prompt = cl.bench_long;
    o.think = cl.bench_think;
    o.out = cl.bench_out;
    o.compare = cl.bench_compare.empty() ? "" : cl.bench_compare[0];
    o.command = !cl.bench_url.empty() ? "lamina bench --url " + cl.bench_url : "lamina bench";
    if (cl.bench_clients > 0) o.command += " --clients " + std::to_string(cl.bench_clients);
    if (cl.bench_long) o.command += " --long";
    if (cl.bench_think) o.command += " --think";
    if (cl.bench_runs != 3) o.command += " --runs " + std::to_string(cl.bench_runs);
    return o;
}

/// the engine options the server sets itself: a usage error
void refuse_server_options(const std::vector<EngineOption>& engine) {
    for (const EngineOption& eo : engine) {
        if (eo[0] == "--replicas" || starts_with(eo[0], "--replica-") || eo[0] == "--no-replica-cpus")
            usage_error(eo[0] + ": " + kOneEngine +
                        "; for engines on other cards start a server for each, with its own "
                        "--gpu and --port");
        if (eo[0] == "--native") usage_error("--native: the model is -m MODEL.gguf, or the config's");
        if (eo[0] == "--serve") usage_error("--serve: the server runs the engine in serve mode itself");
        if (eo[0] == "--vision")
            usage_error("--vision: pictures come with a projector (--mmproj; with -m one beside the model, in a config "
                        "its \"vision\" section)");
    }
}

/// bench --url: a server that runs, measured from here (nothing is loaded here: the client alone)
int bench_attached(const CommandLine& cl, const bench::Options& o) {
    if (!cl.config.empty() || cl.settings.contains("model") || !cl.engine.empty())
        usage_error("--url measures a server that runs: no -m, --config or engine options with it");
    std::string url(rstrip_chars(cl.bench_url, "/"));
    const json given = cl.settings.contains("api_key") ? cl.settings["api_key"] : json(nullptr);
    const char* env_key = std::getenv("LAMINA_API_KEY");
    const std::vector<std::string> keys = key_list(truthy(given) ? given : json(env_key != nullptr ? env_key : ""));
    return bench::run({url, keys.empty() ? "" : keys[0]}, json(nullptr), o, "", 0, [] { return g_stops.load() > 0; });
}

/// the config file's settings (none: an empty object), its path made absolute first (before the change to its cwd),
/// its folder where its relative paths start (set_config_origin); the keys lamina does not read, said. Exit: a file it
/// cannot read, one that asks for replicas
json read_file_config(CommandLine& cl) {
    if (!cl.config.empty()) cl.config = u8_str(std::filesystem::absolute(u8_path(cl.config)));
    std::error_code ec;
    set_config_origin(cl.config.empty() ? std::filesystem::current_path(ec) : u8_path(cl.config).parent_path());
    json file_cfg = json::object();
    try {
        if (!cl.config.empty()) file_cfg = read_config(cl.config);
    } catch (const ConfigError& e) {
        log_err(e.what());
        throw Exit{1};
    }
    if (file_cfg.contains("replicas")) {   // refused, not run as one engine on every card of its "gpu"
        log_err(std::string("config \"replicas\": ") + kOneEngine +
                "; remove the key, and for engines on other "
                "cards start a server for each, with its own \"gpu\" and \"port\"");
        throw Exit{1};
    }
    for (const std::string& k : unknown_keys(file_cfg))
        log_line("the config's \"" + k + "\" is no key lamina reads (lamina serve --help lists them): ignored");
    return file_cfg;
}

/// -m URL, check's alone: the model's files' headers read into copies laid out as a download keeps them (the Hub's
/// listing at one commit, or the file the URL names). A table where the URL holds no model or several, or files beside
/// the one model that its report does not take up (a LoRA adapter, a control vector, an Engram table ...): its exit
/// code. One model: its lines from here with the download's paths (`lines`), the settings' "model" its copy's
std::optional<int> read_url_models(const std::string& url, CommandLine& cl, json& file_cfg, json& given,
                                   std::vector<GpuInfo>& gpus, std::unique_ptr<RemoteModels>& remote,
                                   std::optional<SayRedirect>& lines) {
    if (!cl.check)
        usage_error("-m " + url +
                    ": a model at a URL is checked (lamina check -m URL), not run here: download its "
                    "files, then name the first one's path");
    gpus = nvidia_gpus();
    log_err("reading the GGUF files' headers at " + url);
    try {
        remote = std::make_unique<RemoteModels>(read_remote_models(url));
    } catch (const std::exception& e) {
        return check_report(nullptr, gpus, e.what()) ? 0 : 1;
    }
    const std::vector<const RemoteFound*> found = remote->models();
    const bool others = std::any_of(remote->found.begin(), remote->found.end(), [](const RemoteFound& f) {
        return f.kind != "model" && f.kind != "projector" && f.kind != "drafter";
    });
    if (found.size() != 1 || others) return check_table(*remote, file_cfg, given, cl, gpus);
    const RemoteFound& one = *found.front();
    const std::string local = remote->copies->local(one.model.path);
    if (!one.error.empty() || local.empty())
        return check_report(nullptr, gpus, one.error.empty() ? one.model.path + ": not read" : one.error) ? 0 : 1;
    const RemoteModels& r = *remote;
    lines.emplace([&r](std::string_view text, bool err) { print_line(err ? stderr : stdout, shown_remote(r, text)); });
    say(remote_read(r) + "; below, <download> is the folder a download of it keeps its files in");
    for (json* j : {&given, &cl.settings, &file_cfg})
        if (j->contains("model")) (*j)["model"] = local;
    return std::nullopt;
}

/// a run's checks before the minutes of loading, and the server's options from them: where the config's relative
/// paths start (its log's made absolute), the ready file, the drain's time, the queue, where it listens, its API key.
/// A usage error for a value out of its range; Exit (said) for a key that cannot be one
struct ServerOptions {
    std::string cfg_cwd;
    std::filesystem::path cfg_dir;
    bool cfg_chdir = false;   // the engine runs in cfg_dir: a config file's run, or a "cwd"
    std::string ready_path;
    std::optional<double> shutdown_timeout;
    json max_queue, queue_timeout;
    std::string host;
    int port = kDefaultPort;
    json api_key;
    bool loopback = true;
};

ServerOptions server_options(json& cfg, const CommandLine& cl) {
    ServerOptions so;
    // the config's relative paths start from its folder, or from its cwd (a relative one from its folder), some read
    // before the change to it
    so.cfg_cwd = jstr(cfg, "cwd");
    so.cfg_dir = config_base(cfg);
    so.cfg_chdir = !so.cfg_cwd.empty() || !cl.config.empty();
    if (const std::string log = jstr(cfg, "log"); !log.empty() && !u8_path(log).is_absolute())
        cfg["log"] = u8_str(so.cfg_dir / u8_path(log));   // the engine's stderr goes to it
                                                          // before the change, the rest after
    if (const std::string rf = jstr(cfg, "ready_file"); !rf.empty()) {
        const std::filesystem::path p = u8_path(rf);
        std::error_code ec;
        if (!p.is_absolute()) usage_error("ready_file (--ready-file) must be an absolute path");
        if (!std::filesystem::is_directory(p.parent_path(), ec))
            usage_error("ready_file (--ready-file): its folder must exist");
        if (std::filesystem::exists(std::filesystem::symlink_status(p, ec)))
            usage_error("ready_file (--ready-file) already exists; verify and remove a stale file before reuse");
        so.ready_path = rf;
    }
    if (const json& st = jget(cfg, "shutdown_timeout"); !st.is_null()) {
        if (st.is_boolean() || !st.is_number() || !(st.get<double>() >= 0 && st.get<double>() <= kShutdownTimeoutMaxS))
            usage_error("shutdown_timeout (--shutdown-timeout) must be in 0.." + std::to_string(kShutdownTimeoutMaxS) +
                        " seconds");
        so.shutdown_timeout = st.get<double>();
    }
    so.max_queue = jget(cfg, "max_queue");
    const json& max_queue = so.max_queue;
    if (!max_queue.is_null() &&
        (!max_queue.is_number_integer() || max_queue.get<int64_t>() < 0 || max_queue.get<int64_t>() > kMaxQueueMax))
        usage_error("max_queue (--max-queue) must be a whole number in 0.." + std::to_string(kMaxQueueMax));
    so.queue_timeout = jget(cfg, "queue_timeout");
    const json& queue_timeout = so.queue_timeout;
    if (!queue_timeout.is_null() &&
        (queue_timeout.is_boolean() || !queue_timeout.is_number() || !std::isfinite(queue_timeout.get<double>()) ||
         queue_timeout.get<double>() < kQueueTimeoutMinS || queue_timeout.get<double>() > kQueueTimeoutMaxS))
        usage_error("queue_timeout (--queue-timeout) must be finite seconds in " + py_repr(kQueueTimeoutMinS) + ".." +
                    std::to_string(kQueueTimeoutMaxS));
    if (!queue_timeout.is_null() && max_queue.is_null())
        usage_error("queue_timeout (--queue-timeout) needs max_queue (--max-queue) to bound pending calls");
    try {
        parallel_of(cfg);   // the command line's or the config's
    } catch (const ConfigError& e) {
        usage_error(e.what());
    }
    if (cl.settings.contains("parallel")) {   // the command line's, over a config's own --batch or --slots
        const json& args = jget(cfg, "args");
        if (args.is_array() &&
            std::any_of(args.begin(), args.end(), [](const json& x) { return x == "--batch" || x == "--slots"; }))
            usage_error("--parallel conflicts with an explicit --batch/--slots in the saved engine args");
    }
    // the Settings view's keys by the rules a change there is checked by (the sampling block's are its reader's,
    // sampling_defaults_from_config; an engine option the engine's)
    for (const runconfig::Editable& e : runconfig::kEditable) {
        if (e.kind == "sampling" || e.kind == "arg") continue;
        const auto p = std::find_if(kParams.begin(), kParams.end(), [&](const Param& x) { return x.key == e.key; });
        const std::string key(e.key);
        try {
            runconfig::checked(e, jget(cfg, key), p != kParams.end() ? key + " (" + std::string(p->flag) + ")" : key);
        } catch (const RequestError& x) {
            usage_error(x.what());
        }
    }
    so.host = jstr(cfg, "host").empty() ? kDefaultHost : jstr(cfg, "host");
    if (cfg.contains("port")) {
        if (!cfg["port"].is_number_integer() || cfg["port"].get<int64_t>() < 0 || cfg["port"].get<int64_t>() > 65535)
            usage_error("port (--port) must be a whole number in 0..65535");
        so.port = (int) cfg["port"].get<int64_t>();
    }
    // the API key: the command line's, else $LAMINA_API_KEY, else the config's
    json key_value = cfg.contains("api_key") ? cfg["api_key"] : json("");
    bool key_given = cl.settings.contains("api_key");
    if (!key_given)
        if (const char* k = std::getenv("LAMINA_API_KEY")) {
            key_value = k;
            key_given = true;
        }
    if (key_given && key_value.is_string() && strip(key_value.get<std::string>()).empty()) {
        log_err("an API key was given but it is empty: set a key, or leave it out");
        throw Exit{2};
    }
    try {
        so.api_key = api_key_of(key_value);
    } catch (const std::invalid_argument& e) {
        log_err(std::string(e.what()) + ": set a key, or leave it out");
        throw Exit{2};
    }
    so.loopback = loopback_host(so.host);
    if (!so.loopback && !truthy(so.api_key)) {
        log_err("a non-loopback bind requires an inference API key");
        throw Exit{2};
    }
    if (so.port != 0) {   // before the minutes of loading: is the port free?
        if (const int code = probe_listen(so.host, so.port)) usage_error(listen_problem(so.host, so.port, code));
    }
    return so;
}

/// what a start made: the engine and the image encoder (started, or lazy: on the first request), what the config
/// asked of them that the service takes up
struct Started {
    std::shared_ptr<Engine> engine;
    std::shared_ptr<Vision> vision;
    json sampling_defaults = json::object();
    std::optional<std::vector<std::string>> effort_end;
    bool lazy = false;
    // the Monitor's cards (#112), read before the engine loads: engine_gpus runs nvidia-smi when the args name a card,
    // and on Linux a child forked once the expert arena is pinned would copy it where madvise refuses MADV_DONTFORK
    // (platform::keep_from_children)
    std::optional<std::vector<int>> monitor_gpus;
    uint64_t bench_log_from = 0;   // bench: the report's excerpt, this run's part of the engine's log
};

/// the engine (the mock's scripts, or lamina-engine's in this process) and the image encoder; ConfigError and others
/// thrown, said by the caller
Started start_engine(json& cfg, const json& file_cfg, const ServerOptions& so, const Tokenizer& tok,
                     std::vector<GpuInfo>& gpus, const std::string& lend_no, bool mock, bool bench) {
    Started st;
    if (mock) {
        std::vector<std::string> scripts;
        for (const auto& x : jget(cfg, "scripts"))
            scripts.push_back(x.is_string() ? x.get<std::string>() : py_dumps(x));
        if (scripts.empty()) scripts.push_back("Thinking about it.</think>\n\nHello from the mock engine.");
        const json& delay = jget(cfg, "script_delay");
        st.engine = std::make_shared<MockEngine>(tok, scripts, MockEngine::kDefaultContext,
                                                 delay.is_number() ? delay.get<double>() : 0.0,
                                                 jget(cfg, "script_cycle") == true);
        return st;
    }
    const std::string log = jstr(cfg, "log");
    if (bench && !log.empty()) {   // the report's excerpt: this run's part of the log
        std::error_code ec;
        const auto size = std::filesystem::file_size(u8_path(log), ec);
        st.bench_log_from = ec ? 0 : (uint64_t) size;
    }
    const bool offline = jget(cfg, "offline") == true;
    apply_engine_env(cfg, offline);   // the engine runs in this process: its environment is this one
    show_vision_gpu(cfg, gpus);       // and the image encoder's
    if (!log.empty()) {   // the engine's messages go to its log; the server's stay here, with the engine's notices
        redirect_stderr(log);
        lamina::platform::set_notice_sink([](const std::string& text) { log_line(text); });
    }
    st.monitor_gpus = engine_gpus(cfg);   // in the config's "env", before the
                                          // engine and the image encoder start
    st.sampling_defaults = sampling_defaults_from_config(cfg);
    if (!st.sampling_defaults.empty()) log_line("sampling defaults from the config: " + items(st.sampling_defaults));
    std::vector<std::string> args = engine_args(cfg);
    if (const std::vector<std::string> old = deprecated_options(file_cfg, args); !old.empty()) {
        log_line("deprecated options, still taken (lamina write-config FILE writes a config with what "
                 "takes their place; a --gpu card is an item of its \"gpu\"):");
        for (const std::string& o : old) say("         " + o);
    }
    st.lazy = jget(cfg, "lazy_load") == true;
    const bool lazy = st.lazy;
    bool vision_lends = false;   // its section's "lend", where the engine can lend
    if (truthy(jget(cfg, "vision"))) {
        if (!vision_built()) throw ConfigError(std::string("\"vision\": ") + vision_not_built());
        say(lazy ? "vision encoder unloaded; it starts with the model ..." : "loading the vision encoder ...");
        // in this process, before the engine: what it takes of a GPU is taken when the engine sizes its caches
        json vcfg = cfg["vision"];   // a relative path from where the config's start, as for the engine
        for (const char* key : {"mmproj", "ffmpeg", "ffprobe", "temp_dir", "cache_dir"})
            if (const std::string f = jstr(vcfg, key); !f.empty()) vcfg[key] = config_path(cfg, f);
        // "lend": where the engine can lend VRAM on the encoder's card; else the encoder keeps its own (the
        // CPU's borrows none: said where its card was settled)
        // the server's own "media_path" and "media_allow_private_urls": the encoder reads the files and fetches the
        // URLs requests name. Listening beyond this computer, it reads none of its files without a "media_path".
        if (const std::string mp = jstr(cfg, "media_path"); !mp.empty()) {
            vcfg["media_path"] = media_path_any(mp) ? mp : config_path(cfg, mp);
        } else if (!so.loopback) {
            vcfg["media_local_files"] = false;
            log_line(
                "listening beyond this computer (" + so.host +
                "): a request's local files (paths, file:// URLs) are refused as pictures and videos; "
                "--media-path DIR (the config's \"media_path\") lets requests name the files in a folder (/: any)");
        }
        vcfg["media_allow_private_urls"] = truthy(jget(cfg, "media_allow_private_urls"));
        if (truthy(jget(vcfg, "lend")) && !truthy(jget(vcfg, "gpu"))) vcfg["lend"] = false;
        if (truthy(jget(vcfg, "lend")) && !lend_no.empty()) {
            log_line("the vision section's \"lend\" is left out (" + lend_no +
                     "): the image encoder keeps "
                     "its VRAM");
            vcfg["lend"] = false;
        }
        vision_lends = truthy(jget(vcfg, "lend"));
        st.vision = std::make_shared<Vision>(vcfg, lazy);
    }
    say(lazy ? "model unloaded; the first request loads it ..."
             : "loading the model (the first start takes a minute or two) ...");
    const double silence = engine_silence_s(cfg);   // #481: checked by server_options
    st.effort_end = effort_end_args(cfg, tok);      // #458
    if (st.effort_end) args.insert(args.end(), st.effort_end->begin(), st.effort_end->end());
    if (so.cfg_chdir) {
        std::error_code ec;
        std::filesystem::current_path(so.cfg_dir, ec);   // the engine's relative paths start where the config's do
        if (ec)
            throw ConfigError(so.cfg_cwd.empty() ? "its folder " + u8_str(so.cfg_dir) + " cannot be entered"
                                                 : "\"cwd\": " + u8_str(so.cfg_dir) + " is not a directory");
    }
    auto le = std::make_shared<LaminaEngine>(args, log, lazy);
    le->silence_s = silence;
    st.engine = le;
    if (st.vision != nullptr && vision_lends) {   // the encoder's loans for its pictures, and the first one now
        std::shared_ptr<Engine> engine = st.engine;
        st.vision->set_lender(
            [engine](int device, uint64_t bytes, std::string& why) { return engine->lend(device, bytes, why); },
            [engine] { engine->unlend(); });
        if (!lazy) st.vision->warm_up();
    }
    return st;
}

/// the service's settings from the config, past its constructor's: ConfigError or std::invalid_argument for a value
/// it refuses
void configure_service(Service& svc, const json& cfg, const ServerOptions& so, const Tokenizer& tok, bool mock,
                       const Started& st) {
    svc.opt.offline = jget(cfg, "offline") == true;
    if (!so.max_queue.is_null()) svc.opt.max_queue = so.max_queue.get<int64_t>();
    if (!so.queue_timeout.is_null()) svc.opt.queue_timeout_s = so.queue_timeout.get<double>();
    if (!mock) {   // the model card's sampling when nothing else is said
        svc.opt.model_arch =
            jstr(cfg, "arch").empty() ? family_key(tok.architecture, tok.embedding_length) : jstr(cfg, "arch");
        json requested = jget(cfg, "parallel");
        if (requested.is_null())   // the engine's --batch (or --slots, its other name)
            if (const auto n = EngineArgs(config_args(cfg)).value_of({"--batch", "--slots"})) {
                try {
                    requested = std::stoi(*n);
                } catch (const std::exception&) {}
            }
        svc.opt.requested_slots =
            requested.is_number_integer() && requested.get<int64_t>() > 0 ? requested.get<int64_t>() : 1;
    }
    svc.opt.answer_room = jget(cfg, "answer_room") != false;
    svc.opt.reasoning_close_retry = jget(cfg, "reasoning_close_retry") == true;   // #1053: opt-in
    svc.opt.literal_markers = jget(cfg, "literal_markers") != false;
    if (const json& n = jget(cfg, "short_opening_tokens"); !n.is_null()) {
        if (!n.is_number_integer() || n.get<int64_t>() < 0)
            throw ConfigError("\"short_opening_tokens\" must be a whole number, 0 or more, not " + py_repr_value(n));
        svc.opt.short_opening_tokens = n.get<int64_t>();
    }
    if (truthy(jget(cfg, "images"))) {   // image generation (docs/USING.md, Image generation)
        json icfg = cfg["images"];
        for (const char* k : {"exe", "diffusion_model", "vae", "llm", "out_dir"})
            if (jget(icfg, k).is_string()) icfg[k] = config_path(cfg, icfg[k].get<std::string>());
        svc.images = std::make_shared<images::ImageGen>(icfg, jstr(cfg, "log"));
        const std::vector<std::string> gone = svc.images->missing();
        if (!gone.empty())
            log_line("image generation: missing " + join(gone, ", ") +
                     " - requests fail until the images section names files that are there");
        log_line("image generation: " + py_str(svc.images->model) + " " + jstr(icfg, "quant") + " on " +
                 (jstr(icfg, "backend").empty() ? "?" : jstr(icfg, "backend")) +
                 " (POST /v1/images/generations; GPU policy " + svc.images->policy + ")");
    }
    const json& ps = jget(cfg, "prevent_sleep");
    if (!ps.is_null() && !ps.is_boolean())
        throw ConfigError("\"prevent_sleep\" must be true or false, not " + py_repr_value(ps));
    svc.keep_awake = KeepAwake::create(ps == true);   // #1727: opt-in, Windows only
    if (!jget(cfg, "reasoning_effort").is_null()) {   // #1641: the thinking level of requests that name none
        svc.opt.config_effort =
            jstr(clean_shared_defaults({{"reasoning_effort", cfg["reasoning_effort"]}}), "reasoning_effort");
        if (!svc.opt.config_effort.empty())
            log_line("thinking level: " + svc.opt.config_effort +
                     " (reasoning_effort in the config; a request, or the Chat "
                     "settings shared with other apps, can set its own)");
    }
    svc.opt.codex_thread_titles = jget(cfg, "codex_thread_titles") == true;         // #923: opt-in
    svc.opt.codex_compaction_cache = jget(cfg, "codex_compaction_cache") == true;   // #924: opt-in
    svc.set_aliases(jget(cfg, "aliases"));                                          // #297: other names
                                                                                    // the model answers to
    if (!svc.aliases_now().empty()) log_line("model aliases: " + join(svc.aliases_now(), ", "));
    svc.set_lora_models(jget(cfg, "lora_models"));   // names that pick LoRA adapters
    if (const json lm = svc.lora_models_now(); !lm.empty()) {
        std::vector<std::string> names;
        for (auto it = lm.begin(); it != lm.end(); ++it) names.push_back(it.key());
        log_line("LoRA model names: " + join(names, ", "));
    }
    svc.opt.api_key = so.api_key;
    if (!truthy(svc.opt.api_key) && cfg.contains("api_key"))   // #569: written, but empty: a warning, not a stop
        say_err(
            "[lamina] the api_key in the config is empty: this server has no API key (anyone who can reach it can use "
            "it); set one, or leave api_key out");
    svc.opt.cors_origins = origins_of(jget(cfg, "cors_origins"), "cors_origins", true);
    svc.opt.trusted_origins = origins_of(jget(cfg, "trusted_origins"), "trusted_origins", false);
    const char* env_hosts = std::getenv("LAMINA_ALLOWED_HOSTS");
    svc.opt.allowed_hosts = allowed_hosts_of(jget(cfg, "allowed_hosts"), env_hosts != nullptr ? env_hosts : "");
    if (!svc.opt.allowed_hosts.empty())
        say(std::find(svc.opt.allowed_hosts.begin(), svc.opt.allowed_hosts.end(), "*") != svc.opt.allowed_hosts.end()
                ? "[lamina] Host check off: any name reaches this server (allowed_hosts \"*\")"
                : "[lamina] also answers to the host names " + join(svc.opt.allowed_hosts, ", ") + " (allowed_hosts)");
    svc.api_monitor = jget(cfg, "api_monitor") == true;
    if (svc.api_monitor)
        log_line(std::string("API request monitor on (/api-monitor): the last ") + std::to_string(kApiMonitorKeep) +
                 " requests' prompts and answers are kept in memory" +
                 (truthy(svc.opt.api_key) ? "" : "; anyone who can reach this server can read them (no API key)"));
    if (!svc.opt.cors_origins.empty())
        log_line("CORS on /v1/* for " + join(svc.opt.cors_origins, ", ") +
                 (truthy(svc.opt.api_key) || std::find(svc.opt.cors_origins.begin(), svc.opt.cors_origins.end(), "*") ==
                                                 svc.opt.cors_origins.end()
                      ? ""
                      : " - WARNING: any web page may use the model (no API key)"));
    svc.idle_unload_s = jget(cfg, "idle_unload_s").is_number() ? cfg["idle_unload_s"].get<double>() : 0.0;
    svc.opt.min_free_vram_mib =
        jget(cfg, "min_free_vram_mib").is_number() ? cfg["min_free_vram_mib"].get<int64_t>() : 0;
    svc.opt.before_load = truthy(jget(cfg, "before_load")) ? cfg["before_load"] : json(nullptr);
    const json& blt = jget(cfg, "before_load_timeout_s");
    if (truthy(blt)) {
        if (blt.is_number()) svc.opt.before_load_timeout_s = blt.get<double>();
        else
            log_line("\"before_load_timeout_s\" in the config is not a number; using " +
                     py_g(svc.opt.before_load_timeout_s) + " s");
    }
    svc.opt.before_load_ignore_failure = jget(cfg, "before_load_ignore_failure") == true;
    svc.opt.before_load_strict = jget(cfg, "before_load_strict") == true;
    svc.anthropic_think_unasked = jget(cfg, "anthropic_thinking") != "on_request";   // #278: "model" by default
    const json recovery = cfg.contains("tool_call_recovery") ? cfg["tool_call_recovery"] : json(false);
    if (!recovery.is_boolean())
        throw ConfigError("\"tool_call_recovery\" must be true or false, not " + py_repr_value(recovery));
    svc.opt.tool_call_recovery = recovery.get<bool>();
    const json etu = cfg.contains("env_to_user") ? cfg["env_to_user"] : json(false);
    if (!etu.is_boolean()) throw ConfigError("\"env_to_user\" must be true or false, not " + py_repr_value(etu));
    svc.opt.env_to_user = etu.get<bool>();
    const json rs = cfg.contains("repeat_stop_tokens") ? cfg["repeat_stop_tokens"] : json(256);   // #606: 0 turns it
                                                                                                  // off
    if (!rs.is_number_integer() || rs.get<int64_t>() < 0)
        throw ConfigError("\"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not " + py_repr_value(rs));
    svc.opt.repeat_stop_tokens = rs.get<int64_t>();
    svc.opt.effort_end = st.effort_end.has_value();
    if (!jget(cfg, "reasoning_budget_tokens").is_null()) {   // #123: a default thinking budget for every request
        svc.set_reasoning_budget_tokens(cfg["reasoning_budget_tokens"]);
        const auto budget = svc.reasoning_budget(json::object());
        if (budget && *budget)
            log_line("thinking budget: " + std::to_string(*budget) +
                     " tokens (reasoning_budget_tokens; a request can set its own)");
    }
    json loop = cfg.contains("reasoning_loop_recovery") ? cfg["reasoning_loop_recovery"] : json(false);   // #728
    if (loop == true) loop = "recover";
    if (loop != false && loop != "stop" && loop != "recover")
        throw ConfigError("\"reasoning_loop_recovery\" must be false, \"stop\" or \"recover\", not " +
                          py_repr_value(loop));
    svc.opt.reasoning_loop_recovery = loop.is_string() ? loop.get<std::string>() : "";
    // the Monitor reads every card the engine uses (#112), the first its own (#51)
    svc.opt.gpu_indices = st.monitor_gpus ? *st.monitor_gpus : engine_gpus(cfg);
    svc.opt.gpu_index = svc.opt.gpu_indices.empty() ? 0 : svc.opt.gpu_indices[0];
}

/// #564: the Settings view's settings - this session's (the merged config), the preset's under the file's, the keys
/// the command line set - and the Chat settings shared with other apps, from last time
void settings_view(Service& svc, const json& cfg, const json& preset_base, const CommandLine& cl) {
    svc.live_config = cfg;
    svc.started_config = cfg;
    svc.preset_config = preset_base;
    for (const auto& e : runconfig::kEditable) {
        bool on_line = false;
        if (e.kind == "arg") {
            for (const EngineOption& eo : cl.engine) on_line = on_line || eo[0] == e.rule;
        } else {
            const json* at = &cl.settings;
            for (const std::string& part : split(std::string(e.key), "."))
                at = at != nullptr && at->is_object() && at->contains(part) ? &(*at)[part] : nullptr;
            on_line = at != nullptr;
        }
        if (on_line) svc.command_line_keys.insert(std::string(e.key));
    }
    if (cl.config.empty()) return;
    svc.opt.config_path = cl.config;   // #564: the web page's Settings view saves into it
    std::filesystem::path sp = u8_path(cl.config);
    sp.replace_extension("");
    svc.opt.shared_path = u8_str(sp) + ".shared-settings.json";
    try {
        std::string text;
        json saved;
        if (lamina::platform::read_whole_file(u8_path(svc.opt.shared_path), text) && py_loads(text, saved)) {
            const json shared = svc.set_shared(saved, false);
            if (!shared.empty()) log_line("other apps use the Chat settings: " + items(shared));
        }
    } catch (const std::exception&) {
        svc.set_shared(json::object(), false);
    }
}

/// the HTTP side: the server bound and serving, its ready lines (and ready file), the requests until a stop (bench:
/// its suite against it), then the drain and the stop in order; the exit code
int serve(Service& svc, const json& cfg, const ServerOptions& so, const CommandLine& cl, const Started& st,
          const std::shared_ptr<McpHub>& hub, const json& bench_cfg, const bench::Options& bench_opts) {
    const std::string& host = so.host;
    svc.opt.host_names = host_names_for(host, svc.opt.allowed_hosts, svc.opt.trusted_origins);
    svc.telemetry = std::make_shared<Telemetry>(
        [&svc] {
            return json{{"tok_s", svc.tok_s()},
                        {"tok_s_mean", svc.tok_s_mean()},
                        {"prefill_tok_s_mean", svc.prefill_tok_s_mean()}};
        },
        svc.opt.gpu_index, svc.opt.gpu_indices);
    HttpServer http(svc);
    http.latencies = std::make_shared<prometheus::Latencies>();
    auto lat = http.latencies;
    svc.observe_latencies = [lat](std::optional<double> ttft, int64_t n, double decode_s, double total_s) {
        lat->observe(ttft, n, decode_s, total_s);
    };
    std::shared_ptr<Vision> vision = st.vision;
    // what has started, stopped in this order: at the end, and where the start fails after the model's load
    auto stop_all = [&] {
        http.stop();
        if (svc.telemetry != nullptr) svc.telemetry->close();
        try {
            st.engine->close();
        } catch (const EngineStuck& e) {
            log_err(e.what());
            std::_Exit(1);
        }
        vision.reset();   // its directory goes with it (#914)
        if (hub != nullptr) hub->close();
    };
    try {
        http.bind(host, so.port);
    } catch (const std::exception& e) {   // the port was free at the start's probe: taken during the load
        say_usage_error(e.what());
        stop_all();
        return 2;
    }
    http.start();
    svc.start_idle_unload();
    const int bound = http.port();
    const std::string here = host == "0.0.0.0" || host.empty() || host == "::" ? "127.0.0.1" : host;
    say("ready: http://" + here + ":" + std::to_string(bound) +
        "/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
        "context " +
        std::to_string(st.engine->max_context()) + " tokens" + (st.vision != nullptr ? ", images on" : "") +
        (truthy(svc.opt.api_key) ? ", API key required" : "") + ")");
    if (!cl.bench)
        say("       open http://" + here + ":" + std::to_string(bound) +
            "/ in a browser to chat; close this window to stop the model");
    if (!so.loopback) {   // issue #26: reachable from other devices - at which address, and what can still block it
        const std::vector<std::string> ips = lan_addresses();
        for (const auto& ip : ips)
            say("       from other devices: http://" + ip + ":" + std::to_string(bound) + "/   (API: http://" + ip +
                ":" + std::to_string(bound) + "/v1)");
        if (ips.empty()) say("       from other devices: http://<this PC's IP address>:" + std::to_string(bound) + "/");
#ifdef _WIN32
        say("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for lamina, or run in an "
            "admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Lamina " +
            std::to_string(bound) +
            "\" -Direction "
            "Inbound -Protocol TCP -LocalPort " +
            std::to_string(bound) +
            " -Action Allow -Profile Private\n       (and set "
            "this network to Private in Windows' network settings)");
#endif
    }
    if (jget(cfg, "open_browser") == true) {   // --open-browser (--open), or the config's
        const std::string url = "http://" + std::string(host == "0.0.0.0" || host.empty() ? "127.0.0.1" : host) + ":" +
                                std::to_string(bound) + "/";
        std::thread([url] { open_browser(url); }).detach();
    }
    if (!so.ready_path.empty()) {
        const std::string rh = here.find(':') != std::string::npos && !starts_with(here, "[") ? "[" + here + "]" : here;
        json record = {{"api_state", "ready"},  {"api_url", "http://" + rh + ":" + std::to_string(bound)},
                       {"bound_host", host},    {"bound_port", bound},
                       {"created_at", now_s()}, {"instance_id", svc.instance_id},
                       {"model_id", svc.model}, {"model_state", st.lazy ? "unloaded" : "ready"},
                       {"pid", self_pid()},     {"schema_version", 1}};   // sorted keys, as json.dumps(sort_keys=True)
        std::FILE* f = std::fopen(so.ready_path.c_str(), "wx");
        if (f == nullptr || std::fputs((py_dumps(record, false) + "\n").c_str(), f) < 0 || std::fclose(f) != 0) {
            log_err("could not write ready file (OSError)");
            stop_all();
            return kExitReadyFile;
        }
    }
    int bench_rc = 0;
    if (cl.bench) {   // the suite against this server, then the stop as after Ctrl+C
        const std::vector<std::string> keys = key_list(svc.opt.api_key);
        bench_rc = bench::run({"http://127.0.0.1:" + std::to_string(bound), keys.empty() ? "" : keys[0]}, bench_cfg,
                              bench_opts, jstr(cfg, "log"), st.bench_log_from, [] { return g_stops.load() > 0; });
    } else {
        while (g_stops.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    say("\n[lamina] stopping (Ctrl+C again to end the engine at once) ...");
    bool drained = true;
    if (so.shutdown_timeout) {
        int64_t pending = svc.begin_drain();
        if (pending)
            log_line("draining " + std::to_string(pending) + " inference call(s) for up to " +
                     py_g(*so.shutdown_timeout) + " s ...");
        pending = svc.wait_for_drain(*so.shutdown_timeout);
        if (pending) {
            const int64_t cancelled = svc.cancel_owned_requests();
            log_line("drain deadline expired; cancelling " + std::to_string(cancelled) + " owned request(s) ...");
            svc.wait_for_drain(kCancelledDrainS);
            drained = false;
        }
    } else {   // no time given to finish: the running and the queued requests stop now (a console close allows 4.5 s)
        svc.begin_drain();
        if (const int64_t n = svc.cancel_owned_requests())
            log_line("stopping " + std::to_string(n) + " request(s) ...");
        svc.wait_for_drain(kCancelledDrainS);
    }
    stop_all();
    if (!so.ready_path.empty()) {   // only this instance's own record
        std::string text;
        json rec;
        if (lamina::platform::read_whole_file(u8_path(so.ready_path), text) && py_loads(text, rec) &&
            jstr(rec, "instance_id") == svc.instance_id && jget(rec, "pid") == self_pid()) {
            std::error_code ec;
            std::filesystem::remove(u8_path(so.ready_path), ec);
        }
    }
    g_finished = true;
    log_line("stopped");
    if (bench_rc != 0) return bench_rc;
    return drained ? 0 : kExitNotDrained;
}

int run(int argc, char** argv) {
    no_throttle_self();   // #691: a minimized console window must not slow the engine down
    if (const std::optional<int> early = answer_early(argc, argv)) return *early;
    CommandLine cl;
    try {
        cl = parse_command_line(argc, argv);
    } catch (const std::invalid_argument& e) {
        usage_error(e.what());
    }
    if (cl.help) {
        std::fputs(command_help(cl.command).c_str(), stdout);
        return 0;
    }
    if (cl.version) {
        std::fputs(LAMINA_VERSION "\n", stdout);
        return 0;
    }
    const bool attached = !cl.bench_url.empty();   // bench --url: a server that runs, measured from here
    if (cl.bench_compare.size() == 2) {            // bench --compare OLD NEW: two reports side by side, nothing run
        if (attached || cl.bench_options || !cl.config.empty() || !cl.settings.empty() || !cl.engine.empty())
            usage_error("--compare OLD NEW compares two reports: nothing is run, and no other option goes with it");
        return bench::compare_only(cl.bench_compare[0], cl.bench_compare[1]);
    }
    const bench::Options bench_opts = bench_options(cl);
    refuse_server_options(cl.engine);
    install_stop_handlers();
    if (attached) return bench_attached(cl, bench_opts);
    json file_cfg = read_file_config(cl);
    // the settings: the preset's (with -m, or a config's "model" when it has no "args"), the file's over them, the
    // command line's over both
    json given = file_cfg;
    merge_settings(given, cl.settings);
    const std::string engine_kind = jstr(given, "engine").empty() ? "lamina" : jstr(given, "engine");
    if (engine_kind != "lamina" && engine_kind != "mock")
        usage_error("engine (--engine): lamina or mock, not '" + engine_kind + "'");
    const bool mock = engine_kind == "mock";
    std::vector<GpuInfo> gpus;   // nvidia-smi's: the preset's main GPU, check's list
    std::unique_ptr<RemoteModels> remote;
    std::optional<SayRedirect> remote_lines;
    if (const std::string url = jstr(given, "model"); !mock && is_url(url))
        if (const std::optional<int> answered = read_url_models(url, cl, file_cfg, given, gpus, remote, remote_lines))
            return *answered;
    const std::string model = jstr(given, "model");
    if (mock) {
        if (cl.check || !cl.write_config.empty() || !cl.engine.empty())
            usage_error("the mock engine runs with serve or bench alone, and takes no engine options");
        if (jstr(given, "tokenizer").empty())
            usage_error("the mock engine needs --tokenizer <a model's .gguf> (its tokenizer and chat template)");
    } else if (model.empty() && !jget(file_cfg, "args").is_array() && !cl.check) {
        usage_error("a model is needed: -m MODEL.gguf (a model file) or --config FILE (a run config)");
    }
    const bool from_preset = !mock && !model.empty() && !jget(file_cfg, "args").is_array();
    if ((from_preset || cl.check) && gpus.empty()) gpus = nvidia_gpus();
    RunConfig rc;
    try {
        // a relative path of the file's starts from its folder or its cwd (the command line's are absolute already)
        auto files = [&](const std::string& p) { return config_path(file_cfg, p); };
        RunSources s;
        s.from_preset = from_preset;
        s.model = from_preset ? files(model) : model;
        const json& v = jget(given, "vision");
        s.no_mmproj = v.is_boolean() && !v.get<bool>();
        s.mmproj = v.is_object() ? files(jstr(v, "mmproj")) : "";
        s.written = !cl.write_config.empty() ? cl.write_config : cl.config;   // what a run writes goes beside it
        s.allowed_gpus = gpu_list(given);
        s.file = &file_cfg;
        s.settings = &cl.settings;
        s.engine = &cl.engine;
        rc = build_run_config(s, gpus);
    } catch (const ConfigError& e) {
        if (cl.check) return check_report(nullptr, gpus, e.what()) ? 0 : 1;
        log_err(e.what());
        return 1;
    }
    if (!rc.options_ok) return 2;
    json& cfg = rc.cfg;
    if (from_preset && !cl.check) {
        for (const std::string& n : rc.notes) say(n);
        // the log as the settings left it (--log, a config file's), not the preset's
        if (const std::string log = config_path(cfg, jstr(cfg, "log")); !log.empty())
            say("[lamina] the engine's log: " + log);
        say_main_gpu(cfg, gpus);
    }
    // the pictures' card, and with "lend" whether this model's engine can lend (the model's architecture)
    std::string lend_no;
    {
        const json& v = jget(cfg, "vision");
        std::string arch = rc.model_arch;
        if (!mock && v.is_object() && truthy(jget(v, "lend"))) {
            try {
                if (arch.empty()) arch = read_model(model_file(cfg), true).arch;
            } catch (const std::exception&) {   // (the start says what is wrong with the file)
            }
        }
        settle_vision_gpu(cfg, gpus, arch, lend_no, !cl.check);   // (check: its pictures line names the card)
    }
    if (!cl.write_config.empty()) return write_config_file(cl.write_config, cfg, rc);
    // the vision section's files from where the config's paths start, for the check and the start (a config written
    // above keeps them as given)
    if (cfg.contains("vision") && cfg["vision"].is_object())
        for (const char* key : {"mmproj", "model", "ffmpeg", "ffprobe", "temp_dir", "cache_dir"})
            if (const std::string f = jstr(cfg["vision"], key); !f.empty()) cfg["vision"][key] = config_path(cfg, f);
    if (cl.check)
        return check_report(cl.config.empty() && model.empty() ? nullptr : &cfg, gpus, "",
                            remote ? "Once downloaded, it can start." : "It can start.")
                   ? 0
                   : 1;
    // bench: the config as the report shows it, then this run's own server: this PC only, on a port of its own (not
    // the one the user's clients use), loaded at once and kept loaded, the expert profile saved into a copy
    json bench_cfg;
    RemovedAtEnd bench_scratch;
    if (cl.bench) {
        bench_cfg = cfg;
        const int64_t listed = jget(cfg, "port").is_number_integer() ? cfg["port"].get<int64_t>() : kDefaultPort;
        if (listed > 0 && bench::lamina_answers("http://127.0.0.1:" + std::to_string(listed))) {
            log_err("a Lamina server answers on port " + std::to_string(listed) +
                    ": the benchmark needs the GPUs "
                    "to itself. Stop that server, or measure it as it runs:  lamina bench --url http://127.0.0.1:" +
                    std::to_string(listed));
            return 2;
        }
        cfg["host"] = kDefaultHost;
        if (!cl.settings.contains("port")) cfg["port"] = 0;
        cfg["lazy_load"] = false;
        cfg["idle_unload_s"] = 0;
        cfg["open_browser"] = false;
        cfg.erase("ready_file");
        bench_scratch.path =
            u8_str(u8_path(temp_dir()) / ("lamina-bench-" + std::to_string(self_pid()) + ".profile.bin"));
        cfg = bench::without_profile_save(cfg, bench_scratch.path);
    }
    const ServerOptions so = server_options(cfg, cl);
    // the model's file: its tokenizer and chat template (and, for the engine, its weights)
    const std::string gguf = mock ? config_path(cfg, jstr(cfg, "tokenizer")) : model_file(cfg);
    if (gguf.empty()) usage_error("the config's args name no model file (--native <gguf>)");
    std::unique_ptr<Tokenizer> tok;
    try {
        tok = Tokenizer::from_gguf(gguf);
    } catch (const std::exception& e) {
        log_err(std::string("the model's tokenizer could not be read from ") + gguf + ": " + e.what());
        return 1;
    }
    if (!mock) {   // Flash-Next's draft layer and Inkling 2's drafter,
                   // found beside the model or warned about in this window
        if (const std::string w = resolve_draft_layer(cfg, tok->architecture); !w.empty()) say(w);
        if (const std::string w = resolve_drafter(cfg, tok->architecture); !w.empty()) say(w);
    }
    std::shared_ptr<McpHub> hub;
    try {
        // before the minutes of loading: a bad entry stops here
        hub = hub_from_config(cfg, config_path(cfg, jstr(cfg, "mcp_config")));
    } catch (const std::invalid_argument& e) {
        log_err(e.what());
        return 1;
    }
    const bool offline = jget(cfg, "offline") == true;
    if (offline && (hub != nullptr || truthy(jget(cfg, "before_load"))))
        usage_error("offline (--offline) requires MCP servers and before_load commands to be disabled in this profile");
    if (offline) {
        const std::vector<std::string> blocked = offline_blockers(cfg);
        if (!blocked.empty())
            usage_error("offline (--offline) cannot be strict for this profile: " + join(blocked, "; "));
    }
    Started st;
    try {
        st = start_engine(cfg, file_cfg, so, *tok, gpus, lend_no, mock, cl.bench);
    } catch (const ConfigError& e) {
        log_err(std::string("config ") + e.what());
        return 1;
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
    if (const std::string file = jstr(cfg, "chat_template_file"); !file.empty()) {   // in place of the GGUF's
        const std::filesystem::path path = u8_path(config_path(cfg, file));
        std::string text;
        if (!lamina::platform::read_whole_file(path, text)) {
            log_err("config \"chat_template_file\": cannot read " + u8_str(path));
            return 1;
        }
        tok->set_chat_template(text);
        log_line("chat template: " + u8_str(path));
    }
    auto tpl = std::make_shared<ChatTemplate>(tok->chat_template, tok->form);
    const bool fit = jget(cfg, "fit_max_tokens") != false;
    Service svc(st.engine, *tok, tpl, default_model_name(cfg, family_key(tok->architecture, tok->embedding_length)),
                st.vision, st.sampling_defaults, fit);
    try {
        configure_service(svc, cfg, so, *tok, mock, st);
    } catch (const ConfigError& e) {
        log_err(std::string("config ") + e.what());
        return 1;
    } catch (const std::invalid_argument& e) {
        log_err(std::string("config ") + e.what());
        return 1;
    }
    settings_view(svc, cfg, rc.preset_base, cl);
    if (hub != nullptr) {
        svc.mcp = hub;
        log_line("starting " + std::to_string(hub->servers.size()) + " MCP server" +
                 (hub->servers.size() != 1 ? "s" : "") + " for the web app's chat: " + server_names(*hub));
        hub->start();
    }
    return serve(svc, cfg, so, cl, st, hub, bench_cfg, bench_opts);
}

}   // namespace

int main(int argc, char** argv) {
    // the GPUs numbered as nvidia-smi numbers them (the configs' cards, --gpu, the image encoder's), before any CUDA
    // call in this process: the engine runs in it, and an image encoder on a GPU starts CUDA before the engine would
    // set the order (CUDA's own, fastest first, then held for both)
    lamina::platform::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID", false);
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // the check of peer copies between GPUs, in a process of its own (core::PeerLinks: the engine in this process
    // and lamina check start it)
    if (argc > 1 && std::strcmp(argv[1], "--peer-probe") == 0) return lamina::core::peer_probe_main(argc, argv);
    lamina::core::peer_probe_answered(true);
    try {
        return run(argc, argv);
    } catch (const UsageError& e) {
        say_usage_error(e.message);
        return 2;
    } catch (const Exit& e) {
        return e.code;
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
}
