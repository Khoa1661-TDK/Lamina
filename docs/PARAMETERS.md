# Command-line reference

This page covers every `lamina` command and option. Start with `lamina help`; use `lamina <command> --help` for a
concise command reference, and return here for defaults and trade-offs.

## How options are given

- **Config keys:** server options map directly to config keys. For example, `--port 8090` is `"port": 8090`, and
  `--vision-max-tokens` is `"vision": {"max_tokens": ...}`. Each table lists the key.
- **Engine options:** put these under `"args"` without the leading dashes. For example, `--max-context 65536` becomes
  `"args": {"max-context": 65536}`. Switches use `true` or `false`; repeated values use a JSON list.
- **Precedence:** command line, then config file, then the model preset from [examples/](../examples/README.md).
  `lamina check` shows the effective engine settings; `lamina write-config` saves them.
- **Values:** use `--no-<name>` to disable a switch. Lists accept commas or JSON. Sizes are binary (`8G`, `700M`),
  and times include a unit (`55us`, `1.5ms`, `1s`). Command-line paths start at the current folder; config paths
  start beside the config, or at its `cwd`.
- **Model names:** Flash-Next means Qwen3.8-Flash-Next, Qwen3.6 means Qwen3.6-35B-A3B, Inkling 2 means Inkling 2
  Mini, and Gemma 4 its E2B, E4B, 12B, 26B-A4B and 31B. An option that names a model applies only to that model; unsupported options stop startup with an error.
- **Measurements:** results come from the development PC and vary with hardware. Benchmark your own setup before
  keeping a tuning change: `lamina bench -m MODEL.gguf` before and after.

## Commands

`serve`, `check`, `bench` and `write-config` all accept the server and engine options described below.

| Command | What it does |
| --- | --- |
| `serve` | Serve a model through the web app and OpenAI, Anthropic and Responses APIs ([USING.md](USING.md)). |
| `check` | Show available hardware and whether a local or remote model can run, without loading it. Exit code 1 means it cannot. A URL may point to a Hugging Face repository, folder or file, or any GGUF ([SETUP.md](SETUP.md#a-model-at-a-url)). |
| `bench` | Run short, 4K, 16K and coding-agent API tests, then write a shareable report to `bench-results/`. Usually 3-10 minutes. |
| `write-config FILE` | Save the effective preset, config-file and command-line settings. An existing file moves to `FILE.bak`; custom keys are preserved. |
| `version` | The program's version; also `-v`, `--version`. |
| `help [COMMAND]` | The commands, or a command's options; also `-h`, `--help` (after a command: its options). |

### The commands' own options

| Option | Command | What it does |
| --- | --- | --- |
| `--config FILE` | `serve`, `check`, `bench`, `write-config` | Start from this config file. |
| `--verbose` | `check` | Explain each file when a URL contains several. |
| `--url URL` | `bench` | The suite against a Lamina server that runs; nothing is loaded. |
| `--runs N` | `bench` | Runs per test (default 3). |
| `--clients N` | `bench` | Also test N simultaneous requests. |
| `--long` | `bench` | Also a prompt of ~32K tokens. |
| `--think` | `bench` | Enable thinking; it is off by default for short, comparable answers. |
| `--out DIR` | `bench` | Where the report's folder goes. |
| `--compare OLD [NEW]` | `bench` | Compare this run with OLD, or compare OLD with NEW without running tests. |

## The server's options

### The model

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `-m`, `--model GGUF` | `model` | | A GGUF model; any shard of a split model works. Without config `args`, its preset selects engine settings, GPUs and related files ([SETUP.md](SETUP.md#a-model-file)). `lamina check` also accepts URLs. |
| `--model-name NAME` | `model_name` | with `-m`: the file's name | The model's name in `/v1/models`. Any name is served. |
| `--aliases A,B` (`--alias`) | `aliases` | | More names the model is listed under. |
| `--lora-models JSON` | `lora_models` | | API model names mapped to LoRA adapter ids and scales: `{"NAME": [{"id": 0, "scale": 1}]}` ([USING.md](USING.md#lora-adapters)). |
| `--arch ARCH` | `arch` | the file's | The architecture whose model card supplies default sampling. Usually inferred correctly. |
| `--chat-template-file FILE` | `chat_template_file` | the model file's | A chat template in its place ([the README](../README.md#a-fixed-chat-template)). |

### Vision

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--mmproj FILE` | `vision.mmproj` | with `-m`: the `*mmproj*.gguf` made for the model beside it | The image projector: pictures on ([USING.md](USING.md#pictures)). |
| `--no-mmproj` | `vision` (`false`) | | No pictures. |
| `--vision-gpu` | `vision.gpu` | on with `-m` | Run the image encoder on a GPU. `--no-vision-gpu` uses the CPU and is much slower. |
| `--vision-cuda-device UUID` | `vision.cuda_device` | with `lend`, the engine's main GPU; else the card with the least VRAM that drives no display | The encoder's GPU (`nvidia-smi -L` lists the UUIDs). |
| `--vision-lend` | `vision.lend` | on with `-m` (Gemma 4: off, its engine lends none) | Release the encoder's VRAM between pictures and borrow engine VRAM when needed. `--no-vision-lend` keeps 0.7-1.2 GB allocated and starts each image slightly sooner. |
| `--vision-q8 mmq\|fp16` | `vision.q8` | `mmq` | Multiply a Q8_0 projector with quantized inputs (`mmq`) or FP16 inputs. FP16 is closer to the unquantized projector; answers measured the same. |
| `--vision-threads N` | `vision.threads` | with `-m`: the logical cores | The encoder's threads on the CPU. |
| `--vision-max-tokens N` | `vision.max_tokens` | projector's limit; most presets 1,024; Gemma 4: 280 | Maximum tokens per picture. Larger images are scaled down; more tokens preserve detail but take longer. |
| `--vision-min-tokens N` | `vision.min_tokens` | the projector's own | A picture's tokens at least. |
| `--vision-ffmpeg FILE` | `vision.ffmpeg` | the PATH's `ffmpeg` | Videos: the ffmpeg program (5.1 or newer) that reads their frames ([USING.md](USING.md#videos)). |
| `--vision-ffprobe FILE` | `vision.ffprobe` | the `ffprobe` beside `--vision-ffmpeg`, else the PATH's | Videos: the ffprobe program that reads their frame count, rate and size. |
| `--vision-video-max SIZE` | `vision.video_max` | `1G` | Largest video downloaded from an http(s) URL. Downloads use RAM unless `--vision-temp-dir` is set ([USING.md](USING.md#videos)). |
| `--vision-temp-dir DIR` | `vision.temp_dir` | downloads in RAM; other files in the system temporary folder | Stream media downloads here instead of holding them in RAM; also use it for temporary media files. |
| `--vision-cache-dir DIR` | `vision.cache_dir` | none | Cache uploaded and downloaded media by content, including across restarts ([USING.md](USING.md#the-cache-folder)). |
| `--vision-cache-dir-max-size SIZE` | `vision.cache_dir_max_size` | `1G` | The cache folder's files at most (a size with its unit): the least recently used leave first; a file larger than this is not kept. |
| `--media-path DIR` | `media_path` | any file on loopback; none on a network | Limit local media requests to this folder; `/` allows any file ([USING.md](USING.md#local-files-and-private-addresses)). |
| `--media-allow-private-urls` | `media_allow_private_urls` | off | Picture and video URLs may name this computer's or a private network's addresses; without it only public ones are fetched ([USING.md](USING.md#local-files-and-private-addresses)). |
| `--vision-model GGUF` | `vision.model` | | Accepted for compatibility; no effect. |

### Running the engine

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--gpu CARD[,key=value...]` | `gpu` | with `-m`: best suitable GPU, then `auto` | Select GPUs and their roles; repeat in role order. See [GPUs](#gpus). |
| `--p2p auto\|off\|RULES` | `p2p` | `auto` | Control GPU peer access. `auto` tests each pair, `off` copies through host memory, and `CARD+CARD=MODE` rules override pairs. `lamina check` shows the result ([SETUP.md](SETUP.md#the-gpus-peer-access)). |
| `--parallel N` | `parallel` | 1 | Qwen3.6 and Qwen3.8-27B: decode up to N requests together (maximum 8). Each request needs its own K/V slot. |
| `--expert-profile-save FILE` | `expert_profile_save` | with `-m`: `<model>-learned.bin` beside the program | Save learned expert usage so later starts place experts better. On the development PC this improved repeated code workloads by 9-14%, with little change elsewhere. |
| `--expert-profile-save-every MIN` | `expert_profile_save_every` | 1 with `-m`; else Flash-Next 10, the others 1 | Minutes between those saves (0: at exit only). |
| `--engine-silence-s S` | `engine_silence_s` | 300 | A request ends when the engine says nothing for S seconds, and the engine starts again (0: no limit). |
| `--effort-position start\|end` | `effort_position` | `start` | `end` places a changed reasoning effort near the answer so the cached conversation remains reusable. |
| `--log FILE` (`--log-file`) | `log` | `<model>.log` beside the config file, or beside the program with `-m` alone | The engine's log. |
| `--cwd DIR` | `cwd` | the config file's folder (without a config file: the folder the server starts in) | The engine's folder, where the config's relative paths start; a relative one starts from the config file's folder. |
| `--env NAME=VALUE` | `env` | | A variable of the engine's environment (again for more). |
| `--lib-dirs D1,D2` | `lib_dirs` | | Accepted for compatibility; no effect. |

### The network and access

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--host HOST` | `host` | `127.0.0.1` | Address to listen on. Any non-loopback address opens the server to the network and requires an API key ([USING.md](USING.md#from-other-devices)). |
| `--port N` | `port` | 8095; with `-m` the preset's, 8081-8087 | The port (0: one the system picks). |
| `--api-key KEY` | `api_key` | `$LAMINA_API_KEY` | Require one of these comma-separated API keys. Clients may use a bearer token or `x-api-key`. |
| `--cors-origins O1,O2` | `cors_origins` | none | Web pages' origins allowed to call `/v1/*` (`*`: any). |
| `--trusted-origins O1,O2` | `trusted_origins` | | Origins trusted as the server's own pages: the web app's settings and MCP tools through a proxy or a tunnel. |
| `--allowed-hosts H1,H2` | `allowed_hosts` | `$LAMINA_ALLOWED_HOSTS` | More `Host` names answered without an API key (`*`: any). |
| `--offline` | `offline` | off | Disable network media, MCP servers and `before_load` commands. |
| `--api-monitor` | `api_monitor` | off | The request monitor at `/api-monitor`: the last 100 prompts and answers, in memory. |
| `--mcp-servers JSON` | `mcp_servers` | | MCP servers for web chat, as a Claude Desktop-style JSON object. |
| `--mcp-config FILE` | `mcp_config` | | MCP servers from a Claude Desktop-style config file. |
| `--mcp-timeout-s S` | `mcp.timeout_s` | 60 | A tool call's time limit. |
| `--mcp-start-timeout-s S` | `mcp.start_timeout_s` | 120 | An MCP server's time to start. |
| `--mcp-max-result-chars N` | `mcp.max_result_chars` | 20000 | A tool result's characters at most. |
| `--mcp-max-rounds N` | `mcp.max_rounds` | 8 | Tool-call rounds of one chat reply at most. |

### Loading and stopping

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--lazy-load` (`--lazy`) | `lazy_load` | off | Start without the model: the first request loads it. |
| `--idle-unload-s S` (`--idle-unload`) | `idle_unload_s` | 0: never | Unload after S idle seconds. The next request loads the model again. |
| `--min-free-vram-mib N` | `min_free_vram_mib` | 0 | Load an unloaded model only when N MiB of VRAM are free (waiting up to 15 s), else answer 503. |
| `--before-load CMD` | `before_load` | | Run a command before loading, such as unloading another server. Use a JSON list for a program and arguments. |
| `--before-load-timeout-s S` | `before_load_timeout_s` | 120 | That command's time limit. |
| `--before-load-ignore-failure` | `before_load_ignore_failure` | off | Load the model even when that command fails. |
| `--before-load-strict` | `before_load_strict` | off | Answer 503 when that command fails. |
| `--max-queue N` | `max_queue` | no limit | Requests allowed to wait beyond the running slots, 0-4096. At 0, a busy engine refuses new work. |
| `--queue-timeout S` | `queue_timeout` | | The longest wait for the engine, 0.1-600 s (with `--max-queue`). |
| `--shutdown-timeout S` | `shutdown_timeout` | | At a stop, running requests may finish for up to S seconds (0-300). |
| `--ready-file FILE` | `ready_file` | | A JSON record of this instance once it serves, for a supervisor (an absolute path, a new file). |
| `--open-browser` (`--open`) | `open_browser` | off | Open the web app in the browser once the model is ready. |
| `--prevent-sleep` | `prevent_sleep` | off | Windows: the PC stays awake while a request runs or waits. |

### Request defaults

These are defaults for requests that omit a setting ([USING.md](USING.md#sampling)). Missing sampling values come
from the model card; presets may override them. The same validation applies on the command line, in configs, in the
web app and in API requests. Invalid API values return 400.

Ranges: `top_p` 0-1; `min_p` 0 or more; presence and frequency penalties -2 to 2; repetition penalty above 0;
`top_k` -1 or more; `reasoning_budget_tokens` -1 or more. Zero or negative values have the special meanings below.

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--temperature T` (`--temp`) | `sampling.temperature` | model card's | Sampling temperature; 0 or below is greedy. Sampling can accept fewer drafts and therefore run slower. |
| `--top-p P` | `sampling.top_p` | | |
| `--top-k K` | `sampling.top_k` | | 0 or -1: off; 64 at most. |
| `--min-p P` | `sampling.min_p` | | |
| `--presence-penalty X` | `sampling.presence_penalty` | | |
| `--frequency-penalty X` | `sampling.frequency_penalty` | | |
| `--repetition-penalty X` (`--repeat-penalty`) | `sampling.repetition_penalty` | 1: off | |
| `--penalty-last-n N` (`--repeat-last-n`) | `sampling.penalty_last_n` | 64 | Tokens the penalties look back over. 0 disables them; -1 uses the available history, capped at 4,096. |
| `--seed N` | `sampling.seed` | | 0 or less: drawn from the clock. |
| `--reasoning-effort LEVEL` | `reasoning_effort` | the model's own: `high` | `none`, `low`, `medium` or `high`. |
| `--reasoning-budget-tokens N` (`--reasoning-budget`) | `reasoning_budget_tokens` | 0 (or -1): no cap | The thinking at most: the server then ends it with a short wrap-up, and the model answers from there. |
| `--answer-room` | `answer_room` | on | Finish uncapped reasoning with a quarter of `max_tokens` left for the answer. Without `max_tokens`, reserve the final quarter of the context. |
| `--fit-max-tokens` | `fit_max_tokens` | on | Shorten `max_tokens` to the remaining context. Off returns 400 instead. |
| `--anthropic-thinking model\|on_request` | `anthropic_thinking` | `model` | When an Anthropic request omits thinking, follow the model default or require the request to enable it. |

### Replies

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--tool-call-recovery` | `tool_call_recovery` | off | Also read tool calls the model writes in a few other forms (`<parameter=NAME>`, JSON inside `<tool_call>`, a bare `<function=NAME>` block). |
| `--repeat-stop-tokens N` | `repeat_stop_tokens` | 256 | A reply that repeats one token N times ends as `"length"` (0: off). |
| `--reasoning-close-retry` | `reasoning_close_retry` | off | A thinking that ended with no answer is closed and the reply continues once. |
| `--literal-markers` | `literal_markers` | on | Treat a quoted end-of-turn marker as text instead of ending the reply. |
| `--short-opening-tokens N` | `short_opening_tokens` | 0: off | Read a conversation's first message at medium effort when it is at most N tokens, avoiding overthought replies to greetings. |
| `--reasoning-loop-recovery stop\|recover\|false` | `reasoning_loop_recovery` | `false` | A reply whose reasoning repeats whole passages ends (`stop`) or restarts (`recover`). |
| `--codex-compaction-cache` | `codex_compaction_cache` | off | Let Codex compaction requests reuse the cached conversation. |
| `--codex-thread-titles` | `codex_thread_titles` | off | Codex's thread-title requests answered without the engine. |
| `--env-to-user` | `env_to_user` | off | Move OpenCode's `<env>` block to the first user message so the system prompt remains cacheable. |

### Image generation

The `images` section ([USING.md](USING.md#image-generation)).

| Option | Key | Default | What it does |
| --- | --- | --- | --- |
| `--images-exe FILE` | `images.exe` | | stable-diffusion.cpp's `sd-cli`. |
| `--images-diffusion-model FILE` | `images.diffusion_model` | | The denoiser. |
| `--images-vae FILE` | `images.vae` | | The VAE. |
| `--images-llm FILE` | `images.llm` | | The text encoder. |
| `--images-model-name NAME` | `images.model_name` | `qwen-image-2.1-turbo` | The image model's name in the API. |
| `--images-backend NAME` | `images.backend` | | `sd-cli`'s backend, `cuda` or `vulkan`: the variable `--images-gpu` sets for it. |
| `--images-quant Q` | `images.quant` | | The denoiser's quant, reported with each job's figures. |
| `--images-args A,B` | `images.args` | | `sd-cli`'s own options (a JSON list for ones with commas). |
| `--images-native` | `images.native` | off | Lamina's runner of the denoiser inside `sd-cli` (a CUDA build with its patch). |
| `--images-gpu N` | `images.gpu` | | The GPU `sd-cli` runs on (its `nvidia-smi` number or UUID). |
| `--images-gpu-policy auto\|keep\|unload` | `images.gpu_policy` | `auto` | The text model during a job: kept loaded, stopped, or by the free VRAM. |
| `--images-reload lazy\|eager` | `images.reload` | `lazy` | A model stopped for a job loads again with the next request, or at the job's end. |
| `--images-need-mib N` | `images.need_mib` | by the job's size | The VRAM a job takes. |
| `--images-out-dir DIR` | `images.out_dir` | a temporary folder | Where the images go. |
| `--images-keep-files N` | `images.keep_files` | 64 | The newest images kept there. |
| `--images-steps N` | `images.steps` | 8 | The denoising steps of a request that names none. |
| `--images-sigmas S` | `images.sigmas` | Turbo's schedule's | The schedule's sigmas. |
| `--images-max-n N` | `images.max_n` | 4 | Images a request at most. |
| `--images-max-side N` | `images.max_side` | 2048 | An image's side at most. |
| `--images-timeout-s S` | `images.timeout_s` | 3600 | A job's time limit. |
| `--images-lib-dirs D1,D2` | `images.lib_dirs` | | Folders searched first for `sd-cli`'s libraries. |
| `--images-env NAME=VALUE` | `images.env` | | A variable of `sd-cli`'s environment (again for more). |

### Tests

| Option | Key | What it does |
| --- | --- | --- |
| `--engine lamina\|mock` | `engine` | `mock`: a scripted engine in place of the model, for the server's tests. |
| `--tokenizer GGUF` | `tokenizer` | The mock engine's tokenizer and chat template: a model's file. |
| `--script TEXT` | `scripts` | The mock engine's answer; again for more, the requests get them in turn. |
| `--script-cycle` | `script_cycle` | The scripts again from the first, not the last repeated. |
| `--script-delay S` | `script_delay` | Seconds between the mock engine's tokens. |

## The engine's options

### The presets' engine options

What `-m` sets for each model file beside the defaults below (the examples' configs):

| Preset | `"args"` |
| --- | --- |
| Flash-Next, ISTA-DASLab's IQ3_S (`iq3_s`) | `--drafter` (the draft layer beside the model), `--kv k8v4` |
| Flash-Next, the others (`ud-q4_k_xl`) | `--drafter`, `--kv int8`, `--head-split 0` |
| Qwen4-35B-A3B (`qwen4-35b-a3b-ud-q4_k_xl`) | `--kv int8` (the file's MTP block drafts) |
| Qwen3.6 (`qwen36-ud-q4_k_xl`) | `--max-context 65536`, `--drafts-per-step 2`, `--draft-vocab 98304` |
| Qwen3.8-27B (`qwen38-27b-ud-q6_k_m`) | `--max-context auto`, `--kv q8_0`, `--drafts-per-step 7`, `--spec-min-p 0.3`, `--draft-vocab 98304` |
| Hy4-flash (`hy4-flash-q4_k_m`) | `--max-context 524288`, `--kv q8_0`, `--drafts-per-step 4`, `--spec-min-p 0.3` |
| Inkling 2 (`inkling2-mini-ud-iq4_xs`) | none; the server finds its drafter (`--drafter`) |
| Gemma 4 (`gemma4-qat`) | none; the server finds its drafter (`--drafter`) |

### GPUs

Repeat `--gpu CARD[,key=value...]` in role order. CARD may be a unique name, UUID prefix, PCI bus id, `nvidia-smi`
index, or `auto`. A config uses the same order in `"gpu"`. With no explicit card, Lamina prefers a recent GPU that
does not drive a display, then the one with the most VRAM.

The first card runs the model. Later cards are Flash-Next or Hy4-flash expert tiers, Qwen3.6/Qwen3.8 or Gemma 4
layer-split cards, or Inkling 2 cell, layer or expert-cache cards. `lamina check` shows each role before anything loads.

A card's settings, each optional:

| Setting | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `cache=auto\|SIZE\|N` | Flash-Next, Inkling 2 | `auto`: all VRAM above the reserve | VRAM for experts, as a size or first-card slot count. Inkling 2 can use a later card as a full copy of RAM-resident experts; on the development PC this improved generation 28-42%. |
| `reserve=SIZE` | every multi-GPU model | depends on card role and display use | VRAM kept free for temporary buffers, the desktop and other programs. Too little can trigger paging and long stalls. |
| `vram-only=SIZE\|auto` | Flash-Next | none | Experts kept only in VRAM when RAM cannot hold another copy. They cannot adapt, so this reduces the card's adaptive cache. |
| `prefetch=SIZE` | Flash-Next tier | fast links: 12M; slow links: none | VRAM for likely experts copied ahead while the RAM link is idle. Too much competes with CPU expert traffic. |
| `clocks=MIN-MAX/MEM` | Flash-Next tier; any Inkling 2 card | driver's settings | Graphics and memory clocks in MHz while the engine works. Clock locks need administrator rights and increase idle power until `--clocks-hold` expires. |
| `sleep=TIME` | Flash-Next tier after the first | none | Sleep the tier when the CPU can replace it within TIME. This trades speed for idle power; tune it from whole sessions and `timings.expert_tiers` ([USING.md](USING.md#the-api)). |
| `layers=A-B` | Inkling 2 later card | automatic when useful | Run the looped layers A through B on this card. Splitting to a suitable second GPU improved generation 15-25% and prompts 30-50% on the development PC. |

### The tiers and the CPU

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--clocks-hold TIME` | Flash-Next, Inkling 2 | `5s`; Inkling 2 `1s` | Keep clock locks this long after a request. Shorter saves pause-time power; longer keeps a follow-up ready. |
| `--clocks-lead TIME` | Flash-Next | off: request at the final prompt chunk | Request clock locks this long before prompt processing ends. A GPU takes about 0.6 seconds to reach the locked speed. |
| `--tier-min SIZE` | Flash-Next | `4M` | A layer's missed experts from which the tiers take their shares: below it the CPU is quicker than the tiers' ~100 us round trip. |
| `--no-tier-adapt` | Flash-Next | off | The tiers keep the experts the start placed, while the main GPU's go on adapting. |
| `--head-split F` | Flash-Next | `auto` | Share of the output head run on the first tier. `auto` balances memory bandwidth; 0 keeps the full head on the main GPU. |
| `--pcie-frac F` | Flash-Next | `auto` | Share of uncached experts read by the main GPU over PCIe instead of computed on the CPU. `auto` uses link speed; slow links stay on the CPU. |
| `--pcie-mode kernel\|dma\|direct` | Flash-Next | `kernel`; `direct` on a GPU that shares the system's memory | How that share reaches the main GPU: a copy kernel in the window's graph, the copy engine, or the expert kernels reading the mapped RAM. |
| `--pool-workers N` | every model but Gemma 4 (`--cpu-threads` too on Flash-Next) | 0: one per physical core, except Flash-Next's GPU-driving core | Threads that compute experts not on a GPU. More than the physical core count did not help. |

### The context

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--max-context N\|auto` | every model (`--ctx` too on Qwen3.6 and Qwen3.8-27B) | engine-specific | Context length in tokens. `auto` chooses the trained limit or the longest that fits; an explicit value that cannot fit is refused. Requests longer than the configured context return an error. |
| `--kv FORMAT` | every model but Gemma 4 (FP16) | `fp16`; presets often choose smaller formats | K/V cache format. Flash-Next supports `fp16`, `int8`, `k8v4` and `q4_0`; other engines support `fp16` and `q8_0`. Smaller formats roughly halve VRAM at each step down, leaving room for more context or experts at some precision cost. |
| `--kv-grow` | Flash-Next, Hy4-flash, Inkling 2 | on | Allocate K/V only as conversations grow. `--no-kv-grow` reserves the entire context at startup, leaving less VRAM for experts. |
| `--rope-scaling none\|linear\|yarn` | Flash-Next | `none` | Rotary scaling beyond the trained context, matching llama.cpp. It is fixed for the run and changes output at every length. |
| `--rope-scale F` | Flash-Next | | The context's extension factor (2: 524,288 tokens). |
| `--rope-freq-base N` | Flash-Next | 0: the file's rope.freq_base | The rotation base. |
| `--rope-freq-scale F` | Flash-Next | 0: 1 / `--rope-scale` | The frequency scale. |
| `--yarn-orig-ctx N` | Flash-Next | 0: 262,144 | YaRN's trained context. |
| `--yarn-ext-factor F` | Flash-Next | below 0: 1 with `yarn` | YaRN's extrapolation mix. |
| `--yarn-attn-factor F` | Flash-Next | 1 | YaRN's attention factor. |
| `--yarn-beta-fast F`, `--yarn-beta-slow F` | Flash-Next | 32, 1 | YaRN's correction bounds. |

### Prompts

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--prefill N\|auto` | every model (`--chunk` too on Qwen3.6 and Qwen3.8-27B) | `auto` or an engine-specific preset | Prompt chunk size. Larger chunks usually read long prompts faster but need more temporary VRAM. `auto` chooses the largest suitable size; 0 uses the slower generation path. |
| `--feed-max N` | Flash-Next | `auto` | Process prompt additions up to N tokens through verify windows, avoiding the batched path's fixed startup cost. `auto` uses the GPU layout and link speed. |
| `--prompt-shift F` | Flash-Next | 0 | For large prompt chunks, move share F of main-GPU experts to the first tier. Useful only when that tier has spare throughput. |
| `--prompt-split L[,M]` | Flash-Next | 0: off | Pipeline long prompts across tiers from layer L, or across three stages with L,M. This can make 32K-128K prompts 1.1-1.9x faster, but uses pinned RAM, tier VRAM and tier power. Measure the split through the server. |
| `--prompt-split-from N` | Flash-Next | 0: off | Also pipeline one-chunk prompt additions of at least N tokens as two halves. Too small a threshold loses to the pipeline's fixed cost. |
| `--prompt-tiers N` | Flash-Next | 1 | Number of tiers that compute their own experts during prompts. More tiers can help large experts but cost VRAM and power; small experts may transfer faster. |
| `--no-prefill-borrow` | Flash-Next | off | The prompt path's buffers keep VRAM of their own instead of borrowing the expert caches' last slots while a prompt runs: fewer experts on the GPU, nothing to copy back after a prompt. |
| `--no-warmup` | Flash-Next, Qwen3.6, Qwen3.8-27B | off | Skip startup warm-up. Startup is about 1.2-1.4 seconds shorter; the first prompt pays that work instead. |

### Drafts

Each step of generation verifies the last token and drafts after it in one pass; every token, drafted or not, is the
one the model itself picks.

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--drafter FILE` | Flash-Next, Inkling 2, Hy4-flash, Gemma 4 | a compatible file discovered beside the model; built-in MTP when present | External MTP, DSpark, DFly2 or DFlash2 drafter, Gemma 4's MTP drafter ([the README](../README.md#mtp)); Qwen4-35B-A3B takes RadixArk's DFlash2 drafter in its MTP block's place. Lamina discovers supported names beside the model and rejects a drafter for another model. Drafters improve generation at a VRAM cost; exact sizes and recommended files are in each model's setup guide. Qwen3.6 and Qwen3.8-27B use their built-in MTP blocks. Older aliases: `--mtp`, `--dspark`, `--dfly`. |
| `--spec T` | Flash-Next | 4; 6 with a DFlash2 drafter | Steps of up to T tokens, the last one and T-1 drafts (2-8). Every further token routes its own experts: with the MTP layer 5 and 6 were slower than 4; a DFlash2 drafter's deeper drafts paid for 6. |
| `--spec-min-p P` | every model but Gemma 4 | 0.5; built-in MTP engines: 0 | Stop drafting when the drafts' joint probability falls below P; on Flash-Next's path, a draft's own. Lower values attempt more drafts; rejected drafts waste work. Some presets use 0.3. |
| `--spec-lookup N` | every model but Gemma 4 | 16 | Draft up to seven tokens from an earlier matching passage of at least N tokens; 0 disables it. This is especially effective for edits and quoted text. |
| `--mtp-window N` | Flash-Next | 32,768 | Context cells visible to the draft layer; 0 uses all. A smaller window saves VRAM but accepts fewer drafts after long prompts. |
| `--drafts-per-step N` | Qwen3.6, Qwen3.8-27B, Hy4-flash, Inkling 2, Gemma 4 | 0; Inkling 2: 7; Gemma 4: 3 | Maximum drafts per step: 0-7, or 0-5 for Hy4-flash with DFly2. More helps when drafts pass and costs time when they do not. |
| `--draft-vocab N` | Qwen3.6, Qwen3.8-27B | full vocabulary | The draft head scores the first N token ids and the special tokens (turns, thinking and tool-call tags), and every token again while the text's last 32 hold one outside those (a text in another script: Korean has about half its tokens past 98,304). At 98,304 English, code and agent text draft as with the whole vocabulary at 40% of its reads: generation 4-10% faster. |
| `--dspark-reach N` | Inkling 2 | 131,072; 32,768 with experts in RAM | Context cells kept for the drafter's non-windowed layer, at 4.5 KiB each. More cells improve drafts after long prompts and use more VRAM. |
| `--no-mtp` | Hy4-flash, Flash-Next | off | Do not load the model's MTP block. Saves 3.6 GiB RAM on Hy4-flash or about 0.6 GiB VRAM on Qwen4; drafting then requires an external drafter. |

### The prompt cache

A request continues from the longest start of its prompt the engine holds; a conversation another request replaces
is parked with its K/V and its checkpoints ([USING.md](USING.md#the-prompt-cache)).

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--prompt-cache N` | every model | 16 | Checkpoints kept per conversation so follow-up turns reuse the longest cached prefix. More checkpoints use RAM; 0 disables them. A 16-18K follow-up on Flash-Next started in 0.2 seconds instead of 6.9. |
| `--prompt-cache-every N` | every model | 16384 (Hy4-flash, Gemma 4: 8192) | The checkpoints' interval inside a long prompt, in whole chunks (Hy4-flash: at each multiple of N positions, inside a chunk; Gemma 4: at the end of the chunk past each multiple). |
| `--conversation-cache-mib MIB` | every model | 16,384 | RAM for parked conversations, including K/V and checkpoints. Least recently used conversations leave first; 0 keeps none in RAM. |
| `--conversation-cache-slots N` | every model | 0: as many as fit | Parked conversations at most. |
| `--conversation-cache-min-tokens N` | every model | 1024 | A shorter conversation is not parked. |
| `--ram-reserve-mib MIB` | every model | 6,144 | Keep at least this much system RAM free by evicting parked conversations; 0 applies only the cache budget. |
| `--conversation-spill-dir DIR` | every model | none | Store parked conversations that do not fit in RAM under this folder. Restoring from a fast SSD takes seconds instead of rereading a long prompt. With a zero RAM cache, every parked conversation spills. |
| `--conversation-spill-mib MIB` | every model | 32 GiB or a quarter of the disk's free space, the less | Those files' size at most; never the disk's last 4 GiB. 0: none. |
| `--park-vram 0\|1` | Inkling 2 | 1 | Keep parked K/V on GPUs until VRAM is needed, making switches faster. Not available with experts in RAM; 0 moves it to RAM immediately. |

### The experts

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--expert-profile P` | Flash-Next, Hy4-flash, Inkling 2 | Flash-Next, Inkling 2: `builtin`, the model's ranking in the programs; Hy4-flash: none | The ranking of the experts by use that the GPUs are filled from at the start, or a file `expert_profile_save` wrote (the server takes that one once it exists). Inkling 2 reads one only with experts in RAM. |
| `--adapt-every N` | Flash-Next (0: Hy4-flash too) | 1 | Update GPU expert caches every N steps. Larger values follow the conversation less closely; 0 fixes placement and makes repeated requests bitwise stable. |
| `--adapt-swaps N` | Flash-Next | 96 | An update's moves at most (384 measured the same). |
| `--adapt-decay F` | Flash-Next | 0.7 | The share of the routing counts kept after an update (between 0 and 1). |
| `--deterministic-adapt` | Flash-Next | off | Finish each cache update before the next step so adaptive runs repeat bitwise. Slightly slower. |
| `--arena-place` | Flash-Next, Hy4-flash | off (`--no-arena-place`) | Measure RAM regions and keep CPU experts out of slower ones. Helped mixed-memory systems 1-7% and adds 2-5 seconds to startup; uniform RAM gains nothing. |
| `--arena-pin G` | Hy4-flash | auto: Windows about half of RAM; elsewhere all | GiB of expert RAM pinned for faster GPU transfers. This can more than double transfer bandwidth but increases startup time and unavailable pageable RAM. |
| `--ssd-keepalive` | Hy4-flash | off (`--no-ssd-keepalive`) | Keep the Engram drive active to avoid first-read stalls on affected SSDs. Drives without the stall gain nothing. |
| `--no-file-cache` | Flash-Next, Hy4-flash, Inkling 2 | off (`--file-cache`) | Bypass the OS file cache so model data does not occupy a second copy in RAM. This protects expert bandwidth on memory-rich systems but forces every start to reread the disk. |
| `--hc-q8` | Flash-Next | on | The hyper-connection projections in 8 bits only: 644 MiB of VRAM, read ~30% faster. `--no-hc-q8`: BF16 copies, 1.27 GiB, a step 2-4% longer. |
| `--expert-math fast\|exact` | Flash-Next | `fast` | `exact` (K-quant files, x86-64 builds): the GPUs compute their experts with the CPU's arithmetic, so that the output does not depend on where an expert is computed; 22-28% slower generation. For tests. |
| `--expert-vram G` | Qwen3.6, Hy4-flash, Inkling 2 | available VRAM above the reserve | GiB of VRAM for routed experts. Experts that do not fit run from RAM or on the CPU, depending on the engine. |
| `--hybrid-rows N` | Qwen3.6 | 128 | With experts in RAM: a prompt chunk of more rows streams its experts to the GPU, a smaller batch runs them from the VRAM slots and the CPU (at least 8). |
| `--ple-gguf PATH` | Flash-Next | the model's shard that holds it | The per-layer embedding table from another GGUF, such as one of unsloth's engram tables (BF16, Q8_0, Q5_1 or IQ4_NL); the model's own table shard may then be missing, as llama.cpp's `--ple` takes it. |
| `--ple-io direct\|ram\|mmap` | Flash-Next | `direct` | Read the table directly from disk, copy it fully to RAM, or memory-map it. RAM can shorten new prompts slightly but uses the table's full size and slowed generation 3-14% in measurements. |
| `--load-threads N` | Inkling 2 | 8 | The threads that read the model file. |

### Control vectors

Flash-Next only ([SETUP.md](SETUP.md#control-vectors)). Generation is 0.2-1% slower with a vector, a long prompt
0.4%.

| Option | Default | What it does |
| --- | --- | --- |
| `--control-vector F[,F]` | | A control vector in llama.cpp's GGUF format (`direction.<layer>` tensors), applied to every hyper-connection stream after each layer, at scale 1; several files add up. |
| `--control-vector-scaled F:S[,F:S]` | | The same at scale S. |
| `--control-vector-layer-range A B` | 1 to the last | The layers it applies after, inclusive. |
| `--cvec-mode add\|project` | `add` | Add the scaled direction, matching llama.cpp, or project that direction out. |
| `--cvec-dir per-layer\|single:L` | `per-layer` | With `project`: each layer's own direction, or layer L's in every layer. |

### LoRA adapters

Qwen3.6 and Qwen3.8-27B only ([USING.md](USING.md#lora-adapters)). An adapter takes its pairs' VRAM (304 MiB for
harness-hub's pi adapter); pi on the Qwen3.8-27B made prompts 6% and generation 5% slower (llama.cpp 17% and 12%).

| Option | What it does |
| --- | --- |
| `--lora F[,F]` | GGUF LoRA adapters, each loaded at scale 1. |
| `--lora-scaled F:S[,F:S]` | The same at scale S. The scale follows the last colon, so Windows drive letters remain valid. |
| `--lora-init-without-apply` | The adapters loaded at scale 0: a request's `"lora"` or `POST /lora-adapters` sets their scales. |

### Layer splits and batch slots

| Option | Models | Default | What it does, and its trade-off |
| --- | --- | --- | --- |
| `--layer-split LIST` | Qwen3.6, Qwen3.8-27B, Inkling 2, Gemma 4 | fewest GPUs that fit the model; Inkling 2: automatic when needed | Qwen3.6, Qwen3.8-27B and Gemma 4 use layer counts in GPU order, such as `26,38` (Gemma 4: its last card takes the layers whose cells the drafter reads; E2B and E4B stay on one card). Inkling 2 uses `DEV:A-B`, or 0 to keep layers on the first GPU and overflow experts to RAM. A two-GPU Qwen3.6 split measured 1.6-1.7x faster generation and 1.9-3.3x faster prompts. |
| `--batch-mtp` | Qwen3.6, Qwen3.8-27B | off | With batch slots (`--parallel`) and `--drafts-per-step`: each session's step verifies its drafts too. |

### Hy4-flash

| Option | Default | What it does, and its trade-off |
| --- | --- | --- |
| `--prefill-min N` | 24 | A prompt part shorter than N tokens goes through the generation's kernels, where the prompt path's fixed cost (~0.3 s) would be the larger. |
| `--prefill-pass N` | 16,384 | Process long-prompt chunks of up to N rows with the main GPU and tiers in parallel. Uses about 1.56 GiB of borrowed expert-cache VRAM at the default and improved long prompts 16-23%; 0 disables it. |
| `--prefill-lend N` | 0: off | After N generated tokens, lend prompt buffers to expert slots until the next prompt addition. Useful for long answers after the last long prompt. |
| `--warm-ms N` | 500 | After a pause, warm GPU clocks for N milliseconds before inference. Short follow-ups start sooner but consume extra energy; 0 disables it. |
| `--tier-doorbell` | off | Queue tier work behind host-signaled doorbells. Kept for measurements; it was no faster and used more power. |

### Inkling 2 Mini

| Option | Default | What it does, and its trade-off |
| --- | --- | --- |
| `--layer-split-back N` | 0 | Move the last N loop applications from a split-layer GPU back to the first GPU. This helps when the later card is slower, but can hurt whole sessions when the first card is the bottleneck. |
| `--cell-spread N` | 0: when the first card fills | Spread context cells evenly across their GPUs from N tokens onward. Long contexts run faster at the cost of keeping the other GPUs active. |
| `--prefill-max N` | 4,096 | Grow long-prompt chunks up to N rows while VRAM permits. The default uses about 2.3 GiB more temporary VRAM and improved a 21K prompt 14-17%. |

### Set from the cards

These are the engine's internal spellings for `--gpu` card settings, using CUDA indices. Lamina sets them
automatically; direct values override the cards.

| Option | Models | What it is |
| --- | --- | --- |
| `--stage-gpus LIST` | Qwen3.6, Qwen3.8-27B, Gemma 4 | The layer split's GPUs, the cards in their order. |
| `--stage-reserve-mib R[,R]` | Qwen3.6, Qwen3.8-27B, Gemma 4 | Those cards' `reserve=` in MiB, the first card's first (`-`: by the card's use). |
| `--tier-gpus LIST` | Hy4-flash | The expert tiers' GPUs, the cards after the first (on Flash-Next a deprecated spelling, below). |
| `--cell-gpus LIST` | Inkling 2 | The cards that hold the context's cells. |
| `--cell-gpu-clocks SPEC[,SPEC]`, `--cell-gpu-reserve-mib R[,R]` | Inkling 2 | Their `clocks=` (0: none) and `reserve=` in MiB (`-`: by the card's use). |
| `--layer-split-clocks SPEC`, `--layer-split-reserve-mib N` | Inkling 2 | The `clocks=` and `reserve=` of the card with `layers=`. |
| `--main-gpu-clocks SPEC` | Inkling 2 | The first card's `clocks=`. |
| `--expert-gpu D` | Inkling 2 | The later card with `cache=`: the copy of the experts in RAM. |
| `--expert-cache auto\|SIZE`, `--vram-reserve-mib N` | Inkling 2; `--vram-reserve-mib` Gemma 4 too | The first card's `cache=` and `reserve=` (on Flash-Next deprecated spellings, below). |

### Deprecated spellings

These remain accepted for older configs, but Lamina reports their replacements and `lamina write-config` removes
them. New configs should use `--gpu` card settings.

| Option | In its place |
| --- | --- |
| `--main-gpu GPU` | the first `--gpu` |
| `--second-gpu G[,G,G]`, `--tier-gpus G[,G,G]` | the later `--gpu` cards, or `auto` (-1: none) |
| `--expert-cache N\|auto` | the first card's `cache=` (N slots; 0: the profile's count) |
| `--vram-reserve-mib M` | the first card's `reserve=` in MiB |
| `--vram-pin-gib G` | the first card's `vram-only=` in GiB |
| `--second-gpu-pin-gib G` | the first tier's `vram-only=` in GiB |
| `--second-gpu-gib G[,..]` | each tier's `cache=` in GiB (0: auto) |
| `--second-gpu-reserve-mib R[,..]` | each tier's `reserve=` in MiB |
| `--second-gpu-prefetch-mb M[,..]` | each tier's `prefetch=` in MiB |
| `--second-gpu-clocks C[,..]` | each tier's `clocks=` (0: the driver's) |
| `--second-gpu-sleep-us T[,..]` | each tier's `sleep=` in microseconds (0: none) |
| `--second-gpu-clocks-hold S`, `--second-gpu-clocks-lead S` | `--clocks-hold`, `--clocks-lead` in seconds |
| `--second-gpu-min-mb M` | `--tier-min` in MiB |
| `--second-gpu-adapt`, `--no-second-gpu-adapt` | `--tier-adapt`, `--no-tier-adapt` |

### The engine alone

`lamina-engine --native MODEL.gguf` runs the engine directly for tests and measurements. With `--tokens`, it
generates from token ids. `--serve` and `--vision` are the protocol used by the main `lamina` program.
`lamina-engine --help` lists common options; `--help-all` lists every option.

| Option | Models | What it does |
| --- | --- | --- |
| `-h`, `--help`, `--help-all` | every model | The common options; every one, then the deprecated spellings. |
| `--native MODEL.gguf` | every model (`--model` too, but on Flash-Next) | The model's GGUF, its first shard (lamina: `-m`). Its architecture picks the engine's path. |
| `--serve` | every model | Stay resident and take requests on stdin, as lamina sends them. |
| `--vision` | every model | `--serve` takes pictures too: the image encoder's rows beside a request's tokens. |
| `--batch N` (`--slots`) | Qwen3.6, Qwen3.8-27B | N sessions decoding together on one GPU (lamina: `--parallel`). |
| `--tail-role-token ID` | Flash-Next, Qwen3.6, Qwen3.8-27B | A turn of this role right before the last one stays out of its checkpoint (lamina sets it with `--effort-position end`; -1: off). |
| `--expert-profile-save P`, `--expert-profile-save-every MIN` | Flash-Next, Hy4-flash, Inkling 2 | lamina's `expert_profile_save` and `expert_profile_save_every`. |
| `--tokens LIST`, `--tokens-file PATH` | every model | Generate mode's prompt as token ids, comma-separated or from a file. |
| `--max-new N` (`--n`) | every model (`--n` on Hy4-flash, Inkling 2 and Gemma 4) | Tokens to generate (Flash-Next 16, the others 64). |
| `--stop-eos`, `--eos-ids LIST` | Flash-Next | Stop at an end-of-turn token (`--serve` always does), or at these. |
| `--temperature F`, `--top-p F`, `--top-k N`, `--min-p F`, `--seed N` | Flash-Next, Inkling 2 | Generate mode's sampling (greedy by default). |
| `--spec-follow PATH` | Flash-Next, Qwen3.6, Qwen3.8-27B | Emit this continuation (token ids) and keep the drafts that match it, so that settings and builds compare on one text. |
| `--force IDS`, `--dump-full-logits F`, `--emb FILE` | Qwen3.6, Qwen3.8-27B, Hy4-flash, Inkling 2, Gemma 4 | Run along these tokens, write every row's logits, take a picture's rows (parity runs against llama.cpp). |
| `--bench-pp N`, `--bench-tg N` | Qwen3.6, Qwen3.8-27B | A prompt of N tokens read and N tokens generated, timed. |
| `--no-graph` (`--no-token-graph`) | Qwen3.6, Qwen3.8-27B, Hy4-flash, Inkling 2, Gemma 4 (`--no-graph`) | Every kernel launched each step instead of the step's captured graph (slower). |
| `--expert-slots N` | Qwen3.6 | With experts in RAM: N experts a layer in VRAM. |
| `--main-cells N` | Inkling 2 | The first card keeps N cells at most, so that cells reach the other cards at a short context. |
| `--spec-split` | Flash-Next | A step's tokens in two groups, the GPU's work on one beside the CPU's on the other: the same output, ~7% slower. |
| `--disable-hit` | Flash-Next | Every routed expert computed by the CPU (`--expert-math exact`'s reference). |
| `--no-prompt-offload` | Flash-Next | With a tier: the prompt path streams the experts the main GPU lacks to it instead of computing them on the first tier (slower). |
| `--dump-routing PATH` | Flash-Next | The routed experts' ids and weights per layer and position. |
| `--window-hashes PATH` | Flash-Next | Per step a hash of its final rows and its picks: builds that do the same arithmetic write the same file (a fixed text through `--spec-follow`, `--adapt-every 0`). |
| `--window-logits PATH` | Flash-Next | Per emitted token the 64 likeliest with their log-probabilities, for comparisons with llama.cpp. |
| `--dump-draft-data DIR` | Flash-Next | With `--serve`: each request's positions for the draft layer's training. |
| `--stats`, `--window-profile`, `--prefill-profile` | Flash-Next | The time by stage at the end; with `--stats` the GPU time of each stage of a step (~5% slower); the GPU time of each section of the prompt path. |
