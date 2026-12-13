# Setup

What a PC needs: [the README](../README.md#requirements). This page covers the build from the source, a model file
run with `lamina serve -m`, the release binaries, the config, the GPUs, the engine options worth knowing,
Qwen3.6-35B-A3B and Qwen3.8-27B, Inkling 2 Mini, and Gemma 4.

## Building

From a clone of this repository, with the CUDA toolkit 13.0 or newer (its compiler, runtime and headers: the build
takes no other library of it, cuBLAS included) and, on Windows, Visual Studio 2022's C++ tools
(its free Build Tools with the workload "Desktop development with C++" do, or MSVC without Visual Studio, below), on
Linux GCC 11 or newer, CMake 3.22 or newer and Ninja (Ubuntu 22.04's own packages do):

```
build.bat                        (Windows)
./build.sh                       (Linux)
```

They build the preset `native` of `CMakePresets.json` into `build/`: `lamina` (the image encoder is a part of
it) and `lamina-engine` (the engine alone, for tests and measurements), the CUDA runtime linked in (they load the NVIDIA
driver alone), for this PC's CPU and its GPUs of the RTX 30 series and newer, as `nvidia-smi` names them at each build
(after a card is added, build again). The programs run from there: `build\lamina serve -m MODEL.gguf`
([below](#a-model-file)). `build.bat portable` (`./build.sh portable`) builds them for other PCs into
`build-portable/`, as the releases are: RTX 30, 40 and 50 GPUs (compute capability 8.6, 8.9 and 12.0, with PTX for
newer ones), any x64 CPU with AVX2 or arm64 CPU with Armv8.2's dot product and FP16 instructions, the C++ runtime
linked in. CMake options after the preset's name go to its configure (`build.bat native -DLAMINA_BUILD_TESTS=ON`,
`--fresh` for a new start of the build folder). The presets work with CMake alone too: `cmake --preset native`,
`cmake --build --preset native` (on Windows in a Visual Studio developer prompt).

- **ggml**: the first configure downloads it (github.com/ggml-org/ggml, 5 MB) at the commit the engine is built
  against, checks its SHA-256 and unpacks it into `third_party/ggml-src`; with the tests on, llama.cpp's files they
  compare against too (`third_party/llama.cpp-ref`, 6 MB). `-DLAMINA_GGML_DIR=<folder>` names another ggml tree
  (ggml's own, or a llama.cpp checkout's). The other libraries are in `third_party` (cpp-httplib, nlohmann/json,
  stb_image, gguf-py, libwebp: each folder's `VERSION.txt`).
- **The tools**: `build.bat` takes the MSVC the prompt has set up (a developer prompt's, or a portable one's: below),
  else finds Visual Studio 2022 (else 2019 or 2026) itself, and its CMake and Ninja unless the PATH has others; on
  Windows on Arm it compiles C and C++ with LLVM's clang-cl (Visual Studio's "C++ Clang Compiler for Windows" or
  LLVM's own: ggml's CPU code for Arm does not build with MSVC). nvcc is the first toolkit the checks below take, of
  those on the PATH, in `CUDA_PATH` or `CUDAToolkit_ROOT`, and in the installers' folders, the newest first (Windows:
  `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*`, so a prompt opened before the toolkit's install finds it
  too; Linux: `/usr/local/cuda`, `/usr/local/cuda-*`, `/opt/cuda`); the configure names those it passes over and why.
  `CUDACXX` names another, `CXX` the C++ compiler (on Linux nvcc's host compiler too: `CXX=g++-14` when the GCC is
  newer than the toolkit takes).
- **The checks**: a CUDA toolkit older than 13.0 (engines built with CUDA 12.8 crashed in long prompts on RTX 50 GPUs)
  and, for RTX 50 GPUs, 13.2.0 and 13.2.1 (their nvcc compiled some of the kernels wrong: the answers were garbage)
  are passed over, and named (`CUDACXX`, or the one a build folder keeps) they stop the configure; GPUs older than the
  RTX 30 series are left out.
- **Jobs**: half the logical cores compile and link at once, so that the PC stays usable, fewer when the free RAM holds
  fewer (1.5 GB a job: nvcc's largest files take up to 0.9 GB); `-DLAMINA_JOBS=N` sets another number. A build that
  stops is tried once more: CUDA's ptxas now and then fails to read a file it has just written.
- **What it builds**: the two programs. `-DLAMINA_BUILD_TESTS=ON` adds the tests (`ctest --test-dir build`), the
  parity checks and the tools, which otherwise build by name (`cmake --build build --target verify_parity`);
  `-DLAMINA_BUILD_VISION=OFF` leaves the image encoder out of the server, which then reads no pictures and does not
  start with a config that has a `vision` section.

**Without Visual Studio.** On Windows nvcc compiles with MSVC alone, and Visual Studio's installer is one way to get it:
[portable-msvc.py](https://gist.github.com/mmozeiko/7f3162ec2988e81e56d5c4e22cde9977) (Python 3.9 or newer) downloads
MSVC and the Windows SDK from Microsoft's servers into a folder, `msvc`, once Visual Studio's license is accepted (it
asks; ~0.5 GB downloaded, 1.2 GB unpacked). `--vs 2022` takes MSVC 14.44, which CUDA 13.0 and newer accept (the
script's default, Visual Studio 2026's compiler, needs CUDA 13.3 or newer). In a prompt with CMake and Ninja on the
PATH (cmake.org's and ninja-build.org's, or `pip install cmake ninja`):

```
python portable-msvc.py --vs 2022
msvc\setup_x64.bat
build.bat
```

The CUDA toolkit's Visual Studio integration is not needed.

`cmake --install build --prefix <folder>` puts the server into a folder of its own, flat, as a release's download
extracts: `lamina`, `download-draft-layer.bat` (`.sh` on Linux) and the licenses, NVIDIA's for the CUDA runtime
in the server among them (the component `lamina`).

**The image encoder** is a part of `lamina` (half a megabyte of it): on the CPU a graph on ggml, on a GPU the
engine's own kernels, so a GPU it runs on is one the engine runs on (an RTX 30 or newer). A config's `vision` section
says which ([below](#a-model-file)); no program beside the server is needed for pictures.

The encoder reads the projectors of the engine's models: the type `qwen3vl_merger` (Qwen3.8-Flash-Next,
Qwen3.6-35B-A3B, Qwen3.8-27B) and Hy4-flash's `hy_v4_flash` (`mmproj-Hy4-flash-bf16.gguf`). The server refuses a
projector of another type by its name.

## A model file

`lamina serve -m MODEL.gguf` runs a model file as it lies, a split one by any of its shards:

```
lamina serve -m D:\Models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
```

The server builds a config for the file and says in its window what it took:

- **The preset**, one of `examples/*.json`, built into the server and picked by the file's header: ISTA-DASLab's
  Qwen3.8-Flash-Next files take `iq3_s`, the family's other files (unsloth's quants, Agention's Gyro-L) `ud-q4_k_xl`,
  Qwen4-35B-A3B's `qwen4-35b-a3b-ud-q4_k_xl`, Qwen3.6-35B-A3B's `qwen36-ud-q4_k_xl`, Qwen3.8-27B's
  `qwen38-27b-ud-q6_k_m`, Hy4-flash's `hy4-flash-q4_k_m`, Inkling 2 Mini's `inkling2-mini-ud-iq4_xs`, Gemma 4's
  `gemma4-qat`. Its engine options, sampling and port (8081 to 8088) are the config's; the model's name in the API is the file's, without the
  shard number.
- **The GPUs** ([below](#the-gpus)): the model on the card of the RTX 30 series or newer with the most VRAM that
  drives no display (the lower number on a tie), every other card an expert tier, as the preset's `"gpu"` (that card,
  then `auto`) has them; `--gpu NAME` names the main one, `--gpu 0,1` keeps it to those cards (the main one picked
  among them, the others its tiers).
- **Flash-Next's draft layer**, `Lamina-Qwen3.8-Flash-Next-MTP.gguf`, beside the model, else beside the server
  ([the README](../README.md#mtp)).
- **Pictures**: an image projector made for the model beside it (a `*mmproj*.gguf` whose width is the model's; of
  several the smallest; Qwen3.6's and Qwen3.8-27B's repositories have theirs, `mmproj-F16.gguf`), read by the
  server's image encoder on the engine's main GPU, in VRAM it borrows from the engine for each new picture and gives
  back (the presets' `"gpu": true` and `"lend": true`). The encoder keeps no VRAM between pictures, so the GPUs hold
  what they hold without pictures, and a new picture of ~1,000 tokens takes about half a second (its weights read
  from the projector, the picture encoded: 0.3-0.6 s on an RTX 3090; Hy4-flash's pictures of up to ~4,100 rows 1-3 s)
  where the CPU takes 8-10 s. What the engine lends: Qwen3.8-Flash-Next the last slots of a card's expert cache, as a
  prompt's buffers take them (their experts are copied back after, ~0.1 s); Hy4-flash a part of its main GPU's expert
  slots; Qwen3.6-35B-A3B and Qwen3.8-27B the buffers a prompt's experts are streamed through where the experts do not
  all fit the GPUs, else VRAM they leave free (a layer split keeps the encoder's ~1 GB free on the main GPU); Inkling
  2 Mini VRAM its context leaves free for the loan from the start, or what its experts give up where they are in
  RAM; Gemma 4 none (the encoder keeps VRAM of its own: [below](#gemma-4)). A picture
  whose loan finds no memory is encoded on the CPU, on its logical cores (the log says so once). With batch slots
  (`--parallel`) the engine lends beside the requests that are generating, and after a prompt one of them is still
  reading. `--no-vision-lend`: the encoder keeps its VRAM (the
  projector's size and 0.1-0.3 GB of buffers: 0.7 GB with Lamina's Q8_0 projector, 1.0 GB with an F16 one, 1.2 GB
  with Hy4-flash's) and encodes such a picture in 0.2 s, on a card besides the main one: the one with the least VRAM
  that drives no display, else any, else the main one; `--vision-cuda-device <UUID>` names another (`nvidia-smi -L`
  lists the UUIDs). On one RTX 3090 that kept VRAM costs Qwen3.6-35B-A3B 13 of the 212 experts a layer the card holds,
  2-4% of its generation speed and 17% of its prompts'. `--no-vision-gpu`: the encoder on the CPU alone. `--mmproj
  FILE` names a projector, `--no-mmproj` leaves pictures out; without a projector or the encoder the window says why
  there are none. For Qwen3.8-Flash-Next, download Lamina's Q8_0 projector into the model's folder:
  `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` (0.6 GB, ISTA-DASLab's BF16 one in Q8_0), in
  [eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP) beside the
  draft layer. A loan for it is 0.7 GB where the BF16 one's is 1.0, and the CPU encodes a picture with it in ~20% less
  time than with the BF16 one and 280 MiB less RAM, with the same answers.
- **The expert profile**, Qwen3.8-Flash-Next's, built into the programs (`--expert-profile builtin`, the engine's
  default under `--serve`).
- **What a run writes**, beside the server: the engine's log (`<model>.log`) and what the run learned about the
  experts (`<model>-learned.bin`, [below](#the-config)), which the next start begins from.

The engine also runs Flash-Next's other GGUF files, most of unsloth's quants and
[Agention's Gyro-L](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) among them. Of unsloth's Dynamic
3.1 quants it refuses UD-IQ1_S (a layer with its gate and up in two formats) and BF16, saying so at load. A quant's
n-gram table can be one of unsloth's engram tables (BF16, Q8_0, Q5_1 or IQ4_NL): `--ple-gguf <the table's file>`, on
the command line or in a config's `args` (the quant's own table shard then need not be downloaded, as with llama.cpp's
`--ple`), or the file renamed over the quant's table shard as unsloth's README says. Of unsloth's Qwen4-35B-A3B quants
it reads all but BF16 (its experts in BF16).

**The draft layer.** `download-draft-layer.bat FOLDER` (`./download-draft-layer.sh FOLDER` on Linux; a release's archive
has its platform's script beside the programs) downloads `Lamina-Qwen3.8-Flash-Next-MTP.gguf` from
[eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP) into a folder,
at a pinned revision, checked by its SHA-256 and a broken download resumed. A config whose `args` name no `drafter`
takes `Lamina-Qwen3.8-Flash-Next-MTP.gguf` from beside the model, else from beside the server, else one of unsloth's
[MTP heads](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/MTP) beside the model (below), and the
server's window says which; elsewhere the `args` name it: `"drafter": "<folder>/Lamina-Qwen3.8-Flash-Next-MTP.gguf"` (`"mtp"`, its
earlier name, still works: `--drafter` is every model's drafter file, `--mtp`, `--dspark` and `--dfly` its earlier names
on every path, and a model refuses another model's drafter by name, as it does a drafter of a kind no model here
runs, such as DFlash). A folder of the layer's earlier layout
(`dense.txt`, `dense.bin`, `experts.bin`, `draft_vocab.bin`), as earlier versions downloaded it to `mtp/rt-distilled`,
still works as `--drafter`. A named file or folder that is not there gives way to an MTP head beside the model.
Flash-Next's server starts without the layer too, when neither is found, and warns in its window with the script's
command. It then generates a token a verify window, or
prompt lookup's drafts (`--spec-lookup`). On the development PC, new text came at 44-61% of IQ3_S's speed with the layer
and 50-68% of UD-Q4_K_XL's, an edit that quotes its prompt at 92-96%. The layer's file holds its draft vocabulary, the
40,525 tokens it proposes from; `tools/mtp_rt.py --gguf <the file> --draft-vocab <ids> --out <new file>` writes one over
another (`data/draft_vocab_fr.bin`, `draft_vocab_cyrillic.bin`, `tools/draft_vocab.py`).

**unsloth's MTP heads.** `--drafter` also reads each of unsloth's six `mtp-Qwen3.8-Flash-Next-*.gguf` (BF16, Q8_0 and
Q4_K_M, `shared-` or self-contained): the model's MTP layer as Qwen trained it, without the further training of
Lamina's layer. Its projections are kept in Q8_0 and its experts as stored (BF16 ones in Q8_0); it drafts through the
model's own head over the whole vocabulary, so a self-contained file's copies of the embedding and the head are not
read, and the output head stays whole on the main GPU (`--head-split` has no effect then). Of several beside the model
the server takes the one that needs the least VRAM: a Q4_K_M head takes 2.1 GiB, the Q8_0 and BF16 ones 2.9 GiB,
Lamina's layer 1.1 GiB. The server looks beside the model only, not in a folder inside it: put the file from the
repository's `MTP/` folder next to the model's files. On the development PC the Q4_K_M head generated 9-18% slower than
Lamina's layer on fixed text (UD-Q4_K_XL: code 167 against 186 tokens/s, thinking 115 against 141, after a 16K-token
prompt 140 against 172; IQ3_S code 237 against 261), and the Q8_0 and BF16 heads no faster than the Q4_K_M one.

Every key of a config is an option of the command line too ([PARAMETERS.md](PARAMETERS.md#how-options-are-given)), and a value given there
takes the place of the config file's, the file's that of the preset: `lamina serve -m MODEL.gguf --port 8090
--temperature 0.6`. A config file can be as short as `{"model": "D:/Models/x.gguf", "port": 8090}`: without `"args"`
the server builds the rest from the model's preset, as with `-m`, and the file's keys take the place of the preset's;
a config with `"args"` (an empty `{}` too) stays as it is, its `"model"` (or `-m`) naming the file. `"args"` holds the
engine's options that differ from its defaults, as an object of the options without their dashes (`"kv": "k8v4"`, a
switch `true` or `false`: `"kv-grow": false` is `--no-kv-grow`, a list for several values:
`"control-vector-layer-range": [4, 44]`) or as a list of words (`"--kv", "k8v4"`). What a run writes (the log, the
learned profile) goes beside that config file. An engine option on the command line, with the values after it, takes
the place of the preset's or the config's: `lamina serve -m MODEL.gguf --max-context 65536 --kv q4_0`. The engine's own
parser reads those options first, for the model's family, and the server stops on one it does not take ("unknown
argument: ...", a value out of range); `--native`, `--serve` and `--vision` are the server's to set (the model is
`"model"`, the pictures the `vision` section). `lamina write-config NEW.json --config OLD.json` writes an
earlier config in this form: its GPUs as cards (the main GPU's and the per-tier flags as their settings, into `"gpu"`'s
own cards too), the other deprecated options renamed, its options at the engine's default and `lib_dirs` left out,
`"args"` an object. Two keep their GPU flags, as the engine still reads them: a `"gpu"` of numbers (the cards the
engine sees) and an `auto` card a flag would give a setting.

`lamina write-config FILE` writes the config the rest of its command line runs to FILE (the preset's, the config
file's and the command line's settings in one); `lamina serve --config FILE` then runs it, and the web app's Model
settings card saves into it (a server started with `-m` alone has no file: the card's changes last until it stops). The
log and the learned profile then go beside FILE. An earlier FILE is kept as `FILE.bak`, and its keys outside the preset
(an `api_key`, an `images` section) carry over.

`lamina check` says what this PC has (the CPU, the RAM, the GPUs) and, with `-m` or `--config`, the model's file, the
preset, the GPUs it runs on, the RAM its experts take, the draft layer, the pictures, the port and the engine's options,
then whether it would start; it loads nothing and exits with 1 when the model would not start (no usable GPU, too
little RAM, a file the engine does not read, a missing encoder or projector). Whether the engine reads the file is
decided as its load decides it, from the files' headers: the architecture and the shapes its kernels are built for,
every tensor its path reads, each one's format (an expert format no kernel computes, a layer whose gate and up differ),
the shards; the engine's start makes the same check first, in the same words.

### A model at a URL

`lamina check -m URL` says the same of a model before it is downloaded: of the files at the URL only their
headers are read (a GGUF's metadata and tensor list, a few MB a file, never its weights), laid out in a temporary folder
as a download keeps them, and checked as a file on disk is.

```
lamina check -m https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF
lamina check -m https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL
lamina check -m https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-IQ4_XS.gguf
```

- **A Hugging Face URL**: a repository's, a folder's in it (`.../tree/REVISION/FOLDER`) or a file's (`.../blob/...`,
  `.../resolve/...`); its files are listed at the revision's commit, which the report names. A file's URL takes its
  split model's other shards, and the files the server would find beside it: projectors, drafters, Hy4-flash's DFly2.
- **Any other URL** is a GGUF file itself (its split model's other shards beside it by name), read from a server that
  answers ranges, or one that does not (the reply is cut where the header ends).
- **One model**: the report a downloaded file gets, with `<download>` for the folder the download keeps its files in,
  and the model's URL. **Several**, or one beside files its report does not take up: a table of the GGUF files, a row
  each by path: what it is, its architecture, its shards and size, whether Lamina reads it and whether a model would
  start on this PC once downloaded. A file is a model; a drafter (one of Lamina's, or another engine's: EAGLE-3,
  DFlash, DFly, a model's MTP head); an image projector; a LoRA adapter (`--lora`, on Qwen3.6-35B-A3B and
  Qwen3.8-27B, checked against a model of its architecture in the table); a control vector (`--control-vector`, on
  Qwen3.8-Flash-Next); an Engram table (a model's per-layer token embeddings alone: Qwen3.8-Flash-Next's PLE table,
  `--ple-gguf`); an importance matrix, a split model's later shard, or a GGUF of no architecture. `--verbose` says
  under each row what the file is and why Lamina does not read it or how it does (a projector: which model it is made
  for, whether it lies beside one). A split model's shard kept under another name (one table for several quants) is
  found by its split keys and read as the shard. A URL of no model exits with 0 when Lamina reads one of its files,
  of models when one can start.
- **A private or gated repository** needs a token: `HF_TOKEN`, else the file `hf auth login` writes (as
  huggingface_hub finds it). It goes to the Hub alone, not to the download host the Hub redirects to. `HF_ENDPOINT`
  names a mirror of the Hub.
- **Not checked from the headers**: a file's values (a weight that is not finite stops the start as it is converted).

`lamina bench` measures the model the way it is used and writes a report to share: `lamina bench -m MODEL.gguf`
(or `--config FILE`) loads it on a port of its own, sends a fixed suite through the server's API, three runs of
each test, and stops: three short questions (decode speed, time to the first token), fresh prompts of ~4K and ~16K
tokens (prompt speed), and a coding agent's session of six turns with four tools (what the conversation cache
reused), 3-10 minutes after loading. Speeds are the engine's own timings, first-token times the client's clock;
thinking is off. The report goes into `bench-results/<date>-community-<GPU>-<model>/` beside the program:
`README.md`, `results.json` with every request, and the engine's log lines, with home folders, user and host names,
private addresses and API keys replaced. `--clients N` adds N requests at once, `--long` a ~32K prompt,
`--compare OLD` puts an earlier report beside this one (`lamina bench --compare OLD NEW`: two reports, nothing run),
and `lamina bench --url http://127.0.0.1:8081` measures a server that runs instead. A Lamina server on the config's
port stops it before anything loads: the two would share the GPUs.

## Release binaries

Each [release](https://github.com/eddoursul/Lamina/releases) has the programs built for Windows and Linux, on x64 and
arm64, one download a platform: `lamina-<version>-bin-<os>-cuda-<x.y>-<cpu>`, the server with the engine, the image
encoder and the CUDA runtime linked in (`lamina`), with the licenses, and the script that downloads
Flash-Next's draft layer (`download-draft-layer.bat`, `.sh` on Linux). It is flat: extract it into a folder, and
`lamina serve -m` runs a model file from there ([above](#a-model-file)). The server is built for RTX 30, 40 and 50
GPUs (compute capability 8.6, 8.9 and 12.x, the GB10's among them, with PTX for newer ones), any x64 CPU with AVX2
(the AVX-512 kernels where the CPU has them) or arm64 CPU with Armv8.2's dot product and FP16 instructions, and a
driver for CUDA 13; on Linux for glibc 2.34 and OpenSSL 3, as Ubuntu 22.04, Debian 12, RHEL 9 (and Rocky Linux,
AlmaLinux), Amazon Linux 2023, openSUSE Leap 15.6 and newer systems have them (the C++ runtime is linked in too).
Other GPUs (an A100's 8.0, a GH200's 9.0) and a native build for the PC's CPU need a build from the source
([above](#building)). The arm64 builds are made and their CPU tests run on each release, not yet run with a GPU.

The releases come from `v*` tags on the `release` branch, which holds the latest released state: a pushed tag runs
`.github/workflows/release.yml`, which builds with `.github/workflows/build.yml` and publishes the release, the tag
being the version the programs report. `build.yml` also builds every push to `main` and every pull request, and runs
the tests that need no GPU. Its steps are `.github/ci.py`'s, which runs on a PC the same way (`toolkit`, `build`,
`test`, `package`).

## The config

A config holds the model, its GPUs, the engine's options and the server's settings; `lamina write-config` writes one
from a preset ([above](#a-model-file)). Its keys:

| Key | |
| --- | --- |
| `model` | the model's GGUF (its first shard) |
| `gpu` | the GPUs as cards in their roles, each with its settings ([below](#the-gpus)) |
| `args` | the engine's options that differ from its defaults, an object (`"kv": "k8v4"`) or a list of words ([PARAMETERS.md](PARAMETERS.md#the-engines-options)) |
| `cwd` | the folder the engine runs in, where the config's relative paths start; a relative one starts from the config file's folder, and without it the config's relative paths start from that folder, wherever the server was started; `lib_dirs`, an earlier version's, is taken and not read |
| `model_name` | the name the API lists |
| `port`, `log` | the server's port; the engine's log file |
| `sampling` | the defaults for requests that send no sampling fields ([USING.md](USING.md#sampling)) |
| `vision` | the image encoder's files and settings: the projector (`mmproj`; `model` is taken and not read), `threads` (the CPU path's; default a physical core each, at most 16), or `gpu` (`true`, or the card it runs on, named as in `"gpu"`) and `cuda_device` (that card by its UUID: the server does not start when that card is not there; without one the server picks a card as `--vision-gpu` does), `lend` (on a GPU: `true` has the encoder hold no VRAM between pictures and borrow the engine's on its card for each new one ([above](#a-model-file) says what each engine lends; without `cuda_device` that card is the engine's main one; the examples set `gpu` and `lend`), `q8` (a Q8_0 projector on a GPU: `mmq`, the default, multiplies its blocks as llama.cpp does, `fp16` its values as FP16, nearer the unquantized projector's embeddings; the answers measured the same), `ffmpeg` and `ffprobe` (the programs that read videos), `video_max` and `temp_dir` (a video URL's limit, and the folder its download is streamed into instead of RAM, with the other temporary files), `cache_dir` and `cache_dir_max_size` (the folder that keeps uploads and downloads by their hash across restarts, and its size: [PARAMETERS.md](PARAMETERS.md#vision)). The encoder is a part of the server |
| `expert_profile_save`, `expert_profile_save_every` | what the run learned about the experts (below) |

The server's other keys (the network, API keys, idle unload, MCP servers, image generation):
[PARAMETERS.md](PARAMETERS.md#the-servers-options).

**The learned expert profile.** The GPUs' expert caches start from a ranking of the experts by how often the model
routes to them (`data/expert-profiles`: one a model, built into the programs). With `expert_profile_save`, the engine
also counts this PC's routing and writes a profile (`<model>-learned.bin` beside the config file, beside the server
with `-m` alone) at exit, on Ctrl+C and between requests at most once a minute (`expert_profile_save_every`); the
next start fills the caches from it. It ranks the experts by this PC's routing and the profile it started from at
equal weight. On the
development PC, after a session of code and reasoning requests, a round of fixed text took 9-14% less time on code, -3.8
to +0.9% on thinking and edits. Remove both keys to start from the shipped profile every time.

## The GPUs

A config's `"gpu"` names the GPUs in their roles, each with its own settings: the first card runs the model, the others
hold experts as tiers, in their order (up to three). On the command line `--gpu`, again for each card, its settings
after its name:

```
"gpu": ["GPU-75af3083", "RTX 5070 Ti", {"id": "GPU-f26e9ba6", "clocks": "1395-2100/9751", "sleep": "55us"}]
--gpu GPU-75af3083 --gpu "RTX 5070 Ti" --gpu GPU-f26e9ba6,clocks=1395-2100/9751,sleep=55us
```

A card is named by its name or a part only its name has (`"RTX 3090"`), its UUID or the start of it (`nvidia-smi -L`
lists them), its PCI bus id, or its number as `nvidia-smi` numbers the GPUs (a number moves when a card is added).

**The first card runs the model.** It may drive the display: what other programs draw or compute there takes its
share of the card's time (on the development PC's RTX 5070 Ti, Flash-Next generated as fast beside the desktop and a
video, and at 43 instead of 112 tokens/s beside a WebGL page drawing at full speed). Under Windows every program sees
the card's whole VRAM, and when together they need more than it has, Windows moves some of it to system RAM, the
engine's too, and generation slows to stalls of seconds. Flash-Next's and Qwen4's expert cache (with `--kv-grow`, the
default) gives its VRAM back meanwhile, by what Windows' budget for the engine falls short and 1 GiB more, and takes
it back a few seconds after the other programs free it, refilled with the hottest experts; the log names each.
Generation may stay ~25% slower for half a minute after that: what Windows moved out before the budget could tell,
it brings back late. For the other models
the card's `reserve=` has to hold what else runs there. It leaves 700 MiB of its VRAM free (1.5 GiB where the desktop or another graphics program
draws on it, or where NVML cannot say) and fills the rest with experts.

**The cards after it are expert tiers**; `auto` after the first (the examples' setting) makes every other GPU one, the
fastest link first: a short copy test measures each GPU's rate from the host at the first start after a boot (kept
until the next one in the user's cache folder, `gpu-links.txt` beside the peer checks: delete it to measure again),
and the log shows it. Each tier holds the next experts of the profile and of the conversation and computes them beside
the CPU; the first one also computes the experts of a prompt that the main GPU lacks and part of the output head. A
tier may drive the display: one that does keeps 2 GiB free, a headless one 512 MiB. Only the first tier takes part in
prompts (and the second with `--prompt-tiers 2`). The others help generation, where an expert crosses the link once
and stays, so a GPU on a slow link (an x1 or x4 slot) still pays as a later tier. Such a tier gets only short pieces
of work, and Windows' driver lowers its clocks between them until its results come late: its `clocks` lock them while
the engine generates (Linux's driver keeps a working card's clocks up by itself).

A card's settings (`cache=`, `reserve=`, `vram-only=`, `prefetch=`, `clocks=`, `sleep=`, Inkling 2 Mini's `layers=`),
each optional, and what each trades: [PARAMETERS.md](PARAMETERS.md#gpus). `"gpu"` as numbers alone (`[0, 1]`,
`--gpu 0,1`) keeps its earlier meaning: the cards the engine sees, the first its main one. An earlier config's
`--main-gpu`, `--second-gpu` and per-tier lists (`--second-gpu-clocks 0,1395-2100/9751`: a value per tier in their
order) still work, deprecated (`lamina serve --help` lists them), a card's own setting winning over them; of `--gpu`,
`--main-gpu` and `--second-gpu` the later takes the earlier's place (`--second-gpu -1` after a config's cards: no tiers).
lamina names the deprecated options a start uses in its window, each with what takes its place (an earlier
config's `--native` in its `"args"`, in place of `"model"`, too).

**Each GPU is checked** before the engine uses it: one older than the RTX 30 series (compute capability below 8.0), or
one the programs have no kernels for, stops the start as the main GPU and is left out as a tier or a layer split's GPU,
the log saying why. A build from the source is for this PC's GPUs: after a card is added, build again. The releases'
programs run on the RTX 30, 40 and 50 series.

### The GPUs' peer access

Where two cards copy between them, CUDA may give them peer access: NVLink pairs, workstation and data-center cards,
and under Linux GeForce cards with a P2P-enabled open kernel module and the IOMMU in passthrough (`iommu=pt`;
Windows' drivers give GeForce cards none). A card's context is given the other's memory, one side or both, and the
driver makes a copy between them with the card that has it (the sender where both do); where neither has it, the
driver stages each copy through host memory. Which card makes them matters: on the development PC an RTX 3090 behind
the chipset took another card's stores at 2 GB/s and its loads at 1.4, a third and a fifth of the staging's rate,
while its own copies ran at its link's 6.4-6.6.

`"p2p"` (`--p2p`) sets it per pair:

```
"p2p": "auto"
"p2p": {"GPU-f26e9ba6+*": "GPU-f26e9ba6", "RTX 5070 Ti+GPU-75af3083": "both", "*": "auto"}
--p2p "GPU-f26e9ba6+*=GPU-f26e9ba6,*=auto"
```

- `auto`, the default: the start checks the pair's copies in a process of its own - each setting's copies checked
  word for word both ways and timed at 64 KiB and 32 MiB against the staging - and keeps the fastest that is no slower
  at either size, the result kept for the boot (in the user's cache folder: `~/.cache/lamina/peer-links.txt`,
  `%LOCALAPPDATA%\lamina\peer-links.txt`). A check that fails, or copies that come back wrong (the IOMMU translating
  them), leave the pair to the staging, with a line at the start.
- `off`: every copy through host memory.
- Rules name pairs, `CARD+CARD=MODE`, the first that names a pair deciding it (a pair none names: `auto`), `*` any
  card, a card named as in `"gpu"`. MODE: `auto`, `off`, `both` (each context given the other's memory: the sender
  makes each copy), or one of the pair's cards: its context alone is given the other's memory, so it makes every copy
  between them, both ways (the card behind a chipset above).

The log says each pair's setting with its times (`GPU 1 and GPU 0: peer copies made by GPU 0 ...`); `lamina check`
lists every two of the PC's cards as `auto` finds them. CUDA's virtual memory - the expert cache and the K/V with
`--kv-grow`, Inkling 2's cells, Hy4-flash's slots - takes no peer access from the pair's setting: the engine gives each
of its ranges to the cards whose contexts have that card's memory as it maps them (without it the driver stages a copy
from the range through host memory, and a kernel of the other card cannot read it). The paths that take it:

- Qwen3.6 and Qwen3.8-27B: the layer split's hand-offs, peer copies.
- Qwen3.8-Flash-Next: a GPU tier whose kernels reach the main GPU's memory stores its rows of a verify window there
  itself, and the main GPU copies none from host memory (on the development PC the 5070 Ti and the other RTX 3090:
  generation 3.4% faster with the caches fixed, the same arithmetic); a prompt's share of the experts on another GPU
  takes its input from the main GPU's rows and puts its sums back there by peer copies, each way on a stream of its
  own; `--prompt-split`'s copies of the stages' weights and cells, peer copies without the pinned staging buffer, and
  a stage takes a chunk's residual from the stage before's own rows, no pinned buffer between them; the split output
  head's second GPU reads the head's input from the main GPU's rows.
- Hy4-flash: a GPU tier whose kernels reach the main GPU's memory stores its rows of a layer there itself, and the
  merge takes none of them from host memory.
- Inkling 2 Mini: the layer split's crossings, the card with the access reaching across with the kernels that pack
  and unpack the rows (a token's) or copying a chunk's rows, no pinned memory between the cards; the cell cards take
  a token's queries from the card whose cells they score and put their sums back there by peer copies.

## Engine options

The engine's defaults are the examples' values: a config's `args` holds what differs. Every option, its default and
what it trades: [PARAMETERS.md](PARAMETERS.md) (`lamina serve --help` in short). The options off by default, and the
cards' `clocks` and `sleep`, are measured on the development PC in [examples/](../examples/README.md); measure them on
yours before keeping them.

## Control vectors

A control vector in llama.cpp's format (a GGUF of `direction.<layer>` tensors, `general.architecture`
`controlvector`) steers Qwen3.8-Flash-Next, or Qwen4-35B-A3B (a vector of its width, 2048 values a layer), at every
token: after each layer of `--control-vector-layer-range A B` (default 1 to the last, 47 or 39, inclusive), on every
hyper-connection stream h, as llama.cpp applies it with `build_cvec`:

| `--cvec-mode` | |
| --- | --- |
| `add` (the default, llama.cpp's) | h + S d |
| `project` (the [cvec-hooks](https://github.com/Cudila/llama.cpp/tree/cvec-hooks) fork's, which Strata applies) | h - \|S d\| (h . v) v, v = d / \|d\|: a unit direction at S 1 is removed |

`--control-vector-scaled FILE:S` takes a file at scale S (`--control-vector FILE`: 1); several files add up per layer,
and `--cvec-dir single:L` (project) applies layer L's direction in every layer of the range.

**The refusal direction of huihui-ai's abliterated releases**,
[Huihui-Qwen3.8-Flash-Next-refusal-direction-r-v2.gguf](https://huggingface.co/Pragmatism0220/Huihui-v2-Qwen3.8-Flash-Next-GSQ-RCO-Strata-abliterated-direction-GGUF),
takes out at runtime, from any quant of the base model, the direction their weights edit (their v1 removes it from what
each layer writes, v2 inverts it at 1.78 times that). In a config's `args`, as Strata's speed projection applied its
own vector:

```
"control-vector-scaled": "<folder>/Huihui-Qwen3.8-Flash-Next-refusal-direction-r-v2.gguf:1.0",
"control-vector-layer-range": [4, 44], "cvec-mode": "project"
```

On the development PC, IQ3_S declined none of eight requests that it declined every one of without it, and began four
harmless answers word for word the same. That removes a safety behaviour: what the model writes with it is yours to
answer for. On ordinary text it moves the next-token distributions about as much as rounding does. Generation is
0.2-1% slower, a long prompt 0.4% (the prompt path applies the vector in the pass that writes the layer's output).
The vector holds for every request of the process: Strata's per-request switch is not there.

## Qwen3.6-35B-A3B and Qwen3.8-27B

The engine runs Qwen3.6-35B-A3B (GGUF architecture `qwen35moe`) and Qwen3.8-27B (`qwen35`, a dense model of the same
family) on a path of its own (`src/qwen35`): the engine switches to it from the model file's header, so their configs
name the file with `"model"` like the others. It reads the GGUF as it is (no expert profile; the drafts come from the
file's own MTP block). K and V are fp16 (~22 KB a cell for Qwen3.6, ~68 KB for the 27B), or with `--kv q8_0` 8 bits
in llama.cpp's q8_0 rounding, about half: the 27B's full 262,144 cells then take ~9 GiB.

The drafts: `--drafts-per-step N` at most a step (an earlier config's `--mtp N`, a number, is taken as it, with a
warning; a drafter file, `--drafter FILE`, is ignored: these models draft with their files' own MTP block);
`--spec-min-p P` ends a step's drafts before one whose joint probability with the drafts before it, under the draft
head, is below P; `--draft-vocab N` lets the draft head score only the first N token ids (a draft outside them is a
rejected draft, nothing else). The 27B's example takes 7, 0.3 and 65,536: up to 8 tokens a step on text that repeats
its prompt, fewer where the drafts are unsure. A file without the block (a model converted without it, as a merged
fine-tune often is: no `nextn_predict_layers` in its header) runs too, a token a step; `lamina check` says which.

With more cards than one in `"gpu"` (named as above, or `auto` after the first: every other GPU in CUDA's order; the
examples have the main GPU, then `auto`) the path splits the layers over the fewest of those GPUs, in order, that hold
the whole model (their settings are the Flash-Next path's: this one sizes its own):
each takes the layers that fit beside their K/V and its buffers, the last the rest with the output head and the MTP
block, and each pass hands its activations from one GPU to the next. `--layer-split N,N,..` sets each GPU's layer
count. A hand-off is a copy between the cards, a peer copy where `"p2p"` gives the pair peer access ([The GPUs'
peer access](#the-gpus-peer-access)). A prompt of several chunks (`--prefill`: 2,048 tokens with a split; 1,536 on
the development PC's RTX 5070 Ti and RTX 3090, 2.8% sooner there, the same over two RTX 3090s) runs on the GPUs at
once: the first takes the next chunk while the second runs this one. Split, every Qwen3.6 expert is in VRAM and
none takes RAM: on the
development PC, over the RTX 3090 and the RTX 5070 Ti (~4.7 GiB on the second), it generates 1.6-1.7x as fast and
reads prompts 1.9-3.3x as fast as on the 3090 alone ([COMPARISON.md](COMPARISON.md#qwen36-35b-a3b)). Where no split
holds every expert, or on one GPU, the main GPU keeps the experts that fit in its VRAM and the CPU computes the rest:
on a 24 GB GPU 212 of 256 a layer at the example's 65,536 cells, every one at 8,192 (`--context` sets another).
Qwen3.8-27B's example takes the longest context its GPUs hold (`--max-context auto`), split over the fewest that
hold the most: its full 262,144 cells with K and V in q8_0 take ~36 GB of VRAM (on the development PC the 5070 Ti first with 25 layers, then the 3090 with 39 and the head:
[COMPARISON.md](COMPARISON.md#qwen38-27b)).

The prompt cache is Flash-Next's, with its options ([PARAMETERS.md](PARAMETERS.md#the-prompt-cache)): checkpoints of the recurrent
state (64 MiB each for Qwen3.6, 151 MiB for the 27B) and conversations parked in RAM with their K and V; the same
request again reads nothing. Not on this
path yet: the GPU tiers. The config's `parallel` (batch slots) runs on one GPU: each of its sessions
holds a conversation with checkpoints of its own, a request runs in the session that holds its conversation, and
the conversations the sessions do not hold are parked in RAM (`--prompt-cache 0`: each slot keeps its conversation
and continues it only when the request extends it).

## Inkling 2 Mini

The engine runs Thinking Machines Lab's Inkling 2 Mini (GGUF architectures `inkling2_loop`, mainline llama.cpp's
layout and unsloth's files since 2026-11-23, and `inkling2`, unsloth's first layout of the same tensors, now its
`Old_Support/*.gguf_file`) on a
path of its own (`src/inkling2`): the engine switches to it from the model file's header. Every quant of unsloth's
repository runs, from UD-IQ1_S (7.2 GiB) to UD-Q8_K_XL (21.3 GiB), and so do Lucebox's Inkling-2-Mini-Fast files
(IQ4_NL 16.4 GiB, IQ4_NL-16GB 14.0, UD-Q8_K_XL 21.3: the model with its attention's output projections tuned
for shorter thinking, the rest its own tensors); `lamina check -m FILE` says whether a
card holds one and how much context is left beside it. The model is 24 layers of which 12 run three times a token, 128 experts
a layer with 8 used; five layers of six attend their last 1,024 tokens and the sixth every token, so K and V are kept
whole for 8 of the 48 layer applications: 32.0 KiB a token in FP16, 17.0 with `--kv q8_0`.

It runs on one GPU, which holds the whole file (the experts in the file's own formats: NVFP4 in most layers of
unsloth's quants) beside the K and V; the embedding table stays in RAM (~0.5 GB). A config's later `"gpu"` cards
hold the K and V the first has no VRAM for (`--cell-gpus`): its oldest cells move to them as a conversation grows,
each card scores its cells for every token, and the context is what the cards hold together, up to the model's
1,048,576 tokens. A card's `clocks=` locks its clocks while it holds cells and a request runs (a card that idles
between its scans answers late; the lock needs administrator rights), and its `reserve=SIZE` is the VRAM it leaves
free (700 MiB, or 1,536 where the desktop draws on it). `lamina check` says what each card holds: the
model and K and V of how many tokens, in FP16 and in q8_0. Where no card holds the model, one later card can run a
run of its layers instead - `layers=A-B` (`{"id": "RTX 3060", "layers": "6-17"}`): the layers' weights and their
part of the context are on it, and the answers are one card's to the bit. The run holds the layers that repeat
(Inkling 2 Mini: 6-17, half of the weights) all or not at all, and leaves the first and the last layer on the
first card. Those layers are three quarters of a token's work: the faster card runs them best (an RTX 3090 with
them on an RTX 5070 Ti generates 15-25% faster than the 3090 alone), and a prompt is read on the two cards at
once (30-50% faster there; two cards on slow links gain less). `"layer-split-back": N` gives the loop's last N
applications back to the first card (with their layers' weights a second time there): where the later card is the
slower one, both prompts and generation gain; where the first card is (an RTX 3090 before an RTX 5070 Ti), prompts
of 21K-86K tokens gain 20-28% at N = 8 and an agent's session loses 11%. The two hold the cells of as many tokens as
the fuller one has room for beside its layers, the other holds older cells in what it has free, and cards after
the two hold more, as without a split. Both cards take `clocks=` here (each works a part of a token and clocks down in the
other's: an RTX 5070 Ti left to the driver ran at 2,150 or at 2,900 MHz, 5-8% apart in speed -
`clocks=2900-3090/0` holds it), the later one `reserve=`. The first card's `clocks=` locks it while a request
runs in any layout: a card that waits for the CPU's experts is left at one clock or the other too. Without
`layers=` the engine does this by itself where the first card would keep under 80% of the experts, on the card
after it with the fastest link of those that then hold their shares (two 12 GB cards: all the experts on cards
instead of a third of them in RAM); `--layer-split 0` keeps the experts in RAM. Where experts stay in RAM, a later card with `cache=`
(`{"id": "RTX 3060", "cache": "auto"}`, `--expert-gpu`) holds a copy of all of them and computes a token's entries of
those the first card lacks in place of the CPU (it takes all or none: the start says when it lacks the room) - with
drafts 28-42% faster on an RTX 3090 that holds 6 of the 13 GiB of experts. Its options (`--kv fp16|q8_0`,
`--max-context`, `--no-kv-grow` and the others Inkling 2 takes): [PARAMETERS.md](PARAMETERS.md#the-engines-options).

A card smaller than the file, or than the file and the least context beside it (32,768 tokens, 16,384 where cards
after it hold K and V; a set `--max-context` where none does), runs it with the experts in RAM (UD-IQ4_XS: 13.1 GiB, pinned;
what the RAM has no room for above `--ram-reserve-mib` stays on the card alone, and a start that finds room in
neither is refused with the numbers). The card has the experts used most, in the VRAM its K and V leave: filled at
the start by a ranking (the one built into the programs; `--expert-profile FILE` another), they give way as a
conversation grows and come back after it. The CPU computes the experts a token routes that the card lacks
(`--cpu-threads N`: its pool's threads, a worker a core by default), so the speed follows their share: 2-5% of them
on a 16 GB card with UD-IQ4_XS (an RTX 5070 Ti: 140-300 tok/s through the API, llama.cpp 21), 11-21% with 6 GiB of
experts on the card (106 tok/s in an agent's session where the whole model on an RTX 3090 gives 171). A prompt's
chunk sends the RAM experts it routes to the card - the next layer application's while the card computes the
current one's, as many as the card's link carries meanwhile: a prompt is read at the card's own speed on a fast
link (PCIe 4.0 or 5.0 x16), at a third of it on four lanes with 6 GiB of experts on the card. Which experts
are on the card follows the conversation, and `--expert-profile-save FILE` (the config's `expert_profile_save`,
which `-m` sets; `--expert-profile-save-every MIN`, 1) keeps the ranking a run's routing makes for the next start.
`--expert-cache SIZE` (the first card's `cache=SIZE`: `6G`) caps the experts' VRAM. With experts in RAM a request
sent again may write another text: which experts the CPU computes follows the routing counted so far.

Drafts: a generated token is a window of rows through the model, the last token and up to 7 drafts after it; a draft
stays while it is the token the request's sampler picks (the sampler runs on the GPU, a row's draw by its token's
position), and a window's rows leave what a row at a time leaves, to the bit, up to 5 rows (from 6 its Q8_0 products
take the int8 tensor cores and round apart: a greedy text with drafts may part from the one without at a near tie;
`LAMINA_INK_MMA=0`: every window to the bit). The drafts are the tokens that followed the text's last 16 tokens or more
where they occurred before (`--spec-lookup N`, prompt lookup; 0: none), else those of the model's block drafter, DSpark:
`lamina` takes the smallest `dspark-*.gguf` beside the model, else in its `dspark/` folder (unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf`; either of its layouts, mainline llama.cpp's or unsloth's first), else the
checkpoint's own `mtp.safetensors` beside it (Thinking Machines' file, the same weights in BF16, which Lucebox's files
come with: its matrices made Q8_0 as it loads, the GGUF's bytes), `--drafter FILE` names one (`--dspark FILE`, its
earlier name), `--drafts-per-step 0` runs without (N: its drafts a window at most, 7). Its drafts go on while their
joint probability under its head stays at `--spec-min-p` (0.5). It takes 0.40 GiB of VRAM for its weights and ~0.8 GiB
for its context cells (made from the model's own states of every position; `--dspark-reach N`: those its layer without a
window keeps - 131,072, 4.5 KiB each, 32,768 with experts in RAM and no more than a context set lower) and buffers, and
is left out where the card alone holds the context and would hold under 32,768 tokens beside it. UD-IQ4_XS on an RTX
3090: 119-123 tok/s without drafts, 152 after a short prompt, 190 thinking, 356 where the answer quotes its prompt.

A prompt is read in chunks of `--prefill N` rows (1,024; their buffers take ~0.8 GiB of VRAM; 0: 8 rows at a time
through the generation's kernels), which grow to `--prefill-max N` rows (4,096: 2.3 GiB more, 14% faster at 21K
tokens) for a long prompt while the card's free VRAM holds the larger buffers beside the context's cells, and are
back after the request. With experts in RAM the larger buffers take the VRAM of the experts used least for a part
of two such chunks or more, and those experts are back on the card before the first token after it (an RTX 5070 Ti
alone: 11% faster at 21K tokens, 23% at 86K). Where the card alone holds the context and would hold under 32,768 tokens (or
under `--max-context`) beside those buffers, the rows are halved until it does, down to 128 (a line says so: the
21.3 GiB UD-Q8_K_XL on a 24 GB card). On an RTX 50 a chunk's expert products run on the card's FP4 tensor cores, as
llama.cpp's do. The prompt cache keeps conversations as on the other paths
([PARAMETERS.md](PARAMETERS.md#the-prompt-cache)):
a checkpoint holds the window layers' last cells and the convolutions' state (169 MiB in FP16, 92 in q8_0) and
leaves through an image of that size in VRAM; a conversation another request replaces is parked with its K and V -
which stay on the cards in address ranges of their own (up to three conversations beside the live one), neither
copied nor moved, and go to RAM only when the cards need the VRAM: two conversations in turns switch in the time
of their state images, a few tens of ms, where the way to RAM and back takes 0.5 s (two long ones on cards with a
cell card beside them too, after their first turns; `--park-vram 0`: in RAM at once).

Its chat form is its own: a reply is blocks of thinking, text and tool calls between special tokens, a call's
arguments JSON. The server reads them as such (a call's arguments are streamed as the model writes them) and writes
the server's own forms for it (a forced call's opening, the close of thinking at a budget). `reasoning_effort`
none, low, medium and high are the template's levels 0, 0.2, 0.7 and 0.9; at none the model still writes a short
thinking block, which comes as reasoning. The preset samples at temperature 1.0 over the 64 likeliest tokens (the
model card: the plain distribution). Pictures: the repository's `mmproj-F32.gguf` beside the model (`-m` finds it;
a config's `vision` section names it). Its processor does not resize: a picture is a token a patch of 40 x 40 px, its
sides padded to whole patches, up to 4,096 tokens (the section's `max_tokens`; one past the limit is resized to fit):
a 2,560 x 1,440 screenshot is 2,304 tokens, encoded in 0.5-0.6 s on an RTX 3090 (0.9 GB of VRAM while it works: the
projector's F32 matrices are FP16 on the card).

## Gemma 4

The engine runs Google's Gemma 4 (GGUF architecture `gemma4`), its E2B, E4B, 12B, 26B-A4B and 31B, on a path of its
own (`src/gemma4`): the engine switches to it from the model file's header. unsloth's QAT files run (UD-Q4_K_XL, Q4_0
throughout: 2.4, 3.9, 6.2, 13.3 and 16.1 GiB), and the files of their 12B, 26B-A4B and 31B repositories: the K-quants
and i-quants, Q4_0, Q4_1 and Q8_0, the UD files' F16 and BF16 layers, the 26B-A4B's MXFP4 experts (MXFP4_MOE) and the
BF16 files (F16 and BF16 matrices and BF16 experts read float activations, as llama.cpp's). Google's own GGUFs run too
(`google/gemma-4-<size>-it-qat-q4_0-gguf`: QAT Q4_0 with a Q6_K embedding, their projectors named `*-mmproj.gguf`);
they come without a drafter, and the one in unsloth's QAT repository of the size pairs with them (`--drafter`: on the
12B as many drafts a pass as on unsloth's file). A model one GPU holds runs on it, the config's first card; one it does
not hold has its layers split over the fewest of the config's cards that hold them at a context of 32,768 cells
(`--max-context N` another; the preset's cards: an RTX 3090, then `auto`, every other GPU), each card's share in
proportion to its free VRAM, the last with the embedding, the head and the drafter; a forward's rows go from card to
card (`--layer-split N,N` sets the layers each takes). A split gives one card's numbers; spread so, the 31B's Q8_0 over
three cards decoded 14% faster than with each card filled in turn. E2B's and E4B's per-layer inputs' table (1.2 and
1.5 GiB; Google's, in Q6_K, 1.8 and 2.2) stays in pinned RAM, a row a token read across the bus, as fast as from VRAM,
and their layers on one card. Five layers of six attend their last 1,024 tokens and the
sixth every token (E2B: four of five, E4B five of six, over 512 tokens), so K and V are kept whole for those alone;
E2B's and E4B's later layers read the K and V of the last layers before them: 6 KiB a token on E2B, 16 on E4B and the
12B, 20 on the 26B-A4B, 80 on the 31B, in FP16. The context is what the card's VRAM holds above its reserve beside the
model, up to the trained 262,144 tokens (E2B's and E4B's 131,072; `--max-context N` sets fewer): on a 24 GB card every
size but the 31B holds all of it, the 31B ~55,000; `lamina check` says how much fits.

A prompt is read in chunks of 1,024 rows that grow to 4,096 where the card holds the whole context beside their
buffers (the 12B and the 26B-A4B on a 24 GB card: a 78K-token prompt 9% and 27% faster; `--prefill N` fixes N), the
matrix products on llama.cpp's MMQ (the int8 tensor cores), the attention on the FP16 tensor cores; the generation's attention reads the full layers' cells on the tensor
cores too, split over chunks of cells (flash-decoding). Drafts come from the model's MTP drafter, unsloth's
`mtp-*.gguf` beside the model (the smallest made for the model's width: Q4_0, ~0.25 GiB, E2B's and E4B's 0.06;
`--drafter FILE` names another): it drafts from the model's own states, up to 3 tokens a step (`--drafts-per-step N`, 0-7; 3 was the
fastest on each size), and a step's last token and drafts go through the model in one window, which keeps the drafts
the model itself picks. The prompt cache keeps conversations as on the other paths, with a checkpoint (the window
layers' last cells) at each 8,192 cells of a read ([PARAMETERS.md](PARAMETERS.md#the-prompt-cache)).

Its chat form is its own: the server reads its thinking channel as reasoning and its calls (their arguments in
Gemma's own notation) as tool calls, and writes its tool results. Thinking is on unless a request turns it off
(`enable_thinking: false`, `reasoning_effort` none); the template has no levels of effort. The preset samples at
temperature 1.0 over the 64 likeliest tokens, top-p 0.95 (the model card).

Pictures: the repository's `mmproj-F16.gguf` beside the model (or its BF16 or F32 file; `-m` takes the smallest).
The model's processor sizes a picture: 70 to 280 tokens of 48 x 48 px (the section's `max_tokens`: up to the 1,120 it
was trained with; a picture's rows go in one prompt chunk, so more than the chunk's rows need `--prefill` as large),
the picture resized to fit. Its rows see each other in the window layers (E2B's and E4B's: causal), as llama.cpp runs
them; E2B's and E4B's encoders clamp their products' inputs and outputs to the file's limits, as mtmd does. The
encoder's rows equal mtmd's on the CPU and stand within 1% of them on a GPU (0.15 s for 260 tokens on an RTX 3090). The engine
lends the encoder no VRAM: the encoder keeps its own (~1.1 GiB), which on the main GPU leaves the 31B ~15,000 tokens
less context (`--vision-cuda-device` puts it on another card). Videos are not read.

## Updating

`git pull` and the build again update a clone's programs; the configs and the model files stay where they are. With
release binaries, extract the new release's archives over the old ones.

**A clone an earlier version's setup made.** `setup.bat` and `setup.sh` are gone. Their `--update` pulls, then stops
at the `setup.py` it runs after the pull ("can't open file '...setup.py'", on Windows also "The batch file cannot be
found"): the pull went through, and nothing is built. `build.bat` (`./build.sh`) builds the programs into the same
`build/`, where the `run-<model>.bat` (`.sh`) and `lamina-<model>.json` setup wrote run them as before. The configs
need no change: their `vision` section's `exe`, which named setup's encoder in `build-vision/bin` or
`build-vision-cuda/bin`, is not read (the encoder is a part of `lamina`; a build with `-DLAMINA_BUILD_VISION=OFF` leaves such a
config unable to start), and the draft
layer's folder `mtp/rt-distilled` still loads.

- **CMake and Ninja**: `build.bat` takes Visual Studio's ("C++ CMake tools for Windows", part of the workload "Desktop
  development with C++"), `build.sh` the PATH's (`sudo apt install cmake ninja-build`). `build/` keeps the Ninja it was
  configured with: when that one is gone, its configure stops ("Running '...ninja' '--version' failed") until
  `build.bat --fresh` (`./build.sh --fresh`).
- **The CUDA toolkit**: `build/` keeps the nvcc setup chose; `CUDACXX=<path to nvcc>` with `--fresh` takes another
  ([above](#building)).
- **What setup did otherwise**: `setup --check` is `lamina check --config lamina-<model>.json`; `BENCH.bat`
  and `bench.sh` are `lamina bench --config lamina-<model>.json`, and `lamina bench --compare <an earlier report's
  folder>` reads the reports they wrote; a model setup did not download runs with `lamina serve -m`
  ([above](#a-model-file)), which downloads nothing. The image generator `tools/image/install.py` built
  (`build-image-cuda`) and the config's `images` section keep working; it is built again by hand
  ([USING.md](USING.md#image-generation)).
- **What nothing uses now**: `build-vision/` and `build-vision-cuda/` (setup's encoders). `third_party/llama.cpp`, the
  download of earlier versions' builds (the next configure removes it).
