# Lamina

Lamina is an inference engine, meticulously optimized to run on several consumer cards, 5070 Ti + two 3090s in my case. Single card setups benefit from some optimizations as well.

Supported models:
- [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (unsloth)
- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (unsloth UD-IQ1_M through Q8_0, ISTA-DASLab's GSQ-RCO IQ3_S, Gyro-L)
- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (unsloth)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (unsloth)
- [Hy4-flash](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) (AngelSlim)
- [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (unsloth)
- [NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE](#nemochonk-mxfp4-on-another-pc) (fork branch `nemochonk-mxfp4`)

Speeds against llama.cpp and Strata on one PC are in [docs/COMPARISON.md](docs/COMPARISON.md).

Support for other quants may be added upon request.

## NemoChonk MXFP4 on another PC

This branch adds NemoChonk MXFP4 support in the `Khoa1661-TDK/Lamina` fork. Upstream release archives do not include it, so build from `nemochonk-mxfp4`. Model weights are separate and require both shards of `NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE` (~51.4 GiB combined) kept together in one directory.

We tested on Linux x86-64 AVX2 with 64 GiB RAM, an SSD, an RTX 3080 Ti 12 GiB main GPU, and an RTX 5060 Ti 16 GiB peer GPU. Minimum memory depends on context length and expert placement. System RAM holds experts that do not fit in VRAM. Only this rig was benchmarked. The CUDA fallback and single NVIDIA GPU paths are unbenchmarked here and require enough VRAM and system RAM for the model and context. Only the first peer GPU is used. Native FP4 on the peer requires CUDA architecture `120` (`sm_120a`), and the runtime probe falls back if unavailable.

| Setup | Expected behavior |
| --- | --- |
| Dual supported NVIDIA CUDA GPUs with `sm_120a` FP4 peer | Native FP4 peer experts, with Speed 17 prefill overlap available for eligible prefills >1024 tokens when buffers are available |
| Dual supported NVIDIA CUDA GPUs without FP4 | Runs with automatic non-FP4 peer fallback and without Speed 17 prefill overlap |
| One supported NVIDIA CUDA GPU + CPU | Runs without Speed 17 prefill overlap |
| CPU-only, AMD, or Apple GPU | Unsupported |

Build on Linux after checking GCC, CMake, Ninja, and CUDA toolkit 13 in [docs/SETUP.md](docs/SETUP.md#building). Run `./build.sh portable` if you want a `build-portable/` binary targeting RTX 30/40/50 on compatible systems, then run `./build-portable/lamina` in place of `./build/lamina`.

```bash
git clone -b nemochonk-mxfp4 https://github.com/Khoa1661-TDK/Lamina.git
cd Lamina
nvidia-smi -L
./build.sh native
```

Set `MODEL` to the `00001-of-00002` shard and pass `--gpu` in order using unique GPU names or UUIDs from `nvidia-smi -L`.

```bash
MODEL="/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
MAIN_GPU="RTX 3080 Ti"
PEER_GPU="RTX 5060 Ti"

LAMINA_NEMO_PREFILL=1 LAMINA_NEMO_MIXER_FAST=1 LAMINA_NEMO_LAYER_PREFILL=1 \
LAMINA_NEMO_PEER_FP4=1 LAMINA_NEMO_FP4_PREFILL=1 LAMINA_NEMO_PEER_OVERLAP=1 \
LAMINA_NEMO_FAST_CPU=1 LAMINA_NEMO_PREFILL_AVX2=1 LAMINA_NEMO_FP16_MIX=1 \
LAMINA_NEMO_TAIL_TAPER=1 LAMINA_NEMO_LONG_ATTN=1 LAMINA_NEMO_FINE_STRIPES=1 \
LAMINA_NEMO_PREALLOC=1 LAMINA_NEMO_SUPER_CHUNK=32768 \
LAMINA_NEMO_MTP_REUSE=1 LAMINA_NEMO_MTP_CACHE=64 LAMINA_NEMO_LAYER_MIN_ROWS=4 \
./build/lamina serve -m "$MODEL" --gpu "$MAIN_GPU" --gpu "$PEER_GPU" \
  --kv fp8 --max-context 32768 --host 127.0.0.1 --port 8082 \
  --cwd "$PWD" --drafts-per-step 1 --spec-lookup 8
```

For a single NVIDIA GPU, drop the second `--gpu` flag and set `LAMINA_NEMO_PEER_FP4=0`, `LAMINA_NEMO_FP4_PREFILL=0`, and `LAMINA_NEMO_PEER_OVERLAP=0`. If VRAM is tight, lower `--max-context` first and try `LAMINA_NEMO_SUPER_CHUNK=8192` for less temporary memory.

In another terminal, check readiness with `curl http://127.0.0.1:8082/health`. On a compatible peer, startup logs `peer GPU <id> MXFP4 FP4 tensor cores: enabled (LAMINA_NEMO_PEER_FP4=1)`.

[scripts/serve-nemochonk-peer-fp4.sh](scripts/serve-nemochonk-peer-fp4.sh) and [scripts/systemd/](scripts/systemd/) are machine-specific templates with hardcoded model paths and GPU checks. See [docs/NEMO_SPEED17.md](docs/NEMO_SPEED17.md) for benchmark scope and context capacity versus tested lengths.

## Requirements

- **An NVIDIA GPU**, RTX 30, 40 or 50 series, or the workstation cards of those generations, with a driver for CUDA 13.
- **RAM** for the experts:

  | Model file | RAM taken |
  | --- | --- |
  | Qwen3.8-Flash-Next, [ISTA-DASLab's GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | ~53 GB |
  | Qwen3.8-Flash-Next, [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | ~81 GB |
  | Qwen3.6-35B-A3B, [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | ~22 GB on one GPU, ~2 GB split over GPUs that hold it |
  | Qwen3.8-27B, [unsloth's UD-Q6_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | ~2 GB |
  | Inkling 2 Mini, [unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | ~1 GB (the model in ~16 GB of VRAM); ~14 GB on a smaller card |

- **An SSD**.
- **A 64-bit x86 CPU with AVX2**. 64-bit Arm support is built but not tested with a GPU. The CPU computes the experts no GPU holds, so its cores and the RAM's bandwidth set much of the speed.
- **Windows 10 / 11 or Linux** - no Apple hardware to test on, sorry.
- **To build:** [docs/SETUP.md](docs/SETUP.md#building).

## Install

Extract the archive of a [release](https://github.com/eddoursul/Lamina/releases) for your platform into a folder.

### MTP

When using Qwen 3.8 Flash Next (any supported quant), download Lamina's optimized draft layer [Lamina-Qwen3.8-Flash-Next-MTP.gguf](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP/blob/main/Lamina-Qwen3.8-Flash-Next-MTP.gguf) (0.8 GB):

```
download-draft-layer.bat MODEL_FOLDER      (Windows)
./download-draft-layer.sh MODEL_FOLDER     (Linux)
```

Load with `--drafter <file>` or the configuration line:
`"--drafter", "<folder>/Lamina-Qwen3.8-Flash-Next-MTP.gguf"`

For Flash-Next, `--drafter` does not accept other MTP formats.

Qwen4-35B-A3B drafts with its file's MTP block. RadixArk's DFlash2 drafter, `dflash-Qwen4-35B-A3B-Q8_0.gguf` in
[unsloth's repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), can take its place (`--drafter <file>`): up
to 7 drafts a block, windows of 6 tokens by default.

### Video pi extension

I have not found a suitable pi extension for native video support, so I made a new one [pi-watch-video](https://github.com/eddoursul/pi-watch-video).

Install it to enable video-capable models to read video files directly.

## Run

```
lamina help
lamina serve -m Qwen3.8-27B-UD-Q6_K_XL.gguf
lamina serve -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --drafter Lamina-Qwen3.8-Flash-Next-MTP.gguf
```

Generate a configuration file:
```
lamina write-config qwen27b.json -m Qwen3.8-27B-UD-Q6_K_XL.gguf <other parameters>
; Run with the created config file
lamina serve --config qwen27b.json
```

How to connect clients, images, image generation, MCP tools and serving on a network:
[docs/USING.md](docs/USING.md); every option: [docs/PARAMETERS.md](docs/PARAMETERS.md).

## A fixed chat template

The server renders prompts with the chat template in the model's file. Lamina also includes
[froggeric's fixed template for Qwen 3.5, 3.6 and 3.8](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)
(v22.5) in `data/chat-template-froggeric-v22.5.jinja`. Qwen3.8-Flash-Next was observed to hallucinate less on short prompts with this template enabled.

To enable, add this key to the model's config or use `--chat-template-file` on the command line:

```json
"chat_template_file": "data/chat-template-froggeric-v22.5.jinja"
```

## Documentation

- [docs/SETUP.md](docs/SETUP.md): the build, a model file, the release binaries, the configs, choosing the GPUs,
  Qwen3.6 and Qwen3.8-27B.
- [docs/USING.md](docs/USING.md): the server, its API and web app, clients, pictures, image generation, MCP tools.
- [docs/PARAMETERS.md](docs/PARAMETERS.md): every option of the server and the engine, its default and what it
  trades.
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): the engine.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md): when something goes wrong.
- [docs/COMPARISON.md](docs/COMPARISON.md): speeds, memory and agreement with llama.cpp, against llama.cpp and
  Strata.
- [examples/](examples/README.md): the configs of the PC Lamina is developed on.
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md): reporting problems, pull requests, what the
  server exposes.

*The docs are not pruned from AI fluff yet.*

## License and credits

Lamina is under the MIT license ([LICENSE](LICENSE)), as Strata is. Some parts carry their own: `third_party/ggml`
(MIT, llama.cpp's), the web app's font, [Outfit](https://github.com/Outfitio/Outfit-Fonts) (SIL Open Font License 1.1,
`src/server/web/fonts/OFL.txt`), froggeric's chat template (Apache-2.0, unmodified,
`data/chat-template-froggeric-v22.5.LICENSE`), llama.cpp's Jinja engine (`src/server/vendor`, MIT) and the libraries in
`third_party` (cpp-httplib, nlohmann/json, gguf-py: MIT; stb_image: public domain or MIT; libwebp: BSD-3-Clause). It
builds on:

- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and its contributors: the engine Lamina grew from, with ideas
  Strata took from [Splash](https://github.com/incoai/splash), [ninfer](https://github.com/Neroued/ninfer) and
  [HyperQwen](https://github.com/syv-ai/HyperQwen).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml) (MIT): the CPU and
  CUDA kernels it shares, the prompt path's matrix products, the image encoder's tensor library and the arithmetic it
  follows (llama.cpp's multimodal library), the GGUF tools. The build downloads ggml at a pinned commit.
- The models: [Qwen](https://huggingface.co/Qwen)'s, under their licenses, in the quantizations of
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) and [unsloth](https://huggingface.co/unsloth).
- The draft layer, [eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP):
  Qwen's MTP layer, its dense part trained on this engine's output, under the Qwen license.
