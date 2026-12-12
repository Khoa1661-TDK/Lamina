# Lamina, Strata and llama.cpp on one PC

Qwen3.8-Flash-Next in two quantizations, IQ3_S and UD-Q4_K_XL, through three engines on an RTX 3090 + RTX 5070 Ti PC:
llama.cpp's mainline build 11606 and Strata a0116b27 (engine 0.1.43.1) measured on 2026-10-13/14, Lamina (speeds
through the API, on fixed text and sampled, start and memory) on 2026-10-18/19 at dbecd594, after a restart with the
file cache's standby list emptied first, with its configs' draft layer trained on both models' own output, its prompts
in two stages and UD-Q4_K_XL's experts read past the file cache; its agreement with llama.cpp on 2026-10-18 at
08877797, whose arithmetic is the same. Lamina's configs have since gained a third GPU, which these measurements
predate: an RTX 5060 Ti in the Gyro-L section's runs, now a second RTX 3090, the one the model runs on.

**In short**, with both GPUs:

- **IQ3_S:** Lamina reads prompts 3.5-7.2x as fast as llama.cpp and writes answers 5.5-10.2x as fast. Against
  Strata's layer split: prompts 1.35x / 1.54x / 1.70x / 1.71x as fast at 16K / 32K / 64K / 128K tokens,
  answers 1.3-2.1x (the most on answers that quote the prompt). On the 3090 alone, against Strata there: prompts
  1.8-1.9x, answers 1.4-1.9x.
- **UD-Q4_K_XL:** prompts 13.1-23.1x and answers 5.0-7.4x as fast as llama.cpp; against Strata's layer split
  prompts 3.1-4.1x and answers 2.0-2.4x, on the 3090 alone prompts 2.0-2.7x and answers 1.7-2.1x.
- Much of the lead in long prompts comes from settings measured for this PC, the two-stage prompts above all
  (`--prompt-split`: 1.24-1.55x at 32K-128K here): on another pair of GPUs they need measuring again (below).
- Sampled with the configs' settings (temperature 0.7), Lamina thinks 9-10% slower than greedy (fewer drafts
  pass), writes code 5-9% slower and edits as fast; llama.cpp's speed does not change, so Lamina thinks 4.3-4.7x as
  fast as llama.cpp (greedy 4.8-5.2x).
- A follow-up turn after a 16K-token prompt starts in 0.11-0.16 s (llama.cpp 0.61-0.72 s; Strata 0.26-0.42 s on
  the 3090, 0.45-1.06 s on both GPUs).
- The next-token distributions match llama.cpp's about as closely as llama.cpp's own CPU and CUDA backends match each
  other: UD-Q4_K_XL 2.2-3.4x as far as those backends are apart (KL), from llama.cpp's 8-bit rounding of the file's
  Q8_0 hyper-connection weights; IQ3_S with the 4-bit V cache its config runs (k8v4) 1.5-4.5x (with 8-bit KV
  0.8-1.4x).
- [Gyro-L](#gyro-l-and-the-three-files-at-one-build), Agention's trellis file in Huihui's abliterated build, which Lamina runs on every
  path: on fixed text at one build it generates 10-20% slower than IQ3_S and 9-31% faster than UD-Q4_K_XL, reads long prompts
  within 3% of both, and takes IQ3_S's RAM. On human text, in Lamina, it stands closer to UD-Q4_K_XL than IQ3_S does.
- [Qwen3.6-35B-A3B](#qwen36-35b-a3b), its layers split over both GPUs: generation 11-46% faster than llama.cpp's
  with both GPUs (edits 97% faster), prompts 27-54% faster; sampled at its config's settings, code and edits within
  4% of greedy, thinking 10% slower. [Qwen3.8-27B](#qwen38-27b)
  (UD-Q6_K_M, the full context on both GPUs): Lamina writes code 48% faster than llama.cpp, thinks 63% faster, edits
  63% faster and reads prompts 35-46% faster.
- [Qwen4-35B-A3B](#qwen4-35b-a3b) (unsloth's UD-Q4_K_XL on Flash-Next's path, its experts over the three GPUs):
  Lamina generates 1.33-1.83x as fast as llama.cpp with its faster drafter for each request (code 267 tok/s against
  184, after a 131K prompt 202 against 131; edits 1.8x) and reads 16-131K-token prompts 1.22-1.85x as fast as
  llama.cpp without drafts, 1.5-2.5x as fast as with them. Both run the model's MTP block and RadixArk's DFlash2
  drafter.
- [Hy4-flash](#hy4-flash) (Tencent's model, its Q4_K_M with 83 GiB of experts over the three GPUs and the RAM):
  Lamina writes 4.7-6.1x as fast as llama.cpp's PR #32517 and reads prompts 17-31x as fast (its 64K prompt in 35 s
  against 18 minutes).
- [Inkling 2 Mini](#inkling-2-mini) (Thinking Machines Lab's model, unsloth's UD-IQ4_XS on one RTX 3090): with the
  model's drafter in both, Lamina writes 2.1-3.5x as fast as mainline llama.cpp (149-357 tok/s against 72-102)
  and reads prompts 3.8-5.3x as fast. On a 16 GB card, which the file does not fit, 140-300 tok/s against 22-23. With
  its layers over the RTX 3090 and the RTX 5070 Ti (this PC's config) 199-421 tok/s and prompts at 4,611-5,426.
- [Gemma 4](#gemma-4) (Google's E2B, E4B, 12B, 26B-A4B and 31B, unsloth's QAT files, each on one RTX 3090): with the
  model's MTP drafter in both, Lamina writes 1.09-1.31x as fast as llama.cpp and reads 16-78K-token prompts
  1.03-1.32x as fast as llama.cpp at its fastest micro-batch (edits' 2.6K-token prompts 1.2-2.1x at its default).
  unsloth's other quants, from Q2_K to BF16, spot-checked: the files over 24 GB split over two or three cards.

## The PC and the engines

- **PC:** Ryzen 7 9700X (8 cores), 160 GB DDR5-5600 (2 x 32 + 2 x 48 GB), Windows 11. An RTX 3090 (24 GB, PCIe 4.0
  x4, nothing else on it) and an RTX 5070 Ti (16 GB, PCIe 5.0 x16, driving the display).
- **Models:** ISTA-DASLab's GSQ-RCO **IQ3_S** (shard 1 54.8 GB: experts 46.8 GiB, i-quants with Q2_0 and IQ4_NL down
  projections) and unsloth's **UD-Q4_K_XL** (111 GB: experts 71.7 GiB, Q4_K / Q5_K with Q5_1 / Q8_0 downs). Each has
  a 28.8 GB IQ4_NL n-gram table (the per-layer embeddings) besides.
- **llama.cpp** build 11606 (1b70350c9, MSVC), as mainline builds it. Both GPUs with the layers split (the 5070 Ti
  first), the experts that do not fit in VRAM in RAM: UD-Q4_K_XL by `--fit`, IQ3_S by fit's placement with its Q2_0 down
  projections kept on the GPUs (llama.cpp has no x86 SIMD kernel for Q2_0: 30.5 instead of 27.2 t/s). 8-bit KV cache, 8
  threads, 1024-token micro-batches, the n-gram table in RAM. No speculative decoding: llama.cpp has no graph for this
  model's MTP layer.
- **Strata** a0116b27 (engine 0.1.43.1) with the configs its setup writes for each file on this PC: MTP
  drafts, 8-bit KV kept in RAM past 32K cells, the expert cache sized by the free VRAM; for UD-Q4_K_XL every expert in
  RAM (its RAM budget of 71 GiB) and its own pack (`tools/iq_pack.py --compat-bf16`). On the 3090, and on both GPUs
  with a layer split, the newer 5070 Ti first (its setup's choice here for IQ3_S; for UD-Q4_K_XL it recommends one GPU
  and offers both). Its route tail skip is on, as by default on CUDA: in a verify window, a missed expert that every
  token ranks 7th or lower is not computed (an approximation; Lamina computes every routed expert).
- **Lamina** with the development PC's configs ([examples](../examples/README.md)): the 3090 runs the model and the
  5070 Ti is a second expert tier (12.2-12.4 GiB of experts; its share of each layer's experts, the next layer's likely
  experts copied ahead, the prompt path's experts the 3090 lacks, and with IQ3_S part of the output head). MTP drafts
  and prompt lookup (the draft layer's dense part trained on both models' own output,
  [eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP)), KV in
  VRAM (IQ3_S 8-bit keys and 4-bit values, k8v4; UD-Q4_K_XL 8-bit), 16K-token prompt chunks. A prompt of more
  than one chunk runs in two stages (`--prompt-split 26`): the 5070 Ti runs each chunk's layers 26-47 whole while the
  3090 runs the next chunk's first 26. Both keep the experts the CPU reads out of the RAM's slower region
  (`--arena-place`: the unpaired DIMMs leave 32 GB on one channel; timed at the start, placed again between
  requests); UD-Q4_K_XL reads its experts past the OS file cache (`--no-file-cache`), whose copy of its 72 GB file
  would hold the RAM's faster pages; for IQ3_S the 5070 Ti also computes a fifth of the experts the 3090 holds in long
  prompts (`--prompt-shift 0.2`). And on the 3090 alone.
- **Settings calibrated for this PC.** The two-stage prompts and their layer, the arena's placement, UD-Q4_K_XL's
  reads past the file cache, `--prompt-shift`, `--head-split` and `--feed-max` were each measured on this PC's pair of
  GPUs, their links (the 3090 on PCIe 4.0 x4, the 5070 Ti on 5.0 x16) and its RAM, and much of Lamina's lead in long
  prompts comes from them: split at layer 26
  the prompts of 32K / 64K / 128K tokens read IQ3_S 1.24 / 1.43 / 1.55x as fast as in one stage, UD-Q4_K_XL 1.13 /
  1.30 / 1.43x. On another machine they need measuring again, through the server: the split's layer alone moved
  IQ3_S's long prompts by up to 11% here, and generate mode and the server disagreed on the best one
  ([PARAMETERS.md](PARAMETERS.md#prompts); the example configs leave the split, the placement and the reads past the
  cache out).

## Speed through the API

The same requests to each server's OpenAI API: greedy, one at a time, the prompt caches off except for the follow-up
turn; Lamina's servers got them 4 s apart, the time they use to place their RAM arenas again. Where an arena lands
varies from start to start (these runs: 3.1 GiB of IQ3_S's 47 in the RAM's slower region, 2.2 of UD-Q4_K_XL's 72;
other starts here 0.1-27 GiB), and placing it moves the experts the CPU reads out of there (IQ3_S: 796 of its 12,332
were there, none after). Prompts: 16K-128K tokens
of llama.cpp's sources with a question (400 tokens of answer), a 28-token coding request (up to 300), a coding task with
thinking on (3,000), and a Python module to return with a class renamed (the edit, up to 3,000 tokens that mostly quote
the prompt). The follow-up turn sends the 16K prompt, its answer and a new question: its prompt time is the processing
of what the engine did not keep. Each engine writes its own text and the texts part at the first near-tie, so the
generation speeds compare different texts of one kind, one run each. The memory rows come from a second start of each
server (the model file then in the OS cache: Lamina read IQ3_S's experts from it at 9.1-9.5 GiB/s against 4.4 from
the SSD, and UD-Q4_K_XL's past the cache from the SSD at every start, at 4.3-4.4; its start timed to a quarter of a
second, the other engines' to 3 s): the GPUs' memory taken, and the RAM taken as the drop in the system's available
memory.

### IQ3_S

<!-- matrix:api-iq3_s -->
| | llama.cpp, both GPUs | Strata, 3090 | Strata, both GPUs | Lamina, both GPUs | Lamina, 3090 |
|---|---|---|---|---|---|
| Prompt, 16K tokens (t/s) | 885 | 1172 | 2308 | 3119 | 2160 |
| Prompt, 32K tokens (t/s) | 851 | 1236 | 2927 | 4511 | 2355 |
| Prompt, 64K tokens (t/s) | 837 | 1232 | 3250 | 5536 | 2256 |
| Prompt, 128K tokens (t/s) | 805 | 1203 | 3371 | 5781 | 2246 |
| Generation: code, 28-token prompt (t/s) | 29.6 | 93.0 | 117.1 | 198.7 | 132.6 |
| Generation: thinking, 3,000 tokens | 31.2 | 82.0 | 117.8 | 171.6 | 137.2 |
| Generation: edit, the prompt's file returned (2.4K tokens) | 31.1 | 115.8 | 148.3 | 316.2 | 218.0 |
| Generation after the 16K prompt | 30.8 | 84.3 | 117.6 | 178.7 | 137.3 |
| Generation after the 32K prompt | 28.9 | 91.6 | 125.6 | 194.7 | 149.1 |
| Generation after the 64K prompt | 25.7 | 80.5 | 122.3 | 165.8 | 125.1 |
| Generation after the 128K prompt | 21.4 | 84.4 | 113.9 | 147.9 | 122.7 |
| Follow-up turn after the 16K prompt: new tokens, prompt time | 34 in 0.61 s | 33 in 0.26 s | 440 in 1.06 s | 34 in 0.11 s | 34 in 0.18 s |
| Start to the API, the model file cached (s) | 20 | 21 | 25 | 14 | 13 |
| VRAM taken: 3090 / 5070 Ti (GiB) | 22.5 / 12.4 | 22.7 / 0.0 | 22.5 / 14.6 | 22.5 / 13.5 | 22.6 / 0.0 |
| RAM taken (GB) | 57 | 56 | 58 | 54 | 52 |
<!-- /matrix:api-iq3_s -->

### UD-Q4_K_XL

<!-- matrix:api-ud-q4_k_xl -->
| | llama.cpp, both GPUs | Strata, 3090 | Strata, both GPUs | Lamina, both GPUs | Lamina, 3090 |
|---|---|---|---|---|---|
| Prompt, 16K tokens (t/s) | 258 | 558 | 828 | 3381 | 1491 |
| Prompt, 32K tokens (t/s) | 258 | 746 | 1416 | 4457 | 1566 |
| Prompt, 64K tokens (t/s) | 253 | 750 | 1484 | 5343 | 1465 |
| Prompt, 128K tokens (t/s) | 248 | 743 | 1519 | 5735 | 1467 |
| Generation: code, 28-token prompt (t/s) | 23.4 | 49.3 | 65.5 | 133.3 | 87.5 |
| Generation: thinking, 3,000 tokens | 24.2 | 39.5 | 54.4 | 121.3 | 83.3 |
| Generation: edit, the prompt's file returned (2.4K tokens) | 24.1 | 68.1 | 85.3 | 177.9 | 129.0 |
| Generation after the 16K prompt | 23.6 | 44.1 | 58.6 | 141.9 | 79.8 |
| Generation after the 32K prompt | 22.6 | 44.3 | 64.0 | 143.5 | 91.0 |
| Generation after the 64K prompt | 21.6 | 42.4 | 63.7 | 126.0 | 73.6 |
| Generation after the 128K prompt | 18.5 | 41.8 | 59.2 | 127.6 | 72.2 |
| Follow-up turn after the 16K prompt: new tokens, prompt time | 34 in 0.72 s | 33 in 0.42 s | 33 in 0.45 s | 34 in 0.16 s | 34 in 0.32 s |
| Start to the API, the model file cached (s) | 53 | 51 | 61 | 28 | 27 |
| VRAM taken: 3090 / 5070 Ti (GiB) | 22.3 / 12.9 | 22.7 / 0.0 | 22.8 / 14.6 | 22.7 / 13.4 | 22.7 / 0.0 |
| RAM taken (GB) | 84 | 69 | 69 | 81 | 80 |
<!-- /matrix:api-ud-q4_k_xl -->

### Gyro-L, and the three files at one build

Agention's Gyro-L in Huihui's abliterated build: 108 GB in one file, experts 45.1 GiB of pair-trellis types (TQP5, TQP6, TQP7) in a
block-Hadamard basis, dense tensors in Q8_0, a 54 GB Q8_0 n-gram table. Mainline llama.cpp cannot read it (Agention's fork can). The
same requests as above on 2026-11-02, at one build (33f63cf1) with the development PC's configs and all three GPUs, the RTX 5060 Ti a
third tier, one run each. The other tables' Lamina columns were measured with two GPUs at an older build. Gyro-L's config has K and
V in 8 bits and the default head split, without `--prompt-shift`, and reads through the file cache: 9,040 slots on the 3090 while the
context is short, 6,815 on the 5070 Ti, 7,776 on the 5060 Ti.

<!-- matrix:api-files -->
| | Gyro-L | IQ3_S | UD-Q4_K_XL |
|---|---|---|---|
| Prompt, 16K tokens (t/s) | 3082 | 3113 | 3158 |
| Prompt, 32K tokens (t/s) | 4173 | 4318 | 4364 |
| Prompt, 64K tokens (t/s) | 5218 | 5390 | 5255 |
| Prompt, 128K tokens (t/s) | 5551 | 5607 | 5661 |
| Generation: code, 28-token prompt (t/s) | 179.6 | 205.3 | 147.3 |
| Generation: thinking, 3,000 tokens | 126.9 | 150.8 | 123.6 |
| Generation: edit, the prompt's file returned (2.4K tokens) | 245.0 | 321.8 | 210.0 |
| Generation after the 16K prompt | 147.2 | 180.9 | 148.6 |
| Generation after the 32K prompt | 147.1 | 187.2 | 146.5 |
| Generation after the 64K prompt | 129.3 | 157.3 | 128.0 |
| Generation after the 128K prompt | 115.4 | 151.2 | 118.4 |
| Follow-up turn after the 16K prompt: new tokens, prompt time | 34 in 0.13 s | 34 in 0.11 s | 34 in 0.14 s |
| Start to the API, the model file cached (s) | 28 | 19 | 31 |
| VRAM taken: 3090 / 5070 Ti / 5060 Ti (GiB) | 22.6 / 13.4 / 14.4 | 22.5 / 13.4 / 14.4 | 22.7 / 13.4 / 14.4 |
| RAM taken (GB) | 53 | 54 | 82 |
<!-- /matrix:api-files -->

Generation on fixed text, the same build, two runs averaged:

<!-- matrix:fixed-files -->
| Text | Gyro-L t/s (tokens a pass) | IQ3_S t/s (tokens a pass) | UD-Q4_K_XL t/s (tokens a pass) |
|---|---|---|---|
| code (400 tokens) | 194.1 (4.10) | 221.7 (4.08) | 148.5 (3.82) |
| thinking (1,200) | 136.4 (2.25) | 166.0 (2.40) | 125.1 (2.03) |
| after the 16K prompt (400) | 155.8 (3.02) | 172.8 (2.90) | 134.9 (2.86) |
| edit (2,397) | 259.7 (7.54) | 324.0 (7.54) | 206.6 (7.54) |
<!-- /matrix:fixed-files -->

Gyro-L's experts cost more to decode than IQ3_S's, on as many bytes (a dot of 16 weights instead of 32, each state hashed into a codebook
in shared memory: T1 44-59 against 37 us, T8 197-236 against 139-153 on the 3090), its dense tensors and head are Q8_0, and its
input and h are rotated once a layer. Its prompts come close to the others' because the prompt path's products cost the formats alike.

## Sampled generation

Lamina's configs sample the requests that send no sampling settings: temperature 0.7, top_p 0.95, top_k 20, min_p
0. The thinking, code and edit requests above, each greedy and sampled with these settings five times (seeds 1-5, the
same seed to both engines; Lamina got per seed the three greedy requests, then the three sampled ones, as its adaptive
tiers keep the last request's experts): generation t/s as the median (range) of the five, the sampled median against
the greedy one, and Lamina's tokens a verify pass (median). A sampled token is drawn by its probability, and Lamina
keeps a draft only when it is the token drawn, so fewer drafts pass than when greedy takes the likeliest token: on
thinking text 1.9-2.1 instead of 2.2-2.3 tokens a pass. The sampled code answers run 129-300 tokens (greedy's
257-300); the edit quotes its prompt, where both pick the same tokens. llama.cpp runs no drafts, and sampling leaves
its speed as it is. The sampled runs spread about as widely as the greedy ones.

<!-- matrix:sampled -->
| | IQ3_S: llama.cpp | IQ3_S: Lamina | tokens a pass | UD-Q4_K_XL: llama.cpp | UD-Q4_K_XL: Lamina | tokens a pass |
|---|---|---|---|---|---|---|
| Thinking, 3,000 tokens, greedy | 31.1 (29.2-31.8) | 161.9 (155.6-164.2) | 2.30 | 25.4 (25.3-25.6) | 121.7 (120.3-126.3) | 2.19 |
| Thinking, 3,000 tokens, sampled | 31.3 (29.4-31.9; 1.01x) | 146.7 (141.4-147.4; 0.91x) | 2.07 | 25.5 (25.3-25.7; 1.00x) | 109.1 (108.3-110.3; 0.90x) | 1.87 |
| Code, 28-token prompt, greedy | 30.7 (29.3-32.4) | 208.7 (197.4-210.4) | 3.47 | 25.1 (24.8-25.2) | 143.8 (141.2-153.7) | 3.45 |
| Code, 28-token prompt, sampled | 30.7 (26.8-32.6; 1.00x) | 198.8 (161.3-210.5; 0.95x) | 3.30 | 25.3 (24.9-25.9; 1.01x) | 131.3 (123.3-136.6; 0.91x) | 3.09 |
| Edit, the prompt's file returned, greedy | 31.4 (29.5-31.7) | 314.2 (313.1-314.8) | 7.54 | 25.2 (25.2-25.4) | 190.7 (189.0-193.7) | 7.54 |
| Edit, the prompt's file returned, sampled | 31.2 (29.6-31.6; 0.99x) | 306.8 (305.7-307.0; 0.98x) | 7.54 | 25.2 (25.2-25.5; 1.00x) | 189.8 (188.0-192.2; 1.00x) | 7.54 |
<!-- /matrix:sampled -->

Since these runs a sampled request keeps its drafts by the number each position is drawn with
([HOW_IT_WORKS.md](HOW_IT_WORKS.md#drafts)): on sampled fixed text (the same tokens with and without the rule, on
the three GPUs, 2026-11-11) IQ3_S thinks 1.3-1.8% faster with it and UD-Q4_K_XL 1.4-1.6%, 0.2-1.6% after 64K tokens
of context, and code and the edit run as fast. The table's requests on the three GPUs with it: IQ3_S thinking 164.9
t/s greedy and 144.7 sampled (135.8-155.5 over the five seeds; 2.30 and 1.96 tokens a pass), UD-Q4_K_XL 129.6 and
122.9 (118.7-125.4; 2.14 and 2.04).

## Generation on fixed text (Lamina)

Each run emits the model's reference text (`--spec-follow`), so runs and builds compare on the same tokens and
experts: two runs, averaged, tokens a verify pass in parentheses. The code text's reference repeats its answer after
the end of the turn, which prompt lookup drafts and a server never generates. Read through the file cache,
UD-Q4_K_XL's 72 GB file settles in the cache on the RAM's faster pages over a session's starts, and each later start's
arena lands on slower ones: with the file settled its code and edit texts ran 119.6 / 164.1 t/s, 8-11% below these
runs, the CPU pool reading its experts and the 5070 Ti its rows slower alike. Its config reads past the cache
(`--no-file-cache`, [PARAMETERS.md](PARAMETERS.md#the-experts)); IQ3_S's 47 GB file fits beside its arena.

<!-- matrix:fixed -->
| Text | IQ3_S t/s (tokens a pass) | UD-Q4_K_XL t/s (tokens a pass) |
|---|---|---|
| code (400 tokens) | 208.7 (4.06) | 130.2 (3.79) |
| thinking (1,200) | 168.1 (2.43) | 123.8 (2.04) |
| after the 16K prompt (400) | 178.9 (2.85) | 138.0 (2.83) |
| edit (2,397) | 309.9 (7.54) | 184.0 (7.54) |
<!-- /matrix:fixed -->

## Agreement with llama.cpp

Argmax agreement and mean KL divergence (nats) of the next-token distributions along llama.cpp's greedy text, which
Lamina follows (`--spec-follow`, `--window-logits`), with `--adapt-every 0`. The two baselines differ from each other
only in rounding: llama.cpp's CPU backend against its CUDA backend, and Lamina in one-token windows against its
four-token windows. Any change of rounding moves 2-4% of the thinking text's argmaxes, all near-ties.

<!-- matrix:parity -->
| | Code, ~260 tokens | Thinking, 1,200 | After the 16K prompt, 300 |
|---|---|---|---|
| IQ3_S: Lamina vs llama.cpp | 99.6%, 9.8e-04 | 97.2%, 3.6e-03 | 98.3%, 2.2e-03 |
| llama.cpp's CPU vs CUDA backend | 100.0%, 1.5e-04 | 97.7%, 2.6e-03 | 98.7%, 1.5e-03 |
| Lamina, one-token vs four-token windows | 100.0%, 2.4e-04 | 98.1%, 2.7e-03 | 98.7%, 5.2e-04 |
| UD-Q4_K_XL: Lamina vs llama.cpp | 98.9%, 6.1e-04 | 96.1%, 6.0e-03 | 98.3%, 3.7e-03 |
| llama.cpp's CPU vs CUDA backend | 100.0%, 1.7e-04 | 97.7%, 2.8e-03 | 98.7%, 1.5e-03 |
| Lamina, one-token vs four-token windows | 98.9%, 1.2e-04 | 98.0%, 2.2e-03 | 98.3%, 5.8e-04 |
<!-- /matrix:parity -->

Against exact arithmetic on UD-Q4_K_XL's weights (llama.cpp's CPU backend with dequantized weights, FP32 activations and F32 K and V),
argmax agreement and KL: on the thinking text Lamina 97.8%, 2.0e-3; llama.cpp's backends 96.3%, 6.0e-3. On human text (the five texts and six
of the Wikipedia articles below, 10,912 tokens) Lamina 95.9%, 0.019; llama.cpp's CPU backend 94.6%, 0.029. The text's perplexity does not respond:
against exact Lamina x1.002 (90% interval 0.998-1.006), llama.cpp's CPU backend x0.996 (0.990-1.002).

## The files

llama.cpp's perplexity (build 11116, 2026-09-30) over 28 chunks of 4,096 tokens of llama.cpp's own docs, C++ and
Python sources (lower is better): UD-Q4_K_XL 1.8849, IQ3_S 1.8946 (+0.5%), and ISTA-DASLab's IQ3_XXS, which IQ3_S
replaced in Lamina's configs, 1.9215 (+1.9%). IQ3_S's experts take 46.8 GiB, UD-Q4_K_XL's 71.7: on this PC IQ3_S
generates 30-68% faster on fixed text; with both GPUs it reads prompts 8% slower to 4% faster, on the 3090 alone
1.45-1.54x as fast.

Each file against UD-Q4_K_XL in Lamina itself at one build (33f63cf1), along fixed human text (each position's 64 likeliest tokens,
deterministic, a target below them taking the 64th's log-probability), argmax agreement, KL and the text's perplexity:

| Text | IQ3_S | Gyro-L, abliterated |
|---|---|---|
| Code, docs, English, mixed languages, an agent's session (4,960 tokens) | 86.7%, 0.150, x1.004 (90% interval spans 1) | 88.2%, 0.120, x0.974 |
| Wikipedia in Polish, Finnish, Czech, Hungarian, Turkish, Ukrainian, Korean (6,944) | 88.5%, 0.103, x1.030 | 90.1%, 0.078, x1.019 |

Gyro-L's lead on the first row's perplexity comes from the agent's session alone (x0.858), a text that rounding alone moves by 4-6%
(the same file in stock against exact arithmetic x0.958); on the other four texts it stands at x0.991-1.016. These are distances from
another quantization, not from the original weights, and the abliterated build differs from its base by design: Agention's own table against Q8_0 (another corpus) gives UD-Q4_K_XL 0.078, Gyro-L 0.146 and its abliterated build
0.164.

## Qwen3.6-35B-A3B

The engine's qwen35 path (`src/qwen35`, Strata's driver on Lamina's kernels) on unsloth's UD-Q4_K_XL (the MTP GGUF,
22.9 GB). Lamina, measured on 2026-12-05, with its config (65,536 cells, 2 drafts) on the RTX 3090 alone (two runs,
their mean) and with the 5070 Ti (its second card, the development PC's config: a layer split, layers 0-37 on the 3090,
38-39 with the head and the MTP block on the 5070 Ti, 4.1 GiB there; three runs, their median). Mainline llama.cpp
build 11606, measured on 2026-10-29, on the same file with this PC's former Qwen3.6 preset (64K cells, 8-bit KV,
2048-token micro-batches, MTP drafts up to 3, the token embedding on the CPU): on the 3090 alone (`--fit`: the experts
that do not fit in its VRAM on the CPU) and with the 5070 Ti, layer split 15,25. The same requests through each
server's API, greedy, the prompt cache off.

| | llama.cpp, 3090 | llama.cpp, both GPUs | Lamina, 3090 | Lamina, both GPUs |
|---|---|---|---|---|
| Generation: code, 28-token prompt (t/s) | 179.3 | 214.4 | 208.8 | 280.3 |
| Generation: thinking (3,000 tokens) | 181.5 | 196.8 | 193.2 | 288.3 |
| Edit: prompt / generation (t/s) | 3,268 / 227.8 | 3,700 / 238.6 | 1,385 / 369.4* | 5,698 / 469.0* |
| 16K-token prompt / generation after it (t/s) | 3,847 / 165.4 | 4,431 / 183.8 | 2,354 / 160.4 | 5,870 / 210.2 |
| 32K-token prompt / generation after it (t/s) | 3,520 / 146.5 | 4,055 / 154.3 | 2,286 / 135.9 | 5,136 / 171.1 |

The path keeps K and V in fp16 (~22 KB a cell). On the 3090 alone, at 65,536 cells, 212 of the 256 experts a layer fit
and the CPU computes the routed entries of the rest. Split, every expert is in VRAM, and after a 32K-token prompt
Lamina generates 61% of its speed after a short one, llama.cpp 72%. A follow-up turn continues from the
conversation's last checkpoint where its history differs from what the engine holds (0.1-0.3 s at 16-18K tokens), and
a conversation another request replaced comes back from RAM.

Sampled with the config's settings (temperature 0.7, top_p 0.95, top_k 20; the same requests, three seeds, medians,
measured on 2026-12-05), Lamina with both GPUs thinks at 257.6 t/s (greedy 286.3; the seeds' texts 250.1-265.9),
writes code at 292.1 (282.0) and edits at 467.5 (469.2): a sampled request drafts as a greedy one does, a draft
passing only as the token drawn.

\* With prompt lookup: where the answer's last 16 tokens occurred before, a window verifies up to 7 of the tokens that
followed there in place of the MTP block's 2 drafts, 7.35 tokens a pass with both GPUs (7.16 on the 3090 alone)
against 3.00. The other rows draft as before.

Agreement with llama.cpp (every expert in VRAM, 8,192 cells): along llama.cpp's own greedy
text, the next-token distributions' mean KL against llama.cpp's CUDA backend is 4.8e-4 / 1.5e-3 / 1.4e-6 (a 27-token
coding request, the thinking task, the edit; 138 / 400 / 400 positions), where llama.cpp's CPU backend is 4.9e-4 /
1.8e-3 / 1.1e-6 from it; the argmax agrees at 100% / 99.25% / 100% of the positions (the CPU backend's the same).

## Qwen3.8-27B

The same path on the dense model of the family (GGUF architecture `qwen35`), unsloth's UD-Q6_K_M (23.1 GB) at its full
262,144 cells on the two GPUs, measured on 2026-12-05 (two runs, their mean). Lamina with the development PC's
config (`examples/qwen38-27b-ud-q6_k_m.json`): the RTX 5070 Ti first with layers 0-24, the RTX 3090 the rest with the
head and the MTP block, K and V in q8_0, 1,536-token prompt chunks run on both GPUs at once (the first ones of 256,
512 and 1,024, so the 3090 starts sooner), up to 7 drafts a step while their joint probability under the draft head
stays above 0.3, the draft head over the first 98,304 token ids and the special tokens. Mainline
llama.cpp build 11606 with this PC's preset for the file: the same order and cells, layer split 2,3, q8_0 K and V,
256-token micro-batches, MTP drafts up to 8 at any probability. The same requests through each server's API, greedy,
the prompt cache off.

| | llama.cpp | Lamina |
|---|---|---|
| Generation: code, 28-token prompt (t/s) | 73.3 | 108.6 |
| Generation: thinking (3,000 tokens) | 40.4 | 66.0 |
| Edit: prompt / generation (t/s) | 1,360 / 119.5 | 1,986 / 194.4* |
| 16K-token prompt / generation after it (t/s) | 1,451 / 58.4 | 1,980 / 73.7 |
| 32K-token prompt / generation after it (t/s) | 1,352 / 50.7 | 1,840 / 66.1 |
| 64K-token prompt / generation after it (t/s) | 1,175 / 40.9 | 1,590 / 47.0 |

The verify windows' products are tensor-core kernels for the K-quant matrices, which cost about the same at 2-8 tokens
as at one, so a step verifies up to 8 tokens (7.9 on the edit, which quotes its prompt; 5.8 on the code request).
Sampled with the config's settings (three seeds, medians, measured on 2026-12-05) Lamina thinks at 58.3 t/s (greedy
65.8; the seeds' texts 55.1-59.1), writes code at 108.8 (109.0) and edits at 193.6 (194.1); before 2026-11-28, when
the path drafted for greedy requests alone, at 31.6 / 32.5 / 31.4.
\* With prompt lookup (since 2026-11-28, measured that day: 193.7 t/s in both rounds; 154.5 without it): a window of
the lookup's 7 tokens in place of the MTP block's chain of 7, which it skips (7.81 tokens a pass against 7.40).
Llama.cpp reads a chunk's micro-batches on both GPUs at once too. With the 3090 first instead of the 5070 Ti,
Lamina's prompts read 14-19% slower at 2.4-16K tokens (the 5070 Ti, the faster at their products, takes fewer layers)
and its generation is 0-1% faster. VRAM in use: 13.9 GiB on the 5070 Ti, the desktop's 0.6 among it (2.0 left free),
22.6 on the 3090.

Agreement with llama.cpp (8,192 cells, K and V in q8_0 in both engines):
along llama.cpp's own greedy text, the next-token distributions' mean KL against llama.cpp's CUDA backend is 1.4e-4 /
5.1e-4 / 2.7e-6 (the coding request, the thinking task, the edit; 159 / 400 / 400 positions), where llama.cpp's CPU
backend is 2.5e-4 / 2.2e-3 / 5.1e-6 from it; the argmax agrees at 99.4% / 99.25% / 100% of the positions (the CPU
backend's 99.4% / 98.75% / 100%). With its drafts Lamina's greedy text is its text without them for 400 of 400 tokens on
the thinking task and the edit, 348 on the code request (where a near-tie parts them).

## Qwen4-35B-A3B

Flash-Next's path at a second compiled shape (`src/program`: hidden width 2048, 256 experts, a token's 8) on unsloth's
UD-Q4_K_XL (23.0 GB, its Engram table a second shard of 11.5 GB), measured on 2026-12-11. Lamina with the development
PC's config (`examples/qwen4-35b-a3b-ud-q4_k_xl.json`): the RTX 3090 with an expert cache of ~9,800 slots (19.0 GiB),
the RTX 5070 Ti and the other RTX 3090 as tiers, every expert on a GPU after the first requests, a prompt of more than
one chunk in two stages (the 5070 Ti running each chunk's layers 16-39) and a one-chunk part of 8K tokens or more in two
halves, K and V in int8, the Engram table read from the drive, the file's MTP block drafting (Qwen's update of
2026-12-07); and the same with
RadixArk's DFlash2 drafter in the block's place (`--drafter dflash-Qwen4-35B-A3B-Q8_0.gguf`, windows of up to 6
tokens). Mainline llama.cpp at 5303dd9c7 with PR #33695 merged (the DFlash2 drafter's features; build 13202) on the
RTX 5070 Ti and the RTX 3090, `--fit` placing every layer on a GPU, q8_0 K and V, 200,192 cells: without drafts, with
the MTP block's (`--spec-type draft-mtp`, up to 3) and with the DFlash2 drafter's (`--spec-type draft-dflash2`, up to
7, the drafter's block). The same requests through each server's API, greedy, the prompt cache off (on for the
follow-up turn).

| | llama.cpp | llama.cpp, MTP drafts | llama.cpp, DFlash2 drafts | Lamina | Lamina, DFlash2 drafts |
|---|---|---|---|---|---|
| Generation: code, 39-token prompt (t/s) | 121.1 | 158.2 | 183.6 | 267.1 | 266.1 |
| Generation: thinking (3,000 tokens) | 124.6 | 146.3 | 155.2 | 205.8 | 232.3 |
| Edit: prompt / generation (t/s) | 4,217 / 123.9 | 3,777 / 204.1 | 3,897 / 252.4 | 3,886 / 462.2* | 4,080 / 491.7* |
| 16K-token prompt / generation after it (t/s) | 6,292 / 118.4 | 4,840 / 158.6 | 5,054 / 138.2 | 7,662 / 227.8 | 7,433 / 238.4 |
| 32K-token prompt / generation after it | 6,426 / 118.8 | 4,907 / 156.1 | 5,103 / 135.8 | 9,193 / 219.2 | 9,195 / 212.1 |
| 64K-token prompt / generation after it | 6,305 / 110.1 | 4,712 / 129.8 | 4,953 / 112.4 | 10,331 / 219.0 | 10,300 / 213.4 |
| 131K-token prompt / generation after it | 5,884 / 108.4 | 4,324 / 130.5 | 4,616 / 117.5 | 10,877 / 202.3 | 10,875 / 201.1 |
| A follow-up turn after the 16K prompt: its 32 new tokens / generation | 0.13 s / 118.5 | 0.15 s / 122.7 | 0.17 s / 113.2 | 0.07 s / 211.6 | 0.06 s / 195.5 |

Tokens a pass: Lamina's MTP block 2.2-3.2, its DFlash2 drafter 2.4-3.2; llama.cpp's MTP drafts 2.7-3.1 (4.0 on the
edit), its DFlash2 drafts 2.6-4.2 (5.8 on the edit). At llama.cpp's default of 3 DFlash2 drafts: code 168.4 t/s,
thinking 152.6, the edit 207.1, after 16K / 32K / 64K / 131K 145.3 / 143.4 / 121.7 / 120.6. Lamina's generation after a
131K-token prompt is 76% of its speed after a short one, with either drafter (llama.cpp's 90% without drafts, 82% with
MTP drafts, 64% with DFlash2's: its layers see the last 2,048 positions). Single runs: Lamina's generation after
16-131K spread ±5% between runs here, the thinking task's more (206-229 t/s in five runs with the MTP block, 2.2-2.7
tokens a pass): the greedy texts part at near-ties, and the drafts passed with them. In two rounds of each drafter
after 64K / 131K the MTP block made 204 / 196 tok/s, DFlash2 203 / 201. Short prompts read about as fast as llama.cpp's
(the edit's 2,444 tokens 3,795-4,185 t/s in four runs here, llama.cpp's 4,177-4,217): one chunk on the RTX 3090.

\* With prompt lookup, 7.6 tokens a pass.

Agreement with llama.cpp (along llama.cpp's own greedy text): argmax 99.50% / 97.92% / 98.33% of the positions on the
code request, the thinking task and after the 16K prompt (400 / 1,200 / 300), mean KL 3.2e-3 / 5.7e-3 / 5.4e-3 (the
16K prompt in one stage: 97.33%, 6.2e-3); Lamina in one-token windows against its four-token windows, its own
rounding's spread, 98.25% / 98.75% / 98.0%, 1.3e-3 / 4.0e-3 / 3.3e-3.

## Hy4-flash

The engine's hy4 path (`src/hy4`) on AngelSlim's Q4_K_M (42 layers, 512 routed experts a layer, 83.4 GiB of them),
measured on 2026-11-20. Lamina with its config (524,288 cells, K and V in q8_0, Tencent's DFly2 drafter up to 4 tokens
a window, prompt lookup): the experts on the main RTX 3090 (68 a layer), the RTX 5070 Ti (79), the other RTX 3090 (130)
and in RAM, a part of 8,192 tokens or more in chunks of 16,384 rows run in two overlapped halves. llama.cpp: PR #32517
(build 12473, commit 0a054d0b0), 72,000 cells, the dense weights on the main 3090, the experts of layers 1-4 there too,
5-14 on the other 3090, 15-20 on the 5070 Ti, the rest on the CPU (with every expert on the CPU it measured the same).
The same requests through each server's API, greedy, Lamina's conversation cache off, a short request between the
fill prompts (prefixes of one text) so that each is read whole.

| | llama.cpp | Lamina |
|---|---|---|
| Generation: code, 38/41-token prompt (t/s) | 8.2 | 44.0 |
| Generation: thinking (3,000 tokens) | 8.2 | 43.1 |
| Edit: prompt / generation (t/s) | 67 / 8.2 | 1,132 / 49.7 |
| 16K-token prompt / generation after it (t/s) | 71 / 8.2 | 1,716 / 45.6 |
| 32K-token prompt / generation after it (t/s) | 68 / 8.0 | 1,954 / 41.7 |
| 64K-token prompt / generation after it (t/s) | 60 / 7.6 | 1,835 / 36.0 |

Lamina's drafts: 7.0 tokens a verify pass on the edit (lookup quotes the prompt), 2.1 on the thinking task, 3.1-3.6
after the fill prompts. An agent's session replayed through the server (pi, 20 requests to 25K tokens of context):
19.4-19.7 ms a token (50.8-51.5 tok/s), 9.3 J a token on the three cards and the CPU, its prompts 30 s. VRAM after the
runs: the main 3090 23.0 GiB, the other 22.2, the 5070 Ti 14.7 (the desktop's 0.7 in it).

Agreement with llama.cpp (K and V in q8_0 in both engines): Lamina forced along llama.cpp's
own greedy text, the next-token distributions' mean KL 9.5e-4 / 3.1e-3 / 2.1e-6 / 6.0e-3 (a short coding request, the
thinking task, the edit, after the 16K prompt; 200 / 400 / 400 / 200 positions), the argmax agreeing at 99.5% /
97.75% / 100% / 97% of them.

## Inkling 2 Mini

The engine's inkling2 path (`src/inkling2`) on unsloth's UD-IQ4_XS (24 layers of which 12 run three times a token,
128 experts a layer with 8 used; the experts NVFP4 in layers 0-19, the attention's matrices Q8_0; the repository's
files of 2026-11-23, in mainline llama.cpp's layout), both engines measured on 2026-11-25, the whole model on the main
RTX 3090 in both, K and V in FP16. Lamina on that card alone (the context what its VRAM holds: 184,320 tokens beside
the drafter; prompts in chunks of 1,024 rows that grow to 4,096 while the card's free VRAM holds their buffers; the
model's drafter, DSpark, found beside the model, and the prompt lookup). llama.cpp: mainline at 33aeb17f8 (build
12720: the files' layout since PR #32694, DSpark since #32218), `-ub 512`, a context of 32,768; for the 86K prompt
98,304 with K and V in q8_0, which still passes the card's VRAM (24,278 MiB), so its numbers there are not clean; with
the drafter (`--spec-type draft-dspark`) its drafts of up to 3 / up to 7 tokens. The same requests through each server's API,
greedy, Lamina's conversation cache off. The last
column is this PC's config: the model's looped layers on the RTX 5070 Ti beside that card (the second table
below).

| | llama.cpp | llama.cpp, drafter (3 / 7) | Lamina, no drafts | Lamina | Lamina, this PC's config |
|---|---|---|---|---|---|
| Generation: code, 31-token prompt (t/s) | 58.6 | 72.6 / 52.4 | 123.3 | 149.1 | 199.4 |
| Generation: thinking (3,000 tokens) | 58.7 | 72.2 / 58.4 | 122.3 | 184.3 | 219.5 |
| Edit: prompt / generation (t/s) | 893 / 56.0 | 99.0 / 102.1 | 3,414 / 119.0 | 3,362 / 356.8 | 4,861 / 421.4 |
| 21K-token prompt / generation after it (t/s) | 665 / 51.8 | | 3,514 / 109.7 | 3,493 / 257.0 | 5,426 / 323.7 |
| 86K-token prompt / generation after it (t/s) | 191 / 25.1 | | 2,910 / 82.6 | 2,896 / 166.7 | 4,611 / 195.5 |

A window of 6 rows or more takes its Q8_0 products on the int8 tensor cores, which round apart from a row at a time's
(below that a window's rows leave what a row at a time leaves, to the bit), so a greedy text with drafts may part
from the one without at a near tie: the code answer is another text since (2.04 tokens a verify pass where the one
before kept 2.40: 152.2 tok/s on 2026-11-24, 164.3 with `LAMINA_INK_MMA=0`), the thinking one too (2.92 against 2.79:
189.7, 181.2). (Lamina's columns with drafts were measured with the drafter in mainline's layout, which the
repository has shipped since 2026-11-23: the same weights, its head folded in fp64; the day before, with unsloth's
first file, 152.2 / 189.7 / 356.0 and 190.7 / 220.0 / 422.3.)
Sampled at temperature 0.7 the speeds are the greedy ones within 3% (the sampler runs on the GPU). Its drafter
keeps as many of its drafts as llama.cpp's (three a window: 46% and 47% after the short prompt and thinking, 92% on
the edit; llama.cpp 49%, 50% and 89%), and goes on only while their joint probability stays at 0.5 (0.7 until
2026-11-22, where those shares were counted: an agent's session takes 5-6% less time a generated token at 0.5).
Its layer without a window keeps the context cells of the last 131,072 positions (32,768 until 2026-11-23: after
the 86K-token prompt a window's pass kept 3.20 tokens where it keeps 3.54 - 144 and 168 tok/s in the two columns),
and a block reads the model's head once for its drafts (since the same day: 2% of the two columns).

To the API in 7.1 s with the drafter (6.3 without; the model loaded in 4.9; llama.cpp 6.4 and 6.0); 16,230 MiB of
VRAM at a short context, ~0.75 GiB more with the drafter (llama.cpp 19,422 with its 32,768 cells allocated, 20,908
with the drafter); the server ~1.1 GB of RAM. Lamina's prompt cache: a 21K-token prompt's follow-up in 0.2 s, a parked
22K-token conversation back in 0.4 s.

Agreement with llama.cpp: Lamina forced along llama.cpp's own greedy text, the argmax
agreeing at 97.5% / 98.25% / 99.5% of the positions (the short prompt, thinking, the edit; 200 / 400 / 400), mean KL
2.1e-3 / 2.0e-3 / 1.3e-3; after the 21K prompt 96.9% and 1.3e-2 (64 positions), where llama.cpp forced along its own
text at another batch size (`-ub 64`, `-ub 256`) agrees with itself at 96.9-100% and 5.5e-3 to 1.1e-2 (after the
edit 99.5-99.75% and 1.4e-3 to 1.6e-3). Unsloth's fork b12572, the reference until 2026-11-24, gave the same within
those bounds (98.0% / 97.75% / 99.5%, 96.9% after 21K); its greedy texts and mainline's part at a near tie after 22
to 56 tokens. A prompt chunk's experts read their activations as halves on
this card (the FP16 tensor cores; llama.cpp and Lamina's shorter parts round them to 8 bits): a sum's error against
exact arithmetic is 2,000 times smaller there.

The layers over two cards (a later card's `layers=6-17`: the repeated layers, half of the weights and three
quarters of a token's layer applications; a prompt's chunks on the two cards at once), through the API with drafts
and the conversation cache off on 2026-11-22 (this PC's config on 2026-11-25), against the RTX 3090 alone then (162 /
176 / 338 tok/s for code / thinking / an edit, prompts at 3,258 / 3,376 / 2,800 tok/s at 2.9K / 21K / 86K tokens;
on 2026-11-25 149 / 184 / 357 and 3,362 / 3,493 / 2,896):

| The first card, the card with layers 6-17 | Code / thinking / an edit | Prompts at 2.9K / 21K / 86K | Context in FP16 on the two |
|---|---|---|---|
| RTX 3090 (4 lanes), RTX 5070 Ti (16 lanes) with 4 GiB left free and its clocks locked at 2,900 MHz: this PC's config | 199 / 220 / 421 | 4,861 / 5,426 / 4,611 | 397,312 |
| the same at the driver's lower clock (~2,150 MHz: it picks either) | 174 / 198 / 371 | 4,014 / 5,039 / 4,430 | 405,504 |
| RTX 5070 Ti, RTX 3090 | 177 / 190 / 345 | 3,402 / 3,728 / 3,271 | 462,848 |
| RTX 3090, the other RTX 3090 (4 lanes each, its clocks locked) | 163 / 179 / 312 | 3,252 / 3,546 / 3,143 | 778,240 |

Each card works a part of a token and stays under its power cap, and on a prompt the two work at once. The two
hold the cells of as many tokens as the fuller one has room for beside its layers, and the other holds older
cells in what it has free; cards after them hold more: the config's other RTX 3090 brings it to the model's
1,048,576 tokens. There it reads 171K tokens at 3,786 tok/s (the 3090 alone: 2,246) and, the engine alone, 341K
tokens at 3,025 with 128 tok/s after them (the 3090 with its cells over the other cards: 2,008 and 100). An agent's
session replayed (20 requests to 28.5K tokens, the cache on): 50.8 s, prompts at 3,543 tok/s and 4.04 ms a
generated token, 475 W while generating; the 3090 alone 61.3 s, 2,617 tok/s and 5.58 ms, 317 W. Two cards of one
generation give one card's logits to the bit; the 3090 and the 5070 Ti agree with llama.cpp as one card does
(99.5% of the argmaxes after the edit prompt, as one card).

A card smaller than the model: the RTX 5070 Ti (16 GB, the card the desktop draws on) alone with the same file (15.7
GB). Lamina keeps the experts in RAM and the ones used most on the card (2,330 of the 3,072 at the start, fewer as
the context grows; 2-5% of a token's routed experts are the CPU's); llama.cpp as it fits the model by itself
(`--fit on`, its default), and with its cache of experts in VRAM (`--cpu-moe --moe-cache-mib 1600`: what `--fit`
leaves free there above its 1 GiB; mainline takes no `auto`). The same requests, greedy, Lamina with its drafts
(llama.cpp on 2026-11-25, two runs each):

| | llama.cpp | llama.cpp, expert cache | Lamina |
|---|---|---|---|
| Generation: code, 31-token prompt (t/s) | 22.1-22.8 | 12.3-12.6 | 140 |
| Generation: thinking (3,000 tokens; llama.cpp 400) | 22.7 | 12.7 | 197 |
| Edit: prompt / generation (t/s) | 388-406 / 22.3-22.5 | 353-378 / 12.1-12.3 | 3,629 / 300 |
| 21K-token prompt / generation after it (t/s) | | | 3,966 / 160 |
| 86K-token prompt / generation after it (t/s) | | | 3,563 / 86 |

(Lamina with the card's `clocks=2900-3090/0`: it waits for the CPU's experts a part of the time, and the driver
left to itself runs it at 2,900 MHz at some times and at ~2,150 at others - 130 / 172 tok/s, 3,212 / 273, 3,865 /
158 and 3,546 / 75 then.)

The experts in RAM that a prompt's next layer application is to read go up to the card while it computes the
current one's, and a long prompt's chunks grow in the VRAM of the experts used least, which are back before the
first token after it: that card reads prompts faster than the RTX 3090 that holds the whole file (its tensor cores
take the experts' 4-bit format as it is). An agent's session replayed there (20 requests, a context of up to 28.5K
tokens): prompts at 2,870 tok/s, generation at 172-193 tok/s by the text written. With 6 GiB of the experts on a card (a 12 GB card's share, set on the RTX 3090 with
`--expert-cache 6G`, on its 4 lanes: 11-21% of the routed experts the CPU's) the session reads prompts at 964 tok/s
and generates at 106; with every expert on that card 2,644 and 171. Agreement with llama.cpp
is the same with experts in RAM (98% / 99.75% of the argmaxes at 6 GiB, 99% / 99.25% at 2 GiB: the short prompt /
the edit).

## Gemma 4

The engine's gemma4 path (`src/gemma4`) on unsloth's QAT files of E2B, E4B (per-layer inputs; their later layers on
the K and V of earlier ones), the 12B, the 26B-A4B (128 experts a layer, 8 used) and the 31B (UD-Q4_K_XL: Q4_0
throughout; 2.4 / 3.9 / 6.2 / 13.3 / 16.1 GiB), measured on 2026-12-12, the whole model on one RTX 3090 in both engines
(E2B's and E4B's per-layer inputs' table in RAM in both), K and V in FP16. Lamina with the preset's settings (`lamina
serve -m`: the context what the card holds above its reserve, E2B's and E4B's 131,072 tokens, the 12B's and the
26B-A4B's 262,144, the 31B's 55,296; prompts in chunks of 4,096 rows on every size but the 31B, which leave the VRAM for
them beside their whole context, 1,024 on the 31B; the QAT repository's MTP drafter `mtp-*.gguf` found beside the
model, 3 drafts a step) and without the drafter. Mainline llama.cpp build
11606 (`-ub 512`, its default; a context of 98,304 tokens, the 31B's 65,536; with the drafter `--spec-type draft-mtp`,
up to 3 drafts; its prompts at larger micro-batches below the tables). The same requests through each server's API,
greedy, Lamina's conversation cache off. The long prompt is 78,022 tokens, the 31B's 40,197 (its context in Lamina).

| E2B | llama.cpp | llama.cpp, drafter | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Generation: code, 30-token prompt (t/s) | 243.2 | 402.9 | 276.6 | 510.7 |
| Generation: thinking (2,900-3,000 tokens) | 239.0 | 372.4 | 267.2 | 444.4 |
| Edit: prompt / generation (t/s) | 9,398 / 239.2 | 8,716 / 488.7 | 14,559 / 264.8 | 14,891 / 639.4 |
| 19.6K-token prompt / generation after it (t/s) | 8,451 / 210.2 | 8,064 / 294.8 | 11,739 / 257.1 | 11,768 / 405.1 |
| 78K-token prompt / generation after it (t/s) | 5,057 / 177.1 | 4,885 / 244.4 | 6,429 / 195.1 | 6,403 / 312.5 |

| E4B | llama.cpp | llama.cpp, drafter | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Generation: code, 30-token prompt (t/s) | 152.1 | 301.0 | 178.3 | 346.4 |
| Generation: thinking (2,800-3,000 tokens: some end their answer) | 149.3 | 296.0 | 173.8 | 336.0 |
| Edit: prompt / generation (t/s) | 6,040 / 146.6 | 5,678 / 368.2 | 7,921 / 172.4 | 7,873 / 458.1 |
| 19.6K-token prompt / generation after it (t/s) | 5,751 / 134.3 | 5,501 / 218.2 | 7,166 / 160.6 | 7,182 / 267.1 |
| 78K-token prompt / generation after it (t/s) | 3,936 / 105.7 | 3,808 / 171.5 | 4,748 / 118.3 | 4,766 / 203.1 |

| 12B | llama.cpp | llama.cpp, drafter | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Generation: code, 30-token prompt (t/s) | 86.0 | 183.9 | 91.7 | 229.7 |
| Generation: thinking (3,000 tokens) | 83.2 | 159.8 | 87.0 | 192.7 |
| Edit: prompt / generation (t/s) | 2,518 / 81.7 | 2,395 / 193.6 | 3,385 / 85.8 | 3,398 / 228.9 |
| 19.6K-token prompt / generation after it (t/s) | 2,525 / 78.7 | 2,452 / 148.9 | 2,934 / 84.5 | 2,953 / 175.6 |
| 78K-token prompt / generation after it (t/s) | 1,746 / 72.1 | 1,709 / 123.6 | 2,016 / 75.4 | 2,036 / 142.9 |

| 26B-A4B | llama.cpp | llama.cpp, drafter | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Generation: code, 30-token prompt (t/s) | 144.3 | 261.1 | 177.4 | 307.5 |
| Generation: thinking (3,000 tokens) | 138.0 | 243.1 | 165.6 | 273.2 |
| Edit: prompt / generation (t/s) | 3,415 / 135.6 | 3,255 / 285.1 | 7,054 / 162.9 | 7,210 / 326.5 |
| 19.6K-token prompt / generation after it (t/s) | 3,668 / 128.4 | 3,520 / 220.5 | 6,338 / 154.8 | 6,346 / 240.9 |
| 78K-token prompt / generation after it (t/s) | 2,590 / 114.7 | 2,514 / 163.8 | 3,924 / 123.1 | 3,933 / 186.2 |

| 31B | llama.cpp | llama.cpp, drafter | Lamina, no drafts | Lamina |
|---|---|---|---|---|
| Generation: code, 30-token prompt (t/s) | 37.2 | 82.2 | 36.7 | 102.5 |
| Generation: thinking (2,800-2,900 tokens: each ends its answer) | 35.8 | 76.0 | 35.4 | 90.1 |
| Edit: prompt / generation (t/s) | 1,009 / 35.0 | 967 / 90.2 | 1,232 / 35.1 | 1,232 / 107.2 |
| 19.6K-token prompt / generation after it (t/s) | 1,001 / 33.3 | 984 / 66.8 | 1,083 / 33.1 | 1,085 / 76.9 |
| 40K-token prompt / generation after it (t/s) | 866 / 31.4 | 854 / 61.0 | 926 / 30.9 | 928 / 68.6 |

The drafters keep as many drafts in both engines (3.45 / 3.08 / 3.74 tokens a pass on the 12B's code, thinking and edit;
llama.cpp 3.37 / 3.02 / 3.74): Lamina's lead with drafts comes from a cheaper verify pass. A window's rows go through
the model in one pass, its products on MMVQ kernels that read each weight once for the window's rows; the full layers'
attention (one KV head of 512 dims on the 12B) on the tensor cores, split over chunks of 256 cells, the window layers'
over chunks of 64. Prompts: the matrix products on llama.cpp's MMQ, the attention on the tensor cores; at 78K tokens
half of the 12B's prompt time is the full layers' attention. The 31B's chunks stay at 1,024 rows where its context fills
the card (2,048 read the 19.6K prompt 5% faster but leave 7,680 tokens less context); with a smaller `--max-context`
they grow too. llama.cpp reads the long prompts faster at larger micro-batches: at `-ub 2048` the 12B's 19.6K / 78K
tokens at 2,648 / 1,867 tok/s, the 26B-A4B's at 4,790 / 3,221 (at `-ub 1024` 2,673 / 1,783 and 4,338 / 2,899); the 31B
at `-ub 1024` 1,041 / 904 (at 2,048 its buffers pass the card's VRAM); E2B's at `-ub 1024` 9,016 / 5,232 and at 2,048
9,097 / 5,175, E4B's 5,997 / 4,024 and 5,943 / 3,940.

VRAM after the runs, E2B to the 31B: Lamina 3,434 / 6,122 / 13,318 / 21,696 / 23,078 MiB (the context allocated whole
at the start: every size's but the 31B's, beside their 4,096-row chunks' buffers; the drafter ~0.25 GiB, E2B's and
E4B's 0.04; E2B's and E4B's per-layer inputs' table in 1.2 / 1.5 GiB of pinned RAM), llama.cpp 2,306 / 4,574 / 8,906 /
16,330 / 23,312 (98,304 cells, the 31B's 65,536; with its drafter about as much). The pictures' encoder (the
repository's `mmproj-F16.gguf`) keeps ~1.1 GiB of its own beside the engine on the card it runs on: on the 31B's card it
takes ~15,000 tokens of context.

Agreement with llama.cpp: Lamina forced along llama.cpp's own greedy text, the argmax agreeing at 99.5% / 99.25% / 100%
of the positions on the 12B (the short prompt, thinking, the edit; 200 / 400 / 400), mean KL 2.0e-3 / 1.7e-3 / 5.6e-6;
the 26B-A4B 97.5% / 98.0% / 100%, 2.4e-3 / 1.5e-3 / 3.2e-4; the 31B 100% / 99.75% / 100%, 7.8e-4 / 5.8e-4 / 3.4e-7;
E2B 100% / 98.5% / 100%, 3.0e-3 / 2.8e-3 / 1.3e-5; E4B 99.0% / 99.0% / 99.25%, 1.6e-3 / 1.8e-3 / 8.1e-4. Every argmax
that differs is a near tie in one engine or both. On E2B and E4B llama.cpp's CPU backend, forced along its CUDA run's
text, differs from that run as much (mean KL 2.5e-3 on E2B's short prompt, 1.4e-3 and 1.9e-3 on E4B's short prompt and
thinking), and Lamina stands closer to the CPU run than llama.cpp's CUDA run does (6.2e-4; 2.6e-4 and 2.8e-4).
Pictures: the CPU encoder's rows equal mtmd's to the bit on the 12B, the 26B-A4B and the 31B, the GPU encoder's within
1%; the picture questions 11 of 11 on those three and on E2B, 10 of 11 on E4B, the same answers as llama.cpp's (an
option's probability within 0.03 of llama.cpp's).

The other files of unsloth's non-QAT 12B, 26B-A4B and 31B repositories, spot checks of 2026-12-12: generation after
the 30-token code prompt without drafts (Lamina's engine generating, llama.cpp's server writing the reference text it
is checked along), the agreement as above (the short prompt, thinking and the edit where all three ran). A file one
RTX 3090 does not hold runs over several cards in both: llama.cpp over the three by their memory (`--device`), Lamina
over the fewest of the preset's cards that hold it (the RTX 3090, the RTX 5070 Ti, the other RTX 3090), each card's
bytes in proportion to its free VRAM.

| File | Lamina's cards | Generation, llama.cpp / Lamina (t/s) | Argmax agreement | Mean KL |
|---|---|---|---|---|
| 12B Q4_0 | one | 79.6 / 89.0 | 99.0% / 98.0% / 100% | 6.3e-3 / 4.8e-3 / 1.4e-6 |
| 12B Q4_1 | one | 75.3 / 84.1 | 99.0% / 98.5% / 100% | 5.3e-3 / 3.1e-3 / 3.1e-6 |
| 12B UD-Q2_K_XL | one | 74.2 / 86.7 | 99.0% / 98.5% / 100% | 3.0e-3 / 2.4e-3 / 2.0e-3 |
| 12B UD-Q8_K_XL (F16 and BF16 matrices) | one | 48.5 / 52.7 | 98.5% / 99.0% / 100% | 1.8e-3 / 4.6e-4 / 1.1e-7 |
| 12B BF16 | two | 31.5 / 33.5 | 100% / 100% / 100% | 7.1e-6 / 6.2e-6 / 6.7e-8 |
| 26B-A4B MXFP4_MOE | one | 104.6 / 131.7 | 100% / 98.75% / 100% | 2.0e-3 / 2.0e-3 / 1.5e-7 |
| 26B-A4B Q8_0 | two | 63.9 / 117.2 | 100% / - / 100% | 8.1e-4 / - / 4.6e-7 |
| 26B-A4B UD-Q8_K_XL (BF16 experts in a layer) | two | 89.7 / 127.4 | 100% / 99.25% / 100% | 1.2e-3 / 1.2e-3 / 3.3e-7 |
| 26B-A4B BF16 (BF16 experts) | three | 43.6 / 57.4 | 100% / - / 100% | 4.9e-5 / - / 8.9e-8 |
| 31B UD-IQ2_XXS | one | 38.7 / 43.2 | 100% / 99.25% / 99.75% | 4.3e-4 / 4.8e-4 / 7.5e-3 |
| 31B Q5_K_M | two | 20.8 / 34.4 | 99.5% | 4.3e-4 |
| 31B Q8_0 | three | 22.5 / 24.1 | 100% | 2.7e-4 |

The Q4_1 and F16 files' KL is higher than the BF16 file's for llama.cpp's own rounding on this card: its Q4_1 dot
products multiply the two scales in halves, and its F16 products sum in halves; Lamina's sums are floats (BF16, where
both engines sum floats, agrees to 7e-6). The 31B's BF16 (57 GiB) is more than these three cards hold.

Google's own GGUFs (`google/gemma-4-<size>-it-qat-q4_0-gguf`, 2026-12-12: the QAT weights in Q4_0, the embedding and
E2B's and E4B's per-layer inputs in Q6_K), each on one RTX 3090, checked the same way, and the picture questions with
their own projectors (BF16; the 12B's without a tower) in both engines:

| File | Generation, llama.cpp / Lamina (t/s) | Argmax agreement | Mean KL | Pictures right, Lamina / llama.cpp |
|---|---|---|---|---|
| E2B | 181.4 / 239.6 | 98.0% / 98.5% / 100% | 3.3e-3 / 2.8e-3 / 5.7e-5 | 11 / 11 |
| E4B | 125.2 / 160.3 | 96.5% / 99.5% / 99.75% | 1.9e-3 / 2.4e-3 / 6.9e-4 | 10 / 10 |
| 12B | 77.3 / 87.1 | 98.5% / 99.0% / 100% | 2.1e-3 / 1.6e-3 / 3.8e-5 | 11 / 11 |
| 26B-A4B | 122.7 / 160.5 | 99.5% / 98.75% / 100% | 1.4e-3 / 1.6e-3 / 5.8e-5 | 11 / 11 |
| 31B | 37.0 / 36.6 | 99.5% / 99.25% / 100% | 6.6e-4 / 5.4e-4 / 3.5e-7 | 11 / 11 |

The same answers in both engines, an option's probability within 0.015. The repositories hold no drafter; the
12B with unsloth's QAT drafter (`--drafter`) drafted 3.37 / 3.19 / 3.72 tokens a pass on the code, thinking and edit
requests (unsloth's QAT file 3.45 / 3.08 / 3.74), 216 / 192 / 220 tok/s.

## Features

| | llama.cpp | Strata | Lamina |
|---|---|---|---|
| Model files | any GGUF of the model | ISTA-DASLab's GSQ-RCO sizes (Q2_0 to IQ3_S), their Coder, Swift 1.5 (i-quant and Q2_0 experts); unsloth's UD-Q4_K_XL and UD-IQ4_XS | any GGUF of the family it reads, with `lamina serve -m`: ISTA-DASLab's IQ3_S, unsloth's UD-Q4_K_XL and most of unsloth's other quants (K-quant, Q5_0, Q5_1 and Q8_0 experts; not UD-IQ1_S, whose one layer has two gate/up formats, nor BF16) and Agention's Gyro-L (trellis experts in a Hadamard basis) |
| Speculative decoding | none: no graph for this model's MTP layer | the MTP layer's drafts, up to 3 a pass; prompt lookup (up to 5 tokens where it pays) | the MTP layer's drafts; prompt lookup (up to 7 tokens after a 16+-token match) |
| Several GPUs | a layer or row split | a layer split, each card holding its layers' experts; helper expert caches on up to three more cards (experimental) | up to three more cards as expert tiers, each its share of every layer; the first also the next layer's likely experts copied ahead, the prompt's experts the main card lacks and part of the output head; prompts of several chunks in two or three stages, one on each card |
| Experts in VRAM | a fixed placement | ranked by use, updated every 4 verify passes | ranked by use on every card, updated every pass |
| KV cache | 8-bit, in VRAM | 8-bit, in RAM past 32K cells; 4-bit options | 8-bit, in VRAM; 4-bit options (q4_0, k8v4) in the tensor-core attention |
| Prompt cache | the live slot, states saved to RAM | the live session, checkpoints at turns and every 16K tokens, a replaced conversation parked in RAM | the live sequence, checkpoints at turns and chunks spread back from the end, replaced conversations kept in RAM with their K/V, a kept conversation's start lent to another that shares it |
| Sampling, APIs | full; OpenAI and Anthropic | per request; OpenAI and Anthropic, a web app, MCP tools | Strata's |
