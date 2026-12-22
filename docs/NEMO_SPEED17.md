# NemoChonk Speed17 Peer Overlap

Speed17 overlaps RTX 3080 Ti mixer execution with RTX 5060 Ti native FP4 resident expert execution during prompt prefill in `src/nemochonk/nemo_engine.cpp`. It ships via `scripts/serve-nemochonk-peer-fp4.sh` with `LAMINA_NEMO_PEER_OVERLAP=1`, while `0` restores the previous schedule. Cold expert handling, quantization and precision rules, decode code, and 524288 FP8 KV context capacity are unchanged. The release tag is `speed17-overlap-20261222`, and `speed16-mixer-20261222` is the previous rollback target via `scripts/promote-nemochonk.sh --rollback`. Artifact names referenced below refer to local files under `build/speed17/` that are not published.

## Method

For a prompt split into `K` 1024-token subchunks with `P` subchunks per panel, whenever `K > P` the RTX 3080 Ti runs the recurrent mixer on the next subchunk while the RTX 5060 Ti processes FP4 resident experts for the previous panel concurrently. The final panel waits only for latent and routing completion before launching resident peer work. An initial sweep compared `P=1`, `P=2`, `P=4`, and `P=8` against `P=0` (`full/result.out`), and `P=1` was selected.

## Verification

Kernel checks passed (`verify.log`). On the 9237-token input, pre-atomic resident peer rows were replayed byte-exact across all 28 layers, matching 4,803,729 rows across the four initial sweep variants (`raw.log`) and another 1,201,023 rows on the final build after moving the last-panel wait earlier (`tail.log`). Debug replay with `instrument.py` also verified the first-layer FP4 pack as byte-exact across 7,537,392 bytes.

## Controlled Results

Final timing ran AEEA within one model load using 776 main-GPU experts, 4320 peer-GPU experts, an MTP cache of 32 experts, and 32 generated tokens per trial, with verification disabled after the untimed warmup (`tail.out`). Arm A is `LAMINA_NEMO_PEER_OVERLAP=0` and arm E is `LAMINA_NEMO_PEER_OVERLAP=1`.

| Case | Tokens | Arm A (t/s) | Arm E (t/s) | Delta |
| --- | --- | --- | --- | --- |
| tool4k | 4096 | 2429 | 2475 | +1.9% |
| odd | 9237 | 2984 | 3217 | +7.8% |
| tool12k | 12288 | 3422 | 3615 | +5.6% |
| tool32k | 32768 | 3830 | 4127 | +7.8% |

Across 8 runs and 116,778 prompt tokens per arm, aggregate prefill throughput rose from 3449 to 3680 t/s (+6.7%). Observed decode throughput was 80.05 t/s in arm A versus 78.49 t/s in arm E (-1.9%), and no decode speedup is claimed. The most likely next token matched, though logit values varied between runs, and greedy 32-token generations matched on the 9237-token and 32k cases. Some generated token differences appeared on the 4k and 12k cases even between A/A runs, so end-to-end exactness is not guaranteed.

## Live Results

Live HTTP runs on port 8080 compared separate server loads with 4353 peer experts on speed16 and 4330 peer experts on speed17 across the same nine SHA-matched questions (`speed16.results.jsonl` and `speed17.results.jsonl`), and both answered 9/9 identically. Across the eight fresh prompts totaling 168,959 tokens, prefill time dropped from 48.4324 to 45.4989 s, raising prefill throughput from 3489 to 3713 t/s (+6.4%), while total 9-request wall time fell from 53.337 to 51.891 s (~2.7% shorter). The cached followup reused 32,320 tokens and processed 144 new tokens in 309.1 ms on speed16 versus 331.6 ms on speed17.

Live generation throughput was 117.2 t/s on speed16 versus 91.8 t/s on speed17 on the matched run with different history and draft acceptance (333/404 versus 269/371). On speed17, a cached repeat reached 118.3 t/s (`speed17repeat.results.jsonl`) and a warm run with different headers, eight uncached prompts, and one followup reached 115.0 t/s (`speed17warm.results.jsonl`), both scoring 9/9, and no claim is made that warmup alone explains the differences. On the new build alone, a 42,510-token prompt prefilled in 11.4833 s with correct retrieval, followed by a correct cached followup reusing 42,368 tokens (`long.log`). These limited retrieval tests do not provide a general quality guarantee, and the full 524,288-token capacity was not tested.
