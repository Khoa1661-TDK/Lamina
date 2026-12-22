#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${HOME}/.local/share/lamina-nemochonk/models/nemochonk-nano-heretic-mxfp4/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"

export LAMINA_NEMO_PEER_FP4="${LAMINA_NEMO_PEER_FP4:-1}"
export LAMINA_NEMO_FP4_PREFILL="${LAMINA_NEMO_FP4_PREFILL:-1}"
export LAMINA_NEMO_FP16_MIX="${LAMINA_NEMO_FP16_MIX:-1}"
export LAMINA_NEMO_TAIL_TAPER="${LAMINA_NEMO_TAIL_TAPER:-1}"
export LAMINA_NEMO_FAST_CPU="${LAMINA_NEMO_FAST_CPU:-1}"
export LAMINA_NEMO_PREFILL_AVX2="${LAMINA_NEMO_PREFILL_AVX2:-1}"
export LAMINA_NEMO_LONG_ATTN="${LAMINA_NEMO_LONG_ATTN:-1}"
export LAMINA_NEMO_FINE_STRIPES="${LAMINA_NEMO_FINE_STRIPES:-1}"
export LAMINA_NEMO_PREFILL="${LAMINA_NEMO_PREFILL:-1}"
export LAMINA_NEMO_LAYER_PREFILL="${LAMINA_NEMO_LAYER_PREFILL:-1}"
export LAMINA_NEMO_SUPER_CHUNK="${LAMINA_NEMO_SUPER_CHUNK:-32768}"
export LAMINA_NEMO_LAYER_MIN_ROWS="${LAMINA_NEMO_LAYER_MIN_ROWS:-4}"
export LAMINA_NEMO_MTP_CACHE="${LAMINA_NEMO_MTP_CACHE:-64}"
export LAMINA_NEMO_MTP_REUSE="${LAMINA_NEMO_MTP_REUSE:-1}"
export LAMINA_NEMO_PREALLOC="${LAMINA_NEMO_PREALLOC:-1}"
export LAMINA_NEMO_MIXER_FAST="${LAMINA_NEMO_MIXER_FAST:-1}"
export LAMINA_NEMO_PEER_OVERLAP="${LAMINA_NEMO_PEER_OVERLAP:-1}"

# Default to 8082 to avoid conflicting with the existing Cloudflare tunnel on 8080.
# Save prompt-cache state every 2048 tokens for Claude tool and conversation branches without changing 1024-token forward chunks or max checkpoint count.
exec "${ROOT}/build/lamina" serve \
  -m "${MODEL}" \
  --model-name nemochonk-nano-heretic-mxfp4 \
  --alias nemochonk-nano \
  --host 127.0.0.1 \
  --port 8082 \
  --cwd "${ROOT}" \
  --codex-compaction-cache \
  --codex-thread-titles \
  --gpu "RTX 3080 Ti" \
  --gpu "RTX 5060 Ti" \
  --max-context 524288 \
  --kv fp8 \
  --prompt-cache-every "${LAMINA_NEMO_CACHE_EVERY:-2048}" \
  --drafts-per-step 1 \
  "$@"
