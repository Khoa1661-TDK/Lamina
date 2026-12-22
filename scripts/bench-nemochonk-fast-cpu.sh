#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <token_ids_file> [out_dir]" >&2
  exit 2
fi

TOKEN_IDS="$1"
if [[ ! -f "${TOKEN_IDS}" || ! -r "${TOKEN_IDS}" ]]; then
  echo "error: token_ids file not found or unreadable: ${TOKEN_IDS}" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="${ROOT}/build/lamina-engine"
if [[ ! -x "${ENGINE}" ]]; then
  echo "error: engine binary not found or not executable: ${ENGINE}" >&2
  exit 2
fi

DEFAULT_MODEL="${HOME}/.local/share/lamina-nemochonk/models/nemochonk-nano-heretic-mxfp4/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
MODEL="${MODEL:-${DEFAULT_MODEL}}"
export LAMINA_NEMO_PEER_EXPERT_CAP="${LAMINA_NEMO_PEER_EXPERT_CAP:-4384}"

if [[ $# -eq 2 ]]; then
  OUT_DIR="$2"
  mkdir -p "${OUT_DIR}"
else
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bench-nemochonk-fast-cpu.XXXXXX")"
fi

CTRL_OUT="${OUT_DIR}/control.out"
CTRL_LOG="${OUT_DIR}/control.log"
CAND_OUT="${OUT_DIR}/candidate.out"
CAND_LOG="${OUT_DIR}/candidate.log"

for f in "${CTRL_OUT}" "${CTRL_LOG}" "${CAND_OUT}" "${CAND_LOG}"; do
  if [[ -e "${f}" ]]; then
    echo "error: refusing to overwrite existing file: ${f}" >&2
    exit 1
  fi
done

echo "note: running two full loads from the model path (HDD I/O can dominate wall time); expert placement is capped with LAMINA_NEMO_PEER_EXPERT_CAP=${LAMINA_NEMO_PEER_EXPERT_CAP}." >&2
echo "out_dir: ${OUT_DIR}" >&2
echo "model:   ${MODEL}" >&2

run_mode() {
  local label="$1"
  local fast_cpu="$2"
  local mtp_cache="$3"
  local out_file="$4"
  local log_file="$5"

  echo "--- running ${label} (PEER_FP4=1 FAST_CPU=${fast_cpu} MTP_CACHE=${mtp_cache} PEER_EXPERT_CAP=${LAMINA_NEMO_PEER_EXPERT_CAP}) ---" >&2
  LAMINA_NEMO_PEER_FP4=1 \
  LAMINA_NEMO_FAST_CPU="${fast_cpu}" \
  LAMINA_NEMO_MTP_CACHE="${mtp_cache}" \
  LAMINA_NEMO_PEER_EXPERT_CAP="${LAMINA_NEMO_PEER_EXPERT_CAP}" \
    "${ENGINE}" \
      --native "${MODEL}" \
      --gpu "RTX 3080 Ti" \
      --gpu "RTX 5060 Ti" \
      --max-context 524288 \
      --kv fp8 \
      --drafts-per-step 1 \
      --spec-lookup 8 \
      --tokens-file "${TOKEN_IDS}" \
      --n 256 \
      >"${out_file}" 2>"${log_file}"

  echo "--- ${label} placement ---" >&2
  grep -F 'lamina nemochonk: experts (' "${log_file}" >&2 || true
  echo "--- ${label} timing ---" >&2
  grep -iE 'tok/s|tokens/s|prompt|decode|prefill|elapsed|time|ms|sec|accept|draft|mtp|cache' "${log_file}" >&2 || true
}

run_mode "control"   0 32 "${CTRL_OUT}" "${CTRL_LOG}"
run_mode "candidate" 1 64 "${CAND_OUT}" "${CAND_LOG}"

ctrl_placement="$(grep -F 'lamina nemochonk: experts (' "${CTRL_LOG}" | tail -n 1 || true)"
cand_placement="$(grep -F 'lamina nemochonk: experts (' "${CAND_LOG}" | tail -n 1 || true)"
if [[ -z "${ctrl_placement}" ]]; then
  echo "error: missing placement line in ${CTRL_LOG}" >&2
  exit 1
fi
if [[ -z "${cand_placement}" ]]; then
  echo "error: missing placement line in ${CAND_LOG}" >&2
  exit 1
fi
if [[ "${ctrl_placement}" != "${cand_placement}" ]]; then
  echo "error: placement mismatch between control and candidate" >&2
  echo "  control:   ${ctrl_placement}" >&2
  echo "  candidate: ${cand_placement}" >&2
  exit 1
fi

if ! grep -qF 'MXFP4 FP4 tensor cores: enabled (LAMINA_NEMO_PEER_FP4=1)' "${CTRL_LOG}"; then
  echo "error: MXFP4 FP4 tensor cores not enabled in ${CTRL_LOG}" >&2
  exit 1
fi
if ! grep -qF 'MXFP4 FP4 tensor cores: enabled (LAMINA_NEMO_PEER_FP4=1)' "${CAND_LOG}"; then
  echo "error: MXFP4 FP4 tensor cores not enabled in ${CAND_LOG}" >&2
  exit 1
fi
if grep -qF 'LAMINA_NEMO_FAST_CPU=1 active' "${CTRL_LOG}"; then
  echo "error: LAMINA_NEMO_FAST_CPU=1 unexpectedly active in ${CTRL_LOG}" >&2
  exit 1
fi
if ! grep -qF 'LAMINA_NEMO_FAST_CPU=1 active' "${CAND_LOG}"; then
  echo "error: LAMINA_NEMO_FAST_CPU=1 active not reported in ${CAND_LOG}" >&2
  exit 1
fi

cand_cache_line="$(grep -iE 'mtp.*cache|cache.*cap' "${CAND_LOG}" | tail -n 1 || true)"
if [[ -n "${cand_cache_line}" ]]; then
  echo "candidate cache: ${cand_cache_line}" >&2
  if [[ "${cand_cache_line}" =~ (^|[^0-9])32([^0-9]|$) ]]; then
    echo "warning: candidate MTP cache capacity fell back to 32" >&2
  fi
fi

if [[ ! -s "${CTRL_OUT}" ]]; then
  echo "error: control output is empty: ${CTRL_OUT}" >&2
  exit 1
fi
if [[ ! -s "${CAND_OUT}" ]]; then
  echo "error: candidate output is empty: ${CAND_OUT}" >&2
  exit 1
fi
if ! grep -Eq '^tokens: [0-9]+' "${CTRL_OUT}"; then
  echo "error: control output missing generated token IDs: ${CTRL_OUT}" >&2
  exit 1
fi
if ! grep -Eq '^tokens: [0-9]+' "${CAND_OUT}"; then
  echo "error: candidate output missing generated token IDs: ${CAND_OUT}" >&2
  exit 1
fi

if ! cmp -s "${CTRL_OUT}" "${CAND_OUT}"; then
  echo "error: output token IDs differ between ${CTRL_OUT} and ${CAND_OUT}" >&2
  exit 1
fi

echo "ok: outputs match (${CTRL_OUT} == ${CAND_OUT})" >&2
