#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DIR="${HOME}/.local/share/lamina-nemochonk"
RELEASES_DIR="${BASE_DIR}/releases"
CURRENT_LINK="${BASE_DIR}/current"
PREVIOUS_LINK="${BASE_DIR}/previous"
SERVICE_NAME="lamina-nemochonk.service"

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/promote-nemochonk.sh <unique-validated-name> [--stage-only]
  scripts/promote-nemochonk.sh --rollback
EOF
  exit 2
}

atomic_symlink() {
  local target="$1"
  local link="$2"
  local tmp="${link}.tmp.$$"

  rm -f "${tmp}"
  ln -s "${target}" "${tmp}"
  mv -Tf "${tmp}" "${link}"
}

check_link_path() {
  local path="$1"
  if [[ -e "${path}" && ! -L "${path}" ]]; then
    echo "error: expected symlink or absent path, found non-symlink: ${path}" >&2
    exit 1
  fi
}

do_rollback() {
  check_link_path "${CURRENT_LINK}"
  check_link_path "${PREVIOUS_LINK}"

  if [[ ! -L "${CURRENT_LINK}" || ! -L "${PREVIOUS_LINK}" ]]; then
    echo "error: both ${CURRENT_LINK} and ${PREVIOUS_LINK} symlinks must exist to roll back" >&2
    exit 1
  fi

  local old_current old_previous
  old_current="$(readlink -f "${CURRENT_LINK}")"
  old_previous="$(readlink -f "${PREVIOUS_LINK}")"

  if [[ ! -d "${old_current}" ]]; then
    echo "error: current release target does not exist: ${old_current}" >&2
    exit 1
  fi
  if [[ ! -d "${old_previous}" ]]; then
    echo "error: previous release target does not exist: ${old_previous}" >&2
    exit 1
  fi

  atomic_symlink "${old_previous}" "${CURRENT_LINK}"
  atomic_symlink "${old_current}" "${PREVIOUS_LINK}"

  echo "rolled back current: ${old_current} -> ${old_previous}" >&2
  echo "previous set to: ${old_current}" >&2

  systemctl --user restart "${SERVICE_NAME}"
  echo "restarted ${SERVICE_NAME}" >&2
}

if [[ $# -lt 1 ]]; then
  usage
fi

if [[ "$1" == "--rollback" ]]; then
  if [[ $# -ne 1 ]]; then
    usage
  fi
  do_rollback
  exit 0
fi

RELEASE_NAME="$1"
shift

STAGE_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage-only)
      STAGE_ONLY=1
      shift
      ;;
    *)
      usage
      ;;
  esac
done

if [[ ! "${RELEASE_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "error: invalid release name '${RELEASE_NAME}' (use [A-Za-z0-9][A-Za-z0-9._-]*)" >&2
  exit 2
fi

check_link_path "${CURRENT_LINK}"
check_link_path "${PREVIOUS_LINK}"

RELEASE_DIR="${RELEASES_DIR}/${RELEASE_NAME}"
if [[ -e "${RELEASE_DIR}" || -L "${RELEASE_DIR}" ]]; then
  echo "error: release already exists (refusing to overwrite): ${RELEASE_DIR}" >&2
  exit 1
fi

for bin in "${ROOT}/build/lamina" "${ROOT}/build/lamina-engine" "${ROOT}/scripts/serve-nemochonk-peer-fp4.sh"; do
  if [[ ! -f "${bin}" || ! -x "${bin}" ]]; then
    echo "error: required executable not found: ${bin}" >&2
    exit 1
  fi
done

if [[ ! -d "${ROOT}/data" ]]; then
  echo "error: required directory not found: ${ROOT}/data" >&2
  exit 1
fi

mkdir -p "${RELEASES_DIR}"

STAGE_DIR="$(mktemp -d "${RELEASES_DIR}/.staging-${RELEASE_NAME}.XXXXXX")"
cleanup() {
  if [[ -n "${STAGE_DIR:-}" && -d "${STAGE_DIR}" ]]; then
    rm -rf "${STAGE_DIR}"
  fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/build" "${STAGE_DIR}/scripts"
cp -a "${ROOT}/build/lamina" "${STAGE_DIR}/build/lamina"
cp -a "${ROOT}/build/lamina-engine" "${STAGE_DIR}/build/lamina-engine"
cp -a "${ROOT}/scripts/serve-nemochonk-peer-fp4.sh" "${STAGE_DIR}/scripts/serve-nemochonk-peer-fp4.sh"
cp -a "${ROOT}/data" "${STAGE_DIR}/data"

mv "${STAGE_DIR}" "${RELEASE_DIR}"
STAGE_DIR=""

if [[ -L "${CURRENT_LINK}" ]]; then
  prev_target="$(readlink -f "${CURRENT_LINK}")"
  if [[ -n "${prev_target}" ]]; then
    atomic_symlink "${prev_target}" "${PREVIOUS_LINK}"
    echo "previous -> ${prev_target}" >&2
  fi
fi

atomic_symlink "${RELEASE_DIR}" "${CURRENT_LINK}"
echo "current -> ${RELEASE_DIR}" >&2

if [[ "${STAGE_ONLY}" -eq 1 ]]; then
  echo "staged only (service not restarted)" >&2
  exit 0
fi

systemctl --user restart "${SERVICE_NAME}"
echo "restarted ${SERVICE_NAME}" >&2
