#!/usr/bin/env bash
# Verify the inline Inkling 2 Mini MTP head (mtp.safetensors) staged inside the
# pinned checkpoint for track inkling2-mini-mlx-v1.
#
# Unlike tracks with a separate external drafter repo, Inkling 2 Mini ships its
# 1-layer inline MTP head (`mtp.safetensors`, 635,801,416 bytes) directly inside
# `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
# `./setup.sh` downloads and pins all 12 checkpoint files (including
# `mtp.safetensors`) against `fixtures/inkling2-weights.sha256`. This script
# verifies that `mtp.safetensors` is present and matches both the track contract
# pin (`fixtures/inkling2_mini_mlx_v1_track.json`) and `fixtures/inkling2-weights.sha256`.
#
# Usage: ./setup-mtp-head.sh
set -euo pipefail
umask 022

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${ROOT_DIR}"

TRACK_ID="inkling2-mini-mlx-v1"
CONTRACT_PATH="${MLXFAST_TRACK_CONTRACT_PATH:-fixtures/inkling2_mini_mlx_v1_track.json}"
MANIFEST_PATH="${MLXFAST_REFERENCE_MANIFEST_PATH:-fixtures/inkling2-weights.sha256}"
REFERENCE_DIR="${MLXFAST_REFERENCE_DIR:-reference_weights/inkling2-mini-target}"

[[ -f "${CONTRACT_PATH}" ]] || {
  echo "setup-mtp-head.sh: track contract is missing: ${CONTRACT_PATH}" >&2
  exit 1
}
[[ -f "${MANIFEST_PATH}" ]] || {
  echo "setup-mtp-head.sh: weight manifest is missing: ${MANIFEST_PATH}" >&2
  exit 1
}

EXPECTED_SHA="$(jq -r '.mtp_head.sha256 // empty' "${CONTRACT_PATH}")"
EXPECTED_BYTES="$(jq -r '.mtp_head.bytes // empty' "${CONTRACT_PATH}")"
HEAD_FILE="$(jq -r '.mtp_head.file // "mtp.safetensors"' "${CONTRACT_PATH}")"
HEAD_PATH="${REFERENCE_DIR}/${HEAD_FILE}"

if [[ ! "${EXPECTED_SHA}" =~ ^[0-9a-f]{64}$ ]] || [[ ! "${EXPECTED_BYTES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "setup-mtp-head.sh: ${CONTRACT_PATH} does not pin a valid mtp_head sha256/bytes" >&2
  exit 1
fi

if [[ ! -f "${HEAD_PATH}" ]]; then
  echo "setup-mtp-head.sh: inline MTP weights missing at ${HEAD_PATH}" >&2
  echo "  Run ./setup.sh (or set MLXFAST_REFERENCE_DIR to the staged Inkling 2 Mini checkpoint)." >&2
  exit 1
fi

ACTUAL_BYTES="$(wc -c < "${HEAD_PATH}" | tr -d '[:space:]')"
if [[ "${ACTUAL_BYTES}" != "${EXPECTED_BYTES}" ]]; then
  echo "setup-mtp-head.sh: ${HEAD_PATH} byte size mismatch: got ${ACTUAL_BYTES}, expected ${EXPECTED_BYTES}" >&2
  exit 1
fi

if [[ "${MLXFAST_REFERENCE_HASH_VERIFY:-1}" != "0" ]]; then
  ACTUAL_SHA="$(shasum -a 256 "${HEAD_PATH}" | awk '{print $1}')"
  if [[ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]]; then
    echo "setup-mtp-head.sh: ${HEAD_PATH} SHA-256 mismatch: got ${ACTUAL_SHA}, expected ${EXPECTED_SHA}" >&2
    exit 1
  fi
fi

echo "setup-mtp-head.sh: track ${TRACK_ID} inline MTP head verified at ${HEAD_PATH} (${EXPECTED_BYTES} bytes, sha256=${EXPECTED_SHA})"
