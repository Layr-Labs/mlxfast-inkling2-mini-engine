#!/usr/bin/env bash
# Unit test for tools/spec-declaration.sh. Offline, no GPU, no serve -- it drives
# the trusted declaration->serve-spec deriver against the REAL contract fixture
# with throwaway manifests, verifying:
#   - checked-in default manifest on main is serial (enabled: false, depth 2 ready),
#   - toggling enabled: true yields mtp2 cleanly,
#   - SPEC_MAX_TOKENS=7 (depths 1..7 allowed; depth 8+ refused, fail-closed),
#   - pinned-only source enforcement (remote, in_branch, r2:/hf: source_url,
#     in-branch path, mismatched sha256, and mismatched on-disk mtp.safetensors
#     are all refused).
#
# Usage: tools/test-spec-declaration.sh
# Exit:  0 all cases pass, 1 a case failed (printed with a FAIL prefix)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DECL="${SCRIPT_DIR}/tools/spec-declaration.sh"
CONTRACT="${SCRIPT_DIR}/fixtures/inkling2_mini_mlx_v1_track.json"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

fails=0
mani=0

manifest() {
  mani=$((mani + 1))
  local path="${WORK}/manifest-${mani}.json"
  printf '%s' "$1" > "${path}"
  printf '%s' "${path}"
}

expect_ok() {
  local label="$1" json="$2" sub="$3" want="$4" got rc
  got="$(SPEC_DECLARATION_MANIFEST="$(manifest "${json}")" SPEC_DECLARATION_CONTRACT="${CONTRACT}" \
    "${DECL}" "${sub}" 2>/dev/null)"
  rc=$?
  if [[ ${rc} -eq 0 && "${got}" == "${want}" ]]; then
    echo "PASS ${label} (${sub} => ${got})"
  else
    echo "FAIL ${label}: ${sub} rc=${rc} got='${got}' want rc=0 '${want}'"
    fails=$((fails + 1))
  fi
}

expect_refuse() {
  local label="$1" json="$2" needle="$3" err rc
  err="$(SPEC_DECLARATION_MANIFEST="$(manifest "${json}")" SPEC_DECLARATION_CONTRACT="${CONTRACT}" \
    "${DECL}" draft-len 2>&1 >/dev/null)"
  rc=$?
  if [[ ${rc} -ne 0 && "${err}" == *"${needle}"* ]]; then
    echo "PASS ${label} (refused: ${err##*REFUSING -- })"
  else
    echo "FAIL ${label}: expected refusal containing '${needle}', got rc=${rc} err='${err}'"
    fails=$((fails + 1))
  fi
}

# --- the contract this test pins --------------------------------------------
permitted="$(jq -c '.mtp_head.permitted_draft_depths' "${CONTRACT}")"
if [[ "${permitted}" != "[1,2,3,4,5,6,7]" ]]; then
  echo "FAIL contract envelope: mtp_head.permitted_draft_depths is ${permitted}, expected [1,2,3,4,5,6,7]"
  fails=$((fails + 1))
fi
if [[ "$(jq -r '.mtp_head.decoder // ""' "${CONTRACT}")" != "mtp" ]]; then
  echo "FAIL contract envelope: mtp_head.decoder is not \"mtp\"; this track declares the inline MTP/DSpark drafter"
  fails=$((fails + 1))
fi

# --- checked-in default manifest on main (serial baseline: enabled=false, depth 2 ready) ---
for pair in "decoder:mtp" "speculative:0" "draft-len:0" "describe:serial"; do
  sub="${pair%%:*}"
  want="${pair#*:}"
  got="$("${DECL}" "${sub}" 2>/dev/null)"
  rc=$?
  if [[ ${rc} -eq 0 && "${got}" == "${want}" ]]; then
    echo "PASS checked-in-manifest-${sub} (${sub} => ${got})"
  else
    echo "FAIL checked-in-manifest-${sub}: rc=${rc} got='${got}' want rc=0 '${want}'"
    fails=$((fails + 1))
  fi
done

# Flipping ONLY .spec.enabled=true on the checked-in manifest yields mtp2 cleanly
toggled="${WORK}/manifest-toggled-mtp2.json"
jq '.spec.enabled = true' "${SCRIPT_DIR}/mtp-head.manifest.json" > "${toggled}"
got="$(SPEC_DECLARATION_MANIFEST="${toggled}" SPEC_DECLARATION_CONTRACT="${CONTRACT}" "${DECL}" describe 2>/dev/null)"
if [[ "${got}" == "mtp2" ]]; then
  echo "PASS checked-in-manifest-toggle-enabled-true (describe => mtp2)"
else
  echo "FAIL checked-in-manifest-toggle-enabled-true: got '${got}', want 'mtp2'"
  fails=$((fails + 1))
fi

# --- serial (the no-op) -----------------------------------------------------
expect_ok  "absent-spec-is-serial"        '{}' describe serial
expect_ok  "disabled-is-serial"           '{"spec":{"enabled":false,"num_speculative_tokens":0}}' describe serial
expect_ok  "disabled-depth2-is-serial"    '{"spec":{"enabled":false,"num_speculative_tokens":2}}' describe serial
expect_ok  "enabled-zero-is-serial"       '{"spec":{"enabled":true,"num_speculative_tokens":0}}'  describe serial

# --- decoder defaults to mtp; non-mtp decoders refused ----------------------
expect_ok  "absent-decoder-is-mtp"        '{}' decoder mtp
expect_ok  "explicit-mtp-decoder"         '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' decoder   mtp
expect_ok  "explicit-mtp-describe"        '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' describe  mtp2
expect_refuse "dflash-decoder-refused"    '{"spec":{"decoder":"dflash","enabled":true,"num_speculative_tokens":3}}' "this track declares mtp only"
expect_refuse "unknown-decoder-refused"   '{"spec":{"decoder":"dspark","enabled":true,"num_speculative_tokens":7}}' "this track declares mtp only"

# --- the seven permitted depths on the mtp slot name ------------------------
expect_ok  "mtp1-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":1}}' describe    mtp1
expect_ok  "mtp1-draftlen"    '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":1}}' draft-len   1
expect_ok  "mtp2-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' describe    mtp2
expect_ok  "mtp2-draftlen"    '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' draft-len   2
expect_ok  "mtp3-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}' describe    mtp3
expect_ok  "mtp3-speculative" '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}' speculative 1
expect_ok  "mtp4-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":4}}' describe    mtp4
expect_ok  "mtp5-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":5}}' describe    mtp5
expect_ok  "mtp6-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":6}}' describe    mtp6
expect_ok  "mtp7-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":7}}' describe    mtp7
expect_ok  "mtp7-draftlen"    '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":7}}' draft-len   7

# --- the restriction: depths ABOVE 7 are refused (SPEC_MAX_TOKENS=7) --------
expect_refuse "mtp8-refused"  '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":8}}' "outside the permitted range 0..7"
expect_refuse "mtp9-refused"  '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":9}}' "outside the permitted range 0..7"
expect_refuse "mtp16-refused" '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":16}}' "outside the permitted range 0..7 for decoder mtp"

# --- fail-closed when contract omits permitted_draft_depths -----------------
bad_contract="${WORK}/contract-missing-depths.json"
jq 'del(.mtp_head.permitted_draft_depths)' "${CONTRACT}" > "${bad_contract}"
err="$(SPEC_DECLARATION_MANIFEST="${toggled}" SPEC_DECLARATION_CONTRACT="${bad_contract}" "${DECL}" draft-len 2>&1 >/dev/null)"
rc=$?
if [[ ${rc} -ne 0 && "${err}" == *"failing closed"* ]]; then
  echo "PASS missing-contract-depths-fails-closed"
else
  echo "FAIL missing-contract-depths-fails-closed: rc=${rc} err='${err}'"
  fails=$((fails + 1))
fi

# --- pinned-only provenance & SHA-256 enforcement (X9) ----------------------
expect_refuse "source-remote-refused" \
  '{"source":"remote","source_url":"r2:evil/mtp.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "source='remote' is refused"
expect_refuse "source-in-branch-refused" \
  '{"source":"in_branch","path":"weights/evil.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "source='in_branch' is refused"
expect_refuse "pinned-with-r2-url-refused" \
  '{"source":"pinned","source_url":"r2:bucket/head.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "external or r2: MTP head fetches are forbidden"
expect_refuse "pinned-with-path-refused" \
  '{"source":"pinned","path":"custom/mtp.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "in-branch MTP head paths are forbidden"
expect_refuse "mismatched-sha256-refused" \
  '{"source":"pinned","sha256":"0000000000000000000000000000000000000000000000000000000000000000","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "does not match contract pinned mtp_head.sha256"

# On-disk validate --weights refuses tampered mtp.safetensors and accepts matching bytes+sha256
mock_weights="${WORK}/mock-weights"
mkdir -p "${mock_weights}"
printf 'fake-mtp-bytes' > "${mock_weights}/mtp.safetensors"
mock_sha="$(shasum -a 256 "${mock_weights}/mtp.safetensors" | awk '{print $1}')"
mock_bytes="$(wc -c < "${mock_weights}/mtp.safetensors" | tr -d '[:space:]')"
mock_contract="${WORK}/mock-contract.json"
jq --arg sha "${mock_sha}" --argjson bytes "${mock_bytes}" \
  '.mtp_head.sha256 = $sha | .mtp_head.bytes = $bytes' "${CONTRACT}" > "${mock_contract}"
mock_manifest="$(manifest "{\"source\":\"pinned\",\"sha256\":\"${mock_sha}\",\"spec\":{\"decoder\":\"mtp\",\"enabled\":true,\"num_speculative_tokens\":2}}")"
if SPEC_DECLARATION_MANIFEST="${mock_manifest}" SPEC_DECLARATION_CONTRACT="${mock_contract}" \
  "${DECL}" validate --weights "${mock_weights}" >/dev/null 2>&1; then
  echo "PASS validate-weights-accepts-matching-sha256-and-bytes"
else
  echo "FAIL validate-weights-accepts-matching-sha256-and-bytes"
  fails=$((fails + 1))
fi

printf 'tampered-bytes' > "${mock_weights}/mtp.safetensors"
err="$(SPEC_DECLARATION_MANIFEST="${mock_manifest}" SPEC_DECLARATION_CONTRACT="${mock_contract}" \
  "${DECL}" validate --weights "${mock_weights}" 2>&1 >/dev/null)"
rc=$?
if [[ ${rc} -ne 0 && "${err}" == *"does not match pinned mtp_head.sha256"* ]]; then
  echo "PASS validate-weights-refuses-tampered-mtp-sha256"
else
  echo "FAIL validate-weights-refuses-tampered-mtp-sha256: rc=${rc} err='${err}'"
  fails=$((fails + 1))
fi

# --- malformed declarations refuse ------------------------------------------
expect_refuse "negative-refused"    '{"spec":{"enabled":true,"num_speculative_tokens":-1}}' "outside the permitted range 0..7"
expect_refuse "non-integer-refused" '{"spec":{"enabled":true,"num_speculative_tokens":1.5}}' "must be an integer"
expect_refuse "unknown-key-refused" '{"spec":{"enabled":true,"num_speculative_tokens":1,"foo":1}}' "unknown key"
expect_refuse "bad-enabled-refused" '{"spec":{"enabled":"yes","num_speculative_tokens":1}}' "must be a boolean"
expect_refuse "bad-decoder-refused" '{"spec":{"decoder":"dspark","enabled":true,"num_speculative_tokens":1}}' "is not a declarable decoder"
expect_refuse "bad-decoder-type-refused" '{"spec":{"decoder":3,"enabled":true,"num_speculative_tokens":1}}' "spec.decoder must be a string"

if [[ ${fails} -eq 0 ]]; then
  echo "OK: all spec-declaration envelope cases passed"
  exit 0
fi
echo "FAILED: ${fails} case(s)"
exit 1
