# Inkling 2 Mini MLX — participant contract

This document states the terms that bind a submission to track
`inkling2-mini-mlx-v1`.

`benchmark.json` is the Yukon track manifest.
`fixtures/inkling2_mini_mlx_v1_track.json` is the track contract fixture. Both
files carry pure configuration (values, paths, commands, and SHA-256 pins). This
document explains those files and never overrides them.

## 1. Order of authority

Apply these in order; the higher entry wins:

1. The ranked run on the official M5 Max runner (and the pinned `benchd 3101418f` binary).
2. `fixtures/inkling2_mini_mlx_v1_track.json` and `benchmark.json`.
3. This document and [`docs/scoring-contract.md`](scoring-contract.md).
4. `README.md` and `TASK.md`.

The benchmarker is the prebuilt `benchd` binary verified by
`./tools/fetch-benchd.sh` against `benchd.manifest.json` (`source_commit`
`3101418f95eb074cc9c100f8dc61cc85cc924155`, SHA-256
`aa7da928c7bfe034057dc8ec854cd36d214be022908170b1df7180d3a1d49e7f`).

Both vendored trees (`Vendor/mlx-swift` `b1c94d29` and `Vendor/mlx-swift-lm`
`e684401f`, matching Dark Bloom `d-inference` `2ac8691a`, Release `0.10.20`)
are plain file trees in this repository, never git submodules.

## 2. What the track measures

The track measures single-stream (`batch_size = 1`) greedy (`temperature = 0`)
inference speed of **Inkling 2 Mini** on Apple Silicon (M5 Max 128 GB).

| Property | Value |
|---|---|
| Target checkpoint | `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (Apache-2.0) |
| Pin manifest | `fixtures/inkling2-weights.sha256` (12 files, 20,191,599,450 bytes) |
| Config fixture | `fixtures/inkling2_mini_config.json` (byte-identical to checkpoint `config.json`) |
| Architecture | `inkling2_loop` / `inkling2_loop_text`: 24 physical layers, 48 looped visits (`layers 6..<18` x 3 passes), 128 routed experts (top-8), hidden size `2304`, vocabulary `201024` |
| Attention & window | `sliding_window_size = 1024`, `rel_extent = 1024`, paged KV (`kv_backend = "paged"` required; contiguous KV refused) |
| Target quantization (frozen) | Native NVFP4 experts on layers 0–19, native MXFP8 experts on layers 20–23, BF16 shared/attention projections |
| Vision tower | Present in checkpoint (`model.visual.*`), excluded and never loaded |
| Speculative decoder | Inline `mtp.safetensors` (`635,801,416` bytes, SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`), `decoder = "mtp"`, `block_size = 8`, permitted draft depths `1..7` |
| Allowed modes | `serial` and `mtp` |

**NVFP4 Python-parity waiver:** Independent Python reference parity on the
pinned NVFP4 checkpoint is waived by organizer ruling; track integrity relies on
Dark Bloom `d-inference` `0.10.20` upstream validation, two-boot M5 Max
determinism, and bit-exact MTP-vs-serial parity on the ranked M5 Max host (see
[`docs/inkling2-native-port.md`](inkling2-native-port.md)).

## 3. What you may edit

`benchmark.json` `editablePaths` is the authority. It lists 4 entries:

1. `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2`
2. `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`
3. `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`
4. `mtp-head.manifest.json`

The rule behind the list: code that **proposes** tokens or computes the forward
pass is editable; code that **verifies**, **measures**, or **ledgers** stays
trusted (`Vendor/mlx-swift-lm/Libraries/MLXRunners/`, `Sources/`, `tools/`,
`fixtures/`, `Tests/`, `benchmark.json`, `.github/`).

Every submission passes a hosted protected-base surface gate
(`.github/workflows/benchmark.yml`), where `.github/scripts/enforce-modifiable-surface.sh`,
`overlay-editable-paths.sh`, `apply-optional-defaults.sh`, and
`submission-static-review-checks.sh` are extracted from the merge base with the
protected default branch (`fetch-depth: 0`) before the self-hosted M5 Max box
ever sees the commit.

### 3.1 Optional paths

`optionalEditablePaths` lists `mtp-head.manifest.json`. If a submission omits
it, `.github/scripts/apply-optional-defaults.sh` restores the protected base
default (`source: "pinned"`, `enabled: false`).

### 3.2 The byte budget & static review guards

`editableSurfaceByteBudget` caps the editable surface:

| Key | Value |
|---|---|
| `maxTotalBytes` | `8500000` (8.5 MB decimal; raised from `6,380,287` to leave ~2.35 MB headroom over the live frontier surface) |
| `maxFileBytes` | `524288` |
| `maxGrowthBytes` | `262144` |
| `exemptPathMaxBytes` | `512000000` (inactive while `exemptPaths` is absent) |
| `exemptPathMaxFileBytes` | `100000000` (inactive while `exemptPaths` is absent) |

Static review (`.github/scripts/submission-static-review-checks.sh`) also
refuses inside `editablePaths`:
- Binary or archive extensions (`.bin`, `.safetensors`, `.metallib`, `.dylib`, `.a`, `.o`, `.zip`, `.tar`, `.gz`, etc.) and any file containing a NUL byte (`\0`).
- Git metadata files (`.gitattributes`, `.gitconfig`, `.gitmodules`).
- Any added or modified `CMakeLists.txt` or `*.cmake` file.

### 3.3 What you may not edit

Everything outside the 4 `editablePaths` entries is protected, including
`Sources/MLXFastTransform/`, `Sources/MLXFastTrustedHarness/`, `Sources/MLXFastCLI/`,
`Sources/BenchWorker/`, `Vendor/mlx-swift-lm/Libraries/MLXRunners/`, `fixtures/`,
`tools/`, `Tests/`, `benchmark.json`, and `.github/`.

### 3.4 The target quantization is frozen

The target model's quantization (NVFP4 layers 0–19, MXFP8 layers 20–23, BF16
shared/attention projections) is frozen as shipped. Submissions must not
re-quantize or re-represent any target weight, even if a degraded target would
still clear a numeric gate.

The inline MTP head (`mtp.safetensors`) is the narrow exception: you may
re-quantize the MTP head on load in memory, within its 2 GiB cap, and you may
**not** replace or substitute custom drafter weights.

## 4. The speculative decoder

The track declares one speculative decoder (`"mtp"`) and one editable
declaration file (`mtp-head.manifest.json`). On `main`, the shipped declaration
sets `"enabled": false` and `"num_speculative_tokens": 2` so `main` measures
the serial baseline (~1.00) and a 1-file toggle (`"enabled": true`) arms the
Day-0 `mtp2` incumbent (~1.035).

### 4.1 What you may declare

- `"source": "pinned"` is the **only** accepted source.
- `"source": "remote"`, `"source": "in_branch"`, non-empty `source_url` (including `r2:` or `hf:`), and non-empty `path` are refused by name by both `tools/spec-declaration.sh` and `MTPHeadDeclaration` (`mlxfast-swift verify-mtp-head`).
- `"spec.decoder"` must be `"mtp"` (or omitted, defaulting to `"mtp"`). Any other decoder name is refused.
- `"spec.num_speculative_tokens"` must be in `0..7` (permitted speculative depths `1..7` when `enabled: true`; `0` or `enabled: false` runs serial). Depths `>= 8` are refused fail-closed.
- `"max_bytes"` may lower the 2 GiB (`2147483648`) cap and may not raise it.

### 4.2 Pinned SHA-256 & on-disk enforcement

Unlike retired tracks that skipped runtime digest checks, `inkling2-mini-mlx-v1`
enforces the pinned inline MTP head digest end-to-end before timing:

1. `tools/spec-declaration.sh validate --weights weights` verifies `source == "pinned"`, declared `sha256` against `fixtures/inkling2_mini_mlx_v1_track.json` (`7c3b6513...`), and the actual `weights/mtp.safetensors` byte count (`635,801,416`) and SHA-256 on disk.
2. `mlxfast-swift verify-mtp-head --weights weights` independently parses `mtp-head.manifest.json` through `Sources/MLXFastTrustedHarness/MTPHeadDeclaration.swift` and verifies the exact contract SHA-256 and on-disk `mtp.safetensors` bytes.

### 4.3 What you may not do

You may not ship head weights in a submission, point `mtp-head.manifest.json`
at a remote or `r2:` URL, or modify `mtp.safetensors` on disk.

### 4.4 How a re-quantization reaches the box

A re-quantization happens ON LOAD, in memory. Nothing on disk changes.

You do not make a re-quantized checkpoint. Your code inside
`Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2` may re-quantize the MTP
head's own tensors in memory when binding them, leaving `weights/mtp.safetensors`
read-only on disk. Because the sandboxed runtime worker denies file writes and
the verification gate checks `weights/mtp.safetensors` against the pinned
SHA-256, only in-memory on-load re-quantization of the MTP head's own modules
(never touching shared `embed` or `lm_head` weights) is permitted.

## 5. Scoring & correctness gates

### 5.1 Formula and paired measurement

```text
composite = prefill_gain ^ 0.25 * decode_gain ^ 0.75
gain      = control_leg_seconds_per_token / candidate_leg_seconds_per_token
```

Each ranked run executes 3 paired trials on the same M5 Max box:
1. **Serial-control leg** on the organizer-staged reference workspace (`MLXFAST_BASELINE_WORKSPACE`, at `baseline_reference_commit`), validated against the box calibration health band (`MLXFAST_BASELINE_CALIBRATION`, `max_prefill_ratio = 1.05`, `max_decode_ratio = 1.03`, `calibration_max_cv_percent = 1.0%`).
2. **Candidate leg** on the submission checkout at its declared `mtp` depth (or `serial`).

Each leg times `512` prefill tokens and `128` decode tokens (`batch_size = 1`,
greedy `temperature = 0`), with `0.95` floors on both prefill and decode gains.
See [`docs/scoring-contract.md`](scoring-contract.md) for the complete table.

### 5.2 Correctness gates (verbatim `benchd` binary gates + organizer review rule)

- **Timed decode window (`128` tokens):** 100% exact token match against the pinned golden tape (zero token tolerance; a single differing token seals `score: null`).
- **Teacher-forced conformance (`correctness_steps = 64`):** `benchd 3101418f` applies its hardcoded 10% token tolerance (`COHORT_TOKEN_TOLERANCE_PER_THOUSAND = 100`, top-logit tie epsilon `1e-6`).
- **Semantic organizer-review rule:** Participants must maintain 100% value-exact target verification; deliberately exploiting the 10% teacher-forced binary cushion by degrading target math is disqualifying.
- **Long-context SWA (`sliding_window_size = 1024`, `rel_extent = 1024`):** Although ranked prompts use `512 + 128` geometry, long-context sliding-window masking and relative-extent boundary behavior past position `1024` are verified by the non-editable organizer/dev Swift unit test suite `Tests/Inkling2RunnerTests/Inkling2SWAWrapTests.swift` (run during development and organizer review, not automatically on submissions inside `.github/workflows/benchmark.yml`).

### 5.3 Golden pool layout

Hidden goldens are staged out-of-band on the ranked M5 Max box (never committed
to git) and isolated from candidate builds/runs by Seatbelt (`tools/seatbelt-profile.py`):
- 1 distinct hidden correctness golden (separate from `live-1`)
- 3 live timed goldens
- 3 reserve refresh goldens
- 1 warmup golden

### 5.4 Environment variable naming note

`MLXFAST_QWEN38_GOLDEN_DIR` and `MLXFAST_QWEN_MTP_TRACK_ID` are hardcoded
inside the pinned official `benchd 3101418f` binary and runner service
environment. They are retained verbatim across `.github/workflows/benchmark.yml`,
`tools/ranked-box-preflight.sh`, `tools/inkling2-mini-measure-and-score.sh`,
and `tools/seatbelt-profile.py` so `benchd` and Seatbelt stay aligned.
