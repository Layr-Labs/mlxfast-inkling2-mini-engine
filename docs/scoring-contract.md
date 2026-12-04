# Inkling 2 Mini MLX — scoring contract

> Last checked against `fixtures/inkling2_mini_mlx_v1_track.json`,
> `benchmark.json`, and pinned `benchd` source commit `3101418f`
> (`aa7da928c7bfe034057dc8ec854cd36d214be022908170b1df7180d3a1d49e7f`).

This page states how one ranked run of `inkling2-mini-mlx-v1` becomes a sealed
score, and when it fails closed with `score: null`. When prose and code or
configuration disagree, the pinned `benchd` binary and
`fixtures/inkling2_mini_mlx_v1_track.json` / `benchmark.json` win (see section 1
of [`docs/participant-contract.md`](participant-contract.md)).

## 1. The contract in nine lines

| # | Item | What the code does | Source |
|---|---|---|---|
| 1 | Formula | Each pair: `composite = prefill_gain ^ 0.25 * decode_gain ^ 0.75`, with `gain = control_leg_seconds_per_token / candidate_leg_seconds_per_token`. The score is the arithmetic mean of the 3 per-pair composites. | `fixtures/inkling2_mini_mlx_v1_track.json`; `benchmark.json`; `benchd 3101418f` |
| 2 | Direction | Higher is better (`direction: "+"`). A faster candidate leg scores above `1.0`. On `main`, `mtp-head.manifest.json` ships with `enabled: false` (~1.00 serial baseline); flipping `enabled: true` (`mtp2`) seeds the Day-0 incumbent (~1.041; measured `1.0407` mean across 5 sealed M5 Max runs). | `benchmark.json`; `mtp-head.manifest.json` |
| 3 | Units & geometry | Inputs are seconds per token on single-stream (`batch_size = 1`) greedy decoding (`temperature = 0`). Ranked prompt geometry is `512` prefill prompt tokens + `128` timed free-run decode tokens (`benchmark_decode_steps = 128`). Prefill = prefill time / 512; decode = `free_decode_run(128)` time / 128 (seed prefill is excluded from decode gain). | `fixtures/inkling2_mini_mlx_v1_track.json`; `benchd 3101418f` |
| 4 | Rounding, ties | `benchd` does not round `score` (`score.json` stores the full IEEE-754 double). | `benchd 3101418f` |
| 5 | Fail-closed correctness (verbatim `benchd` binary gates + organizer review rule) | **Timed decode window:** 100% exact token match on the prefill token, seed token, and all 128 committed decode tokens against the pinned golden tape (one mismatch fails the run). **Untimed teacher-forced conformance gate (`correctness_steps = 64`):** `benchd 3101418f` enforces its hardcoded 10% tolerance (`COHORT_TOKEN_TOLERANCE_PER_THOUSAND = 100`, with top-logit tie tolerance `1e-6`). **Semantic organizer-review rule:** submissions must maintain 100% value-exact target verification (never intentionally trading target logits against the 10% binary cushion). Any gate failure seals `score: null` and `passed: false`. | `fixtures/inkling2_mini_mlx_v1_track.json`; `benchd 3101418f` (`COHORT_TOKEN_TOLERANCE_PER_THOUSAND = 100`) |
| 6 | Estimator | Prefill: 1 timed pass after 1 unmeasured warmup pass. Decode: 1 timed 128-token free-run window per leg. Score: arithmetic mean over 3 pairs. Health band: arithmetic mean of calibration passes. | `fixtures/inkling2_mini_mlx_v1_track.json`; `benchd 3101418f` |
| 7 | Trial count | 3 pairs per ranked run (6 legs total: 3 serial-control legs on `MLXFAST_BASELINE_WORKSPACE` + 3 candidate legs on the submission tree). Calibration: 3 passes per live golden. | `fixtures/inkling2_mini_mlx_v1_track.json`; `tools/calibrate-box.sh` |
| 8 | Max variance & health band | Calibration enforces `calibration_max_cv_percent = 1.0%` sample CV on both axes. During a ranked run, each serial-control leg must stay within the box's calibration health band (`max_prefill_ratio = 1.05`, `max_decode_ratio = 1.03`; thermal cool gate `50 C` per phase). | `fixtures/inkling2_mini_mlx_v1_track.json`; `tools/ranked-box-preflight.sh`; `benchd 3101418f` |
| 9 | Over-budget variance writes no score | An over-CV calibration writes no file; a missing/invalid calibration fails preflight before GPU work; an out-of-band control leg fails with `SERIAL-CONTROL-LEG-OUTSIDE-BAND` and seals `score: null`. | `tools/ranked-box-preflight.sh`; `benchd 3101418f` |

## 2. Gates on every pair

Every pair is scored and gated against its own serial-control leg. The first
failing pair stops the run and seals `score: null`.

| Gate | Value | Source |
|---|---|---|
| Composite is finite | required | `benchd 3101418f` |
| Prefill gain floor | `0.95` | `fixtures/inkling2_mini_mlx_v1_track.json` |
| Decode gain floor | `0.95` | `fixtures/inkling2_mini_mlx_v1_track.json` |
| Control leg health band | `<= mean * 1.05` (prefill), `<= mean * 1.03` (decode) | `fixtures/inkling2_mini_mlx_v1_track.json` |
| Decode speedup ceiling | `5.0` (advisory metadata in `benchmark.json` only; NOT declared in `fixtures/inkling2_mini_mlx_v1_track.json` and not enforced as a fail-closed gate by `benchd 3101418f`) | `benchmark.json` |
| Pinned inline MTP head | `source: "pinned"`, `decoder: "mtp"`, depths `1..7`, SHA-256 `7c3b6513...` verified pre-run | `tools/spec-declaration.sh`; `mlxfast-swift verify-mtp-head`; `.github/workflows/benchmark.yml` |
| Long-context SWA & `rel_extent` guard | `sliding_window_size = 1024` / `rel_extent = 1024` boundary, out-of-band zeroing, and CBv2 paged-KV `> 1024` wrap unit test (non-editable dev/pre-merge & organizer-review test; not invoked inside `benchmark.yml`) | `Tests/Inkling2RunnerTests/Inkling2SWAWrapTests.swift` (non-editable) |

## 3. Golden pool layout & hidden correctness separation

- **Ranked prompt geometry:** `512` prefill tokens + `128` timed decode tokens (129 recorded golden tokens per tape; `correctness_steps = 64` for teacher-forced conformance).
- **Golden pool allocation (staged out-of-band on the ranked M5 Max host, never committed to git):**
  - `1` **distinct hidden correctness golden** (separate from `live-1`, never reused as a timed live prompt)
  - `3` **live timed goldens** (one per pair in the 3-pair ranked cohort)
  - `3` **refresh goldens** (held in reserve for mid-competition rotation)
  - `1` **warmup golden**
- **NVFP4 Python-parity waiver:** Independent Python reference parity on the pinned NVFP4 checkpoint (`thinkingmachines/Inkling-2-Mini@fcd43a42`) is waived by organizer ruling; golden validity rests on Dark Bloom (`d-inference` `0.10.20`) upstream validation, 2-boot M5 Max determinism, and bit-exact MTP-vs-serial parity on the pinned M5 Max box.
- **Note on `MLXFAST_QWEN38_GOLDEN_DIR` / `MLXFAST_QWEN_MTP_TRACK_ID`:** Those environment variable names are hardcoded inside the pinned official `benchd 3101418f` binary and the fleet runner environment, so the workflow, Seatbelt profile (`tools/seatbelt-profile.py`), and preflight scripts retain them verbatim to keep the Seatbelt deny-list and `benchd` synchronized.

## 4. What the sealed score is

`benchd iterate --mode official` is the sole writer of the sealed `score.json`
and its `.sha256` sidecar. `.github/workflows/benchmark.yml` uploads only
`score.json` (`if-no-files-found: error`), so any refusal ends with a failed
job and no artifact.
