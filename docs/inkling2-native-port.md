# Inkling 2 Mini native Swift port

This engine serves the `thinkingmachines/Inkling-2-Mini` text tower and inline
DSpark/MTP speculative drafter through native Swift and Metal (`Vendor/mlx-swift`
`b1c94d29` + `Vendor/mlx-swift-lm` `e684401f`, matching Dark Bloom `d-inference`
`2ac8691a`, Release `0.10.20`). It does not start Python or download weights at
serve time.

## Pinned checkpoint

- **Model:** `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (Apache-2.0)
- **Pin manifest:** `fixtures/inkling2-weights.sha256` (12 files, 20,191,599,450 bytes total)
- **Backbone (`model-00001-of-00001.safetensors`, 19,526,019,168 bytes):** 24 physical layers run as 48 looped visits (`layers 6..<18` run 3 passes with cross-pass message controllers), 128 routed experts (top-8), hidden size `2304`, native NVFP4 experts on layers 0–19, native MXFP8 experts on layers 20–23, BF16 shared/attention projections, sliding window `sliding_window_size = 1024`, relative extent `rel_extent = 1024`, vocabulary `201024`. Vision tensors (`model.visual.*`) are excluded and never loaded.
- **Inline MTP / DSpark drafter (`mtp.safetensors`, 635,801,416 bytes, 3-layer `rnn_hidden` drafter, SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`):** embedded in the same checkpoint, supporting speculative decoding (`mtp`) at permitted draft depths `1..7` (block size `8`) with greedy decoding.
- **Serving backend:** Native CBv2 paged KV (`kv_backend = "paged"`). Contiguous KV caches are refused by `Inkling2Runner`.

## Numerical verification & NVFP4 Python-parity waiver

Independent Python reference parity on the pinned NVFP4 checkpoint is **waived
by organizer decision** for `inkling2-mini-mlx-v1`. Correctness and determinism
of the pinned native Swift engine rest on three controls instead:

1. **Dark Bloom upstream validation:** The vendored `Inkling2Model` and `Inkling2DSparkDrafter` implementation is cut verbatim from `Layr-Labs/d-inference` Release `0.10.20` (`mlx-swift` `b1c94d29` + `mlx-swift-lm` `e684401f`).
2. **Two-boot M5 Max determinism:** Every golden prompt is recorded across two fresh sandboxed resident boots on the ranked M5 Max box (129 greedy tokens, 65 top-8 logit vectors, free-run and teacher-forced steps) and accepted only when both boots match bit-for-bit on greedy token IDs and top-8 logit values.
3. **Bit-exact MTP-vs-serial parity:** On the pinned M5 Max box, speculative `mtp` decoding at permitted depths `1..7` is verified against the serial trajectory under greedy decoding (`temperature = 0`, exact target verification).

Long-context SWA (`sliding_window_size = 1024`) and `rel_extent = 1024` wrap
behavior beyond 1024 positions is verified by the non-editable Swift unit test
suite `Tests/Inkling2RunnerTests/Inkling2SWAWrapTests.swift` (5 tests: pinned
`1024`/`1024` config geometry, sliding-window `distance >= 1024` zero-leak
masking, full-attention `> 1024` finiteness, analytical `rel_extent = 1024`
zero out-of-band bias equivalence, and CBv2 paged-KV `> 1024` greedy parity
against `forwardNoCache`). This suite is a **dev/pre-merge and organizer-review
unit guard** (~0.41s execution, ~5s incremental release run); it is
intentionally not invoked inside `.github/workflows/benchmark.yml` so ranked
jobs do not incur a separate cold SwiftPM test build (~5 min) or GPU warm-up
before the 50 C cool gate, whereas `benchmark.yml` enforces the runtime `512 +
128` golden exactness and `verify-mtp-head` gates.

## Local acceptance

Use `./tools/fetch-benchd.sh && ./setup.sh` (or `./tools/build-inkling2-worker.sh`
after staging `weights/`). On official/ranked runs, builds compile inside
`tools/sandboxed-build.sh` with `--force-resolved-versions`, build `mlx.metallib`,
and stage `.build/release/bench-worker` beside its `mlx.metallib` and
`mlx.metallib.fingerprint` sidecar.

`tools/pinned-benchd.py` / `tools/fetch-benchd.sh` verifies the staged official
`benchd` binary against SHA-256
`aa7da928c7bfe034057dc8ec854cd36d214be022908170b1df7180d3a1d49e7f` and source
commit `3101418f95eb074cc9c100f8dc61cc85cc924155`.

Record goldens through `tools/resident-up.sh --boot` on the ranked M5 Max host
while holding `/tmp/mtplx-gpu-exclusive.lock`. Use separate cloned weight
directories in both candidate and baseline workspaces so `benchd` can re-root
the serial-control leg safely. Pin a clean engine commit, stage the baseline
workspace with `tools/stage-baseline-workspace.sh`, calibrate with
`tools/calibrate-box.sh`, and verify official serial-null runs (~1.00) and the
Day-0 `mtp2` toggle (~1.041; measured `1.0407` mean across 5 sealed M5 Max runs)
via `tools/inkling2-mini-measure-and-score.sh`.
