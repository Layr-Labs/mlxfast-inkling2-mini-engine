# Inkling 2 Mini MLXFast Engine — Agent Notes

- **Scope:** MLXFast Apple Silicon only (`inkling2-mini-mlx-v1`), native paged KV + inline DSpark/MTP speculative decoding (`serial` and `mtp`, depths 1–7, greedy decoding).
- **Editable surface (`benchmark.json`):** Only `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2`, `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`, `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`, and `mtp-head.manifest.json`. Everything else (including `Libraries/MLXRunners/`, `Sources/`, `tools/`, `fixtures/`, `Tests/`, `benchmark.json`, `.github/`) is trusted.
- **Vendored Core:** Plain file cuts of `Layr-Labs/mlx-swift` (`b1c94d29`) and `Layr-Labs/mlx-swift-lm` (`e684401f`) matching `Layr-Labs/d-inference` (`2ac8691a`, Release 0.10.20). Never convert `Vendor/*` into git submodules.
- **Target Hardware Split:**
  - **Development Apple Silicon hosts:** scaffolding, code edits, Swift builds, unit tests, and local smoke checks.
  - **Ranked M5 Max 128 GB host:** official calibration, A≡B golden authoring, hidden golden staging (outside git), and ranked `benchd` timing.
- **Never commit:** model weights (`weights/`), `benchd-bin/`, hidden goldens (`*.golden.json`), or local `score.json`.
