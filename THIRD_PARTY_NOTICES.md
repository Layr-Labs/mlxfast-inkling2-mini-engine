# Third-Party Notices

This repository's own code is licensed per the top-level `LICENSE` file. No
model weights or hidden goldens are distributed inside this repository —
checkpoint artifacts are staged externally and verified against
`fixtures/inkling2-weights.sha256`.

## Model artifact

| Artifact | Upstream | License |
|---|---|---|
| `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (native NVFP4 layers 0–19, MXFP8 layers 20–23, BF16 shared/attention projections, plus inline `mtp.safetensors` DSpark/MTP drafter) | `thinkingmachines` | Apache-2.0 |

## Vendored trees (Dark Bloom `d-inference` Release 0.10.20 cut)

`Vendor/mlx-swift` and `Vendor/mlx-swift-lm` are plain file copies (never git
submodules), because `benchmark.json`'s `editablePaths` names bytes inside
`Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2`,
`Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`, and
`Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`.
`Vendor/mlx-swift-lm/Libraries/MLXRunners/` remains outside `editablePaths`
(trusted boundary).

All revisions below match the exact submodule pins of `Layr-Labs/d-inference` @
`2ac8691a3e37b02c78ab7c8ced1567f4a32df9fb` (Release provider `0.10.20`,
2026-12-02):

| Tree | Upstream | Commit | Tree SHA-1 (fresh cut) |
|---|---|---|---|
| `Vendor/mlx-swift` | `Layr-Labs/mlx-swift` | `b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8` | — |
| `Vendor/mlx-swift/Source/Cmlx/mlx` | `Layr-Labs/mlx` (MLX 0.32.5) | `72dffa2dbbdce95601fd84f5e8b6d7b4ec97a11b` | `3bb5311b6ceba17e472af297bb843c95545de987` |
| `Vendor/mlx-swift/Source/Cmlx/mlx-c` | `Layr-Labs/mlx-c` | `2ac897e34495c924f9cecfa93fffaf4316bbcb91` | `beebb2bd905483c3b76e4a0a015f2216933be1b7` |
| `Vendor/mlx-swift-lm` | `Layr-Labs/mlx-swift-lm` | `e684401f0222c20e579c65004b7e754212abebe3` | `3f326b6a6019b239f7f399af38107a74d3bbade8` |

### `mlx-swift` local path override (`c633d221` -> `b1c94d29`)

Upstream `Layr-Labs/mlx-swift-lm` @ `e684401f` declares a remote package
dependency on `mlx-swift` @ `c633d221`. In `Vendor/mlx-swift-lm/Package.swift`,
that dependency is intentionally overridden to the vendored local path
`../mlx-swift` (`Layr-Labs/mlx-swift` @ `b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8`),
matching `Layr-Labs/d-inference` @ `2ac8691a` (Release `0.10.20`) so SwiftPM
builds offline against the exact Metal/MLX core shipped in `Vendor/mlx-swift`.

### Engine-local additions on top of `Vendor/mlx-swift-lm`

Four minimal harness additions sit on top of `e684401f0222c20e579c65004b7e754212abebe3`:

1. `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/MTPContractsV2.swift`: record-only `CBv2MTPRoundAuditRecord`, bounded 8,192-entry ring `CBv2MTPRoundAuditLog`, and `seedRounds` counter.
2. `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/CBv2MTPRoundDriver.swift`: records per-round audit entries under the existing metrics lock.
3. `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2+MTPFinalize.swift`: passes `(requestID, drafted, accepted, committed)` at finalize.
4. `Libraries/MLXRunners/` + `Tests/MLXRunnersTests/` + `Package.swift` product/targets: trusted Engine Protocol v1 `BenchWorker` boundary and `Inkling2Runner` (wrapping Dark Bloom's native `Inkling2Model` + `Inkling2DSparkDrafter`).

### Numerical note (`use_qmm_nax_splitk`)

`Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp` (`72dffa2d`)
keeps `use_qmm_nax_splitk` enabled for transposed `mode == "affine"` projections
with biases. For the pinned `thinkingmachines/Inkling-2-Mini` checkpoint
(native NVFP4 + MXFP8 + BF16), affine quantized projections are not used.

## Swift package dependencies

- `huggingface/swift-transformers`, `huggingface/swift-huggingface`, `huggingface/swift-jinja` (Apache-2.0)
- Apple `swift-*` packages (`argument-parser`, `algorithms`, `collections`, `crypto`, `log`, `nio`, `numerics`, `syntax`, `system`, etc.) (Apache-2.0)
- `hummingbird-project/hummingbird`, `swift-server/async-http-client`, `swift-server/swift-service-lifecycle` (Apache-2.0)
- `ibireme/yyjson`, `mattt/EventSource` (MIT)
- `macmon` (<https://github.com/vladkens/macmon>, MIT) — staged externally on the ranked M5 Max host for thermal gating.
