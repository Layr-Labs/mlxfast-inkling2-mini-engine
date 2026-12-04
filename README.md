# mlxfast — Inkling 2 Mini

Native Swift and Metal text inference for `inkling2_loop` and `inkling2_loop_text`.
The local track is `inkling2-mini-mlx-v1`. The scoring fixture is
`fixtures/inkling2_mini_mlx_v1_track.json`.

Read [the port record](docs/inkling2-native-port.md) for checkpoint layout,
cache ownership, numerical parity, and local acceptance commands.

Stage the existing checkpoint as `weights/`, then run
`tools/build-inkling2-worker.sh`. Do not download or requantize weights.
Only the pinned real `benchd` can author a ranked score.

`benchmark.json` `editablePaths` is the authority. It lists 4 entries:
`Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2`,
`Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`,
`Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`, and
`mtp-head.manifest.json`.
