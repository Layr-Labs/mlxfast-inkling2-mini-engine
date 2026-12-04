# The task — Inkling 2 Mini MLX

Make the **Inkling 2 Mini** model run faster on Apple Silicon (M5 Max 128 GB).

The ranked track is `inkling2-mini-mlx-v1`. Read [README.md](README.md) for the
setup steps and repository layout, [`docs/participant-contract.md`](docs/participant-contract.md)
for the binding rules, and [`docs/scoring-contract.md`](docs/scoring-contract.md)
for the exact scoring formulas and gates.

## What you optimize

You optimize the Inkling 2 Mini MLX model forward pass, the CBv2 paged batching
and speculative-decoding engine, the vendored MLX Metal kernels, and the inline
MTP/DSpark speculative decoding declaration (`mtp-head.manifest.json`).

The target model is `thinkingmachines/Inkling-2-Mini` pinned at revision
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (Apache-2.0, 12 files pinned in
`fixtures/inkling2-weights.sha256`):

- **Backbone:** 24 physical decoder layers executed as 48 looped visits (`layers 6..<18` run 3 passes with cross-pass message controllers), 128 routed experts (top-8), `sliding_window_size = 1024`, `rel_extent = 1024`, hidden size `2304`, vocabulary `201024`.
- **Quantization (frozen):** Native NVFP4 experts on layers 0–19, native MXFP8 experts on layers 20–23, BF16 shared/attention projections. Vision tensors (`model.visual.*`) are excluded and never loaded.
- **Inline MTP / DSpark drafter (`mtp.safetensors`):** Shipped directly inside the pinned checkpoint (`635,801,416` bytes, 3-layer `rnn_hidden` drafter, SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`), block size `8`, permitted draft depths `1..7` under greedy decoding (`temperature = 0`).

| Decoder | Source | Pinned by | Permitted depths |
|---|---|---|---|
| `mtp` | Inline `mtp.safetensors` inside `thinkingmachines/Inkling-2-Mini@fcd43a42` | `fixtures/inkling2_mini_mlx_v1_track.json` (`mtp_head`) & `fixtures/inkling2-weights.sha256` | `1` to `7` (default ready: `2`) |

## What you may change

`benchmark.json` `editablePaths` is the authority. It lists 4 entries:

| # | Path | What it covers |
|---|---|---|
| 1 | `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2` | Inkling 2 Mini model forward, attention, MoE, and inline DSpark/MTP drafter |
| 2 | `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2` | CBv2 paged KV pool, MTP round driver, and Metal kernels |
| 3 | `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels` | Vendored MLX Metal kernels (note: CMake files, binary blobs, and `.gitattributes` are refused by static review) |
| 4 | `mtp-head.manifest.json` | Optional speculative-decode declaration (`source: "pinned"`, `decoder: "mtp"`, `enabled`, `num_speculative_tokens` in `0..7`) |

The rule behind the list is simple: code that **proposes** tokens or computes
the forward pass is editable; code that **verifies**, **measures**, or
**ledgers** (`Libraries/MLXRunners/`, `Sources/`, `tools/`, `fixtures/`,
`Tests/`, `benchmark.json`, `.github/`) stays trusted.

### Baseline vs Day-0 `mtp2` incumbent

On `main`, `mtp-head.manifest.json` ships with `"enabled": false` and
`"num_speculative_tokens": 2` ready, so unmodified `main` runs the serial
baseline (~1.00). Flipping `"enabled": true` in `mtp-head.manifest.json` arms
the pinned inline MTP drafter at depth 2 (`mtp2`, ~1.035 over serial).

```json
"spec": { "decoder": "mtp", "enabled": true, "num_speculative_tokens": 2 }
```

`"source": "pinned"` is the ONLY accepted source. `"source": "remote"`,
`"source": "in_branch"`, `source_url` (including `r2:`/`hf:`), `path`, and any
SHA-256 mismatch against `fixtures/inkling2_mini_mlx_v1_track.json` are refused
before timing by both `tools/spec-declaration.sh` and `mlxfast-swift verify-mtp-head`.

> **WARNING — the target quantization is frozen.**
> Do not re-quantize or re-represent any target weight, even if a lossier
> representation passes the binary correctness gates. The inline MTP head is the
> narrow exception: you may re-quantize the MTP head **on load, in memory**
> inside `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Inkling2`, never by
> modifying checkpoint files on disk. See [`docs/participant-contract.md`](docs/participant-contract.md) section 4.4.

## How to run it

```bash
./tools/fetch-benchd.sh
./setup.sh
```

`./tools/fetch-benchd.sh` verifies the pinned `benchd` binary (`3101418f`).
`./setup.sh` builds `mlxfast-swift` and `bench-worker`, compiles `mlx.metallib`,
downloads and SHA-256 verifies `thinkingmachines/Inkling-2-Mini@fcd43a42`
(including `mtp.safetensors`), and verifies the inline MTP head via
`./setup-mtp-head.sh`. Set `MLXFAST_SKIP_WEIGHTS_DOWNLOAD=1` to build binaries
only.

```bash
.build/release/mlxfast-swift transform \
  --reference reference_weights/inkling2-mini-target \
  --output weights
```

This creates the APFS-cloned `weights/` tree that `bench-worker` loads.

```bash
./benchmark.sh --local-iterate
./benchmark.sh --local-iterate --mtp-depth 2
```

Use `--mtp-depth N` (for `N` in `1..7`) to exercise speculative decoding locally
(matching `tools/spec-declaration.sh draft-len`).

## How it scores

```text
composite = prefill_gain ^ 0.25 * decode_gain ^ 0.75
gain      = control_leg_seconds_per_token / candidate_leg_seconds_per_token
```

Each ranked run measures 3 live pairs on the same M5 Max box (a serial-control
leg on the organizer's pinned baseline workspace followed by your candidate leg
at its declared depth), over single-stream (`batch_size = 1`) greedy decoding
with `512` prefill tokens and `128` timed decode tokens. Prefill and decode
gains each enforce a `0.95` floor. Timed decode tokens must match the golden
tape 100% exactly; untimed teacher-forced conformance (`64` steps) is gated by
`benchd`'s binary 10% tolerance alongside the organizer's 100% value-exact
target verification rule. Long-context `sliding_window_size = 1024` and
`rel_extent = 1024` behavior is verified by the non-editable organizer/dev unit
test suite `Tests/Inkling2RunnerTests/Inkling2SWAWrapTests.swift` (not executed
automatically on submissions in `.github/workflows/benchmark.yml`).
