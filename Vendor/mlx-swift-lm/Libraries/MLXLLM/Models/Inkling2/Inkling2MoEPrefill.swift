// Inkling 2 routed experts for prefill on the M5 neural accelerators.
// Reference: transformers PR 51050 `Inkling2LoopExperts` (Apache-2.0).
import Foundation
import MLX

/// Prefill experts as grouped GEMMs on the M5 neural accelerators.
///
/// A plan groups the (token, slot) pairs by expert into tiles of at most
/// `Tile.rows` pairs. Gate/up reads each pair's token row by index and applies
/// the softcapped SwiGLU in its epilogue; down writes each pair's row; the
/// combine sums a token's rows times their route weights in FP32 in ascending
/// expert order (the reference's `index_add_` order) and rounds to BF16.
///
/// Weights are dequantized exactly to BF16 tiles (E2M1 x E4M3 and E4M3 x E8M0
/// products are representable); the NVFP4 per-expert global scale multiplies
/// the FP32 accumulator before the BF16 rounding. A pair's result depends only
/// on its own token row and expert, so outputs do not change with chunking or
/// with the other tokens of the call. Not bit-equal to the sorted
/// `gather_qmm` route, which folds the global scale into BF16 weights.
enum Inkling2MoEPrefill {
    static func envFlag(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }

    /// `DARKBLOOM_INKLING2_MOE_PREFILL=0` keeps the sorted `gather_qmm` route.
    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_PREFILL")

    /// `DARKBLOOM_INKLING2_MOE_POSTMLP_FUSE=0` keeps separate combine + post-MLP conv.
    static let postMLPFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_POSTMLP_FUSE")
    static let packedSSMEnabled = (ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PACKED_PREFILL_SSM"] ?? "1") == "1"

    /// `DARKBLOOM_INKLING2_PREFILL_DEQ_FAST=0` keeps the original dequant-to-threadgroup code
    /// (`dequant8_nvfp4`, MXFP8 `store_one`). On (default): the same BF16 tile bits with fewer
    /// ALU ops per weight, enabled only after `deqFastSelfCheck` passes on this GPU.
    static let deqFastEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_DEQ_FAST")

    /// Default of `DARKBLOOM_INKLING2_PREFILL_MOE_EARLY_DEQ` (edit here to flip the default).
    /// 0 = off, 1 = gate_up only, 2 = gate_up and down (full), 3 = gate_up (full) + down (half-early).
    static let earlyDeqDefault = 3
    /// `DARKBLOOM_INKLING2_PREFILL_MOE_EARLY_DEQ`: 0 = dequant after the single-buffer barrier
    /// (original), 1 = gate_up dequantizes the prefetched tile into registers before the
    /// barrier, 2 = gate_up and down (full), 3 = gate_up (full) + down (half-early: `u32[0]`
    /// before the barrier, `u32[1]` after). Only the wide NVFP4 paths (`EXACT_W32`, `EXACT_W32_2`)
    /// change; the same values reach the same threadgroup slots, so outputs are bit-identical.
    static let earlyDeqMode: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_EARLY_DEQ"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), (0 ... 3).contains(v)
        else { return earlyDeqDefault }
        return v
    }()
    @TaskLocal static var earlyDeqOverride: Int? = nil
    static var activeEarlyDeqMode: Int { earlyDeqOverride ?? earlyDeqMode }

    /// `DARKBLOOM_INKLING2_PREFILL_MOE_SC5=0` disables reusing the load-time GPU-verified packed
    /// expert scales (`sc4`/`sc5` NVFP4 and `sc3` MXFP8) in prefill MoE GEMMs (default `1`).
    static let prefillPackedScalesEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_MOE_SC5")
    @TaskLocal static var prefillPackedScalesOverride: Bool? = nil
    static var prefillPackedScalesActive: Bool { prefillPackedScalesOverride ?? prefillPackedScalesEnabled }

    /// Resolved once, at the first prefill GEMM; prints one stderr line.
    static let deqFast: Bool = {
        guard deqFastEnabled else {
            FileHandle.standardError.write(Data("deqfast off (env)\n".utf8))
            return false
        }
        let ok = deqFastSelfCheck()
        FileHandle.standardError.write(Data((ok ? "deqfast on\n" : "deqfast off (check failed)\n").utf8))
        return ok
    }()

    /// Runs the old and fast dequant on the GPU for every NVFP4 (E2M1 code x E4M3 scale byte)
    /// and MXFP8 (E4M3 code x E8M0 scale byte) pair, each code at every position of a unit,
    /// through `store_one` and (NVFP4) the wide `store32_off`, and compares the BF16 bits.
    /// The NVFP4 global scale is applied in the epilogue, not in the tile, so it is not an input.
    static func deqFastSelfCheck() -> Bool {
        let out = deqCheckKernel(
            [constants.bytes], template: [("T", DType.bfloat16)],
            grid: (65_536, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[65_536]], outputDTypes: [.uint32])[0]
        return out.max().item(UInt32.self) == 0
    }

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// The kernels need the M5 neural accelerators.
    static var active: Bool {
        (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Threadgroup tile of the grouped GEMMs.
    struct Tile: Hashable, Sendable {
        /// Pairs of one expert per tile.
        var rows = 128
        /// Output columns per tile.
        var columns = 64
        /// K per weight tile.
        var depth = 64
        /// Simdgroups along the rows and the columns.
        var rowGroups = 4
        var columnGroups = 2
        /// Padding of each weight-tile row in threadgroup memory (elements).
        /// `0` enables the bank-conflict-free XOR-swizzled 64-wide layout (`16.0 KiB` TG).
        var padding = 0
        /// Single-buffered threadgroup weight staging (halves TG memory for higher occupancy).
        var singleBuffered = false

        var threads: Int { 32 * rowGroups * columnGroups }

        var valid: Bool {
            rows % (16 * rowGroups) == 0 && columns % (32 * columnGroups) == 0
                && depth % 32 == 0 && depth >= 32 && padding % 8 == 0
                && threads <= 1024
                && (singleBuffered ? 1 : 2) * columns * (depth + padding) * 2 <= 32 * 1024
        }
    }

    /// Bench and test hook: overrides `defaultTile` for the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    @TaskLocal static var useActivationFactors = true

    static func parseEnvTile(_ name: String) -> Tile? {
        let raw = ProcessInfo.processInfo.environment[name]
        let v = raw?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count == 6 || v.count == 7 else { return nil }
        let tile = Tile(
            rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
            padding: v[5], singleBuffered: v.count == 7 && v[6] != 0)
        return tile.valid ? tile : nil
    }

    /// Environment override from `DARKBLOOM_INKLING2_MOE_PREFILL_TILE` =
    /// `rows,columns,depth,rowGroups,columnGroups,padding`, when valid.
    static let envTile: Tile? = parseEnvTile("DARKBLOOM_INKLING2_MOE_PREFILL_TILE")
    /// Optional separate override for the down projection (`DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_TILE`).
    static let envDownTile: Tile? = parseEnvTile("DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_TILE")

    /// The tuned tile for large batches (> 48 avg pairs/expert), or `envTile`.
    static let defaultTile: Tile = envTile ?? Tile()

    /// Bank-conflict-free XOR-swizzled `BM = 128, BN = 64, BK = 64` tile (`4x2`
    /// simdgroups, `NT = 256`, `TM = 2`, `TN = 2`, `PAD = 0`, `16.0 KiB` TG mem exact,
    /// `80-82 GPR`, `0 B` spill on `applegpu_g17s`): cuts double-buffered weight SRAM
    /// from `20.0 KiB` (1 TG/core) to `16.0 KiB` (2 TGs/core = 2x occupancy) while
    /// preserving full `BM = 128` hot-expert reuse and peak 128 B/cycle TG bandwidth.
    static let adaptiveTile = Tile(
        rows: 128, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 0)

    /// Legacy `BM = 64` tile kept selectable via `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`.
    static let smallTile = Tile(
        rows: 64, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 0)

    /// Single-buffered high-occupancy `c1k64_p8` tile (`64x64 k64 2x2 pad=8 SB`, `9.2 KiB` TG, 3 TG/core).
    static let c1k64P8Tile = Tile(
        rows: 64, columns: 64, depth: 64, rowGroups: 2, columnGroups: 2, padding: 8,
        singleBuffered: true)
    /// Single-buffered `k128_n32_4x1_p8` tile (`64x32 k128 4x1 pad=8 SB`, `8.7 KiB` TG, 3 TG/core, default UP).
    static let k128N32P8Tile = Tile(
        rows: 64, columns: 32, depth: 128, rowGroups: 4, columnGroups: 1, padding: 8,
        singleBuffered: true)
    /// Single-buffered `c1k128_p8` tile (`64x64 k128 2x2 pad=8 SB`, `17.4 KiB` TG, `EXACT_W32_2`, default DOWN).
    static let c1k128P8Tile = Tile(
        rows: 64, columns: 64, depth: 128, rowGroups: 2, columnGroups: 2, padding: 8,
        singleBuffered: true)
    /// `DARKBLOOM_INKLING2_MOE_USE_C1K64P8=0` reverts from `k128` defaults to `adaptiveTile` (default `1`).
    static let useC1k64P8: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_USE_C1K64P8"] != "0"

    /// `DARKBLOOM_INKLING2_MOE_WIDE32=0` disables 128-bit `uint4` (32-weight) NVFP4 loads (default `1`).
    static let wide32Enabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_WIDE32")
    @TaskLocal static var wide32Override: Bool? = nil
    static var wide32Active: Bool { wide32Override ?? wide32Enabled }

    /// `DARKBLOOM_INKLING2_MOE_VF1_KK16=1` uses `kk += 16` (`65 GPR`) in `vf == 1` (default `0`).
    static let vf1KK16Enabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_VF1_KK16"] == "1"
    @TaskLocal static var vf1KK16Override: Bool? = nil
    static var vf1KK16Active: Bool { vf1KK16Override ?? vf1KK16Enabled }

    /// Named prefill MoE presets (`DARKBLOOM_INKLING2_MOE_PREFILL_MODE` / `_DOWN_MODE`),
    /// plus custom `BM,BN,BK,WM,WN,PAD,SB` syntax.
    static func parseModeTile(_ raw: String?) -> Tile? {
        guard let s = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !s.isEmpty
        else { return nil }
        let t: Tile?
        switch s {
        case "base", "c1k64p8":
            t = c1k64P8Tile
        case "c1k128p8", "k128_2x2_p8":
            t = c1k128P8Tile
        case "k128_2x2_swiz", "c1k128_swiz":
            t = Tile(rows: 64, columns: 64, depth: 128, rowGroups: 2, columnGroups: 2, padding: 0, singleBuffered: true)
        case "k128_n32_4x1_p8":
            t = k128N32P8Tile
        case "k128_n32_4x1":
            t = Tile(rows: 64, columns: 32, depth: 128, rowGroups: 4, columnGroups: 1, padding: 0, singleBuffered: true)
        default:
            let v = s.split(separator: ",").compactMap { Int($0) }
            guard v.count == 6 || v.count == 7 else { return nil }
            t = Tile(
                rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
                padding: v[5], singleBuffered: v.count == 7 && v[6] != 0)
        }
        guard let tile = t, tile.valid else { return nil }
        return tile
    }

    static let envModeTile: Tile? = parseModeTile(
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_MODE"])
    static let envDownModeTile: Tile? = parseModeTile(
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_MODE"])

    /// Selects the tile for a prefill call: honors `tileOverride`, `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`,
    /// `DARKBLOOM_INKLING2_MOE_PREFILL_MODE`, else defaults to `k128N32P8Tile` (with `c1k128P8Tile` for down).
    static func tileFor(rows: Int, topK: Int, experts: Int) -> Tile {
        if let explicit = tileOverride ?? envTile ?? envModeTile { return explicit }
        return useC1k64P8 ? k128N32P8Tile : adaptiveTile
    }

    /// One expert bank as the kernels read it.
    struct Bank {
        let format: Inkling2ExpertFormat
        let weight: MLXArray
        let scales: MLXArray?
        let packedScales: Inkling2NVFP4Scales5Bank?
        let globalScale: MLXArray?
        let experts: Int
        let outputs: Int
        let inputs: Int

        init?(_ bank: Inkling2ExpertBank) {
            if let q = bank as? Inkling2QuantizedExpertBank {
                format = q.format
                weight = q.weight
                scales = q.scales
                packedScales = Inkling2NVFP4Scales5.lookup(q.scales)
                globalScale = q.globalScale
            } else if let d = bank as? Inkling2DenseExpertBank {
                format = .dense
                weight = d.weight
                scales = nil
                packedScales = nil
                globalScale = nil
            } else {
                return nil
            }
            experts = bank.experts
            outputs = bank.outputDimensions
            inputs = bank.inputDimensions
        }

        var formatCode: Int {
            switch format {
            case .dense: 0
            case .nvfp4: 1
            case .mxfp8: 2
            }
        }

        func stored(dtype: DType) -> Bool {
            guard weight.ndim == 3, weight.dim(0) == experts, weight.dim(1) == outputs else {
                return false
            }
            switch format {
            case .dense:
                return weight.dtype == dtype && weight.dim(2) == inputs
            case .nvfp4:
                return weight.dtype == .uint32 && weight.dim(2) * 8 == inputs
                    && scales?.dtype == .uint8 && scales?.shape == [experts, outputs, inputs / 16]
                    && globalScale?.dtype == .float32 && globalScale?.size == experts
            case .mxfp8:
                return weight.dtype == .uint32 && weight.dim(2) * 4 == inputs
                    && scales?.dtype == .uint8 && scales?.shape == [experts, outputs, inputs / 32]
            }
        }
    }

    /// Resolves a valid, zero-spill tile depth for a specific projection bank (e.g. stepping
    /// `BK = 128` down to `BK = 64` when `K % 128 != 0` or on `MXFP8` with `TM >= 2`).
    static func resolvedBankTile(_ tile: Tile, for bank: Bank) -> Tile? {
        var t = tile
        if bank.inputs % t.depth != 0 {
            guard bank.inputs % 64 == 0 else { return nil }
            t.depth = 64
        }
        let tm = t.rows / (16 * t.rowGroups)
        if bank.format == .mxfp8 && t.depth >= 128 && tm >= 2 && bank.inputs % 64 == 0 {
            t.depth = 64
        }
        return t.valid ? t : nil
    }

    /// Whether the kernels take `rows` tokens of width `hidden` in `dtype`.
    static func covers(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank, tile: Tile
    ) -> Bool {
        let intermediate = gateUp.outputs / 2
        return active && tile.valid && dtype == .bfloat16 && rows > 0 && topK > 0
            && topK <= gateUp.experts && gateUp.experts <= 1024
            && rows * topK <= Int(Int32.max) / max(gateUp.outputs, hidden)
            && gateUp.format == down.format && gateUp.experts == down.experts
            && gateUp.inputs == hidden && down.outputs == hidden && down.inputs == intermediate
            && gateUp.outputs % 2 == 0 && gateUp.outputs % tile.columns == 0
            && hidden % tile.columns == 0 && hidden % 8 == 0
            && resolvedBankTile(tile, for: gateUp) != nil
            && resolvedBankTile(tile, for: down) != nil
            && gateUp.stored(dtype: dtype) && down.stored(dtype: dtype)
    }

    static func selectTile(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank
    ) -> Tile? {
        let preferred = tileFor(rows: rows, topK: topK, experts: gateUp.experts)
        if covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, tile: preferred) {
            return preferred
        }
        if tileOverride == nil, envTile == nil, preferred != defaultTile,
            covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, tile: defaultTile)
        {
            return defaultTile
        }
        return nil
    }

    /// `Inkling2SparseMoE` for a prefill call: the module's router, then the
    /// grouped kernels. Nil when the kernels are off or do not cover the call.
    static func sparseMoE(_ moe: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray? {
        guard active, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let shape = x.shape
        let flat = x.reshaped(-1, shape.last!)
        guard let tile = selectTile(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down)
        else { return nil }
        let presorted: Bool
        let indices: MLXArray
        let weights: MLXArray
        if let routed = Inkling2ExactFP32.routePrefill(
            moe.router, flat, sortAscending: Inkling2Diagnostics.routerIndices == nil)
        {
            (indices, weights) = routed
            presorted = Inkling2Diagnostics.routerIndices == nil
        } else {
            (indices, weights) = moe.router(flat)
            presorted = false
        }
        Inkling2Diagnostics.section?("router", [indices, weights])
        return experts(
            flat, indices: indices, weights: weights, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile, presorted: presorted
        ).reshaped(shape)
    }

    /// Fused prefill `Inkling2SparseMoE` + `postMLPConvolution` + FP32 residual + next conv state.
    static func sparseMoEWithPostMLP(
        _ moe: Inkling2SparseMoE, _ x: MLXArray, _ conv: Inkling2ShortConvolution,
        residual: MLXArray, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (output: MLXArray, next: MLXArray)? {
        guard active, postMLPFuseEnabled, Inkling2StageFusion.active, Inkling2Diagnostics.section == nil,
            x.ndim == 3, x.dtype == .bfloat16, residual.shape == x.shape, residual.dtype == .float32,
            dtype == .bfloat16, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let (b, l, hidden) = (x.dim(0), x.dim(1), x.dim(2))
        let (kConv, topK, bt, tg) = (conv.kernel, moe.router.topK, combineTile, combineThreads)
        guard b > 0, l > 0, kConv >= 2, kConv <= 8, topK <= 255, conv.weight.size == hidden * kConv,
            hidden % 4 == 0, (bt + kConv - 1) * topK * 8 <= 16_384,
            !((state as? Inkling2EngineStepState)?.capturesPositions ?? false)
        else { return nil }
        let flat = x.reshaped(b * l, hidden)
        guard let tile = selectTile(
            rows: b * l, hidden: hidden, dtype: x.dtype, topK: topK, gateUp: gateUp, down: down)
        else { return nil }
        let stored = state.convState(slot: slot, .postMLP)
        let hasPrev = stored != nil
        if let stored {
            guard stored.shape == [b, kConv - 1, hidden], stored.dtype == x.dtype else { return nil }
        }
        let prev = stored ?? constants.dummy(x.dtype)
        guard [.bfloat16, .float16, .float32].contains(conv.weight.dtype) else { return nil }
        let presorted: Bool
        let indices: MLXArray
        let weights: MLXArray
        if let routed = Inkling2ExactFP32.routePrefill(
            moe.router, flat, sortAscending: Inkling2Diagnostics.routerIndices == nil)
        {
            (indices, weights) = routed
            presorted = Inkling2Diagnostics.routerIndices == nil
        } else {
            (indices, weights) = moe.router(flat)
            presorted = false
        }
        Inkling2Diagnostics.section?("router", [indices, weights])
        let pairs = b * l * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32)).reshaped(pairs)
        let (projected, invOrder) = expertsProjected(
            flat, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile)
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        let chunks = (l + bt - 1) / bt
        let twCode = conv.weight.dtype == .float32 ? 2 : (conv.weight.dtype == .float16 ? 1 : 0)
        let engine = state as? Inkling2EngineStepState
        let attentionNext: MLXArray? = {
            guard packedSSMEnabled, let engine, engine.dtype == dtype, l > 16,
                let next = engine.prefillAttentionStateForPackedSSM(slot: slot),
                next.shape == [b, kConv - 1, hidden], next.dtype == x.dtype
            else { return nil }
            return next
        }()
        let packedSSM = attentionNext != nil
        func combineLaunch(prefetch: Bool) -> MLXFast.MLXFastKernel.Launch {
            let key = Key(
                kind: (packedSSM ? 6 : 4) + (prefetch ? 100 : 0),
                format: (kConv << 5) | (twCode << 2) | (presorted ? 2 : 0) | (hasPrev ? 1 : 0),
                n: hidden, k: b, experts: l, topK: topK, rows: b * l, tile: Tile())
            return launches.launch(key) {
                let kernel = packedSSM
                    ? (prefetch ? combinePackedPostMLPPrefetchKernel : combinePackedPostMLPKernel)
                    : (prefetch ? combinePostMLPPrefetchKernel : combinePostMLPKernel)
                return kernel.prepare(
                    template: [
                        ("T", x.dtype), ("TW", conv.weight.dtype), ("N", hidden), ("TOPK", topK),
                        ("KCONV", kConv), ("BT", bt), ("HAS_PREV", hasPrev), ("SORTED_ASC", presorted),
                        ("DIV", Inkling2StageFusion.bits(sqrt(Float(kConv + 1)))),
                    ],
                    grid: ((hidden / 4 + tg - 1) / tg * tg, chunks * b, 1), threadGroup: (tg, 1, 1),
                    outputShapes: [[b, l, hidden], [b, kConv - 1, packedSSM ? 2 * hidden : hidden]],
                    outputDTypes: [dtype, x.dtype])
            }
        }
        let prefetch = combinePrefetchEnabled && topK <= 16
        let launch = combineLaunch(prefetch: prefetch)
        var inputs = [projected, flatIndices, invOrder, w, prev, conv.weight, residual.reshaped(b, l, hidden)]
        if let attentionNext { inputs.append(attentionNext) }
        let out = launch(inputs)
        if prefetch && combinePrefetchCheck {
            checkCombinePrefetch(
                variant: (packedSSM ? 2 : 0) | (hasPrev ? 1 : 0), out, combineLaunch(prefetch: false)(inputs))
        }
        if attentionNext != nil, let engine {
            engine.stagePrefillPackedSSM(slot: slot, ssm: out[1], length: l)
            return (out[0], out[1][0..., 0..., hidden...])
        }
        state.setConvState(slot: slot, .postMLP, out[1], input: out[0])
        return (out[0], out[1])
    }

    /// Runs plan + gate/up + down prefill GEMMs returning `projected` `[R * topK, H]` in sorted
    /// expert order plus `invOrder` mapping token-pair index `i` -> sorted row `slot`.
    static func expertsProjected(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile
    ) -> (projected: MLXArray, invOrder: MLXArray) {
        let rows = x.dim(0)
        let pairs = rows * topK
        let experts = gateUp.experts
        let maximumTiles = pairs / tile.rows + min(experts, pairs)
        let downTile: Tile = {
            let explicitDown = envDownTile ?? envDownModeTile
            let defaultDown: Tile? = (tileOverride == nil && envTile == nil && envModeTile == nil
                && useC1k64P8 && tile == k128N32P8Tile) ? c1k128P8Tile : nil
            if let dt = explicitDown ?? defaultDown, tileOverride == nil, dt.rows == tile.rows,
                covers(rows: rows, hidden: x.dim(1), dtype: x.dtype, topK: topK, gateUp: gateUp, down: down, tile: dt)
            {
                return dt
            }
            return tile
        }()

        let plan = launches.launch(
            Key(
                kind: 0, format: 0, n: 0, k: 0, experts: experts, topK: topK, rows: rows,
                tile: Tile(rows: tile.rows, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)
            )
        ) {
            planKernel.prepare(
                template: [("E", experts), ("BM", tile.rows), ("MAXT", maximumTiles)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maximumTiles * 4], [pairs], [pairs]],
                outputDTypes: [.int32, .int32, .int32])
        }([flatIndices])
        Inkling2Diagnostics.section?("moe-sort", plan)

        func product(_ input: MLXArray, _ bank: Bank, up: Bool, useTile: Tile) -> MLXArray {
            let effTile = resolvedBankTile(useTile, for: bank) ?? useTile
            let (n, k) = (bank.outputs, bank.inputs)
            let table = up && input.dtype == .bfloat16 && useActivationFactors && pairs >= 1024
                && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
            let useWide32 = wide32Active && bank.format == .nvfp4 && effTile.depth % 32 == 0
            let useVF1KK16 = vf1KK16Active
            let deqFastFlag = input.dtype == .bfloat16 && deqFast
            let edMode = activeEarlyDeqMode
            let earlyDeqLevel: Int = up
                ? (edMode >= 1 ? 2 : 0)
                : (edMode == 2 ? 2 : (edMode == 3 ? 1 : 0))
            let exactW32 = useWide32 && effTile.columns * (effTile.depth / 32) == effTile.threads
            let wsBytes = (effTile.singleBuffered ? 1 : 2) * effTile.columns * (effTile.depth + effTile.padding) * 2
            let scMode: Int
            let scAllFit: Bool
            let scPacked: MLXArray
            if prefillPackedScalesActive, let ps = bank.packedScales,
                ps.experts == experts, ps.outputs == n, ps.inputs == k,
                effTile.columns % 4 == 0, n % 4 == 0,
                (bank.format == .nvfp4 && (ps.mode == 1 || ps.mode == 2 || ps.mode == 3)
                    && effTile.depth % 32 == 0)
                    || (bank.format == .mxfp8 && (ps.mode == 4 || ps.mode == 5))
            {
                let regScUp = exactW32 && effTile.depth == 128 && (ps.mode == 1 || ps.mode == 2)
                let scTgBytes = regScUp ? 0 : (effTile.columns * (k / 32) * (ps.mode <= 3 ? 2 : 1))
                if wsBytes + scTgBytes <= 32 * 1024 {
                    scMode = ps.mode
                    scAllFit = ps.allFit
                    scPacked = ps.packed
                } else {
                    scMode = 0
                    scAllFit = false
                    scPacked = constants.bytes
                }
            } else {
                scMode = 0
                scAllFit = false
                scPacked = constants.bytes
            }
            let baseKind = table ? 5 : (up ? 1 : 2)
            let flags = (useWide32 ? 1 : 0)
                | (useVF1KK16 ? 2 : 0)
                | (scMode << 2)
                | (scAllFit ? 32 : 0)
                | (earlyDeqLevel << 6)
            let key = Key(
                kind: baseKind + flags * 8, format: bank.formatCode, n: n, k: k, experts: experts,
                topK: topK, rows: rows, tile: effTile)
            let launch = launches.launch(key) {
                gemmKernel.prepare(
                    template: [
                        ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                        ("E", experts), ("TOPK", topK), ("BM", effTile.rows), ("BN", effTile.columns),
                        ("BK", effTile.depth), ("WM", effTile.rowGroups), ("WN", effTile.columnGroups),
                        ("PAD", effTile.padding), ("SB", effTile.singleBuffered), ("WIDE32", useWide32),
                        ("VF1_KK16", useVF1KK16), ("RELAX", true), ("UP", up), ("TABLE", table),
                        ("DEQ_FAST", deqFastFlag),
                        ("EARLY_DEQ", earlyDeqLevel),
                        ("SC_MODE", scMode),
                        ("SC_ALL_FIT", scAllFit),
                    ],
                    grid: (n / effTile.columns * effTile.threads, maximumTiles, 1),
                    threadGroup: (effTile.threads, 1, 1),
                    outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
            }
            return launch([
                input, plan[0], plan[1], bank.weight, bank.scales ?? constants.bytes,
                bank.globalScale ?? constants.ones,
                table ? constants.activationFactors(gateCap, upCap) : constants.caps(gateCap, upCap),
                scPacked,
            ])[0]
        }

        let activated = product(x, gateUp, up: true, useTile: tile)
        Inkling2Diagnostics.section?("moe-gate-up+act", [activated])
        let projected = product(activated, down, up: false, useTile: downTile)
        Inkling2Diagnostics.section?("moe-down", [projected])
        return (projected, plan[2])
    }

    /// The routed experts of `x` `[R, H]` for `indices` `[R, topK]` (distinct
    /// per row) and FP32 route `weights` `[R, topK]`; `[R, H]` in `x.dtype`.
    /// The caller checks `covers`.
    static func experts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, presorted: Bool = false
    ) -> MLXArray {
        let (rows, hidden, topK) = (x.dim(0), x.dim(1), indices.dim(1))
        let pairs = rows * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)
        let (projected, invOrder) = expertsProjected(
            x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
            gateCap: gateCap, upCap: upCap, tile: tile)

        let tg = min(512, max(32, ((hidden / 8 + 31) / 32) * 32))
        let combine = launches.launch(
            Key(
                kind: 3, format: presorted ? 1 : 0, n: hidden, k: 0, experts: 0, topK: topK,
                rows: rows, tile: tile)
        ) {
            combineKernel.prepare(
                template: [
                    ("T", x.dtype), ("N", hidden), ("TOPK", topK), ("SORTED_ASC", presorted),
                ],
                grid: (tg, rows, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [x.dtype])
        }
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        return combine([projected, flatIndices, invOrder, w])[0]
    }

    // MARK: - Launches

    struct Key: Hashable {
        let kind: Int
        let format: Int
        let n: Int
        let k: Int
        let experts: Int
        let topK: Int
        let rows: Int
        let tile: Tile
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        /// Row counts vary with chunking; start over rather than keep every one.
        static let capacity = 1024

        func launch(_ key: Key, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.capacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
    }

    static let launches = Launches()

    final class Constants: @unchecked Sendable {
        private let lock = NSLock()
        private var caps: [UInt64: MLXArray] = [:]
        private var activationTables: [UInt64: MLXArray] = [:]
        // Eight elements: smaller inputs bind in the constant address space.
        let bytes = MLXArray([UInt8](repeating: 0, count: 8))
        let ones = MLXArray([Float](repeating: 1, count: 8))
        let bf16Zeros = MLXArray.zeros([8], dtype: .bfloat16)
        let f16Zeros = MLXArray.zeros([8], dtype: .float16)
        let f32Zeros = MLXArray.zeros([8], dtype: .float32)

        func dummy(_ dtype: DType) -> MLXArray {
            switch dtype {
            case .bfloat16: bf16Zeros
            case .float16: f16Zeros
            default: f32Zeros
            }
        }

        func caps(_ gate: Float, _ up: Float) -> MLXArray {
            lock.withLock {
                let key = UInt64(gate.bitPattern) << 32 | UInt64(up.bitPattern)
                if let a = caps[key] { return a }
                let a = MLXArray([gate, up])
                eval(a)
                caps[key] = a
                return a
            }
        }

        func activationFactors(_ gate: Float, _ up: Float) -> MLXArray {
            let params = caps(gate, up)
            let key = UInt64(gate.bitPattern) << 32 | UInt64(up.bitPattern)
            return lock.withLock {
                if let values = activationTables[key] { return values }
                let values = activationTableKernel(
                    [params], grid: (131_072, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[131_072]], outputDTypes: [.float32])[0]
                eval(values)
                if activationTables.count >= 16 { activationTables.removeAll() }
                activationTables[key] = values
                return values
            }
        }
    }

    static let constants = Constants()

    // MARK: - Kernels

    static let activationHeader = #"""
namespace inkling_prefill_act {
inline float gate(float z, float cap) {
    return (metal::precise::tanh(z / cap) * cap) * (1.0f / (1.0f + metal::precise::exp(-z)));
}
inline float up(float z, float cap) {
    return metal::precise::tanh(z / cap) * cap;
}
}
"""#

    /// The GEMM rounds gate and up to BF16 before activation; cache the two
    /// separate Float32 factors, keeping the final product and BF16 cast intact.
    static let activationTableKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_act_factors", inputNames: ["caps"], outputNames: ["out"],
        source: #"""
const uint i = thread_position_in_grid.x;
const float z = as_type<float>((i & 65535u) << 16);
out[i] = i < 65536u ? inkling_prefill_act::gate(z, caps[0]) : inkling_prefill_act::up(z, caps[1]);
"""#,
        header: activationHeader)

    /// One threadgroup of 1024 threads groups the pairs by expert: `order`
    /// lists the pairs by ascending expert and `tiles` has one
    /// (expert, first, count, 0) row per tile of at most BM pairs in ascending
    /// expert order (keeping split hot-expert chunks adjacent in SLC and streaming
    /// expert weights linearly from DRAM), expert -1 past the last.
    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv"],
        source: #"""
threadgroup atomic_int counts[E];
threadgroup int ntiles;
constexpr int EPL = (E + 31) / 32;
const int tid = int(thread_index_in_threadgroup);
const int nt = int(threads_per_threadgroup.x);
const int P = int(idx_shape[0]);
for (int e = tid; e < E; e += nt) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) atomic_fetch_add_explicit(&counts[idx[i]], 1, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    const int lane = int(thread_index_in_simdgroup);
    int tot[EPL];
    int pairs = 0;
    int chunks = 0;
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
        tot[j] = c;
        pairs += c;
        chunks += (c + BM - 1) / BM;
    }
    int at = simd_prefix_exclusive_sum(pairs);
    int item = simd_prefix_exclusive_sum(chunks);
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        if (x < E) {
            atomic_store_explicit(&counts[x], at, memory_order_relaxed);
            for (int q = 0; q * BM < tot[j]; q++) {
                *reinterpret_cast<device int4*>(tiles + (item + q) * 4) =
                    int4(x, at + q * BM, min(BM, tot[j] - q * BM), 0);
            }
            at += tot[j];
            item += (tot[j] + BM - 1) / BM;
        }
    }
    if (lane == 31) ntiles = item;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// Order inside an expert is not fixed: every pair's result depends only on its own row.
for (int i = tid; i < P; i += nt) {
    const uint e = idx[i];
    const int slot = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    order[slot] = i;
    inv[i] = slot;
}
for (int row = ntiles + tid; row < MAXT; row += nt) {
    *reinterpret_cast<device int4*>(tiles + row * 4) = int4(-1, 0, 0, 0);
}
"""#)

    /// Grouped expert product on the neural accelerators, one threadgroup per
    /// (column tile, row tile), weight tiles dequantized into double-buffered
    /// threadgroup memory. UP: rows are token rows read by index, epilogue is
    /// the softcapped SwiGLU on interleaved gate/up columns, written in plan
    /// order `[P, N/2]`. Down: rows in plan order, each pair's row written at
    /// the pair's index `[P, N]`.
    static let gemmKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps", "psc"], outputNames: ["out"],
        source: #"""
constexpr int NSG = WM * WN;
constexpr int NT = NSG * 32;
constexpr int SM = BM / WM;
constexpr int SN = BN / WN;
constexpr int TM = SM / 16;
constexpr int TN = SN / 16;
constexpr int LDW = BK + PAD;
constexpr int UPR = BK / moe::unit_values<FMT>();
constexpr int UPT = (BN * UPR + NT - 1) / NT;
constexpr int KB = K / BK;
constexpr bool USE_W32 = (WIDE32 && FMT == 1 && (BK % 32 == 0));
constexpr int WPR = BK / 32;
constexpr int WPT = USE_W32 ? ((BN * WPR + NT - 1) / NT) : 1;
constexpr bool EXACT_W32 = (USE_W32 && WPT == 1 && BN * WPR == NT);
constexpr bool EXACT_W32_2 = (USE_W32 && WPT == 2 && BN * WPR == 2 * NT && (NT % WPR == 0) && ((BN / 2) % 8 == 0));
constexpr bool EXACT_W32_ANY = EXACT_W32 || EXACT_W32_2;
constexpr bool EXACT1 = (!USE_W32 && UPT == 1 && BN * UPR == NT);
constexpr bool SWIZ = (PAD == 0 && (BK % 64 == 0));
constexpr bool REG_SC_UP = EXACT_W32 && (WPR == 4) && (SC_MODE == 1 || SC_MODE == 2);
constexpr bool USE_TG_SC16 = (!REG_SC_UP) && (SC_MODE >= 1 && SC_MODE <= 3);
constexpr bool USE_TG_SC8 = (SC_MODE >= 4);
threadgroup T ws[(SB ? 1 : 2) * BN * LDW];
threadgroup ushort tgSc16[USE_TG_SC16 ? (BN * (K / 32)) : 1];
threadgroup uchar tgSc8[USE_TG_SC8 ? (BN * (K / 32)) : 1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int item = int(threadgroup_position_in_grid.y);
const int4 tmeta = *reinterpret_cast<const device int4*>(tiles + item * 4);
const int expert = tmeta.x;
if (expert < 0) return;
const int start = tmeta.y;
const int count = tmeta.z;
const int n0 = int(threadgroup_position_in_grid.x) * BN;
// Pre-decode packed scales into threadgroup SRAM before `acc[TM][TN]` enters live range.
if constexpr (USE_TG_SC16 || USE_TG_SC8) {
    moe::predecode_scales<SC_MODE, SC_ALL_FIT, BN, NSG, N, K>(
        tgSc16, tgSc8, reinterpret_cast<const device uchar*>(psc), sc, expert, n0, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const int sm = int(sg) / WN;
const int sn = int(sg) % WN;
constexpr int ROW_STRIDE = WM * 16;
const int r0 = sm * 16;
const int vf = count <= r0 ? 0 : min(TM, (count - r0 + ROW_STRIDE - 1) / ROW_STRIDE);
const short2 fc = moe::coord(lane);
// Rows past `count` read the tile's first row; their results are never stored.
// Empty row simdgroups (vf == 0) skip aoff/acc setup and all NAX MMAs while still
// participating in cooperative weight dequantization & barriers.
uint aoff[TM * 2];
vec<float, 8> acc[TM][TN];
if (vf > 0) {
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < TM; f++) {
        if (f < vf) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++) {
                const int r = r0 + f * ROW_STRIDE + fc.y + i * 8;
                const int rr = r < count ? r : 0;
                const int src = UP ? order[start + rr] / TOPK : start + rr;
                aoff[f * 2 + i] = uint(src) * uint(K) + uint(fc.x);
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) acc[f][t] = 0.0f;
        }
    }
}
const device uchar* wb = (const device uchar*)w;
moe::wunit_t<FMT> u[USE_W32 ? 1 : UPT];
moe::wunit32_t u32[WPT];
const int wrow = EXACT_W32_ANY ? (int(tid) / WPR) : (EXACT1 ? (int(tid) / UPR) : 0);
const int wc = EXACT_W32_ANY ? (int(tid) % WPR) : (EXACT1 ? (int(tid) % UPR) : 0);
const size_t grow1 = size_t(expert) * N + size_t(n0 + wrow);
const device uchar* wp_base = EXACT_W32_ANY ? (wb + grow1 * (K / 2) + size_t(wc * 16))
    : (FMT == 1 ? (wb + grow1 * (K / 2) + size_t(wc * 8))
    : (FMT == 2 ? (wb + grow1 * K + size_t(wc * 16)) : (wb + (grow1 * K + size_t(wc * 8)) * 2)));
const device uchar* scp_base = EXACT_W32_ANY ? (sc + grow1 * (K / 16) + size_t(wc * 2))
    : (FMT == 1 ? (sc + grow1 * (K / 16) + size_t(wc))
    : (FMT == 2 ? (sc + grow1 * (K / 32) + size_t((wc * 16) / 32)) : sc));
// Zero-TG in-register packed scales for NVFP4 UP (EXACT_W32, WPR == 4): keeps 8.5 KiB TG (3 TGs/core).
uint rscA0 = 0u, rscA1 = 0u, rscA2 = 0u, rscB0 = 0u, rscB1 = 0u, rscB2 = 0u;
uint rscBaseA = 0u, rscBaseB = 0u;
if constexpr (REG_SC_UP) {
    const uint tileIdx = uint(expert) * uint(N >> 2) + uint((n0 + wrow) >> 2);
    const uint rInTile = uint(wrow) & 3u;
    const uint laneA = (rInTile << 3) | uint(wc);
    const uint laneB = laneA | 4u;
    const device uint* p32 = reinterpret_cast<const device uint*>(psc);
    if constexpr (SC_MODE == 1) {
        const device uint* ps = p32 + size_t(tileIdx) * 96u;
        rscA0 = ps[laneA]; rscA1 = ps[32u + laneA]; rscA2 = ps[64u + laneA];
        rscB0 = ps[laneB]; rscB1 = ps[32u + laneB]; rscB2 = ps[64u + laneB];
        rscBaseA = (rscA0 >> 30) | ((rscA1 >> 28) & 0xCu) | ((rscA2 >> 26) & 0x30u);
        rscBaseB = (rscB0 >> 30) | ((rscB1 >> 28) & 0xCu) | ((rscB2 >> 26) & 0x30u);
    } else {
        const device uint* ps = p32 + size_t(tileIdx) * 80u;
        rscA0 = ps[laneA]; rscA1 = ps[32u + laneA];
        rscA2 = (ps[64u + (laneA >> 1)] >> ((laneA & 1u) << 4)) & 0xFFFFu;
        rscB0 = ps[laneB]; rscB1 = ps[32u + laneB];
        rscB2 = (ps[64u + (laneB >> 1)] >> ((laneB & 1u) << 4)) & 0xFFFFu;
        rscBaseA = (rscA2 >> 8) & 0x3Fu;
        rscBaseB = (rscB2 >> 8) & 0x3Fu;
    }
}
auto regScAt = [&](int kbIdx) -> ushort {
    const bool odd = (kbIdx & 1) != 0;
    const uint it = uint(kbIdx >> 1);
    const uint bc = odd ? rscBaseB : rscBaseA;
    if constexpr (!SC_ALL_FIT) {
        if (bc == 63u) return *(const device ushort*)(scp_base + size_t(kbIdx * (BK / 16)));
    }
    const uint base = bc + 64u;
    if constexpr (SC_MODE == 1) {
        const uint wv = odd
            ? (it < 3u ? rscB0 : (it < 6u ? rscB1 : rscB2))
            : (it < 3u ? rscA0 : (it < 6u ? rscA1 : rscA2));
        const uint sh = (it < 3u ? it : (it < 6u ? (it - 3u) : (it - 6u))) * 10u;
        const uint pair = wv >> sh;
        return ushort((base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8));
    } else {
        const uint pair = odd
            ? (it < 4u ? (rscB0 >> (it * 8u)) : (it < 8u ? (rscB1 >> ((it - 4u) * 8u)) : rscB2))
            : (it < 4u ? (rscA0 >> (it * 8u)) : (it < 8u ? (rscA1 >> ((it - 4u) * 8u)) : rscA2));
        return ushort((base + (pair & 15u)) | ((base + ((pair >> 4) & 15u)) << 8));
    }
};
constexpr size_t W_HALF_STRIDE = size_t(BN / 2) * size_t(K / 2);
constexpr size_t SC_HALF_STRIDE = size_t(BN / 2) * size_t(K / 16);
constexpr int WS_HALF_STRIDE = SWIZ ? ((BN / 2) * (BK / 8)) : ((BN / 2) * LDW);
constexpr int TG_SC16_STRIDE = K / 32;
const int sw_w = ((wrow & 3) << 1) | ((wrow >> 2) & 1);
const int ws_off32 = SWIZ ? (wrow * (BK / 8) + ((wc * 4) ^ sw_w)) : (wrow * LDW + wc * 32);
const int ws_off = (SWIZ && EXACT1)
    ? (wrow * (BK / 8) + ((wc * 2) ^ sw_w))
    : (wrow * LDW + wc * moe::unit_values<FMT>());
const threadgroup ushort* tgScPtr = USE_TG_SC16 ? (tgSc16 + wrow * TG_SC16_STRIDE + wc) : tgSc16;
const threadgroup uchar* tgSc8Ptr = USE_TG_SC8 ? (tgSc8 + wrow * (K / 32) + (wc >> 1)) : tgSc8;
if constexpr (EXACT_W32) {
    u32[0].d = *(const device uint4*)(wp_base);
    u32[0].s = REG_SC_UP ? regScAt(0) : (USE_TG_SC16 ? tgScPtr[0] : *(const device ushort*)(scp_base));
    moe::store32_off<T, SWIZ, DEQ_FAST>(ws, ws_off32, u32[0]);
} else if constexpr (EXACT_W32_2) {
    u32[0].d = *(const device uint4*)(wp_base);
    u32[0].s = USE_TG_SC16 ? tgScPtr[0] : *(const device ushort*)(scp_base);
    u32[1].d = *(const device uint4*)(wp_base + W_HALF_STRIDE);
    u32[1].s = USE_TG_SC16 ? tgScPtr[(BN / 2) * TG_SC16_STRIDE] : *(const device ushort*)(scp_base + SC_HALF_STRIDE);
    moe::store32_off<T, SWIZ, DEQ_FAST>(ws, ws_off32, u32[0]);
    moe::store32_off<T, SWIZ, DEQ_FAST>(ws, ws_off32 + WS_HALF_STRIDE, u32[1]);
} else if constexpr (USE_W32) {
    if constexpr (USE_TG_SC16) {
        moe::fetch32_tg_at<BN, BK, NT, N, K, WPT>(u32, wb, tgSc16, expert, n0, 0, tid);
    } else {
        moe::fetch32_at<BN, BK, NT, N, K, WPT>(u32, wb, sc, expert, n0, 0, tid);
    }
    moe::store32<T, BN, BK, LDW, NT, WPT, SWIZ, DEQ_FAST>(ws, u32, tid);
} else if constexpr (SWIZ && EXACT1) {
    if constexpr (USE_TG_SC8 && FMT == 2) {
        moe::fetch_at_mx_tg<FMT, BK>(u[0], wp_base, tgSc8Ptr, 0);
    } else {
        moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    }
    threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
    moe::store_one<T, FMT, DEQ_FAST>(ws_u4 + ws_off, ws_u4 + (ws_off ^ 1), u[0]);
} else if constexpr (EXACT1) {
    if constexpr (USE_TG_SC8 && FMT == 2) {
        moe::fetch_at_mx_tg<FMT, BK>(u[0], wp_base, tgSc8Ptr, 0);
    } else {
        moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    }
    threadgroup uint4* dst = (threadgroup uint4*)(ws + ws_off);
    moe::store_one<T, FMT, DEQ_FAST>(dst, dst + 1, u[0]);
} else if constexpr (SWIZ) {
    if constexpr (USE_TG_SC8 && FMT == 2) {
        moe::fetch_mx_tg<FMT, BN, BK, NT, N, K, UPT>(u, wb, tgSc8, expert, n0, 0, tid);
    } else {
        moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    }
    moe::store_swiz<T, FMT, BN, BK, NT, UPT, DEQ_FAST>(ws, u, tid);
} else {
    if constexpr (USE_TG_SC8 && FMT == 2) {
        moe::fetch_mx_tg<FMT, BN, BK, NT, N, K, UPT>(u, wb, tgSc8, expert, n0, 0, tid);
    } else {
        moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    }
    moe::store<T, FMT, BN, BK, LDW, NT, UPT, DEQ_FAST>(ws, u, tid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int wp_row = (sn * SN + int(fc.y)) * LDW;
const int wp_base_off = SWIZ ? wp_row : (wp_row + int(fc.x));
const int k_swiz = SWIZ
    ? (int(fc.x) ^ (((int(fc.y) & 3) << 4) | (((int(fc.y) >> 2) & 1) << 3)))
    : 0;
for (int kb = 0; kb < KB; kb++) {
    const threadgroup T* cur = SB ? ws : (ws + (kb & 1) * (BN * LDW));
    threadgroup T* nxt = SB ? ws : (ws + ((kb + 1) & 1) * (BN * LDW));
    const bool more = kb + 1 < KB;
    if (more) {
        if constexpr (EXACT_W32) {
            u32[0].d = *(const device uint4*)(wp_base + size_t((kb + 1) * (BK / 2)));
            u32[0].s = REG_SC_UP ? regScAt(kb + 1)
                : (USE_TG_SC16 ? tgScPtr[(kb + 1) * WPR] : *(const device ushort*)(scp_base + size_t((kb + 1) * (BK / 16))));
        } else if constexpr (EXACT_W32_2) {
            const device uchar* wpk = wp_base + size_t((kb + 1) * (BK / 2));
            u32[0].d = *(const device uint4*)(wpk);
            u32[1].d = *(const device uint4*)(wpk + W_HALF_STRIDE);
            if constexpr (USE_TG_SC16) {
                const int koff = (kb + 1) * WPR;
                u32[0].s = tgScPtr[koff];
                u32[1].s = tgScPtr[koff + (BN / 2) * TG_SC16_STRIDE];
            } else {
                const device uchar* scpk = scp_base + size_t((kb + 1) * (BK / 16));
                u32[0].s = *(const device ushort*)(scpk);
                u32[1].s = *(const device ushort*)(scpk + SC_HALF_STRIDE);
            }
        } else if constexpr (USE_W32) {
            if constexpr (USE_TG_SC16) {
                moe::fetch32_tg_at<BN, BK, NT, N, K, WPT>(u32, wb, tgSc16, expert, n0, kb + 1, tid);
            } else {
                moe::fetch32_at<BN, BK, NT, N, K, WPT>(u32, wb, sc, expert, n0, kb + 1, tid);
            }
        } else if constexpr (EXACT1) {
            if constexpr (USE_TG_SC8 && FMT == 2) {
                moe::fetch_at_mx_tg<FMT, BK>(u[0], wp_base, tgSc8Ptr, kb + 1);
            } else {
                moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, kb + 1);
            }
        } else {
            if constexpr (USE_TG_SC8 && FMT == 2) {
                moe::fetch_mx_tg<FMT, BN, BK, NT, N, K, UPT>(u, wb, tgSc8, expert, n0, (kb + 1) * BK, tid);
            } else {
                moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, (kb + 1) * BK, tid);
            }
        }
    }
    const uint k0 = uint(kb * BK);
    if (!VF1_KK16 && vf == 1 && (BK % 32 == 0)) {
        _Pragma("clang loop unroll(disable)")
        for (int kk = 0; kk < BK; kk += 32) {
            vec<T, 8> a[2];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; h++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(x + (aoff[i] + k0 + uint(kk + h * 16)));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[h][i * 4 + j] = v[j];
                }
            }
            if constexpr (TN == 2) {
                vec<T, 8> b[2][2];
                const threadgroup T* w0 = SWIZ ? (cur + wp_base_off + (kk ^ k_swiz)) : (cur + wp_base_off + kk);
                const threadgroup T* w1 = SWIZ ? (cur + wp_base_off + ((kk + 16) ^ k_swiz)) : (w0 + 16);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; i++) {
                        const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(w0 + (t * 16 + i * 8) * LDW);
                        const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(w1 + (t * 16 + i * 8) * LDW);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) {
                            b[t][0][i * 4 + j] = p0[j];
                            b[t][1][i * 4 + j] = p1[j];
                        }
                    }
                }
                moe::mma<T, RELAX>(acc[0][0], acc[0][1], a[0], b[0][0], b[1][0]);
                moe::mma<T, RELAX>(acc[0][0], acc[0][1], a[1], b[0][1], b[1][1]);
            } else {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; h++) {
                    const int kh = kk + h * 16;
                    const threadgroup T* wbase = SWIZ ? (cur + wp_base_off + (kh ^ k_swiz)) : (cur + wp_base_off + kh);
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t += 2) {
                        vec<T, 8> b0, b1;
                        const threadgroup T* wp0 = wbase + t * 16 * LDW;
                        const threadgroup T* wp1 = wp0 + 16 * LDW;
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(wp0 + i * 8 * LDW);
                            const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(wp1 + i * 8 * LDW);
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) { b0[i * 4 + j] = p0[j]; b1[i * 4 + j] = p1[j]; }
                        }
                        moe::mma<T, RELAX>(acc[0][t], acc[0][t + 1], a[h], b0, b1);
                    }
                }
            }
        }
    } else if (vf == TM) {
        _Pragma("clang loop unroll(disable)")
        for (int kk = 0; kk < BK; kk += 16) {
            vec<T, 8> a[TM];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(x + (aoff[f * 2 + i] + k0 + uint(kk)));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[f][i * 4 + j] = v[j];
                }
            }
            const threadgroup T* wbase = SWIZ ? (cur + wp_base_off + (kk ^ k_swiz)) : (cur + wp_base_off + kk);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t += 2) {
                vec<T, 8> b0, b1;
                const threadgroup T* wp0 = wbase + t * 16 * LDW;
                const threadgroup T* wp1 = wp0 + 16 * LDW;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(wp0 + i * 8 * LDW);
                    const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(wp1 + i * 8 * LDW);
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) { b0[i * 4 + j] = p0[j]; b1[i * 4 + j] = p1[j]; }
                }
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f], b0, b1);
                }
            }
        }
    } else if (vf > 0) {
        if constexpr (TM > 2 || VF1_KK16 || (BK % 32 != 0)) {
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < BK; kk += 16) {
                vec<T, 8> a[TM];
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f < vf) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> v = *(const device vec<T, 4>*)(x + (aoff[f * 2 + i] + k0 + uint(kk)));
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) a[f][i * 4 + j] = v[j];
                        }
                    }
                }
                const threadgroup T* wbase = SWIZ ? (cur + wp_base_off + (kk ^ k_swiz)) : (cur + wp_base_off + kk);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TN; t += 2) {
                    vec<T, 8> b0, b1;
                    const threadgroup T* wp0 = wbase + t * 16 * LDW;
                    const threadgroup T* wp1 = wp0 + 16 * LDW;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; i++) {
                        const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(wp0 + i * 8 * LDW);
                        const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(wp1 + i * 8 * LDW);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) { b0[i * 4 + j] = p0[j]; b1[i * 4 + j] = p1[j]; }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int f = 0; f < TM; f++) {
                        if (f < vf) moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f], b0, b1);
                    }
                }
            }
        }
    }
    // EARLY_DEQ: 2 = full early dequant (all WPT units before barrier),
    // 1 = half-early dequant on EXACT_W32_2 (u32[0] before barrier, u32[1] after, -4 GPRs).
    constexpr bool EARLY_FULL = (EARLY_DEQ == 2) && EXACT_W32_ANY;
    constexpr bool EARLY_HALF = (EARLY_DEQ == 1) && EXACT_W32_2;
    uint4 dq[EARLY_FULL ? WPT * 4 : (EARLY_HALF ? 4 : 1)];
    if constexpr (EARLY_FULL || EARLY_HALF) {
        if (more) {
            moe::dequant32_regs<DEQ_FAST>(u32[0], dq);
            if constexpr (EARLY_FULL && EXACT_W32_2) moe::dequant32_regs<DEQ_FAST>(u32[1], dq + 4);
        }
    }
    if (more) {
        if constexpr (SB) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (EARLY_FULL) {
            moe::store32_regs<T, SWIZ>(nxt, ws_off32, dq);
            if constexpr (EXACT_W32_2) moe::store32_regs<T, SWIZ>(nxt, ws_off32 + WS_HALF_STRIDE, dq + 4);
        } else if constexpr (EARLY_HALF) {
            moe::store32_regs<T, SWIZ>(nxt, ws_off32, dq);
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32 + WS_HALF_STRIDE, u32[1]);
        } else if constexpr (EXACT_W32) {
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32, u32[0]);
        } else if constexpr (EXACT_W32_2) {
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32, u32[0]);
            moe::store32_off<T, SWIZ, DEQ_FAST>(nxt, ws_off32 + WS_HALF_STRIDE, u32[1]);
        } else if constexpr (USE_W32) {
            moe::store32<T, BN, BK, LDW, NT, WPT, SWIZ, DEQ_FAST>(nxt, u32, tid);
        } else if constexpr (SWIZ && EXACT1) {
            threadgroup uint4* nxt_u4 = (threadgroup uint4*)nxt;
            moe::store_one<T, FMT, DEQ_FAST>(nxt_u4 + ws_off, nxt_u4 + (ws_off ^ 1), u[0]);
        } else if constexpr (EXACT1) {
            threadgroup uint4* dst = (threadgroup uint4*)(nxt + ws_off);
            moe::store_one<T, FMT, DEQ_FAST>(dst, dst + 1, u[0]);
        } else if constexpr (SWIZ) {
            moe::store_swiz<T, FMT, BN, BK, NT, UPT, DEQ_FAST>(nxt, u, tid);
        } else {
            moe::store<T, FMT, BN, BK, LDW, NT, UPT, DEQ_FAST>(nxt, u, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if (vf == 0) return;
const short2 efc = moe::coord(lane);
const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
const float gc = UP && !TABLE ? caps[0] : 1.0f;
const float uc = UP && !TABLE ? caps[1] : 1.0f;
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; f++) {
    if (f >= vf) continue;
    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < 2; i++) {
        const int r = r0 + f * ROW_STRIDE + efc.y + i * 8;
        if (r >= count) continue;
        if constexpr (UP) {
            device T* orow = out + size_t(start + r) * (N / 2);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) {
                const int n = n0 + sn * SN + t * 16 + efc.x;
                const T g0 = static_cast<T>(acc[f][t][i * 4 + 0] * inv);
                const T u0 = static_cast<T>(acc[f][t][i * 4 + 1] * inv);
                const T g1 = static_cast<T>(acc[f][t][i * 4 + 2] * inv);
                const T u1 = static_cast<T>(acc[f][t][i * 4 + 3] * inv);
                vec<T, 2> o;
                if constexpr (TABLE) {
                    o[0] = static_cast<T>(caps[as_type<ushort>(g0)] * caps[65536u + as_type<ushort>(u0)]);
                    o[1] = static_cast<T>(caps[as_type<ushort>(g1)] * caps[65536u + as_type<ushort>(u1)]);
                } else {
                    o[0] = static_cast<T>(inkling_prefill_act::gate(float(g0), gc) * inkling_prefill_act::up(float(u0), uc));
                    o[1] = static_cast<T>(inkling_prefill_act::gate(float(g1), gc) * inkling_prefill_act::up(float(u1), uc));
                }
                *(device vec<T, 2>*)(orow + n / 2) = o;
            }
        } else {
            device T* orow = out + size_t(start + r) * N;
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) {
                const int n = n0 + sn * SN + t * 16 + efc.x;
                vec<T, 4> o;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; j++) o[j] = static_cast<T>(acc[f][t][i * 4 + j] * inv);
                *(device vec<T, 4>*)(orow + n) = o;
            }
        }
    }
}
"""#,
        header: header + "\n" + activationHeader)

    /// `deqFastSelfCheck`: thread `g` takes scale byte `g & 255` and rotation `r = g >> 8`.
    /// MXFP8: byte `p` of the unit is `(r + 16 p) & 255` (all 256 codes at all 16 positions).
    /// NVFP4 (`r < 16`): nibble `p` is `(p + r) & 15`; the wide unit pairs the scale with
    /// `sb + 1`. `out[g]` is 0 when every old and fast BF16 word matches.
    static let deqCheckKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_deq_check", inputNames: ["dummy"], outputNames: ["out"],
        source: #"""
const uint gid = thread_position_in_grid.x;
const uint lid = thread_index_in_threadgroup;
threadgroup uint4 tg[128 * 8];
threadgroup uint4* o = tg + lid * 8;
const uint sb = gid & 255u;
const uint r = gid >> 8;
uint bad = uint(dummy[0]);
{
    uint wv[4];
    for (uint q = 0; q < 4; q++) {
        uint wq = 0u;
        for (uint b = 0; b < 4; b++) wq |= ((r + 16u * (q * 4u + b)) & 255u) << (8u * b);
        wv[q] = wq;
    }
    moe::wunit_t<2> u;
    u.d = uint4(wv[0], wv[1], wv[2], wv[3]);
    u.s = sb;
    moe::store_one<T, 2, false>(o, o + 1, u);
    moe::store_one<T, 2, true>(o + 2, o + 3, u);
    bad |= any(o[0] != o[2]) ? 1u : 0u;
    bad |= any(o[1] != o[3]) ? 2u : 0u;
}
if (r < 16u) {
    uint w0 = 0u, w1 = 0u;
    for (uint p = 0; p < 8; p++) {
        w0 |= ((p + r) & 15u) << (4u * p);
        w1 |= ((p + 8u + r) & 15u) << (4u * p);
    }
    moe::wunit_t<1> u;
    u.d = uint2(w0, w1);
    u.s = sb;
    moe::store_one<T, 1, false>(o, o + 1, u);
    moe::store_one<T, 1, true>(o + 2, o + 3, u);
    bad |= any(o[0] != o[2]) ? 4u : 0u;
    bad |= any(o[1] != o[3]) ? 8u : 0u;
    moe::wunit32_t v;
    v.d = uint4(w0, w1, w1, w0);
    v.s = ushort(sb | (((sb + 1u) & 255u) << 8));
    moe::store32_off<T, false, false>((threadgroup T*)o, 0, v);
    moe::store32_off<T, false, true>((threadgroup T*)(o + 4), 0, v);
    for (uint q = 0; q < 4; q++) bad |= any(o[q] != o[4 + q]) ? 16u : 0u;
}
out[gid] = bad;
"""#,
        header: header)

    /// Each token's rows times their route weights, summed in FP32 in ascending
    /// expert order from zero, rounded to T. One threadgroup per token sorts
    /// once and combines 8 columns per thread via 128-bit `uint4` loads/stores.
    static let combineKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_combine", inputNames: ["y", "idx", "inv", "wts"],
        outputNames: ["out"],
        source: #"""
#pragma clang fp contract(off)
const int t = int(threadgroup_position_in_grid.y);
const int tid = int(thread_index_in_threadgroup);
const int nt = int(threads_per_threadgroup.x);
threadgroup int slots[TOPK];
threadgroup float rwts[TOPK];
if constexpr (SORTED_ASC) {
    for (int k = tid; k < TOPK; k += nt) {
        slots[k] = inv[t * TOPK + k];
        rwts[k] = wts[t * TOPK + k];
    }
} else if (tid == 0) {
    uint e[TOPK];
    int ord[TOPK];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < TOPK; s++) e[s] = idx[t * TOPK + s];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < TOPK; s++) {
        int rank = 0;
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < TOPK; q++) rank += (e[q] < e[s] || (e[q] == e[s] && q < s)) ? 1 : 0;
        ord[rank] = s;
    }
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < TOPK; k++) {
        const int s = ord[k];
        slots[k] = inv[t * TOPK + s];
        rwts[k] = wts[t * TOPK + s];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int n = tid * 8; n < N; n += nt * 8) {
    float4 s0 = 0.0f;
    float4 s1 = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < TOPK; k++) {
        const device T* src = y + size_t(slots[k]) * N + n;
        vec<T, 4> v0, v1;
        if constexpr (sizeof(T) == 2) {
            const uint4 raw = *(const device uint4*)src;
            v0 = as_type<vec<T, 4>>(raw.xy);
            v1 = as_type<vec<T, 4>>(raw.zw);
        } else {
            v0 = *(const device vec<T, 4>*)src;
            v1 = *(const device vec<T, 4>*)(src + 4);
        }
        const float wt = rwts[k];
        float4 p0(float(v0[0]) * wt, float(v0[1]) * wt, float(v0[2]) * wt, float(v0[3]) * wt);
        float4 p1(float(v1[0]) * wt, float(v1[1]) * wt, float(v1[2]) * wt, float(v1[3]) * wt);
        s0 = s0 + p0;
        s1 = s1 + p1;
    }
    vec<T, 4> o0(static_cast<T>(s0.x), static_cast<T>(s0.y), static_cast<T>(s0.z), static_cast<T>(s0.w));
    vec<T, 4> o1(static_cast<T>(s1.x), static_cast<T>(s1.y), static_cast<T>(s1.z), static_cast<T>(s1.w));
    device T* dst = out + size_t(t) * N + n;
    if constexpr (sizeof(T) == 2) {
        *(device uint4*)dst = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    } else {
        *(device vec<T, 4>*)dst = o0;
        *(device vec<T, 4>*)(dst + 4) = o1;
    }
}
"""#)

    /// Fused prefill MoE combine + post-MLP conv + FP32 residual + next conv state (1 barrier/chunk, contiguous y).
    static let combinePostMLPKernel = makeCombinePostMLPKernel(packedSSM: false)
    static let combinePackedPostMLPKernel = makeCombinePostMLPKernel(packedSSM: true)
    static let combinePostMLPPrefetchKernel = makeCombinePostMLPKernel(packedSSM: false, prefetch: true)
    static let combinePackedPostMLPPrefetchKernel = makeCombinePostMLPKernel(packedSSM: true, prefetch: true)

    /// `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH=0` restores the combine + post-MLP kernel
    /// without cross-token load pipelining (default on; used when `topK <= 16`).
    static let combinePrefetchEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH")
    /// `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH_CHECK=1`: the first fused call of each variant
    /// also runs the old kernel on the same inputs and prints `pfmoe check: identical|MISMATCH`
    /// to stderr (forces one eval mid-prompt; diagnostics only).
    static let combinePrefetchCheck: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_PREFETCH_CHECK"] == "1"
    private static let combineCheckLock = NSLock()
    nonisolated(unsafe) private static var combineChecked = Set<Int>()

    /// A/B hooks for the fused combine + post-MLP launch shape (#368: `BT = 32`, `TG = 32`; #362:
    /// `BT = 16`, `TG = 64`). `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_BT` (1...32, default 32) and
    /// `DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_TG` (32, 64, ..., 1024, default 32). Same bits either way.
    static let combineTile: Int = {
        let value = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_BT"]
            .flatMap(Int.init) ?? 16
        return (1 ... 32).contains(value) ? value : 16
    }()
    static let combineThreads: Int = {
        let value = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MOE_COMBINE_TG"]
            .flatMap(Int.init) ?? 64
        return (32 ... 1024).contains(value) && value % 32 == 0 ? value : 64
    }()

    /// Compares both outputs (`out` and the full `next`, packed half included) bit for bit, once
    /// per kernel variant (packed SSM store x previous conv state).
    private static func checkCombinePrefetch(variant: Int, _ fast: [MLXArray], _ base: [MLXArray]) {
        let first: Bool = combineCheckLock.withLock { combineChecked.insert(variant).inserted }
        guard first else { return }
        let same = zip(fast, base).allSatisfy { a, b in
            a.shape == b.shape && a.dtype == b.dtype
                && (a.view(dtype: .uint16) .== b.view(dtype: .uint16)).all().item(Bool.self)
        }
        let shape = fast.map { "\($0.shape)" }.joined(separator: " ")
        FileHandle.standardError.write(
            Data("pfmoe check: \(same ? "identical" : "MISMATCH") variant=\(variant) \(shape)\n".utf8))
    }

    private static func makeCombinePostMLPKernel(packedSSM: Bool, prefetch: Bool = false) -> MLXFast.MLXFastKernel {
        let store = packedSSM ? """
    for (int r = 0; r < HM; ++r) {
            const size_t offset = size_t(b * HM + r) * N + n;
            device T* packed = next + size_t(b * HM + r) * (2 * N) + n;
            *(device vec<T, 4>*)packed = *(const device vec<T, 4>*)(attNext + offset);
            *(device vec<T, 4>*)(packed + N) = win[r];
        }
    """ : """
    for (int r = 0; r < HM; ++r) *(device vec<T, 4>*)(next + size_t(b * HM + r) * N + n) = win[r];
    """
        // Prefetch (host-gated to TOPK <= 16): the tokens a thread combines are u = 0 ... nSort - 1
        // in order (warm-up rows [tok0, t0), then [t0, tEnd)), so token u + 1's projected rows and
        // residual are loaded before token u is summed. The sum (takeTok) is combineTok's TOPK <= 16
        // arithmetic verbatim on the same loaded values, and the conv/residual expressions are
        // unchanged under the same `fp contract(off)`: bit-identical. Prefetches stay inside the
        // filled s_row range (u + 1 < nSort) and the chunk (t + 1 < tEnd).
        let prefetchDecl = prefetch ? """

    // Token u + 1's rows load while token u is summed.
    vec<T, 4> pv[TOPK];
    float pw[TOPK];
    int pu = -1;
    auto fetchTok = [&](int u) {
        const int base = u * TOPK;
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            pv[k] = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            pw[k] = s_wt[base + k];
        }
        pu = u;
    };
    auto takeTok = [&](int u) -> vec<T, 4> {
        if (u != pu) fetchTok(u);
        vec<T, 4> vv[TOPK];
        float ww[TOPK];
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) { vv[k] = pv[k]; ww[k] = pw[k]; }
        if (u + 1 < nSort) fetchTok(u + 1);
        float4 s = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            const float wt = ww[k];
            s = s + float4(float(vv[k][0]) * wt, float(vv[k][1]) * wt, float(vv[k][2]) * wt, float(vv[k][3]) * wt);
        }
        return vec<T, 4>(static_cast<T>(s.x), static_cast<T>(s.y), static_cast<T>(s.z), static_cast<T>(s.w));
    };
    fetchTok(0);
    """ : ""
        let warmTok = prefetch ? "takeTok" : "combineTok"
        let loopHead = prefetch ? """
    float4 resNext = *(const device float4*)(res + size_t(b * L + t0) * N + n);
    for (int t = t0; t < tEnd; ++t) {
        const int gt = b * L + t;
        const float4 resCur = resNext;
        if (t + 1 < tEnd) resNext = *(const device float4*)(res + size_t(gt + 1) * N + n);
        const vec<T, 4> curT = takeTok(t - tok0);
    """ : """
    for (int t = t0; t < tEnd; ++t) {
        const int gt = b * L + t;
        const vec<T, 4> curT = combineTok(t - tok0);
    """
        let resValue = prefetch ? "resCur" : "*(const device float4*)(res + size_t(gt) * N + n)"
        let baseName = packedSSM ? "inkling2_moe_prefill_combine_packed_post_mlp" : "inkling2_moe_prefill_combine_post_mlp"
        return MLXFast.metalKernel(
            name: prefetch ? baseName + "_pf" : baseName,
            inputNames: ["y", "idx", "inv", "wts", "prev", "taps", "res"] + (packedSSM ? ["attNext"] : []),
            outputNames: ["out", "next"],
            source: #"""
#pragma clang fp contract(off)
const int B = res_shape[0], L = res_shape[1], n = int(thread_position_in_grid.x) * 4;
const int tid = int(thread_index_in_threadgroup), nt = int(threads_per_threadgroup.x);
const int chunks = (L + BT - 1) / BT, cy = int(threadgroup_position_in_grid.y);
const int b = cy / chunks, chunk = cy - b * chunks;
if (b >= B) return;
const int t0 = chunk * BT, tEnd = min(L, t0 + BT);
constexpr int HM = KCONV - 1;
const float div = as_type<float>(DIV);
const int tok0 = max(0, t0 - HM), nSort = tEnd - tok0;
threadgroup int s_row[(BT + HM) * TOPK];
threadgroup float s_wt[(BT + HM) * TOPK];
if constexpr (SORTED_ASC) {
    const int baseTok = (b * L + tok0) * TOPK;
    const int nPairs = nSort * TOPK;
    if (((baseTok & 3) == 0) && ((nPairs & 3) == 0)
        && ((reinterpret_cast<ulong>(inv) & 15ul) == 0ul)
        && ((reinterpret_cast<ulong>(wts) & 15ul) == 0ul)) {
        const int nVec4 = nPairs >> 2;
        for (int p = tid; p < nVec4; p += nt) {
            const int off = p << 2;
            *(threadgroup int4*)(s_row + off) = *(const device int4*)(inv + baseTok + off);
            *(threadgroup float4*)(s_wt + off) = *(const device float4*)(wts + baseTok + off);
        }
    } else {
        for (int p = tid; p < nPairs; p += nt) {
            s_row[p] = inv[baseTok + p];
            s_wt[p] = wts[baseTok + p];
        }
    }
} else {
    for (int p = tid; p < nSort * TOPK; p += nt) {
        const int u = p / TOPK, s = p - u * TOPK, gt = b * L + tok0 + u;
        const uint myE = idx[gt * TOPK + s];
        int rank = 0;
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < TOPK; ++q) { const uint eq = idx[gt * TOPK + q]; rank += (eq < myE || (eq == myE && q < s)) ? 1 : 0; }
        s_row[u * TOPK + rank] = inv[gt * TOPK + s];
        s_wt[u * TOPK + rank] = wts[gt * TOPK + s];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (n >= N) return;
float4 tap[KCONV];
if constexpr (KCONV == 4) {
    const vec<TW, 4> c0 = *(const device vec<TW, 4>*)(taps + (n + 0) * 4), c1 = *(const device vec<TW, 4>*)(taps + (n + 1) * 4);
    const vec<TW, 4> c2 = *(const device vec<TW, 4>*)(taps + (n + 2) * 4), c3 = *(const device vec<TW, 4>*)(taps + (n + 3) * 4);
    tap[0] = float4(float(c0[0]), float(c1[0]), float(c2[0]), float(c3[0]));
    tap[1] = float4(float(c0[1]), float(c1[1]), float(c2[1]), float(c3[1]));
    tap[2] = float4(float(c0[2]), float(c1[2]), float(c2[2]), float(c3[2]));
    tap[3] = float4(float(c0[3]), float(c1[3]), float(c2[3]), float(c3[3]));
} else {
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < KCONV; ++j) tap[j] = float4(float(taps[(n+0)*KCONV+j]), float(taps[(n+1)*KCONV+j]), float(taps[(n+2)*KCONV+j]), float(taps[(n+3)*KCONV+j]));
}
auto combineTok = [&](int u) -> vec<T, 4> {
    const int base = u * TOPK;
    float4 s = 0.0f;
    if constexpr (TOPK <= 16) {
        vec<T, 4> vv[TOPK];
        float ww[TOPK];
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            vv[k] = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            ww[k] = s_wt[base + k];
        }
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            const float wt = ww[k];
            s = s + float4(float(vv[k][0]) * wt, float(vv[k][1]) * wt, float(vv[k][2]) * wt, float(vv[k][3]) * wt);
        }
    } else {
        for (int k = 0; k < TOPK; ++k) {
            const vec<T, 4> v = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            const float wt = s_wt[base + k];
            s = s + float4(float(v[0]) * wt, float(v[1]) * wt, float(v[2]) * wt, float(v[3]) * wt);
        }
    }
    return vec<T, 4>(static_cast<T>(s.x), static_cast<T>(s.y), static_cast<T>(s.z), static_cast<T>(s.w));
};\#(prefetchDecl)
vec<T, 4> win[HM];
_Pragma("clang loop unroll(disable)")
for (int h = 0; h < HM; ++h) {
    const int r = t0 + h;
    win[h] = r < HM ? (HAS_PREV ? *(const device vec<T, 4>*)(prev + size_t(b * HM + r) * N + n) : vec<T, 4>(T(0))) : \#(warmTok)(r - HM - tok0);
}
\#(loopHead)
    const float4 cur = float4(float(curT[0]), float(curT[1]), float(curT[2]), float(curT[3]));
    float4 acc = float4(float(win[0][0]), float(win[0][1]), float(win[0][2]), float(win[0][3])) * tap[0];
    _Pragma("clang loop unroll(full)")
    for (int j = 1; j < HM; ++j) acc = acc + float4(float(win[j][0]), float(win[j][1]), float(win[j][2]), float(win[j][3])) * tap[j];
    acc = acc + (cur * tap[HM]);
    const float4 cs = (acc + cur) / div;
    const float4 rd = float4(float(static_cast<T>(cs.x)), float(static_cast<T>(cs.y)), float(static_cast<T>(cs.z)), float(static_cast<T>(cs.w)));
    const float4 ad = \#(resValue) + rd;
    *(device vec<T, 4>*)(out + size_t(gt) * N + n) = vec<T, 4>(static_cast<T>(ad.x), static_cast<T>(ad.y), static_cast<T>(ad.z), static_cast<T>(ad.w));
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < HM - 1; ++j) win[j] = win[j + 1];
    win[HM - 1] = curT;
}
if (tEnd == L) {
    _Pragma("clang loop unroll(full)")
    \#(store)
}
"""#)
    }

    /// Ends with a newline: MLX appends the kernel signature right after it.
    static let header = #"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace moe {
using namespace metal;

// 16x16 fragment layout of matmul2d's cooperative tensors: lane holds rows fm, fm + 8 and
// columns fn .. fn + 3; element i is row (i >> 2) * 8, column i % 4.
inline short2 coord(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) | short((lane >> 1) & 3);
    const short fn = short(((qid & 2) | short(lane & 1)) * 4);
    return short2(fn, fm);
}

// C[16 x 32] += A[16 x 16] * B^T, B stored [n][k] as two 16 x 16 fragments (n 0-15, 16-31).
template <typename AT, bool RELAXED>
inline void mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1, thread const vec<AT, 8>& a,
                thread const vec<AT, 8>& b0, thread const vec<AT, 8>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, RELAXED, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<AT, AT, float>();
    auto tb = op.template get_right_input_cooperative_tensor<AT, AT, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { ta[i] = a[i]; tb[i] = b0[i]; tb[8 + i] = b1[i]; tc[i] = c0[i]; tc[8 + i] = c1[i]; }
    op.run(ta, tb, tc);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}

// E4M3 byte -> float (exact; no NaN codes in the checkpoint).
inline float e4m3(uint b) {
    const uint e = (b >> 3) & 15u;
    const uint m = b & 7u;
    const float v = e != 0u ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (b & 0x80u) != 0u ? -v : v;
}

// Two E4M3 bytes in the low byte of each 16-bit half of t, as FP32 pairs times 2^-8 (exact; no NaN codes).
inline float2 e4m3_pair(uint t) {
    const uint h = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
    return float2(as_type<half2>(h));
}

// Two bf16 values (exact products) packed little end first.
inline uint pack2(float lo, float hi) {
    return (as_type<uint>(hi) & 0xFFFF0000u) | (as_type<uint>(lo) >> 16);
}

// Dequantize 8 NVFP4 nibbles in `w` scaled by pre-multiplied `s14` into 4 packed bf16 pairs (exact).
inline uint4 dequant8_nvfp4(uint w, float s14) {
    const float2 a0 = float2(as_type<half2>(((w & 0x00080008u) << 12) | ((w & 0x00070007u) << 9))) * s14;
    const float2 a1 = float2(as_type<half2>(((w & 0x00800080u) << 8)  | ((w & 0x00700070u) << 5))) * s14;
    const float2 a2 = float2(as_type<half2>(((w & 0x08000800u) << 4)  | ((w & 0x07000700u) << 1))) * s14;
    const float2 a3 = float2(as_type<half2>((w & 0x80008000u)         | ((w & 0x70007000u) >> 3))) * s14;
    return uint4(pack2(a0.x, a1.x), pack2(a2.x, a3.x), pack2(a0.y, a1.y), pack2(a2.y, a3.y));
}

// DEQ_FAST (DARKBLOOM_INKLING2_PREFILL_DEQ_FAST): the same bits with fewer ALU ops, checked
// exhaustively at load (deqCheckKernel). `hi` is an exact product of at most 6 (NVFP4) or 4
// (MXFP8, normal range) significant bits, so its low 16 bits are zero: no mask before the OR.
inline uint pack2x(float lo, float hi) {
    return as_type<uint>(hi) | (as_type<uint>(lo) >> 16);
}

// Nibble s|e1 e0 m at bits 9..12 of each half; + 0x7000 carries the sign bit 12 into bit 15
// (bits 12..14 cleared) or sets bits 12..14 that the mask drops: one op fewer than
// ((w & sign) << a) | ((w & mag) << b), no carry across halves (max 0x8E00).
inline uint4 dequant8_nvfp4_fast(uint w, float s14) {
    const float2 a0 = float2(as_type<half2>((((w << 9) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * s14;
    const float2 a1 = float2(as_type<half2>((((w << 5) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * s14;
    const float2 a2 = float2(as_type<half2>((((w << 1) & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u)) * s14;
    const float2 a3 = float2(as_type<half2>((w & 0x80008000u) | ((w & 0x70007000u) >> 3))) * s14;
    return uint4(pack2x(a0.x, a1.x), pack2x(a2.x, a3.x), pack2x(a0.y, a1.y), pack2x(a2.y, a3.y));
}

template <bool FAST>
inline uint4 dequant8_nvfp4_sel(uint w, float s14) {
    if constexpr (FAST) return dequant8_nvfp4_fast(w, s14);
    else return dequant8_nvfp4(w, s14);
}

// Four E4M3 bytes of `word` times the E8M0 factor `s` (10 <= sb < 247: one multiply, normal
// results) as two packed bf16 pairs; the byte trick mirrors dequant8_nvfp4_fast (bit 14 -> 15).
inline uint2 dequant4_mxfp8_fast(uint word, float s) {
    const float2 a0 = float2(as_type<half2>((((word << 7) & 0x7F807F80u) + 0x40004000u) & 0xBF80BF80u)) * s;
    const float2 a1 = float2(as_type<half2>((((word >> 1) & 0x7F807F80u) + 0x40004000u) & 0xBF80BF80u)) * s;
    return uint2(pack2x(a0.x, a1.x), pack2x(a0.y, a1.y));
}

// One unit of a weight tile: NVFP4 16 values (8 bytes + E4M3 scale), MXFP8 16 values
// (16 bytes + E8M0 scale of their 32-value group), dense 8 values (16 bytes).
template <int FMT> struct wunit_t { uint4 d; uint s; };
template <> struct wunit_t<1> { uint2 d; uint s; };
template <> struct wunit_t<0> { uint4 d; };

template <int FMT>
constexpr int unit_values() { return FMT == 0 ? 8 : 16; }

template <int FMT, int BK>
inline void fetch_at(thread wunit_t<FMT>& u, const device uchar* wp, const device uchar* scp, int kb) {
    if constexpr (FMT == 1) {
        u.d = *(const device uint2*)(wp + size_t(kb * (BK / 2)));
        u.s = scp[kb * (BK / 16)];
    } else if constexpr (FMT == 2) {
        u.d = *(const device uint4*)(wp + size_t(kb * BK));
        u.s = scp[kb * (BK / 32)];
    } else {
        u.d = *(const device uint4*)(wp + size_t(kb * BK * 2));
    }
}

// Device -> registers for W[expert, n0 .. n0 + BN, k0 .. k0 + BK].
template <int FMT, int BN, int BK, int NT, int N, int K, int UPT>
inline void fetch(thread wunit_t<FMT>* u, const device uchar* w, const device uchar* sc, int expert, int n0,
                  int k0, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if (BN * UPR % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        const size_t grow = size_t(expert) * N + size_t(n0 + row);
        if constexpr (FMT == 1) {
            u[j].d = *(const device uint2*)(w + grow * (K / 2) + size_t(k0 / 2 + c * 8));
            u[j].s = sc[grow * (K / 16) + size_t(k0 / 16 + c)];
        } else if constexpr (FMT == 2) {
            u[j].d = *(const device uint4*)(w + grow * K + size_t(k0 + c * 16));
            u[j].s = sc[grow * (K / 32) + size_t((k0 + c * 16) / 32)];
        } else {
            u[j].d = *(const device uint4*)(w + (grow * K + size_t(k0 + c * 8)) * 2);
        }
    }
}

// Registers -> exact bf16 in ws (block scales applied; NVFP4 global scale left for epilogue).
// FAST: bf16 T only (the caller sets DEQ_FAST only for bf16 inputs).
template <typename T, int FMT, bool FAST = false>
inline void store_one(threadgroup uint4* dst0, threadgroup uint4* dst1, thread const wunit_t<FMT>& u) {
    if constexpr (FMT == 1) {
        const uint sb = u.s;
        const float s14 = float(as_type<half>(ushort(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8)))) * 4194304.0f;
        *dst0 = dequant8_nvfp4_sel<FAST>(u.d.x, s14);
        *dst1 = dequant8_nvfp4_sel<FAST>(u.d.y, s14);
    } else if constexpr (FMT == 2) {
        const uint sb = u.s;
        if constexpr (FAST) {
            // 10 <= sb < 247: pre == 1 and every nonzero product is a normal float (>= 2^-126).
            if (sb - 10u < 237u) {
                const float sf = as_type<float>((sb + 8u) << 23);
                const uint2 q0 = dequant4_mxfp8_fast(u.d.x, sf);
                const uint2 q1 = dequant4_mxfp8_fast(u.d.y, sf);
                const uint2 q2 = dequant4_mxfp8_fast(u.d.z, sf);
                const uint2 q3 = dequant4_mxfp8_fast(u.d.w, sf);
                *dst0 = uint4(q0.x, q0.y, q1.x, q1.y);
                *dst1 = uint4(q2.x, q2.y, q3.x, q3.y);
                return;
            }
        }
        const float pre = sb < 247u ? 1.0f : 256.0f;
        const float s = sb < 247u ? as_type<float>((sb + 8u) << 23) : as_type<float>(sb << 23);
        _Pragma("clang loop unroll(full)")
        for (int hi = 0; hi < 2; hi++) {
            uint p[4];
            _Pragma("clang loop unroll(full)")
            for (int q2 = 0; q2 < 2; q2++) {
                const int q4 = hi * 2 + q2;
                const uint word = q4 == 0 ? u.d.x : (q4 == 1 ? u.d.y : (q4 == 2 ? u.d.z : u.d.w));
                const float2 a0 = (e4m3_pair(word) * pre) * s;
                const float2 a1 = (e4m3_pair(word >> 8) * pre) * s;
                p[q2 * 2 + 0] = as_type<uint>(vec<T, 2>(static_cast<T>(a0.x), static_cast<T>(a1.x)));
                p[q2 * 2 + 1] = as_type<uint>(vec<T, 2>(static_cast<T>(a0.y), static_cast<T>(a1.y)));
            }
            *(hi == 0 ? dst0 : dst1) = uint4(p[0], p[1], p[2], p[3]);
        }
    } else {
        *dst0 = u.d;
    }
}

template <typename T, int FMT, int BN, int BK, int LDW, int NT, int UPT, bool FAST = false>
inline void store(threadgroup T* ws, thread const wunit_t<FMT>* u, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if (BN * UPR % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        threadgroup uint4* dst = (threadgroup uint4*)(ws + row * LDW + c * unit_values<FMT>());
        store_one<T, FMT, FAST>(dst, dst + 1, u[j]);
    }
}

// Wide 32-value NVFP4 unit: one coalesced 128-bit uint4 (32 weights) + one 16-bit ushort (2 scales).
struct wunit32_t { uint4 d; ushort s; };

template <typename T, bool SWIZ, bool FAST = false>
inline void store32_off(threadgroup T* ws, int off, thread const wunit32_t& u) {
    const uint sb2 = uint(u.s & 0xFFu) | (uint(u.s >> 8) << 16);
    const uint sh2 = ((sb2 & 0x007F007Fu) << 7) | ((sb2 & 0x00800080u) << 8);
    const float2 s14 = float2(as_type<half2>(sh2)) * 4194304.0f;
    if constexpr (SWIZ) {
        threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
        ws_u4[off]     = dequant8_nvfp4_sel<FAST>(u.d.x, s14.x);
        ws_u4[off ^ 1] = dequant8_nvfp4_sel<FAST>(u.d.y, s14.x);
        ws_u4[off ^ 2] = dequant8_nvfp4_sel<FAST>(u.d.z, s14.y);
        ws_u4[off ^ 3] = dequant8_nvfp4_sel<FAST>(u.d.w, s14.y);
    } else {
        threadgroup uint4* dst = (threadgroup uint4*)(ws + off);
        dst[0] = dequant8_nvfp4_sel<FAST>(u.d.x, s14.x);
        dst[1] = dequant8_nvfp4_sel<FAST>(u.d.y, s14.x);
        dst[2] = dequant8_nvfp4_sel<FAST>(u.d.z, s14.y);
        dst[3] = dequant8_nvfp4_sel<FAST>(u.d.w, s14.y);
    }
}

// store32_off split in two for EARLY_DEQ: the same four words into registers, then the same
// threadgroup slots.
template <bool FAST>
inline void dequant32_regs(thread const wunit32_t& u, thread uint4* o) {
    const uint sb2 = uint(u.s & 0xFFu) | (uint(u.s >> 8) << 16);
    const uint sh2 = ((sb2 & 0x007F007Fu) << 7) | ((sb2 & 0x00800080u) << 8);
    const float2 s14 = float2(as_type<half2>(sh2)) * 4194304.0f;
    o[0] = dequant8_nvfp4_sel<FAST>(u.d.x, s14.x);
    o[1] = dequant8_nvfp4_sel<FAST>(u.d.y, s14.x);
    o[2] = dequant8_nvfp4_sel<FAST>(u.d.z, s14.y);
    o[3] = dequant8_nvfp4_sel<FAST>(u.d.w, s14.y);
}

template <typename T, bool SWIZ>
inline void store32_regs(threadgroup T* ws, int off, thread const uint4* o) {
    if constexpr (SWIZ) {
        threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
        ws_u4[off]     = o[0];
        ws_u4[off ^ 1] = o[1];
        ws_u4[off ^ 2] = o[2];
        ws_u4[off ^ 3] = o[3];
    } else {
        threadgroup uint4* dst = (threadgroup uint4*)(ws + off);
        dst[0] = o[0];
        dst[1] = o[1];
        dst[2] = o[2];
        dst[3] = o[3];
    }
}

template <int BN, int BK, int NT, int N, int K, int WPT>
inline void fetch32_at(
    thread wunit32_t* u, const device uchar* w, const device uchar* sc,
    int expert, int n0, int kb, uint tid) {
    constexpr int WPR = BK / 32;
    const int k0 = kb * BK;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < WPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * WPR) % NT != 0 && q >= BN * WPR) break;
        const int row = q / WPR;
        const int c = q % WPR;
        const size_t grow = size_t(expert) * N + size_t(n0 + row);
        u[j].d = *(const device uint4*)(w + grow * size_t(K / 2) + size_t(k0 / 2 + c * 16));
        u[j].s = *(const device ushort*)(sc + grow * size_t(K / 16) + size_t(k0 / 16 + c * 2));
    }
}

template <typename T, int BN, int BK, int LDW, int NT, int WPT, bool SWIZ, bool FAST = false>
inline void store32(threadgroup T* ws, thread const wunit32_t* u, uint tid) {
    constexpr int WPR = BK / 32;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < WPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * WPR) % NT != 0 && q >= BN * WPR) break;
        const int row = q / WPR;
        const int c = q % WPR;
        if constexpr (SWIZ) {
            const int sw = ((row & 3) << 1) | ((row >> 2) & 1);
            store32_off<T, true, FAST>(ws, row * (BK / 8) + ((c * 4) ^ sw), u[j]);
        } else {
            store32_off<T, false, FAST>(ws, row * LDW + c * 32, u[j]);
        }
    }
}

template <int BN, int BK, int NT, int N, int K, int WPT>
inline void fetch32_tg_at(
    thread wunit32_t* u, const device uchar* w, const threadgroup ushort* tgSc16,
    int expert, int n0, int kb, uint tid) {
    constexpr int WPR = BK / 32;
    const int k0 = kb * BK;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < WPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * WPR) % NT != 0 && q >= BN * WPR) break;
        const int row = q / WPR;
        const int c = q % WPR;
        const size_t grow = size_t(expert) * N + size_t(n0 + row);
        u[j].d = *(const device uint4*)(w + grow * size_t(K / 2) + size_t(k0 / 2 + c * 16));
        u[j].s = tgSc16[row * (K / 32) + kb * WPR + c];
    }
}

template <int FMT, int BK>
inline void fetch_at_mx_tg(
    thread wunit_t<FMT>& u, const device uchar* wp, const threadgroup uchar* tgSc8Ptr, int kb) {
    if constexpr (FMT == 2) {
        u.d = *(const device uint4*)(wp + size_t(kb * BK));
        u.s = uint(tgSc8Ptr[kb * (BK / 32)]);
    }
}

template <int FMT, int BN, int BK, int NT, int N, int K, int UPT>
inline void fetch_mx_tg(
    thread wunit_t<FMT>* u, const device uchar* w, const threadgroup uchar* tgSc8,
    int expert, int n0, int k0, uint tid) {
    if constexpr (FMT == 2) {
        constexpr int UPR = BK / 16;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < UPT; j++) {
            const int q = int(tid) + j * NT;
            if ((BN * UPR) % NT != 0 && q >= BN * UPR) break;
            const int row = q / UPR;
            const int c = q % UPR;
            const size_t grow = size_t(expert) * N + size_t(n0 + row);
            u[j].d = *(const device uint4*)(w + grow * K + size_t(k0 + c * 16));
            u[j].s = uint(tgSc8[row * (K / 32) + ((k0 + c * 16) >> 5)]);
        }
    }
}

// Pre-decode GPU-verified packed expert scales (NVFP4 sc4/sc5 modes 1..3, MXFP8 sc3 modes 4..5)
// for all BN rows of this tile into threadgroup SRAM, with exact raw fallback for overflow rows.
template <int SC_MODE, bool SC_ALL_FIT, int BN, int NSG, int N, int K>
inline void predecode_scales(
    threadgroup ushort* tgSc16, threadgroup uchar* tgSc8,
    const device uchar* psc, const device uchar* sc,
    int expert, int n0, uint sg, uint lane) {
    constexpr uint TILES_PER_E = uint(N >> 2);
    const uint tileBase = uint(expert) * TILES_PER_E + uint(n0 >> 2);
    const uint rInTile = lane >> 3;
    const uint sub = lane & 7u;
    constexpr uint NTILES = uint(BN >> 2);
    if constexpr (SC_MODE == 1) {
        const device uint* p32 = (const device uint*)psc;
        for (uint t = sg; t < NTILES; t += uint(NSG)) {
            const device uint* src = p32 + size_t(tileBase + t) * 96u + lane;
            const uint w0 = src[0u], w1 = src[32u], w2 = src[64u];
            const uint bc = (w0 >> 30) | ((w1 >> 28) & 0xCu) | ((w2 >> 26) & 0x30u);
            const uint lrow = (t << 2) + rInTile;
            threadgroup ushort* dst = tgSc16 + lrow * 72u;
            if (!SC_ALL_FIT && bc == 63u) {
                const device ushort* srow = ((const device ushort*)sc) + (size_t(expert) * N + size_t(n0) + lrow) * 72u;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 9u; it++) dst[sub + it * 8u] = srow[sub + it * 8u];
            } else {
                const uint base = bc + 64u;
                _Pragma("clang loop unroll(full)")
                for (uint g = 0u; g < 3u; g++) {
                    const uint w = (g == 0u) ? w0 : ((g == 1u) ? w1 : w2);
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0u; j < 3u; j++) {
                        const uint pair = w >> (j * 10u);
                        dst[sub + (g * 3u + j) * 8u] = ushort((base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8));
                    }
                }
            }
        }
    } else if constexpr (SC_MODE == 2) {
        const device uint* p32 = (const device uint*)psc;
        for (uint t = sg; t < NTILES; t += uint(NSG)) {
            const device uint* src = p32 + size_t(tileBase + t) * 80u;
            const uint w0 = src[lane];
            const uint w1 = src[32u + lane];
            const uint h16 = (src[64u + (lane >> 1)] >> ((lane & 1u) << 4)) & 0xFFFFu;
            const uint bc = (h16 >> 8) & 0x3Fu;
            const uint lrow = (t << 2) + rInTile;
            threadgroup ushort* dst = tgSc16 + lrow * 72u;
            if (!SC_ALL_FIT && bc == 63u) {
                const device ushort* srow = ((const device ushort*)sc) + (size_t(expert) * N + size_t(n0) + lrow) * 72u;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 9u; it++) dst[sub + it * 8u] = srow[sub + it * 8u];
            } else {
                const uint base = bc + 64u;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 4u; it++) {
                    const uint p0 = w0 >> (it * 8u);
                    const uint p1 = w1 >> (it * 8u);
                    dst[sub + it * 8u] = ushort((base + (p0 & 15u)) | ((base + ((p0 >> 4) & 15u)) << 8));
                    dst[sub + (it + 4u) * 8u] = ushort((base + (p1 & 15u)) | ((base + ((p1 >> 4) & 15u)) << 8));
                }
                dst[sub + 64u] = ushort((base + (h16 & 15u)) | ((base + ((h16 >> 4) & 15u)) << 8));
            }
        }
    } else if constexpr (SC_MODE == 3) {
        const device uint* p32 = (const device uint*)psc;
        for (uint t = sg; t < NTILES; t += uint(NSG)) {
            const device uint* src = p32 + size_t(tileBase + t) * 48u;
            const uint w0 = src[lane];
            const uint w1 = src[32u + (rInTile << 2) + (sub & 3u)];
            const uint my = (w0 >> 30) | ((w1 >> 28) & 0xCu);
            const uint other = simd_shuffle_xor(my, 1u);
            const uint bc = (sub & 1u)
                ? ((other & 0xFu) | ((my & 3u) << 4))
                : ((my & 0xFu) | ((other & 3u) << 4));
            const uint lrow = (t << 2) + rInTile;
            threadgroup ushort* dst = tgSc16 + lrow * 36u;
            if (!SC_ALL_FIT && bc == 63u) {
                const device ushort* srow = ((const device ushort*)sc) + (size_t(expert) * N + size_t(n0) + lrow) * 36u;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 5u; it++) {
                    const uint s = sub + it * 8u;
                    if (s < 36u) dst[s] = srow[s];
                }
            } else {
                const uint base = bc + 64u;
                const uint sw1 = (sub < 4u) ? w1 : (w1 >> 20);
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 3u; it++) {
                    const uint pair = w0 >> (it * 10u);
                    dst[sub + it * 8u] = ushort((base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8));
                }
                const uint p3 = sw1;
                dst[sub + 24u] = ushort((base + (p3 & 31u)) | ((base + ((p3 >> 5) & 31u)) << 8));
                if (sub < 4u) {
                    const uint p4 = sw1 >> 10;
                    dst[sub + 32u] = ushort((base + (p4 & 31u)) | ((base + ((p4 >> 5) & 31u)) << 8));
                }
            }
        }
    } else if constexpr (SC_MODE == 4) {
        const device uint* p32 = (const device uint*)psc;
        for (uint t = sg; t < NTILES; t += uint(NSG)) {
            const uint w = p32[size_t(tileBase + t) * 32u + lane];
            const uint nib = (w >> 27) & 0xFu;
            const uint other = simd_shuffle_xor(nib, 1u);
            const uint base = (sub & 1u) ? (other | (nib << 4)) : (nib | (other << 4));
            const uint lrow = (t << 2) + rInTile;
            threadgroup uchar* dst = tgSc8 + lrow * 72u;
            if (!SC_ALL_FIT && base == 255u) {
                const device uchar* srow = sc + (size_t(expert) * N + size_t(n0) + lrow) * 72u;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 9u; it++) dst[sub + it * 8u] = srow[sub + it * 8u];
            } else {
                uint sw = w;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 9u; it++, sw >>= 3) dst[sub + it * 8u] = uchar(base + (sw & 7u));
            }
        }
    } else if constexpr (SC_MODE == 5) {
        const device ushort* p16 = (const device ushort*)psc;
        for (uint t = sg; t < NTILES; t += uint(NSG)) {
            const uint w = uint(p16[size_t(tileBase + t) * 32u + lane]);
            const uint nib = w >> 12;
            const uint base = simd_shuffle(nib, ushort((rInTile << 3) | 4u))
                | (simd_shuffle(nib, ushort((rInTile << 3) | 5u)) << 4);
            const uint lrow = (t << 2) + rInTile;
            threadgroup uchar* dst = tgSc8 + lrow * 36u;
            if (!SC_ALL_FIT && base == 255u) {
                const device uchar* srow = sc + (size_t(expert) * N + size_t(n0) + lrow) * 36u;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 5u; it++) {
                    const uint s = sub + it * 8u;
                    if (s < 36u) dst[s] = srow[s];
                }
            } else {
                uint sw = w;
                _Pragma("clang loop unroll(full)")
                for (uint it = 0u; it < 5u; it++, sw >>= 3) {
                    const uint s = sub + it * 8u;
                    if (s < 36u) dst[s] = uchar(base + (sw & 7u));
                }
            }
        }
    }
}

template <typename T, int FMT, int BN, int BK, int NT, int UPT, bool FAST = false>
inline void store_swiz(threadgroup T* ws, thread const wunit_t<FMT>* u, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if ((BN * UPR) % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        const int sw = ((row & 3) << 1) | ((row >> 2) & 1);
        const int rBase = row * (BK / 8);
        if constexpr (FMT == 0) {
            store_one<T, 0>(ws_u4 + rBase + (c ^ sw), ws_u4 + rBase + (c ^ sw), u[j]);
        } else {
            const int c0 = c * 2;
            store_one<T, FMT, FAST>(ws_u4 + rBase + (c0 ^ sw), ws_u4 + rBase + ((c0 ^ sw) ^ 1), u[j]);
        }
    }
}
}  // namespace moe

"""#
}
