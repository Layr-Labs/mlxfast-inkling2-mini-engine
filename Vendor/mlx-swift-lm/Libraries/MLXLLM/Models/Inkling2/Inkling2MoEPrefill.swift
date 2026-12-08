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

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_DIRECT=0` keeps the TG-staged `gemmKernel` (`c1k64P8Tile`).
    static let directEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_PREFILL_DIRECT")

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_LPT=0/1` overrides BM-aware 4-bucket LPT tile ordering
    /// (unset: enabled for `gemmDirectKernel`, disabled for `gemmKernel` to preserve `e09c21d` A/B).
    static let lptOverride: Bool? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_LPT"]?.lowercased()
        else { return nil }
        return !["0", "false", "off", "no"].contains(raw)
    }()

    /// `DARKBLOOM_INKLING2_COMBINE_BT32=0` keeps `BT = 16` in fused post-MLP combine.
    static let combineBT32Enabled: Bool = envFlag("DARKBLOOM_INKLING2_COMBINE_BT32")

    /// `DARKBLOOM_INKLING2_MOE_POSTMLP_FUSE=0` keeps separate combine + post-MLP conv.
    static let postMLPFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_POSTMLP_FUSE")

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

    static func parseDirectCfg(_ name: String) -> Tile? {
        let raw = ProcessInfo.processInfo.environment[name]
        let v = raw?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count == 4 else { return nil }
        let (bm, bn, wm, wn) = (v[0], v[1], v[2], v[3])
        guard bm > 0, bn > 0, wm > 0, wn > 0, bn == 32 * wn, bm % (16 * wm) == 0,
            32 * wm * wn <= 1024
        else { return nil }
        return Tile(rows: bm, columns: bn, depth: 64, rowGroups: wm, columnGroups: wn, padding: 0)
    }

    /// Optional overrides for register-direct NAX MoE prefill (`BM,BN,WM,WN`, `BN == 32*WN`).
    static let envDirectCfg: Tile? = parseDirectCfg("DARKBLOOM_INKLING2_MOE_PREFILL_DIRECT_CFG")
    static let envDirectDownCfg: Tile? = parseDirectCfg("DARKBLOOM_INKLING2_MOE_PREFILL_DIRECT_DOWN_CFG")

    /// Register-direct NAX tiles (`0 B` spill on `applegpu_g17s`, `0–256 B` TG, 0 loop barriers):
    /// `64x128` (`2x4` SGs, 88 GPRs NVFP4 / 68–70 GPRs MXFP8) for `avgPairs > 16`,
    /// `32x128` (`1x4` SGs, 88 GPRs NVFP4 / 68 GPRs MXFP8) for `avgPairs <= 16`.
    static let directLargeTile = Tile(rows: 64, columns: 128, depth: 64, rowGroups: 2, columnGroups: 4, padding: 0)
    static let directSmallTile = Tile(rows: 32, columns: 128, depth: 64, rowGroups: 1, columnGroups: 4, padding: 0)

    static func directTiles(
        rows: Int, topK: Int, gateUp: Bank, down: Bank
    ) -> (up: Tile, down: Tile)? {
        guard directEnabled, tileOverride == nil, envTile == nil, envDownTile == nil,
            gateUp.format == .nvfp4 || gateUp.format == .mxfp8,
            gateUp.format == down.format
        else { return nil }
        let bk = gateUp.format == .nvfp4 ? 64 : 32
        let avgPairs = (rows * topK) / max(1, gateUp.experts)
        var up = envDirectCfg ?? (avgPairs > 16 ? directLargeTile : directSmallTile)
        up.depth = bk
        var dn = envDirectDownCfg ?? up
        dn.depth = bk
        guard dn.rows == up.rows,
            up.columns == 32 * up.columnGroups, dn.columns == 32 * dn.columnGroups,
            up.rows % (16 * up.rowGroups) == 0, dn.rows % (16 * dn.rowGroups) == 0,
            gateUp.outputs % up.columns == 0, gateUp.inputs % bk == 0,
            down.outputs % dn.columns == 0, down.inputs % bk == 0
        else { return nil }
        return (up, dn)
    }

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
    /// `DARKBLOOM_INKLING2_MOE_USE_C1K64P8=0` reverts from `c1k64P8Tile` to `adaptiveTile` (default `1`).
    static let useC1k64P8: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_USE_C1K64P8"] != "0"

    /// Selects the tile for a prefill call: honors `tileOverride` and
    /// `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`, else picks `c1k64P8Tile` (if requested) or `adaptiveTile`.
    static func tileFor(rows: Int, topK: Int, experts: Int) -> Tile {
        if let explicit = tileOverride ?? envTile { return explicit }
        return useC1k64P8 ? c1k64P8Tile : adaptiveTile
    }

    /// One expert bank as the kernels read it.
    struct Bank {
        let format: Inkling2ExpertFormat
        let weight: MLXArray
        let scales: MLXArray?
        let globalScale: MLXArray?
        let experts: Int
        let outputs: Int
        let inputs: Int

        init?(_ bank: Inkling2ExpertBank) {
            if let q = bank as? Inkling2QuantizedExpertBank {
                format = q.format
                weight = q.weight
                scales = q.scales
                globalScale = q.globalScale
            } else if let d = bank as? Inkling2DenseExpertBank {
                format = .dense
                weight = d.weight
                scales = nil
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
            && hidden % tile.columns == 0 && hidden % tile.depth == 0
            && intermediate % tile.depth == 0 && hidden % 8 == 0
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
        let kConv = conv.kernel
        let topK = moe.router.topK
        let bt = (combineBT32Enabled && l >= 32 && (32 + kConv - 1) * topK * 8 <= 16_384) ? 32 : 16
        let tg = bt >= 32 ? 32 : 64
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
        let key = Key(
            kind: 4, format: (kConv << 5) | (twCode << 2) | (presorted ? 2 : 0) | (hasPrev ? 1 : 0),
            n: hidden, k: b, experts: l, topK: topK, rows: b * l,
            tile: Tile(rows: bt, columns: tg, depth: 64, rowGroups: 4, columnGroups: 2, padding: 0))
        let launch = launches.launch(key) {
            combinePostMLPKernel.prepare(
                template: [
                    ("T", x.dtype), ("TW", conv.weight.dtype), ("N", hidden), ("TOPK", topK),
                    ("KCONV", kConv), ("BT", bt), ("HAS_PREV", hasPrev), ("SORTED_ASC", presorted),
                    ("DIV", Inkling2StageFusion.bits(sqrt(Float(kConv + 1)))),
                ],
                grid: ((hidden / 4 + tg - 1) / tg * tg, chunks * b, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[b, l, hidden], [b, kConv - 1, hidden]], outputDTypes: [dtype, x.dtype])
        }
        let out = launch([
            projected, flatIndices, invOrder, w, prev, conv.weight,
            residual.reshaped(b, l, hidden),
        ])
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
        let direct = directTiles(rows: rows, topK: topK, gateUp: gateUp, down: down)
        let isDirect = direct != nil
        let useLPT = lptOverride ?? isDirect
        let planBM = direct?.up.rows ?? tile.rows
        let maximumTiles = pairs / planBM + min(experts, pairs)
        let downTile: Tile = {
            if let direct { return direct.down }
            if let dt = envDownTile, tileOverride == nil, dt.rows == tile.rows,
                covers(rows: rows, hidden: x.dim(1), dtype: x.dtype, topK: topK, gateUp: gateUp, down: down, tile: dt)
            {
                return dt
            }
            return tile
        }()
        let upTile = direct?.up ?? tile

        let plan = launches.launch(
            Key(
                kind: 0, format: useLPT ? 1 : 0, n: 0, k: 0, experts: experts, topK: topK, rows: rows,
                tile: Tile(rows: planBM, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)
            )
        ) {
            planKernel.prepare(
                template: [("E", experts), ("BM", planBM), ("MAXT", maximumTiles), ("LPT", useLPT)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maximumTiles * 4], [pairs], [pairs]],
                outputDTypes: [.int32, .int32, .int32])
        }([flatIndices])
        Inkling2Diagnostics.section?("moe-sort", plan)

        func product(_ input: MLXArray, _ bank: Bank, up: Bool, useTile: Tile, useDirect: Bool) -> MLXArray {
            let (n, k) = (bank.outputs, bank.inputs)
            let table = up && input.dtype == .bfloat16 && useActivationFactors && pairs >= 1024
                && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
            let baseKind = table ? 5 : (up ? 1 : 2)
            let key = Key(
                kind: useDirect ? (baseKind + 10) : baseKind, format: bank.formatCode, n: n, k: k,
                experts: experts, topK: topK, rows: rows, tile: useTile)
            let launch = launches.launch(key) {
                if useDirect {
                    return gemmDirectKernel.prepare(
                        template: [
                            ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                            ("E", experts), ("TOPK", topK), ("BM", useTile.rows), ("BN", useTile.columns),
                            ("BK", useTile.depth), ("WM", useTile.rowGroups), ("WN", useTile.columnGroups),
                            ("RELAX", true), ("UP", up), ("TABLE", table),
                        ],
                        grid: (n / useTile.columns * useTile.threads, maximumTiles, 1),
                        threadGroup: (useTile.threads, 1, 1),
                        outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
                }
                return gemmKernel.prepare(
                    template: [
                        ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                        ("E", experts), ("TOPK", topK), ("BM", useTile.rows), ("BN", useTile.columns),
                        ("BK", useTile.depth), ("WM", useTile.rowGroups), ("WN", useTile.columnGroups),
                        ("PAD", useTile.padding), ("SB", useTile.singleBuffered), ("RELAX", true),
                        ("UP", up), ("TABLE", table),
                    ],
                    grid: (n / useTile.columns * useTile.threads, maximumTiles, 1),
                    threadGroup: (useTile.threads, 1, 1),
                    outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
            }
            return launch([
                input, plan[0], plan[1], bank.weight, bank.scales ?? constants.bytes,
                bank.globalScale ?? constants.ones,
                table ? constants.activationFactors(gateCap, upCap) : constants.caps(gateCap, upCap),
            ])[0]
        }

        let activated = product(x, gateUp, up: true, useTile: upTile, useDirect: isDirect)
        Inkling2Diagnostics.section?("moe-gate-up+act", [activated])
        let projected = product(activated, down, up: false, useTile: downTile, useDirect: isDirect)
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
    if constexpr (LPT) {
        constexpr int T0 = BM > 64 ? 64 : (BM == 64 ? 48 : 24);
        constexpr int T1 = BM > 64 ? 32 : (BM == 64 ? 32 : 16);
        constexpr int T2 = BM > 64 ? 16 : (BM == 64 ? 16 : 8);
        int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int j = 0; j < EPL; j++) {
            const int x = lane * EPL + j;
            const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
            tot[j] = c;
            pairs += c;
            for (int q = 0; q * BM < c; q++) {
                const int cnt = min(BM, c - q * BM);
                if (cnt > T0) b0++;
                else if (cnt > T1) b1++;
                else if (cnt > T2) b2++;
                else b3++;
            }
        }
        int at = simd_prefix_exclusive_sum(pairs);
        const int p0 = simd_prefix_exclusive_sum(b0);
        const int p1 = simd_prefix_exclusive_sum(b1);
        const int p2 = simd_prefix_exclusive_sum(b2);
        const int p3 = simd_prefix_exclusive_sum(b3);
        const int t0 = simd_broadcast(p0 + b0, 31);
        const int t1 = simd_broadcast(p1 + b1, 31);
        const int t2 = simd_broadcast(p2 + b2, 31);
        const int t3 = simd_broadcast(p3 + b3, 31);
        int i0 = p0;
        int i1 = t0 + p1;
        int i2 = t0 + t1 + p2;
        int i3 = t0 + t1 + t2 + p3;
        for (int j = 0; j < EPL; j++) {
            const int x = lane * EPL + j;
            if (x < E) {
                atomic_store_explicit(&counts[x], at, memory_order_relaxed);
                for (int q = 0; q * BM < tot[j]; q++) {
                    const int cnt = min(BM, tot[j] - q * BM);
                    int dst;
                    if (cnt > T0) dst = i0++;
                    else if (cnt > T1) dst = i1++;
                    else if (cnt > T2) dst = i2++;
                    else dst = i3++;
                    *reinterpret_cast<device int4*>(tiles + dst * 4) =
                        int4(x, at + q * BM, cnt, 0);
                }
                at += tot[j];
            }
        }
        if (lane == 31) ntiles = t0 + t1 + t2 + t3;
    } else {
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
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps"], outputNames: ["out"],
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
constexpr bool EXACT1 = (UPT == 1 && BN * UPR == NT);
constexpr bool SWIZ = (PAD == 0 && BK == 64 && EXACT1);
threadgroup T ws[(SB ? 1 : 2) * BN * LDW];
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
const int sm = int(sg) / WN;
const int sn = int(sg) % WN;
constexpr int ROW_STRIDE = WM * 16;
const int r0 = sm * 16;
const int vf = count <= r0 ? 0 : min(TM, (count - r0 + ROW_STRIDE - 1) / ROW_STRIDE);
const short2 fc = moe::coord(lane);
// Rows past `count` read the tile's first row; their results are never stored.
// Empty row simdgroups (vf == 0) skip aoff/acc setup and all NAX MMAs while still
// participating in cooperative weight dequantization & barriers.
const device T* xbase = x + fc.x;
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
                aoff[f * 2 + i] = uint(src) * uint(K);
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) acc[f][t] = 0.0f;
        }
    }
}
const device uchar* wb = (const device uchar*)w;
moe::wunit_t<FMT> u[UPT];
const int wrow = EXACT1 ? (int(tid) / UPR) : 0;
const int wc = EXACT1 ? (int(tid) % UPR) : 0;
const size_t grow1 = size_t(expert) * N + size_t(n0 + wrow);
const device uchar* wp_base = FMT == 1 ? (wb + grow1 * (K / 2) + size_t(wc * 8))
    : (FMT == 2 ? (wb + grow1 * K + size_t(wc * 16)) : (wb + (grow1 * K + size_t(wc * 8)) * 2));
const device uchar* scp_base = FMT == 1 ? (sc + grow1 * (K / 16) + size_t(wc))
    : (FMT == 2 ? (sc + grow1 * (K / 32) + size_t((wc * 16) / 32)) : sc);
const int ws_off = SWIZ
    ? ((wrow << 3) | ((wc * 2) ^ (((wrow & 3) << 1) | ((wrow >> 2) & 1))))
    : (wrow * LDW + wc * moe::unit_values<FMT>());
if constexpr (SWIZ) {
    moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    threadgroup uint4* ws_u4 = (threadgroup uint4*)ws;
    moe::store_one<T, FMT>(ws_u4 + ws_off, ws_u4 + (ws_off ^ 1), u[0]);
} else if constexpr (EXACT1) {
    moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    threadgroup uint4* dst = (threadgroup uint4*)(ws + ws_off);
    moe::store_one<T, FMT>(dst, dst + 1, u[0]);
} else {
    moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int wp_sg = SWIZ
    ? (((sn * SN + int(fc.y)) << 6) | (int(fc.x) ^ (((int(fc.y) & 3) << 4) | (((int(fc.y) >> 2) & 1) << 3))))
    : ((sn * SN + fc.y) * LDW + fc.x);
for (int kb = 0; kb < KB; kb++) {
    const threadgroup T* cur = SB ? ws : (ws + (kb & 1) * (BN * LDW));
    threadgroup T* nxt = SB ? ws : (ws + ((kb + 1) & 1) * (BN * LDW));
    const bool more = kb + 1 < KB;
    if (more) {
        if constexpr (EXACT1) moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, kb + 1);
        else moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, (kb + 1) * BK, tid);
    }
    const uint k0 = uint(kb * BK);
    if (vf == 1 && (BK % 32 == 0)) {
        _Pragma("clang loop unroll(disable)")
        for (int kk = 0; kk < BK; kk += 32) {
            vec<T, 8> a[2];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; h++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(xbase + aoff[i] + k0 + uint(kk + h * 16));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[h][i * 4 + j] = v[j];
                }
            }
            if constexpr (TN == 2) {
                vec<T, 8> b[2][2];
                const threadgroup T* w0 = SWIZ ? (cur + (wp_sg ^ kk)) : (cur + wp_sg + kk);
                const threadgroup T* w1 = SWIZ ? (cur + (wp_sg ^ (kk + 16))) : (w0 + 16);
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
                    const threadgroup T* wbase = SWIZ ? (cur + (wp_sg ^ (kk + h * 16))) : (cur + wp_sg + kk + h * 16);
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
                    const vec<T, 4> v = *(const device vec<T, 4>*)(xbase + aoff[f * 2 + i] + k0 + uint(kk));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[f][i * 4 + j] = v[j];
                }
            }
            const threadgroup T* wbase = SWIZ ? (cur + (wp_sg ^ kk)) : (cur + wp_sg + kk);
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
        if constexpr (TM > 2 || (BK % 32 != 0)) {
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < BK; kk += 16) {
                vec<T, 8> a[TM];
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f < vf) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> v = *(const device vec<T, 4>*)(xbase + aoff[f * 2 + i] + k0 + uint(kk));
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) a[f][i * 4 + j] = v[j];
                        }
                    }
                }
                const threadgroup T* wbase = SWIZ ? (cur + (wp_sg ^ kk)) : (cur + wp_sg + kk);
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
    if (more) {
        if constexpr (SB) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (SWIZ) {
            threadgroup uint4* nxt_u4 = (threadgroup uint4*)nxt;
            moe::store_one<T, FMT>(nxt_u4 + ws_off, nxt_u4 + (ws_off ^ 1), u[0]);
        } else if constexpr (EXACT1) {
            threadgroup uint4* dst = (threadgroup uint4*)(nxt + ws_off);
            moe::store_one<T, FMT>(dst, dst + 1, u[0]);
        } else {
            moe::store<T, FMT, BN, BK, LDW, NT, UPT>(nxt, u, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if (vf == 0) return;
const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
const float gc = UP && !TABLE ? caps[0] : 1.0f;
const float uc = UP && !TABLE ? caps[1] : 1.0f;
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; f++) {
    if (f >= vf) continue;
    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < 2; i++) {
        const int r = r0 + f * ROW_STRIDE + fc.y + i * 8;
        if (r >= count) continue;
        if constexpr (UP) {
            device T* orow = out + size_t(start + r) * (N / 2);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) {
                const int n = n0 + sn * SN + t * 16 + fc.x;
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
                const int n = n0 + sn * SN + t * 16 + fc.x;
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

    /// Register-direct NAX grouped expert GEMM for NVFP4 (`BK=64`) and MXFP8 (`BK=32`):
    /// dequantizes weights directly into NAX cooperative-tensor registers with zero weight
    /// threadgroup memory, zero K-loop barriers, 0 B stack spill on `applegpu_g17s`
    /// (`88` GPRs NVFP4 / `68–70` GPRs MXFP8), and 0-ULP identical arithmetic to `gemmKernel`.
    static let gemmDirectKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm_direct",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps"], outputNames: ["out"],
        source: #"""
constexpr int NSG = WM * WN;
constexpr int NT = NSG * 32;
constexpr int SM = BM / WM;
constexpr int SN = BN / WN;
constexpr int TM = SM / 16;
constexpr int KB = K / BK;
constexpr int ROW_STRIDE = 16;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int item = int(threadgroup_position_in_grid.y);
const int4 tmeta = *reinterpret_cast<const device int4*>(tiles + item * 4);
const int expert = tmeta.x;
const int count = tmeta.z;
if (expert < 0 || count <= 0) return;
const int start = tmeta.y;
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int sm = int(sg) / WN;
const int sn = int(sg) % WN;
const int r0 = sm * SM;
const int vf = count <= r0 ? 0 : min(TM, (count - r0 + 15) / 16);

threadgroup uint aoff_tg[UP ? BM : 1];
if constexpr (UP) {
    for (int i = int(tid); i < BM; i += NT) {
        const int rr = i < count ? i : 0;
        aoff_tg[i] = uint(order[start + rr] / TOPK) * uint(K);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (vf == 0) return;

const short2 fc = moe::coord(lane);
const device T* xbase = x + fc.x;
vec<float, 8> acc0[TM];
vec<float, 8> acc1[TM];
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; f++) { acc0[f] = 0.0f; acc1[f] = 0.0f; }

const device uchar* wb = (const device uchar*)w;
const int nrow = n0 + sn * SN + int(fc.y);
const size_t grow0 = size_t(expert) * size_t(N) + size_t(nrow);

if constexpr (FMT == 1) {
    // NVFP4 (BK == 64): 4 coalesced uint2 weight loads + 4 aligned uint scale loads per lane,
    // 3 simd_shuffle_xor ops per row per 64 K-elements (0.75 shuffles/row/MMA), 0-ULP exact.
    const uint qcol = (lane & 1u) | ((lane >> 2) & 2u);
    const bool hi_half = (lane & 8u) != 0u;
    const bool odd = (lane & 1u) != 0u;
    const uint nibShift = odd ? 16u : 0u;
    constexpr size_t W_RSTR = size_t(K / 2);
    constexpr size_t S_RSTR = size_t(K / 16);
    const device uchar* wp0 = wb + grow0 * W_RSTR + size_t(qcol * 8u);
    const device uchar* sp0 = sc + grow0 * S_RSTR;

    _Pragma("clang loop unroll(disable)")
    for (int kb = 0; kb < KB; kb++) {
        const size_t woff = size_t(kb) * 32u;
        const size_t soff = size_t(kb) * 4u;
        uint p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3;
        moe::nvfp4_xor8(*(const device uint2*)(wp0 + 0 * 8 * W_RSTR + woff), hi_half, p0_0, p1_0);
        moe::nvfp4_xor8(*(const device uint2*)(wp0 + 1 * 8 * W_RSTR + woff), hi_half, p0_1, p1_1);
        moe::nvfp4_xor8(*(const device uint2*)(wp0 + 2 * 8 * W_RSTR + woff), hi_half, p0_2, p1_2);
        moe::nvfp4_xor8(*(const device uint2*)(wp0 + 3 * 8 * W_RSTR + woff), hi_half, p0_3, p1_3);
        const uint sc0 = *(const device uint*)(sp0 + 0 * 8 * S_RSTR + soff);
        const uint sc1 = *(const device uint*)(sp0 + 1 * 8 * S_RSTR + soff);
        const uint sc2 = *(const device uint*)(sp0 + 2 * 8 * S_RSTR + soff);
        const uint sc3 = *(const device uint*)(sp0 + 3 * 8 * S_RSTR + soff);

        _Pragma("clang loop unroll(disable)")
        for (int half_idx = 0; half_idx < 2; half_idx++) {
            const uint q0 = (half_idx == 0) ? p0_0 : p1_0;
            const uint q1 = (half_idx == 0) ? p0_1 : p1_1;
            const uint q2 = (half_idx == 0) ? p0_2 : p1_2;
            const uint q3 = (half_idx == 0) ? p0_3 : p1_3;
            const uint peer0 = simd_shuffle_xor(q0, ushort(1));
            const uint peer1 = simd_shuffle_xor(q1, ushort(1));
            const uint peer2 = simd_shuffle_xor(q2, ushort(1));
            const uint peer3 = simd_shuffle_xor(q3, ushort(1));
            _Pragma("clang loop unroll(disable)")
            for (int h = 0; h < 2; h++) {
                const uint k = uint(kb * 64 + (half_idx * 2 + h) * 16);
                const uint w0 = (h == 0) ? (odd ? peer0 : q0) : (odd ? q0 : peer0);
                const uint w1 = (h == 0) ? (odd ? peer1 : q1) : (odd ? q1 : peer1);
                const uint w2 = (h == 0) ? (odd ? peer2 : q2) : (odd ? q2 : peer2);
                const uint w3 = (h == 0) ? (odd ? peer3 : q3) : (odd ? q3 : peer3);
                const uint sh = uint((half_idx * 2 + h) * 8);
                const uint2 d0 = moe::decode_nvfp4_4(w0 >> nibShift, moe::nvfp4_s14((sc0 >> sh) & 0xFFu));
                const uint2 d1 = moe::decode_nvfp4_4(w1 >> nibShift, moe::nvfp4_s14((sc1 >> sh) & 0xFFu));
                const uint2 d2 = moe::decode_nvfp4_4(w2 >> nibShift, moe::nvfp4_s14((sc2 >> sh) & 0xFFu));
                const uint2 d3 = moe::decode_nvfp4_4(w3 >> nibShift, moe::nvfp4_s14((sc3 >> sh) & 0xFFu));
                const vec<T, 8> b0 = as_type<vec<T, 8>>(uint4(d0, d1));
                const vec<T, 8> b1 = as_type<vec<T, 8>>(uint4(d2, d3));
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f < vf) {
                        const int rA = r0 + f * ROW_STRIDE + fc.y;
                        uint o0, o1;
                        if constexpr (UP) {
                            o0 = aoff_tg[rA];
                            o1 = aoff_tg[rA + 8];
                        } else {
                            o0 = uint(start + (rA < count ? rA : 0)) * uint(K);
                            o1 = uint(start + (rA + 8 < count ? rA + 8 : 0)) * uint(K);
                        }
                        const vec<T, 4> v0 = *(const device vec<T, 4>*)(xbase + o0 + k);
                        const vec<T, 4> v1 = *(const device vec<T, 4>*)(xbase + o1 + k);
                        const vec<T, 8> a = as_type<vec<T, 8>>(uint4(as_type<uint2>(v0), as_type<uint2>(v1)));
                        moe::mma<T, RELAX>(acc0[f], acc1[f], a, b0, b1);
                    }
                }
            }
        }
    }
} else if constexpr (FMT == 2) {
    // MXFP8 (BK == 32): zero shuffles, direct 4-byte E4M3 loads at fc.x in {0, 4, 8, 12}.
    constexpr size_t W_RSTR = size_t(K);
    constexpr size_t S_RSTR = size_t(K / 32);
    const device uchar* wp0 = wb + grow0 * W_RSTR + size_t(fc.x);
    const device uchar* sp0 = sc + grow0 * S_RSTR;

    _Pragma("clang loop unroll(disable)")
    for (int kb = 0; kb < KB; kb++) {
        const size_t woff = size_t(kb) * 32u;
        const uint sb0 = sp0[0 * 8 * S_RSTR + kb];
        const uint sb1 = sp0[1 * 8 * S_RSTR + kb];
        const uint sb2 = sp0[2 * 8 * S_RSTR + kb];
        const uint sb3 = sp0[3 * 8 * S_RSTR + kb];
        _Pragma("clang loop unroll(disable)")
        for (int h = 0; h < 2; h++) {
            const uint k = uint(kb * 32 + h * 16);
            const size_t ho = woff + size_t(h * 16);
            const uint2 d0 = moe::decode_mxfp8_4<T>(*(const device uint*)(wp0 + 0 * 8 * W_RSTR + ho), sb0);
            const uint2 d1 = moe::decode_mxfp8_4<T>(*(const device uint*)(wp0 + 1 * 8 * W_RSTR + ho), sb1);
            const uint2 d2 = moe::decode_mxfp8_4<T>(*(const device uint*)(wp0 + 2 * 8 * W_RSTR + ho), sb2);
            const uint2 d3 = moe::decode_mxfp8_4<T>(*(const device uint*)(wp0 + 3 * 8 * W_RSTR + ho), sb3);
            const vec<T, 8> b0 = as_type<vec<T, 8>>(uint4(d0, d1));
            const vec<T, 8> b1 = as_type<vec<T, 8>>(uint4(d2, d3));
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                if (f < vf) {
                    const int rA = r0 + f * ROW_STRIDE + fc.y;
                    uint o0, o1;
                    if constexpr (UP) {
                        o0 = aoff_tg[rA];
                        o1 = aoff_tg[rA + 8];
                    } else {
                        o0 = uint(start + (rA < count ? rA : 0)) * uint(K);
                        o1 = uint(start + (rA + 8 < count ? rA + 8 : 0)) * uint(K);
                    }
                    const vec<T, 4> v0 = *(const device vec<T, 4>*)(xbase + o0 + k);
                    const vec<T, 4> v1 = *(const device vec<T, 4>*)(xbase + o1 + k);
                    const vec<T, 8> a = as_type<vec<T, 8>>(uint4(as_type<uint2>(v0), as_type<uint2>(v1)));
                    moe::mma<T, RELAX>(acc0[f], acc1[f], a, b0, b1);
                }
            }
        }
    }
}

const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
const float gc = UP && !TABLE ? caps[0] : 1.0f;
const float uc = UP && !TABLE ? caps[1] : 1.0f;
const int nc0 = n0 + sn * SN + fc.x;
const int nc1 = nc0 + 16;
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; f++) {
    if (f >= vf) continue;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; i++) {
        const int r = r0 + f * ROW_STRIDE + fc.y + i * 8;
        if (r >= count) continue;
        if constexpr (UP) {
            device T* orow = out + size_t(start + r) * (N / 2);
            const T g0a = static_cast<T>(acc0[f][i * 4 + 0] * inv);
            const T u0a = static_cast<T>(acc0[f][i * 4 + 1] * inv);
            const T g1a = static_cast<T>(acc0[f][i * 4 + 2] * inv);
            const T u1a = static_cast<T>(acc0[f][i * 4 + 3] * inv);
            const T g0b = static_cast<T>(acc1[f][i * 4 + 0] * inv);
            const T u0b = static_cast<T>(acc1[f][i * 4 + 1] * inv);
            const T g1b = static_cast<T>(acc1[f][i * 4 + 2] * inv);
            const T u1b = static_cast<T>(acc1[f][i * 4 + 3] * inv);
            vec<T, 2> oa, ob;
            if constexpr (TABLE) {
                oa[0] = static_cast<T>(caps[as_type<ushort>(g0a)] * caps[65536u + as_type<ushort>(u0a)]);
                oa[1] = static_cast<T>(caps[as_type<ushort>(g1a)] * caps[65536u + as_type<ushort>(u1a)]);
                ob[0] = static_cast<T>(caps[as_type<ushort>(g0b)] * caps[65536u + as_type<ushort>(u0b)]);
                ob[1] = static_cast<T>(caps[as_type<ushort>(g1b)] * caps[65536u + as_type<ushort>(u1b)]);
            } else {
                oa[0] = static_cast<T>(inkling_prefill_act::gate(float(g0a), gc) * inkling_prefill_act::up(float(u0a), uc));
                oa[1] = static_cast<T>(inkling_prefill_act::gate(float(g1a), gc) * inkling_prefill_act::up(float(u1a), uc));
                ob[0] = static_cast<T>(inkling_prefill_act::gate(float(g0b), gc) * inkling_prefill_act::up(float(u0b), uc));
                ob[1] = static_cast<T>(inkling_prefill_act::gate(float(g1b), gc) * inkling_prefill_act::up(float(u1b), uc));
            }
            *(device vec<T, 2>*)(orow + nc0 / 2) = oa;
            *(device vec<T, 2>*)(orow + nc1 / 2) = ob;
        } else {
            device T* orow = out + size_t(start + r) * N;
            vec<T, 4> oa, ob;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) {
                oa[j] = static_cast<T>(acc0[f][i * 4 + j] * inv);
                ob[j] = static_cast<T>(acc1[f][i * 4 + j] * inv);
            }
            *(device vec<T, 4>*)(orow + nc0) = oa;
            *(device vec<T, 4>*)(orow + nc1) = ob;
        }
    }
}
"""#,
        header: header + "\n" + activationHeader)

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
    static let combinePostMLPKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_combine_post_mlp",
        inputNames: ["y", "idx", "inv", "wts", "prev", "taps", "res"],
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
};
vec<T, 4> win[HM];
_Pragma("clang loop unroll(disable)")
for (int h = 0; h < HM; ++h) {
    const int r = t0 + h;
    win[h] = r < HM ? (HAS_PREV ? *(const device vec<T, 4>*)(prev + size_t(b * HM + r) * N + n) : vec<T, 4>(T(0))) : combineTok(r - HM - tok0);
}
for (int t = t0; t < tEnd; ++t) {
    const int gt = b * L + t;
    const vec<T, 4> curT = combineTok(t - tok0);
    const float4 cur = float4(float(curT[0]), float(curT[1]), float(curT[2]), float(curT[3]));
    float4 acc = float4(float(win[0][0]), float(win[0][1]), float(win[0][2]), float(win[0][3])) * tap[0];
    _Pragma("clang loop unroll(full)")
    for (int j = 1; j < HM; ++j) acc = acc + float4(float(win[j][0]), float(win[j][1]), float(win[j][2]), float(win[j][3])) * tap[j];
    acc = acc + (cur * tap[HM]);
    const float4 cs = (acc + cur) / div;
    const float4 rd = float4(float(static_cast<T>(cs.x)), float(static_cast<T>(cs.y)), float(static_cast<T>(cs.z)), float(static_cast<T>(cs.w)));
    const float4 ad = *(const device float4*)(res + size_t(gt) * N + n) + rd;
    *(device vec<T, 4>*)(out + size_t(gt) * N + n) = vec<T, 4>(static_cast<T>(ad.x), static_cast<T>(ad.y), static_cast<T>(ad.z), static_cast<T>(ad.w));
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < HM - 1; ++j) win[j] = win[j + 1];
    win[HM - 1] = curT;
}
if (tEnd == L) {
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < HM; ++r) *(device vec<T, 4>*)(next + size_t(b * HM + r) * N + n) = win[r];
}
"""#)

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

// Two E2M1 nibbles in the low nibble of each 16-bit half of t, as FP32 pairs times 2^-14 (exact).
inline float2 e2m1_pair(uint t) {
    const uint h = ((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9);
    return float2(as_type<half2>(h));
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

inline float nvfp4_s14(uint sb) {
    return float(as_type<half>(ushort(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8)))) * 4194304.0f;
}

inline uint2 decode_nvfp4_4(uint nib4, float s14) {
    const uint t02 = (nib4 & 0x000Fu) | ((nib4 & 0x0F00u) << 8);
    const uint t13 = ((nib4 >> 4) & 0x000Fu) | ((nib4 & 0xF000u) << 4);
    const float2 p02 = e2m1_pair(t02) * s14;
    const float2 p13 = e2m1_pair(t13) * s14;
    return uint2(pack2(p02.x, p13.x), pack2(p02.y, p13.y));
}

template <typename T>
inline uint2 decode_mxfp8_4(uint word, uint sb) {
    const float pre = sb < 247u ? 1.0f : 256.0f;
    const float s = sb < 247u ? as_type<float>((sb + 8u) << 23) : as_type<float>(sb << 23);
    const float2 a0 = (e4m3_pair(word) * pre) * s;
    const float2 a1 = (e4m3_pair(word >> 8) * pre) * s;
    return uint2(
        as_type<uint>(vec<T, 2>(static_cast<T>(a0.x), static_cast<T>(a1.x))),
        as_type<uint>(vec<T, 2>(static_cast<T>(a0.y), static_cast<T>(a1.y))));
}

inline void nvfp4_xor8(uint2 u, bool hi_half, thread uint& p0, thread uint& p1) {
    const uint peer = simd_shuffle_xor(hi_half ? u.x : u.y, ushort(8));
    p0 = hi_half ? peer : u.x;
    p1 = hi_half ? u.y : peer;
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
template <typename T, int FMT>
inline void store_one(threadgroup uint4* dst0, threadgroup uint4* dst1, thread const wunit_t<FMT>& u) {
    if constexpr (FMT == 1) {
        const uint sb = u.s;
        const float s14 = float(as_type<half>(ushort(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8)))) * 4194304.0f;
        const uint w0 = u.d.x;
        {
            const float2 a0 = e2m1_pair(w0) * s14;
            const float2 a1 = e2m1_pair(w0 >> 4) * s14;
            const float2 a2 = e2m1_pair(w0 >> 8) * s14;
            const float2 a3 = e2m1_pair(w0 >> 12) * s14;
            *dst0 = uint4(pack2(a0.x, a1.x), pack2(a2.x, a3.x), pack2(a0.y, a1.y), pack2(a2.y, a3.y));
        }
        const uint w1 = u.d.y;
        {
            const float2 b0 = e2m1_pair(w1) * s14;
            const float2 b1 = e2m1_pair(w1 >> 4) * s14;
            const float2 b2 = e2m1_pair(w1 >> 8) * s14;
            const float2 b3 = e2m1_pair(w1 >> 12) * s14;
            *dst1 = uint4(pack2(b0.x, b1.x), pack2(b2.x, b3.x), pack2(b0.y, b1.y), pack2(b2.y, b3.y));
        }
    } else if constexpr (FMT == 2) {
        const uint sb = u.s;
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

template <typename T, int FMT, int BN, int BK, int LDW, int NT, int UPT>
inline void store(threadgroup T* ws, thread const wunit_t<FMT>* u, uint tid) {
    constexpr int UPR = BK / unit_values<FMT>();
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < UPT; j++) {
        const int q = int(tid) + j * NT;
        if (BN * UPR % NT != 0 && q >= BN * UPR) break;
        const int row = q / UPR;
        const int c = q % UPR;
        threadgroup uint4* dst = (threadgroup uint4*)(ws + row * LDW + c * unit_values<FMT>());
        store_one<T, FMT>(dst, dst + 1, u[j]);
    }
}
}  // namespace moe

"""#
}
