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

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_PSC5=0` reads raw E4M3 scales instead of packed 5-bit scales.
    static let psc5Enabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_PREFILL_PSC5")

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_TUNE=0` skips first-call tile/buffering/psc5 autotuning.
    static let tuneEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_PREFILL_TUNE")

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

        var threads: Int { 32 * rowGroups * columnGroups }

        var valid: Bool {
            rows % (16 * rowGroups) == 0 && columns % (32 * columnGroups) == 0
                && depth % 32 == 0 && depth >= 32 && padding % 8 == 0
                && threads <= 1024 && 2 * columns * (depth + padding) * 2 <= 32 * 1024
        }
    }

    /// Bench and test hook: overrides `defaultTile` for the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    @TaskLocal static var useActivationFactors = true

    static func parseEnvTile(_ name: String) -> Tile? {
        let raw = ProcessInfo.processInfo.environment[name]
        let v = raw?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count == 6 else { return nil }
        let tile = Tile(
            rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
            padding: v[5])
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

    /// Selects the tile for a prefill call: honors `tileOverride` and
    /// `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`, else picks `adaptiveTile`.
    static func tileFor(rows: Int, topK: Int, experts: Int) -> Tile {
        if let explicit = tileOverride ?? envTile { return explicit }
        return adaptiveTile
    }

    /// One expert bank as the kernels read it.
    struct Bank {
        let format: Inkling2ExpertFormat
        let weight: MLXArray
        let scales: MLXArray?
        let globalScale: MLXArray?
        let packedScales: Inkling2NVFP4Scales5Bank?
        let experts: Int
        let outputs: Int
        let inputs: Int

        init?(_ bank: Inkling2ExpertBank) {
            if let q = bank as? Inkling2QuantizedExpertBank {
                format = q.format
                weight = q.weight
                scales = q.scales
                globalScale = q.globalScale
                packedScales = q.format == .nvfp4 ? Inkling2NVFP4Scales5.lookup(q.scales) : nil
            } else if let d = bank as? Inkling2DenseExpertBank {
                format = .dense
                weight = d.weight
                scales = nil
                globalScale = nil
                packedScales = nil
            } else {
                return nil
            }
            experts = bank.experts
            outputs = bank.outputDimensions
            inputs = bank.inputDimensions
        }

        var psc5Mode: Int {
            guard psc5Enabled, format == .nvfp4, let p = packedScales,
                p.experts == experts, p.outputs == outputs, p.inputs == inputs, outputs % 4 == 0,
                (p.mode == 1 && inputs == 2304) || (p.mode == 3 && inputs == 1152)
            else { return 0 }
            return p.mode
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
        let (kConv, topK, bt) = (conv.kernel, moe.router.topK, 16)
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
            n: hidden, k: b, experts: l, topK: topK, rows: b * l, tile: Tile())
        let launch = launches.launch(key) {
            combinePostMLPKernel.prepare(
                template: [
                    ("T", x.dtype), ("TW", conv.weight.dtype), ("N", hidden), ("TOPK", topK),
                    ("KCONV", kConv), ("BT", bt), ("HAS_PREV", hasPrev), ("SORTED_ASC", presorted),
                    ("DIV", Inkling2StageFusion.bits(sqrt(Float(kConv + 1)))),
                ],
                grid: ((hidden / 4 + 63) / 64 * 64, chunks * b, 1), threadGroup: (64, 1, 1),
                outputShapes: [[b, l, hidden], [b, kConv - 1, hidden]], outputDTypes: [dtype, x.dtype])
        }
        let out = launch([
            projected, flatIndices, invOrder, w, prev, conv.weight,
            residual.reshaped(b, l, hidden),
        ])
        state.setConvState(slot: slot, .postMLP, out[1], input: out[0])
        return (out[0], out[1])
    }

    struct ExecConfig: Hashable, Sendable {
        let tile: Tile; let doubleBuffered: Bool; let usePsc5: Bool
    }

    private static func runPlan(
        _ flatIndices: MLXArray, rows: Int, topK: Int, experts: Int, bm: Int, bm2: Int? = nil
    ) -> [MLXArray] {
        let pairs = rows * topK, maxT = pairs / bm + min(experts, pairs)
        let dummy = Tile(rows: bm, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)
        if let bm2 {
            let maxT2 = pairs / bm2 + min(experts, pairs)
            return launches.launch(Key(kind: 6, format: bm2, n: 0, k: 0, experts: experts, topK: topK, rows: rows, tile: dummy)) {
                planDualKernel.prepare(
                    template: [("E", experts), ("BM", bm), ("MAXT", maxT), ("BM2", bm2), ("MAXT2", maxT2)],
                    grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                    outputShapes: [[maxT * 4], [pairs], [pairs], [maxT2 * 4]],
                    outputDTypes: [.int32, .int32, .int32, .int32])
            }([flatIndices])
        }
        return launches.launch(Key(kind: 0, format: 0, n: 0, k: 0, experts: experts, topK: topK, rows: rows, tile: dummy)) {
            planKernel.prepare(
                template: [("E", experts), ("BM", bm), ("MAXT", maxT)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maxT * 4], [pairs], [pairs]],
                outputDTypes: [.int32, .int32, .int32])
        }([flatIndices])
    }

    private static func runGemm(
        _ input: MLXArray, tiles: MLXArray, order: MLXArray, bank: Bank, up: Bool,
        gateCap: Float, upCap: Float, rows: Int, topK: Int, cfg: ExecConfig
    ) -> MLXArray {
        let (n, k, experts) = (bank.outputs, bank.inputs, bank.experts), pairs = rows * topK, useTile = cfg.tile
        let maxT = pairs / useTile.rows + min(experts, pairs)
        let swiz = useTile.padding == 0 && useTile.depth == 64 && useTile.columns == 64 && useTile.threads == 256
        let dbuf = swiz ? cfg.doubleBuffered : true
        let psc5 = (swiz && cfg.usePsc5) ? bank.psc5Mode : 0
        let table = up && input.dtype == .bfloat16 && useActivationFactors && pairs >= 1024
            && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
        let key = Key(
            kind: table ? 5 : (up ? 1 : 2), format: bank.formatCode | (dbuf ? 8 : 0) | (psc5 << 4),
            n: n, k: k, experts: experts, topK: topK, rows: rows, tile: useTile)
        let launch = launches.launch(key) {
            gemmKernel.prepare(
                template: [
                    ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                    ("E", experts), ("TOPK", topK), ("BM", useTile.rows), ("BN", useTile.columns),
                    ("BK", useTile.depth), ("WM", useTile.rowGroups), ("WN", useTile.columnGroups),
                    ("PAD", useTile.padding), ("RELAX", true), ("UP", up), ("TABLE", table),
                    ("DBUF", dbuf), ("PSC5", psc5),
                ],
                grid: (n / useTile.columns * useTile.threads, maxT, 1), threadGroup: (useTile.threads, 1, 1),
                outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
        }
        return launch([
            input, tiles, order, bank.weight, bank.scales ?? constants.bytes,
            bank.globalScale ?? constants.ones,
            table ? constants.activationFactors(gateCap, upCap) : constants.caps(gateCap, upCap),
            psc5 != 0 ? bank.packedScales!.packed : constants.uints,
        ])[0]
    }

    /// Zero-inversion, 0-uint16-bit-diff first-call autotuner for M5 Max MoE prefill.
    private final class MoEAutotuner: @unchecked Sendable {
        struct CacheKey: Hashable {
            let format: Int; let upN: Int; let upK: Int; let downN: Int; let downK: Int
            let experts: Int; let topK: Int; let hasUpPsc: Bool; let hasDownPsc: Bool
        }
        private let lock = NSLock()
        private var cache: [CacheKey: (up: ExecConfig, down: ExecConfig)] = [:]

        func resolve(
            x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
            gateCap: Float, upCap: Float
        ) -> (up: ExecConfig, down: ExecConfig)? {
            let key = CacheKey(
                format: gateUp.formatCode, upN: gateUp.outputs, upK: gateUp.inputs,
                downN: down.outputs, downK: down.inputs, experts: gateUp.experts, topK: topK,
                hasUpPsc: gateUp.psc5Mode != 0, hasDownPsc: down.psc5Mode != 0)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            guard x.dim(0) >= 128 else { return nil }
            let chosen = benchmark(
                x: x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                gateCap: gateCap, upCap: upCap)
            return lock.withLock {
                if let existing = cache[key] { return existing }
                cache[key] = chosen; return chosen
            }
        }

        private func race(
            input: MLXArray, bank: Bank, up: Bool, gateCap: Float, upCap: Float, rows: Int,
            topK: Int, t128: MLXArray, t64: MLXArray, order: MLXArray, candidates: [ExecConfig]
        ) -> (winner: ExecConfig, refOut: MLXArray) {
            let base = candidates[0]
            func tFor(_ c: ExecConfig) -> MLXArray { c.tile.rows == 128 ? t128 : t64 }
            let refOut = Inkling2MoEPrefill.runGemm(
                input, tiles: tFor(base), order: order, bank: bank, up: up,
                gateCap: gateCap, upCap: upCap, rows: rows, topK: topK, cfg: base)
            eval(refOut)
            let refBits = refOut.view(dtype: .uint16)
            var passed: [ExecConfig] = [base]
            for cfg in candidates.dropFirst() {
                let out = Inkling2MoEPrefill.runGemm(
                    input, tiles: tFor(cfg), order: order, bank: bank, up: up,
                    gateCap: gateCap, upCap: upCap, rows: rows, topK: topK, cfg: cfg)
                eval(out)
                if (out.view(dtype: .uint16) .== refBits).all().item(Bool.self) { passed.append(cfg) }
            }
            guard passed.count > 1 else { return (base, refOut) }
            var times = [[UInt64]](repeating: [], count: passed.count)
            for round in 0 ..< 3 {
                for step in 0 ..< passed.count {
                    let idx = (step + round) % passed.count, cfg = passed[idx], tArr = tFor(cfg)
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let o0 = Inkling2MoEPrefill.runGemm(
                        input, tiles: tArr, order: order, bank: bank, up: up,
                        gateCap: gateCap, upCap: upCap, rows: rows, topK: topK, cfg: cfg)
                    let o1 = Inkling2MoEPrefill.runGemm(
                        input, tiles: tArr, order: order, bank: bank, up: up,
                        gateCap: gateCap, upCap: upCap, rows: rows, topK: topK, cfg: cfg)
                    eval(o0, o1)
                    times[idx].append(DispatchTime.now().uptimeNanoseconds - t0)
                }
            }
            func med(_ xs: [UInt64]) -> UInt64 { let s = xs.sorted(); return s[s.count / 2] }
            let baseNs = med(times[0])
            var bestIdx = 0, bestNs = baseNs
            for i in 1 ..< passed.count { let ns = med(times[i]); if ns < bestNs { bestNs = ns; bestIdx = i } }
            return ((bestIdx > 0 && bestNs * 100 <= baseNs * 99) ? passed[bestIdx] : base, refOut)
        }

        private func benchmark(
            x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
            gateCap: Float, upCap: Float
        ) -> (up: ExecConfig, down: ExecConfig) {
            let rows = x.dim(0)
            eval(x, flatIndices)
            let plan = Inkling2MoEPrefill.runPlan(
                flatIndices, rows: rows, topK: topK, experts: gateUp.experts, bm: 128, bm2: 64)
            eval(plan)
            let (t128, order, t64) = (plan[0], plan[1], plan[3])
            let big = Inkling2MoEPrefill.adaptiveTile, sml = Inkling2MoEPrefill.smallTile
            func cands(_ b: Bank) -> [ExecConfig] {
                b.psc5Mode != 0
                    ? [
                        ExecConfig(tile: big, doubleBuffered: true, usePsc5: false),
                        ExecConfig(tile: big, doubleBuffered: true, usePsc5: true),
                        ExecConfig(tile: sml, doubleBuffered: false, usePsc5: true),
                        ExecConfig(tile: sml, doubleBuffered: true, usePsc5: true),
                        ExecConfig(tile: big, doubleBuffered: false, usePsc5: false),
                    ]
                    : [
                        ExecConfig(tile: big, doubleBuffered: true, usePsc5: false),
                        ExecConfig(tile: big, doubleBuffered: false, usePsc5: false),
                        ExecConfig(tile: sml, doubleBuffered: false, usePsc5: false),
                    ]
            }
            let upRes = race(
                input: x, bank: gateUp, up: true, gateCap: gateCap, upCap: upCap,
                rows: rows, topK: topK, t128: t128, t64: t64, order: order, candidates: cands(gateUp))
            let downRes = race(
                input: upRes.refOut, bank: down, up: false, gateCap: gateCap, upCap: upCap,
                rows: rows, topK: topK, t128: t128, t64: t64, order: order, candidates: cands(down))
            Memory.clearCache()
            return (upRes.winner, downRes.winner)
        }
    }

    private static let moeAutotuner = MoEAutotuner()

    /// Runs plan + gate/up + down prefill GEMMs returning `projected` `[R * topK, H]` in sorted
    /// expert order plus `invOrder` mapping token-pair index `i` -> sorted row `slot`.
    static func expertsProjected(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile
    ) -> (projected: MLXArray, invOrder: MLXArray) {
        let rows = x.dim(0), experts = gateUp.experts
        let downTile: Tile = {
            if let dt = envDownTile, tileOverride == nil, dt.rows == tile.rows,
                covers(rows: rows, hidden: x.dim(1), dtype: x.dtype, topK: topK, gateUp: gateUp, down: down, tile: dt)
            { return dt }
            return tile
        }()
        let upCfg: ExecConfig, downCfg: ExecConfig
        if tuneEnabled, tileOverride == nil, envTile == nil, envDownTile == nil,
            Inkling2Diagnostics.section == nil, tile == adaptiveTile, x.dtype == .bfloat16,
            covers(rows: rows, hidden: x.dim(1), dtype: x.dtype, topK: topK, gateUp: gateUp, down: down, tile: smallTile),
            let tuned = moeAutotuner.resolve(
                x: x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                gateCap: gateCap, upCap: upCap)
        {
            (upCfg, downCfg) = (tuned.up, tuned.down)
        } else {
            upCfg = ExecConfig(tile: tile, doubleBuffered: true, usePsc5: gateUp.psc5Mode != 0)
            downCfg = ExecConfig(tile: downTile, doubleBuffered: true, usePsc5: down.psc5Mode != 0)
        }
        let upTiles: MLXArray, downTiles: MLXArray, order: MLXArray, invOrder: MLXArray
        if upCfg.tile.rows == downCfg.tile.rows {
            let plan = runPlan(flatIndices, rows: rows, topK: topK, experts: experts, bm: upCfg.tile.rows)
            Inkling2Diagnostics.section?("moe-sort", plan)
            (upTiles, downTiles, order, invOrder) = (plan[0], plan[0], plan[1], plan[2])
        } else {
            let plan = runPlan(flatIndices, rows: rows, topK: topK, experts: experts, bm: upCfg.tile.rows, bm2: downCfg.tile.rows)
            Inkling2Diagnostics.section?("moe-sort", [plan[0], plan[1], plan[2]])
            (upTiles, order, invOrder, downTiles) = (plan[0], plan[1], plan[2], plan[3])
        }
        let activated = runGemm(
            x, tiles: upTiles, order: order, bank: gateUp, up: true,
            gateCap: gateCap, upCap: upCap, rows: rows, topK: topK, cfg: upCfg)
        Inkling2Diagnostics.section?("moe-gate-up+act", [activated])
        let projected = runGemm(
            activated, tiles: downTiles, order: order, bank: down, up: false,
            gateCap: gateCap, upCap: upCap, rows: rows, topK: topK, cfg: downCfg)
        Inkling2Diagnostics.section?("moe-down", [projected])
        return (projected, invOrder)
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
        let uints = MLXArray([UInt32](repeating: 0, count: 8))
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

    private static func planSource(dual: Bool) -> String {
        """
        threadgroup atomic_int counts[E];
        threadgroup int ntiles\(dual ? ", ntiles2" : "");
        constexpr int EPL = (E + 31) / 32;
        const int tid = int(thread_index_in_threadgroup), nt = int(threads_per_threadgroup.x), P = int(idx_shape[0]);
        for (int e = tid; e < E; e += nt) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < P; i += nt) atomic_fetch_add_explicit(&counts[idx[i]], 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdgroup_index_in_threadgroup == 0) {
            const int lane = int(thread_index_in_simdgroup);
            int tot[EPL];
            int pairs = 0, chunks = 0\(dual ? ", chunks2 = 0" : "");
            for (int j = 0; j < EPL; j++) {
                const int x = lane * EPL + j;
                const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
                tot[j] = c; pairs += c; chunks += (c + BM - 1) / BM;\(dual ? " chunks2 += (c + BM2 - 1) / BM2;" : "")
            }
            int at = simd_prefix_exclusive_sum(pairs), item = simd_prefix_exclusive_sum(chunks)\(dual ? ", item2 = simd_prefix_exclusive_sum(chunks2)" : "");
            for (int j = 0; j < EPL; j++) {
                const int x = lane * EPL + j;
                if (x < E) {
                    atomic_store_explicit(&counts[x], at, memory_order_relaxed);
                    for (int q = 0; q * BM < tot[j]; q++) *reinterpret_cast<device int4*>(tiles + (item + q) * 4) = int4(x, at + q * BM, min(BM, tot[j] - q * BM), 0);
                    \(dual ? "for (int q = 0; q * BM2 < tot[j]; q++) *reinterpret_cast<device int4*>(tiles2 + (item2 + q) * 4) = int4(x, at + q * BM2, min(BM2, tot[j] - q * BM2), 0);" : "")
                    at += tot[j]; item += (tot[j] + BM - 1) / BM;\(dual ? " item2 += (tot[j] + BM2 - 1) / BM2;" : "")
                }
            }
            if (lane == 31) { ntiles = item;\(dual ? " ntiles2 = item2;" : "") }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < P; i += nt) {
            const int slot = atomic_fetch_add_explicit(&counts[idx[i]], 1, memory_order_relaxed);
            order[slot] = i; inv[i] = slot;
        }
        for (int row = ntiles + tid; row < MAXT; row += nt) *reinterpret_cast<device int4*>(tiles + row * 4) = int4(-1, 0, 0, 0);
        \(dual ? "for (int row = ntiles2 + tid; row < MAXT2; row += nt) *reinterpret_cast<device int4*>(tiles2 + row * 4) = int4(-1, 0, 0, 0);" : "")
        """
    }

    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv"], source: planSource(dual: false))

    static let planDualKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan_dual", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv", "tiles2"], source: planSource(dual: true))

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
constexpr bool EXACT1 = (UPT == 1 && BN * UPR == NT);
constexpr bool SWIZ = (PAD == 0 && BK == 64 && EXACT1);
constexpr int NBUF = (SWIZ && !DBUF) ? 1 : 2;
constexpr bool USE_PSC5 = (SWIZ && FMT == 1 && (PSC5 == 1 || PSC5 == 3));
constexpr int PSC_MODE = USE_PSC5 ? PSC5 : 0;
threadgroup T ws[NBUF * BN * LDW];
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
moe_psc::PscState ps;
if constexpr (USE_PSC5) moe_psc::init_psc<FMT, PSC_MODE, N>(ps, psc, expert, n0, wrow, wc);
if constexpr (SWIZ) {
    moe_psc::fetch_psc<FMT, PSC_MODE, BK>(u[0], ps, wp_base, scp_base, 0, lane);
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
    const threadgroup T* cur = (NBUF == 2) ? (ws + (kb & 1) * (BN * LDW)) : ws;
    threadgroup T* nxt = (NBUF == 2) ? (ws + ((kb + 1) & 1) * (BN * LDW)) : ws;
    const bool more = kb + 1 < KB;
    if (more) {
        if constexpr (SWIZ) moe_psc::fetch_psc<FMT, PSC_MODE, BK>(u[0], ps, wp_base, scp_base, kb + 1, lane);
        else if constexpr (EXACT1) moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, kb + 1);
        else moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, (kb + 1) * BK, tid);
    }
    const uint k0 = uint(kb * BK);
    if (vf == 1 && (BK % 32 == 0)) {
        if constexpr (SWIZ && (TM == 1 || !DBUF)) {
            moe::run_k16<T, RELAX, SWIZ, BK, LDW, TN, 1, false>(&acc[0][0], xbase, aoff, cur, wp_sg, k0, 1);
        } else {
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < BK; kk += 32) {
                vec<T, 8> a[2];
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; h++) _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(xbase + aoff[i] + k0 + uint(kk + h * 16));
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[h][i * 4 + j] = v[j];
                }
                if constexpr (TN == 2) {
                    vec<T, 8> b[2][2];
                    const threadgroup T* w0 = SWIZ ? (cur + (wp_sg ^ kk)) : (cur + wp_sg + kk);
                    const threadgroup T* w1 = SWIZ ? (cur + (wp_sg ^ (kk + 16))) : (w0 + 16);
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < 2; t++) _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
                        const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(w0 + (t * 16 + i * 8) * LDW);
                        const vec<T, 4> p1 = *(const threadgroup vec<T, 4>*)(w1 + (t * 16 + i * 8) * LDW);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) { b[t][0][i * 4 + j] = p0[j]; b[t][1][i * 4 + j] = p1[j]; }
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
        }
    } else if constexpr (TM > 1 || (BK % 32 != 0)) {
        if (vf == TM) {
            moe::run_k16<T, RELAX, SWIZ, BK, LDW, TN, TM, false>(&acc[0][0], xbase, aoff, cur, wp_sg, k0, TM);
        } else if (vf > 0) {
            if constexpr (TM > 2 || (BK % 32 != 0)) {
                moe::run_k16<T, RELAX, SWIZ, BK, LDW, TN, TM, true>(&acc[0][0], xbase, aoff, cur, wp_sg, k0, vf);
            }
        }
    }
    if (more) {
        if constexpr (NBUF == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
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

template <typename T, bool RELAX, bool SWIZ, int BK, int LDW, int TN, int FMAX, bool CHECK_VF>
inline void run_k16(thread vec<float, 8>* acc, const device T* xbase, thread const uint* aoff,
                    const threadgroup T* cur, int wp_sg, uint k0, int vf) {
    _Pragma("clang loop unroll(disable)")
    for (int kk = 0; kk < BK; kk += 16) {
        vec<T, 8> a[FMAX];
        _Pragma("clang loop unroll(full)")
        for (int f = 0; f < FMAX; f++) if (!CHECK_VF || f < vf) {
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
            for (int f = 0; f < FMAX; f++) if (!CHECK_VF || f < vf) mma<T, RELAX>(acc[f * TN + t], acc[f * TN + t + 1], a[f], b0, b1);
        }
    }
}
}  // namespace moe

namespace moe_psc {
using namespace metal;
struct PscState { uint w0a, w1a, w2a, w0b, w1b, w2b, base; };
template <int FMT, int PSC5, int N>
inline void init_psc(thread PscState& ps, const device uint* psc, int expert, int n0, int wrow, int wc) {
    if constexpr (FMT == 1 && PSC5 == 1) {
        const size_t warpIdx = size_t(expert) * (N >> 2) + size_t((n0 + wrow) >> 2);
        const device uint* psrc = psc + warpIdx * 96u + (uint(wrow & 3) << 3);
        ps.w0a = psrc[0u + uint(wc)];  ps.w1a = psrc[32u + uint(wc)];  ps.w2a = psrc[64u + uint(wc)];
        ps.w0b = psrc[4u + uint(wc)];  ps.w1b = psrc[36u + uint(wc)];  ps.w2b = psrc[68u + uint(wc)];
        const uint bcA = (ps.w0a >> 30) | ((ps.w1a >> 28) & 0xCu) | ((ps.w2a >> 26) & 0x30u);
        const uint bcB = (ps.w0b >> 30) | ((ps.w1b >> 28) & 0xCu) | ((ps.w2b >> 26) & 0x30u);
        ps.base = bcA | (bcB << 8);
    } else if constexpr (FMT == 1 && PSC5 == 3) {
        const size_t warpIdx = size_t(expert) * (N >> 2) + size_t((n0 + wrow) >> 2);
        const uint rIn = uint(wrow & 3);
        const device uint* ptile = psc + warpIdx * 48u;
        ps.w0a = ptile[(rIn << 3) + uint(wc)];
        ps.w0b = ptile[(rIn << 3) + 4u + uint(wc)];
        ps.w1a = ptile[32u + (rIn << 2) + uint(wc)];
        const uint my = (ps.w0a >> 30) | ((ps.w1a >> 28) & 0xCu);
        const uint oth = simd_shuffle_xor(my, ushort(1));
        ps.base = (wc & 1) ? ((oth & 0xFu) | ((my & 3u) << 4)) : ((my & 0xFu) | ((oth & 3u) << 4));
    }
}
template <int FMT, int PSC5, int BK>
inline void fetch_psc(thread moe::wunit_t<FMT>& u, thread const PscState& ps,
                      const device uchar* wp, const device uchar* scp, int kb, uint lane) {
    if constexpr (FMT == 1 && PSC5 == 1) {
        u.d = *(const device uint2*)(wp + size_t(kb * (BK / 2)));
        const uint it = uint(kb) >> 2, g = (it < 3u) ? 0u : ((it < 6u) ? 1u : 2u), j = it - g * 3u;
        const bool lo4 = (kb & 2) == 0;
        const uint wc = lane & 3u, src_wc = ((uint(kb) & 1u) << 1) | (wc >> 1);
        const uint w_pick = lo4 ? ((g == 0u) ? ps.w0a : ((g == 1u) ? ps.w1a : ps.w2a))
                                : ((g == 0u) ? ps.w0b : ((g == 1u) ? ps.w1b : ps.w2b));
        const uint bc_pick = lo4 ? (ps.base & 0xFFu) : (ps.base >> 8);
        const ushort sh_lane = ushort((lane & ~3u) | src_wc);
        const uint w_got = simd_shuffle(w_pick, sh_lane);
        const uint bc = simd_shuffle(bc_pick, sh_lane);
        if (__builtin_expect(bc != 63u, 1)) {
            const uint pair = w_got >> (j * 10u);
            u.s = (bc + 64u) + ((wc & 1u) ? ((pair >> 5) & 31u) : (pair & 31u));
        } else {
            u.s = scp[kb * (BK / 16)];
        }
    } else if constexpr (FMT == 1 && PSC5 == 3) {
        u.d = *(const device uint2*)(wp + size_t(kb * (BK / 2)));
        if (__builtin_expect(ps.base != 63u, 1)) {
            const uint it = uint(kb) >> 2, wc = lane & 3u, src_wc = ((uint(kb) & 1u) << 1) | (wc >> 1);
            const bool lo4 = (kb & 2) == 0;
            const uint w_pick = (it < 3u) ? (lo4 ? ps.w0a : ps.w0b) : ps.w1a;
            const uint w_got = simd_shuffle(w_pick, ushort((lane & ~3u) | src_wc));
            const uint pair = w_got >> ((it < 3u) ? (it * 10u) : (lo4 ? ((it - 3u) * 10u) : 20u));
            u.s = (ps.base + 64u) + ((wc & 1u) ? ((pair >> 5) & 31u) : (pair & 31u));
        } else {
            u.s = scp[kb * (BK / 16)];
        }
    } else {
        moe::fetch_at<FMT, BK>(u, wp, scp, kb);
    }
}
}  // namespace moe_psc

"""#
}
