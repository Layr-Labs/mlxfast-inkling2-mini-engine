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
        var padding = 8

        var threads: Int { 32 * rowGroups * columnGroups }

        /// Every field is checked positive (and bounded) before any `%`, so an env tile
        /// such as `0,0,0,0,0,0` is rejected instead of trapping.
        var valid: Bool {
            rows > 0 && columns > 0 && depth > 0 && rowGroups > 0 && columnGroups > 0 && padding >= 0
                && max(rows, columns, depth, padding) <= 4096 && max(rowGroups, columnGroups) <= 32
                && rows % (16 * rowGroups) == 0 && columns % (32 * columnGroups) == 0
                && depth % 32 == 0 && padding % 8 == 0
                && threads <= 1024 && 2 * columns * (depth + padding) * 2 <= 32 * 1024
        }
    }

    /// `staged` dequantizes weight tiles into threadgroup memory; `direct` dequantizes
    /// each lane's MMA fragments straight from device memory (no threadgroup weights).
    enum Kernel: Hashable, Sendable { case staged, direct }

    enum Gemm: Hashable, Sendable { case gateUp, down }

    /// One grouped GEMM's kernel form. Every variant gives the baseline's output bits;
    /// `packedScales` reads psc5 NVFP4 scales (staged `EXACT1` fetch only).
    struct Variant: Hashable, Sendable, CustomStringConvertible {
        var kernel = Kernel.staged
        var tile: Tile
        var packedScales = false

        var valid: Bool {
            guard tile.valid else { return false }
            if kernel == .staged { return true }
            return !packedScales && (tile.rows == 32 || tile.rows == 64) && tile.columns == 128
                && tile.depth == 64 && tile.rowGroups == 1 && tile.columnGroups == 4
        }

        var description: String {
            let t = tile
            let form = kernel == .direct ? "direct" : "pad\(t.padding) \(packedScales ? "psc5" : "raw")"
            return "\(t.rows)x\(t.columns)x\(t.depth) \(t.rowGroups)x\(t.columnGroups) \(form)"
        }
    }

    /// The variants of a layer's gate/up and down GEMMs.
    struct Choice: Hashable, Sendable {
        var gateUp: Variant
        var down: Variant
        init(gateUp: Variant, down: Variant) {
            self.gateUp = gateUp
            self.down = down
        }
        init(_ both: Variant) { self.init(gateUp: both, down: both) }
    }

    /// The register-direct form: `BN = 128` (four simdgroups of 32 columns), `BK = 64`,
    /// `rows` 32 or 64.
    static func direct(rows: Int) -> Variant {
        Variant(
            kernel: .direct,
            tile: Tile(rows: rows, columns: 128, depth: 64, rowGroups: 1, columnGroups: 4, padding: 0))
    }

    /// Autotuner and test hook: the variants for the current task (nil when not covered).
    @TaskLocal static var choiceOverride: Choice? = nil

    /// Autotuner hook: every GEMM launch reports its GEMM and the variant it runs
    /// (`packedScales` as actually read) while bound.
    @TaskLocal static var launchProbe: (@Sendable (Gemm, Variant) -> Void)? = nil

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

    /// `envTile` or the default staged tile (tests).
    static let defaultTile: Tile = envTile ?? Tile()

    /// Low-GPR, conflict-free adaptive `BM = 128` tile (`4x2` simdgroups, `TM = 2`,
    /// `TN = 2`, `20.0 KiB` TG mem, 0-way bank conflicts, 0 B spill on `applegpu_g17s`):
    /// strided row mapping gives identical 1-pass `kk += 32` load balance for
    /// `<= 64`-pair experts while eliminating 2x weight DRAM re-reads on `65..128`-pair
    /// hot experts.
    static let adaptiveTile = Tile(
        rows: 128, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)

    /// S0: the reference every other variant must match bit for bit.
    static let baseline = Variant(tile: adaptiveTile)

    /// The variants of a prefill call: `choiceOverride`, else the env tiles, else each
    /// bank's tuned `prefillVariant`, else `baseline`; the first one the kernels cover.
    static func selectChoice(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank
    ) -> Choice? {
        let env = envTile.map { Choice(gateUp: Variant(tile: $0), down: Variant(tile: envDownTile ?? $0)) }
            ?? envDownTile.map { Choice(gateUp: baseline, down: Variant(tile: $0)) }
        let tuned = Choice(gateUp: gateUp.prefillVariant ?? baseline, down: down.prefillVariant ?? baseline)
        let order = choiceOverride.map { [$0] } ?? [env, tuned, Choice(baseline)].compactMap { $0 }
        return order.first {
            covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, choice: $0)
        }
    }

    static func selectTile(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank
    ) -> Tile? {
        selectChoice(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down)?
            .gateUp.tile
    }

    /// One expert bank as the kernels read it.
    struct Bank {
        let format: Inkling2ExpertFormat
        let weight: MLXArray
        let scales: MLXArray?
        let globalScale: MLXArray?
        let packedScales: Inkling2PackedScales?
        let prefillVariant: Variant?
        let experts: Int
        let outputs: Int
        let inputs: Int

        init?(_ bank: Inkling2ExpertBank) {
            if let q = bank as? Inkling2QuantizedExpertBank {
                format = q.format
                weight = q.weight
                scales = q.scales
                globalScale = q.globalScale
                packedScales = q.packedScales
                prefillVariant = q.prefillVariant
            } else if let d = bank as? Inkling2DenseExpertBank {
                format = .dense
                weight = d.weight
                scales = nil
                globalScale = nil
                packedScales = nil
                prefillVariant = nil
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

    /// Whether the kernels take `rows` tokens of width `hidden` in `dtype` with `choice`.
    static func covers(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank, choice: Choice
    ) -> Bool {
        let intermediate = gateUp.outputs / 2
        func fits(_ v: Variant, _ bank: Bank, n: Int, k: Int) -> Bool {
            v.valid && n % v.tile.columns == 0 && k % v.tile.depth == 0
                && (v.kernel == .staged || bank.formatCode != 0)
        }
        return active && dtype == .bfloat16 && rows > 0 && topK > 0
            && topK <= gateUp.experts && gateUp.experts <= 1024
            && rows * topK <= Int(Int32.max) / max(1, gateUp.outputs, hidden)
            && gateUp.format == down.format && gateUp.experts == down.experts
            && gateUp.inputs == hidden && down.outputs == hidden && down.inputs == intermediate
            && gateUp.outputs % 2 == 0 && hidden % 8 == 0
            && fits(choice.gateUp, gateUp, n: gateUp.outputs, k: hidden)
            && fits(choice.down, down, n: hidden, k: intermediate)
            && gateUp.stored(dtype: dtype) && down.stored(dtype: dtype)
    }

    static func covers(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank, tile: Tile
    ) -> Bool {
        covers(
            rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down,
            choice: Choice(Variant(tile: tile)))
    }

    /// `Inkling2SparseMoE` for a prefill call: the module's router, then the
    /// grouped kernels. Nil when the kernels are off or do not cover the call.
    static func sparseMoE(_ moe: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray? {
        guard active, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let shape = x.shape
        guard let width = shape.last else { return nil }
        let flat = x.reshaped(-1, width)
        guard let choice = selectChoice(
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
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, choice: choice, presorted: presorted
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
        guard let choice = selectChoice(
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
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, choice: choice)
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
        guard out.count >= 2 else { return nil }
        state.setConvState(slot: slot, .postMLP, out[1], input: out[0])
        return (out[0], out[1])
    }

    /// Runs plan + gate/up + down prefill GEMMs returning `projected` `[R * topK, H]` in sorted
    /// expert order plus `invOrder` mapping token-pair index `i` -> sorted row `slot`.
    static func expertsProjected(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, choice: Choice
    ) -> (projected: MLXArray, invOrder: MLXArray) {
        let rows = x.dim(0)
        let grouped = plan(
            flatIndices, experts: gateUp.experts, topK: topK, rows: rows,
            bm: choice.gateUp.tile.rows, bm2: choice.down.tile.rows)
        let activated = gemm(
            x, gateUp, .gateUp, choice.gateUp, plan: grouped, rows: rows, topK: topK,
            gateCap: gateCap, upCap: upCap)
        Inkling2Diagnostics.section?("moe-gate-up+act", [activated])
        let projected = gemm(
            activated, down, .down, choice.down, plan: grouped, rows: rows, topK: topK,
            gateCap: gateCap, upCap: upCap)
        Inkling2Diagnostics.section?("moe-down", [projected])
        return (projected, grouped.inv)
    }

    /// The pairs grouped by expert: `order` lists them by ascending expert (`inv` is its
    /// inverse), `tiles` cuts each expert's run into tiles of at most `bm` pairs and
    /// `tiles2` the same run into tiles of at most `bm2` (the same array when equal).
    struct Plan {
        let bm: Int
        let bm2: Int
        let tiles: MLXArray
        let tiles2: MLXArray
        let order: MLXArray
        let inv: MLXArray

        var arrays: [MLXArray] { [tiles, tiles2, order, inv] }

        /// Nil when the plan has no `rows`-row tiles.
        func table(rows: Int) -> MLXArray? {
            rows == bm ? tiles : (rows == bm2 ? tiles2 : nil)
        }
    }

    static func maximumTiles(pairs: Int, experts: Int, bm: Int) -> Int {
        pairs / bm + min(experts, pairs)
    }

    static func plan(
        _ flatIndices: MLXArray, experts: Int, topK: Int, rows: Int, bm: Int, bm2: Int
    ) -> Plan {
        let pairs = rows * topK
        let dual = bm != bm2
        let maxT = maximumTiles(pairs: pairs, experts: experts, bm: bm)
        let maxT2 = maximumTiles(pairs: pairs, experts: experts, bm: bm2)
        let out = launches.launch(
            Key(
                kind: 0, format: 0, n: 0, k: dual ? bm2 : 0, experts: experts, topK: topK,
                rows: rows, tile: Tile(rows: bm))
        ) {
            var template: [(String, any KernelTemplateArg)] = [("E", experts), ("BM", bm), ("MAXT", maxT)]
            var shapes = [[maxT * 4], [pairs], [pairs]]
            if dual {
                template += [("BM2", bm2), ("MAXT2", maxT2)]
                shapes.append([maxT2 * 4])
            }
            return (dual ? planDualKernel : planKernel).prepare(
                template: template, grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: shapes, outputDTypes: Array(repeating: .int32, count: shapes.count))
        }([flatIndices])
        Inkling2Diagnostics.section?("moe-sort", out)
        guard out.count >= (dual ? 4 : 3) else {
            let empty = MLXArray.zeros([1], dtype: .int32)
            return Plan(bm: bm, bm2: bm2, tiles: empty, tiles2: empty, order: empty, inv: empty)
        }
        return Plan(
            bm: bm, bm2: bm2, tiles: out[0], tiles2: dual ? out[3] : out[0], order: out[1],
            inv: out[2])
    }

    /// One grouped GEMM of `variant` over `plan`. Gate/up reads token rows by index and
    /// writes `[P, N/2]` activations in plan order; down writes `[P, N]` in plan order.
    static func gemm(
        _ input: MLXArray, _ bank: Bank, _ which: Gemm, _ variant: Variant, plan: Plan,
        rows: Int, topK: Int, gateCap: Float, upCap: Float
    ) -> MLXArray {
        let up = which == .gateUp
        let (n, k, tile, pairs) = (bank.outputs, bank.inputs, variant.tile, rows * topK)
        func empty() -> MLXArray { MLXArray.zeros([pairs, up ? n / 2 : n], dtype: input.dtype) }
        guard variant.valid, variant.kernel == .staged || bank.formatCode != 0,
            let tiles = plan.table(rows: tile.rows)
        else { return empty() }
        let wantTable = up && input.dtype == .bfloat16 && useActivationFactors && pairs >= 1024
            && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
        let tableFactors = wantTable ? constants.activationFactors(gateCap, upCap) : nil
        let table = tableFactors != nil
        let psc = packedScales(bank, variant)
        let direct = variant.kernel == .direct
        launchProbe?(which, Variant(kernel: variant.kernel, tile: tile, packedScales: psc != nil))
        let maxT = maximumTiles(pairs: pairs, experts: bank.experts, bm: tile.rows)
        let key = Key(
            kind: (table ? 5 : (up ? 1 : 2)) + (psc != nil ? 10 : 0) + (direct ? 20 : 0),
            format: bank.formatCode, n: n, k: k, experts: bank.experts, topK: topK, rows: rows,
            tile: tile)
        let launch = launches.launch(key) {
            var template: [(String, any KernelTemplateArg)] = [
                ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                ("E", bank.experts), ("TOPK", topK), ("BM", tile.rows),
            ]
            if !direct {
                template += [
                    ("BN", tile.columns), ("BK", tile.depth), ("WM", tile.rowGroups),
                    ("WN", tile.columnGroups), ("PAD", tile.padding),
                ]
            }
            template += [("RELAX", true), ("UP", up), ("TABLE", table)]
            let kernel = direct ? gemmDirectKernel : (psc.flatMap { _ in gemmPackedKernel } ?? gemmKernel)
            return kernel.prepare(
                template: template, grid: (n / tile.columns * tile.threads, maxT, 1),
                threadGroup: (tile.threads, 1, 1),
                outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
        }
        var args = [
            input, tiles, plan.order, bank.weight,
            bank.scales ?? constants.bytes, bank.globalScale ?? constants.ones,
            tableFactors ?? constants.caps(gateCap, upCap),
        ]
        if let psc { args += [psc.packed, psc.rowBase] }
        let out = launch(args)
        return out.first ?? empty()
    }

    /// The psc5 scales a staged NVFP4 GEMM of `variant` reads: only the
    /// one-unit-per-thread (`EXACT1`) weight fetch takes them.
    static func packedScales(_ bank: Bank, _ variant: Variant) -> Inkling2PackedScales? {
        let tile = variant.tile
        guard variant.packedScales, variant.kernel == .staged, bank.formatCode == 1, gemmPackedKernel != nil,
            let psc = bank.packedScales, tile.depth % 32 == 0,
            tile.columns * (tile.depth / 16) == tile.threads,
            psc.matches(experts: bank.experts, outputs: bank.outputs, inputs: bank.inputs)
        else { return nil }
        return psc
    }

    /// The routed experts of `x` `[R, H]` for `indices` `[R, topK]` (distinct
    /// per row) and FP32 route `weights` `[R, topK]`; `[R, H]` in `x.dtype`.
    /// The caller checks `covers`.
    static func experts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, presorted: Bool = false
    ) -> MLXArray {
        experts(
            x, indices: indices, weights: weights, gateUp: gateUp, down: down, gateCap: gateCap,
            upCap: upCap, choice: Choice(Variant(tile: tile)), presorted: presorted)
    }

    static func experts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, choice: Choice, presorted: Bool = false
    ) -> MLXArray {
        let (rows, hidden, topK) = (x.dim(0), x.dim(1), indices.dim(1))
        let pairs = rows * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)
        let (projected, invOrder) = expertsProjected(
            x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
            gateCap: gateCap, upCap: upCap, choice: choice)

        let tg = min(512, max(32, ((hidden / 8 + 31) / 32) * 32))
        let combine = launches.launch(
            Key(
                kind: 3, format: presorted ? 1 : 0, n: hidden, k: 0, experts: 0, topK: topK,
                rows: rows, tile: Tile())
        ) {
            combineKernel.prepare(
                template: [
                    ("T", x.dtype), ("N", hidden), ("TOPK", topK), ("SORTED_ASC", presorted),
                ],
                grid: (tg, rows, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [x.dtype])
        }
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        return combine([projected, flatIndices, invOrder, w]).first
            ?? MLXArray.zeros([rows, hidden], dtype: x.dtype)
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

        func activationFactors(_ gate: Float, _ up: Float) -> MLXArray? {
            let params = caps(gate, up)
            let key = UInt64(gate.bitPattern) << 32 | UInt64(up.bitPattern)
            return lock.withLock {
                if let values = activationTables[key] { return values }
                let built: MLXArray? = try? MLX.withError { box in
                    let outs = activationTableKernel(
                        [params], grid: (131_072, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[131_072]], outputDTypes: [.float32])
                    try box.check()
                    guard let values = outs.first else { return nil }
                    eval(values)
                    try box.check()
                    return values
                }
                guard let values = built else { return nil }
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
    /// (expert, first, count, 0) row per tile of at most BM pairs in 4-bucket
    /// heavy-first LPT order (>64, 33..64, 17..32, 1..16), expert -1 past the last.
    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv"], source: planSource)

    /// `planKernel` plus `tiles2`: the same expert runs (same `order`) cut at BM2 pairs,
    /// in the same 4-bucket heavy-first LPT order.
    static let planDualKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan_dual", inputNames: ["idx"],
        outputNames: ["tiles", "order", "inv", "tiles2"], source: planSource,
        header: "#define INKLING2_PLAN_DUAL 1\n")

    static let planSource = #"""
threadgroup atomic_int counts[E];
threadgroup int ntiles;
#ifdef INKLING2_PLAN_DUAL
threadgroup int ntiles2;
#endif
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
    int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
        tot[j] = c;
        pairs += c;
        for (int q = 0; q * BM < c; q++) {
            const int cnt = min(BM, c - q * BM);
            if (cnt > 64) b0++;
            else if (cnt > 32) b1++;
            else if (cnt > 16) b2++;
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
#ifdef INKLING2_PLAN_DUAL
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int j = 0; j < EPL; j++) {
        for (int q = 0; q * BM2 < tot[j]; q++) {
            const int cnt = min(BM2, tot[j] - q * BM2);
            if (cnt > 64) c0++;
            else if (cnt > 32) c1++;
            else if (cnt > 16) c2++;
            else c3++;
        }
    }
    const int q0 = simd_prefix_exclusive_sum(c0);
    const int q1 = simd_prefix_exclusive_sum(c1);
    const int q2 = simd_prefix_exclusive_sum(c2);
    const int q3 = simd_prefix_exclusive_sum(c3);
    const int u0 = simd_broadcast(q0 + c0, 31);
    const int u1 = simd_broadcast(q1 + c1, 31);
    const int u2 = simd_broadcast(q2 + c2, 31);
    const int u3 = simd_broadcast(q3 + c3, 31);
    int k0 = q0;
    int k1 = u0 + q1;
    int k2 = u0 + u1 + q2;
    int k3 = u0 + u1 + u2 + q3;
#endif
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        if (x < E) {
            atomic_store_explicit(&counts[x], at, memory_order_relaxed);
            for (int q = 0; q * BM < tot[j]; q++) {
                const int cnt = min(BM, tot[j] - q * BM);
                int dst;
                if (cnt > 64) dst = i0++;
                else if (cnt > 32) dst = i1++;
                else if (cnt > 16) dst = i2++;
                else dst = i3++;
                *reinterpret_cast<device int4*>(tiles + dst * 4) =
                    int4(x, at + q * BM, cnt, 0);
            }
#ifdef INKLING2_PLAN_DUAL
            for (int q = 0; q * BM2 < tot[j]; q++) {
                const int cnt = min(BM2, tot[j] - q * BM2);
                int dst;
                if (cnt > 64) dst = k0++;
                else if (cnt > 32) dst = k1++;
                else if (cnt > 16) dst = k2++;
                else dst = k3++;
                *reinterpret_cast<device int4*>(tiles2 + dst * 4) =
                    int4(x, at + q * BM2, cnt, 0);
            }
#endif
            at += tot[j];
        }
    }
    if (lane == 31) ntiles = t0 + t1 + t2 + t3;
#ifdef INKLING2_PLAN_DUAL
    if (lane == 31) ntiles2 = u0 + u1 + u2 + u3;
#endif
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
#ifdef INKLING2_PLAN_DUAL
for (int row = ntiles2 + tid; row < MAXT2; row += nt) {
    *reinterpret_cast<device int4*>(tiles2 + row * 4) = int4(-1, 0, 0, 0);
}
#endif
"""#

    /// Grouped expert product on the neural accelerators, one threadgroup per
    /// (column tile, row tile), weight tiles dequantized into double-buffered
    /// threadgroup memory. UP: rows are token rows read by index, epilogue is
    /// the softcapped SwiGLU on interleaved gate/up columns, written in plan
    /// order `[P, N/2]`. Down: rows in plan order, each pair's row written at
    /// the pair's index `[P, N]`.
    static let gemmKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps"], outputNames: ["out"],
        source: gemmSource,
        header: header + "\n" + activationHeader)

    static let gemmSource = gemmMain + "\n" + gemmEpilogue

    static let gemmMain = #"""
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
threadgroup T ws[2 * BN * LDW];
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
const int ws_off = wrow * LDW + wc * moe::unit_values<FMT>();
if constexpr (EXACT1) {
    moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
    moe::store_one<T, FMT>(ws + ws_off, u[0]);
} else {
    moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int wp_sg = (sn * SN + fc.y) * LDW + fc.x;
for (int kb = 0; kb < KB; kb++) {
    const threadgroup T* cur = ws + (kb & 1) * (BN * LDW);
    threadgroup T* nxt = ws + ((kb + 1) & 1) * (BN * LDW);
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
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    const threadgroup T* wp = cur + wp_sg + t * 16 * LDW + kk;
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; h++) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> p = *(const threadgroup vec<T, 4>*)(wp + i * 8 * LDW + h * 16);
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) b[t][h][i * 4 + j] = p[j];
                        }
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; h++) {
                    moe::mma<T, RELAX>(acc[0][0], acc[0][1], a[h], b[0][h], b[1][h]);
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; h++) {
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t += 2) {
                        vec<T, 8> b0, b1;
                        const threadgroup T* wp0 = cur + wp_sg + t * 16 * LDW + kk + h * 16;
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
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t += 2) {
                vec<T, 8> b0, b1;
                const threadgroup T* wp0 = cur + wp_sg + t * 16 * LDW + kk;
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
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TN; t += 2) {
                    vec<T, 8> b0, b1;
                    const threadgroup T* wp0 = cur + wp_sg + t * 16 * LDW + kk;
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
        if constexpr (EXACT1) moe::store_one<T, FMT>(nxt + ws_off, u[0]);
        else moe::store<T, FMT, BN, BK, LDW, NT, UPT>(nxt, u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""#

    /// Shared by the staged and direct GEMMs: global scale, activation, BF16 stores.
    static let gemmEpilogue = #"""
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
"""#

    /// Grouped GEMM with no threadgroup weights: each lane loads the raw NVFP4/MXFP8
    /// bytes of its own MMA fragments (two K blocks ahead in registers), decodes them
    /// with the staged kernel's helpers, and runs the same MMAs in the same K order,
    /// so every output bit matches `gemmKernel`. 4 simdgroups x 32 columns, BK = 64.
    static let gemmDirectKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm_direct",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps"], outputNames: ["out"],
        source: gemmDirectMain + "\n" + gemmEpilogue,
        header: header + "\n" + activationHeader)

    static let gemmDirectMain = #"""
constexpr int BK = 64;
constexpr int SN = 32;
constexpr int TN = 2;
constexpr int TM = BM / 16;
constexpr int ROW_STRIDE = 16;
constexpr int KB = K / BK;
static_assert((FMT == 1 || FMT == 2) && (BM == 32 || BM == 64) && K % BK == 0 && N % 128 == 0,
              "direct GEMM: NVFP4 or MXFP8, BM 32 or 64");
const uint lane = thread_index_in_simdgroup;
const int sn = int(simdgroup_index_in_threadgroup);
const int item = int(threadgroup_position_in_grid.y);
const int4 tmeta = *reinterpret_cast<const device int4*>(tiles + item * 4);
const int expert = tmeta.x;
if (expert < 0) return;
const int start = tmeta.y;
const int count = tmeta.z;
const int n0 = int(threadgroup_position_in_grid.x) * 128;
const int r0 = 0;
const int vf = min(TM, (count + ROW_STRIDE - 1) / ROW_STRIDE);
const short2 fc = moe::coord(lane);
// Rows past `count` read the tile's first row; their results are never stored.
const device T* xbase = x + fc.x;
uint aoff[TM * 2];
vec<float, 8> acc[TM][TN];
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; f++) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; i++) {
        const int r = f * ROW_STRIDE + fc.y + i * 8;
        const int rr = r < count ? r : 0;
        const int src = UP ? order[start + rr] / TOPK : start + rr;
        aoff[f * 2 + i] = uint(src) * uint(K);
    }
    acc[f][0] = 0.0f;
    acc[f][1] = 0.0f;
}
// The lane's weight rows n0 + 32 sn + fm + {0, 8, 16, 24}.
const size_t grow = size_t(expert) * N + size_t(n0 + sn * SN + fc.y);
const device uchar* wr = (const device uchar*)w + grow * size_t(FMT == 1 ? K / 2 : K)
    + size_t(FMT == 1 ? 8u * (lane & 1u) + 4u * ((lane >> 3) & 1u) : uint(fc.x));
const device uchar* sr = sc + grow * size_t(FMT == 1 ? K / 16 : K / 32);
moe::draw_t<FMT> ra, rb;
moe::dfetch<FMT, K>(ra, wr, sr, 0);
if (KB > 1) moe::dfetch<FMT, K>(rb, wr, sr, 1);
// Decode block kb, refill its registers with block kb + 2, then multiply in ascending K.
auto step = [&](thread moe::draw_t<FMT>& raw, int kb) {
    vec<T, 8> b[8];
    moe::ddequant<T, FMT>(raw, b, lane);
    if (kb + 2 < KB) moe::dfetch<FMT, K>(raw, wr, sr, kb + 2);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 4; q++) {
        const uint k0 = uint(kb * BK + q * 16);
        _Pragma("clang loop unroll(full)")
        for (int f = 0; f < TM; f++) {
            if (f < vf) {
                vec<T, 8> a;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(xbase + aoff[f * 2 + i] + k0);
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) a[i * 4 + j] = v[j];
                }
                moe::mma<T, RELAX>(acc[f][0], acc[f][1], a, b[q * 2], b[q * 2 + 1]);
            }
        }
    }
};
for (int kb = 0; kb < KB; kb += 2) {
    step(ra, kb);
    if (kb + 1 < KB) step(rb, kb + 1);
}
"""#

    /// `gemmKernel` for NVFP4 banks with psc5 scales: the `EXACT1` fetch decodes each
    /// unit's scale byte from its row's 5-bit words (raw bytes for a `0xFF` row base),
    /// so the weight tiles and every output bit match `gemmKernel`. Nil (psc5 prefill
    /// off) if the staged source no longer has the patched lines.
    static let gemmPackedKernel: MLXFast.MLXFastKernel? = {
        var source = gemmSource
        for (old, new) in [
            (
                """
                const device uchar* scp_base = FMT == 1 ? (sc + grow1 * (K / 16) + size_t(wc))
                    : (FMT == 2 ? (sc + grow1 * (K / 32) + size_t((wc * 16) / 32)) : sc);
                """,
                """
                static_assert(FMT == 1, "psc5 prefill reads NVFP4 banks only");
                const device uint* ps_row = psc + grow1 * size_t((K / 32 + 2) / 3);
                const uint rBase = uint(pscBase[grow1]);
                """
            ),
            (
                "    moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);",
                "    ink2_psc::fetch_at<BK, N, K>(u[0], wp_base, ps_row, rBase, sc, expert, n0 + wrow, wc, 0);"
            ),
            (
                "if constexpr (EXACT1) moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, kb + 1);",
                "if constexpr (EXACT1) ink2_psc::fetch_at<BK, N, K>(u[0], wp_base, ps_row, rBase, sc, expert, n0 + wrow, wc, kb + 1);"
            ),
        ] {
            guard source.components(separatedBy: old).count == 2 else { return nil }
            source = source.replacingOccurrences(of: old, with: new)
        }
        return MLXFast.metalKernel(
            name: "inkling2_moe_prefill_gemm_psc5",
            inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps", "psc", "pscBase"],
            outputNames: ["out"], source: source,
            header: header + "\n" + activationHeader + Inkling2PackedScales.decodeSingleHelper + packedHeader)
    }()

    static let packedHeader = #"""

namespace ink2_psc {
using namespace metal;

// NVFP4 unit `wc` of K block `kb`: scale byte `unit & 1` of superblock `unit >> 1`.
template <int BK, int N, int K>
inline void fetch_at(thread moe::wunit_t<1>& u, const device uchar* wp, const device uint* psrow, uint base,
                     const device uchar* sc, int expert, int row, int wc, int kb) {
    u.d = *(const device uint2*)(wp + size_t(kb * (BK / 2)));
    const uint unit = uint(kb * (BK / 16) + wc);
    if (__builtin_expect(base != 255u, 1)) {
        u.s = ink2e_decode_packed5_single(psrow, base, unit >> 1, unit & 1u);
    } else {
        u.s = sc[(size_t(expert) * N + size_t(row)) * (K / 16) + size_t(unit)];
    }
}
}  // namespace ink2_psc

"""#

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

// Exact dequant shared by the staged and direct GEMMs (bit-identical weights).
// NVFP4 E4M3 block scale times 2^22 (undoes e2m1_pair's 2^-14 and the half bias).
inline float dq_nvfp4_scale(uint sb) {
    return float(as_type<half>(ushort(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8)))) * 4194304.0f;
}

// Four E2M1 nibbles per 16-bit half of t (k ascending); half h times s[h], as BF16 bits.
inline void dq_nvfp4_x2(uint t, float2 s, thread uint2& lo, thread uint2& hi) {
    const float2 a0 = e2m1_pair(t) * s;
    const float2 a1 = e2m1_pair(t >> 4) * s;
    const float2 a2 = e2m1_pair(t >> 8) * s;
    const float2 a3 = e2m1_pair(t >> 12) * s;
    lo = uint2(pack2(a0.x, a1.x), pack2(a2.x, a3.x));
    hi = uint2(pack2(a0.y, a1.y), pack2(a2.y, a3.y));
}

// MXFP8 E8M0 scale as (pre, s). Keep `(v * pre) * s`: pre * s overflows for sb >= 247.
inline float2 dq_mxfp8_scale(uint sb) {
    return sb < 247u ? float2(1.0f, as_type<float>((sb + 8u) << 23)) : float2(256.0f, as_type<float>(sb << 23));
}

// Four E4M3 bytes of w (k ascending) as two T pairs.
template <typename T>
inline uint2 dq_mxfp8_x4(uint w, float2 ps) {
    const float2 a0 = (e4m3_pair(w) * ps.x) * ps.y;
    const float2 a1 = (e4m3_pair(w >> 8) * ps.x) * ps.y;
    return uint2(as_type<uint>(vec<T, 2>(static_cast<T>(a0.x), static_cast<T>(a1.x))),
                 as_type<uint>(vec<T, 2>(static_cast<T>(a0.y), static_cast<T>(a1.y))));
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
inline void store_one(threadgroup T* dst_t, thread const wunit_t<FMT>& u) {
    threadgroup uint4* dst = (threadgroup uint4*)dst_t;
    if constexpr (FMT == 1) {
        const float s14 = dq_nvfp4_scale(u.s);
        uint2 lo, hi;
        dq_nvfp4_x2(u.d.x, float2(s14), lo, hi);
        dst[0] = uint4(lo, hi);
        dq_nvfp4_x2(u.d.y, float2(s14), lo, hi);
        dst[1] = uint4(lo, hi);
    } else if constexpr (FMT == 2) {
        const float2 ps = dq_mxfp8_scale(u.s);
        dst[0] = uint4(dq_mxfp8_x4<T>(u.d.x, ps), dq_mxfp8_x4<T>(u.d.y, ps));
        dst[1] = uint4(dq_mxfp8_x4<T>(u.d.z, ps), dq_mxfp8_x4<T>(u.d.w, ps));
    } else {
        dst[0] = u.d;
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
        store_one<T, FMT>(ws + row * LDW + c * unit_values<FMT>(), u[j]);
    }
}

// Direct GEMM: raw bytes of one K block (64) for the lane's rows (t, i) = n0 + 32 sn + fm
// + 16 t + 8 i. NVFP4: [t][i][sub-block pair] uint (see ddequant) + 4 E4M3 scales;
// MXFP8: [t][i][sub-block] 4 bytes at k = 16 q + fn + 2 E8M0 scales.
template <int FMT> struct draw_t { uint w[2][2][4]; uint s[2][2]; };
template <> struct draw_t<1> { uint w[2][2][2]; uint s[2][2]; };

template <int FMT, int K>
inline void dfetch(thread draw_t<FMT>& r, const device uchar* wr, const device uchar* sr, int kb) {
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 2; t++) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; i++) {
            const int ro = 16 * t + 8 * i;
            if constexpr (FMT == 1) {
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < 2; p++) r.w[t][i][p] = *(const device uint*)(wr + ro * (K / 2) + kb * 32 + p * 16);
                r.s[t][i] = *(const device uint*)(sr + ro * (K / 16) + kb * 4);
            } else {
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < 4; q++) r.w[t][i][q] = *(const device uint*)(wr + ro * K + kb * 64 + q * 16);
                r.s[t][i] = *(const device ushort*)(sr + ro * (K / 32) + kb * 2);
            }
        }
    }
}

// One K block to B fragments: b[2 q + t] = rows (t, i = 0, 1) x k = 16 q + fn .. fn + 3.
// NVFP4: lane (b3, b0) loaded k 8 b3 .. 8 b3 + 7 of sub-block 2 p + b0; one xor-1 shuffle
// gives each lane its fn nibbles of sub-block 2 p (low half) and 2 p + 1 (high half).
template <typename T, int FMT>
inline void ddequant(thread const draw_t<FMT>& r, thread vec<T, 8>* b, uint lane) {
    uint2 h[4][2][2];
    if constexpr (FMT == 1) {
        const bool odd = (lane & 1u) != 0u;
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < 2; t++) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++) {
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < 2; p++) {
                    const uint u = r.w[t][i][p];
                    const uint got = simd_shuffle_xor(odd ? (u & 0xFFFFu) : (u >> 16), ushort(1));
                    const uint piece = odd ? ((u & 0xFFFF0000u) | got) : ((u & 0xFFFFu) | (got << 16));
                    const uint sw = r.s[t][i] >> (16 * p);
                    dq_nvfp4_x2(piece, float2(dq_nvfp4_scale(sw & 0xFFu), dq_nvfp4_scale((sw >> 8) & 0xFFu)),
                                h[2 * p][t][i], h[2 * p + 1][t][i]);
                }
            }
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < 2; t++) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++) {
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < 4; q++) {
                    h[q][t][i] = dq_mxfp8_x4<T>(r.w[t][i][q], dq_mxfp8_scale((r.s[t][i] >> (8 * (q >> 1))) & 0xFFu));
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 4; q++) {
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < 2; t++) b[q * 2 + t] = as_type<vec<T, 8>>(uint4(h[q][t][0], h[q][t][1]));
    }
}
}  // namespace moe

"""#
}
