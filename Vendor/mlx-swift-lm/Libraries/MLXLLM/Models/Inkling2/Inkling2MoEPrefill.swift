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
    /// `DARKBLOOM_INKLING2_MOE_PREFILL=0` keeps the sorted `gather_qmm` route.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_V2=0` keeps the stock double-buffered GEMM kernel.
    static let v2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_ASTAGE=0` disables threadgroup A-staging in V2.
    static let aStageEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_ASTAGE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_MOE_PREFILL_HEAVY_FIRST=0` keeps ascending expert tile order.
    static let heavyFirstEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_HEAVY_FIRST"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// The kernels need the M5 neural accelerators.
    static var active: Bool {
        (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Threadgroup tile of the grouped GEMMs.
    struct Tile: Hashable, Sendable {
        /// Pairs of one expert per tile (64 matches L=512 average pairs/expert, halving acc registers vs 128).
        var rows = 64
        /// Output columns per tile.
        var columns = 64
        /// K per weight tile.
        var depth = 64
        /// Simdgroups along the rows and the columns.
        var rowGroups = 4
        var columnGroups = 2
        /// Padding of each weight-tile row in threadgroup memory (elements).
        var padding = 16

        var threads: Int { 32 * rowGroups * columnGroups }

        var valid: Bool {
            rows % (16 * rowGroups) == 0 && columns % (32 * columnGroups) == 0
                && depth % 32 == 0 && depth >= 32 && padding % 8 == 0
                && threads <= 1024 && 2 * columns * (depth + padding) * 2 <= 32 * 1024
        }

        /// Whether single-buffered weight + activation tiles and row map fit in 32 KB TG memory.
        var aStageFits: Bool {
            (rows + columns) * (depth + padding) * 2 + rows * 4 <= 32 * 1024
        }
    }

    /// V2 default tile: 128 threads/TG (2x2 simdgroups, interleaved rows), PAD=8 (18.7 KB TG mem).
    static let v2DefaultTile = Tile(
        rows: 64, columns: 64, depth: 64, rowGroups: 2, columnGroups: 2, padding: 8)

    /// Bench and test hook: overrides `defaultTile` for the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    /// Load-time bit-checked autotuned tiles per expert format & phase (nil = use `defaultTile`).
    /// Ignored if `DARKBLOOM_INKLING2_MOE_PREFILL_TILE` is explicitly set in the environment.
    nonisolated(unsafe) static var nvfp4AutotunedTile: Tile? = nil
    nonisolated(unsafe) static var nvfp4DownAutotunedTile: Tile? = nil
    nonisolated(unsafe) static var mxfp8AutotunedTile: Tile? = nil
    nonisolated(unsafe) static var mxfp8DownAutotunedTile: Tile? = nil

    static let hasEnvironmentTile: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_TILE"] != nil

    /// The tuned tile, or `DARKBLOOM_INKLING2_MOE_PREFILL_TILE` =
    /// `rows,columns,depth,rowGroups,columnGroups,padding` when it is valid.
    static let defaultTile: Tile = {
        let fallback = v2Enabled ? v2DefaultTile : Tile()
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_TILE"]
        let v = raw?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count == 6 else { return fallback }
        let tile = Tile(
            rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
            padding: v[5])
        return tile.valid ? tile : fallback
    }()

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

    /// `Inkling2SparseMoE` for a prefill call: the module's router, then the
    /// grouped kernels. Nil when the kernels are off or do not cover the call.
    static func sparseMoE(_ moe: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray? {
        guard active, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let shape = x.shape
        let flat = x.reshaped(-1, shape.last!)
        let tunedTile: Tile? =
            hasEnvironmentTile
            ? nil
            : (gateUp.format == .nvfp4
                ? nvfp4AutotunedTile : (gateUp.format == .mxfp8 ? mxfp8AutotunedTile : nil))
        let tunedDown: Tile? =
            hasEnvironmentTile
            ? nil
            : (down.format == .nvfp4
                ? (nvfp4DownAutotunedTile ?? nvfp4AutotunedTile)
                : (down.format == .mxfp8 ? (mxfp8DownAutotunedTile ?? mxfp8AutotunedTile) : nil))
        let tile = tileOverride ?? tunedTile ?? defaultTile
        let downTile = tileOverride ?? tunedDown ?? tile
        guard
            covers(
                rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
                gateUp: gateUp, down: down, tile: tile),
            downTile == tile
                || covers(
                    rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
                    gateUp: gateUp, down: down, tile: downTile)
        else { return nil }
        let (indices, weights) = moe.router(flat)
        Inkling2Diagnostics.section?("router", [indices, weights])
        return experts(
            flat, indices: indices, weights: weights, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile, downTile: downTile
        ).reshaped(shape)
    }

    /// Fused prefill `Inkling2SparseMoE` + `postMLPConvolution` + FP32 residual + next conv state.
    /// Eliminates the `[B, L, H]` BF16 intermediate `routed` DRAM round-trip and 48 prefill dispatches
    /// while reproducing `combineKernel` -> `Inkling2StageFusion.convolutionKernel` bit-for-bit.
    static func sparseMoEWithPostMLP(
        _ moe: Inkling2SparseMoE, _ x: MLXArray, _ conv: Inkling2ShortConvolution,
        residual: MLXArray, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (output: MLXArray, next: MLXArray)? {
        guard active, Inkling2StageFusion.active, x.ndim == 3,
            x.dtype == .bfloat16, residual.shape == x.shape, residual.dtype == .float32,
            dtype == .bfloat16,
            let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let (b, l, hidden) = (x.dim(0), x.dim(1), x.dim(2))
        let kConv = conv.kernel
        guard b > 0, l > 0, kConv >= 2, kConv <= 8, conv.weight.size == hidden * kConv,
            hidden % 4 == 0
        else { return nil }
        if let engineState = state as? Inkling2EngineStepState, engineState.capturesPositions {
            return nil
        }
        let flat = x.reshaped(b * l, hidden)
        let tunedTile: Tile? =
            hasEnvironmentTile
            ? nil
            : (gateUp.format == .nvfp4
                ? nvfp4AutotunedTile : (gateUp.format == .mxfp8 ? mxfp8AutotunedTile : nil))
        let tunedDown: Tile? =
            hasEnvironmentTile
            ? nil
            : (down.format == .nvfp4
                ? (nvfp4DownAutotunedTile ?? nvfp4AutotunedTile)
                : (down.format == .mxfp8 ? (mxfp8DownAutotunedTile ?? mxfp8AutotunedTile) : nil))
        let tile = tileOverride ?? tunedTile ?? defaultTile
        let downTile = tileOverride ?? tunedDown ?? tile
        guard
            covers(
                rows: b * l, hidden: hidden, dtype: x.dtype, topK: moe.router.topK,
                gateUp: gateUp, down: down, tile: tile),
            downTile == tile
                || covers(
                    rows: b * l, hidden: hidden, dtype: x.dtype, topK: moe.router.topK,
                    gateUp: gateUp, down: down, tile: downTile)
        else { return nil }
        let stored = state.convState(slot: slot, .postMLP)
        let prev = stored ?? MLXArray.zeros([b, kConv - 1, hidden], dtype: x.dtype)
        guard prev.shape == [b, kConv - 1, hidden], prev.dtype == x.dtype else { return nil }

        let (indices, weights) = moe.router(flat)
        Inkling2Diagnostics.section?("router", [indices, weights])
        let projected = expertsProjected(
            flat, indices: indices, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: tile, downTile: downTile)
        let topK = indices.dim(1)
        let pairs = b * l * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        let taps = conv.weight.reshaped(hidden, kConv).asType(.float32)
        let divisor = sqrt(Float(kConv + 1))
        let bt = 32
        let chunksPerRow = (l + bt - 1) / bt
        let key = Key(
            kind: 4, format: kConv, n: hidden, k: b, experts: l, topK: topK, rows: b * l,
            tile: tile)
        let launch = launches.launch(key) {
            combinePostMLPKernel.prepare(
                template: [
                    ("T", x.dtype), ("N", hidden), ("TOPK", topK), ("KCONV", kConv),
                    ("BT", bt), ("DIV", Inkling2StageFusion.bits(divisor)),
                ],
                grid: ((hidden / 4 + 63) / 64 * 64, chunksPerRow * b, 1),
                threadGroup: (64, 1, 1),
                outputShapes: [[b, l, hidden], [b, kConv - 1, hidden]],
                outputDTypes: [dtype, x.dtype])
        }
        let out = launch([
            projected, flatIndices, w, prev.reshaped(b, kConv - 1, hidden), taps,
            residual.reshaped(b, l, hidden),
        ])
        state.setConvState(slot: slot, .postMLP, out[1], input: out[0])
        return (out[0], out[1])
    }

    /// Runs gate/up + down prefill GEMMs returning `[R * topK, H]` without combine.
    static func expertsProjected(
        _ x: MLXArray, indices: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, downTile: Tile? = nil
    ) -> MLXArray {
        let dt = downTile ?? tile
        let (rows, topK) = (x.dim(0), indices.dim(1))
        let pairs = rows * topK
        let experts = gateUp.experts
        let maximumTiles = pairs / tile.rows + min(experts, pairs)
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)

        let useV2 = v2Enabled
        let useHeavyFirst = useV2 && heavyFirstEnabled
        let plan = launches.launch(
            Key(
                kind: 0, format: useHeavyFirst ? 1 : 0, n: 0, k: 0, experts: experts, topK: topK,
                rows: rows, tile: tile
            )
        ) {
            planKernel.prepare(
                template: [
                    ("E", experts), ("BM", tile.rows), ("MAXT", maximumTiles),
                    ("HEAVY_FIRST", useHeavyFirst),
                ],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maximumTiles * 4], [pairs]], outputDTypes: [.int32, .int32])
        }([flatIndices])
        Inkling2Diagnostics.section?("moe-sort", plan)

        let downPlan: [MLXArray]
        let downMaxTiles: Int
        if dt.rows == tile.rows {
            downPlan = plan
            downMaxTiles = maximumTiles
        } else {
            downMaxTiles = pairs / dt.rows + min(experts, pairs)
            downPlan = launches.launch(
                Key(
                    kind: 0, format: useHeavyFirst ? 1 : 0, n: 0, k: 0, experts: experts,
                    topK: topK, rows: rows, tile: dt)
            ) {
                planKernel.prepare(
                    template: [
                        ("E", experts), ("BM", dt.rows), ("MAXT", downMaxTiles),
                        ("HEAVY_FIRST", useHeavyFirst),
                    ],
                    grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                    outputShapes: [[downMaxTiles * 4], [pairs]], outputDTypes: [.int32, .int32])
            }([flatIndices])
        }

        func product(
            _ input: MLXArray, _ bank: Bank, up: Bool, useTile: Tile, usePlan: [MLXArray],
            maxT: Int
        ) -> MLXArray {
            let (n, k) = (bank.outputs, bank.inputs)
            if useV2 {
                let useAStage = aStageEnabled && useTile.aStageFits
                let gcBits = up ? Int(Int32(bitPattern: gateCap.bitPattern)) : 0
                let ucBits = up ? Int(Int32(bitPattern: upCap.bitPattern)) : 0
                let capKey =
                    up ? (UInt64(gateCap.bitPattern) << 32 | UInt64(upCap.bitPattern)) : 0
                let key = Key(
                    kind: up ? 11 : 12, format: bank.formatCode | (useAStage ? 8 : 0), n: n, k: k,
                    experts: experts, topK: topK, rows: rows, tile: useTile, flags: capKey)
                let launch = launches.launch(key) {
                    gemmKernelV2.prepare(
                        template: [
                            ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                            ("E", experts), ("TOPK", topK), ("BM", useTile.rows),
                            ("BN", useTile.columns), ("BK", useTile.depth),
                            ("WM", useTile.rowGroups), ("WN", useTile.columnGroups),
                            ("PAD", useTile.padding), ("RELAX", true), ("UP", up),
                            ("ASTAGE", useAStage), ("GC_BITS", gcBits), ("UC_BITS", ucBits),
                        ],
                        grid: (n / useTile.columns * useTile.threads, maxT, 1),
                        threadGroup: (useTile.threads, 1, 1),
                        outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
                }
                return launch([
                    input, usePlan[0], usePlan[1], bank.weight, bank.scales ?? constants.bytes,
                    bank.globalScale ?? constants.ones,
                ])[0]
            }
            let key = Key(
                kind: up ? 1 : 2, format: bank.formatCode, n: n, k: k, experts: experts,
                topK: topK, rows: rows, tile: useTile)
            let launch = launches.launch(key) {
                gemmKernel.prepare(
                    template: [
                        ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                        ("E", experts), ("TOPK", topK), ("BM", useTile.rows),
                        ("BN", useTile.columns), ("BK", useTile.depth),
                        ("WM", useTile.rowGroups), ("WN", useTile.columnGroups),
                        ("PAD", useTile.padding), ("RELAX", true), ("UP", up),
                    ],
                    grid: (n / useTile.columns * useTile.threads, maxT, 1),
                    threadGroup: (useTile.threads, 1, 1),
                    outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
            }
            return launch([
                input, usePlan[0], usePlan[1], bank.weight, bank.scales ?? constants.bytes,
                bank.globalScale ?? constants.ones, constants.caps(gateCap, upCap),
            ])[0]
        }

        let activated = product(x, gateUp, up: true, useTile: tile, usePlan: plan, maxT: maximumTiles)
        Inkling2Diagnostics.section?("moe-gate-up+act", [activated])
        let projected = product(
            activated, down, up: false, useTile: dt, usePlan: downPlan, maxT: downMaxTiles)
        Inkling2Diagnostics.section?("moe-down", [projected])
        return projected
    }

    /// The routed experts of `x` `[R, H]` for `indices` `[R, topK]` (distinct
    /// per row) and FP32 route `weights` `[R, topK]`; `[R, H]` in `x.dtype`.
    /// The caller checks `covers`.
    static func experts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, downTile: Tile? = nil
    ) -> MLXArray {
        let (rows, hidden, topK) = (x.dim(0), x.dim(1), indices.dim(1))
        let pairs = rows * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)
        let projected = expertsProjected(
            x, indices: indices, gateUp: gateUp, down: down,
            gateCap: gateCap, upCap: upCap, tile: tile, downTile: downTile)
        let combine = launches.launch(
            Key(kind: 3, format: 0, n: hidden, k: 0, experts: 0, topK: topK, rows: rows, tile: tile)
        ) {
            combineKernel.prepare(
                template: [("T", x.dtype), ("N", hidden), ("TOPK", topK)],
                grid: ((hidden / 4 + 63) / 64 * 64, rows, 1), threadGroup: (64, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [x.dtype])
        }
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        return combine([projected, flatIndices, w])[0]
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
        let flags: UInt64

        init(
            kind: Int, format: Int, n: Int, k: Int, experts: Int, topK: Int, rows: Int, tile: Tile,
            flags: UInt64 = 0
        ) {
            self.kind = kind
            self.format = format
            self.n = n
            self.k = k
            self.experts = experts
            self.topK = topK
            self.rows = rows
            self.tile = tile
            self.flags = flags
        }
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
        // Eight elements: smaller inputs bind in the constant address space.
        let bytes = MLXArray([UInt8](repeating: 0, count: 8))
        let ones = MLXArray([Float](repeating: 1, count: 8))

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
    }

    static let constants = Constants()

    // MARK: - Kernels

    /// One threadgroup of 1024 threads groups the pairs by expert: `order`
    /// lists the pairs by ascending expert, `tiles` has one (expert, first,
    /// count, 0) row per tile of at most BM pairs, expert -1 past the last.
    /// When `HEAVY_FIRST` is true, full tiles (`count == BM`) are emitted first,
    /// then heavy partial tiles (`count > BM/2`), then light partial tiles
    /// (`count <= BM/2`), preserving `first[]` and `order[]` exactly.
    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"], outputNames: ["tiles", "order"],
        source: #"""
            threadgroup atomic_int counts[E];
            threadgroup int first[E];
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
                int c0 = 0;
                int c1 = 0;
                int c2 = 0;
                for (int j = 0; j < EPL; j++) {
                    const int x = lane * EPL + j;
                    tot[j] = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
                    pairs += tot[j];
                    if constexpr (HEAVY_FIRST) {
                        const int full = tot[j] / BM;
                        const int rem = tot[j] - full * BM;
                        c0 += full;
                        c1 += (rem > (BM / 2)) ? 1 : 0;
                        c2 += (rem > 0 && rem <= (BM / 2)) ? 1 : 0;
                    } else {
                        c0 += (tot[j] + BM - 1) / BM;
                    }
                }
                int at = simd_prefix_exclusive_sum(pairs);
                int n0 = simd_prefix_exclusive_sum(c0);
                const int tot0 = simd_sum(c0);
                int n1 = 0;
                int n2 = 0;
                int totalTiles = tot0;
                if constexpr (HEAVY_FIRST) {
                    const int o1 = simd_prefix_exclusive_sum(c1);
                    const int tot1 = simd_sum(c1);
                    const int o2 = simd_prefix_exclusive_sum(c2);
                    const int tot2 = simd_sum(c2);
                    n1 = tot0 + o1;
                    n2 = tot0 + tot1 + o2;
                    totalTiles = tot0 + tot1 + tot2;
                }
                for (int j = 0; j < EPL; j++) {
                    const int x = lane * EPL + j;
                    if (x < E) {
                        first[x] = at;
                        if constexpr (HEAVY_FIRST) {
                            const int full = tot[j] / BM;
                            const int rem = tot[j] - full * BM;
                            for (int q = 0; q < full; q++) {
                                tiles[n0 * 4] = x;
                                tiles[n0 * 4 + 1] = at + q * BM;
                                tiles[n0 * 4 + 2] = BM;
                                tiles[n0 * 4 + 3] = 0;
                                n0++;
                            }
                            if (rem > (BM / 2)) {
                                tiles[n1 * 4] = x;
                                tiles[n1 * 4 + 1] = at + full * BM;
                                tiles[n1 * 4 + 2] = rem;
                                tiles[n1 * 4 + 3] = 0;
                                n1++;
                            } else if (rem > 0) {
                                tiles[n2 * 4] = x;
                                tiles[n2 * 4 + 1] = at + full * BM;
                                tiles[n2 * 4 + 2] = rem;
                                tiles[n2 * 4 + 3] = 0;
                                n2++;
                            }
                        } else {
                            for (int q = 0; q * BM < tot[j]; q++) {
                                tiles[n0 * 4] = x;
                                tiles[n0 * 4 + 1] = at + q * BM;
                                tiles[n0 * 4 + 2] = min(BM, tot[j] - q * BM);
                                tiles[n0 * 4 + 3] = 0;
                                n0++;
                            }
                        }
                        at += tot[j];
                    }
                }
                if (lane == 0) ntiles = totalTiles;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = tid; e < E; e += nt) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Order inside an expert is not fixed: every pair's result depends only on its own row.
            for (int i = tid; i < P; i += nt) {
                const uint e = idx[i];
                order[first[e] + atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed)] = i;
            }
            for (int row = ntiles + tid; row < MAXT; row += nt) {
                tiles[row * 4] = -1;
                tiles[row * 4 + 1] = 0;
                tiles[row * 4 + 2] = 0;
                tiles[row * 4 + 3] = 0;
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
            constexpr int UPT = (BN * BK / moe::unit_values<FMT>() + NT - 1) / NT;
            constexpr int KB = K / BK;
            threadgroup T ws[2 * BN * LDW];
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_index_in_threadgroup;
            const int item = int(threadgroup_position_in_grid.y);
            const int expert = tiles[item * 4];
            if (expert < 0) return;
            const int start = tiles[item * 4 + 1];
            const int count = tiles[item * 4 + 2];
            const int n0 = int(threadgroup_position_in_grid.x) * BN;
            const int sm = int(sg) / WN;
            const int sn = int(sg) % WN;
            const int r0 = sm * SM;
            const int vf = clamp((count - r0 + 15) / 16, 0, TM);
            const short2 fc = moe::coord(lane);
            // Rows past `count` read the tile's first row; their results are never stored.
            const device T* arow[TM * 2];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const int r = r0 + f * 16 + fc.y + i * 8;
                    const int rr = r < count ? r : 0;
                    const int src = UP ? order[start + rr] / TOPK : start + rr;
                    arow[f * 2 + i] = x + size_t(src) * K + fc.x;
                }
            }
            vec<float, 8> acc[TM][TN];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TN; t++) acc[f][t] = 0.0f;
            }
            const device uchar* wb = (const device uchar*)w;
            moe::wunit u[UPT];
            moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
            moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kb = 0; kb < KB; kb++) {
                const threadgroup T* cur = ws + (kb & 1) * (BN * LDW);
                threadgroup T* nxt = ws + ((kb + 1) & 1) * (BN * LDW);
                const bool more = kb + 1 < KB;
                if (more) moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, (kb + 1) * BK, tid);
                const int k0 = kb * BK;
                // Full tiles skip the per-fragment checks; partial tiles skip empty fragments.
                if (vf == TM) {
                    _Pragma("clang loop unroll(disable)")
                    for (int kk = 0; kk < BK; kk += 32) {
                        volatile int compiler_barrier;
                        vec<T, 8> a[TM][2];
                        vec<T, 8> b[TN][2];
                        _Pragma("clang loop unroll(full)")
                        for (int f = 0; f < TM; f++) {
                            {
                                _Pragma("clang loop unroll(full)")
                                for (int h = 0; h < 2; h++) {
                                    _Pragma("clang loop unroll(full)")
                                    for (int i = 0; i < 2; i++) {
                                        const vec<T, 4> v = *(const device vec<T, 4>*)(arow[f * 2 + i] + k0 + kk + h * 16);
                                        _Pragma("clang loop unroll(full)")
                                        for (int j = 0; j < 4; j++) a[f][h][i * 4 + j] = v[j];
                                    }
                                }
                            }
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TN; t++) {
                            const threadgroup T* wp = cur + (sn * SN + t * 16 + fc.y) * LDW + kk + fc.x;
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
                        for (int f = 0; f < TM; f++) {
                            {
                                _Pragma("clang loop unroll(full)")
                                for (int t = 0; t < TN; t += 2) {
                                    _Pragma("clang loop unroll(full)")
                                    for (int h = 0; h < 2; h++) {
                                        moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f][h], b[t][h], b[t + 1][h]);
                                    }
                                }
                            }
                        }
                        (void)compiler_barrier;
                    }
                } else if (vf > 0) {
                    _Pragma("clang loop unroll(disable)")
                    for (int kk = 0; kk < BK; kk += 32) {
                        volatile int compiler_barrier;
                        vec<T, 8> a[TM][2];
                        vec<T, 8> b[TN][2];
                        _Pragma("clang loop unroll(full)")
                        for (int f = 0; f < TM; f++) {
                            if (f < vf) {
                                _Pragma("clang loop unroll(full)")
                                for (int h = 0; h < 2; h++) {
                                    _Pragma("clang loop unroll(full)")
                                    for (int i = 0; i < 2; i++) {
                                        const vec<T, 4> v = *(const device vec<T, 4>*)(arow[f * 2 + i] + k0 + kk + h * 16);
                                        _Pragma("clang loop unroll(full)")
                                        for (int j = 0; j < 4; j++) a[f][h][i * 4 + j] = v[j];
                                    }
                                }
                            }
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TN; t++) {
                            const threadgroup T* wp = cur + (sn * SN + t * 16 + fc.y) * LDW + kk + fc.x;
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
                        for (int f = 0; f < TM; f++) {
                            if (f < vf) {
                                _Pragma("clang loop unroll(full)")
                                for (int t = 0; t < TN; t += 2) {
                                    _Pragma("clang loop unroll(full)")
                                    for (int h = 0; h < 2; h++) {
                                        moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f][h], b[t][h], b[t + 1][h]);
                                    }
                                }
                            }
                        }
                        (void)compiler_barrier;
                    }
                }
                if (more) {
                    moe::store<T, FMT, BN, BK, LDW, NT, UPT>(nxt, u, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                if (f >= vf) continue;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const int r = r0 + f * 16 + fc.y + i * 8;
                    if (r >= count) continue;
                    if (UP) {
                        device T* orow = out + size_t(start + r) * (N / 2);
                        const float gc = caps[0];
                        const float uc = caps[1];
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TN; t++) {
                            const int n = n0 + sn * SN + t * 16 + fc.x;
                            const float g0 = float(static_cast<T>(acc[f][t][i * 4 + 0] * inv));
                            const float u0 = float(static_cast<T>(acc[f][t][i * 4 + 1] * inv));
                            const float g1 = float(static_cast<T>(acc[f][t][i * 4 + 2] * inv));
                            const float u1 = float(static_cast<T>(acc[f][t][i * 4 + 3] * inv));
                            vec<T, 2> o;
                            o[0] = static_cast<T>(moe::act(g0, u0, gc, uc));
                            o[1] = static_cast<T>(moe::act(g1, u1, gc, uc));
                            *(device vec<T, 2>*)(orow + n / 2) = o;
                        }
                    } else {
                        device T* orow = out + size_t(order[start + r]) * N;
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
        header: header)

    /// Grouped expert product V2 on the neural accelerators (0-ULP bit-identical to `gemmKernel`):
    /// - Persistent cooperative destination tensors (`tc`) kept in NAX accumulators across all K.
    /// - Single-buffered `ws` + cooperatively staged `as` (`ASTAGE=true`, coalesced `uint4` loads
    ///   with register prefetch overlapped against MMA; zero redundant device reads across WN).
    /// - Interleaved row-fragment assignment (`rBase = (f * WM + sm) * 16`) for 100% SG utilization
    ///   at both 32 and 64 pairs/expert with `WM=2, WN=2` (128 threads/TG).
    /// - Compile-time `GC_BITS`/`UC_BITS` softcap constants (no `caps` buffer or lock).
    static let gemmKernelV2 = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm_v2",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs"], outputNames: ["out"],
        source: #"""
            constexpr int NSG = WM * WN;
            constexpr int NT = NSG * 32;
            constexpr int SM = BM / WM;
            constexpr int SN = BN / WN;
            constexpr int TM = SM / 16;
            constexpr int TN = SN / 16;
            constexpr int TNP = TN / 2;
            constexpr int LDW = BK + PAD;
            constexpr int LDA = BK + PAD;
            constexpr int UPT = (BN * BK / moe::unit_values<FMT>() + NT - 1) / NT;
            constexpr int A_UPR = BK / 8;
            constexpr int A_TOTAL = BM * A_UPR;
            constexpr int A_UPT = (A_TOTAL + NT - 1) / NT;
            constexpr bool A_PREFETCH = ASTAGE && (A_UPT <= 4);
            constexpr int KB = K / BK;
            constexpr int AS_SIZE = ASTAGE ? (BM * LDA) : 1;
            constexpr int SR_SIZE = (ASTAGE && UP) ? BM : 1;
            threadgroup T ws[BN * LDW];
            threadgroup T as[AS_SIZE];
            threadgroup int srcRow[SR_SIZE];
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_index_in_threadgroup;
            const int item = int(threadgroup_position_in_grid.y);
            const int expert = tiles[item * 4];
            if (expert < 0) return;
            const int start = tiles[item * 4 + 1];
            const int count = tiles[item * 4 + 2];
            const int n0 = int(threadgroup_position_in_grid.x) * BN;
            const int sm = int(sg) / WN;
            const int sn = int(sg) % WN;
            const int remRows = count - sm * 16;
            const int vf = remRows > 0 ? min(TM, (remRows + WM * 16 - 1) / (WM * 16)) : 0;
            const short2 fc = moe::coord(lane);

            // Start initial weight fetch early to overlap with source-row table setup.
            const device uchar* wb = (const device uchar*)w;
            moe::wunit u[UPT];
            moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);

            if constexpr (ASTAGE && UP) {
                for (int r = int(tid); r < count; r += NT) {
                    srcRow[r] = order[start + r] / TOPK;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Precompute per-fragment row addresses (TG offsets when ASTAGE, device ptrs otherwise).
            int aOff[ASTAGE ? (TM * 2) : 1];
            const device T* arow[ASTAGE ? 1 : (TM * 2)];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                const int rBase = (f * WM + sm) * 16;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const int r = rBase + fc.y + i * 8;
                    const int rr = r < count ? r : 0;
                    if constexpr (ASTAGE) {
                        aOff[f * 2 + i] = rr * LDA + fc.x;
                    } else {
                        const int src = UP ? order[start + rr] / TOPK : start + rr;
                        arow[f * 2 + i] = x + size_t(src) * K + fc.x;
                    }
                }
            }

            // Persistent cooperative accumulators across the full K reduction (exact 16x32x16 NAX order).
            // Metal cooperative_tensor is a non-constant-size register type (cannot live in C arrays),
            // so hot TNP==1 geometries (TM=1, 2, 4) hold individual persistent tc locals directly.
            constexpr auto mmaDesc = mpp::tensor_ops::matmul2d_descriptor(
                16, 32, 16, false, true, RELAX,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<mmaDesc, metal::execution_simdgroup> mmaOp;
            using TA = decltype(mmaOp.template get_left_input_cooperative_tensor<T, T, float>());
            using TB = decltype(mmaOp.template get_right_input_cooperative_tensor<T, T, float>());

            uint4 au[A_PREFETCH ? A_UPT : 1];
            if constexpr (A_PREFETCH) {
                moe::fetchA<T, UP, K, BM, BK, NT, A_UPT>(au, x, srcRow, start, count, 0, tid);
            }
            moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
            if constexpr (A_PREFETCH) {
                moe::storeA<T, BM, BK, LDA, NT, A_UPT>(as, au, count, tid);
            } else if constexpr (ASTAGE) {
                moe::copyA<T, UP, K, BM, BK, LDA, NT, A_UPT>(as, x, srcRow, start, count, 0, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup T* wbBase = ws + (sn * SN + fc.y) * LDW + fc.x;
            const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;

            if constexpr (TNP == 1 && (TM == 1 || TM == 2 || TM == 4)) {
                auto tc0 = mmaOp.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<TA>, metal::remove_addrspace_t<TB>, float>();
                auto tc1 = mmaOp.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<TA>, metal::remove_addrspace_t<TB>, float>();
                auto tc2 = mmaOp.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<TA>, metal::remove_addrspace_t<TB>, float>();
                auto tc3 = mmaOp.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<TA>, metal::remove_addrspace_t<TB>, float>();
                moe::zero_tc(tc0);
                if constexpr (TM >= 2) moe::zero_tc(tc1);
                if constexpr (TM >= 4) { moe::zero_tc(tc2); moe::zero_tc(tc3); }

                for (int kb = 0; kb < KB; kb++) {
                    const bool more = kb + 1 < KB;
                    const int kNext = (kb + 1) * BK;
                    if (more) {
                        moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, kNext, tid);
                        if constexpr (A_PREFETCH) {
                            moe::fetchA<T, UP, K, BM, BK, NT, A_UPT>(au, x, srcRow, start, count, kNext, tid);
                        }
                    }
                    const int k0 = kb * BK;
                    if (vf == TM) {
                        _Pragma("clang loop unroll(disable)")
                        for (int kk = 0; kk < BK; kk += 16) {
                            auto tb = mmaOp.template get_right_input_cooperative_tensor<T, T, float>();
                            moe::load_tb<T, LDW>(tb, wbBase + kk);
                            moe::mma_frag<T, ASTAGE, 0>(mmaOp, tb, tc0, as, aOff, arow, k0, kk);
                            if constexpr (TM >= 2) {
                                moe::mma_frag<T, ASTAGE, 1>(mmaOp, tb, tc1, as, aOff, arow, k0, kk);
                            }
                            if constexpr (TM >= 4) {
                                moe::mma_frag<T, ASTAGE, 2>(mmaOp, tb, tc2, as, aOff, arow, k0, kk);
                                moe::mma_frag<T, ASTAGE, 3>(mmaOp, tb, tc3, as, aOff, arow, k0, kk);
                            }
                        }
                    } else if (vf > 0) {
                        _Pragma("clang loop unroll(disable)")
                        for (int kk = 0; kk < BK; kk += 16) {
                            auto tb = mmaOp.template get_right_input_cooperative_tensor<T, T, float>();
                            moe::load_tb<T, LDW>(tb, wbBase + kk);
                            moe::mma_frag<T, ASTAGE, 0>(mmaOp, tb, tc0, as, aOff, arow, k0, kk);
                            if constexpr (TM >= 2) {
                                if (vf > 1) moe::mma_frag<T, ASTAGE, 1>(mmaOp, tb, tc1, as, aOff, arow, k0, kk);
                            }
                            if constexpr (TM >= 4) {
                                if (vf > 2) moe::mma_frag<T, ASTAGE, 2>(mmaOp, tb, tc2, as, aOff, arow, k0, kk);
                                if (vf > 3) moe::mma_frag<T, ASTAGE, 3>(mmaOp, tb, tc3, as, aOff, arow, k0, kk);
                            }
                        }
                    }
                    if (more) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
                        if constexpr (A_PREFETCH) {
                            moe::storeA<T, BM, BK, LDA, NT, A_UPT>(as, au, count, tid);
                        } else if constexpr (ASTAGE) {
                            moe::copyA<T, UP, K, BM, BK, LDA, NT, A_UPT>(as, x, srcRow, start, count, kNext, tid);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                const int nBase = n0 + sn * SN;
                if (vf > 0) moe::epilogue_tc<T, UP, N, GC_BITS, UC_BITS>(tc0, out, order, start, count, (0 * WM + sm) * 16, nBase, fc, inv);
                if constexpr (TM >= 2) {
                    if (vf > 1) moe::epilogue_tc<T, UP, N, GC_BITS, UC_BITS>(tc1, out, order, start, count, (1 * WM + sm) * 16, nBase, fc, inv);
                }
                if constexpr (TM >= 4) {
                    if (vf > 2) moe::epilogue_tc<T, UP, N, GC_BITS, UC_BITS>(tc2, out, order, start, count, (2 * WM + sm) * 16, nBase, fc, inv);
                    if (vf > 3) moe::epilogue_tc<T, UP, N, GC_BITS, UC_BITS>(tc3, out, order, start, count, (3 * WM + sm) * 16, nBase, fc, inv);
                }
            } else {
                vec<float, 8> acc[TM][TN];
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t++) acc[f][t] = 0.0f;
                }
                for (int kb = 0; kb < KB; kb++) {
                    const bool more = kb + 1 < KB;
                    const int kNext = (kb + 1) * BK;
                    if (more) {
                        moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, kNext, tid);
                        if constexpr (A_PREFETCH) {
                            moe::fetchA<T, UP, K, BM, BK, NT, A_UPT>(au, x, srcRow, start, count, kNext, tid);
                        }
                    }
                    const int k0 = kb * BK;
                    if (vf > 0) {
                        _Pragma("clang loop unroll(disable)")
                        for (int kk = 0; kk < BK; kk += 16) {
                            vec<T, 8> a[TM];
                            _Pragma("clang loop unroll(full)")
                            for (int f = 0; f < TM; f++) {
                                if (f < vf) {
                                    vec<T, 4> v0, v1;
                                    if constexpr (ASTAGE) {
                                        v0 = *(const threadgroup vec<T, 4>*)(as + aOff[f * 2 + 0] + kk);
                                        v1 = *(const threadgroup vec<T, 4>*)(as + aOff[f * 2 + 1] + kk);
                                    } else {
                                        v0 = *(const device vec<T, 4>*)(arow[f * 2 + 0] + k0 + kk);
                                        v1 = *(const device vec<T, 4>*)(arow[f * 2 + 1] + k0 + kk);
                                    }
                                    _Pragma("clang loop unroll(full)")
                                    for (short j = 0; j < 4; j++) { a[f][j] = v0[j]; a[f][4 + j] = v1[j]; }
                                }
                            }
                            _Pragma("clang loop unroll(full)")
                            for (int t = 0; t < TN; t += 2) {
                                const threadgroup T* wp0 = wbBase + (t * 16) * LDW + kk;
                                const threadgroup T* wp1 = wp0 + 16 * LDW;
                                const vec<T, 4> b00 = *(const threadgroup vec<T, 4>*)(wp0);
                                const vec<T, 4> b01 = *(const threadgroup vec<T, 4>*)(wp0 + 8 * LDW);
                                const vec<T, 4> b10 = *(const threadgroup vec<T, 4>*)(wp1);
                                const vec<T, 4> b11 = *(const threadgroup vec<T, 4>*)(wp1 + 8 * LDW);
                                vec<T, 8> b0, b1;
                                _Pragma("clang loop unroll(full)")
                                for (short j = 0; j < 4; j++) {
                                    b0[j] = b00[j]; b0[4 + j] = b01[j];
                                    b1[j] = b10[j]; b1[4 + j] = b11[j];
                                }
                                _Pragma("clang loop unroll(full)")
                                for (int f = 0; f < TM; f++) {
                                    if (f < vf) moe::mma<T, RELAX>(acc[f][t], acc[f][t + 1], a[f], b0, b1);
                                }
                            }
                        }
                    }
                    if (more) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
                        if constexpr (A_PREFETCH) {
                            moe::storeA<T, BM, BK, LDA, NT, A_UPT>(as, au, count, tid);
                        } else if constexpr (ASTAGE) {
                            moe::copyA<T, UP, K, BM, BK, LDA, NT, A_UPT>(as, x, srcRow, start, count, kNext, tid);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f >= vf) continue;
                    const int rBase = (f * WM + sm) * 16;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; i++) {
                        const int r = rBase + fc.y + i * 8;
                        if (r >= count) continue;
                        if constexpr (UP) {
                            device T* orow = out + size_t(start + r) * (N / 2);
                            const float gc = as_type<float>(uint(GC_BITS));
                            const float uc = as_type<float>(uint(UC_BITS));
                            _Pragma("clang loop unroll(full)")
                            for (int t = 0; t < TN; t++) {
                                const int n = n0 + sn * SN + t * 16 + fc.x;
                                const float g0 = float(static_cast<T>(acc[f][t][i * 4 + 0] * inv));
                                const float u0 = float(static_cast<T>(acc[f][t][i * 4 + 1] * inv));
                                const float g1 = float(static_cast<T>(acc[f][t][i * 4 + 2] * inv));
                                const float u1 = float(static_cast<T>(acc[f][t][i * 4 + 3] * inv));
                                vec<T, 2> o;
                                o[0] = static_cast<T>(moe::act(g0, u0, gc, uc));
                                o[1] = static_cast<T>(moe::act(g1, u1, gc, uc));
                                *(device vec<T, 2>*)(orow + n / 2) = o;
                            }
                        } else {
                            device T* orow = out + size_t(order[start + r]) * N;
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
            }
            """#,
        header: header)

    /// Each token's rows times their route weights, summed in FP32 in ascending
    /// expert order from zero, rounded to T. Four columns per thread.
    static let combineKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_combine", inputNames: ["y", "idx", "wts"],
        outputNames: ["out"],
        source: #"""
            #pragma clang fp contract(off)
            const int t = int(thread_position_in_grid.y);
            const int n = int(thread_position_in_grid.x) * 4;
            const uint tid = thread_index_in_threadgroup;
            threadgroup int s_ord[TOPK];
            threadgroup float s_wt[TOPK];
            if (tid < uint(TOPK)) {
                const uint myE = idx[t * TOPK + tid];
                int rank = 0;
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < TOPK; q++) {
                    const uint eq = idx[t * TOPK + q];
                    rank += (eq < myE || (eq == myE && q < int(tid))) ? 1 : 0;
                }
                s_ord[rank] = int(tid);
                s_wt[rank] = wts[t * TOPK + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n >= N) return;
            float4 sum = 0.0f;
            for (int k = 0; k < TOPK; k++) {
                const int s = s_ord[k];
                const vec<T, 4> v = *(const device vec<T, 4>*)(y + size_t(t * TOPK + s) * N + n);
                const float wt = s_wt[k];
                float4 p;
                p.x = float(v[0]) * wt;
                p.y = float(v[1]) * wt;
                p.z = float(v[2]) * wt;
                p.w = float(v[3]) * wt;
                sum = sum + p;
            }
            vec<T, 4> o;
            o[0] = static_cast<T>(sum.x);
            o[1] = static_cast<T>(sum.y);
            o[2] = static_cast<T>(sum.z);
            o[3] = static_cast<T>(sum.w);
            *(device vec<T, 4>*)(out + size_t(t) * N + n) = o;
            """#)

    /// Fused prefill MoE combine + post-MLP short convolution + FP32 residual + next conv state.
    /// Streams BT tokens per threadgroup keeping the KCONV-1 rolling window in registers and
    /// caching the 4 channels' convolution taps in registers once per chunk (bit-identical to
    /// `combineKernel` followed by `Inkling2StageFusion.convolutionKernel` with TAIL=2).
    static let combinePostMLPKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_combine_post_mlp",
        inputNames: ["y", "idx", "wts", "prev", "taps", "res"],
        outputNames: ["out", "next"],
        source: #"""
            #pragma clang fp contract(off)
            const int B = res_shape[0];
            const int L = res_shape[1];
            const int n = int(thread_position_in_grid.x) * 4;
            const uint tid = thread_index_in_threadgroup;
            const int chunksPerRow = (L + BT - 1) / BT;
            const int chunkY = int(threadgroup_position_in_grid.y);
            const int b = chunkY / chunksPerRow;
            const int chunk = chunkY - b * chunksPerRow;
            if (b >= B) return;
            const int t0 = chunk * BT;
            const int tEnd = min(L, t0 + BT);
            const bool activeCol = (n < N);
            constexpr int HM = KCONV - 1;
            const float divVal = as_type<float>(DIV);

            // Load 4 channels' KCONV taps once into registers.
            float4 tapW[KCONV];
            if (activeCol) {
                for (int j = 0; j < KCONV; ++j) {
                    tapW[j] = float4(
                        taps[(n + 0) * KCONV + j],
                        taps[(n + 1) * KCONV + j],
                        taps[(n + 2) * KCONV + j],
                        taps[(n + 3) * KCONV + j]);
                }
            }

            threadgroup int s_ord[TOPK];
            threadgroup float s_wt[TOPK];
            float4 win[HM];

            // Prime the KCONV-1 halo tokens before t0.
            for (int h = 0; h < HM; ++h) {
                const int r = t0 + h;
                if (r < HM) {
                    if (activeCol) {
                        const vec<T, 4> pv = *(const device vec<T, 4>*)(
                            prev + size_t(b * HM + r) * N + n);
                        win[h] = float4(float(pv[0]), float(pv[1]), float(pv[2]), float(pv[3]));
                    }
                } else {
                    const int ht = b * L + (r - HM);
                    if (tid < uint(TOPK)) {
                        const uint myE = idx[ht * TOPK + tid];
                        int rank = 0;
                        _Pragma("clang loop unroll(full)")
                        for (int q = 0; q < TOPK; ++q) {
                            const uint eq = idx[ht * TOPK + q];
                            rank += (eq < myE || (eq == myE && q < int(tid))) ? 1 : 0;
                        }
                        s_ord[rank] = int(tid);
                        s_wt[rank] = wts[ht * TOPK + tid];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (activeCol) {
                        float4 sum = 0.0f;
                        for (int k = 0; k < TOPK; ++k) {
                            const int s = s_ord[k];
                            const vec<T, 4> v = *(const device vec<T, 4>*)(
                                y + size_t(ht * TOPK + s) * N + n);
                            const float wt = s_wt[k];
                            float4 p;
                            p.x = float(v[0]) * wt;
                            p.y = float(v[1]) * wt;
                            p.z = float(v[2]) * wt;
                            p.w = float(v[3]) * wt;
                            sum = sum + p;
                        }
                        win[h] = float4(
                            float(static_cast<T>(sum.x)),
                            float(static_cast<T>(sum.y)),
                            float(static_cast<T>(sum.z)),
                            float(static_cast<T>(sum.w)));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // Stream tokens t0 ..< tEnd with zero DRAM round-trip for routed activations.
            for (int t = t0; t < tEnd; ++t) {
                const int gt = b * L + t;
                if (tid < uint(TOPK)) {
                    const uint myE = idx[gt * TOPK + tid];
                    int rank = 0;
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < TOPK; ++q) {
                        const uint eq = idx[gt * TOPK + q];
                        rank += (eq < myE || (eq == myE && q < int(tid))) ? 1 : 0;
                    }
                    s_ord[rank] = int(tid);
                    s_wt[rank] = wts[gt * TOPK + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (activeCol) {
                    float4 sum = 0.0f;
                    for (int k = 0; k < TOPK; ++k) {
                        const int s = s_ord[k];
                        const vec<T, 4> v = *(const device vec<T, 4>*)(
                            y + size_t(gt * TOPK + s) * N + n);
                        const float wt = s_wt[k];
                        float4 p;
                        p.x = float(v[0]) * wt;
                        p.y = float(v[1]) * wt;
                        p.z = float(v[2]) * wt;
                        p.w = float(v[3]) * wt;
                        sum = sum + p;
                    }
                    const float4 cur = float4(
                        float(static_cast<T>(sum.x)),
                        float(static_cast<T>(sum.y)),
                        float(static_cast<T>(sum.z)),
                        float(static_cast<T>(sum.w)));
                    float4 acc = win[0] * tapW[0];
                    for (int j = 1; j < HM; ++j) {
                        acc = acc + (win[j] * tapW[j]);
                    }
                    acc = acc + (cur * tapW[HM]);
                    const float4 convSum = (acc + cur) / divVal;
                    const float4 rounded = float4(
                        float(static_cast<T>(convSum.x)),
                        float(static_cast<T>(convSum.y)),
                        float(static_cast<T>(convSum.z)),
                        float(static_cast<T>(convSum.w)));
                    const float4 rv = *(const device float4*)(res + size_t(gt) * N + n);
                    const float4 added = rv + rounded;
                    vec<T, 4> o;
                    o[0] = static_cast<T>(added.x);
                    o[1] = static_cast<T>(added.y);
                    o[2] = static_cast<T>(added.z);
                    o[3] = static_cast<T>(added.w);
                    *(device vec<T, 4>*)(out + size_t(gt) * N + n) = o;
                    for (int j = 0; j < HM - 1; ++j) {
                        win[j] = win[j + 1];
                    }
                    win[HM - 1] = cur;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Final chunk of each batch row writes the carried KCONV-1 conv state.
            if (tEnd == L && activeCol) {
                for (int r = 0; r < HM; ++r) {
                    vec<T, 4> st;
                    st[0] = static_cast<T>(win[r].x);
                    st[1] = static_cast<T>(win[r].y);
                    st[2] = static_cast<T>(win[r].z);
                    st[3] = static_cast<T>(win[r].w);
                    *(device vec<T, 4>*)(next + size_t(b * HM + r) * N + n) = st;
                }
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

        // E4M3 byte -> float (exact for all 256 byte values; branchless 3-op half decode).
        inline float e4m3(uint b) {
            return float(as_type<half>(ushort((b + (b & 0x80u)) << 7))) * 256.0f;
        }

        // Two E4M3 bytes in low/high 16-bit lanes of u (u & 0x00FF00FFu) -> exact float2.
        inline float2 e4m3_pair(uint u) {
            return float2(as_type<half2>((u + (u & 0x00800080u)) << 7)) * 256.0f;
        }

        // Two bf16 values (exact products) packed little end first.
        inline uint pack2(float lo, float hi) {
            return (as_type<uint>(hi) & 0xFFFF0000u) | (as_type<uint>(lo) >> 16);
        }

        // One unit of a weight tile: NVFP4 16 values (8 bytes + E4M3 scale), MXFP8 16 values
        // (16 bytes + E8M0 scale of their 32-value group), dense 8 values (16 bytes).
        struct wunit {
            uint4 d;
            uint s;
        };

        template <int FMT>
        constexpr int unit_values() { return FMT == 0 ? 8 : 16; }

        // Device -> registers for W[expert, n0 .. n0 + BN, k0 .. k0 + BK].
        template <int FMT, int BN, int BK, int NT, int N, int K, int UPT>
        inline void fetch(thread wunit* u, const device uchar* w, const device uchar* sc, int expert, int n0,
                          int k0, uint tid) {
            constexpr int UPR = BK / unit_values<FMT>();
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < UPT; j++) {
                const int q = int(tid) + j * NT;
                if (BN * UPR % NT != 0 && q >= BN * UPR) break;
                const int row = q / UPR;
                const int c = q % UPR;
                const size_t grow = size_t(expert) * N + size_t(n0 + row);
                if (FMT == 1) {
                    const uint2 v = *(const device uint2*)(w + grow * (K / 2) + size_t(k0 / 2 + c * 8));
                    u[j].d = uint4(v.x, v.y, 0u, 0u);
                    u[j].s = sc[grow * (K / 16) + size_t(k0 / 16 + c)];
                } else if (FMT == 2) {
                    u[j].d = *(const device uint4*)(w + grow * K + size_t(k0 + c * 16));
                    u[j].s = sc[grow * (K / 32) + size_t((k0 + c * 16) / 32)];
                } else {
                    u[j].d = *(const device uint4*)(w + (grow * K + size_t(k0 + c * 8)) * 2);
                    u[j].s = 0u;
                }
            }
        }

        // Registers -> exact bf16 in ws[n * LDW + k] (block scales applied; NVFP4 global scale left
        // for the epilogue).
        template <typename T, int FMT, int BN, int BK, int LDW, int NT, int UPT>
        inline void store(threadgroup T* ws, thread const wunit* u, uint tid) {
            constexpr int UPR = BK / unit_values<FMT>();
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < UPT; j++) {
                const int q = int(tid) + j * NT;
                if (BN * UPR % NT != 0 && q >= BN * UPR) break;
                const int row = q / UPR;
                const int c = q % UPR;
                threadgroup uint4* dst = (threadgroup uint4*)(ws + row * LDW + c * unit_values<FMT>());
                if constexpr (FMT == 1) {
                    const float s14 = e4m3(u[j].s) * 16384.0f;
                    // 13-op branchless word decode of 8 E2M1 nibbles -> 4 half2 pairs -> exact bf16.
                    _Pragma("clang loop unroll(full)")
                    for (int w = 0; w < 2; w++) {
                        const uint t = (w == 0) ? u[j].d.x : u[j].d.y;
                        const uint xe = t & 0x0F0F0F0Fu;
                        const uint ge = xe | (xe << 3);
                        const uint yo = t & 0xF0F0F0F0u;
                        const uint go = yo | (yo >> 3);
                        const float2 p0 = float2(as_type<half2>((ge << 9) & 0x8E008E00u)) * s14;
                        const float2 p1 = float2(as_type<half2>((go << 8) & 0x8E008E00u)) * s14;
                        const float2 p2 = float2(as_type<half2>((ge << 1) & 0x8E008E00u)) * s14;
                        const float2 p3 = float2(as_type<half2>(go & 0x8E008E00u)) * s14;
                        dst[w] = uint4(
                            pack2(p0.x, p1.x), pack2(p2.x, p3.x),
                            pack2(p0.y, p1.y), pack2(p2.y, p3.y));
                    }
                } else if constexpr (FMT == 2) {
                    const float s = u[j].s != 0u ? as_type<float>(u[j].s << 23) : 5.877471754111438e-39f;
                    threadgroup vec<T, 4>* dv = (threadgroup vec<T, 4>*)dst;
                    _Pragma("clang loop unroll(full)")
                    for (int q4 = 0; q4 < 4; q4++) {
                        const uint word = q4 == 0 ? u[j].d.x : (q4 == 1 ? u[j].d.y : (q4 == 2 ? u[j].d.z : u[j].d.w));
                        const float2 v02 = e4m3_pair(word & 0x00FF00FFu) * s;
                        const float2 v13 = e4m3_pair((word >> 8) & 0x00FF00FFu) * s;
                        vec<T, 4> o;
                        o[0] = static_cast<T>(v02.x);
                        o[1] = static_cast<T>(v13.x);
                        o[2] = static_cast<T>(v02.y);
                        o[3] = static_cast<T>(v13.y);
                        dv[q4] = o;
                    }
                } else {
                    dst[0] = u[j].d;
                }
            }
        }

        // Cooperative 16-byte activation tile fetch (device -> registers) for r < count.
        template <typename T, bool UP, int K, int BM, int BK, int NT, int A_UPT>
        inline void fetchA(thread uint4* au, const device T* x, const threadgroup int* srcRow,
                           int start, int count, int k0, uint tid) {
            constexpr int A_UPR = BK / 8;
            constexpr int A_TOTAL = BM * A_UPR;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < A_UPT; j++) {
                const int q = int(tid) + j * NT;
                if (A_TOTAL % NT != 0 && q >= A_TOTAL) break;
                const int row = q / A_UPR;
                if (row < count) {
                    const int c = q % A_UPR;
                    const int src = UP ? srcRow[row] : (start + row);
                    au[j] = *(const device uint4*)(x + size_t(src) * K + size_t(k0 + c * 8));
                }
            }
        }

        // Cooperative 16-byte activation tile store (registers -> threadgroup) for r < count.
        template <typename T, int BM, int BK, int LDA, int NT, int A_UPT>
        inline void storeA(threadgroup T* as, thread const uint4* au, int count, uint tid) {
            constexpr int A_UPR = BK / 8;
            constexpr int A_TOTAL = BM * A_UPR;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < A_UPT; j++) {
                const int q = int(tid) + j * NT;
                if (A_TOTAL % NT != 0 && q >= A_TOTAL) break;
                const int row = q / A_UPR;
                if (row < count) {
                    const int c = q % A_UPR;
                    *(threadgroup uint4*)(as + row * LDA + c * 8) = au[j];
                }
            }
        }

        // Direct cooperative 16-byte activation copy (device -> threadgroup) when A_UPT > 4.
        template <typename T, bool UP, int K, int BM, int BK, int LDA, int NT, int A_UPT>
        inline void copyA(threadgroup T* as, const device T* x, const threadgroup int* srcRow,
                          int start, int count, int k0, uint tid) {
            constexpr int A_UPR = BK / 8;
            constexpr int A_TOTAL = BM * A_UPR;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < A_UPT; j++) {
                const int q = int(tid) + j * NT;
                if (A_TOTAL % NT != 0 && q >= A_TOTAL) break;
                const int row = q / A_UPR;
                if (row < count) {
                    const int c = q % A_UPR;
                    const int src = UP ? srcRow[row] : (start + row);
                    *(threadgroup uint4*)(as + row * LDA + c * 8) =
                        *(const device uint4*)(x + size_t(src) * K + size_t(k0 + c * 8));
                }
            }
        }

        inline float act(float g, float u, float gc, float uc) {
            const float gated = (metal::precise::tanh(g / gc) * gc) * (1.0f / (1.0f + metal::precise::exp(-g)));
            return gated * (metal::precise::tanh(u / uc) * uc);
        }

        template <typename TC>
        inline void zero_tc(thread TC& tc) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 16; i++) tc[i] = 0.0f;
        }

        template <typename T, int LDW, typename TB>
        inline void load_tb(thread TB& tb, const threadgroup T* wp0) {
            const threadgroup T* wp1 = wp0 + 16 * LDW;
            const vec<T, 4> b00 = *(const threadgroup vec<T, 4>*)(wp0);
            const vec<T, 4> b01 = *(const threadgroup vec<T, 4>*)(wp0 + 8 * LDW);
            const vec<T, 4> b10 = *(const threadgroup vec<T, 4>*)(wp1);
            const vec<T, 4> b11 = *(const threadgroup vec<T, 4>*)(wp1 + 8 * LDW);
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 4; j++) {
                tb[j] = b00[j];
                tb[4 + j] = b01[j];
                tb[8 + j] = b10[j];
                tb[12 + j] = b11[j];
            }
        }

        template <typename T, bool ASTAGE, int F, typename Op, typename TB, typename TC>
        inline void mma_frag(
            thread Op& mmaOp, thread TB& tb, thread TC& tc,
            const threadgroup T* as, thread const int* aOff,
            const device T* const thread* arow, int k0, int kk) {
            auto ta = mmaOp.template get_left_input_cooperative_tensor<T, T, float>();
            vec<T, 4> v0, v1;
            if constexpr (ASTAGE) {
                v0 = *(const threadgroup vec<T, 4>*)(as + aOff[F * 2 + 0] + kk);
                v1 = *(const threadgroup vec<T, 4>*)(as + aOff[F * 2 + 1] + kk);
            } else {
                v0 = *(const device vec<T, 4>*)(arow[F * 2 + 0] + k0 + kk);
                v1 = *(const device vec<T, 4>*)(arow[F * 2 + 1] + k0 + kk);
            }
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 4; j++) { ta[j] = v0[j]; ta[4 + j] = v1[j]; }
            mmaOp.run(ta, tb, tc);
        }

        template <typename T, bool UP, int N, int GC_BITS, int UC_BITS, typename TC>
        inline void epilogue_tc(
            thread const TC& tc, device T* out, const device int* order,
            int start, int count, int rBase, int nBase, short2 fc, float inv) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++) {
                const int r = rBase + fc.y + i * 8;
                if (r >= count) continue;
                if constexpr (UP) {
                    device T* orow = out + size_t(start + r) * (N / 2);
                    const float gc = as_type<float>(uint(GC_BITS));
                    const float uc = as_type<float>(uint(UC_BITS));
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; h++) {
                        const int base = h * 8 + i * 4;
                        const int n = nBase + h * 16 + fc.x;
                        const float g0 = float(static_cast<T>(tc[base + 0] * inv));
                        const float u0 = float(static_cast<T>(tc[base + 1] * inv));
                        const float g1 = float(static_cast<T>(tc[base + 2] * inv));
                        const float u1 = float(static_cast<T>(tc[base + 3] * inv));
                        vec<T, 2> o;
                        o[0] = static_cast<T>(act(g0, u0, gc, uc));
                        o[1] = static_cast<T>(act(g1, u1, gc, uc));
                        *(device vec<T, 2>*)(orow + n / 2) = o;
                    }
                } else {
                    device T* orow = out + size_t(order[start + r]) * N;
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; h++) {
                        const int base = h * 8 + i * 4;
                        const int n = nBase + h * 16 + fc.x;
                        vec<T, 4> o;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) o[j] = static_cast<T>(tc[base + j] * inv);
                        *(device vec<T, 4>*)(orow + n) = o;
                    }
                }
            }
        }
        }  // namespace moe

        """#
}
