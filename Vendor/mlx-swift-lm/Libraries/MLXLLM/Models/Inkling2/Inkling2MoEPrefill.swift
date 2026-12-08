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
                && threads <= 1024
                && (usesDirectKernel || 2 * columns * (depth + padding) * 2 <= 32 * 1024)
        }

        /// Zero-threadgroup, zero-barrier register-direct NAX kernel: 1 row-simdgroup
        /// (`WM = 1`, 0% idle simdgroups), `BK = 64`, up to 64 rows (`TM <= 4`).
        var usesDirectKernel: Bool {
            rowGroups == 1 && depth == 64 && (rows == 16 || rows == 32 || rows == 48 || rows == 64)
        }
    }

    /// Primary register-direct NAX tile for prefill (`WM = 1, BK = 64`):
    /// 128 threads (4 col-simdgroups), 0 bytes TG memory, 0 barriers, 0% idle SGs,
    /// ~1.03x weight reads at L=512 (avg 32 pairs/expert, ~97% fit in 1 tile),
    /// exact same ascending 16-wide K `matmul2d` sequence (0-ULP bit-identical).
    static let directTile = Tile(
        rows: 64, columns: 128, depth: 64, rowGroups: 1, columnGroups: 4, padding: 0)

    /// Smaller register-direct NAX tile for models whose width is 64 (not 128).
    static let directSmallTile = Tile(
        rows: 32, columns: 64, depth: 64, rowGroups: 1, columnGroups: 2, padding: 0)

    static func selectedTile(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank,
        tuned: Tile?
    ) -> Tile {
        if let tileOverride { return tileOverride }
        if hasEnvironmentTile { return defaultTile }
        if let tuned { return tuned }
        for candidate in [directTile, directSmallTile] {
            if covers(
                rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down,
                tile: candidate)
            {
                return candidate
            }
        }
        return defaultTile
    }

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
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_TILE"]
        let v = raw?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count == 6 else { return Tile() }
        let tile = Tile(
            rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
            padding: v[5])
        return tile.valid ? tile : Tile()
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
        let tile = selectedTile(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down, tuned: tunedTile)
        let downTile = selectedTile(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down, tuned: tunedDown ?? tile)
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
        let tile = selectedTile(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down, tuned: tunedTile)
        let downTile = selectedTile(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down, tuned: tunedDown ?? tile)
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
        let activeUpper = min(experts, pairs)
        let maximumTiles = activeUpper + (pairs - activeUpper) / tile.rows
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32))
            .reshaped(pairs)

        let plan = launches.launch(
            Key(
                kind: 0, format: 0, n: 0, k: 0, experts: experts, topK: topK, rows: rows, tile: tile
            )
        ) {
            planKernel.prepare(
                template: [("E", experts), ("BM", tile.rows), ("MAXT", maximumTiles)],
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
            downMaxTiles = activeUpper + (pairs - activeUpper) / dt.rows
            downPlan = launches.launch(
                Key(
                    kind: 0, format: 0, n: 0, k: 0, experts: experts, topK: topK, rows: rows,
                    tile: dt)
            ) {
                planKernel.prepare(
                    template: [("E", experts), ("BM", dt.rows), ("MAXT", downMaxTiles)],
                    grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                    outputShapes: [[downMaxTiles * 4], [pairs]], outputDTypes: [.int32, .int32])
            }([flatIndices])
        }

        func product(
            _ input: MLXArray, _ bank: Bank, up: Bool, useTile: Tile, usePlan: [MLXArray],
            maxT: Int
        ) -> MLXArray {
            let (n, k) = (bank.outputs, bank.inputs)
            let key = Key(
                kind: up ? 1 : 2, format: bank.formatCode, n: n, k: k, experts: experts,
                topK: topK, rows: rows, tile: useTile)
            let launch = launches.launch(key) {
                if useTile.usesDirectKernel {
                    return gemmDirectKernel.prepare(
                        template: [
                            ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k),
                            ("TOPK", topK), ("BM", useTile.rows), ("BN", useTile.columns),
                            ("WN", useTile.columnGroups), ("RELAX", true), ("UP", up),
                        ],
                        grid: (n / useTile.columns * useTile.threads, maxT, 1),
                        threadGroup: (useTile.threads, 1, 1),
                        outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
                }
                return gemmKernel.prepare(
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
    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"], outputNames: ["tiles", "order"],
        source: #"""
            threadgroup atomic_int counts[E];
            threadgroup int first[E];
            threadgroup int tile0[E];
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
                    tot[j] = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
                    pairs += tot[j];
                    chunks += (tot[j] + BM - 1) / BM;
                }
                int at = simd_prefix_exclusive_sum(pairs);
                int item = simd_prefix_exclusive_sum(chunks);
                for (int j = 0; j < EPL; j++) {
                    const int x = lane * EPL + j;
                    if (x < E) {
                        first[x] = at;
                        tile0[x] = item;
                        for (int q = 0; q * BM < tot[j]; q++) {
                            tiles[(item + q) * 4] = x;
                            tiles[(item + q) * 4 + 1] = at + q * BM;
                            tiles[(item + q) * 4 + 2] = min(BM, tot[j] - q * BM);
                            tiles[(item + q) * 4 + 3] = 0;
                        }
                        at += tot[j];
                        item += (tot[j] + BM - 1) / BM;
                    }
                }
                if (lane == 31) ntiles = item;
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
                if (more) moe::store<T, FMT, BN, BK, LDW, NT, UPT>(nxt, u, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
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

    /// Register-direct `WM = 1`, `BK = 64` grouped expert GEMM on the neural
    /// accelerators: 0 bytes threadgroup memory, 0 barriers, 0% idle simdgroups,
    /// compile-time unrolled `f = 0..3` accumulators (zero stack spills), and
    /// exact ascending 16-wide K `matmul2d` sequence (0-ULP bit-identical to `gemmKernel`).
    static let gemmDirectKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_gemm_direct",
        inputNames: ["x", "tiles", "order", "w", "sc", "gs", "caps"], outputNames: ["out"],
        source: #"""
            constexpr int SN = BN / WN;
            constexpr int TM = BM / 16;
            constexpr int TN = SN / 16;
            const uint lane = thread_index_in_simdgroup;
            const uint sn = simdgroup_index_in_threadgroup;
            const int item = int(threadgroup_position_in_grid.y);
            const int expert = tiles[item * 4];
            if (expert < 0) return;
            const int start = tiles[item * 4 + 1];
            const int count = tiles[item * 4 + 2];
            const int n0 = int(threadgroup_position_in_grid.x) * BN;
            const int vf = clamp((count + 15) / 16, 0, TM);
            if (vf == 0) return;
            const short2 fc = moe::coord(lane);
            const int q = int(fc.x) >> 2;
            const auto rowSrc = [&](int r) -> int {
                const int rr = r < count ? r : 0;
                return UP ? order[start + rr] / TOPK : start + rr;
            };
            const int a00 = rowSrc(fc.y);
            const int a01 = rowSrc(fc.y + 8);
            const int a10 = (TM >= 2) ? rowSrc(16 + fc.y) : a00;
            const int a11 = (TM >= 2) ? rowSrc(24 + fc.y) : a01;
            const int a20 = (TM >= 3) ? rowSrc(32 + fc.y) : a00;
            const int a21 = (TM >= 3) ? rowSrc(40 + fc.y) : a01;
            const int a30 = (TM >= 4) ? rowSrc(48 + fc.y) : a00;
            const int a31 = (TM >= 4) ? rowSrc(56 + fc.y) : a01;
            vec<float, 8> acc0[TN];
            vec<float, 8> acc1[TN];
            vec<float, 8> acc2[TN];
            vec<float, 8> acc3[TN];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t++) {
                acc0[t] = 0.0f;
                acc1[t] = 0.0f;
                acc2[t] = 0.0f;
                acc3[t] = 0.0f;
            }
            const device uchar* wb = (const device uchar*)w;
            const size_t grow0 = size_t(expert) * N + size_t(n0 + int(sn) * SN + fc.y);
            const device T* x0 = x + size_t(fc.x);
            if (vf == 1) {
                moe::direct_k_loop<T, FMT, N, K, TN, 1, RELAX>(
                    acc0, acc1, acc2, acc3, x0, a00, a01, a10, a11, a20, a21, a30, a31,
                    wb, sc, grow0, lane, q, fc);
            } else if (vf == 2 || TM <= 2) {
                moe::direct_k_loop<T, FMT, N, K, TN, (TM >= 2 ? 2 : 1), RELAX>(
                    acc0, acc1, acc2, acc3, x0, a00, a01, a10, a11, a20, a21, a30, a31,
                    wb, sc, grow0, lane, q, fc);
            } else if (vf == 3 || TM <= 3) {
                moe::direct_k_loop<T, FMT, N, K, TN, (TM >= 3 ? 3 : 1), RELAX>(
                    acc0, acc1, acc2, acc3, x0, a00, a01, a10, a11, a20, a21, a30, a31,
                    wb, sc, grow0, lane, q, fc);
            } else {
                moe::direct_k_loop<T, FMT, N, K, TN, (TM >= 4 ? 4 : 1), RELAX>(
                    acc0, acc1, acc2, acc3, x0, a00, a01, a10, a11, a20, a21, a30, a31,
                    wb, sc, grow0, lane, q, fc);
            }
            const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
            const float gc = caps[0];
            const float uc = caps[1];
            const int nbase = n0 + int(sn) * SN + fc.x;
            moe::direct_epilogue<T, N, TN, UP>(acc0, out, order, gc, uc, start, count, 0, nbase, inv, fc.y);
            if (TM >= 2 && vf >= 2) {
                moe::direct_epilogue<T, N, TN, UP>(acc1, out, order, gc, uc, start, count, 16, nbase, inv, fc.y);
            }
            if (TM >= 3 && vf >= 3) {
                moe::direct_epilogue<T, N, TN, UP>(acc2, out, order, gc, uc, start, count, 32, nbase, inv, fc.y);
            }
            if (TM >= 4 && vf >= 4) {
                moe::direct_epilogue<T, N, TN, UP>(acc3, out, order, gc, uc, start, count, 48, nbase, inv, fc.y);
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

        // E4M3 byte -> float (exact; no NaN codes in the checkpoint).
        inline float e4m3(uint b) {
            const uint e = (b >> 3) & 15u;
            const uint m = b & 7u;
            const float v = e != 0u ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
            return (b & 0x80u) != 0u ? -v : v;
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
                if (FMT == 1) {
                    const float s14 = e4m3(u[j].s) * 16384.0f;
                    uint p[8];
                    _Pragma("clang loop unroll(full)")
                    for (int b = 0; b < 8; b++) {
                        const uint byte = ((b < 4 ? u[j].d.x : u[j].d.y) >> ((b & 3) * 8)) & 0xFFu;
                        const uint h = ((byte * 0x00200200u) & 0x0E000E00u) | ((byte * 0x01001000u) & 0x80008000u);
                        const float2 v = float2(as_type<half2>(h)) * s14;
                        p[b] = pack2(v.x, v.y);
                    }
                    dst[0] = uint4(p[0], p[1], p[2], p[3]);
                    dst[1] = uint4(p[4], p[5], p[6], p[7]);
                } else if (FMT == 2) {
                    const float s = u[j].s != 0u ? as_type<float>(u[j].s << 23) : 5.877471754111438e-39f;
                    vec<T, 4> o[4];
                    _Pragma("clang loop unroll(full)")
                    for (int q4 = 0; q4 < 4; q4++) {
                        const uint word = q4 == 0 ? u[j].d.x : (q4 == 1 ? u[j].d.y : (q4 == 2 ? u[j].d.z : u[j].d.w));
                        _Pragma("clang loop unroll(full)")
                        for (int b = 0; b < 4; b++) o[q4][b] = static_cast<T>(e4m3((word >> (8 * b)) & 255u) * s);
                    }
                    threadgroup vec<T, 4>* dv = (threadgroup vec<T, 4>*)dst;
                    _Pragma("clang loop unroll(full)")
                    for (int q4 = 0; q4 < 4; q4++) dv[q4] = o[q4];
                } else {
                    dst[0] = u[j].d;
                }
            }
        }

        inline float act(float g, float u, float gc, float uc) {
            const float gated = (metal::precise::tanh(g / gc) * gc) * (1.0f / (1.0f + metal::precise::exp(-g)));
            return gated * (metal::precise::tanh(u / uc) * uc);
        }

        template <typename T>
        inline vec<T, 4> unpack_nvfp4_x4(uint q16, float s14) {
            const uint lo = (q16 & 0x000Fu) | ((q16 & 0x00F0u) << 12);
            const uint hi = ((q16 >> 8) & 0x000Fu) | ((q16 & 0xF000u) << 4);
            const float2 a = float2(as_type<half2>(((lo & 0x00070007u) << 9) | ((lo & 0x00080008u) << 12))) * s14;
            const float2 b = float2(as_type<half2>(((hi & 0x00070007u) << 9) | ((hi & 0x00080008u) << 12))) * s14;
            return vec<T, 4>(static_cast<T>(a.x), static_cast<T>(a.y), static_cast<T>(b.x), static_cast<T>(b.y));
        }

        template <typename T>
        inline vec<T, 4> unpack_mxfp8_x4(uint q32, float s256) {
            const uint lo = (q32 & 0x000000FFu) | ((q32 & 0x0000FF00u) << 8);
            const uint hi = ((q32 >> 16) & 0x000000FFu) | ((q32 >> 8) & 0x00FF0000u);
            const float2 a = float2(as_type<half2>(((lo & 0x00800080u) << 8) | ((lo & 0x007F007Fu) << 7))) * s256;
            const float2 b = float2(as_type<half2>(((hi & 0x00800080u) << 8) | ((hi & 0x007F007Fu) << 7))) * s256;
            return vec<T, 4>(static_cast<T>(a.x), static_cast<T>(a.y), static_cast<T>(b.x), static_cast<T>(b.y));
        }

        template <typename T, int K, int TN, bool RELAX>
        inline void direct_mma_row(
            thread vec<float, 8>* accRow,
            const device T* x0,
            int r0,
            int r1,
            int koff,
            thread const vec<T, 8>* b)
        {
            vec<T, 8> a;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0 + size_t(r0) * K + size_t(koff));
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(x0 + size_t(r1) * K + size_t(koff));
            a[0] = a0[0]; a[1] = a0[1]; a[2] = a0[2]; a[3] = a0[3];
            a[4] = a1[0]; a[5] = a1[1]; a[6] = a1[2]; a[7] = a1[3];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TN; t += 2) {
                mma<T, RELAX>(accRow[t], accRow[t + 1], a, b[t], b[t + 1]);
            }
        }

        template <typename T, int FMT, int N, int K, int TN, int VF, bool RELAX>
        inline void direct_k_loop(
            thread vec<float, 8>* acc0,
            thread vec<float, 8>* acc1,
            thread vec<float, 8>* acc2,
            thread vec<float, 8>* acc3,
            const device T* x0,
            int a00, int a01, int a10, int a11, int a20, int a21, int a30, int a31,
            const device uchar* wb,
            const device uchar* sc,
            size_t grow0,
            uint lane,
            int q,
            short2 fc)
        {
            constexpr int KB = K / 64;
            const device uchar* wb0 = FMT == 1 ? (wb + grow0 * (K / 2) + size_t(q) * 8)
                : (FMT == 2 ? (wb + grow0 * K + size_t(q) * 4) : (wb + (grow0 * K + size_t(fc.x)) * sizeof(T)));
            const device uchar* sc0 = FMT == 1 ? (sc + grow0 * (K / 16) + size_t(q))
                : (sc + grow0 * (K / 32));
            _Pragma("clang loop unroll(disable)")
            for (int kb = 0; kb < KB; kb++) {
                volatile int compiler_barrier;
                const int k0 = kb * 64;
                uint2 raw4[TN * 2];
                float sf4[TN * 2];
                float sf0[TN * 2];
                float sf1[TN * 2];
                if (FMT == 1) {
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t++) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const size_t ro = size_t(t * 16 + i * 8);
                            raw4[t * 2 + i] = *(const device uint2*)(wb0 + ro * (K / 2) + size_t(kb) * 32);
                            sf4[t * 2 + i] = e4m3(sc0[ro * (K / 16) + size_t(kb) * 4]) * 16384.0f;
                        }
                    }
                } else if (FMT == 2) {
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t++) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const size_t ro = size_t(t * 16 + i * 8);
                            const size_t soff = ro * (K / 32) + size_t(kb) * 2;
                            const uint s0 = uint(sc0[soff]);
                            const uint s1 = uint(sc0[soff + 1]);
                            sf0[t * 2 + i] = as_type<float>((s0 + 8u) << 23);
                            sf1[t * 2 + i] = as_type<float>((s1 + 8u) << 23);
                        }
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 4; h++) {
                    vec<T, 8> b[TN];
                    if (FMT == 1) {
                        const ushort src_lane = ushort((lane & ~9u) | (uint(h & 2) << 2) | uint(h & 1));
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TN; t++) {
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < 2; i++) {
                                const uint rx = simd_shuffle(raw4[t * 2 + i].x, src_lane);
                                const uint ry = simd_shuffle(raw4[t * 2 + i].y, src_lane);
                                const float s14 = simd_shuffle(sf4[t * 2 + i], src_lane);
                                const uint word = (q < 2) ? rx : ry;
                                const uint q16 = ((q & 1) != 0) ? (word >> 16) : (word & 0xFFFFu);
                                const vec<T, 4> v = unpack_nvfp4_x4<T>(q16, s14);
                                b[t][i * 4 + 0] = v[0]; b[t][i * 4 + 1] = v[1];
                                b[t][i * 4 + 2] = v[2]; b[t][i * 4 + 3] = v[3];
                            }
                        }
                    } else if (FMT == 2) {
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TN; t++) {
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < 2; i++) {
                                const size_t ro = size_t(t * 16 + i * 8);
                                const uint q32 = *(const device uint*)(wb0 + ro * K + size_t(kb) * 64 + size_t(h) * 16);
                                const vec<T, 4> v = unpack_mxfp8_x4<T>(q32, h < 2 ? sf0[t * 2 + i] : sf1[t * 2 + i]);
                                b[t][i * 4 + 0] = v[0]; b[t][i * 4 + 1] = v[1];
                                b[t][i * 4 + 2] = v[2]; b[t][i * 4 + 3] = v[3];
                            }
                        }
                    } else {
                        const device T* wt0 = (const device T*)wb0;
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TN; t++) {
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < 2; i++) {
                                const size_t ro = size_t(t * 16 + i * 8);
                                const vec<T, 4> v = *(const device vec<T, 4>*)(wt0 + ro * K + size_t(k0 + h * 16));
                                b[t][i * 4 + 0] = v[0]; b[t][i * 4 + 1] = v[1];
                                b[t][i * 4 + 2] = v[2]; b[t][i * 4 + 3] = v[3];
                            }
                        }
                    }
                    const int koff = k0 + h * 16;
                    if (VF >= 1) direct_mma_row<T, K, TN, RELAX>(acc0, x0, a00, a01, koff, b);
                    if (VF >= 2) direct_mma_row<T, K, TN, RELAX>(acc1, x0, a10, a11, koff, b);
                    if (VF >= 3) direct_mma_row<T, K, TN, RELAX>(acc2, x0, a20, a21, koff, b);
                    if (VF >= 4) direct_mma_row<T, K, TN, RELAX>(acc3, x0, a30, a31, koff, b);
                }
                (void)compiler_barrier;
            }
        }

        template <typename T, int N, int TN, bool UP, typename OrdPtr>
        inline void direct_epilogue(
            thread const vec<float, 8>* accRow,
            device T* out,
            OrdPtr order,
            float gc,
            float uc,
            int start,
            int count,
            int rbase,
            int nbase,
            float inv,
            short fcy)
        {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; i++) {
                const int r = rbase + fcy + i * 8;
                if (r >= count) continue;
                if (UP) {
                    device T* orow = out + size_t(start + r) * (N / 2);
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t++) {
                        const int n = nbase + t * 16;
                        const float g0 = float(static_cast<T>(accRow[t][i * 4 + 0] * inv));
                        const float u0 = float(static_cast<T>(accRow[t][i * 4 + 1] * inv));
                        const float g1 = float(static_cast<T>(accRow[t][i * 4 + 2] * inv));
                        const float u1 = float(static_cast<T>(accRow[t][i * 4 + 3] * inv));
                        vec<T, 2> o;
                        o[0] = static_cast<T>(act(g0, u0, gc, uc));
                        o[1] = static_cast<T>(act(g1, u1, gc, uc));
                        *(device vec<T, 2>*)(orow + n / 2) = o;
                    }
                } else {
                    device T* orow = out + size_t(order[start + r]) * N;
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TN; t++) {
                        const int n = nbase + t * 16;
                        vec<T, 4> o;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; j++) o[j] = static_cast<T>(accRow[t][i * 4 + j] * inv);
                        *(device vec<T, 4>*)(orow + n) = o;
                    }
                }
            }
        }
        }  // namespace moe

        """#
}
