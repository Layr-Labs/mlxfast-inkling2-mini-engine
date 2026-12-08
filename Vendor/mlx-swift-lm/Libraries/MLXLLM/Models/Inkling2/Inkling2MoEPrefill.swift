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
    /// `DARKBLOOM_INKLING2_MOE_PREFILL_TUNE=0` disables load-time NAX tile autotuning.
    static let tuneEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MOE_PREFILL_TUNE")
    static let tuneLog: Bool = {
        guard let r = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_TUNE_LOG"]?.lowercased()
        else { return false }
        return ["1", "true", "on", "yes"].contains(r)
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// The kernels need the M5 neural accelerators.
    static var active: Bool {
        (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Threadgroup tile of the grouped GEMMs.
    struct Tile: Hashable, Sendable {
        var rows = 128
        var columns = 64
        var depth = 64
        var rowGroups = 4
        var columnGroups = 2
        var padding = 8
        var singleBuffered = false

        var threads: Int { 32 * rowGroups * columnGroups }
        var threadgroupBytes: Int { (singleBuffered ? 1 : 2) * columns * (depth + padding) * 2 }

        var valid: Bool {
            rows % (16 * rowGroups) == 0 && columns % (32 * columnGroups) == 0
                && depth % 32 == 0 && depth >= 32 && padding % 8 == 0
                && threads <= 1024 && threadgroupBytes <= 32 * 1024
        }
    }

    /// Bench and test hook: overrides `defaultTile` for the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    @TaskLocal static var useActivationFactors = true

    static func parseEnvTile(_ name: String) -> Tile? {
        let v = ProcessInfo.processInfo.environment[name]?.split(separator: ",").compactMap { Int($0) } ?? []
        guard v.count >= 6 && v.count <= 7 else { return nil }
        let tile = Tile(
            rows: v[0], columns: v[1], depth: v[2], rowGroups: v[3], columnGroups: v[4],
            padding: v[5], singleBuffered: v.count >= 7 && v[6] != 0)
        return tile.valid ? tile : nil
    }

    /// Environment override from `DARKBLOOM_INKLING2_MOE_PREFILL_TILE` =
    /// `rows,columns,depth,rowGroups,columnGroups,padding`, when valid.
    static let envTile: Tile? = parseEnvTile("DARKBLOOM_INKLING2_MOE_PREFILL_TILE")
    /// Optional separate override for the down projection (`DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_TILE`).
    static let envDownTile: Tile? = parseEnvTile("DARKBLOOM_INKLING2_MOE_PREFILL_DOWN_TILE")

    /// The tuned tile for large batches (> 48 avg pairs/expert), or `envTile`.
    static let defaultTile: Tile = envTile ?? Tile()

    /// Low-GPR, conflict-free adaptive `BM = 128` tile (`4x2` simdgroups, `TM = 2`,
    /// `TN = 2`, `20.0 KiB` TG mem, 0-way bank conflicts, 0 B spill on `applegpu_g17s`):
    /// strided row mapping gives identical 1-pass `kk += 32` load balance for
    /// `<= 64`-pair experts while eliminating 2x weight DRAM re-reads on `65..128`-pair
    /// hot experts.
    static let adaptiveTile = Tile(
        rows: 128, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)

    /// Legacy `BM = 64` tile kept selectable via `DARKBLOOM_INKLING2_MOE_PREFILL_TILE`.
    static let smallTile = Tile(
        rows: 64, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16)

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

    static func maximumTiles(pairs: Int, experts: Int, bm: Int) -> Int {
        pairs / bm + min(experts, pairs)
    }

    static func splitTileBounds(
        pairs: Int, experts: Int, smallBM: Int, largeBM: Int
    ) -> (small: Int, large: Int) {
        let maxSmall = max(1, min(experts, pairs))
        let maxLargeExperts = min(experts, pairs / (smallBM + 1))
        var maxLarge = max(1, maxLargeExperts + (pairs - maxLargeExperts) / largeBM)
        if largeBM >= 2 * smallBM + 1 { maxLarge = min(maxLarge, max(1, pairs / (smallBM + 1))) }
        return (maxSmall, maxLarge)
    }

    enum Plan: Hashable, Sendable {
        case uniform(up: Tile, down: Tile)
        case split(smallUp: Tile, largeUp: Tile, smallDown: Tile, largeDown: Tile)
    }

    struct TuneKey: Hashable, Sendable {
        let formatCode, upOutputs, upInputs, downOutputs, downInputs, experts, topK: Int
    }

    final class TunedPlans: @unchecked Sendable {
        private let lock = NSLock()
        private var plans: [TuneKey: Plan] = [:]
        func get(_ key: TuneKey) -> Plan? { lock.withLock { plans[key] } }
        func set(_ key: TuneKey, _ plan: Plan) { lock.withLock { plans[key] = plan } }
        func clear() { lock.withLock { plans.removeAll() } }
    }

    static let tunedPlans = TunedPlans()

    static func tile(_ r: Int, _ c: Int, _ d: Int, _ rg: Int, _ cg: Int, _ p: Int, sb: Bool = false) -> Tile {
        Tile(rows: r, columns: c, depth: d, rowGroups: rg, columnGroups: cg, padding: p, singleBuffered: sb)
    }

    /// Top-4 Pareto-optimal `0 B`-spill tiles on `applegpu_g17s` (kept <= 4 for ultra-fast <= 2s boot):
    /// C0 `#243` baseline (`20 KiB`, 1 TG/core), C1 high-occupancy `64x64 k32 DB` (`10 KiB`, 3 TG/core),
    /// C2 wide 8-active-SG `32x128 k32 SB` (`10 KiB`, 3 TG/core), C3 zero-reread `128x64 k64 SB` (`10 KiB`, 3 TG/core).
    static let highOccTile = tile(64, 64, 32, 2, 2, 8)
    static let wideSmallTile = tile(32, 128, 32, 2, 4, 8, sb: true)
    static let singleBuf128Tile = tile(128, 64, 64, 4, 2, 16, sb: true)
    static let uniformCandidates: [Tile] = [adaptiveTile, highOccTile, wideSmallTile, singleBuf128Tile]

    static func syntheticRouting(rows: Int, topK: Int, experts: Int) -> [UInt32] {
        let pairs = rows * topK
        let cap = min(rows, max(110, (pairs + experts - 1) / experts))
        let weights = (0 ..< experts).map { pow(Double(experts - $0) / Double(experts), 2.35) }
        let wSum = weights.reduce(0, +)
        let minC = pairs >= experts ? 1 : 0
        var counts = weights.map { min(cap, max(minC, Int(($0 / wSum * Double(pairs)).rounded()))) }
        var total = counts.reduce(0, +)
        var i = 0
        while total < pairs { if counts[i] < cap { counts[i] += 1; total += 1 }; i = (i + 1) % experts }
        i = experts - 1
        while total > pairs { if counts[i] > minC { counts[i] -= 1; total -= 1 }; i = (i - 1 + experts) % experts }
        var flat = [UInt32](repeating: 0, count: pairs)
        var pos = 0
        for e in 0 ..< experts {
            for _ in 0 ..< counts[e] {
                flat[(pos % rows) * topK + (pos / rows)] = UInt32(e)
                pos += 1
            }
        }
        return flat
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

    static func selectPlan(
        rows: Int, hidden: Int, dtype: DType, topK: Int, gateUp: Bank, down: Bank, allowSplit: Bool
    ) -> Plan? {
        if tileOverride != nil || envTile != nil || envDownTile != nil {
            guard let t = selectTile(
                rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down)
            else { return nil }
            let dt = (envDownTile != nil && tileOverride == nil
                && covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, tile: envDownTile!))
                ? envDownTile! : t
            return .uniform(up: t, down: dt)
        }
        let key = TuneKey(
            formatCode: gateUp.formatCode, upOutputs: gateUp.outputs, upInputs: gateUp.inputs,
            downOutputs: down.outputs, downInputs: down.inputs, experts: gateUp.experts, topK: topK)
        if let tuned = tunedPlans.get(key) {
            let ok: (Tile) -> Bool = {
                covers(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down, tile: $0)
            }
            switch tuned {
            case .uniform(let u, let d) where ok(u) && ok(d):
                return .uniform(up: u, down: d)
            case .split(let su, let lu, let sd, let ld) where ok(su) && ok(lu) && ok(sd) && ok(ld):
                return allowSplit && rows * topK > su.rows
                    ? .split(smallUp: su, largeUp: lu, smallDown: sd, largeDown: ld)
                    : .uniform(up: su, down: sd)
            default: break
            }
        }
        guard let t = selectTile(rows: rows, hidden: hidden, dtype: dtype, topK: topK, gateUp: gateUp, down: down)
        else { return nil }
        return .uniform(up: t, down: t)
    }

    /// Ultra-fast (<= 2s cold boot) load-time M5 Max autotuner called from `Inkling2Model.prepare()`.
    static func tuneIfNeeded(_ model: Inkling2Model) {
        guard active, tuneEnabled, tileOverride == nil, envTile == nil, envDownTile == nil else { return }
        let bEnv = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_PREFILL_TUNE_BUDGET"].flatMap(Double.init)
        let budgetNs: UInt64 = (bEnv != nil && bEnv! > 0) ? UInt64(bEnv! * 1e9) : 1_600_000_000
        let startNs = DispatchTime.now().uptimeNanoseconds
        var seen = Set<TuneKey>()
        var targets: [(TuneKey, Bank, Bank, Float, Float)] = []
        for layer in model.model.layers {
            guard let g = Bank(layer.mlp.experts.gateUp), let d = Bank(layer.mlp.experts.down) else { continue }
            let key = TuneKey(
                formatCode: g.formatCode, upOutputs: g.outputs, upInputs: g.inputs,
                downOutputs: d.outputs, downInputs: d.inputs, experts: g.experts, topK: layer.mlp.router.topK)
            if seen.insert(key).inserted && tunedPlans.get(key) == nil {
                targets.append((key, g, d, layer.mlp.gateSoftcap, layer.mlp.upSoftcap))
            }
        }
        guard !targets.isEmpty else { return }
        // Tune NVFP4 (20/24 layers) first so it always gets first pick of the <= 2s boot budget.
        targets.sort { ($0.0.formatCode == 1 ? 0 : 1) < ($1.0.formatCode == 1 ? 0 : 1) }
        func median3(_ body: () -> MLXArray) -> UInt64 {
            var s = [UInt64]()
            for _ in 0 ..< 3 {
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(body())
                s.append(DispatchTime.now().uptimeNanoseconds - t0)
            }
            s.sort()
            return s[1]
        }
        func bitEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
            let eq = all(a.view(dtype: .uint16) .== b.view(dtype: .uint16))
            eval(eq)
            return eq.item(Bool.self)
        }
        var priorUpHint: Tile? = nil
        var priorDnHint: Tile? = nil
        func orderedCands(_ hint: Tile?) -> [Tile] {
            let rest = Array(uniformCandidates.dropFirst())
            guard let h = hint, rest.contains(h) else { return rest }
            return [h] + rest.filter { $0 != h }
        }
        func tuneOne(key: TuneKey, gateUp: Bank, down: Bank, gateCap: Float, upCap: Float) {
            let (rows, hidden, topK, experts) = (512, gateUp.inputs, key.topK, key.experts)
            let pairs = rows * topK
            let ok: (Tile) -> Bool = {
                covers(rows: rows, hidden: hidden, dtype: .bfloat16, topK: topK, gateUp: gateUp, down: down, tile: $0)
            }
            guard ok(adaptiveTile) else { return }
            let flatIdx = MLXArray(syntheticRouting(rows: rows, topK: topK, experts: experts))
            let x = (sin(MLXArray(Int32(0) ..< Int32(rows * hidden)).asType(.float32) * 0.0137 + 0.5) * 1.25)
                .asType(.bfloat16).reshaped(rows, hidden)
            let wts = MLXArray(
                (0 ..< pairs).map { Float(1 + ($0 % topK)) / Float(topK * (topK + 1) / 2) }, [pairs])
            eval(flatIdx, x, wts)
            var plansByBM: [Int: [MLXArray]] = [:]
            func planFor(_ bm: Int) -> [MLXArray] {
                if let p = plansByBM[bm] { return p }
                let p = runPlan(flatIdx, rows: rows, topK: topK, experts: experts, bm: bm, bm2: 0,
                                maxTiles: maximumTiles(pairs: pairs, experts: experts, bm: bm), maxTiles2: 1)
                eval(p)
                plansByBM[bm] = p
                return p
            }
            func tuneDir(bank: Bank, up: Bool, hint: Tile?, inputForBM: (Int) -> MLXArray)
                -> (best: Tile, best128: Tile, wideOk: Bool, refCanon: MLXArray, refNs: UInt64, bestNs: UInt64)
            {
                func runT(_ t: Tile) -> (MLXArray, MLXArray) {
                    let p = planFor(t.rows)
                    let mt = maximumTiles(pairs: pairs, experts: experts, bm: t.rows)
                    return (runGemm(inputForBM(t.rows), tiles: p[0], order: p[2], bank: bank, up: up,
                                    rows: rows, topK: topK, tileCount: mt, gateCap: gateCap, upCap: upCap, useTile: t), p[3])
                }
                let (rw, rInv) = runT(adaptiveTile)
                let refCanon = take(rw, rInv, axis: 0)
                eval(refCanon)
                let refNs = median3 { runT(adaptiveTile).0 }
                var (best, bestNs) = (adaptiveTile, refNs)
                var (best128, best128Ns) = (adaptiveTile, refNs)
                var wideOk = false
                for cand in orderedCands(hint) {
                    if DispatchTime.now().uptimeNanoseconds - startNs >= budgetNs { break }
                    guard ok(cand) else { continue }
                    let (w, inv) = runT(cand)
                    guard bitEqual(take(w, inv, axis: 0), refCanon) else { continue }
                    if cand == wideSmallTile { wideOk = true }
                    let ns = median3 { runT(cand).0 }
                    if cand.rows == 128 && ns < best128Ns { best128 = cand; best128Ns = ns }
                    if ns < (best == adaptiveTile ? refNs * 99 / 100 : bestNs) { best = cand; bestNs = ns }
                }
                return (best, best128, wideOk, refCanon, refNs, bestNs)
            }
            let upR = tuneDir(bank: gateUp, up: true, hint: priorUpHint, inputForBM: { _ in x })
            var actByBM: [Int: MLXArray] = [:]
            let dnR = tuneDir(bank: down, up: false, hint: priorDnHint, inputForBM: { bm in
                if let a = actByBM[bm] { return a }
                let a = take(upR.refCanon, planFor(bm)[2], axis: 0)
                eval(a)
                actByBM[bm] = a
                return a
            })
            priorUpHint = priorUpHint ?? upR.best
            priorDnHint = priorDnHint ?? dnR.best
            var chosen: Plan = .uniform(up: upR.best, down: dnR.best)
            // Candidate 4 (zero extra GEMM compiles!): 2-class split reusing already-compiled `wideSmallTile` + `best128`.
            if DispatchTime.now().uptimeNanoseconds - startNs < budgetNs,
                upR.wideOk, dnR.wideOk, pairs > wideSmallTile.rows
            {
                let uRun = { runExpertsUniform(x, flatIndices: flatIdx, weights: wts, topK: topK, gateUp: gateUp,
                                               down: down, gateCap: gateCap, upCap: upCap,
                                               upTile: upR.best, downTile: dnR.best, presorted: true) }
                let uWarm = uRun()
                eval(uWarm)
                let bestEndNs = median3(uRun) * 98 / 100
                let sRun = { runExpertsSplit(x, flatIndices: flatIdx, weights: wts, topK: topK, gateUp: gateUp,
                                             down: down, gateCap: gateCap, upCap: upCap,
                                             smallUp: wideSmallTile, largeUp: upR.best128,
                                             smallDown: wideSmallTile, largeDown: dnR.best128, presorted: true) }
                if bitEqual(sRun(), uWarm), median3(sRun) < bestEndNs {
                    chosen = .split(smallUp: wideSmallTile, largeUp: upR.best128,
                                    smallDown: wideSmallTile, largeDown: dnR.best128)
                }
            }
            tunedPlans.set(key, chosen)
            if tuneLog {
                let fn = key.formatCode == 1 ? "nvfp4" : (key.formatCode == 2 ? "mxfp8" : "dense")
                FileHandle.standardError.write(Data(
                    "[Inkling2MoEPrefill.tune] \(fn): up \(upR.refNs/1000)us->\(upR.bestNs/1000)us dn \(dnR.refNs/1000)us->\(dnR.bestNs/1000)us plan=\(chosen)\n".utf8))
            }
            eval()
            Memory.clearCache()
        }
        for (k, g, d, gc, uc) in targets {
            if DispatchTime.now().uptimeNanoseconds - startNs >= budgetNs { break }
            tuneOne(key: k, gateUp: g, down: d, gateCap: gc, upCap: uc)
        }
        eval()
        Memory.clearCache()
    }

    /// `Inkling2SparseMoE` for a prefill call: the module's router, then the
    /// grouped kernels. Nil when the kernels are off or do not cover the call.
    static func sparseMoE(_ moe: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray? {
        guard active, let gateUp = Bank(moe.experts.gateUp), let down = Bank(moe.experts.down)
        else { return nil }
        let shape = x.shape
        let flat = x.reshaped(-1, shape.last!)
        guard let plan = selectPlan(
            rows: flat.dim(0), hidden: flat.dim(1), dtype: x.dtype, topK: moe.router.topK,
            gateUp: gateUp, down: down, allowSplit: Inkling2Diagnostics.section == nil)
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
        let pairs = flat.dim(0) * moe.router.topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32)).reshaped(pairs)
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        switch plan {
        case .uniform(let upTile, let downTile):
            return runExpertsUniform(
                flat, flatIndices: flatIndices, weights: w, topK: moe.router.topK,
                gateUp: gateUp, down: down, gateCap: moe.gateSoftcap, upCap: moe.upSoftcap,
                upTile: upTile, downTile: downTile, presorted: presorted
            ).reshaped(shape)
        case .split(let su, let lu, let sd, let ld):
            return runExpertsSplit(
                flat, flatIndices: flatIndices, weights: w, topK: moe.router.topK,
                gateUp: gateUp, down: down, gateCap: moe.gateSoftcap, upCap: moe.upSoftcap,
                smallUp: su, largeUp: lu, smallDown: sd, largeDown: ld, presorted: presorted
            ).reshaped(shape)
        }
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
        guard let plan = selectPlan(
            rows: b * l, hidden: hidden, dtype: x.dtype, topK: topK,
            gateUp: gateUp, down: down, allowSplit: true)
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
        let (projected, projected2, invOrder, isSplit): (MLXArray, MLXArray, MLXArray, Bool) = {
            switch plan {
            case .uniform(let u, let d):
                let r = expertsProjected(
                    flat, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                    gateCap: moe.gateSoftcap, upCap: moe.upSoftcap, tile: u, downTileOverride: d)
                return (r.projected, constants.dummy(x.dtype), r.invOrder, false)
            case .split(let su, let lu, let sd, let ld):
                let r = expertsProjectedSplit(
                    flat, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                    gateCap: moe.gateSoftcap, upCap: moe.upSoftcap,
                    smallUp: su, largeUp: lu, smallDown: sd, largeDown: ld)
                return (r.small, r.large, r.invOrder, true)
            }
        }()
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        let chunks = (l + bt - 1) / bt
        let twCode = conv.weight.dtype == .float32 ? 2 : (conv.weight.dtype == .float16 ? 1 : 0)
        let key = Key(
            kind: 4,
            format: (kConv << 6) | (twCode << 3) | (isSplit ? 4 : 0) | (presorted ? 2 : 0) | (hasPrev ? 1 : 0),
            n: hidden, k: b, experts: l, topK: topK, rows: b * l, tile: Tile())
        let launch = launches.launch(key) {
            combinePostMLPKernel.prepare(
                template: [
                    ("T", x.dtype), ("TW", conv.weight.dtype), ("N", hidden), ("TOPK", topK),
                    ("KCONV", kConv), ("BT", bt), ("HAS_PREV", hasPrev), ("SORTED_ASC", presorted),
                    ("SPLIT", isSplit), ("DIV", Inkling2StageFusion.bits(sqrt(Float(kConv + 1)))),
                ],
                grid: ((hidden / 4 + 63) / 64 * 64, chunks * b, 1), threadGroup: (64, 1, 1),
                outputShapes: [[b, l, hidden], [b, kConv - 1, hidden]], outputDTypes: [dtype, x.dtype])
        }
        let out = launch([
            projected, projected2, flatIndices, invOrder, w, prev, conv.weight,
            residual.reshaped(b, l, hidden),
        ])
        state.setConvState(slot: slot, .postMLP, out[1], input: out[0])
        return (out[0], out[1])
    }

    static func runPlan(
        _ flatIndices: MLXArray, rows: Int, topK: Int, experts: Int,
        bm: Int, bm2: Int, maxTiles: Int, maxTiles2: Int
    ) -> [MLXArray] {
        let p = rows * topK
        return launches.launch(Key(kind: 0, format: bm2, n: maxTiles, k: maxTiles2, experts: experts,
                                   topK: topK, rows: rows, tile: Tile(rows: bm, padding: 16))) {
            planKernel.prepare(
                template: [("E", experts), ("BM", bm), ("BM2", bm2), ("MAXT", maxTiles), ("MAXT2", maxTiles2)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maxTiles * 4], [bm2 > 0 ? maxTiles2 * 4 : 4], [p], [p]],
                outputDTypes: [.int32, .int32, .int32, .int32])
        }([flatIndices])
    }

    static func runPlanSplit(
        _ flatIndices: MLXArray, rows: Int, topK: Int, experts: Int,
        smallBM: Int, largeBM: Int, maxSmall: Int, maxLarge: Int
    ) -> [MLXArray] {
        let p = rows * topK
        return launches.launch(Key(kind: 7, format: largeBM, n: maxSmall, k: maxLarge, experts: experts,
                                   topK: topK, rows: rows, tile: Tile(rows: smallBM, padding: 16))) {
            planSplitKernel.prepare(
                template: [("E", experts), ("SBM", smallBM), ("LBM", largeBM), ("MAXS", maxSmall), ("MAXL", maxLarge)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maxSmall * 4], [maxLarge * 4], [p], [p], [p]],
                outputDTypes: [.int32, .int32, .int32, .int32, .int32])
        }([flatIndices])
    }

    static func runGemm(
        _ input: MLXArray, tiles: MLXArray, order: MLXArray, bank: Bank, up: Bool,
        rows: Int, topK: Int, tileCount: Int, gateCap: Float, upCap: Float, useTile: Tile
    ) -> MLXArray {
        let (n, k, pairs, experts) = (bank.outputs, bank.inputs, rows * topK, bank.experts)
        let table = up && input.dtype == .bfloat16 && useActivationFactors && pairs >= 1024
            && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
        let key = Key(kind: table ? 5 : (up ? 1 : 2), format: bank.formatCode | (tileCount << 4),
                      n: n, k: k, experts: experts, topK: topK, rows: rows, tile: useTile)
        let nTiles = n / useTile.columns
        let launch = launches.launch(key) {
            gemmKernel.prepare(
                template: [
                    ("T", input.dtype), ("FMT", bank.formatCode), ("N", n), ("K", k), ("E", experts), ("TOPK", topK),
                    ("BM", useTile.rows), ("BN", useTile.columns), ("BK", useTile.depth), ("WM", useTile.rowGroups),
                    ("WN", useTile.columnGroups), ("PAD", useTile.padding), ("RELAX", true), ("UP", up),
                    ("TABLE", table), ("SB", useTile.singleBuffered),
                ],
                grid: (nTiles * useTile.threads, tileCount, 1), threadGroup: (useTile.threads, 1, 1),
                outputShapes: [[pairs, up ? n / 2 : n]], outputDTypes: [input.dtype])
        }
        return launch([
            input, tiles, order, bank.weight, bank.scales ?? constants.bytes, bank.globalScale ?? constants.ones,
            table ? constants.activationFactors(gateCap, upCap) : constants.caps(gateCap, upCap),
        ])[0]
    }

    static func expertsProjected(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, downTileOverride: Tile? = nil
    ) -> (projected: MLXArray, invOrder: MLXArray) {
        let (rows, experts) = (x.dim(0), gateUp.experts)
        let pairs = rows * topK
        let downTile = downTileOverride ?? (
            envDownTile != nil && tileOverride == nil
                && covers(rows: rows, hidden: x.dim(1), dtype: x.dtype, topK: topK, gateUp: gateUp, down: down, tile: envDownTile!)
                ? envDownTile! : tile)
        let upMax = maximumTiles(pairs: pairs, experts: experts, bm: tile.rows)
        let dual = downTile.rows != tile.rows
        let dnMax = dual ? maximumTiles(pairs: pairs, experts: experts, bm: downTile.rows) : upMax
        let plan = runPlan(flatIndices, rows: rows, topK: topK, experts: experts,
                           bm: tile.rows, bm2: dual ? downTile.rows : 0, maxTiles: upMax, maxTiles2: dual ? dnMax : 1)
        Inkling2Diagnostics.section?("moe-sort", [plan[0], plan[2], plan[3]])
        let act = runGemm(x, tiles: plan[0], order: plan[2], bank: gateUp, up: true,
                          rows: rows, topK: topK, tileCount: upMax, gateCap: gateCap, upCap: upCap, useTile: tile)
        Inkling2Diagnostics.section?("moe-gate-up+act", [act])
        let proj = runGemm(act, tiles: dual ? plan[1] : plan[0], order: plan[2], bank: down, up: false,
                           rows: rows, topK: topK, tileCount: dnMax, gateCap: gateCap, upCap: upCap, useTile: downTile)
        Inkling2Diagnostics.section?("moe-down", [proj])
        return (proj, plan[3])
    }

    static func expertsProjectedSplit(
        _ x: MLXArray, flatIndices: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, smallUp: Tile, largeUp: Tile, smallDown: Tile, largeDown: Tile
    ) -> (small: MLXArray, large: MLXArray, invOrder: MLXArray) {
        let (rows, experts) = (x.dim(0), gateUp.experts)
        let b = splitTileBounds(pairs: rows * topK, experts: experts, smallBM: smallUp.rows, largeBM: largeUp.rows)
        let plan = runPlanSplit(flatIndices, rows: rows, topK: topK, experts: experts,
                                smallBM: smallUp.rows, largeBM: largeUp.rows, maxSmall: b.small, maxLarge: b.large)
        let actS = runGemm(x, tiles: plan[0], order: plan[2], bank: gateUp, up: true,
                           rows: rows, topK: topK, tileCount: b.small, gateCap: gateCap, upCap: upCap, useTile: smallUp)
        let actL = runGemm(x, tiles: plan[1], order: plan[3], bank: gateUp, up: true,
                           rows: rows, topK: topK, tileCount: b.large, gateCap: gateCap, upCap: upCap, useTile: largeUp)
        let projS = runGemm(actS, tiles: plan[0], order: plan[2], bank: down, up: false,
                            rows: rows, topK: topK, tileCount: b.small, gateCap: gateCap, upCap: upCap, useTile: smallDown)
        let projL = runGemm(actL, tiles: plan[1], order: plan[3], bank: down, up: false,
                            rows: rows, topK: topK, tileCount: b.large, gateCap: gateCap, upCap: upCap, useTile: largeDown)
        return (projS, projL, plan[4])
    }

    static func runCombine(
        y: MLXArray, y2: MLXArray, flatIndices: MLXArray, invOrder: MLXArray, weights: MLXArray,
        rows: Int, hidden: Int, topK: Int, dtype: DType, presorted: Bool, split: Bool
    ) -> MLXArray {
        let tg = min(512, max(32, ((hidden / 8 + 31) / 32) * 32))
        let combine = launches.launch(
            Key(kind: 3, format: (split ? 2 : 0) | (presorted ? 1 : 0), n: hidden, k: 0, experts: 0,
                topK: topK, rows: rows, tile: Tile())
        ) {
            combineKernel.prepare(
                template: [("T", dtype), ("N", hidden), ("TOPK", topK), ("SORTED_ASC", presorted), ("SPLIT", split)],
                grid: (tg, rows, 1), threadGroup: (tg, 1, 1), outputShapes: [[rows, hidden]], outputDTypes: [dtype])
        }
        return combine([y, y2, flatIndices, invOrder, weights])[0]
    }

    static func runExpertsUniform(
        _ x: MLXArray, flatIndices: MLXArray, weights: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, upTile: Tile, downTile: Tile, presorted: Bool
    ) -> MLXArray {
        let (proj, inv) = expertsProjected(x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                                           gateCap: gateCap, upCap: upCap, tile: upTile, downTileOverride: downTile)
        return runCombine(y: proj, y2: constants.dummy(x.dtype), flatIndices: flatIndices, invOrder: inv,
                          weights: weights, rows: x.dim(0), hidden: x.dim(1), topK: topK, dtype: x.dtype,
                          presorted: presorted, split: false)
    }

    static func runExpertsSplit(
        _ x: MLXArray, flatIndices: MLXArray, weights: MLXArray, topK: Int, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, smallUp: Tile, largeUp: Tile, smallDown: Tile, largeDown: Tile, presorted: Bool
    ) -> MLXArray {
        let (ps, pl, inv) = expertsProjectedSplit(x, flatIndices: flatIndices, topK: topK, gateUp: gateUp, down: down,
                                                  gateCap: gateCap, upCap: upCap, smallUp: smallUp, largeUp: largeUp,
                                                  smallDown: smallDown, largeDown: largeDown)
        return runCombine(y: ps, y2: pl, flatIndices: flatIndices, invOrder: inv, weights: weights,
                          rows: x.dim(0), hidden: x.dim(1), topK: topK, dtype: x.dtype,
                          presorted: presorted, split: true)
    }

    /// The routed experts of `x` `[R, H]` for `indices` `[R, topK]` (distinct
    /// per row) and FP32 route `weights` `[R, topK]`; `[R, H]` in `x.dtype`.
    /// The caller checks `covers`.
    static func experts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Bank, down: Bank,
        gateCap: Float, upCap: Float, tile: Tile, presorted: Bool = false
    ) -> MLXArray {
        let (rows, topK) = (x.dim(0), indices.dim(1))
        let pairs = rows * topK
        let flatIndices = (indices.dtype == .uint32 ? indices : indices.asType(.uint32)).reshaped(pairs)
        let w = (weights.dtype == .float32 ? weights : weights.asType(.float32)).reshaped(pairs)
        return runExpertsUniform(
            x, flatIndices: flatIndices, weights: w, topK: topK, gateUp: gateUp, down: down,
            gateCap: gateCap, upCap: upCap, upTile: tile, downTile: tile, presorted: presorted)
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
    /// (expert, first, count, 0) row per tile of at most BM pairs in 4-bucket
    /// heavy-first LPT order (>64, 33..64, 17..32, 1..16), expert -1 past the last
    /// (`BM2 > 0` also emits `tiles2` for Down).
    static let planKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan", inputNames: ["idx"],
        outputNames: ["tiles", "tiles2", "order", "inv"],
        source: #"""
threadgroup atomic_int counts[E];
threadgroup int ntiles;
threadgroup int ntiles2;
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
    int pairs = 0, chunks2 = 0;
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
        if constexpr (BM2 > 0) chunks2 += (c + BM2 - 1) / BM2;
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
    int item2 = BM2 > 0 ? simd_prefix_exclusive_sum(chunks2) : 0;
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
            if constexpr (BM2 > 0) {
                for (int q = 0; q * BM2 < tot[j]; q++) {
                    *reinterpret_cast<device int4*>(tiles2 + (item2 + q) * 4) =
                        int4(x, at + q * BM2, min(BM2, tot[j] - q * BM2), 0);
                }
                item2 += (tot[j] + BM2 - 1) / BM2;
            }
            at += tot[j];
        }
    }
    if (lane == 31) { ntiles = t0 + t1 + t2 + t3; if constexpr (BM2 > 0) ntiles2 = item2; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) {
    const uint e = idx[i];
    const int slot = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    order[slot] = i;
    inv[i] = slot;
}
for (int row = ntiles + tid; row < MAXT; row += nt) {
    *reinterpret_cast<device int4*>(tiles + row * 4) = int4(-1, 0, 0, 0);
}
if constexpr (BM2 > 0) {
    for (int row = ntiles2 + tid; row < MAXT2; row += nt) {
        *reinterpret_cast<device int4*>(tiles2 + row * 4) = int4(-1, 0, 0, 0);
    }
}
"""#)

    /// 2-class count-aware GPU bucketed planner: `1..SBM` -> `stiles`/`sorder` (`inv>=0`), `>SBM` -> `ltiles`/`lorder` (`inv=~slot<0`).
    static let planSplitKernel = MLXFast.metalKernel(
        name: "inkling2_moe_prefill_plan_split", inputNames: ["idx"],
        outputNames: ["stiles", "ltiles", "sorder", "lorder", "inv"],
        source: #"""
threadgroup atomic_int counts[E];
threadgroup uchar is_large[E];
threadgroup int nstiles, nltiles;
constexpr int EPL = (E + 31) / 32;
const int tid = int(thread_index_in_threadgroup), nt = int(threads_per_threadgroup.x), P = int(idx_shape[0]);
for (int e = tid; e < E; e += nt) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) atomic_fetch_add_explicit(&counts[idx[i]], 1, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    const int lane = int(thread_index_in_simdgroup);
    int tot[EPL];
    int spairs = 0, lpairs = 0, schunks = 0, lchunks = 0;
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        const int c = x < E ? atomic_load_explicit(&counts[x], memory_order_relaxed) : 0;
        tot[j] = c;
        if (c > 0 && c <= SBM) { spairs += c; schunks += 1; }
        else if (c > SBM) { lpairs += c; lchunks += (c + LBM - 1) / LBM; }
    }
    int sat = simd_prefix_exclusive_sum(spairs), lat = simd_prefix_exclusive_sum(lpairs);
    int sitem = simd_prefix_exclusive_sum(schunks), litem = simd_prefix_exclusive_sum(lchunks);
    for (int j = 0; j < EPL; j++) {
        const int x = lane * EPL + j;
        if (x < E) {
            const int c = tot[j];
            if (c > 0 && c <= SBM) {
                is_large[x] = 0;
                atomic_store_explicit(&counts[x], sat, memory_order_relaxed);
                *reinterpret_cast<device int4*>(stiles + sitem * 4) = int4(x, sat, c, 0);
                sat += c; sitem += 1;
            } else if (c > SBM) {
                is_large[x] = 1;
                atomic_store_explicit(&counts[x], lat, memory_order_relaxed);
                for (int q = 0; q * LBM < c; q++)
                    *reinterpret_cast<device int4*>(ltiles + (litem + q) * 4) =
                        int4(x, lat + q * LBM, min(LBM, c - q * LBM), 0);
                lat += c; litem += (c + LBM - 1) / LBM;
            } else { is_large[x] = 0; }
        }
    }
    if (lane == 31) { nstiles = sitem; nltiles = litem; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < P; i += nt) {
    const uint e = idx[i];
    const int slot = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    if (is_large[e]) { lorder[slot] = i; inv[i] = ~slot; }
    else { sorder[slot] = i; inv[i] = slot; }
}
for (int row = nstiles + tid; row < MAXS; row += nt) *reinterpret_cast<device int4*>(stiles + row * 4) = int4(-1, 0, 0, 0);
for (int row = nltiles + tid; row < MAXL; row += nt) *reinterpret_cast<device int4*>(ltiles + row * 4) = int4(-1, 0, 0, 0);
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
constexpr bool FAST1 = (UPT == 1);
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
const bool active_w = EXACT1 || (int(tid) < BN * UPR);
const int wrow = FAST1 && active_w ? (int(tid) / UPR) : 0;
const int wc = FAST1 && active_w ? (int(tid) % UPR) : 0;
const size_t grow1 = size_t(expert) * N + size_t(n0 + wrow);
const device uchar* wp_base = FMT == 1 ? (wb + grow1 * (K / 2) + size_t(wc * 8))
    : (FMT == 2 ? (wb + grow1 * K + size_t(wc * 16)) : (wb + (grow1 * K + size_t(wc * 8)) * 2));
const device uchar* scp_base = FMT == 1 ? (sc + grow1 * (K / 16) + size_t(wc))
    : (FMT == 2 ? (sc + grow1 * (K / 32) + size_t((wc * 16) / 32)) : sc);
const int ws_off = wrow * LDW + wc * moe::unit_values<FMT>();
if constexpr (FAST1) {
    if (active_w) {
        moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, 0);
        moe::store_one<T, FMT>(ws + ws_off, u[0]);
    }
} else {
    moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, 0, tid);
    moe::store<T, FMT, BN, BK, LDW, NT, UPT>(ws, u, tid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int wp_sg = (sn * SN + fc.y) * LDW + fc.x;
for (int kb = 0; kb < KB; kb++) {
    const threadgroup T* cur = SB ? ws : (ws + (kb & 1) * (BN * LDW));
    threadgroup T* nxt = SB ? ws : (ws + ((kb + 1) & 1) * (BN * LDW));
    const bool more = kb + 1 < KB;
    if (more) {
        if constexpr (FAST1) {
            if (active_w) moe::fetch_at<FMT, BK>(u[0], wp_base, scp_base, kb + 1);
        } else {
            moe::fetch<FMT, BN, BK, NT, N, K, UPT>(u, wb, sc, expert, n0, (kb + 1) * BK, tid);
        }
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
        if constexpr (SB) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FAST1) {
            if (active_w) moe::store_one<T, FMT>(nxt + ws_off, u[0]);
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
        name: "inkling2_moe_prefill_combine", inputNames: ["y", "y2", "idx", "inv", "wts"],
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
        const device T* src;
        if constexpr (SPLIT) {
            const int sr = slots[k];
            src = (sr < 0 ? (y2 + size_t(~sr) * N) : (y + size_t(sr) * N)) + n;
        } else {
            src = y + size_t(slots[k]) * N + n;
        }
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
        inputNames: ["y", "y2", "idx", "inv", "wts", "prev", "taps", "res"],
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
            if constexpr (SPLIT) {
                const int sr = s_row[base + k];
                vv[k] = *(const device vec<T, 4>*)((sr < 0 ? (y2 + size_t(~sr) * N) : (y + size_t(sr) * N)) + n);
            } else {
                vv[k] = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            }
            ww[k] = s_wt[base + k];
        }
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < TOPK; ++k) {
            const float wt = ww[k];
            s = s + float4(float(vv[k][0]) * wt, float(vv[k][1]) * wt, float(vv[k][2]) * wt, float(vv[k][3]) * wt);
        }
    } else {
        for (int k = 0; k < TOPK; ++k) {
            vec<T, 4> v;
            if constexpr (SPLIT) {
                const int sr = s_row[base + k];
                v = *(const device vec<T, 4>*)((sr < 0 ? (y2 + size_t(~sr) * N) : (y + size_t(sr) * N)) + n);
            } else {
                v = *(const device vec<T, 4>*)(y + size_t(s_row[base + k]) * N + n);
            }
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
inline void store_one(threadgroup T* dst_t, thread const wunit_t<FMT>& u) {
    threadgroup uint4* dst = (threadgroup uint4*)dst_t;
    if constexpr (FMT == 1) {
        const uint sb = u.s;
        const float s14 = float(as_type<half>(ushort(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8)))) * 4194304.0f;
        const uint w0 = u.d.x;
        {
            const float2 a0 = e2m1_pair(w0) * s14;
            const float2 a1 = e2m1_pair(w0 >> 4) * s14;
            const float2 a2 = e2m1_pair(w0 >> 8) * s14;
            const float2 a3 = e2m1_pair(w0 >> 12) * s14;
            dst[0] = uint4(pack2(a0.x, a1.x), pack2(a2.x, a3.x), pack2(a0.y, a1.y), pack2(a2.y, a3.y));
        }
        const uint w1 = u.d.y;
        {
            const float2 b0 = e2m1_pair(w1) * s14;
            const float2 b1 = e2m1_pair(w1 >> 4) * s14;
            const float2 b2 = e2m1_pair(w1 >> 8) * s14;
            const float2 b3 = e2m1_pair(w1 >> 12) * s14;
            dst[1] = uint4(pack2(b0.x, b1.x), pack2(b2.x, b3.x), pack2(b0.y, b1.y), pack2(b2.y, b3.y));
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
            dst[hi] = uint4(p[0], p[1], p[2], p[3]);
        }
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
}  // namespace moe

"""#
}
