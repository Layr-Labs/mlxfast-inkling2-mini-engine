// Load-time bit-checked autotuner for Inkling 2 Mini on Apple Silicon (M5 Max).
// Runs once during untimed engine init (`prewarmVerifyPipelines`) on the real loaded
// target weights: every candidate geometry is verified 0-bit-mismatch identical via
// raw integer-bit comparison against the baseline default before being timed
// round-robin, and adopted ONLY if strictly bit-identical AND >= 3% faster.
import Foundation
import MLX
import MLXLMCommon

enum Inkling2Autotuner {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_AUTOTUNE"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Minimum relative speedup required to adopt a candidate over the incumbent (3%).
    private static let minGainRatio: Double = 0.97
    private static let lock = NSLock()
    private nonisolated(unsafe) static var hasRun = false

    /// Deterministic pseudo-random BF16 activations `[rows, cols]` in `[-0.5, 0.5]`.
    private static func seededActivations(rows: Int, cols: Int, dtype: DType, seed: UInt64 = 0x9E37_79B9_7F4A_7C15) -> MLXArray {
        var x = seed
        var vals = [Float](repeating: 0, count: rows * cols)
        for i in 0 ..< vals.count {
            x &+= 0x9E37_79B9_7F4A_7C15
            var z = x
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z = z ^ (z >> 31)
            let u = Float(z & 0xFFFF) / 65536.0 - 0.5
            vals[i] = u
        }
        let arr = MLXArray(vals, [rows, cols]).asType(dtype)
        eval(arr)
        return arr
    }

    /// Deterministic top-K routing `[rows, topK]` (distinct per row, realistic overlap).
    private static func seededRouting(rows: Int, topK: Int, experts: Int, overlap: Bool) -> (indices: MLXArray, weights: MLXArray) {
        var idx = [UInt32](repeating: 0, count: rows * topK)
        var wts = [Float](repeating: 1.0 / Float(topK), count: rows * topK)
        for r in 0 ..< rows {
            var chosen: [UInt32] = []
            chosen.reserveCapacity(topK)
            var s = UInt64(r + 1) &* 0x517C_C1B7_2722_0A95
            for k in 0 ..< topK {
                var e: UInt32
                if overlap && k < 3 {
                    // Shared hot experts across consecutive tokens (matches field U(4)~22, U(8)~36).
                    e = UInt32((k * 17 + (r / 3) * 5) % experts)
                } else {
                    s = s &* 6364136223846793005 &+ 1442695040888963407
                    e = UInt32((s >> 33) % UInt64(experts))
                }
                while chosen.contains(e) {
                    e = UInt32((Int(e) + 1) % experts)
                }
                chosen.append(e)
                idx[r * topK + k] = e
                wts[r * topK + k] = Float(topK - k) / Float(topK * (topK + 1) / 2)
            }
        }
        let iArr = MLXArray(idx, [rows, topK])
        let wArr = MLXArray(wts, [rows, topK])
        eval(iArr, wArr)
        return (iArr, wArr)
    }

    /// Bitwise-exact equality check (raw 16-bit/32-bit integer patterns so +/-0.0 and NaN match).
    private static func exactBitsEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.shape == b.shape, a.dtype == b.dtype else { return false }
        let ca = contiguous(a)
        let cb = contiguous(b)
        switch ca.dtype {
        case .bfloat16, .float16:
            return all(ca.view(dtype: .uint16) .== cb.view(dtype: .uint16)).item(Bool.self)
        case .float32:
            return all(ca.view(dtype: .uint32) .== cb.view(dtype: .uint32)).item(Bool.self)
        case .uint32, .int32:
            return all(ca .== cb).item(Bool.self)
        default:
            return arrayEqual(ca, cb).item(Bool.self)
        }
    }

    /// Round-robin median GPU time comparison of `candidate` vs `incumbent` (returns candidate/incumbent ratio).
    private static func roundRobinRatio(
        warmup: Int = 2, trials: Int = 5,
        incumbent: () -> MLXArray,
        candidate: () -> MLXArray
    ) -> (incumbentSec: Double, candidateSec: Double) {
        for _ in 0 ..< warmup {
            eval(incumbent())
            eval(candidate())
        }
        var incTimes: [Double] = []
        var candTimes: [Double] = []
        incTimes.reserveCapacity(trials)
        candTimes.reserveCapacity(trials)
        for t in 0 ..< trials {
            if t % 2 == 0 {
                let t0 = CFAbsoluteTimeGetCurrent()
                eval(incumbent())
                let t1 = CFAbsoluteTimeGetCurrent()
                eval(candidate())
                let t2 = CFAbsoluteTimeGetCurrent()
                incTimes.append(t1 - t0)
                candTimes.append(t2 - t1)
            } else {
                let t0 = CFAbsoluteTimeGetCurrent()
                eval(candidate())
                let t1 = CFAbsoluteTimeGetCurrent()
                eval(incumbent())
                let t2 = CFAbsoluteTimeGetCurrent()
                candTimes.append(t1 - t0)
                incTimes.append(t2 - t1)
            }
        }
        incTimes.sort()
        candTimes.sort()
        return (incTimes[trials / 2], candTimes[trials / 2])
    }

    /// Runs all load-time bit-checked autotuners once on the loaded model.
    static func tuneIfNeeded(model: Inkling2Model) {
        guard enabled else { return }
        let shouldRun = lock.withLock { () -> Bool in
            if hasRun { return false }
            hasRun = true
            return true
        }
        guard shouldRun else { return }
        let layers = model.model.layers
        let cfg = model.configuration.text
        let dtype = model.model.embedding.weight.dtype
        // Skip tiny synthetic unit-test models.
        guard layers.count >= 4, cfg.hiddenSize >= 1024, dtype == .bfloat16 else { return }

        // Representative NVFP4 (layer 0) and MXFP8 (last layer) expert banks.
        let nvfp4Layer = layers.first {
            (Inkling2Kernels.weights(of: $0.mlp.experts.gateUp)?.format) == .nvfp4
        }
        let mxfp8Layer = layers.first {
            (Inkling2Kernels.weights(of: $0.mlp.experts.gateUp)?.format) == .mxfp8
        }

        tuneMoEPrefill(nvfp4Layer: nvfp4Layer, mxfp8Layer: mxfp8Layer, hidden: cfg.hiddenSize, dtype: dtype)
        tunePrefillGEMM(layer: layers[0], hidden: cfg.hiddenSize, dtype: dtype)
        tuneGroupedExperts(nvfp4Layer: nvfp4Layer, mxfp8Layer: mxfp8Layer, hidden: cfg.hiddenSize, dtype: dtype)
        tuneSerialExperts(nvfp4Layer: nvfp4Layer, mxfp8Layer: mxfp8Layer, hidden: cfg.hiddenSize, dtype: dtype)
        tuneDenseAndRouter(layer: layers[0], hidden: cfg.hiddenSize, dtype: dtype)
        tuneAttentionSubPartitions(layer: layers[0], cfg: cfg, dtype: dtype)
    }

    // MARK: 1. Prefill MoE NAX Tile (NVFP4 & MXFP8 independently)

    private static func tuneMoEPrefill(
        nvfp4Layer: Inkling2DecoderLayer?, mxfp8Layer: Inkling2DecoderLayer?,
        hidden: Int, dtype: DType
    ) {
        guard Inkling2MoEPrefill.active, !Inkling2MoEPrefill.hasEnvironmentTile else { return }
        let rows = 512
        let candidates: [Inkling2MoEPrefill.Tile] = [
            .init(rows: 32, columns: 64, depth: 64, rowGroups: 1, columnGroups: 2, padding: 8),
            .init(rows: 32, columns: 64, depth: 64, rowGroups: 1, columnGroups: 2, padding: 16),
            .init(rows: 64, columns: 64, depth: 64, rowGroups: 2, columnGroups: 2, padding: 8),
            .init(rows: 64, columns: 64, depth: 64, rowGroups: 2, columnGroups: 2, padding: 16),
            .init(rows: 32, columns: 128, depth: 32, rowGroups: 1, columnGroups: 4, padding: 8),
            .init(rows: 32, columns: 128, depth: 32, rowGroups: 1, columnGroups: 4, padding: 16),
            .init(rows: 64, columns: 128, depth: 32, rowGroups: 2, columnGroups: 4, padding: 8),
            .init(rows: 64, columns: 128, depth: 32, rowGroups: 2, columnGroups: 4, padding: 16),
            .init(rows: 32, columns: 64, depth: 64, rowGroups: 2, columnGroups: 2, padding: 8),
            .init(rows: 64, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 8),
        ]
        let x = seededActivations(rows: rows, cols: hidden, dtype: dtype, seed: 0x1111)

        func tuneOne(_ layer: Inkling2DecoderLayer) -> Inkling2MoEPrefill.Tile? {
            guard let gateUp = Inkling2MoEPrefill.Bank(layer.mlp.experts.gateUp),
                let down = Inkling2MoEPrefill.Bank(layer.mlp.experts.down)
            else { return nil }
            let topK = layer.mlp.router.topK
            let baseTile = Inkling2MoEPrefill.defaultTile
            guard Inkling2MoEPrefill.covers(
                rows: rows, hidden: hidden, dtype: dtype, topK: topK,
                gateUp: gateUp, down: down, tile: baseTile)
            else { return nil }
            let (indices, weights) = seededRouting(
                rows: rows, topK: topK, experts: gateUp.experts, overlap: true)
            let runTile: (Inkling2MoEPrefill.Tile) -> MLXArray = { tile in
                Inkling2MoEPrefill.experts(
                    x, indices: indices, weights: weights, gateUp: gateUp, down: down,
                    gateCap: layer.mlp.gateSoftcap, upCap: layer.mlp.upSoftcap, tile: tile)
            }
            let ref = runTile(baseTile)
            eval(ref)
            var bestTile = baseTile
            var adopted = false
            for cand in candidates where cand != baseTile {
                guard Inkling2MoEPrefill.covers(
                    rows: rows, hidden: hidden, dtype: dtype, topK: topK,
                    gateUp: gateUp, down: down, tile: cand)
                else { continue }
                let out = runTile(cand)
                eval(out)
                guard exactBitsEqual(out, ref) else { continue }
                let (incSec, candSec) = roundRobinRatio(
                    warmup: 1, trials: 5,
                    incumbent: { runTile(bestTile) },
                    candidate: { runTile(cand) })
                if candSec <= incSec * minGainRatio {
                    bestTile = cand
                    adopted = true
                }
            }
            return adopted ? bestTile : nil
        }

        if let nvfp4Layer, let best = tuneOne(nvfp4Layer) {
            Inkling2MoEPrefill.nvfp4AutotunedTile = best
        }
        if let mxfp8Layer, let best = tuneOne(mxfp8Layer) {
            Inkling2MoEPrefill.mxfp8AutotunedTile = best
        }
    }

    // MARK: 1B. Prefill Dense NAX GEMM Geometry (`Inkling2PrefillGEMM`)

    private static func tunePrefillGEMM(
        layer: Inkling2DecoderLayer, hidden: Int, dtype: DType
    ) {
        guard Inkling2PrefillGEMM.active else { return }
        let rows = 512
        let attn = layer.attention
        let wq = attn.queryProjection.weight
        let wo = attn.outputProjection.weight
        let xq = seededActivations(rows: rows, cols: hidden, dtype: dtype, seed: 0x1A1A)
        let xo = seededActivations(rows: rows, cols: wo.dim(1), dtype: dtype, seed: 0x1B1B)
        guard Inkling2PrefillGEMM.covers(xq, transposedWeight: wq),
            Inkling2PrefillGEMM.covers(xo, transposedWeight: wo)
        else { return }

        let base = Inkling2PrefillGEMM.defaultGeometry
        let candidates: [Inkling2PrefillGEMM.Geometry] = [
            .init(rowFragments: 2, columnPairs: 2, rowGroups: 2, columnGroups: 2),
            .init(rowFragments: 4, columnPairs: 1, rowGroups: 2, columnGroups: 4),
            .init(rowFragments: 2, columnPairs: 2, rowGroups: 4, columnGroups: 2),
            .init(rowFragments: 4, columnPairs: 2, rowGroups: 2, columnGroups: 2),
            .init(rowFragments: 1, columnPairs: 2, rowGroups: 4, columnGroups: 2),
        ]

        func runBoth(_ g: Inkling2PrefillGEMM.Geometry) -> (MLXArray, MLXArray)? {
            Inkling2PrefillGEMM.autotunedGeometry = g
            guard let yq = Inkling2PrefillGEMM.matmul(xq, transposedWeight: wq),
                let yo = Inkling2PrefillGEMM.matmul(xo, transposedWeight: wo)
            else { return nil }
            return (yq, yo)
        }

        guard let ref = runBoth(base) else {
            Inkling2PrefillGEMM.autotunedGeometry = nil
            return
        }
        eval(ref.0, ref.1)

        var best = base
        var adopted = false
        for cand in candidates where cand != base && cand.valid {
            guard let out = runBoth(cand) else { continue }
            eval(out.0, out.1)
            guard exactBitsEqual(out.0, ref.0), exactBitsEqual(out.1, ref.1) else { continue }
            let (incSec, candSec) = roundRobinRatio(
                warmup: 1, trials: 5,
                incumbent: {
                    let r = runBoth(best)!
                    return r.0[0, 0] + r.1[0, 0]
                },
                candidate: {
                    let r = runBoth(cand)!
                    return r.0[0, 0] + r.1[0, 0]
                })
            if candSec <= incSec * minGainRatio {
                best = cand
                adopted = true
            }
        }
        Inkling2PrefillGEMM.autotunedGeometry = adopted ? best : nil
    }

    // MARK: 2. Decode/Verify Grouped Expert GEMV (EXPERT_GROUP_*)

    private struct GroupExpertConfig: Equatable {
        let gru: Int
        let blockFrom: Int
        let blockForm: Int
        let tileAt: Int

        func apply() {
            Inkling2Kernels.expertGroupUpRowsPerLane = gru
            Inkling2Kernels.expertGroupBlockFrom = blockFrom
            Inkling2Kernels.expertGroupBlockForm = blockForm
            Inkling2Kernels.expertGroupTileAt = tileAt
        }
    }

    private static func tuneGroupedExperts(
        nvfp4Layer: Inkling2DecoderLayer?, mxfp8Layer: Inkling2DecoderLayer?,
        hidden: Int, dtype: DType
    ) {
        guard Inkling2Kernels.active, Inkling2Kernels.expertGroupGemv,
            let nvfp4Layer,
            let nvGU = Inkling2Kernels.weights(of: nvfp4Layer.mlp.experts.gateUp),
            let nvDN = Inkling2Kernels.weights(of: nvfp4Layer.mlp.experts.down)
        else { return }
        let topK = nvfp4Layer.mlp.router.topK
        let mxPair: (Inkling2ExpertWeights, Inkling2ExpertWeights, Float, Float)? = mxfp8Layer.flatMap { l in
            guard let gu = Inkling2Kernels.weights(of: l.mlp.experts.gateUp),
                let dn = Inkling2Kernels.weights(of: l.mlp.experts.down)
            else { return nil }
            return (gu, dn, l.mlp.gateSoftcap, l.mlp.upSoftcap)
        }

        let x4 = seededActivations(rows: 4, cols: hidden, dtype: dtype, seed: 0x2222)
        let r4 = seededRouting(rows: 4, topK: topK, experts: nvGU.experts, overlap: true)
        let x8 = seededActivations(rows: 8, cols: hidden, dtype: dtype, seed: 0x3333)
        let r8 = seededRouting(rows: 8, topK: topK, experts: nvGU.experts, overlap: true)

        let baseline = GroupExpertConfig(
            gru: Inkling2Kernels.expertGroupUpRowsPerLane,
            blockFrom: Inkling2Kernels.expertGroupBlockFrom,
            blockForm: Inkling2Kernels.expertGroupBlockForm,
            tileAt: Inkling2Kernels.expertGroupTileAt)
        let candidates: [GroupExpertConfig] = [
            .init(gru: 2, blockFrom: 9, blockForm: 4, tileAt: 4),
            .init(gru: 1, blockFrom: 2, blockForm: 4, tileAt: 0),
            .init(gru: 1, blockFrom: 2, blockForm: 4, tileAt: 4),
            .init(gru: 1, blockFrom: 2, blockForm: 2, tileAt: 0),
            .init(gru: 1, blockFrom: 2, blockForm: 3, tileAt: 4),
            .init(gru: 2, blockFrom: 2, blockForm: 4, tileAt: 0),
            .init(gru: 2, blockFrom: 2, blockForm: 4, tileAt: 4),
        ]

        func runNV(_ cfg: GroupExpertConfig, _ x: MLXArray, _ idx: MLXArray) -> MLXArray? {
            cfg.apply()
            return Inkling2Kernels.expertsUpDown(
                x, indices: idx, gateUp: nvGU, down: nvDN,
                gateCap: nvfp4Layer.mlp.gateSoftcap, upCap: nvfp4Layer.mlp.upSoftcap)
        }

        guard let ref4 = runNV(baseline, x4, r4.indices),
            let ref8 = runNV(baseline, x8, r8.indices)
        else {
            baseline.apply()
            return
        }
        eval(ref4, ref8)
        let refMX4: MLXArray? = mxPair.flatMap { mx in
            baseline.apply()
            let y = Inkling2Kernels.expertsUpDown(
                x4, indices: r4.indices, gateUp: mx.0, down: mx.1, gateCap: mx.2, upCap: mx.3)
            if let y { eval(y) }
            return y
        }

        var best = baseline
        for cand in candidates where cand != baseline {
            guard let out4 = runNV(cand, x4, r4.indices),
                let out8 = runNV(cand, x8, r8.indices)
            else { continue }
            eval(out4, out8)
            guard exactBitsEqual(out4, ref4), exactBitsEqual(out8, ref8) else { continue }
            if let mx = mxPair, let refMX4 {
                guard let outMX = Inkling2Kernels.expertsUpDown(
                    x4, indices: r4.indices, gateUp: mx.0, down: mx.1, gateCap: mx.2, upCap: mx.3)
                else { continue }
                eval(outMX)
                guard exactBitsEqual(outMX, refMX4) else { continue }
            }
            let (incSec, candSec) = roundRobinRatio(
                warmup: 2, trials: 5,
                incumbent: { runNV(best, x4, r4.indices)! },
                candidate: { runNV(cand, x4, r4.indices)! })
            if candSec <= incSec * minGainRatio {
                best = cand
            }
        }
        best.apply()
    }

    // MARK: 3. Serial 1-Row Expert GEMV (UP_ROWS, DOWN_ROWS)

    private static func tuneSerialExperts(
        nvfp4Layer: Inkling2DecoderLayer?, mxfp8Layer: Inkling2DecoderLayer?,
        hidden: Int, dtype: DType
    ) {
        guard Inkling2Kernels.active,
            let nvfp4Layer,
            let nvGU = Inkling2Kernels.weights(of: nvfp4Layer.mlp.experts.gateUp),
            let nvDN = Inkling2Kernels.weights(of: nvfp4Layer.mlp.experts.down)
        else { return }
        let x1 = seededActivations(rows: 1, cols: hidden, dtype: dtype, seed: 0x4444)
        let r1 = seededRouting(rows: 1, topK: nvfp4Layer.mlp.router.topK, experts: nvGU.experts, overlap: false)
        let baseUp = Inkling2Kernels.expertUpRowsPerLane
        let baseDn = Inkling2Kernels.expertDownRowsPerLane
        func run1(_ up: Int, _ dn: Int) -> MLXArray? {
            Inkling2Kernels.expertUpRowsPerLane = up
            Inkling2Kernels.expertDownRowsPerLane = dn
            return Inkling2Kernels.expertsUpDown(
                x1, indices: r1.indices, gateUp: nvGU, down: nvDN,
                gateCap: nvfp4Layer.mlp.gateSoftcap, upCap: nvfp4Layer.mlp.upSoftcap)
        }
        guard let ref1 = run1(baseUp, baseDn) else {
            Inkling2Kernels.expertUpRowsPerLane = baseUp
            Inkling2Kernels.expertDownRowsPerLane = baseDn
            return
        }
        eval(ref1)
        var best = (baseUp, baseDn)
        for cand in [(1, 1), (2, 1), (1, 2), (2, 2)] where cand != best {
            guard let out = run1(cand.0, cand.1) else { continue }
            eval(out)
            guard exactBitsEqual(out, ref1) else { continue }
            let (incSec, candSec) = roundRobinRatio(
                warmup: 2, trials: 5,
                incumbent: { run1(best.0, best.1)! },
                candidate: { run1(cand.0, cand.1)! })
            if candSec <= incSec * minGainRatio {
                best = cand
            }
        }
        Inkling2Kernels.expertUpRowsPerLane = best.0
        Inkling2Kernels.expertDownRowsPerLane = best.1
        // Confirm MXFP8 bit-exactness if present.
        if let mxfp8Layer, best != (baseUp, baseDn),
            let mxGU = Inkling2Kernels.weights(of: mxfp8Layer.mlp.experts.gateUp),
            let mxDN = Inkling2Kernels.weights(of: mxfp8Layer.mlp.experts.down)
        {
            Inkling2Kernels.expertUpRowsPerLane = baseUp
            Inkling2Kernels.expertDownRowsPerLane = baseDn
            let rRef = Inkling2Kernels.expertsUpDown(
                x1, indices: r1.indices, gateUp: mxGU, down: mxDN,
                gateCap: mxfp8Layer.mlp.gateSoftcap, upCap: mxfp8Layer.mlp.upSoftcap)
            Inkling2Kernels.expertUpRowsPerLane = best.0
            Inkling2Kernels.expertDownRowsPerLane = best.1
            let rNew = Inkling2Kernels.expertsUpDown(
                x1, indices: r1.indices, gateUp: mxGU, down: mxDN,
                gateCap: mxfp8Layer.mlp.gateSoftcap, upCap: mxfp8Layer.mlp.upSoftcap)
            if let rRef, let rNew {
                eval(rRef, rNew)
                if !exactBitsEqual(rRef, rNew) {
                    Inkling2Kernels.expertUpRowsPerLane = baseUp
                    Inkling2Kernels.expertDownRowsPerLane = baseDn
                }
            }
        }
    }

    // MARK: 4. Dense Transformed GEMV (MR vs 2D + XTG) & Fused Router OPG

    private static func tuneDenseAndRouter(
        layer: Inkling2DecoderLayer, hidden: Int, dtype: DType
    ) {
        guard Inkling2Kernels.active, Inkling2Kernels.fusedLayerActive else { return }
        let wo = layer.attention.outputProjection.weight
        let width = wo.dim(1)
        let attn = layer.attention
        let qkvSegs: [Inkling2Kernels.Segment] = [
            .init(input: 0, weight: attn.queryProjection.weight),
            .init(input: 0, weight: attn.relativeLinear.weight),
            .init(input: 0, weight: attn.sinkProjection.weight),
            .init(input: 0, weight: attn.outputGate.weight),
            .init(input: 0, weight: attn.keyProjection.weight),
            .init(input: 0, weight: attn.valueProjection.weight),
        ]
        if wo.dtype == dtype, width > 0 {
            let rows = 4
            let att = seededActivations(rows: rows, cols: width, dtype: dtype, seed: 0x5555)
            let prod = seededActivations(rows: rows, cols: width, dtype: dtype, seed: 0x6666)
            let segs = [Inkling2Kernels.Segment(input: 0, weight: wo)]
            let xVals = seededActivations(rows: rows, cols: hidden, dtype: .float32, seed: 0x5A5A)
                .reshaped(1, rows, hidden)
            let xParts = MLXArray.full([1, rows, 32], values: MLXArray(Float(1.0)), dtype: .float32)
            let xNorm = MLXArray.ones([hidden], dtype: dtype)
            eval(xVals, xParts, xNorm)
            let hasQKV = qkvSegs.allSatisfy { $0.weight.dtype == dtype && $0.weight.dim(1) == hidden }

            // Reference: R = 1 row-by-row ground truth (guarantees 100% serial equivalence).
            var refRows: [MLXArray] = []
            var refQKVRows: [MLXArray] = []
            for r in 0 ..< rows {
                if let y = Inkling2Kernels.transformedProduct(
                    .outputGate(attended: att[r ..< r + 1], products: prod[r ..< r + 1], offset: 0),
                    segs, k: width, dtype: dtype, outType: dtype)
                {
                    refRows.append(y)
                }
                if hasQKV,
                    let yq = Inkling2Kernels.transformedProduct(
                        .gateTails(
                            vals: xVals[0..., r ..< r + 1, 0...],
                            parts: xParts[0..., r ..< r + 1, 0...],
                            norms: [xNorm], eps: 1e-6),
                        qkvSegs, k: hidden, dtype: dtype, outType: dtype)
                {
                    refQKVRows.append(yq)
                }
            }
            if refRows.count == rows {
                let ref = concatenated(refRows, axis: 0)
                let refQKV = refQKVRows.count == rows ? concatenated(refQKVRows, axis: 0) : nil
                eval(ref)
                if let refQKV { eval(refQKV) }
                let origShared = Inkling2Kernels.transformedMultiRowShared
                let origTG = Inkling2Kernels.transformedThreadgroup
                func runX(_ shared: Bool, _ tg: Int) -> (MLXArray?, MLXArray?) {
                    Inkling2Kernels.transformedMultiRowShared = shared
                    Inkling2Kernels.transformedThreadgroup = tg
                    let yWo = Inkling2Kernels.transformedProduct(
                        .outputGate(attended: att, products: prod, offset: 0),
                        segs, k: width, dtype: dtype, outType: dtype)
                    let yQkv: MLXArray? =
                        hasQKV
                        ? Inkling2Kernels.transformedProduct(
                            .gateTails(vals: xVals, parts: xParts, norms: [xNorm], eps: 1e-6),
                            qkvSegs, k: hidden, dtype: dtype, outType: dtype)
                        : nil
                    return (yWo, yQkv)
                }
                var best = (origShared, origTG)
                let defPair = runX(origShared, origTG)
                if let d0 = defPair.0 {
                    eval(d0)
                    var ok = exactBitsEqual(d0, ref)
                    if let d1 = defPair.1, let refQKV {
                        eval(d1)
                        ok = ok && exactBitsEqual(d1, refQKV)
                    }
                    if !ok { best = (false, origTG) }
                }
                for cand in [(true, 256), (true, 128), (true, 64), (false, 256), (false, 128)] where cand != best {
                    let out = runX(cand.0, cand.1)
                    guard let o0 = out.0 else { continue }
                    eval(o0)
                    guard exactBitsEqual(o0, ref) else { continue }
                    if let o1 = out.1, let refQKV {
                        eval(o1)
                        guard exactBitsEqual(o1, refQKV) else { continue }
                    }
                    let (incSec, candSec) = roundRobinRatio(
                        warmup: 2, trials: 5,
                        incumbent: {
                            let p = runX(best.0, best.1)
                            return p.1 ?? p.0!
                        },
                        candidate: {
                            let p = runX(cand.0, cand.1)
                            return p.1 ?? p.0!
                        })
                    if candSec <= incSec * minGainRatio {
                        best = cand
                    }
                }
                Inkling2Kernels.transformedMultiRowShared = best.0
                Inkling2Kernels.transformedThreadgroup = best.1
            }
        }

        // Fused router OPG (2 vs 4) at R = 4.
        let router = layer.mlp.router
        let xr = seededActivations(rows: 4, cols: hidden, dtype: dtype, seed: 0x7777)
        let origOPG = Inkling2Kernels.fusedRouterOutputsPerGroup
        func runRouter(_ opg: Int) -> MLXArray? {
            Inkling2Kernels.fusedRouterOutputsPerGroup = opg
            return Inkling2Kernels.routerSelect(router, xr)?.0
        }
        if let refIdx = runRouter(origOPG) {
            eval(refIdx)
            var bestOPG = origOPG
            for cand in [2, 4] where cand != origOPG {
                guard let out = runRouter(cand) else { continue }
                eval(out)
                guard exactBitsEqual(out, refIdx) else { continue }
                let (incSec, candSec) = roundRobinRatio(
                    warmup: 2, trials: 5,
                    incumbent: { runRouter(bestOPG)! },
                    candidate: { runRouter(cand)! })
                if candSec <= incSec * minGainRatio {
                    bestOPG = cand
                }
            }
            Inkling2Kernels.fusedRouterOutputsPerGroup = bestOPG
        }
    }

    // MARK: 5. Attention Sub-Partitions (psub = 1 vs 2) at Context 512

    private static func tuneAttentionSubPartitions(
        layer: Inkling2DecoderLayer, cfg: Inkling2TextConfiguration, dtype: DType
    ) {
        let qh = cfg.attentionHeads
        let kvh = cfg.kvHeads
        let hd = cfg.headDim
        let ctx = 512
        let pageSize = Inkling2PagedAttention.pageSize
        let pages = (ctx + 16) / pageSize + 2
        let keys = seededActivations(rows: pages * kvh * pageSize, cols: hd, dtype: dtype, seed: 0xC1C1)
            .reshaped(pages, kvh, pageSize, hd)
        let values = seededActivations(rows: pages * kvh * pageSize, cols: hd, dtype: dtype, seed: 0xD2D2)
            .reshaped(pages, kvh, pageSize, hd)
        let table = MLXArray((0 ..< pages).map { Int32($0) }, [1, pages])
        let fence = MLXArray([Int32(0)])
        let proj = layer.attention.relativeProjection.proj
        let relDim = proj.dim(0)
        eval(keys, values, table, fence)
        let kv = Inkling2PagedAttention.PagedKV(
            keys: keys, values: values, tables: table, writeFence: fence)
        let scale = layer.attention.scale

        func tuneLength(_ l: Int) -> Int? {
            let q = seededActivations(rows: l * qh, cols: hd, dtype: dtype, seed: UInt64(0x8880 + l))
                .reshaped(1, l, qh, hd)
            let nk = seededActivations(rows: l * kvh, cols: hd, dtype: dtype, seed: UInt64(0x9990 + l))
                .reshaped(1, l, kvh, hd)
            let nv = seededActivations(rows: l * kvh, cols: hd, dtype: dtype, seed: UInt64(0xAAA0 + l))
                .reshaped(1, l, kvh, hd)
            let rel = seededActivations(rows: l * qh, cols: relDim, dtype: dtype, seed: UInt64(0xBBB0 + l))
                .reshaped(1, l, qh, relDim)
            let sinks = MLXArray.zeros([1, l, qh], dtype: dtype)
            eval(q, nk, nv, rel, sinks)
            let row = Inkling2PagedAttention.Row(queryStart: ctx, base: 0, tableLength: pages)
            let plan = Inkling2PagedAttention.Plan(rows: [row], queries: l, window: cfg.slidingWindow, scale: scale)
            func run(_ psub: Int) -> MLXArray {
                Inkling2PagedAttention.attend(
                    queries: q, newKeys: nk, newValues: nv, relativeStates: rel, proj: proj,
                    sinks: sinks, cache: kv, plan: plan, write: false, layout: .tokenMajor,
                    kernel: .automatic, subPartitions: psub
                ).output
            }
            let ref2 = run(2)
            let out1 = run(1)
            eval(ref2, out1)
            guard exactBitsEqual(out1, ref2) else { return nil }
            let (t2, t1) = roundRobinRatio(
                warmup: 2, trials: 5,
                incumbent: { run(2) },
                candidate: { run(1) })
            return t1 <= t2 * minGainRatio ? 1 : nil
        }

        if let p1 = tuneLength(1) {
            Inkling2PagedAttention.autotunedDecodeSubPartitions = p1
        }
        if let p4 = tuneLength(4) {
            Inkling2PagedAttention.autotunedVerifySubPartitions = p4
        }
    }
}
