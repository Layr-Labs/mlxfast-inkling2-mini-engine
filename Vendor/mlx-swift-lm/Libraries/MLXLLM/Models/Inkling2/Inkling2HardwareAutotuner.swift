// Load-time choices that keep every output bit: a form is kept only when it gives the
// same output bits as the default and is measurably faster on this machine.
import Foundation
import MLX

enum Inkling2HardwareAutotuner {
    typealias Prefill = Inkling2MoEPrefill

    /// One layer's quantized routed experts.
    struct Layer {
        let gateUp: Inkling2QuantizedExpertBank
        let down: Inkling2QuantizedExpertBank
        let topK: Int
        let gateCap: Float
        let upCap: Float
    }

    private enum Outcome {
        case skipped(String)
        case mismatch
        /// The bits match and psc5 is forced on: no race.
        case matched
        case timed(a: [Double], b: [Double])
    }

    /// Records the expert launches of a trial: decode psc5 use and prefill GEMM variants.
    private final class Probe: @unchecked Sendable {
        private let lock = NSLock()
        private var packed = 0
        private var raw = 0
        private var launches: [(Prefill.Gemm, Prefill.Variant)] = []
        func record(_ used: Bool) { lock.withLock { if used { packed += 1 } else { raw += 1 } } }
        func record(_ gemm: Prefill.Gemm, _ variant: Prefill.Variant) {
            lock.withLock { launches.append((gemm, variant)) }
        }
        func reset() { lock.withLock { (packed, raw, launches) = (0, 0, []) } }
        /// At least one launch ran and every one read psc5.
        var allPacked: Bool { lock.withLock { packed > 0 && raw == 0 } }
        /// Exactly one prefill GEMM ran: `gemm` on `variant`.
        func launched(only gemm: Prefill.Gemm, _ variant: Prefill.Variant) -> Bool {
            lock.withLock { launches.count == 1 && launches[0].0 == gemm && launches[0].1 == variant }
        }
    }

    /// The race: `median(B) <= requiredRatio * median(A)` and B wins at least 3/4 of
    /// the paired ABBA passes.
    static let requiredRatio = 0.995
    static let blocks = 6
    /// Prefill candidates are screened with this many ABBA blocks; the best one races.
    static let screenBlocks = 2

    /// Called at the end of `Inkling2Model.prepare()`. Decides psc5 for decode and the
    /// prefill GEMM variants (per format, gate/up and down apart). `INKLING2_AUTOTUNE=0`
    /// keeps everything off unless `DARKBLOOM_INKLING2_PACKED_SCALES=1`, which keeps psc5
    /// wherever its bits match without timing it. Every GPU stage runs under a scoped MLX
    /// error handler: a failing variant is logged and skipped, never fatal.
    static func run(_ model: Inkling2Model) {
        let forced = Inkling2PackedScales.forced
        let text = model.model
        let dtype = model.activationDType
        let autotune = ProcessInfo.processInfo.environment["INKLING2_AUTOTUNE"] != "0"
        guard autotune || forced == true, Inkling2Kernels.active, text.layers.count >= 20,
            text.configuration.hiddenSize == 2304, dtype == .bfloat16 || dtype == .float16
        else { return }
        var layers: [Layer] = []
        for layer in text.layers {
            guard let up = layer.mlp.experts.gateUp as? Inkling2QuantizedExpertBank,
                let down = layer.mlp.experts.down as? Inkling2QuantizedExpertBank,
                up.format == down.format
            else { continue }
            layers.append(
                Layer(
                    gateUp: up, down: down, topK: layer.mlp.router.topK,
                    gateCap: layer.mlp.gateSoftcap, upCap: layer.mlp.upSoftcap))
        }
        guard !layers.isEmpty else { return }
        // Clear any prior tuned state so a failed rebuild never leaves stale arrays attached.
        for layer in layers {
            layer.gateUp.packedScales = nil
            layer.down.packedScales = nil
            layer.gateUp.prefillVariant = nil
            layer.down.prefillVariant = nil
        }
        let nvfp4 = layers.filter { $0.gateUp.format == .nvfp4 }
        let banks = nvfp4.flatMap { [$0.gateUp, $0.down] }
        if forced != false, !banks.isEmpty,
            let built = guarded("psc5 encode", { box in try Inkling2PackedScales.encodeBatch(banks, box: box) })
        {
            for (bank, packed) in zip(banks, built) { bank.packedScales = packed }
        }
        // Runs after the decisions below drop any unused scales.
        defer {
            do {
                try MLX.withError {
                    Stream.gpu.synchronize()
                    Memory.clearCache()
                }
            } catch {
                log("inkling2 autotune: final synchronize failed: \(error)")
            }
        }
        let eligible = nvfp4.filter { $0.gateUp.packedScales != nil && $0.down.packedScales != nil }
        let hidden = text.configuration.hiddenSize
        let timed = forced != true

        let decodeOutcome = Inkling2Kernels.$override.withValue(true) {
            measureDecode(eligible, hidden: hidden, dtype: dtype, timed: timed)
        }
        let (useDecode, decodeSummary) = verdict(decodeOutcome)

        var prefillSummary: [String] = []
        if dtype == .bfloat16, Prefill.active {
            let groups = [("nvfp4", nvfp4), ("mxfp8", layers.filter { $0.gateUp.format == .mxfp8 })]
            for (name, group) in groups where !group.isEmpty {
                let (choice, summary) = tunePrefill(group, name, hidden: hidden, timed: timed)
                for layer in group {
                    layer.gateUp.prefillVariant = choice?.gateUp
                    layer.down.prefillVariant = choice?.down
                }
                prefillSummary.append("\(name) \(summary)")
            }
        } else {
            prefillSummary.append("off (no prefill GEMMs)")
        }

        // Scales neither path reads (or never checked: a layer with one bank unpacked) are freed.
        let decodeLayers = Set(eligible.map { ObjectIdentifier($0.gateUp) })
        for layer in nvfp4 {
            let decode = useDecode && decodeLayers.contains(ObjectIdentifier(layer.gateUp))
            for bank in [layer.gateUp, layer.down] {
                guard let psc = bank.packedScales else { continue }
                psc.decode = decode
                psc.prefill = bank.prefillVariant?.packedScales == true
                if !psc.decode && !psc.prefill { bank.packedScales = nil }
            }
        }
        log(
            "inkling2 autotune: psc5 decode \(decodeSummary); prefill "
                + "\(prefillSummary.joined(separator: "; ")); \(eligible.count) psc5 layers")
    }

    /// Runs one GPU stage under a scoped MLX error handler: a Metal compile, launch or
    /// eval error is logged with the stage and gives nil instead of ending the process.
    /// MLX records an error without throwing, so `body` checks `box` after every launch
    /// and eval, before it reads any result.
    private static func guarded<R>(
        _ stage: @autoclosure () -> String, _ body: (ErrorBox) throws -> R?
    ) -> R? {
        do {
            return try MLX.withError { box -> R? in
                let r = try body(box)
                try box.check()
                return r
            }
        } catch {
            log("inkling2 autotune: \(stage()) failed, skipped: \(error)")
            return nil
        }
    }

    private static func verdict(_ outcome: Outcome) -> (Bool, String) {
        switch outcome {
        case .skipped(let reason):
            return (false, "off (\(reason))")
        case .mismatch:
            return (false, "off (output bits differ)")
        case .matched:
            return (true, "on (DARKBLOOM_INKLING2_PACKED_SCALES=1, bits match, not raced)")
        case .timed(let a, let b):
            let wins = zip(a, b).filter { $0.1 < $0.0 }.count
            let (ma, mb) = (median(a), median(b))
            let accept = mb <= requiredRatio * ma && 4 * wins >= 3 * a.count
            let times = String(format: "A %.3f ms, B %.3f ms", ma, mb)
            return (accept, "\(accept ? "on" : "off") (\(times), B wins \(wins)/\(a.count))")
        }
    }

    /// Paired ABBA passes; `pass(block, b)` returns one pass's milliseconds.
    private static func race(blocks: Int, _ pass: (Int, Bool) -> Double?) -> Outcome {
        guard pass(0, false) != nil, pass(0, true) != nil else { return .skipped("path declined") }
        var a: [Double] = []
        var b: [Double] = []
        for block in 1 ... blocks {
            guard let a1 = pass(block, false), let b1 = pass(block, true),
                let b2 = pass(block, true), let a2 = pass(block, false)
            else { return .skipped("path declined") }
            a += [a1, a2]
            b += [b1, b2]
        }
        return .timed(a: a, b: b)
    }

    private static func time(_ outs: [MLXArray], box: ErrorBox) throws -> Double {
        try box.check()
        let start = DispatchTime.now().uptimeNanoseconds
        eval(outs)
        let end = DispatchTime.now().uptimeNanoseconds
        try box.check()
        return Double(end &- start) / 1e6
    }

    private static func sameBits(_ a: MLXArray, _ b: MLXArray, box: ErrorBox) throws -> Bool {
        try box.check()
        guard a.shape == b.shape else { return false }
        let eq = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
        try box.check()
        eval(eq)
        try box.check()
        guard eq.size == 1 else { return false }
        return eq.item(Bool.self)
    }

    /// Distinct experts per row; three rows share some experts so the grouped
    /// GEMVs run work items of one, two and three pairs.
    private static func overlappingIndices(experts: Int, topK: Int, rows: Int, seed: UInt64)
        -> MLXArray?
    {
        guard topK >= 4, experts >= 3 * topK, (1 ... 3).contains(rows) else { return nil }
        let h = topK / 2
        let q = max(1, topK / 4)
        let pattern: [[Int]] = [
            Array(0 ..< topK),
            Array(0 ..< h) + Array(topK ..< topK + topK - h),
            Array(0 ..< q) + Array(h ..< h + q) + Array(2 * topK ..< 3 * topK - 2 * q),
        ]
        let flat = pattern.prefix(rows).flatMap { $0 }.map(Int32.init)
        let perm = argSort(MLXRandom.normal([experts], key: MLXRandom.key(seed)))
        return take(perm, MLXArray(flat)).reshaped(rows, topK).asType(.uint32)
    }

    /// Distinct experts per row; a `hot` expert is in every row.
    private static func randomIndices(
        experts: Int, topK: Int, rows: Int, seed: UInt64, hot: Int? = nil
    ) -> MLXArray {
        var preference = MLXRandom.normal([1, experts], key: MLXRandom.key(seed))
        if let hot {
            preference = preference + MLXArray((0 ..< experts).map { Float($0 == hot ? 1000 : 0) })
        }
        let noise = MLXRandom.normal([rows, experts], key: MLXRandom.key(seed &+ 1))
        return argPartition(-(preference + noise), kth: topK - 1, axis: -1)[0..., ..<topK]
            .asType(.uint32)
    }

    // MARK: - Decode

    private static func measureDecode(_ layers: [Layer], hidden: Int, dtype: DType, timed: Bool)
        -> Outcome
    {
        guard !layers.isEmpty else { return .skipped("no packed NVFP4 layers") }
        for layer in layers {
            guard let up = Inkling2Kernels.weights(of: layer.gateUp),
                let down = Inkling2Kernels.weights(of: layer.down),
                Inkling2Kernels.covers(
                    rows: 3, topK: layer.topK, hidden: hidden, dtype: dtype, gateUp: up, down: down)
            else { return .skipped("unsupported expert shape") }
        }
        let probe = Probe()
        func project(_ layer: Layer, _ x: MLXArray, _ idx: MLXArray, packed: Bool) -> MLXArray? {
            Inkling2Kernels.$packedScalesOverride.withValue(packed) {
                Inkling2PackedScales.$dispatchProbe.withValue({ used in probe.record(used) }) {
                    guard let up = Inkling2Kernels.weights(of: layer.gateUp),
                        let down = Inkling2Kernels.weights(of: layer.down)
                    else { return nil }
                    return Inkling2Kernels.expertsUpDown(
                        x, indices: idx, gateUp: up, down: down, gateCap: layer.gateCap,
                        upCap: layer.upCap)
                }
            }
        }
        // Every eligible bank pair, rows 2 and 3 (work items of 1 ... 3 pairs).
        for (i, layer) in layers.enumerated() {
            let experts = layer.gateUp.experts
            for rows in [2, 3] {
                let seed = UInt64(1009 * i + rows)
                for overlap in [true, false] {
                    let outcome = guarded("decode psc5 check, layer \(i), \(rows) rows") {
                        box -> Outcome in
                        let idx: MLXArray
                        if overlap {
                            guard
                                let ov = overlappingIndices(
                                    experts: experts, topK: layer.topK, rows: rows, seed: seed)
                            else { return .matched }
                            idx = ov
                        } else {
                            idx = randomIndices(
                                experts: experts, topK: layer.topK, rows: rows, seed: seed &+ 77)
                        }
                        let x = MLXRandom.normal(
                            [rows, hidden], key: MLXRandom.key(UInt64(31 * i + rows))
                        ).asType(dtype)
                        try box.check()
                        guard let a = project(layer, x, idx, packed: false) else {
                            return .skipped("decode path declined")
                        }
                        try box.check()
                        eval(a)
                        try box.check()
                        probe.reset()
                        guard let b = project(layer, x, idx, packed: true) else {
                            return .skipped("decode path declined")
                        }
                        try box.check()
                        eval(b)
                        try box.check()
                        guard probe.allPacked else { return .skipped("psc5 kernels not dispatched") }
                        return try sameBits(a, b, box: box) ? .matched : .mismatch
                    } ?? .skipped("MLX error")
                    if case .matched = outcome { continue }
                    return outcome
                }
            }
        }
        guard timed else { return .matched }

        // Up to 12 layers per pass so the expert reads exceed the SLC and stay cold.
        let raced = Array(layers.prefix(12))
        return race(blocks: blocks) { round, packed in
            guarded("decode psc5 race") { box -> Double? in
                var outs: [MLXArray] = []
                for (i, layer) in raced.enumerated() {
                    let seed = UInt64(50_000 + round * 64 + i)
                    let idx = randomIndices(
                        experts: layer.gateUp.experts, topK: layer.topK, rows: 3, seed: seed)
                    let x = MLXRandom.normal([3, hidden], key: MLXRandom.key(seed &+ 2)).asType(dtype)
                    eval(x, idx)
                    try box.check()
                    guard let y = project(layer, x, idx, packed: packed) else { return nil }
                    try box.check()
                    outs.append(y)
                }
                return try time(outs, box: box)
            }
        }
    }

    // MARK: - Prefill

    /// One layer's evaluated GEMM inputs and a dual plan: the `bm` tiles serve the
    /// baseline, the `bm2` tiles the candidate, over one pair order.
    private struct Trial {
        let layer: Layer
        let up: Prefill.Bank
        let down: Prefill.Bank
        let x: MLXArray
        let indices: MLXArray
        let weights: MLXArray
        let plan: Prefill.Plan

        func callAsFunction(_ gemm: Prefill.Gemm, _ variant: Prefill.Variant, _ input: MLXArray)
            -> MLXArray
        {
            Prefill.gemm(
                input, gemm == .gateUp ? up : down, gemm, variant, plan: plan, rows: x.dim(0),
                topK: layer.topK, gateCap: layer.gateCap, upCap: layer.upCap)
        }
    }

    /// `rows` random tokens; `hot` routes every token to one expert too, so its pairs
    /// span several tiles of every size.
    private static func trial(
        _ layer: Layer, hidden: Int, rows: Int, seed: UInt64, hot: Bool, bm2: Int, box: ErrorBox
    ) throws -> Trial? {
        guard let up = Prefill.Bank(layer.gateUp), let down = Prefill.Bank(layer.down) else {
            return nil
        }
        let experts = layer.gateUp.experts
        let idx = randomIndices(
            experts: experts, topK: layer.topK, rows: rows, seed: seed,
            hot: hot ? Int(seed % UInt64(experts)) : nil)
        let w = softmax(
            MLXRandom.normal([rows, layer.topK], key: MLXRandom.key(seed &+ 3)), axis: -1)
        let x = MLXRandom.normal([rows, hidden], key: MLXRandom.key(seed &+ 2)).asType(.bfloat16)
        let plan = Prefill.plan(
            idx.reshaped(rows * layer.topK), experts: experts, topK: layer.topK, rows: rows,
            bm: Prefill.baseline.tile.rows, bm2: bm2)
        try box.check()
        eval([x, idx, w] + plan.arrays)
        try box.check()
        return Trial(layer: layer, up: up, down: down, x: x, indices: idx, weights: w, plan: plan)
    }

    /// Per format: the 128-thread direct forms D32/D64 first, then S1 `32x128x32 2x4 pad8`,
    /// S2 `64x64x64 4x2 pad16`; NVFP4 adds psc5 forms of S1 and the baseline (S0, 256
    /// threads, last) when every bank has psc5.
    private static func candidates(_ format: Inkling2ExpertFormat, packed: Bool) -> [Prefill.Variant] {
        let s1 = Prefill.Variant(
            tile: .init(rows: 32, columns: 128, depth: 32, rowGroups: 2, columnGroups: 4, padding: 8))
        let s2 = Prefill.Variant(
            tile: .init(rows: 64, columns: 64, depth: 64, rowGroups: 4, columnGroups: 2, padding: 16))
        let direct = [Prefill.direct(rows: 32), Prefill.direct(rows: 64)]
        guard format == .nvfp4, packed else { return direct + [s1, s2] }
        let s1psc = Prefill.Variant(tile: s1.tile, packedScales: true)
        let s0psc = Prefill.Variant(tile: Prefill.baseline.tile, packedScales: true)
        return direct + [s1, s1psc, s2, s0psc]
    }

    /// One format's prefill variants, gate/up and down apart. A candidate must give the
    /// baseline's bits on every layer (random, activation-table and hot-expert routing),
    /// then the best of a short screen must win the full race; the pair is then checked
    /// end to end. Nil keeps the baseline.
    private static func tunePrefill(_ layers: [Layer], _ name: String, hidden: Int, timed: Bool)
        -> (Prefill.Choice?, String)
    {
        let baseline = Prefill.baseline
        let gemms: [Prefill.Gemm] = [.gateUp, .down]
        func covered(_ choice: Prefill.Choice) -> Bool {
            layers.allSatisfy { layer in
                guard let up = Prefill.Bank(layer.gateUp), let down = Prefill.Bank(layer.down)
                else { return false }
                return [64, 512].allSatisfy {
                    Prefill.covers(
                        rows: $0, hidden: hidden, dtype: .bfloat16, topK: layer.topK, gateUp: up,
                        down: down, choice: choice)
                }
            }
        }
        guard covered(Prefill.Choice(baseline)) else { return (nil, "baseline (not covered)") }
        let packed = layers.allSatisfy { $0.gateUp.packedScales != nil && $0.down.packedScales != nil }
        // Forced psc5: only the baseline tile on psc5, kept on matching bits.
        let all = candidates(layers[0].gateUp.format, packed: packed)
            .filter { timed || ($0.packedScales && $0.tile == baseline.tile) }
        var alive: [Prefill.Gemm: [Prefill.Variant]] = [:]
        alive[.gateUp] = all.filter { covered(Prefill.Choice(gateUp: $0, down: baseline)) }
        alive[.down] = all.filter { covered(Prefill.Choice(gateUp: baseline, down: $0)) }

        // Fast representative bits gate on the first two layers (all layers are verified
        // end-to-end on the winning choice before committing below).
        let probe = Probe()
        let cases: [(rows: Int, hot: Bool)] = [(64, false), (512, false), (512, true)]
        gate: for (i, layer) in layers.prefix(2).enumerated() {
            for (c, test) in cases.enumerated() {
                let live = gemms.flatMap { alive[$0, default: []] }
                if live.isEmpty { break gate }
                for bm2 in Set(live.map(\.tile.rows)).sorted() {
                    let seed = UInt64(7919 * i + 131 * c + bm2)
                    let reference = guarded("\(name) baseline, layer \(i)") {
                        box -> (Trial, [MLXArray])? in
                        guard
                            let t = try trial(
                                layer, hidden: hidden, rows: test.rows, seed: seed, hot: test.hot,
                                bm2: bm2, box: box)
                        else { return nil }
                        let a = t(.gateUp, baseline, t.x)
                        try box.check()
                        let d = t(.down, baseline, a)
                        try box.check()
                        eval(a, d)
                        try box.check()
                        return (t, [a, d])
                    }
                    guard let reference else { return (nil, "baseline (reference failed)") }
                    let (t, ref) = reference
                    guard ref.count == gemms.count else { return (nil, "baseline (reference failed)") }
                    for (g, gemm) in gemms.enumerated() {
                        alive[gemm] = alive[gemm, default: []].filter { v in
                            guard v.tile.rows == bm2 else { return true }
                            let stage = "\(name) \(gemm) \(v), layer \(i), \(test.rows) rows"
                            let ok =
                                guarded(stage) { box -> Bool in
                                    probe.reset()
                                    let out = Prefill.$launchProbe.withValue({ probe.record($0, $1) }) {
                                        t(gemm, v, g == 0 ? t.x : ref[0])
                                    }
                                    try box.check()
                                    eval(out)
                                    try box.check()
                                    guard probe.launched(only: gemm, v) else { return false }
                                    return try sameBits(ref[g], out, box: box)
                                } ?? false
                            if !ok { log("inkling2 autotune: \(stage)\(test.hot ? " hot" : ""): dropped") }
                            return ok
                        }
                    }
                }
            }
        }

        // 512 tokens on four layers per pass (a different set each round); inputs, plan and
        // the down GEMM's activations are evaluated before the clock starts.
        func pass(_ gemm: Prefill.Gemm, _ v: Prefill.Variant) -> (Int, Bool) -> Double? {
            { round, candidate in
                guarded("\(name) \(gemm) \(v) race") { box -> Double? in
                    var runs: [(Trial, MLXArray)] = []
                    for j in 0 ..< min(4, layers.count) {
                        guard
                            let t = try trial(
                                layers[(round * 4 + j) % layers.count], hidden: hidden, rows: 512,
                                seed: UInt64(90_000 + round * 64 + j), hot: false, bm2: v.tile.rows,
                                box: box)
                        else { return nil }
                        let input = gemm == .gateUp ? t.x : t(.gateUp, baseline, t.x)
                        try box.check()
                        eval(input)
                        try box.check()
                        runs.append((t, input))
                    }
                    let outs = runs.map { t, input in t(gemm, candidate ? v : baseline, input) }
                    try box.check()
                    return try time(outs, box: box)
                }
            }
        }

        var chosen: [Prefill.Gemm: Prefill.Variant] = [:]
        var notes: [String] = []
        for gemm in gemms {
            let live = alive[gemm, default: []]
            guard timed else {
                chosen[gemm] = live.first
                notes.append("\(gemm) \(live.first.map { "\($0) (bits match, not raced)" } ?? "baseline")")
                continue
            }
            let screened = live.compactMap { v -> (Prefill.Variant, Double)? in
                guard case .timed(let a, let b) = race(blocks: screenBlocks, pass(gemm, v)),
                    median(a) > 0
                else { return nil }
                return (v, median(b) / median(a))
            }
            guard let best = screened.min(by: { $0.1 < $1.1 }) else {
                notes.append("\(gemm) baseline (no candidate matched)")
                continue
            }
            let (accept, summary) = verdict(race(blocks: blocks, pass(gemm, best.0)))
            if accept { chosen[gemm] = best.0 }
            notes.append("\(gemm) \(accept ? "\(best.0)" : "baseline") (\(best.0) \(summary))")
        }

        let choice = Prefill.Choice(
            gateUp: chosen[.gateUp] ?? baseline, down: chosen[.down] ?? baseline)
        let summary = notes.joined(separator: ", ")
        guard choice != Prefill.Choice(baseline) else { return (nil, summary) }
        // End to end (plan, both GEMMs, combine) on every layer.
        for (i, layer) in layers.enumerated() {
            for (c, test) in [(rows: 64, hot: false), (rows: 512, hot: true)].enumerated() {
                let same = guarded("\(name) end-to-end, layer \(i)") { box -> Bool? in
                    guard
                        let t = try trial(
                            layer, hidden: hidden, rows: test.rows, seed: UInt64(60_000 + 7919 * i + c),
                            hot: test.hot, bm2: baseline.tile.rows, box: box)
                    else { return nil }
                    func run(_ variants: Prefill.Choice) -> MLXArray {
                        Prefill.experts(
                            t.x, indices: t.indices, weights: t.weights, gateUp: t.up, down: t.down,
                            gateCap: layer.gateCap, upCap: layer.upCap, choice: variants)
                    }
                    let a = run(Prefill.Choice(baseline))
                    try box.check()
                    let b = run(choice)
                    try box.check()
                    eval(a, b)
                    try box.check()
                    return try sameBits(a, b, box: box)
                }
                guard same == true else {
                    return (nil, "baseline (end-to-end bits differ at layer \(i); \(summary))")
                }
            }
        }
        return (choice, summary)
    }

    private static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        guard !sorted.isEmpty else { return 0 }
        let mid = sorted.count / 2
        return sorted.count % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
    }

    private static func log(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }
}
