// Load-time choices that keep every output bit: a form is kept only when it gives the
// same output bits as the default and is measurably faster on this machine.
import Foundation
import MLX

enum Inkling2HardwareAutotuner {
    /// One layer's NVFP4 routed experts.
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

    /// Records whether each expert launch of a trial read psc5.
    private final class Probe: @unchecked Sendable {
        private let lock = NSLock()
        private var packed = 0
        private var raw = 0
        func record(_ used: Bool) { lock.withLock { if used { packed += 1 } else { raw += 1 } } }
        func reset() { lock.withLock { packed = 0; raw = 0 } }
        /// At least one launch ran and every one read psc5.
        var allPacked: Bool { lock.withLock { packed > 0 && raw == 0 } }
    }

    /// The race: `median(B) <= requiredRatio * median(A)` and B wins at least 3/4 of
    /// the paired ABBA passes.
    static let requiredRatio = 0.995
    static let blocks = 6

    /// Called at the end of `Inkling2Model.prepare()`. Decides psc5 for decode and for
    /// prefill on their own; `INKLING2_AUTOTUNE=0` keeps both off unless
    /// `DARKBLOOM_INKLING2_PACKED_SCALES=1`, which skips only the timing.
    static func run(_ model: Inkling2Model) {
        let forced = Inkling2PackedScales.forced
        guard forced != false else { return }
        let text = model.model
        let dtype = model.activationDType
        guard forced == true || ProcessInfo.processInfo.environment["INKLING2_AUTOTUNE"] != "0",
            Inkling2Kernels.active, text.layers.count >= 20,
            text.configuration.hiddenSize == 2304, dtype == .bfloat16 || dtype == .float16
        else { return }
        var layers: [Layer] = []
        for layer in text.layers {
            guard let up = layer.mlp.experts.gateUp as? Inkling2QuantizedExpertBank,
                let down = layer.mlp.experts.down as? Inkling2QuantizedExpertBank,
                up.format == .nvfp4, down.format == .nvfp4
            else { continue }
            layers.append(
                Layer(
                    gateUp: up, down: down, topK: layer.mlp.router.topK,
                    gateCap: layer.mlp.gateSoftcap, upCap: layer.mlp.upSoftcap))
        }
        guard !layers.isEmpty else { return }
        let banks = layers.flatMap { [$0.gateUp, $0.down] }
        for (bank, packed) in zip(banks, Inkling2PackedScales.encodeBatch(banks)) {
            bank.packedScales = packed
        }
        // Runs after the decisions below drop any unused scales.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        let eligible = layers.filter { $0.gateUp.packedScales != nil && $0.down.packedScales != nil }
        let hidden = text.configuration.hiddenSize
        let timed = forced == nil

        let decodeOutcome = Inkling2Kernels.$override.withValue(true) {
            measureDecode(eligible, hidden: hidden, dtype: dtype, timed: timed)
        }
        let (useDecode, decodeSummary) = verdict(decodeOutcome)
        let prefillOutcome: Outcome =
            dtype == .bfloat16 && Inkling2MoEPrefill.active
            ? measurePrefill(eligible, hidden: hidden, timed: timed)
            : .skipped("no prefill GEMMs")
        let (usePrefill, prefillSummary) = verdict(prefillOutcome)

        // Scales no path reads (or never checked: a layer with one bank unpacked) are freed.
        let checked = Set(eligible.map { ObjectIdentifier($0.gateUp) })
        let keep = useDecode || usePrefill
        for layer in layers {
            for bank in [layer.gateUp, layer.down] {
                guard let psc = bank.packedScales else { continue }
                if keep, checked.contains(ObjectIdentifier(layer.gateUp)) {
                    psc.decode = useDecode
                    psc.prefill = usePrefill
                } else {
                    bank.packedScales = nil
                }
            }
        }
        log(
            "inkling2 autotune: psc5 decode \(decodeSummary); prefill \(prefillSummary); "
                + "\(eligible.count) layers")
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

    /// Paired ABBA passes; `pass(packed)` returns one pass's milliseconds.
    private static func race(_ pass: (Int, Bool) -> Double?) -> Outcome {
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

    private static func time(_ outs: [MLXArray]) -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        eval(outs)
        return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }

    private static func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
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

    private static func randomIndices(experts: Int, topK: Int, rows: Int, seed: UInt64)
        -> MLXArray
    {
        let preference = MLXRandom.normal([1, experts], key: MLXRandom.key(seed))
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
            var cases: [MLXArray] = []
            for rows in [2, 3] {
                let seed = UInt64(1009 * i + rows)
                if let idx = overlappingIndices(
                    experts: experts, topK: layer.topK, rows: rows, seed: seed)
                {
                    cases.append(idx)
                }
                cases.append(
                    randomIndices(experts: experts, topK: layer.topK, rows: rows, seed: seed &+ 77))
            }
            for idx in cases {
                let rows = idx.dim(0)
                let x = MLXRandom.normal([rows, hidden], key: MLXRandom.key(UInt64(31 * i + rows)))
                    .asType(dtype)
                guard let a = project(layer, x, idx, packed: false) else {
                    return .skipped("decode path declined")
                }
                eval(a)
                probe.reset()
                guard let b = project(layer, x, idx, packed: true) else {
                    return .skipped("decode path declined")
                }
                eval(b)
                guard probe.allPacked else { return .skipped("psc5 kernels not dispatched") }
                if !sameBits(a, b) { return .mismatch }
            }
        }
        guard timed else { return .matched }

        // Up to 12 layers per pass so the expert reads exceed the SLC and stay cold.
        let raced = Array(layers.prefix(12))
        return race { round, packed in
            var outs: [MLXArray] = []
            for (i, layer) in raced.enumerated() {
                let seed = UInt64(50_000 + round * 64 + i)
                let idx = randomIndices(
                    experts: layer.gateUp.experts, topK: layer.topK, rows: 3, seed: seed)
                let x = MLXRandom.normal([3, hidden], key: MLXRandom.key(seed &+ 2)).asType(dtype)
                eval(x, idx)
                guard let y = project(layer, x, idx, packed: packed) else { return nil }
                outs.append(y)
            }
            return time(outs)
        }
    }

    // MARK: - Prefill

    private static func measurePrefill(_ layers: [Layer], hidden: Int, timed: Bool) -> Outcome {
        guard !layers.isEmpty else { return .skipped("no packed NVFP4 layers") }
        let probe = Probe()
        func project(_ layer: Layer, _ x: MLXArray, _ idx: MLXArray, _ w: MLXArray, packed: Bool)
            -> MLXArray?
        {
            Inkling2MoEPrefill.$packedScalesPrefillOverride.withValue(packed) {
                Inkling2PackedScales.$dispatchProbe.withValue({ used in probe.record(used) }) {
                    guard let up = Inkling2MoEPrefill.Bank(layer.gateUp),
                        let down = Inkling2MoEPrefill.Bank(layer.down),
                        let tile = Inkling2MoEPrefill.selectTile(
                            rows: x.dim(0), hidden: hidden, dtype: x.dtype, topK: layer.topK,
                            gateUp: up, down: down)
                    else { return nil }
                    return Inkling2MoEPrefill.experts(
                        x, indices: idx, weights: w, gateUp: up, down: down,
                        gateCap: layer.gateCap, upCap: layer.upCap, tile: tile)
                }
            }
        }
        func inputs(_ layer: Layer, rows: Int, seed: UInt64) -> (MLXArray, MLXArray, MLXArray) {
            let idx = randomIndices(
                experts: layer.gateUp.experts, topK: layer.topK, rows: rows, seed: seed)
            let w = softmax(
                MLXRandom.normal([rows, layer.topK], key: MLXRandom.key(seed &+ 3)), axis: -1)
            let x = MLXRandom.normal([rows, hidden], key: MLXRandom.key(seed &+ 2))
                .asType(.bfloat16)
            eval(x, idx, w)
            return (x, idx, w)
        }
        // Every eligible bank pair at 64 tokens; two at 512 (the activation-table epilogue).
        for (i, layer) in layers.enumerated() {
            for rows in i < 2 ? [64, 512] : [64] {
                let (x, idx, w) = inputs(layer, rows: rows, seed: UInt64(7919 * i + rows))
                guard let a = project(layer, x, idx, w, packed: false) else {
                    return .skipped("prefill path declined")
                }
                eval(a)
                probe.reset()
                guard let b = project(layer, x, idx, w, packed: true) else {
                    return .skipped("prefill path declined")
                }
                eval(b)
                guard probe.allPacked else { return .skipped("psc5 kernels not dispatched") }
                if !sameBits(a, b) { return .mismatch }
            }
        }
        guard timed else { return .matched }

        // Four layers of 512 tokens per pass, a different layer set each round.
        return race { round, packed in
            var outs: [MLXArray] = []
            for j in 0 ..< min(4, layers.count) {
                let layer = layers[(round * 4 + j) % layers.count]
                let (x, idx, w) = inputs(layer, rows: 512, seed: UInt64(90_000 + round * 64 + j))
                guard let y = project(layer, x, idx, w, packed: packed) else { return nil }
                outs.append(y)
            }
            return time(outs)
        }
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
