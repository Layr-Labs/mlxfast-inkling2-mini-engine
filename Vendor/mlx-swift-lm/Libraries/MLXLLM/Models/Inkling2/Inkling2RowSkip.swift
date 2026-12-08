import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert, attention, gate-tail, post-MLP, and LM-head work plus acceptance,
/// never target values in live rows. Supports general `d = 1...7` Dinkelbach/Bayes gating with
/// `activeRows in [minRows, d + 1]` and zero-sync GPU early-exit inside DSpark drafting.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"
    static let earlyExitEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_EARLY_EXIT"] != "0"
    static let threshold: Float = {
        let parsed = Float(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD"] ?? "")
        return parsed.flatMap { $0.isFinite ? $0 : nil } ?? 0.30
    }()
    static let minRows: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_GATE_MIN"],
            let v = Int(raw)
        {
            return max(1, min(v, 8))
        }
        return 1
    }()
    static let thresholds: [Float] = {
        var vals: [Float] = [0.09, threshold, 0.62, 0.70, 0.75, 0.78, 0.80]
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_GATE_TAUS"] {
            let parsed = raw.split(separator: ",").compactMap {
                Float($0.trimmingCharacters(in: .whitespaces))
            }
            if !parsed.isEmpty {
                for i in 0 ..< 7 { vals[i] = i < parsed.count ? parsed[i] : parsed.last! }
            }
        }
        return vals
    }()
    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let three = MLXArray([Int32(3)])
        let eight = MLXArray([Int32](repeating: 1_048_576, count: 8), [8])
        let dummyGate: MLXArray = {
            let a = MLXArray([Float(1.0), 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [8])
            eval(a)
            return a
        }()
        let gateParams: MLXArray = {
            var v = Inkling2RowSkip.thresholds
            v.append(Float(Inkling2RowSkip.minRows))
            let a = MLXArray(v, [8])
            eval(a)
            return a
        }()
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var three: MLXArray { constants.three }
    static var eight: MLXArray { constants.eight }
    static var dummyGate: MLXArray { constants.dummyGate }
    static var gateParams: MLXArray { constants.gateParams }
    static var rows: MLXArray { CBv2MTPVerificationRowLimit.current?.array ?? eight }
    static var active: MLXArray? { CBv2MTPVerificationRowLimit.current?.array }

    static func routingInputs(_ inputs: [MLXArray]) -> [MLXArray] {
        guard enabled else { return inputs }
        var result = inputs
        result.append(rows)
        return result
    }
}

struct Inkling2DSparkRowSelection {
    let ids: MLXArray
    let probability: MLXArray
    let rowCount: MLXArray
    let gateOut: MLXArray?

    init(ids: MLXArray, probability: MLXArray, rowCount: MLXArray, gateOut: MLXArray? = nil) {
        self.ids = ids
        self.probability = probability
        self.rowCount = rowCount
        self.gateOut = gateOut
    }
}
