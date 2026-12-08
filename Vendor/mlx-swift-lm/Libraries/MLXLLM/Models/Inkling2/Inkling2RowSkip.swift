import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"
    static let threshold: Float = {
        let parsed = Float(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD"] ?? "")
        return parsed.flatMap { $0.isFinite ? $0 : nil } ?? 0.40
    }()
    private final class Constants: @unchecked Sendable {
        /// Product of the draft probabilities so far, rows so far (the anchor).
        let one = MLXArray([Float(1), Float(1)])
        /// No limit: more rows than any step has.
        let all = MLXArray([Int32(1 << 20)])
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var all: MLXArray { constants.all }
    /// Draft depths whose rows the drafter can limit.
    static let depths = 2 ... 3
    static var rows: MLXArray { CBv2MTPVerificationRowLimit.current?.array ?? all }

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
}
