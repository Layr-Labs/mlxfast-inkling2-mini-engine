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
        /// Wave 12 warm-up live-row counts (3- and 4-row verify windows).
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
    }
    private static let constants = Constants()
    /// Limit 1: a round whose first draft's probability is below this verifies the carry row
    /// alone (both drafts dead, as if the first were rejected). 0 keeps the two-row floor.
    /// `DARKBLOOM_INKLING2_ROW_SKIP_FIRST_THRESHOLD`, clamped to [0, 1].
    static let firstThreshold: Float = {
        let parsed = Float(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_FIRST_THRESHOLD"] ?? "")
        let value = parsed.flatMap { $0.isFinite ? $0 : nil } ?? 0.25
        return min(max(value, 0), 1)
    }()
    static var one: MLXArray { constants.one }
    static var all: MLXArray { constants.all }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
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
