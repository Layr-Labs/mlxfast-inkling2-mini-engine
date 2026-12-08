import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"
    static let threshold: Float = {
        let parsed = Float(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD"] ?? "")
        return parsed.flatMap { $0.isFinite ? $0 : nil } ?? 0.30
    }()
    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let three = MLXArray([Int32(3)])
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
    static var three: MLXArray { constants.three }
    static var rows: MLXArray { CBv2MTPVerificationRowLimit.current?.array ?? three }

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
