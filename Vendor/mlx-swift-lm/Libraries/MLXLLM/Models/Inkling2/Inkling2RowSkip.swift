import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"
    private static func envThreshold(_ name: String, default value: Float) -> Float {
        let parsed = Float(ProcessInfo.processInfo.environment[name] ?? "")
        return parsed.flatMap { $0.isFinite ? $0 : nil } ?? value
    }
    static let threshold1: Float = envThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T1", default: 0.25)
    static let threshold2: Float = envThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T2", default: 0.30)
    static let threshold: Float = envThreshold("DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD", default: 0.30)
    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
        let unlimited = MLXArray([Int32(1 << 20)])
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
    static var unlimited: MLXArray { constants.unlimited }
    static var rows: MLXArray { CBv2MTPVerificationRowLimit.current?.array ?? unlimited }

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
