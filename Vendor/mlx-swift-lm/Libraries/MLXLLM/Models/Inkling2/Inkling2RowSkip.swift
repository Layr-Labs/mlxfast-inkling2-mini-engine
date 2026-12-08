import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"

    private static func parseThreshold(_ name: String) -> Float? {
        guard let raw = ProcessInfo.processInfo.environment[name],
            let parsed = Float(raw), parsed.isFinite
        else { return nil }
        return parsed
    }

    static let threshold1: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T1") ?? 0.25
    static let threshold2: Float =
        parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T2")
        ?? parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD") ?? 0.30
    static let threshold3: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T3") ?? 0.30
    static let threshold4: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T4") ?? 0.30
    static let marginal1: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M1") ?? 0.00
    static let marginal2: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M2") ?? 0.00
    static let marginal3: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M3") ?? 0.00
    static let marginal4: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M4") ?? 0.00
    static var threshold: Float { threshold2 }

    /// GPU early exit of Markov step `s >= 1` when earlier step already decided final `liveRows`
    /// (`DARKBLOOM_INKLING2_ROW_SKIP_EARLY_EXIT=0` disables).
    static let earlyExitEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_EARLY_EXIT"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let oneRow = MLXArray([Int32(1)])
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
        let five = MLXArray([Int32(5)])
        let unlimited = MLXArray([Int32(1 << 20)])
        let aliveTrue = MLXArray([Int32(1)])
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var oneRow: MLXArray { constants.oneRow }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
    static var five: MLXArray { constants.five }
    static var unlimited: MLXArray { constants.unlimited }
    static var aliveTrue: MLXArray { constants.aliveTrue }
    static var current: MLXArray? { enabled ? CBv2MTPVerificationRowLimit.current?.array : nil }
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
    let alive: MLXArray

    init(
        ids: MLXArray, probability: MLXArray, rowCount: MLXArray,
        alive: MLXArray = Inkling2RowSkip.aliveTrue
    ) {
        self.ids = ids
        self.probability = probability
        self.rowCount = rowCount
        self.alive = alive
    }
}
