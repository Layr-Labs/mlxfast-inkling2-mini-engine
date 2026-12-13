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
        ?? parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD") ?? 0.35
    static let threshold3: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T3") ?? 0.30
    static let threshold4: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T4") ?? 0.30
    static let marginal1: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M1") ?? 0.00
    static let marginal2: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M2") ?? 0.00
    static let marginal3: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M3") ?? 0.00
    static let marginal4: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_M4") ?? 0.00
    /// Optional unvisited-tail mass calibration (`mass += alpha * exp(minTopK - top)`). Default `0.0` preserves proven thresholds.
    static let tailAlpha: Float = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_TAIL_ALPHA") ?? 0.0
    /// Gate dead Markov steps (`step >= 1` when `previousRowCount <= step`) on GPU with zero accuracy change.
    static let gateDeadSteps: Bool = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_GATE_STEPS"] != "0"
    /// Also gate Markov step >= 1 whenever `previousProbability < threshold[step + 1]` (exact because `cumP <= prevP`).
    static let markovProbGateEnabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_EARLY_EXIT"] != "0"
    static var threshold: Float { threshold2 }

    /// One immutable previous W3 result and this verification's device token view.
    /// Layout: branch, bin (0 means unobserved), A/B/C, pA/pAC/pB, two
    /// triples of (count, sum of linear residuals, sum of sibling residuals).
    struct Feedback {
        static let words = 14
        let history: MLXArray
        let votes: MLXArray
    }

    static var initialFeedback: Feedback? {
        guard Inkling2SiblingVerify.feedbackEnabled && Inkling2Kernels.fusedLayerActive else { return nil }
        return constants.emptyFeedback
    }

    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let oneRow = MLXArray([Int32(1)])
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
        let five = MLXArray([Int32(5)])
        let unlimited = MLXArray([Int32(1 << 20)])
        let emptySibling = MLXArray([Int32(-1), Int32(0)])
        let emptyFeedback = Feedback(
            history: MLXArray([Int32](repeating: 0, count: Feedback.words)),
            votes: MLXArray([Int32(-1), -1, -1], [1, 3]))
        init() {
            eval(one, oneRow, three, four, five, unlimited, emptySibling,
                 emptyFeedback.history, emptyFeedback.votes)
        }
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var oneRow: MLXArray { constants.oneRow }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
    static var five: MLXArray { constants.five }
    static var unlimited: MLXArray { constants.unlimited }
    static var emptySibling: MLXArray { constants.emptySibling }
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
    let siblingState: MLXArray?
}
