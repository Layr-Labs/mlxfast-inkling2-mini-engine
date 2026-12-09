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
    /// Uncensored per-position online Bayesian RowSkip calibration (`DARKBLOOM_INKLING2_ADAPTIVE_RS=0`
    /// disables and keeps fixed thresholds; default ON).
    static let adaptiveEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_RS"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    @TaskLocal static var adaptiveOverride: Bool? = nil
    static var adaptiveActive: Bool { adaptiveOverride ?? adaptiveEnabled }

    /// Computes online-calibrated `(T1, T2, T3, T4)` from per-request uncensored verified-draft
    /// posteriors (`pos0` prior `2.2/4.0 = 0.55`, `pos1` prior `1.9/4.0 = 0.475` -> exact base
    /// thresholds on round 1).
    static func adaptiveThresholds(
        pos0Alpha: Float, pos0Beta: Float, pos1Alpha: Float, pos1Beta: Float
    ) -> (t1: Float, t2: Float, t3: Float, t4: Float) {
        let b1 = threshold1, b2 = threshold2, b3 = threshold3, b4 = threshold4
        let p0 = (2.2 + pos0Alpha) / (4.0 + pos0Alpha + pos0Beta)
        let p1 = (1.9 + pos1Alpha) / (4.0 + pos1Alpha + pos1Beta)
        var t1: Float
        if p0 < 0.55 {
            t1 = b1 + min(1.0, (0.55 - p0) / 0.25) * 0.23
        } else {
            t1 = b1 - min(1.0, (p0 - 0.55) / 0.25) * 0.09
        }
        var t2: Float
        if p1 < 0.475 {
            t2 = b2 + min(1.0, (0.475 - p1) / 0.25) * 0.23
        } else {
            t2 = b2 - min(1.0, (p1 - 0.475) / 0.275) * 0.10
        }
        t1 = min(0.50, max(0.15, t1))
        t2 = min(0.60, max(max(0.22, t1 + 0.06), t2))
        let delta2 = t2 - b2
        return (t1, t2, min(0.60, max(0.18, b3 + delta2)), min(0.60, max(0.18, b4 + delta2)))
    }

    static var threshold: Float { threshold2 }

    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let oneRow = MLXArray([Int32(1)])
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
        let five = MLXArray([Int32(5)])
        let unlimited = MLXArray([Int32(1 << 20)])
        init() { eval(one, oneRow, three, four, five, unlimited) }
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var oneRow: MLXArray { constants.oneRow }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
    static var five: MLXArray { constants.five }
    static var unlimited: MLXArray { constants.unlimited }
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
}
