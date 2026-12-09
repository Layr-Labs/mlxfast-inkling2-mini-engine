// Derived from submission f7b121e9-87dd-4fb4-a495-43332292dde8's Inkling2RowSkip.swift (Apache 2.0). Changed for: none in this file; the entry declares depth 2 (the record's value) instead of the source's 3.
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
    /// Exact Full-64K `Z_64k` partition function piggybacked onto `foldArgmax1TPRKernel`
    /// (`DARKBLOOM_INKLING2_Z64K=1`, default `0` = untouched truncated top-K softmax).
    static let z64kEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_Z64K"]?.lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }()
    @TaskLocal static var z64kOverride: Bool? = nil
    static var z64kActive: Bool { z64kOverride ?? z64kEnabled }
    static var threshold: Float { threshold2 }

    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let oneRow = MLXArray([Int32(1)])
        let three = MLXArray([Int32(3)])
        let four = MLXArray([Int32(4)])
        let five = MLXArray([Int32(5)])
        let unlimited = MLXArray([Int32(1 << 20)])
        let emptySibling = MLXArray([Int32(-1), Int32(0)])
        init() { eval(one, oneRow, three, four, five, unlimited, emptySibling) }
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
