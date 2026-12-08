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
    private static let threshold3Override: Float? = parseThreshold("DARKBLOOM_INKLING2_ROW_SKIP_T3")
    static var threshold3: Float { threshold3Override ?? (Inkling2SpecTree.active ? 0.45 : 0.30) }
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
    let secondToken: MLXArray?
    let secondProbability: MLXArray?
    let treeMode: MLXArray?

    init(
        ids: MLXArray, probability: MLXArray, rowCount: MLXArray,
        secondToken: MLXArray? = nil, secondProbability: MLXArray? = nil,
        treeMode: MLXArray? = nil
    ) {
        self.ids = ids
        self.probability = probability
        self.rowCount = rowCount
        self.secondToken = secondToken
        self.secondProbability = secondProbability
        self.treeMode = treeMode
    }
}

/// 4-node short-conv-exact binary speculative tree control:
/// `treeMode[0] == 0`: linear `[0=root, 1=A1, 2=A2, 3=A3]` (0-ULP identical to stock).
/// `treeMode[0] == 1`: binary tree `[0=root, 1=A1(p=0), 2=B1(p=0), 3=A2(p=1)]`
///   (`liveRows = 3` cleanly skips `A2` when `cumP_2 < T2`; `liveRows = 4` keeps all 4 nodes).
/// Gated behind `DARKBLOOM_INKLING2_SPEC_TREE=0` (default ON) or `@TaskLocal enabledOverride`.
public enum Inkling2SpecTree {
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SPEC_TREE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    @TaskLocal public static var enabledOverride: Bool? = nil
    public static var active: Bool { enabledOverride ?? enabled }

    private static func parseThreshold(_ name: String) -> Float? {
        guard let raw = ProcessInfo.processInfo.environment[name],
            let parsed = Float(raw), parsed.isFinite
        else { return nil }
        return parsed
    }

    /// Bayes-optimal step-1 tree selector parameters: enter tree mode when `p_B1 >= minP2 &&
    /// (p1 + p_B1) >= minSumP12` and either `A2` is skipped (`cumP_2 < T2`) or `p_B1 >= alpha * cumP_2`.
    public static let alpha: Float = parseThreshold("DARKBLOOM_INKLING2_TREE_ALPHA") ?? 0.60
    public static let minP2: Float = parseThreshold("DARKBLOOM_INKLING2_TREE_MIN_P2") ?? 0.15
    public static let minSumP12: Float = parseThreshold("DARKBLOOM_INKLING2_TREE_MIN_P12") ?? 0.35

    private final class Constants: @unchecked Sendable {
        let zero = MLXArray([Int32(0)])
        let one = MLXArray([Int32(1)])
        let negOne = MLXArray([Float(-1)])
        init() { eval(zero, one, negOne) }
    }
    private static let constants = Constants()
    public static var zero: MLXArray { constants.zero }
    public static var one: MLXArray { constants.one }
    public static var negOne: MLXArray { constants.negOne }

    /// Active device scalar (`int32[1]`), or `nil` when speculative tree mode is disabled.
    public static var current: MLXArray? {
        active ? (CBv2MTPVerificationTreeMode.current?.array ?? zero) : nil
    }
}
