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
    static var threshold: Float { threshold2 }

    /// Optional `W = 3` (`d = 2`) Tree/Fork (opt-in via `DARKBLOOM_INKLING2_TREE_FORK=1`;
    /// controlled A/B showed pure linear `d = 2` + GPU early-exit beats fork on average decode).
    static let treeForkEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_TREE_FORK"]?.lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }()
    static let forkTau2: Float = parseThreshold("DARKBLOOM_INKLING2_FORK_TAU2") ?? 0.26

    /// GPU early exit of Markov step 1+ when step 0 already decides final `liveRows` (`DARKBLOOM_INKLING2_ROW_SKIP_EARLY_EXIT=0` disables).
    static let earlyExitEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_EARLY_EXIT"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1), Float(0), Float(bitPattern: 0xFFFF_FFFF)])
        // `[liveRows, forkRow]` where `forkRow == 0` means linear chain and `forkRow == 2` means slot 2 forks off slot 0.
        let oneRow = MLXArray([Int32(1), Int32(0)])
        let three = MLXArray([Int32(3), Int32(0)])
        let four = MLXArray([Int32(4), Int32(0)])
        let unlimited = MLXArray([Int32(1 << 20), Int32(0)])
        let aliveTrue = MLXArray([Int32(1)])
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var oneRow: MLXArray { constants.oneRow }
    static var three: MLXArray { constants.three }
    static var four: MLXArray { constants.four }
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
}
