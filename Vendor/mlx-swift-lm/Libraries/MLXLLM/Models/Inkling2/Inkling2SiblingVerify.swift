import Foundation
import MLX
import MLXLMCommon

public enum Inkling2SiblingVerify {
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_VERIFY"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Minimum `p(d0_top2)` required to fork slot 2 to `d0_top2` when `p2 > p1 * p_step1`
    /// (zero overlap penalty thanks to sibling-aware post-verify `speculateNextRound`).
    public static let minSecondProb: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_MIN_P"],
           let v = Float(raw), v.isFinite
        {
            return v
        }
        return 0.15
    }()

    /// Minimum `p(d0_top2)` required to upgrade `rowCount = 2 -> 3` with `[t0, d0_top1, d0_top2]`
    /// when `RowSkip` would otherwise drop row 2 (`cumP < threshold2`). Strictly above theoretical
    /// break-even `0.181 * (1 + p1) ~ 0.26` while capturing single-step ties missed at `0.35`.
    public static let upgradeThreshold: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_UPGRADE_T2"],
           let v = Float(raw), v.isFinite
        {
            return v
        }
        return 0.28
    }()

    /// Zero-overhead device-only `p1`-gated fork-vs-chain mode (`DARKBLOOM_INKLING2_P1_FORK=0..3`, default `1`):
    /// - `0`: exact baseline (`T=1.0, FB=1.0, minP=0.15, upT=0.28`, gate off)
    /// - `1`: switch to `FORK_TUNE1` (`T=1.25, FB=1.25, minP=0.12, upT=0.24`) when raw `p1 < 0.45`
    /// - `2`: switch to `FORK_TUNE1` when raw `p1 < 0.55`
    /// - `3`: switch to `FORK_TUNE1` when raw `p1 < 0.65`
    /// Optional float override `DARKBLOOM_INKLING2_P1_FORK_GATE` directly sets the raw `p1` threshold.
    public static let p1ForkMode: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_FORK"],
              let v = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), (0 ... 3).contains(v)
        else { return 0 }
        return v
    }()

    public static let p1ForkGateEnv: Float? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_FORK_GATE"],
              let v = Float(raw.trimmingCharacters(in: .whitespacesAndNewlines)), v.isFinite
        else { return nil }
        return v
    }()

    @TaskLocal public static var p1ForkOverride: Int? = nil
    public static var p1ForkActive: Int { p1ForkOverride ?? p1ForkMode }

    public static var p1ForkGate: Float {
        if p1ForkOverride == nil, let g = p1ForkGateEnv { return g }
        switch p1ForkActive {
        case 1: return 0.45
        case 2: return 0.55
        case 3: return 0.65
        default: return 0.0
        }
    }

    static let hybridThreshold: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_HYBRID_MIN_P"],
            let value = Float(raw), value.isFinite, (0 ... 1).contains(value)
        {
            return value
        }
        return 0.26
    }()

    static let metalHeader = """
        inline int ink2_sibling_column(int rows, int mode) {
            if (rows == 4 && mode == 2) return 3;
            if ((rows == 3 || rows == 4) && mode == 1) return 2;
            return -1;
        }
        """

    static func logicalColumns(_ count: Int, flag: MLXArray) -> MLXArray {
        let columns = MLXArray(Int32(0) ..< Int32(count))
        var sibling = logicalAnd(equal(flag, 1), equal(columns, 2))
        if count == 4 {
            sibling = logicalOr(sibling, logicalAnd(equal(flag, 2), equal(columns, 3)))
        }
        return which(sibling, MLXArray(Int32(1)), columns)
    }

    static func convolutionHistory(
        _ previous: MLXArray, _ input: MLXArray, flag: MLXArray, after: Bool
    ) -> MLXArray {
        let rows = input.dim(1), keep = previous.dim(1)
        let context = concatenated([previous, input], axis: 1)
        let columns = MLXArray(Int32(0) ..< Int32(rows)).reshaped(rows, 1)
        let taps = MLXArray(Int32(0) ..< Int32(keep))
        let logical = logicalColumns(rows, flag: flag).reshaped(rows, 1)
        let history = after
            ? which(equal(taps, Int32(keep - 1)), columns + Int32(keep), logical + taps + 1)
            : logical + taps
        return take(context, history, axis: 1).squeezed(axis: 0)
    }

    static func flag(forRows rows: Int, batch: Int = 1) -> MLXArray? {
        guard batch == 1, (3 ... 4).contains(rows) else { return nil }
        return current
    }

    public static func withFlag<T>(_ f: MLXArray?, _ body: () throws -> T) rethrows -> T {
        try CBv2MTPSiblingVerifyFlag.$current.withValue(f.map { .init($0) }, operation: body)
    }

    static var current: MLXArray? {
        CBv2MTPSiblingVerifyFlag.current?.array
    }

    private final class Constants: @unchecked Sendable {
        let zero = MLXArray([Int32(0)])
        init() { eval(zero) }
    }
    private static let constants = Constants()
    static var zero: MLXArray { constants.zero }
}
