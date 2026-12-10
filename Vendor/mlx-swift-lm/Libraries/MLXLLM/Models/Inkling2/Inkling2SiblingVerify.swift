// Wave 3A: Adaptive W=3 LoopSeer Root-Fork sibling verification carrier.
// Propagates a device-resident `[1]` int32 flag (`0` = linear [carry, d0, d1],
// `1` = sibling root-fork [carry, d0_top1, d0_top2]) through target attention
// and short-convolution kernels with zero host sync and zero extra PSOs.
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

    /// Asymmetric W=4 Fork (`DARKBLOOM_INKLING2_MTP3_ASYM_W4` / `DARKBLOOM_INKLING2_ASYM_W4`, default `0`):
    /// - `0`: off (`depth = 3` uses strictly greedy-exact symmetric linear W=4 + RowSkip T3/M3 + W=3 root-fork fallback)
    /// - `1`: when `rowCount == 3` and `RowSkip` drops `d2_1`, upgrade slot 3 to `d0_top2` (`sibFlag = 2`)
    /// - `2`: same as `1`, plus also replace `d2_1` with `d0_top2` when `p(d0_top2) > cumP_3`
    public static let asymW4Mode: Int = {
        guard let raw = (ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MTP3_ASYM_W4"]
            ?? ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ASYM_W4"])?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return 0 }
        if ["true", "yes", "on"].contains(raw) { return 1 }
        if let v = Int(raw), (0 ... 2).contains(v) { return v }
        return 0
    }()

    /// Minimum `p(d0_top2)` required to attach `d0_top2` at slot 3 in `ASYM_W4` mode (`DARKBLOOM_INKLING2_ASYM_W4_T3`, default `0.18`).
    public static let asymW4Threshold: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ASYM_W4_T3"],
           let v = Float(raw), v.isFinite
        {
            return v
        }
        return 0.18
    }()

    @TaskLocal public static var asymW4Override: Int? = nil
    public static var asymW4Active: Int { asymW4Override ?? asymW4Mode }

    public static var p1ForkGate: Float {
        if p1ForkOverride == nil, let g = p1ForkGateEnv { return g }
        switch p1ForkActive {
        case 1: return 0.45
        case 2: return 0.55
        case 3: return 0.65
        default: return 0.0
        }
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
