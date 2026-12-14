// Wave 3A: Adaptive LoopSeer Root-Fork sibling verification carrier.
// Propagates a device-resident `[1]` int32 flag through target attention and
// short-convolution kernels with zero host sync and zero extra PSOs:
// - W=3 (k=2): `0` = linear [carry, d0, d1], `1` = sibling [carry, d0_top1, d0_top2].
// - W=4 (k=3): `0` = linear [carry, d0, d1, d2], `1` = sibling [carry, d0_top1, d1, d0_top2],
//   `2` = depth-1 fork [carry, d0, d1_top1, d1_top2],
//   `3` = three-row root fork [carry, d0_top1, d0_top2, dead] (live rows 3).
// The sibling is the last row (row 2 for flag `3`). Flag `1` or `3`: logical position qstart + 1, attending the
// keys up to qstart and its own key; its short-conv state is the one after the carry row.
// Flag `2`: logical position qstart + 2 (second child of d0), attending the keys up to
// qstart + 1 and its own key; its short-conv state is the one after the d0 row.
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

    /// Root fork for three-draft rounds (`DARKBLOOM_INKLING2_SIBLING_K3`, default on with
    /// `enabled`): the last draft slot takes `d0_top2` when that beats the linear `d2` row.
    public static let k3Enabled: Bool = {
        guard enabled else { return false }
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_K3"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static func floatEnv(_ name: String, _ fallback: Float) -> Float {
        guard let raw = ProcessInfo.processInfo.environment[name], let v = Float(raw), v.isFinite
        else { return fallback }
        return v
    }

    /// Minimum `p(d0_top2)` for the three-draft fork (`DARKBLOOM_INKLING2_SIBLING_K3_MIN_P`).
    public static let k3MinSecondProb: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_MIN_P", 0.0)

    /// Minimum `p(d0_top2)` to upgrade `rowCount = 3 -> 4` with the fork when `RowSkip` would
    /// drop the `d2` row (`DARKBLOOM_INKLING2_SIBLING_K3_UPGRADE_T3`; capped at `threshold3`).
    public static let k3UpgradeThreshold: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_UPGRADE_T3", 2.0)

    /// Minimum `p(d0_top2)` to fork with `rowCount = 2 -> 4` (`[carry, d0, d1, d0_top2]`) when RowSkip
    /// dropped the `d1` row (`DARKBLOOM_INKLING2_SIBLING_K3_PREV2_T`; `2.0` = off).
    public static let k3Prev2Threshold: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_PREV2_T", 2.0)

    /// Minimum `p(d0_top2)` to fork with `rowCount = 1 -> 4` when RowSkip dropped the `d0` row; the
    /// `d1` slot then holds the dead step's `0` (`DARKBLOOM_INKLING2_SIBLING_K3_PREV1_T`; `2.0` = off).
    public static let k3Prev1Threshold: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_PREV1_T", 2.0)

    /// Fork when `p(d0_top2) * ratio > p(d0) p(d1) p(d2)` (`DARKBLOOM_INKLING2_SIBLING_K3_RATIO`).
    public static let k3Ratio: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_RATIO", 1.0)

    /// Three-row root fork for three-draft rounds (`DARKBLOOM_INKLING2_SIBLING_K3_R3`, default on with
    /// `k3Enabled`): when the `d2` row ends dead, `d0_top2` takes row 2 (`[carry, d0, d0_top2, dead]`,
    /// flag `3`) at no extra verify row.
    public static let k3R3Enabled: Bool = {
        guard k3Enabled else { return false }
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_K3_R3"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Minimum `p(d0_top2)` for the three-row root fork (`DARKBLOOM_INKLING2_SIBLING_K3_R3_MIN_P`).
    public static let k3R3MinProb: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_R3_MIN_P", 0.0)

    /// Minimum `p(d0_top2)` to upgrade `rowCount = 2 -> 3` with the three-row root fork when RowSkip
    /// dropped the `d1` row (`DARKBLOOM_INKLING2_SIBLING_K3_R3_UPGRADE_T2`; `2.0` = `3 -> 3` swaps only).
    public static let k3R3UpgradeT2: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_R3_UPGRADE_T2", 0.30)

    /// Three-row root fork swaps `d1` when `p(d0_top2) * ratio > p(d0) p(d1)`
    /// (`DARKBLOOM_INKLING2_SIBLING_K3_R3_RATIO`).
    public static let k3R3Ratio: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_R3_RATIO", 1.0)

    /// Depth-1 fork for three-draft rounds (`DARKBLOOM_INKLING2_SIBLING_K3_D1`, default on with
    /// `k3Enabled`): the last draft slot takes `d1_top2` (`[carry, d0, d1_top1, d1_top2]`, flag `2`)
    /// when `p(d0) p(d1_top2)` beats both the linear `d2` row and the root fork's `p(d0_top2)`.
    public static let k3Depth1Enabled: Bool = {
        guard k3Enabled else { return false }
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_K3_D1"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Minimum `p(d0) p(d1_top2)` for the depth-1 fork (`DARKBLOOM_INKLING2_SIBLING_K3_D1_MIN_P`).
    public static let k3Depth1MinProb: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_D1_MIN_P", 0.0)

    /// Minimum `p(d0) p(d1_top2)` to upgrade `rowCount = 3 -> 4` with the depth-1 fork when RowSkip
    /// would drop the `d2` row (capped at `threshold3`), or `2 -> 4` when it dropped the `d1_top1`
    /// row (uncapped) (`DARKBLOOM_INKLING2_SIBLING_K3_D1_UPGRADE_T3`; `2.0` = off).
    public static let k3Depth1UpgradeThreshold: Float =
        floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_D1_UPGRADE_T3", 2.0)

    /// Depth-1 fork when `p(d0) p(d1_top2) * ratio > p(d0) p(d1) p(d2)`
    /// (`DARKBLOOM_INKLING2_SIBLING_K3_D1_RATIO`).
    public static let k3Depth1Ratio: Float = floatEnv("DARKBLOOM_INKLING2_SIBLING_K3_D1_RATIO", 1.0)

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
