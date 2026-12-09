// Derived from submission f7b121e9-87dd-4fb4-a495-43332292dde8's Inkling2SiblingVerify.swift (Apache 2.0). Changed for: none in this file; the entry declares depth 2 (the record's value) instead of the source's 3.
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

    /// W=4 Adaptive Hybrid Tree (`[seed, d0_top1, d1, d0_top2]` via `sib=2` vs linear `[seed, d0, d1, d2]`):
    /// `DARKBLOOM_INKLING2_HYBRID_W4=0/1` (default `1` = enabled; set `0` for A/B).
    public static let hybridW4Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_HYBRID_W4"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    @TaskLocal public static var hybridW4Override: Bool? = nil
    public static var hybridW4Active: Bool { hybridW4Override ?? hybridW4Enabled }

    /// Minimum `p(d0_top2)` (`T_sib4`) for a free swap of slot 3 (`sib=2`) when `linKeep4` is true and `p(d0_top2) > P3`.
    public static let w4MinSecondProb: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_W4_MIN_P"],
           let v = Float(raw), v.isFinite
        {
            return v
        }
        return 0.15
    }()

    /// Minimum `p(d0_top2)` required to upgrade `rowCount = 3 -> 4` with `[seed, d0_top1, d1, d0_top2]` (`sib=2`)
    /// when `RowSkip` would otherwise keep `rowCount = 3` (`!linKeep4` or Step-2 early exit).
    /// Set `>= 2.0` to disable paid `3 -> 4` sibling upgrades while keeping free `linKeep4` swaps.
    public static let w4UpgradeThreshold: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_W4_UPGRADE_T3"],
           let v = Float(raw), v.isFinite
        {
            return v
        }
        return 0.45
    }()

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
