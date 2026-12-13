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

    static let feedbackEnabled = enabled
        && ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_FEEDBACK"] != "0"

    /// Keep the public one-word flag separate from the private observation.
    /// Only the verifier that actually uses this proposal can mark it eligible.
    struct Proposal {
        let flag: MLXArray
        let history: MLXArray?
        var verified = false

        init(_ output: MLXArray) {
            flag = output[0 ..< 1]
            history = output.dim(0) == Inkling2RowSkip.Feedback.words ? output : nil
        }
    }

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
