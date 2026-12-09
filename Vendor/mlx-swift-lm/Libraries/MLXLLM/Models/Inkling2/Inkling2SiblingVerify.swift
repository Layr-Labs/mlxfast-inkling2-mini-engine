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

    public static func withFlag<T>(_ f: MLXArray?, _ body: () throws -> T) rethrows -> T {
        try CBv2MTPSiblingVerifyFlag.$current.withValue(f.map { .init($0) }, operation: body)
    }

    static var current: MLXArray? {
        CBv2MTPSiblingVerifyFlag.current?.array
    }

    /// `DARKBLOOM_INKLING2_SIBLING_ATTN_LOG=1` (diagnostic): one stderr line per target attention
    /// call made while a sibling flag is bound, naming the prep path and the attention body.
    static let attnLogEnabled: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_ATTN_LOG"] == "1"

    static var attnLogActive: Bool { attnLogEnabled && current != nil }

    static func attnLog(_ message: @autoclosure () -> String) {
        guard attnLogActive else { return }
        FileHandle.standardError.write(Data(("[SIBATTN] " + message() + "\n").utf8))
    }

    static func storageTag(_ cache: Inkling2PagedAttention.PagedKV) -> String {
        switch cache.storage {
        case .slab: return "slab"
        case .segments(let segments): return "segments(\(segments.count))"
        case .segmentBuckets(let buckets): return "buckets(\(buckets.count))"
        }
    }

    private final class Constants: @unchecked Sendable {
        let zero = MLXArray([Int32(0)])
        init() { eval(zero) }
    }
    private static let constants = Constants()
    static var zero: MLXArray { constants.zero }
}
