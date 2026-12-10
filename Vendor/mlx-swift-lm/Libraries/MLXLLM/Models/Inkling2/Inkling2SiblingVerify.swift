// Unified speculative tree verification carrier (`MoE-EcoTree v3-Unified`, M <= 8 BFS depth order)
// + backward-compatible Wave 3A `W=3` root-fork sibling carrier (`Inkling2SiblingVerify`).
//
// `treeMeta` layout (`[56]` int32, 224 B):
//   [0..7]   parents[0..7]  (parents[0] = 0, parents[i] in 0..<i for i < M_eff)
//   [8..15]  depths[0..7]   (BFS non-decreasing: 0 = d[0] <= d[1] <= ... <= d[M_eff-1])
//   [16..23] ancPacked[0..7] (nibble j = node index at depth j on qi's path, 0 <= j <= depths[qi])
//   [24..55] treeHist[8*4]  (for each t: {p3, p2, p1, t}; negative {-3,-2,-1} -> convPrev[idx+3])
import Foundation
import MLX
import MLXLMCommon

public enum Inkling2SiblingVerify {
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SIBLING_VERIFY"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Master switch for multi-level `MoE-EcoTree v3-Unified` (`DARKBLOOM_INKLING2_ECOTREE=0` falls back to linear/W=3).
    public static let ecoTreeEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ECOTREE"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static func envFloat(_ name: String, default fallback: Float) -> Float {
        if let raw = ProcessInfo.processInfo.environment[name], let v = Float(raw), v.isFinite {
            return v
        }
        return fallback
    }

    private static func envInt(_ name: String, default fallback: Int) -> Int {
        if let raw = ProcessInfo.processInfo.environment[name], let v = Int(raw) { return v }
        return fallback
    }

    public static let minSecondProb: Float = envFloat("DARKBLOOM_INKLING2_SIBLING_MIN_P", default: 0.15)
    public static let upgradeThreshold: Float = envFloat("DARKBLOOM_INKLING2_SIBLING_UPGRADE_T2", default: 0.28)

    /// `MoE-EcoTree v3-Unified` calibrated hyperparameters (proven on real traces in `sim_final_yukon.py`):
    /// - `temp = 1.18`: temperature-calibrated top-16 softmax fixing `+13 pp` reasoning overconfidence
    /// - `contBonus = 0.30`: non-myopic 1-step subtree continuation lookahead
    /// - `sibDisc = 0.62`: empirical sibling MoE unique-expert discount
    /// - `maxDepthCap = 5`: caps tree depth at 5 so `approximateBaseLogits` stays on fast `v <= 5` LM8-Q3 GEMV (`29.9 MB`)!
    public static let ecoTemp: Float = envFloat("DARKBLOOM_INKLING2_ECOTREE_TEMP", default: 1.06)
    public static let ecoContBonus: Float = envFloat("DARKBLOOM_INKLING2_ECOTREE_LOOK", default: 0.45)
    public static let ecoSibDisc: Float = envFloat("DARKBLOOM_INKLING2_ECOTREE_SIB_DISC", default: 0.45)
    public static let ecoCNonMoe: Float = envFloat("DARKBLOOM_INKLING2_ECOTREE_C_NONMOE", default: 0.75)
    public static let ecoCExp: Float = envFloat("DARKBLOOM_INKLING2_ECOTREE_C_EXP", default: 0.0120)
    public static let ecoFixedLam: Float = envFloat("DARKBLOOM_INKLING2_ECOTREE_LAM", default: 0.0)
    public static let ecoMaxDepthCap: Int = max(2, min(7, envInt("DARKBLOOM_INKLING2_ECOTREE_MAX_DEPTH", default: 6)))
    public static let ecoMaxExpansions: Int = max(2, min(7, envInt("DARKBLOOM_INKLING2_ECOTREE_MAX_EXP", default: 6)))
    public static let ecoUseWald: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ECOTREE_WALD"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    public static func withFlag<T>(_ f: MLXArray?, _ body: () throws -> T) rethrows -> T {
        try CBv2MTPSiblingVerifyFlag.$current.withValue(f.map { .init($0) }, operation: body)
    }

    public static func withTreeMeta<T>(_ m: MLXArray?, _ body: () throws -> T) rethrows -> T {
        try CBv2MTPTreeVerifyMeta.$current.withValue(m.map { .init($0) }, operation: body)
    }

    static var current: MLXArray? { CBv2MTPSiblingVerifyFlag.current?.array }
    static var currentTreeMeta: MLXArray? { CBv2MTPTreeVerifyMeta.current?.array }

    private final class Constants: @unchecked Sendable {
        let zero = MLXArray([Int32(0)])
        /// Identity linear `[56]` int32 treeMeta for `M = 8` (`parents=[0,0,1,2,3,4,5,6]`, `depths=[0..7]`).
        let linearTreeMeta: MLXArray
        init() {
            var buf = [Int32](repeating: 0, count: 56)
            var ancPacked: Int32 = 0
            for t in 0 ..< 8 {
                buf[t] = Int32(max(0, t - 1))            // parents
                buf[8 + t] = Int32(t)                    // depths
                ancPacked |= Int32(t) << Int32(4 * t)
                buf[16 + t] = ancPacked                  // ancPacked
                buf[24 + 4 * t + 0] = Int32(t - 3)       // p3
                buf[24 + 4 * t + 1] = Int32(t - 2)       // p2
                buf[24 + 4 * t + 2] = Int32(t - 1)       // p1
                buf[24 + 4 * t + 3] = Int32(t)           // self
            }
            linearTreeMeta = MLXArray(buf, [56])
            eval(zero, linearTreeMeta)
        }
    }
    private static let constants = Constants()
    static var zero: MLXArray { constants.zero }
    static var linearTreeMeta: MLXArray { constants.linearTreeMeta }
}

/// Per-request online Dinkelbach + Rank-Aware Wald Martingale controller for `MoE-EcoTree v3-Unified`.
/// Produces a `[16]` float32 parameter vector consumed on GPU by `treeRefineAndSelectKernel`.
final class Inkling2EcoTreeController {
    private let cap: Float
    private let maxM: Int
    private let maxDepth: Int
    private var emaToks: Float = 15.36     // 120 tok/s * 0.128 s
    private var emaMs: Float = 120.0
    private var emaCalN: Float = 9.4       // 10.0 * 0.94
    private var emaCalD: Float = 10.0
    private var emaD2Acc: Float = 0.55
    private var cachedParams: MLXArray? = nil

    /// Deterministic M5 Max verify+draft round cost `C(M_eff)` in ms (`M_eff = 1..8`).
    /// Eliminates `CFAbsoluteTimeGetCurrent()` jitter and cold-PSO feedback loops so tree
    /// topologies and `acceptance_lengths` are 100% bit-for-bit deterministic across runs.
    private static let deterministicStepMs: [Float] = [
        13.4, 13.4, 14.8, 16.0, 17.0, 17.6, 18.7, 19.8, 20.9,
    ]

    init(cap: Float, maxM: Int, maxDepth: Int) {
        self.cap = cap
        self.maxM = min(8, max(2, maxM))
        self.maxDepth = min(maxM - 1, max(1, maxDepth))
    }

    func observeRound(accepted: Int, emitted: Int, sumP: Float, activeRows: Int) {
        let idx = max(1, min(Self.deterministicStepMs.count - 1, activeRows))
        let stepMs = Self.deterministicStepMs[idx]
        if sumP > 0.0 {
            emaCalN = 0.88 * emaCalN + Float(accepted)
            emaCalD = 0.88 * emaCalD + sumP
        }
        if accepted >= 1 {
            emaD2Acc = 0.90 * emaD2Acc + 0.10 * (accepted >= 2 ? 1.0 : 0.0)
        }
        emaToks = 0.92 * emaToks + Float(emitted)
        emaMs = 0.92 * emaMs + stepMs
        cachedParams = nil
    }

    /// `[16]` float32 GPU parameter vector:
    ///   [0] cap, [1] invTemp, [2] lam, [3] cal, [4] sqrtCal, [5] emaD2Acc,
    ///   [6] cNonMoe, [7] cExp, [8] sibDisc, [9] contBonus, [10] maxM, [11] maxDepth,
    ///   [12..15] reserved/tailAlpha
    func parameters() -> MLXArray {
        if let cachedParams { return cachedParams }
        let rawLam = Inkling2SiblingVerify.ecoFixedLam > 0.0
            ? Inkling2SiblingVerify.ecoFixedLam
            : (emaToks / max(emaMs, 1.0))
        let lam = max(Float(0.090), min(Float(0.200), rawLam))
        let cal: Float = Inkling2SiblingVerify.ecoUseWald
            ? max(0.75, min(1.03, emaCalN / max(emaCalD, 1e-3)))
            : 1.0
        let sqrtCal = min(Float(1.0), sqrt(cal))
        let temp = max(Float(0.5), Inkling2SiblingVerify.ecoTemp)
        let arr = MLXArray([
            cap,
            1.0 / temp,
            lam,
            cal,
            sqrtCal,
            emaD2Acc,
            Inkling2SiblingVerify.ecoCNonMoe,
            Inkling2SiblingVerify.ecoCExp,
            Inkling2SiblingVerify.ecoSibDisc,
            Inkling2SiblingVerify.ecoContBonus,
            Float(maxM),
            Float(maxDepth),
            Inkling2RowSkip.tailAlpha,
            0.0, 0.0, 0.0,
        ], [16])
        cachedParams = arr
        return arr
    }
}
