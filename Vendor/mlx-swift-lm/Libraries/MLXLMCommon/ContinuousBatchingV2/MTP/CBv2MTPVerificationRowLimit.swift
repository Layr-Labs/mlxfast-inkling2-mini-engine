import Foundation
import MLX

/// Optional, request-owned device limit for a fixed-width exact verify graph.
public protocol CBv2MTPVerificationRowLimitProvider {
    func verificationRowLimit(for state: any CBv2MTPRequestState) -> MLXArray?
}

/// The target captures this lazy scalar while building one verification graph.
public enum CBv2MTPVerificationRowLimit {
    /// The engine publishes an immutable graph reference without suspending;
    /// consumers only bind it as a kernel input on that same engine queue.
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// P1 lookup-entry policy, read once. `DARKBLOOM_INKLING2_P1_MODE` (default 5; 0 = off): when a batch-1 round has
/// a lookup proposal and a confirmed chained draft, 1 picks on the device by the drafter's row count (below 3
/// takes the lookup), 2 by its step-0 probability (below `DARKBLOOM_INKLING2_P1_THETA`, default 0.5), 3 per
/// position at depth 2 (other depths as 2). 4 keeps the record's bypass and widens FF5's gate after a drafter
/// round that committed no draft. 5 and 6 pick as 1 and 2 between a chained draft and the raw cascade proposal,
/// used by FF5 or not; rounds without a chained draft keep FF5. `DARKBLOOM_INKLING2_P1_CENSUS=<path>` appends
/// one JSON line per batch-1 drafter round, and one per bypass round. Proposals only: the target verifies every
/// block.
public enum CBv2MTPP1 {
    public static let mode: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_MODE"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), (0 ... 6).contains(value)
        else { return 5 }
        return value
    }()
    public static let theta: Float = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_THETA"],
            let value = Float(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value.isFinite
        else { return 0.5 }
        return value
    }()
    public static let censusPath: String? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_P1_CENSUS"], !raw.isEmpty
        else { return nil }
        return raw
    }()
    /// Modes 1-3 and 5-6 arbitrate on the device.
    public static let arbitrates: Bool = mode != 0 && mode != 4
    /// Modes 5-6 arbitrate the raw cascade proposal on rounds with a chained draft.
    public static let hybrid: Bool = mode == 5 || mode == 6
    /// Modes 2, 3 and 6 pick by the drafter's step-0 probability; 1 and 5 by its row count.
    public static let usesProbability: Bool = mode == 2 || mode == 3 || mode == 6
    /// The drafter keeps its step probabilities as device scalars (probability modes, or the census).
    public static let keepsDraftProbabilities: Bool = usesProbability || censusPath != nil
    /// The engine reads the round's packet for P1 bookkeeping at readback.
    public static let observesReadback: Bool = mode != 0 || censusPath != nil
}

/// A drafter's own confidence for P1, as device scalars.
public protocol CBv2MTPDraftConfidenceProvider {
    /// `[1]` float32: the step-0 probability, then the running probability after step 1, of the round staged
    /// last. Empty unless `CBv2MTPP1.keepsDraftProbabilities`.
    func draftProbabilities(for state: any CBv2MTPRequestState) -> [MLXArray]
    /// True when a confirmed chained draft of `depth` exists and carries its row count, and its probabilities
    /// when `probabilities` is true.
    func confirmedDraftCarriesConfidence(
        for state: any CBv2MTPRequestState, depth: Int, probabilities: Bool
    ) -> Bool
}
