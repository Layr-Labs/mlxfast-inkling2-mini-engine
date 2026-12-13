import Foundation
import MLX

/// Optional, request-owned device limit for a fixed-width exact verify graph.
public protocol CBv2MTPVerificationRowLimitProvider {
    func verificationRowLimit(for state: any CBv2MTPRequestState) -> MLXArray?
    func verificationAlternatives(for state: any CBv2MTPRequestState) -> [MLXArray]
}

extension CBv2MTPVerificationRowLimitProvider {
    public func verificationAlternatives(for state: any CBv2MTPRequestState) -> [MLXArray] { [] }
}

/// The target captures this lazy scalar while building one verification graph.
public enum CBv2MTPVerificationRowLimit {
    /// Owned by one synchronous verification graph build. The model publishes a new
    /// lazy scalar for the packet builder. Already encoded visits keep their inputs.
    public final class Window {
        public let candidates: [MLXArray]
        public var effectiveLimit: MLXArray?
        public var observation: MLXArray?

        init(candidates: [MLXArray]) { self.candidates = candidates }
    }

    /// The engine publishes an immutable graph reference without suspending;
    /// consumers only bind it as a kernel input on that same engine queue.
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public let window: Window?
        public init(_ array: MLXArray, window: Window? = nil) {
            self.array = array
            self.window = window
        }
    }
    @TaskLocal public static var current: Value? = nil

    /// Observation only. The ordinary acceptance readback already contains the
    /// full exact prefix. Report counts for every possible cut so a separate
    /// calibration pass need not replay the target. Never log token or expert IDs.
    static func reportObservation(
        _ packet: [Int32], depth k: Int, offset: Int, remaining: Int, stopTokens: Set<Int>
    ) {
        let stride = (k + 1) * 8
        let start = offset + 3 + 2 * k
        guard packet.count == start + 30 * stride,
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_LOOP_VETO"] == "observe"
        else { return }
        let base = Int(packet[offset])
        let first = Int(packet[offset + 1]), last = Int(packet[offset + 2])
        guard 1 <= last, last <= first, first <= base, base <= k + 1 else { return }
        var accepted = 0
        while accepted < base - 1 && packet[accepted] == packet[k + accepted] {
            accepted += 1
        }
        var confirmed = min(remaining, accepted + 1)
        guard confirmed > 0 else { return }
        for j in 0 ..< confirmed {
            let token = packet[k + j]
            guard token >= 0 else { return }
            if stopTokens.contains(Int(token)) {
                confirmed = j + 1
                break
            }
        }
        let gaps = packet[(offset + 3) ..< start].map {
            String(Float(bitPattern: UInt32(bitPattern: $0)))
        }
        var counts: [String] = []
        counts.reserveCapacity(30 * k)
        for visit in 0 ..< 30 {
            let p = start + visit * stride
            let full = Set(packet[p ..< (p + base * 8)]).count
            for kept in 1 ... k {
                let live = min(kept, base)
                counts.append(String(full - Set(packet[p ..< (p + live * 8)]).count))
            }
        }
        let line = "loop_veto k=\(k) base=\(base) first=\(first) last=\(last) accepted=\(accepted)"
            + " confirmed=\(confirmed) gaps=\(gaps.joined(separator: ",")) removed=\(counts.joined(separator: ","))\n"
        FileHandle.standardError.write(Data(line.utf8))
    }
}
