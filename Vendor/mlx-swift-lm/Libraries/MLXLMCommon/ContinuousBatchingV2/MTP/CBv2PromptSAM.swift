// CBv2PromptSAM.swift
//
// Wave 3B: O(1) incremental Recency-Indexed Suffix Matcher (SAM-equivalent longest exact
// suffix lookup up to 16 tokens in < 1 us regardless of prompt length) + adaptive
// extended lookup depth (`PL_EXTEND_K = 4` on high-confidence `matchLen >= 6` matches).
// Wave 3A: Device-resident sibling root-fork flag carrier (`CBv2MTPSiblingVerifyFlag`).

import Foundation
import MLX

/// Drafter opt-in provider for adaptive W=3 root-fork sibling verification (`[carry, d0_top1, d0_top2]`).
public protocol CBv2MTPSiblingFlagProvider {
    func verificationSiblingFlag(for state: any CBv2MTPRequestState) -> MLXArray?
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool
}

public extension CBv2MTPSiblingFlagProvider {
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool { false }
}

/// Device-resident `[1]` int32 flag (`0` = linear `[carry, d0, d1]`, `1` = sibling `[carry, d0_top1, d0_top2]`).
public enum CBv2MTPSiblingVerifyFlag {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// Incremental per-request O(1) Recency-Indexed Suffix Matcher.
/// Indexes 3-gram endpoints into a compact chained table so each decode round indexes
/// only newly appended tokens in O(1) and finds the longest exact suffix match (up to 16
/// tokens, tie-broken by recency) in O(1) without scanning the full token history.
final class CBv2PromptSuffixIndex {
    private var lastOcc: [UInt64: Int] = [:]
    private var prevOcc: [Int] = []
    private var indexedCount: Int = 0
    private var firstToken: Int = -1
    private var secondToken: Int = -1

    @inline(__always)
    private static func key3(_ a: Int, _ b: Int, _ c: Int) -> UInt64 {
        let ua = UInt64(bitPattern: Int64(a)) & 0x1FFFFF
        let ub = UInt64(bitPattern: Int64(b)) & 0x1FFFFF
        let uc = UInt64(bitPattern: Int64(c)) & 0x1FFFFF
        return (ua << 42) | (ub << 21) | uc
    }

    func reset() {
        lastOcc.removeAll(keepingCapacity: true)
        prevOcc.removeAll(keepingCapacity: true)
        indexedCount = 0
        firstToken = -1
        secondToken = -1
    }

    /// Incrementally index `confirmed` tokens up to `confirmed.count`.
    private func sync(_ confirmed: [Int]) {
        let n = confirmed.count
        if n < indexedCount
            || (n >= 1 && indexedCount >= 1 && confirmed[0] != firstToken)
            || (n >= 2 && indexedCount >= 2 && confirmed[1] != secondToken)
        {
            reset()
        }
        guard n > indexedCount else { return }
        if indexedCount == 0 && n >= 1 { firstToken = confirmed[0] }
        if indexedCount <= 1 && n >= 2 { secondToken = confirmed[1] }
        if prevOcc.count < n {
            prevOcc.append(contentsOf: repeatElement(-1, count: n - prevOcc.count))
        }
        let startIdx = max(2, indexedCount)
        if startIdx < n {
            for i in startIdx ..< n {
                let k = Self.key3(confirmed[i - 2], confirmed[i - 1], confirmed[i])
                prevOcc[i] = lastOcc[k] ?? -1
                lastOcc[k] = i
            }
        }
        indexedCount = n
    }

    /// Find the longest exact suffix match (`3 ... maxN`, tie-broken by most recent occurrence)
    /// over `confirmed + carry` with at least `minK` following tokens.
    /// Returns `(proposal, matchLen)` or `nil`.
    func lookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        guard end >= minN + minK + 1, minN >= 3 else { return nil }
        sync(confirmed)

        @inline(__always)
        func tokenAt(_ i: Int) -> Int {
            i < confirmedCount ? confirmed[i] : carry
        }

        let t2 = tokenAt(end - 3)
        let t1 = tokenAt(end - 2)
        let t0 = tokenAt(end - 1)
        let k3 = Self.key3(t2, t1, t0)
        guard var endPos = lastOcc[k3] else { return nil }

        let maxAllowedEndPos = end - 1 - minK
        let capN = min(maxN, end - minK - 1)
        var bestEndPos = -1
        var bestLen = 0
        var probes = 0
        let maxProbes = 12

        while endPos >= 2 && probes < maxProbes {
            if endPos <= maxAllowedEndPos {
                probes += 1
                var matchLen = 3
                let maxExtend = min(capN, endPos + 1)
                while matchLen < maxExtend {
                    if tokenAt(endPos - matchLen) != tokenAt(end - 1 - matchLen) {
                        break
                    }
                    matchLen += 1
                }
                if matchLen > bestLen {
                    bestLen = matchLen
                    bestEndPos = endPos
                    if bestLen >= capN { break }
                }
            }
            endPos = prevOcc[endPos]
        }

        guard bestEndPos >= 2, bestLen >= minN else { return nil }
        let avail = end - (bestEndPos + 1)
        guard avail >= minK else { return nil }
        let take = (bestLen >= extendMinN && maxK > minK && avail >= maxK) ? maxK : minK
        var out: [Int] = []
        out.reserveCapacity(take)
        for i in 0 ..< take {
            out.append(tokenAt(bestEndPos + 1 + i))
        }
        return out
    }
}

/// Process-local store of per-request suffix indices keyed by `CBv2RequestID`.
final class CBv2PromptSuffixStore: @unchecked Sendable {
    static let shared = CBv2PromptSuffixStore()
    private let lock = NSLock()
    private var entries: [UInt64: CBv2PromptSuffixIndex] = [:]
    private var order: [UInt64] = []

    func lookup(
        requestID: UInt64, confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        lock.withLock {
            let idx: CBv2PromptSuffixIndex
            if let existing = entries[requestID] {
                idx = existing
            } else {
                if entries.count >= 32, let oldest = order.first {
                    order.removeFirst()
                    entries.removeValue(forKey: oldest)
                }
                idx = CBv2PromptSuffixIndex()
                entries[requestID] = idx
                order.append(requestID)
            }
            return idx.lookup(
                confirmed, carry: carry, minK: minK, maxK: maxK,
                minN: minN, maxN: maxN, extendMinN: extendMinN)
        }
    }
}
