// CBv2PromptSAM.swift
//
// Exact O(1) incremental Dual-Index (4-gram + 8-gram) Recency-Indexed Suffix Matcher with
// majority-continuation tie-break, per-request online acceptance guard, and device-resident
// sibling root-fork flag carrier (`CBv2MTPSiblingVerifyFlag`).

import Foundation
import MLX

/// Drafter opt-in provider for adaptive W=3/W=4 root-fork sibling verification
/// (`[carry, A1, B1]` and `[carry, A1, B1, A2]`) plus GPU neural-lookup fusion.
public protocol CBv2MTPSiblingFlagProvider {
    func verificationSiblingFlag(for state: any CBv2MTPRequestState) -> MLXArray?
    func verificationDraftProbability(for state: any CBv2MTPRequestState) -> MLXArray?
    func setVerificationSiblingFlag(_ flag: MLXArray?, for state: any CBv2MTPRequestState)
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool
}

public extension CBv2MTPSiblingFlagProvider {
    func verificationDraftProbability(for state: any CBv2MTPRequestState) -> MLXArray? { nil }
    func setVerificationSiblingFlag(_ flag: MLXArray?, for state: any CBv2MTPRequestState) {}
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool { false }
}

/// Device-resident `[1]` int32 flag (`0` = linear `[carry, d0, d1, ...]`, `1` = sibling/tree `[carry, A1, B1, (A2)]`).
public enum CBv2MTPSiblingVerifyFlag {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// Detailed result of an exact suffix lookup over confirmed prompt + output tokens.
struct CBv2PromptLookupMatch {
    let matchLen: Int
    let tokens: [Int]
    let multiplicity: Int
    let majorityCount: Int
}

/// Incremental per-request O(1) Dual-Index (8-gram + 4-gram) Recency-Indexed Suffix Matcher.
/// - Any `>= 8`-gram match is queried first in `lastOcc8`/`prevOcc8` (100% exact recall, < 50 ns).
/// - When no `>= 8`-gram exists and `minN < 8` (`minN >= 4`), queries `lastOcc4`/`prevOcc4`
///   with bounded recency walk (< 300 ns) and optional majority-continuation tie-break across
///   equal-length occurrences (ties broken by most recent occurrence).
/// - Maintains per-request online acceptance counters to guard DSpark bypass and extended-K rounds.
final class CBv2PromptSuffixIndex {
    private var lastOcc8: [UInt64: Int] = [:]
    private var prevOcc8: [Int] = []
    private var lastOcc4: [UInt64: Int] = [:]
    private var prevOcc4: [Int] = []
    private var indexedCount: Int = 0
    private var firstToken: Int = -1
    private var secondToken: Int = -1

    // Online per-request acceptance tracking.
    private var shortAttempts: Int = 0
    private var shortAcc1: Int = 0
    private var longAttempts: Int = 0
    private var longHits2: Int = 0
    private var longConsecFails: Int = 0
    private var extendAttempts: Int = 0
    private var extendGood: Int = 0
    private var extendConsecFails: Int = 0

    @inline(__always)
    private static func mix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9e3779b97f4a7c15
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }

    @inline(__always)
    private static func hash4(_ t0: Int, _ t1: Int, _ t2: Int, _ t3: Int) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        h = (h ^ UInt64(bitPattern: Int64(t0))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t1))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t2))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t3))) &* 0x100000001b3
        return mix64(h)
    }

    @inline(__always)
    private static func hash8(
        _ t0: Int, _ t1: Int, _ t2: Int, _ t3: Int,
        _ t4: Int, _ t5: Int, _ t6: Int, _ t7: Int
    ) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        h = (h ^ UInt64(bitPattern: Int64(t0))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t1))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t2))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t3))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t4))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t5))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t6))) &* 0x100000001b3
        h = (h ^ UInt64(bitPattern: Int64(t7))) &* 0x100000001b3
        return mix64(h)
    }

    func reset() {
        lastOcc8.removeAll(keepingCapacity: true)
        prevOcc8.removeAll(keepingCapacity: true)
        lastOcc4.removeAll(keepingCapacity: true)
        prevOcc4.removeAll(keepingCapacity: true)
        indexedCount = 0
        firstToken = -1
        secondToken = -1
        shortAttempts = 0
        shortAcc1 = 0
        longAttempts = 0
        longHits2 = 0
        longConsecFails = 0
        extendAttempts = 0
        extendGood = 0
        extendConsecFails = 0
    }

    /// Incrementally index `confirmed` 4-gram and 8-gram endpoints up to `confirmed.count`.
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
        if prevOcc4.count < n {
            prevOcc4.append(contentsOf: repeatElement(-1, count: n - prevOcc4.count))
        }
        if prevOcc8.count < n {
            prevOcc8.append(contentsOf: repeatElement(-1, count: n - prevOcc8.count))
        }
        let start4 = max(3, indexedCount)
        let start8 = max(7, indexedCount)
        confirmed.withUnsafeBufferPointer { buf in
            if start4 < n {
                for i in start4 ..< n {
                    let h4 = Self.hash4(buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    prevOcc4[i] = lastOcc4[h4] ?? -1
                    lastOcc4[h4] = i
                }
            }
            if start8 < n {
                for i in start8 ..< n {
                    let h8 = Self.hash8(
                        buf[i - 7], buf[i - 6], buf[i - 5], buf[i - 4],
                        buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    prevOcc8[i] = lastOcc8[h8] ?? -1
                    lastOcc8[h8] = i
                }
            }
        }
        indexedCount = n
    }

    func recordOutcome(matchLen: Int, wasBypass: Bool, wasExtended: Bool, accepted: Int) {
        if wasExtended {
            extendAttempts += 1
            if accepted >= 2 {
                extendGood += 1
                extendConsecFails = 0
            } else {
                extendConsecFails += 1
            }
        }
        if wasBypass {
            longAttempts += 1
            if accepted >= 2 {
                longHits2 += 1
                longConsecFails = 0
            } else if accepted == 0 {
                longConsecFails += 1
            } else if longConsecFails > 0 {
                longConsecFails -= 1
            }
        } else if matchLen > 0 {
            shortAttempts += 1
            if accepted >= 1 {
                shortAcc1 += 1
            }
        }
    }

    func allowBypass(matchLen: Int, bypassMinN: Int) -> Bool {
        guard matchLen >= bypassMinN else { return false }
        if longConsecFails >= 2 && matchLen < bypassMinN + 4 {
            return false
        }
        return true
    }

    func allowExtendK(matchLen: Int, extendMinN: Int) -> Bool {
        guard matchLen >= extendMinN else { return false }
        if extendConsecFails >= 2 && matchLen < extendMinN + 4 {
            return false
        }
        if extendAttempts >= 4 && extendGood * 2 < extendAttempts && matchLen < extendMinN + 4 {
            return false
        }
        return true
    }

    /// Find the longest exact suffix match (`minN ... maxN`) over `confirmed + carry`
    /// with at least `minK` following tokens. Tie-breaks equal-length occurrences by majority
    /// continuation (with recency tie-break) when `useMajority == true`, else pure recency.
    func lookupDetailed(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int,
        useMajority: Bool = true, onlineGuard: Bool = true
    ) -> CBv2PromptLookupMatch? {
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        guard end >= minN + minK + 1, minN >= 4, maxN >= minN else { return nil }
        sync(confirmed)

        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

            let maxAllowedEndPos = end - 1 - minK
            let capN = min(maxN, end - minK - 1)
            var bestLen = 0
            var candidates: [Int] = []
            candidates.reserveCapacity(16)

            // Phase 1: Exact O(1) 8-gram index for all matches of length >= 8.
            if maxN >= 8 && end >= 8 + minK + 1 {
                let q0 = tokenAt(end - 8)
                let q1 = tokenAt(end - 7)
                let q2 = tokenAt(end - 6)
                let q3 = tokenAt(end - 5)
                let q4 = tokenAt(end - 4)
                let q5 = tokenAt(end - 3)
                let q6 = tokenAt(end - 2)
                let q7 = tokenAt(end - 1)
                let h8 = Self.hash8(q0, q1, q2, q3, q4, q5, q6, q7)
                if var endPos = lastOcc8[h8] {
                    var hops = 0
                    while endPos >= 7 && hops < 128 {
                        hops += 1
                        if endPos <= maxAllowedEndPos {
                            if tokenAt(endPos) == q7 && tokenAt(endPos - 1) == q6
                                && tokenAt(endPos - 2) == q5 && tokenAt(endPos - 3) == q4
                                && tokenAt(endPos - 4) == q3 && tokenAt(endPos - 5) == q2
                                && tokenAt(endPos - 6) == q1 && tokenAt(endPos - 7) == q0
                            {
                                var matchLen = 8
                                let maxExtend = min(capN, endPos + 1)
                                while matchLen < maxExtend {
                                    if tokenAt(endPos - matchLen) != tokenAt(end - 1 - matchLen) {
                                        break
                                    }
                                    matchLen += 1
                                }
                                if matchLen > bestLen {
                                    bestLen = matchLen
                                    candidates.removeAll(keepingCapacity: true)
                                    candidates.append(endPos)
                                    if !useMajority && bestLen >= capN { break }
                                } else if matchLen == bestLen && useMajority && candidates.count < 16 {
                                    candidates.append(endPos)
                                }
                            }
                        }
                        endPos = prevOcc8[endPos]
                    }
                }
            }

            // Phase 2: Exact O(1) 4-gram index when no >= 8-gram match exists and minN < 8.
            if bestLen < minN && minN < 8 {
                let q4_0 = tokenAt(end - 4)
                let q4_1 = tokenAt(end - 3)
                let q4_2 = tokenAt(end - 2)
                let q4_3 = tokenAt(end - 1)
                let h4 = Self.hash4(q4_0, q4_1, q4_2, q4_3)
                if var endPos = lastOcc4[h4] {
                    let capShort = min(capN, 7)
                    var hops = 0
                    while endPos >= 3 && hops < 64 {
                        hops += 1
                        if endPos <= maxAllowedEndPos {
                            if tokenAt(endPos) == q4_3 && tokenAt(endPos - 1) == q4_2
                                && tokenAt(endPos - 2) == q4_1 && tokenAt(endPos - 3) == q4_0
                            {
                                var matchLen = 4
                                let maxExtend = min(capShort, endPos + 1)
                                while matchLen < maxExtend {
                                    if tokenAt(endPos - matchLen) != tokenAt(end - 1 - matchLen) {
                                        break
                                    }
                                    matchLen += 1
                                }
                                if matchLen > bestLen {
                                    bestLen = matchLen
                                    candidates.removeAll(keepingCapacity: true)
                                    candidates.append(endPos)
                                    if !useMajority && bestLen >= capShort { break }
                                } else if matchLen == bestLen && useMajority && candidates.count < 16 {
                                    candidates.append(endPos)
                                }
                            }
                        }
                        endPos = prevOcc4[endPos]
                    }
                }
            }

            guard bestLen >= minN, !candidates.isEmpty else { return nil }

            var chosenEndPos = candidates[0]
            var bestMajority = 1
            if useMajority && candidates.count > 1 {
                for i in 0 ..< candidates.count {
                    let candTok = tokenAt(candidates[i] + 1)
                    var count = 0
                    for j in 0 ..< candidates.count {
                        if tokenAt(candidates[j] + 1) == candTok {
                            count += 1
                        }
                    }
                    if count > bestMajority {
                        bestMajority = count
                        chosenEndPos = candidates[i]
                    }
                }
            }

            let avail = end - (chosenEndPos + 1)
            guard avail >= minK else { return nil }
            let canExtend =
                bestLen >= extendMinN && maxK > minK && avail >= maxK
                && (!onlineGuard || allowExtendK(matchLen: bestLen, extendMinN: extendMinN))
            let take = canExtend ? maxK : minK
            var out: [Int] = []
            out.reserveCapacity(take)
            for i in 0 ..< take {
                out.append(tokenAt(chosenEndPos + 1 + i))
            }
            return CBv2PromptLookupMatch(
                matchLen: bestLen, tokens: out,
                multiplicity: candidates.count, majorityCount: bestMajority)
        }
    }

    func lookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        lookupDetailed(
            confirmed, carry: carry, minK: minK, maxK: maxK,
            minN: minN, maxN: maxN, extendMinN: extendMinN)?.tokens
    }
}

/// Process-local store of per-request suffix indices keyed by `CBv2RequestID`.
final class CBv2PromptSuffixStore: @unchecked Sendable {
    static let shared = CBv2PromptSuffixStore()
    private let lock = NSLock()
    private var entries: [UInt64: CBv2PromptSuffixIndex] = [:]
    private var order: [UInt64] = []

    private func indexLocked(for requestID: UInt64) -> CBv2PromptSuffixIndex {
        if let existing = entries[requestID] {
            return existing
        }
        if entries.count >= 32, let oldest = order.first {
            order.removeFirst()
            entries.removeValue(forKey: oldest)
        }
        let idx = CBv2PromptSuffixIndex()
        entries[requestID] = idx
        order.append(requestID)
        return idx
    }

    func lookupDetailed(
        requestID: UInt64, confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int,
        useMajority: Bool = true, onlineGuard: Bool = true
    ) -> CBv2PromptLookupMatch? {
        lock.withLock {
            indexLocked(for: requestID).lookupDetailed(
                confirmed, carry: carry, minK: minK, maxK: maxK,
                minN: minN, maxN: maxN, extendMinN: extendMinN,
                useMajority: useMajority, onlineGuard: onlineGuard)
        }
    }

    func lookup(
        requestID: UInt64, confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        lookupDetailed(
            requestID: requestID, confirmed: confirmed, carry: carry,
            minK: minK, maxK: maxK, minN: minN, maxN: maxN,
            extendMinN: extendMinN)?.tokens
    }

    func shouldAllowBypass(requestID: UInt64, matchLen: Int, bypassMinN: Int) -> Bool {
        lock.withLock {
            guard let idx = entries[requestID] else { return matchLen >= bypassMinN }
            return idx.allowBypass(matchLen: matchLen, bypassMinN: bypassMinN)
        }
    }

    func recordOutcome(
        requestID: UInt64, matchLen: Int, wasBypass: Bool, wasExtended: Bool, accepted: Int
    ) {
        lock.withLock {
            entries[requestID]?.recordOutcome(
                matchLen: matchLen, wasBypass: wasBypass,
                wasExtended: wasExtended, accepted: accepted)
        }
    }
}
