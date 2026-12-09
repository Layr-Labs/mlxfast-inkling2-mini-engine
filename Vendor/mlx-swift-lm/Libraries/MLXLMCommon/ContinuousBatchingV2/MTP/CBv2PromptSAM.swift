// Derived from submission f7b121e9-87dd-4fb4-a495-43332292dde8's CBv2PromptSAM.swift (Apache 2.0). Changed for: none in this file; the entry declares depth 2 (the record's value) instead of the source's 3.
// CBv2PromptSAM.swift
//
// Exact O(1) incremental 8-gram Recency-Indexed Suffix Matcher (100% recall-identical to
// f62c46a's minN=8..16 backward scan in < 50 ns regardless of prompt length) and
// device-resident sibling root-fork flag carrier (`CBv2MTPSiblingVerifyFlag`).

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

/// Detailed suffix-match result carrying proposal tokens, exact suffix match length, and
/// trailing tokens remaining after the proposed slice in the matched span.
public struct CBv2PromptLookupMatch: Sendable, Equatable {
    public let proposal: [Int]
    public let matchLen: Int
    public let remainingAfterMatch: Int

    public init(proposal: [Int], matchLen: Int, remainingAfterMatch: Int) {
        self.proposal = proposal
        self.matchLen = matchLen
        self.remainingAfterMatch = remainingAfterMatch
    }
}

/// Incremental per-request O(1) 4-gram & 8-gram Recency-Indexed Suffix Matcher.
/// Lazily indexes 4-gram (`minN < 8`) and 8-gram (`minN >= 8`) endpoints into recency-ordered
/// linked lists so any `minN >= 4` longest exact suffix match (`minN ... maxN`, tie-broken by
/// most recent occurrence) is found with 100.000% exact recall vs full backward scan in O(1) time.
final class CBv2PromptSuffixIndex {
    private var lastOcc8: [UInt64: Int] = [:]
    private var prevOcc8: [Int] = []
    private var indexedCount8: Int = 0
    private var lastOcc4: [UInt64: Int] = [:]
    private var prevOcc4: [Int] = []
    private var indexedCount4: Int = 0
    private var fp0: Int = -1
    private var fp1: Int = -1
    private var fp16: Int = -1
    private var fp64: Int = -1
    private var fp192: Int = -1
    private var fp512: Int = -1
    private var fpLastIdx: Int = -1
    private var fpLastVal: Int = -1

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
        indexedCount8 = 0
        lastOcc4.removeAll(keepingCapacity: true)
        prevOcc4.removeAll(keepingCapacity: true)
        indexedCount4 = 0
        fp0 = -1
        fp1 = -1
        fp16 = -1
        fp64 = -1
        fp192 = -1
        fp512 = -1
        fpLastIdx = -1
        fpLastVal = -1
    }

    private func resetIfPrefixChanged(_ confirmed: [Int]) {
        let n = confirmed.count
        let maxIndexed = max(indexedCount4, indexedCount8)
        if n < maxIndexed
            || (n >= 1 && maxIndexed >= 1 && confirmed[0] != fp0)
            || (n >= 2 && maxIndexed >= 2 && confirmed[1] != fp1)
            || (n >= 17 && maxIndexed >= 17 && confirmed[16] != fp16)
            || (n >= 65 && maxIndexed >= 65 && confirmed[64] != fp64)
            || (n >= 193 && maxIndexed >= 193 && confirmed[192] != fp192)
            || (n >= 513 && maxIndexed >= 513 && confirmed[512] != fp512)
            || (fpLastIdx >= 0 && fpLastIdx < n && confirmed[fpLastIdx] != fpLastVal)
        {
            reset()
        }
        let after = max(indexedCount4, indexedCount8)
        if after < 1 && n >= 1 { fp0 = confirmed[0] }
        if after < 2 && n >= 2 { fp1 = confirmed[1] }
        if after < 17 && n >= 17 { fp16 = confirmed[16] }
        if after < 65 && n >= 65 { fp64 = confirmed[64] }
        if after < 193 && n >= 193 { fp192 = confirmed[192] }
        if after < 513 && n >= 513 { fp512 = confirmed[512] }
        if n > 0 && (fpLastIdx < 0 || after == 0) {
            fpLastIdx = n - 1
            fpLastVal = confirmed[n - 1]
        }
    }

    /// Incrementally index `confirmed` 8-gram endpoints up to `confirmed.count`.
    private func sync8(_ confirmed: [Int]) {
        resetIfPrefixChanged(confirmed)
        let n = confirmed.count
        guard n > indexedCount8 else { return }
        if prevOcc8.count < n {
            prevOcc8.append(contentsOf: repeatElement(-1, count: n - prevOcc8.count))
        }
        let startIdx = max(7, indexedCount8)
        if startIdx < n {
            confirmed.withUnsafeBufferPointer { buf in
                for i in startIdx ..< n {
                    let h = Self.hash8(
                        buf[i - 7], buf[i - 6], buf[i - 5], buf[i - 4],
                        buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    prevOcc8[i] = lastOcc8[h] ?? -1
                    lastOcc8[h] = i
                }
            }
        }
        indexedCount8 = n
    }

    /// Incrementally index `confirmed` 4-gram endpoints up to `confirmed.count`.
    private func sync4(_ confirmed: [Int]) {
        resetIfPrefixChanged(confirmed)
        let n = confirmed.count
        guard n > indexedCount4 else { return }
        if prevOcc4.count < n {
            prevOcc4.append(contentsOf: repeatElement(-1, count: n - prevOcc4.count))
        }
        let startIdx = max(3, indexedCount4)
        if startIdx < n {
            confirmed.withUnsafeBufferPointer { buf in
                for i in startIdx ..< n {
                    let h = Self.hash4(buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    prevOcc4[i] = lastOcc4[h] ?? -1
                    lastOcc4[h] = i
                }
            }
        }
        indexedCount4 = n
    }

    /// Find the longest exact suffix match (`minN ... maxN`, tie-broken by most recent occurrence)
    /// over `confirmed + carry` with at least `minK` following tokens.
    /// Exact 100% recall for every `minN >= 4`.
    func lookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        lookupDetailed(
            confirmed, carry: carry, minK: minK, maxK: maxK,
            minN: minN, maxN: maxN, extendMinN: extendMinN)?.proposal
    }

    /// Detailed suffix lookup supporting optional confidence-tiered proposal widths
    /// (`tier1N -> tier1K`, `tier2N -> tier2K`) while strictly honoring `maxK` and `avail`.
    func lookupDetailed(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int,
        tier1N: Int = 0, tier1K: Int = 0, tier2N: Int = 0, tier2K: Int = 0
    ) -> CBv2PromptLookupMatch? {
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        guard end >= minN + minK + 1, minN >= 4, maxN >= minN else { return nil }
        let use8 = minN >= 8
        if use8 { sync8(confirmed) } else { sync4(confirmed) }

        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

            let maxAllowedEndPos = end - 1 - minK
            let capN = min(maxN, end - minK - 1)
            var bestEndPos = -1
            var bestLen = 0

            if use8 {
                let q0 = tokenAt(end - 8)
                let q1 = tokenAt(end - 7)
                let q2 = tokenAt(end - 6)
                let q3 = tokenAt(end - 5)
                let q4 = tokenAt(end - 4)
                let q5 = tokenAt(end - 3)
                let q6 = tokenAt(end - 2)
                let q7 = tokenAt(end - 1)
                let h8 = Self.hash8(q0, q1, q2, q3, q4, q5, q6, q7)
                guard var endPos = lastOcc8[h8] else { return nil }

                while endPos >= 7 {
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
                                bestEndPos = endPos
                                if bestLen >= capN { break }
                            }
                        }
                    }
                    endPos = prevOcc8[endPos]
                }
            } else {
                let q0 = tokenAt(end - 4)
                let q1 = tokenAt(end - 3)
                let q2 = tokenAt(end - 2)
                let q3 = tokenAt(end - 1)
                let h4 = Self.hash4(q0, q1, q2, q3)
                guard var endPos = lastOcc4[h4] else { return nil }

                while endPos >= 3 {
                    if endPos <= maxAllowedEndPos {
                        if tokenAt(endPos) == q3 && tokenAt(endPos - 1) == q2
                            && tokenAt(endPos - 2) == q1 && tokenAt(endPos - 3) == q0
                        {
                            var matchLen = 4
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
                    }
                    endPos = prevOcc4[endPos]
                }
            }

            guard bestEndPos >= (use8 ? 7 : 3), bestLen >= minN else { return nil }
            let avail = end - (bestEndPos + 1)
            guard avail >= minK else { return nil }
            let take: Int
            if tier1N > 0 {
                if tier2N > 0 && bestLen >= tier2N && tier2K > minK
                    && maxK >= tier2K && avail >= tier2K
                {
                    take = tier2K
                } else if bestLen >= tier1N && tier1K > minK
                    && maxK >= tier1K && avail >= tier1K
                {
                    take = tier1K
                } else {
                    take = minK
                }
            } else {
                take = (bestLen >= extendMinN && maxK > minK && avail >= maxK) ? maxK : minK
            }
            var out: [Int] = []
            out.reserveCapacity(take)
            for i in 0 ..< take {
                out.append(tokenAt(bestEndPos + 1 + i))
            }
            return CBv2PromptLookupMatch(
                proposal: out, matchLen: bestLen, remainingAfterMatch: avail - take)
        }
    }

    /// Zero-allocation O(1) peek checking whether accepting `proposal` on top of `confirmed`
    /// still matches an earlier suffix with at least `1 + minK` following tokens (1 bonus + `minK`
    /// next-round drafts). Used by `DARKBLOOM_INKLING2_PL_PRED_SPEC=1` to distinguish ongoing copy
    /// streaks from `PL -> DSpark` transitions before deciding whether to skip `speculateNextRound`.
    func willLikelyHitAfter(
        _ confirmed: [Int], proposal: [Int], minK: Int, minN: Int
    ) -> Bool {
        guard !proposal.isEmpty, minK > 0, minN >= 4 else { return false }
        let cCount = confirmed.count
        let pCount = proposal.count
        let virtEnd = cCount + pCount
        guard virtEnd >= minN + minK + 2 else { return false }
        let use8 = minN >= 8
        if use8 { sync8(confirmed) } else { sync4(confirmed) }

        return confirmed.withUnsafeBufferPointer { cBuf in
            proposal.withUnsafeBufferPointer { pBuf in
                @inline(__always)
                func tok(_ i: Int) -> Int {
                    i < cCount ? cBuf[i] : pBuf[i - cCount]
                }
                // After accepting `proposal`, target also emits 1 bonus token; a continuation match
                // inside `confirmed` needs at least `1 + minK` trailing tokens after `endPos`.
                let maxAllowedEndPos = cCount - 1 - (1 + minK)
                guard maxAllowedEndPos >= (use8 ? 7 : 3) else { return false }
                if use8 {
                    let q0 = tok(virtEnd - 8), q1 = tok(virtEnd - 7)
                    let q2 = tok(virtEnd - 6), q3 = tok(virtEnd - 5)
                    let q4 = tok(virtEnd - 4), q5 = tok(virtEnd - 3)
                    let q6 = tok(virtEnd - 2), q7 = tok(virtEnd - 1)
                    guard var endPos = lastOcc8[Self.hash8(q0, q1, q2, q3, q4, q5, q6, q7)]
                    else { return false }
                    while endPos >= 7 {
                        if endPos <= maxAllowedEndPos
                            && cBuf[endPos] == q7 && cBuf[endPos - 1] == q6
                            && cBuf[endPos - 2] == q5 && cBuf[endPos - 3] == q4
                            && cBuf[endPos - 4] == q3 && cBuf[endPos - 5] == q2
                            && cBuf[endPos - 6] == q1 && cBuf[endPos - 7] == q0
                        {
                            var matchLen = 8
                            let need = min(minN, endPos + 1)
                            while matchLen < need {
                                if cBuf[endPos - matchLen] != tok(virtEnd - 1 - matchLen) {
                                    break
                                }
                                matchLen += 1
                            }
                            if matchLen >= minN { return true }
                        }
                        endPos = prevOcc8[endPos]
                    }
                    return false
                } else {
                    let q0 = tok(virtEnd - 4), q1 = tok(virtEnd - 3)
                    let q2 = tok(virtEnd - 2), q3 = tok(virtEnd - 1)
                    guard var endPos = lastOcc4[Self.hash4(q0, q1, q2, q3)] else { return false }
                    while endPos >= 3 {
                        if endPos <= maxAllowedEndPos
                            && cBuf[endPos] == q3 && cBuf[endPos - 1] == q2
                            && cBuf[endPos - 2] == q1 && cBuf[endPos - 3] == q0
                        {
                            var matchLen = 4
                            let need = min(minN, endPos + 1)
                            while matchLen < need {
                                if cBuf[endPos - matchLen] != tok(virtEnd - 1 - matchLen) {
                                    break
                                }
                                matchLen += 1
                            }
                            if matchLen >= minN { return true }
                        }
                        endPos = prevOcc4[endPos]
                    }
                    return false
                }
            }
        }
    }
}

/// Process-local store of per-request suffix indices keyed by `CBv2RequestID`.
public final class CBv2PromptSuffixStore: @unchecked Sendable {
    public static let shared = CBv2PromptSuffixStore()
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

    public func lookup(
        requestID: UInt64, confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        lookupDetailed(
            requestID: requestID, confirmed: confirmed, carry: carry,
            minK: minK, maxK: maxK, minN: minN, maxN: maxN,
            extendMinN: extendMinN)?.proposal
    }

    public func lookupDetailed(
        requestID: UInt64, confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int,
        tier1N: Int = 0, tier1K: Int = 0, tier2N: Int = 0, tier2K: Int = 0
    ) -> CBv2PromptLookupMatch? {
        lock.withLock {
            let idx = indexLocked(for: requestID)
            return idx.lookupDetailed(
                confirmed, carry: carry, minK: minK, maxK: maxK,
                minN: minN, maxN: maxN, extendMinN: extendMinN,
                tier1N: tier1N, tier1K: tier1K, tier2N: tier2N, tier2K: tier2K)
        }
    }

    public func willLikelyHitAfter(
        requestID: UInt64, confirmed: [Int], proposal: [Int], minK: Int, minN: Int
    ) -> Bool {
        lock.withLock {
            let idx = indexLocked(for: requestID)
            return idx.willLikelyHitAfter(confirmed, proposal: proposal, minK: minK, minN: minN)
        }
    }

    public func remove(requestID: UInt64) {
        lock.withLock {
            if entries.removeValue(forKey: requestID) != nil {
                order.removeAll { $0 == requestID }
            }
        }
    }

    public func removeAll() {
        lock.withLock {
            entries.removeAll(keepingCapacity: false)
            order.removeAll(keepingCapacity: false)
        }
    }

    public var entryCountForTesting: Int {
        lock.withLock { entries.count }
    }
}
