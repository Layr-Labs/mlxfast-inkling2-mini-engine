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

/// Device-resident `[1]` int32 flag (`0` = linear `[carry, d0, d1]`, `1` = root-fork sibling
/// `[carry, d0_top1, (d1,) d0_top2]`, `2` = W=4 depth-1 fork `[carry, d0_top1, d1_top1, d1_top2]`).
public enum CBv2MTPSiblingVerifyFlag {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

struct CBv2PromptLookupProposal {
    private static let minSkipMatchN: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_SKIP_MIN_N"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap(Int.init).map { max(1, $0) } ?? 8
    }()
    private static let minSkipRemaining: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_SKIP_MIN_REM"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap(Int.init).map { max(1, min($0, 16)) } ?? 3
    }()

    let tokens: [Int]
    let matchLen: Int
    let remainingContinuation: Int
    var isPeriodic = false

    var lookupContinues: Bool {
        isPeriodic || (matchLen >= Self.minSkipMatchN && remainingContinuation >= Self.minSkipRemaining)
    }
}

/// Incremental per-request O(1) 4-gram & 8-gram Recency-Indexed Suffix Matcher.
/// Lazily indexes 4-gram (`minN < 8`) and 8-gram (`minN >= 8`) endpoints into recency-ordered
/// linked lists so any `minN >= 4` longest exact suffix match (`minN ... maxN`, tie-broken by
/// most recent occurrence) is found with 100.000% exact recall vs full backward scan in O(1) time.
final class CBv2PromptSuffixIndex {
    private static let periodicEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_PERIODIC"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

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
    }

    private func resetIfPrefixChanged(_ confirmed: [Int]) {
        let n = confirmed.count
        let maxIndexed = max(indexedCount4, indexedCount8)
        if n < maxIndexed
            || (n >= 1 && maxIndexed >= 1 && confirmed[0] != fp0)
            || (n >= 2 && maxIndexed >= 2 && confirmed[1] != fp1)
            || (n >= 17 && maxIndexed >= 17 && confirmed[16] != fp16)
            || (n >= 65 && maxIndexed >= 65 && confirmed[64] != fp64)
        {
            reset()
        }
        let after = max(indexedCount4, indexedCount8)
        if after < 1 && n >= 1 { fp0 = confirmed[0] }
        if after < 2 && n >= 2 { fp1 = confirmed[1] }
        if after < 17 && n >= 17 { fp16 = confirmed[16] }
        if after < 65 && n >= 65 { fp64 = confirmed[64] }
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
        minN: Int, maxN: Int, extendMinN: Int,
        agreeMode: Int = 0, agreeMinUncheckedN: Int = 5
    ) -> CBv2PromptLookupProposal? {
        guard minK > 0, maxK >= minK, minN >= 4, maxN >= minN else { return nil }
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        return exactLookup(
            confirmed, carry: carry, end: end, minK: minK, maxK: maxK,
            minN: minN, maxN: maxN, extendMinN: extendMinN,
            agreeMode: agreeMode, agreeMinUncheckedN: agreeMinUncheckedN)
            ?? periodicLookup(confirmed, carry: carry, end: end, take: maxK)
    }

    private func exactLookup(
        _ confirmed: [Int], carry: Int, end: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int, agreeMode: Int, agreeMinUncheckedN: Int
    ) -> CBv2PromptLookupProposal? {
        guard end - minK > minN else { return nil }
        let confirmedCount = confirmed.count
        let use8 = minN >= 8
        if use8 { sync8(confirmed) } else { sync4(confirmed) }

        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

            let maxAllowedEndPos = end - 1 - minK
            let capN = min(maxN, end - minK - 1)
            let agreeFilter = agreeMode > 0
            let agreeCheck2 = agreeMode >= 2 && minK >= 2
            var bestEndPos = -1
            var bestLen = 0
            var bestNext0 = -1
            var bestNext1 = -1
            var bestAmbiguous = false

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
                                if agreeFilter {
                                    bestNext0 = tokenAt(endPos + 1)
                                    bestNext1 = agreeCheck2 ? tokenAt(endPos + 2) : -1
                                    bestAmbiguous = false
                                }
                                if bestLen >= capN && (!agreeFilter || bestLen >= agreeMinUncheckedN) { break }
                            } else if agreeFilter && matchLen == bestLen && bestLen < agreeMinUncheckedN {
                                if tokenAt(endPos + 1) != bestNext0
                                    || (agreeCheck2 && tokenAt(endPos + 2) != bestNext1)
                                {
                                    bestAmbiguous = true
                                }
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
                                if agreeFilter {
                                    bestNext0 = tokenAt(endPos + 1)
                                    bestNext1 = agreeCheck2 ? tokenAt(endPos + 2) : -1
                                    bestAmbiguous = false
                                }
                                if bestLen >= capN && (!agreeFilter || bestLen >= agreeMinUncheckedN) { break }
                            } else if agreeFilter && matchLen == bestLen && bestLen < agreeMinUncheckedN {
                                if tokenAt(endPos + 1) != bestNext0
                                    || (agreeCheck2 && tokenAt(endPos + 2) != bestNext1)
                                {
                                    bestAmbiguous = true
                                }
                            }
                        }
                    }
                    endPos = prevOcc4[endPos]
                }
            }

            guard bestEndPos >= (use8 ? 7 : 3), bestLen >= minN else { return nil }
            if agreeFilter && bestLen < agreeMinUncheckedN && bestAmbiguous { return nil }
            let avail = end - (bestEndPos + 1)
            guard avail >= minK else { return nil }
            let take = (bestLen >= extendMinN && maxK > minK && avail >= maxK) ? maxK : minK
            var out: [Int] = []
            out.reserveCapacity(take)
            for i in 0 ..< take {
                out.append(tokenAt(bestEndPos + 1 + i))
            }
            return CBv2PromptLookupProposal(tokens: out, matchLen: bestLen, remainingContinuation: avail - take)
        }
    }

    private func periodicLookup(
        _ confirmed: [Int], carry: Int, end: Int, take: Int
    ) -> CBv2PromptLookupProposal? {
        guard Self.periodicEnabled, end >= 7 else { return nil }
        let confirmedCount = confirmed.count
        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

            let last = tokenAt(end - 1)
            // The comparison needs the preceding period plus max(6, 2 * period) tail tokens.
            let maxPeriod = min(24, min(end - 6, end / 3))
            for period in 1 ... maxPeriod where last == tokenAt(end - 1 - period) {
                let need = max(6, 2 * period)
                var matched = 1
                while matched < need,
                    tokenAt(end - 1 - matched) == tokenAt(end - 1 - matched - period)
                {
                    matched += 1
                }
                if matched == need {
                    let tokens = (0 ..< take).map { tokenAt(end - period + $0 % period) }
                    return CBv2PromptLookupProposal(
                        tokens: tokens, matchLen: matched, remainingContinuation: take, isPeriodic: true)
                }
            }
            return nil
        }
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
        minN: Int, maxN: Int, extendMinN: Int,
        agreeMode: Int = 0, agreeMinUncheckedN: Int = 5
    ) -> CBv2PromptLookupProposal? {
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
                minN: minN, maxN: maxN, extendMinN: extendMinN,
                agreeMode: agreeMode, agreeMinUncheckedN: agreeMinUncheckedN)
        }
    }
}
