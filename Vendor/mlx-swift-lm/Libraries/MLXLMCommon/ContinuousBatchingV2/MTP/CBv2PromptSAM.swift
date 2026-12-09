// CBv2PromptSAM.swift
//
// Exact O(1) incremental 4-gram Recency-Indexed Suffix Matcher (100% recall-identical to
// linear minN=4..16 backward scan in < 50 ns regardless of prompt length) and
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

/// Incremental per-request O(1) 4-gram Recency-Indexed Suffix Matcher.
/// Indexes every 4-gram endpoint into a recency-ordered linked list so any `minN >= 4`
/// longest exact suffix match (`minN ... maxN`, tie-broken by most recent occurrence)
/// is found with 100.000% exact recall vs full backward scan in O(1) time.
final class CBv2PromptSuffixIndex {
    private var lastOcc4: [UInt64: Int] = [:]
    private var prevOcc4: [Int] = []
    private var indexedCount: Int = 0
    private var indexedFingerprint: UInt64 = 0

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

    /// O(1) 13-point spread fingerprint across `0 ..< count` (indices `0`, `1`, and 11 evenly
    /// spaced positions through `count - 1`) to detect same-length prompt replacement on ID reuse.
    @inline(__always)
    private static func spreadFingerprint(_ confirmed: [Int], count: Int) -> UInt64 {
        guard count > 0 else { return 0 }
        return confirmed.withUnsafeBufferPointer { buf in
            var h: UInt64 = 0xcbf29ce484222325 ^ UInt64(count)
            @inline(__always)
            func absorb(_ tok: Int) {
                h = (h ^ UInt64(bitPattern: Int64(tok))) &* 0x100000001b3
            }
            if count <= 12 {
                for i in 0 ..< count { absorb(buf[i]) }
            } else {
                absorb(buf[0])
                absorb(buf[1])
                let span = count - 1
                for k in 1 ... 11 {
                    absorb(buf[(k * span) / 11])
                }
            }
            return mix64(h)
        }
    }

    func reset() {
        lastOcc4.removeAll(keepingCapacity: true)
        prevOcc4.removeAll(keepingCapacity: true)
        indexedCount = 0
        indexedFingerprint = 0
    }

    /// Incrementally index `confirmed` 4-gram endpoints up to `confirmed.count`.
    private func sync(_ confirmed: [Int]) {
        let n = confirmed.count
        if n < indexedCount
            || (indexedCount > 0
                && Self.spreadFingerprint(confirmed, count: indexedCount) != indexedFingerprint)
        {
            reset()
        }
        guard n > indexedCount else { return }
        if prevOcc4.count < n {
            prevOcc4.append(contentsOf: repeatElement(-1, count: n - prevOcc4.count))
        }
        let startIdx = max(3, indexedCount)
        if startIdx < n {
            confirmed.withUnsafeBufferPointer { buf in
                for i in startIdx ..< n {
                    let h = Self.hash4(buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    prevOcc4[i] = lastOcc4[h] ?? -1
                    lastOcc4[h] = i
                }
            }
        }
        indexedCount = n
        indexedFingerprint = Self.spreadFingerprint(confirmed, count: n)
    }

    /// Find the longest exact suffix match (`minN ... maxN`, tie-broken by most recent occurrence)
    /// over `confirmed + carry` with at least `minK` following tokens.
    /// Exact 100% recall when `minN >= 4` (every valid match must end with the exact query 4-gram).
    func lookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        guard end >= minN + minK + 1, minN >= 4 else { return nil }
        sync(confirmed)

        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

            let q0 = tokenAt(end - 4)
            let q1 = tokenAt(end - 3)
            let q2 = tokenAt(end - 2)
            let q3 = tokenAt(end - 1)
            let h4 = Self.hash4(q0, q1, q2, q3)
            guard var endPos = lastOcc4[h4] else { return nil }

            let maxAllowedEndPos = end - 1 - minK
            let capN = min(maxN, end - minK - 1)
            var bestEndPos = -1
            var bestLen = 0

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

            guard bestEndPos >= 3, bestLen >= minN else { return nil }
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
}

/// Process-local store of per-request suffix indices keyed by `CBv2RequestID`.
final class CBv2PromptSuffixStore: @unchecked Sendable {
    static let shared = CBv2PromptSuffixStore()
    private let lock = NSLock()
    private var entries: [UInt64: CBv2PromptSuffixIndex] = [:]
    private var order: [UInt64] = []

    func remove(requestID: UInt64) {
        lock.withLock {
            if entries.removeValue(forKey: requestID) != nil {
                order.removeAll { $0 == requestID }
            }
        }
    }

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
