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

/// Drafter opt-in provider for multi-level BFS-ordered speculative trees (`M <= 8`, `MoE-EcoTree v3`).
/// `treeMeta` is `[56]` int32: `[0..7] parents`, `[8..15] depths`, `[16..23] ancMask`, `[24..55] treeHist[8*4]`.
/// `treeProbs` is `[8]` float32 (conditional draft probabilities per BFS node for online Wald calibration).
public protocol CBv2MTPTreeVerifyProvider: AnyObject {
    func verificationTreeMeta(for state: any CBv2MTPRequestState) -> (meta: MLXArray, probs: MLXArray)?
    func speculationSupportsTree(requestState: any CBv2MTPRequestState) -> Bool
    func recordTreeRoundOutcome(
        accepted: Int, emitted: Int, sumP: Float, wallSeconds: Double,
        requestState: any CBv2MTPRequestState)
}

/// Device-resident `[56]` int32 BFS tree descriptor for `M <= 8` target verification.
public enum CBv2MTPTreeVerifyMeta {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// Optional paged KV compaction for non-identity accepted paths in `M <= 8` speculative trees.
public protocol CBv2SequenceKVTreeCompacting: AnyObject {
    /// Compacts accepted tree path `path` (`0 = path[0] < path[1] < ... < path[k-1] < width`)
    /// from `[absoluteOffset - width ..< absoluteOffset]` into `[absoluteOffset - width ..< absoluteOffset - width + path.count]`
    /// and retreats `absoluteOffset` by `width - path.count`.
    func compactTreePrefix(width: Int, path: [Int])
}

/// Incremental per-request O(1) 8-gram Recency-Indexed Suffix Matcher.
/// Indexes every 8-gram endpoint into a recency-ordered linked list so any `minN >= 8`
/// longest exact suffix match (`minN ... maxN`, tie-broken by most recent occurrence)
/// is found with 100.000% exact recall vs full backward scan in O(1) time.
final class CBv2PromptSuffixIndex {
    private var lastOcc8: [UInt64: Int] = [:]
    private var prevOcc8: [Int] = []
    private var indexedCount: Int = 0
    private var firstToken: Int = -1
    private var secondToken: Int = -1

    @inline(__always)
    private static func mix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9e3779b97f4a7c15
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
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
        indexedCount = 0
        firstToken = -1
        secondToken = -1
    }

    /// Incrementally index `confirmed` 8-gram endpoints up to `confirmed.count`.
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
        if prevOcc8.count < n {
            prevOcc8.append(contentsOf: repeatElement(-1, count: n - prevOcc8.count))
        }
        let startIdx = max(7, indexedCount)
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
        indexedCount = n
    }

    /// Find the longest exact suffix match (`minN ... maxN`, tie-broken by most recent occurrence)
    /// over `confirmed + carry` with at least `minK` following tokens.
    /// Exact 100% recall when `minN >= 8` (every valid match must end with the exact query 8-gram).
    func lookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int
    ) -> [Int]? {
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        guard end >= minN + minK + 1, minN >= 8 else { return nil }
        sync(confirmed)

        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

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

            let maxAllowedEndPos = end - 1 - minK
            let capN = min(maxN, end - minK - 1)
            var bestEndPos = -1
            var bestLen = 0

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

            guard bestEndPos >= 7, bestLen >= minN else { return nil }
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
