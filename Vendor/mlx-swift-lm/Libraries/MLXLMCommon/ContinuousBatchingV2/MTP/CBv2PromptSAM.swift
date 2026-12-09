// CBv2PromptSAM.swift
//
// O(1) 100%-recall 8-gram suffix index for prompt-lookup drafting, plus the
// MLXLMCommon-side TaskLocal/protocol bridge for W=3 root-fork sibling verify.

import Foundation
import MLX

/// Optional, request-owned device flag (`[1]` int32, `0` = chain, `1` = root-fork `[root, T0, A0]`)
/// for a fixed-width `W = 3` (`k = 2`) exact verify graph.
public protocol CBv2MTPSiblingForkProvider {
    func siblingForkFlag(for state: any CBv2MTPRequestState) -> MLXArray?
    /// Constant zero `[1]` int32 flag when sibling fork is enabled so lookup-hit rounds
    /// stay on the same warmed Metal PSO as drafter rounds.
    var siblingForkZeroFlag: MLXArray? { get }
}

/// The target captures this lazy scalar while building one `W = 3` verification graph.
public enum CBv2MTPSiblingFork {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// Optional sibling-aware post-verify device-outcome speculation behind an in-flight `W = 3` verify.
public protocol CBv2MTPSiblingSpeculating: CBv2MTPPostVerifySpeculating {
    func speculateNextRoundSibling(
        targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray,
        sibFlag: MLXArray, depth k: Int, draftDepth: Int,
        requestState: any CBv2MTPRequestState
    ) -> [MLXArray]
}

/// Incremental O(1) 100%-recall 8-gram hash-chain suffix index.
///
/// For any cascade `minN...maxN` with `minN >= 8`, every match of length `n >= 8`
/// shares the trailing 8-gram `S[end - 8 ..< end]`. Storing every prior 8-gram start
/// position in strictly newest-first linked lists with zero probe cap reproduces the
/// exact longest-first, recency-first result of `EngineLoopV2.mtpPromptLookup` in
/// O(1) amortized time (< 50 ns per decode round).
final class CBv2PromptSAM: @unchecked Sendable {
    static let shared = CBv2PromptSAM()

    private static let gram = 8
    private static let maxCachedRequests = 16

    private final class Entry {
        var head: [Int32]
        var next: [Int32]
        var mask: Int
        var indexedTokens: Int = 0
        var firstTok: Int = 0
        var midTok: Int = 0
        var lastTok: Int = 0
        var lastUsed: UInt64 = 0

        init(initialBuckets: Int = 2048) {
            self.head = [Int32](repeating: -1, count: initialBuckets)
            self.next = []
            self.mask = initialBuckets - 1
        }

        func reset(buckets: Int = 2048) {
            if head.count == buckets {
                head.withUnsafeMutableBufferPointer { ptr in
                    ptr.initialize(repeating: -1)
                }
            } else {
                head = [Int32](repeating: -1, count: buckets)
                mask = buckets - 1
            }
            next.removeAll(keepingCapacity: true)
            indexedTokens = 0
        }

        @inline(__always)
        private func growAndRehash(buf: UnsafeBufferPointer<Int>, count: Int) {
            var newBuckets = head.count
            while newBuckets < count * 2 { newBuckets <<= 1 }
            head = [Int32](repeating: -1, count: newBuckets)
            mask = newBuckets - 1
            let limit = count - CBv2PromptSAM.gram
            if next.count < limit + 1 {
                next.reserveCapacity(max(limit + 1, next.count * 2))
            }
            next.removeAll(keepingCapacity: true)
            for p in 0 ... limit {
                let b = CBv2PromptSAM.hash8(
                    buf[p], buf[p + 1], buf[p + 2], buf[p + 3],
                    buf[p + 4], buf[p + 5], buf[p + 6], buf[p + 7]
                ) & mask
                next.append(head[b])
                head[b] = Int32(p)
            }
            indexedTokens = count
            firstTok = buf[0]
            midTok = buf[count >> 1]
            lastTok = buf[count - 1]
        }

        func sync(buf: UnsafeBufferPointer<Int>, count: Int) {
            guard count >= CBv2PromptSAM.gram else {
                if indexedTokens != 0 { reset() }
                return
            }
            let valid =
                indexedTokens >= CBv2PromptSAM.gram
                && count >= indexedTokens
                && buf[0] == firstTok
                && buf[indexedTokens >> 1] == midTok
                && buf[indexedTokens - 1] == lastTok
            if !valid {
                if count * 2 > head.count {
                    growAndRehash(buf: buf, count: count)
                    return
                }
                reset(buckets: head.count)
            }
            if count == indexedTokens { return }
            if count * 2 > head.count {
                growAndRehash(buf: buf, count: count)
                return
            }
            let firstNew = indexedTokens >= CBv2PromptSAM.gram ? (indexedTokens - CBv2PromptSAM.gram + 1) : 0
            let lastNew = count - CBv2PromptSAM.gram
            if next.capacity < lastNew + 1 {
                next.reserveCapacity(max(lastNew + 1, next.capacity * 2))
            }
            for p in firstNew ... lastNew {
                let b = CBv2PromptSAM.hash8(
                    buf[p], buf[p + 1], buf[p + 2], buf[p + 3],
                    buf[p + 4], buf[p + 5], buf[p + 6], buf[p + 7]
                ) & mask
                next.append(head[b])
                head[b] = Int32(p)
            }
            indexedTokens = count
            firstTok = buf[0]
            midTok = buf[count >> 1]
            lastTok = buf[count - 1]
        }
    }

    private let lock = NSLock()
    private var entries: [CBv2RequestID: Entry] = [:]
    private var clock: UInt64 = 0

    @inline(__always)
    static func hash8(
        _ t0: Int, _ t1: Int, _ t2: Int, _ t3: Int,
        _ t4: Int, _ t5: Int, _ t6: Int, _ t7: Int
    ) -> Int {
        var h: UInt64 = 0x9E37_79B9_7F4A_7C15
        h = (h ^ UInt64(bitPattern: Int64(t0))) &* 0xBF58_476D_1CE4_E5B9
        h = (h ^ UInt64(bitPattern: Int64(t1))) &* 0x94D0_49BB_1331_11EB
        h = (h ^ UInt64(bitPattern: Int64(t2))) &* 0xBF58_476D_1CE4_E5B9
        h = (h ^ UInt64(bitPattern: Int64(t3))) &* 0x94D0_49BB_1331_11EB
        h = (h ^ UInt64(bitPattern: Int64(t4))) &* 0xBF58_476D_1CE4_E5B9
        h = (h ^ UInt64(bitPattern: Int64(t5))) &* 0x94D0_49BB_1331_11EB
        h = (h ^ UInt64(bitPattern: Int64(t6))) &* 0xBF58_476D_1CE4_E5B9
        h = (h ^ UInt64(bitPattern: Int64(t7))) &* 0x94D0_49BB_1331_11EB
        h ^= h >> 31
        return Int(truncatingIfNeeded: h)
    }

    /// Returns the exact longest-first, recency-first match for `minN >= 8`.
    func lookup(
        requestID: CBv2RequestID, confirmed: [Int], carry: Int,
        minK: Int, maxK: Int, minN: Int, maxN: Int
    ) -> [Int]? {
        guard minN >= Self.gram, maxN >= minN, minK > 0, maxK >= minK else { return nil }
        let confirmedCount = confirmed.count
        let needsCarry = confirmedCount == 0 || confirmed[confirmedCount - 1] != carry
        let end = confirmedCount + (needsCarry ? 1 : 0)
        let hiN = min(maxN, end - minK - 1)
        guard hiN >= minN, confirmedCount >= Self.gram else { return nil }
        let maxP = end - Self.gram - minK
        guard maxP >= 0 else { return nil }

        return lock.withLock {
            clock &+= 1
            let entry: Entry
            if let existing = entries[requestID] {
                entry = existing
            } else {
                if entries.count >= Self.maxCachedRequests,
                    let victim = entries.min(by: { $0.value.lastUsed < $1.value.lastUsed })?.key
                {
                    entries.removeValue(forKey: victim)
                }
                entry = Entry()
                entries[requestID] = entry
            }
            entry.lastUsed = clock

            return confirmed.withUnsafeBufferPointer { buf in
                entry.sync(buf: buf, count: confirmedCount)

                @inline(__always)
                func tokenAt(_ i: Int) -> Int {
                    i < confirmedCount ? buf[i] : carry
                }

                let qBase = end - Self.gram
                let q0 = tokenAt(qBase)
                let q1 = tokenAt(qBase + 1)
                let q2 = tokenAt(qBase + 2)
                let q3 = tokenAt(qBase + 3)
                let q4 = tokenAt(qBase + 4)
                let q5 = tokenAt(qBase + 5)
                let q6 = tokenAt(qBase + 6)
                let q7 = tokenAt(qBase + 7)
                let bucket = Self.hash8(q0, q1, q2, q3, q4, q5, q6, q7) & entry.mask

                var bestLen = minN - 1
                var bestEnd = -1
                var cur = entry.head[bucket]
                entry.next.withUnsafeBufferPointer { nextBuf in
                    while cur >= 0 {
                        let p = Int(cur)
                        cur = nextBuf[p]
                        if p > maxP { continue }
                        // Verify exact 8-gram match (all 8 tokens lie inside `confirmed`).
                        if buf[p + 7] != q7 || buf[p] != q0
                            || buf[p + 6] != q6 || buf[p + 1] != q1
                            || buf[p + 5] != q5 || buf[p + 2] != q2
                            || buf[p + 4] != q4 || buf[p + 3] != q3
                        {
                            continue
                        }
                        let maxExt = min(hiN - Self.gram, p)
                        var ext = 0
                        while ext < maxExt && buf[p - 1 - ext] == tokenAt(qBase - 1 - ext) {
                            ext += 1
                        }
                        let len = Self.gram + ext
                        if len > bestLen {
                            bestLen = len
                            bestEnd = p + Self.gram
                            if bestLen == hiN { break }
                        }
                    }
                }
                guard bestEnd >= 0 else { return nil }
                let avail = end - bestEnd
                let take = (bestLen >= 3 && maxK > minK && avail >= maxK) ? maxK : minK
                var out: [Int] = []
                out.reserveCapacity(take)
                for i in 0 ..< take {
                    out.append(tokenAt(bestEnd + i))
                }
                return out
            }
        }
    }

    func remove(requestID: CBv2RequestID) {
        lock.withLock {
            entries.removeValue(forKey: requestID)
        }
    }
}

// MARK: - Frontier (pre-W20) compatibility surface

/// Frontier drafter opt-in provider for adaptive W=3 root-fork sibling verification.
public protocol CBv2MTPSiblingFlagProvider {
    func verificationSiblingFlag(for state: any CBv2MTPRequestState) -> MLXArray?
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool
}

public extension CBv2MTPSiblingFlagProvider {
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool { false }
}

/// Frontier name for the device-resident `[1]` int32 sibling flag carrier.
public typealias CBv2MTPSiblingVerifyFlag = CBv2MTPSiblingFork
