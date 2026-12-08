// Incremental n-gram index for prompt-lookup drafting.
//
// `EngineLoopV2.mtpPromptLookup` rescans the whole token history newest-first on every
// round (twice on a miss: n=4 then n=3), on the host critical path before the verify
// submit. This index answers the identical query (same n cascade, same "largest start
// <= end-n-minK" rule, same full n-gram equality) from per-n hash chains that are extended
// only by the tokens appended since the previous round.
//
// Exactness: the result is only a *proposal*. Every returned window is re-verified token
// by token against the history, so the index can never fabricate a match, and the target
// still verifies every proposed token before anything is committed.

import Foundation

final class CBv2MTPPromptLookupIndex {
    static let tableBits = 15
    static let tableSize = 1 << tableBits

    let id: CBv2RequestID
    let minN: Int
    let maxN: Int
    /// Number of history tokens already folded into the chains.
    private(set) var indexedCount = 0
    /// Per n (index n - minN): newest window start for a hash bucket, or -1.
    private var heads: [[Int32]]
    /// Per n: previous window start in the same bucket, indexed by window start.
    private var prevs: [[Int32]]

    init(id: CBv2RequestID, minN: Int, maxN: Int) {
        self.id = id
        self.minN = minN
        self.maxN = maxN
        let span = maxN - minN + 1
        heads = Array(repeating: Array(repeating: -1, count: Self.tableSize), count: span)
        prevs = Array(repeating: [], count: span)
    }

    @inline(__always)
    private static func bucket(_ t: [Int], _ start: Int, _ n: Int) -> Int {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        var i = start
        let stop = start + n
        while i < stop {
            h = (h ^ UInt64(truncatingIfNeeded: t[i])) &* 0x0000_0100_0000_01b3
            i += 1
        }
        h ^= h >> 29
        return Int(truncatingIfNeeded: h) & (tableSize - 1)
    }

    /// Whether the already indexed prefix still matches `tokens` (append-only history).
    private func prefixConsistent(_ tokens: [Int]) -> Bool {
        if indexedCount == 0 { return true }
        guard tokens.count >= indexedCount else { return false }
        return tokens[indexedCount - 1] == lastIndexedToken && tokens[0] == firstIndexedToken
    }
    private var lastIndexedToken = 0
    private var firstIndexedToken = 0

    /// Extend the chains over `tokens[indexedCount...]`. Returns false if the history is not an
    /// extension of what was indexed (caller rebuilds).
    private func extend(to tokens: [Int]) -> Bool {
        guard prefixConsistent(tokens) else { return false }
        let count = tokens.count
        guard count > indexedCount else { return true }
        for n in minN ... maxN {
            let slot = n - minN
            var s = prevs[slot].count  // next window start to add
            while s + n <= count {
                let b = Self.bucket(tokens, s, n)
                prevs[slot].append(heads[slot][b])
                heads[slot][b] = Int32(truncatingIfNeeded: s)
                s += 1
            }
        }
        if indexedCount == 0 { firstIndexedToken = tokens[0] }
        indexedCount = count
        lastIndexedToken = tokens[count - 1]
        return true
    }

    /// Same contract as `EngineLoopV2.mtpPromptLookup(_:carry:minK:maxK:)` with `minK == maxK == k`
    /// and `confirmed.last == carry` (the caller falls back to the scan otherwise).
    /// Returns `.stale` when the index does not extend to `confirmed` (caller rebuilds).
    enum Outcome { case hit([Int]), miss, stale }

    func lookup(_ confirmed: [Int], k: Int) -> Outcome {
        guard extend(to: confirmed) else { return .stale }
        let end = confirmed.count
        let hiN = min(maxN, end - k - 1)
        guard hiN >= minN else { return .miss }
        var n = hiN
        while n >= minN {
            let slot = n - minN
            let qStart = end - n
            let limit = end - n - k
            var s = Int(heads[slot][Self.bucket(confirmed, qStart, n)])
            while s >= 0 {
                if s <= limit {
                    var ok = true
                    var j = 0
                    while j < n {
                        if confirmed[s + j] != confirmed[qStart + j] {
                            ok = false
                            break
                        }
                        j += 1
                    }
                    if ok {
                        return .hit(Array(confirmed[(s + n) ..< (s + n + k)]))
                    }
                }
                s = Int(prevs[slot][s])
            }
            n -= 1
        }
        return .miss
    }
}
