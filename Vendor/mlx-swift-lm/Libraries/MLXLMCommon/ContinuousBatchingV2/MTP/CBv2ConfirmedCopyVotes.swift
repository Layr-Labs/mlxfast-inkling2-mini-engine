/// Independent, non-overlapping observations of short suffix continuations in
/// this request's confirmed history. The target verifier checks all proposals.
final class CBv2ConfirmedCopyVotes {
    private typealias Key = SIMD4<Int>
    private struct Evidence {
        var votes = 0
        var first = 0
        var last = 0
    }
    private var positions: [Key: [Int]] = [:]
    private var indexed = 0
    private var lastQuery = -1
    private var lastProposal: [Int]?

    private func key(_ tokens: [Int], end: Int, length: Int) -> Key {
        Key(length, length == 3 ? tokens[end-3] : 0, tokens[end-2], tokens[end-1])
    }

    private func agreement(
        _ tokens: [Int], suffixLength: Int, depth: Int
    ) -> [Int]? {
        let end = tokens.count
        guard end >= suffixLength, let sites = positions[key(tokens, end: end, length: suffixLength)]
        else { return nil }
        // Leave the entire suffix used for this query beyond the end of each vote.
        let latest = end - suffixLength - depth
        var counts: [[Int]: Evidence] = [:]
        var total = 0
        for start in sites {
            if start > latest { break }
            let continuation = Array(tokens[start ..< start+depth])
            var evidence = counts[continuation] ?? Evidence(first: start)
            evidence.votes += 1
            evidence.last = start
            counts[continuation] = evidence
            total += 1
        }
        guard total >= 2 else { return nil }
        for (proposal, evidence) in counts
        where evidence.votes * 3 >= 2 * total && evidence.last - evidence.first >= suffixLength + depth {
            // The two-thirds threshold implies at most one winning continuation.
            return proposal
        }
        return nil
    }

    func proposal(_ tokens: [Int]) -> [Int]? {
        let end = tokens.count
        if end == lastQuery { return lastProposal }
        // CBv2ScheduledRequest owns this object; confirmed history is append-only.
        while indexed < end {
            indexed += 1
            for n in 2...3 where indexed >= n {
                positions[key(tokens, end: indexed, length: n), default: []].append(indexed)
            }
        }
        lastProposal = agreement(tokens, suffixLength: 3, depth: 7)
            ?? agreement(tokens, suffixLength: 2, depth: 7)
            ?? agreement(tokens, suffixLength: 3, depth: 2)
            ?? agreement(tokens, suffixLength: 2, depth: 2)
        lastQuery = end
        return lastProposal
    }
}
