import Foundation

/// Per-request history of exact suffix continuations. The scheduler appends only
/// confirmed tokens to the supplied array. KV rollback changes its computed
/// cursor, not its confirmed values. No proposed IDs enter the observations.
final class CBv2CopyCalibration {
    private typealias Suffix = SIMD4<Int>
    private enum Group: Hashable {
        case all
        case length(Int), age(Int), run(Int), agreement(Int)
        case local(Int, Int, Int), distance(Int), following(Int, Int), suffix(Suffix)
    }
    private struct Counts {
        var trials = SIMD8<Int>(repeating: 0)
        var hits = SIMD8<Int>(repeating: 0)
    }
    private struct Observation {
        let at: Int
        let source: Int
        let length: Int
        let groups: [Group]
    }

    private var positions: [Suffix: [Int]] = [:]
    private var statistics: [Group: Counts] = [:]
    private var pending = [[Observation]](repeating: [], count: 8)
    private var observed = 0
    private var lastOrigin = -1
    private var matchRun = 0
    private var currentGroups: [Group] = []
    private var currentLength = 0
    private var currentChoice: Bool?

    private func suffix(_ tokens: [Int], endingAt end: Int) -> Suffix {
        Suffix(tokens[end-4], tokens[end-3], tokens[end-2], tokens[end-1])
    }

    private func recordMatured(_ tokens: [Int], end: Int) {
        let slot = end % pending.count
        for p in pending[slot] {
            var accepted = 0
            while accepted < p.length && tokens[p.source + accepted] == tokens[p.at + accepted] {
                accepted += 1
            }
            var trials = SIMD8<Int>(repeating: 0)
            var hits = SIMD8<Int>(repeating: 0)
            for k in 3...p.length {
                trials[k] = 1
                if k <= accepted { hits[k] = 1 }
            }
            for group in p.groups {
                var values = statistics[group] ?? Counts()
                values.trials &+= trials
                values.hits &+= hits
                statistics[group] = values
            }
        }
        pending[slot].removeAll(keepingCapacity: true)
    }

    private func append(_ tokens: [Int], end: Int) {
        recordMatured(tokens, end: end)
        currentGroups = []
        currentChoice = nil
        currentLength = 0
        // Only origins with at least two fully known following IDs enter the index.
        guard end >= 6 else { return }
        positions[suffix(tokens, endingAt: end-2), default: []].append(end-2)
        let query = suffix(tokens, endingAt: end)
        guard let sites = positions[query] else {
            lastOrigin = -1
            matchRun = 0
            return
        }
        var origin = -1
        var best = 0
        var rawLength = 0
        var agreement = 0
        for source in sites.reversed() {
            var n = 4
            while n < min(64, source) && tokens[source-1-n] == tokens[end-1-n] { n += 1 }
            let capped = min(n, 16)
            if capped > best {
                best = capped
                rawLength = n
                origin = source
                agreement = 0
            } else if capped == best && agreement < 2 {
                agreement = 1
                let count = min(7, end - origin)
                for j in 0..<count where tokens[source+j] != tokens[origin+j] {
                    agreement = 2
                    break
                }
            }
        }
        matchRun = lastOrigin >= 0 && origin == lastOrigin + 1 ? min(3, matchRun + 1) : 0
        lastOrigin = origin
        let distance = end - origin
        let length = min(7, distance)
        // Lengths one and two do not enter the decision or its five survival counters.
        guard length >= 3 else { return }
        let bucket = rawLength < 5 ? 0 : rawLength < 8 ? 1 : rawLength < 12 ? 2
            : rawLength < 16 ? 3 : rawLength < 24 ? 4 : 5
        let age = distance < 16 ? 0 : distance < 64 ? 1 : distance < 256 ? 2 : 3
        let groups: [Group] = [
            .all, .length(bucket), .age(age), .run(matchRun), .agreement(agreement),
            .local(bucket, age, agreement), .distance(distance),
            .following(tokens[origin], tokens[origin+1]), .suffix(query),
        ]
        currentLength = length
        currentGroups = groups
        pending[(end + length) % pending.count].append(
            Observation(at: end, source: origin, length: length, groups: groups))
    }

    func selectsLongCopy(_ confirmed: [Int]) -> Bool {
        while observed < confirmed.count {
            observed += 1
            append(confirmed, end: observed)
        }
        if let choice = currentChoice { return choice }
        guard currentLength == 7 else { return false }
        var p = SIMD8<Double>(0, 0, 0, 0.5, 0.42, 0.34, 0.29, 0.25)
        for level in [0..<1, 1..<5, 5..<8, 8..<9] {
            var sum = SIMD8<Double>(repeating: 0)
            var weights = SIMD8<Double>(repeating: 0)
            for j in level {
                guard let counts = statistics[currentGroups[j]] else { continue }
                for k in 3...7 where counts.trials[k] > 0 {
                    let n = Double(counts.trials[k])
                    let weight = min(n, 48).squareRoot()
                    sum[k] += weight * (Double(counts.hits[k]) + 2*p[k]) / (n+2)
                    weights[k] += weight
                }
            }
            for k in 3...7 where weights[k] > 0 { p[k] = sum[k] / weights[k] }
        }
        let acceptedBeyondTwo = p[3] + p[4] + p[5] + p[6] + p[7]
        let choice = acceptedBeyondTwo > 3.4125
        currentChoice = choice
        return choice
    }
}
