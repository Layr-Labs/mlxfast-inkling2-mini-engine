// CBv2MTPDepthController.swift
//
// Step-global adaptive depth selection for rectangular MTP verification.
// One controller belongs to one EngineV2, so model build, assistant revision,
// chip class, and target/assistant quantization are naturally isolated by the
// loaded engine. Within that engine, learned state is keyed by the planned
// decode-row bucket. Adaptive stateless workload estimates reset across
// request generations; exact verification-shape warmup persists.

import Foundation

struct CBv2MTPDepthDecision: Equatable {
    let depth: Int
    let decodeRowBucket: Int
    let reason: String
    let isExploration: Bool
}

struct CBv2MTPControllerSnapshot {
    let selectedDepth: Int
    let decodeRowBucket: Int
    let conditionalAcceptance: [Double]
    let costInputs: [CBv2MTPCostInput]
}

/// Cost attribution attached to one launched engine step. The timestamp is
/// host-only; observing it at finalize adds no MLX synchronization.
struct CBv2MTPStepMeasurement {
    let decision: CBv2MTPDepthDecision
    let actualDepth: Int
    let costEligible: Bool
    /// True when this interval overlaps either predecessor finalization or
    /// successor construction because the step participated in a chain.
    var chained: Bool
    let seedOnly: Bool
    /// Captured at launch so finalizing an older chained step cannot train a reused ID.
    var workloadGeneration: UInt64? = nil

    func excludingAssistantPrefill(_ includesPrefill: Bool) -> Self {
        .init(
            decision: decision, actualDepth: actualDepth,
            costEligible: costEligible && !includesPrefill,
            chained: chained, seedOnly: seedOnly,
            workloadGeneration: workloadGeneration)
    }
}

final class CBv2MTPDepthController {
    private static let costAlpha = 0.3
    private static let costClampFraction = 0.25
    private static let acceptanceAlpha = 0.1
    private static let acceptanceMinSamples = 10
    private static let hysteresisFraction = 0.05
    private static let baseProbeInterval = 8
    private static let maxProbeInterval = 256
    private static let committedBaselineMinSamples = 3

    private struct CostState {
        var samples = 0
        var ewmaNanos = 0.0
        var totalNanos: UInt64 = 0

        mutating func observe(_ nanos: UInt64, clampInnovation: Bool = true) {
            guard nanos > 0 else { return }
            let sample = Double(nanos)
            if samples == 0 {
                ewmaNanos = sample
            } else {
                let limit = SelfLimit.fraction * ewmaNanos
                let innovation =
                    clampInnovation
                    ? min(max(sample - ewmaNanos, -limit), limit) : sample - ewmaNanos
                ewmaNanos += CBv2MTPDepthController.costAlpha * innovation
            }
            samples += 1
            totalNanos &+= nanos
        }

        private enum SelfLimit {
            static let fraction = CBv2MTPDepthController.costClampFraction
        }
    }

    private struct AcceptanceState {
        /// Index zero is unused so the draft-position math is 1-based.
        var rates: [Double] = [0]
        var seen: [Int] = [0]

        mutating func observe(drafted: Int, accepted: Int) {
            guard drafted > 0 else { return }
            for position in 1 ... drafted {
                if accepted < position - 1 { break }
                grow(to: position)
                let outcome = accepted >= position ? 1.0 : 0.0
                if seen[position] == 0 {
                    rates[position] = outcome
                } else {
                    rates[position] +=
                        CBv2MTPDepthController.acceptanceAlpha
                        * (outcome - rates[position])
                }
                seen[position] += 1
            }
        }

        func rate(at position: Int) -> Double {
            if position > 0, position < seen.count,
                seen[position] >= CBv2MTPDepthController.acceptanceMinSamples
            {
                return rates[position]
            }
            guard position > 1 else { return 1 }
            for prior in stride(from: position - 1, through: 1, by: -1) {
                if prior < seen.count,
                    seen[prior] >= CBv2MTPDepthController.acceptanceMinSamples
                {
                    return rates[prior]
                }
            }
            return 1
        }

        func expectedCommitted(depth: Int) -> Double {
            guard depth > 0 else { return 1 }
            var total = 1.0
            var prefixProbability = 1.0
            for position in 1 ... depth {
                prefixProbability *= rate(at: position)
                total += prefixProbability
            }
            return total
        }

        var frontier: Int {
            var result = 0
            guard seen.count > 1 else { return result }
            for position in 1 ..< seen.count {
                guard seen[position] >= CBv2MTPDepthController.acceptanceMinSamples else {
                    break
                }
                result = position
            }
            return result
        }

        var trustedRates: [Double] {
            guard frontier > 0 else { return [] }
            return (1 ... frontier).map { rates[$0] }
        }

        private mutating func grow(to position: Int) {
            while seen.count <= position {
                seen.append(0)
                rates.append(0)
            }
        }
    }

    private struct BucketState {
        var costs: [Int: CostState] = [:]
        var committedBaseline = CostState()
        var committedTokensPerRow: [Int: Double] = [:]
        var committedWindow: CBv2MTPCommittedWindow?
        var acceptance = AcceptanceState()
        var activeDepth = 0
        var probeInterval = CBv2MTPDepthController.baseProbeInterval
        var roundsSinceProbe = 0
    }

    let maxDepth: Int
    let fixedDepth: Int?
    /// Fixed depth by planned decode rows (`CBv2MTPConfig.fixedDraftTokensByDecodeRows`).
    let fixedDepthByDecodeRows: [Int]?
    let usesCommittedDecodeBaseline: Bool
    private var buckets: [Int: BucketState] = [:]
    private struct VerificationShape: Hashable {
        let rowCount: Int
        let depth: Int
    }

    private var warmedVerificationShapes: Set<VerificationShape> = []
    private var workloadRows: [CBv2RequestID] = []
    private var lastDecision = CBv2MTPDepthDecision(
        depth: 0, decodeRowBucket: 0, reason: "inactive", isExploration: false)

    init(
        maxDepth: Int, fixedDepth: Int?, fixedDepthByDecodeRows: [Int]? = nil,
        useCommittedDecodeBaseline: Bool = false
    ) {
        let resolvedMax = min(max(maxDepth, 0), CBv2MTPConfig.testedMaxDraftTokens)
        self.maxDepth = resolvedMax
        self.fixedDepth = fixedDepth.map { min(max($0, 0), resolvedMax) }
        // Only a fixed depth takes a width table; an empty table is none.
        let table =
            fixedDepth == nil || fixedDepthByDecodeRows?.isEmpty != false
            ? nil : fixedDepthByDecodeRows
        self.fixedDepthByDecodeRows = table.map { $0.map { min(max($0, 0), resolvedMax) } }
        self.usesCommittedDecodeBaseline = useCommittedDecodeBaseline && fixedDepth == nil
    }

    static func decodeRowBucket(_ rows: Int) -> Int {
        guard rows > 0 else { return 0 }
        var bucket = 1
        while bucket < rows { bucket *= 2 }
        return bucket
    }

    func preview(plannedDecodeRows: Int, canSpeculate: Bool) -> CBv2MTPDepthDecision {
        decide(plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate, mutate: false)
    }

    func select(plannedDecodeRows: Int, canSpeculate: Bool) -> CBv2MTPDepthDecision {
        decide(plannedDecodeRows: plannedDecodeRows, canSpeculate: canSpeculate, mutate: true)
    }

    /// Request membership changes require a fresh ordinary baseline and fresh
    /// workload profitability. Keep only shape warmup knowledge across requests.
    func beginWorkload(rowIDs: [CBv2RequestID]) {
        guard usesCommittedDecodeBaseline, Set(rowIDs) != Set(workloadRows) else { return }
        workloadRows = rowIDs
        let bucket = Self.decodeRowBucket(rowIDs.count)
        guard bucket > 0 else { return }
        let previous = buckets[bucket] ?? BucketState()
        var fresh = BucketState()
        fresh.costs[0] = previous.costs[0]
        buckets[bucket] = fresh
    }

    /// Back to a fresh controller's learning: every bucket's costs, baseline,
    /// acceptance and probe cadence, and the workload. Compiled verification
    /// shapes stay known. Idle engine only (engine queue).
    func resetLearning() {
        buckets.removeAll(keepingCapacity: false)
        workloadRows.removeAll(keepingCapacity: false)
    }

    /// Finishing a request ends this workload generation even if the caller
    /// later reuses its numeric ID. Old in-flight observations must be dropped
    /// by the driver; only shape knowledge and isolated depth-zero warmup survive.
    func invalidateWorkload() {
        guard usesCommittedDecodeBaseline else { return }
        let bucket = Self.decodeRowBucket(workloadRows.count)
        workloadRows.removeAll(keepingCapacity: true)
        guard bucket > 0 else { return }
        var fresh = BucketState()
        fresh.costs[0] = buckets[bucket]?.costs[0]
        buckets[bucket] = fresh
    }

    /// Invalid/cohort-changing work cannot extend a contiguous observation.
    /// Discard incomplete learning windows; all executed work remains in the
    /// driver's cumulative telemetry, and ordinary request limits still win.
    func cancelCommittedWindow(decodeRowBucket: Int) {
        guard usesCommittedDecodeBaseline else { return }
        buckets[decodeRowBucket]?.committedWindow = nil
    }

    /// Update profitability only after a bounded contiguous window. Both
    /// seed and verify outputs accompany their time, and a lone rejected
    /// token cannot replace an otherwise profitable active-mode estimate.
    @discardableResult
    func recordCommittedVerification(
        decision: CBv2MTPDepthDecision, wallTimeNanos: UInt64,
        committedTokens: Int, rowCount: Int
    ) -> Bool {
        guard usesCommittedDecodeBaseline, decision.depth > 0,
            decision.depth <= maxDepth, wallTimeNanos > 0,
            committedTokens > 0, rowCount > 0,
            Self.decodeRowBucket(rowCount) == decision.decodeRowBucket
        else {
            cancelCommittedWindow(decodeRowBucket: decision.decodeRowBucket)
            return false
        }
        var state = buckets[decision.decodeRowBucket] ?? BucketState()
        var window =
            state.committedWindow
            ?? CBv2MTPCommittedWindow(decision: decision, rowCount: rowCount)
        guard window.decision.depth == decision.depth, window.rowCount == rowCount else {
            state.committedWindow = nil
            buckets[decision.decodeRowBucket] = state
            return false
        }
        // Buckets group costs, but Metal verifies the exact physical row count.
        // Three and four rows share a bucket without sharing their first compile.
        let warmup = warmedVerificationShapes.insert(
            VerificationShape(rowCount: rowCount, depth: decision.depth)
        ).inserted
        window.observe(
            wallTimeNanos: wallTimeNanos, committedTokens: committedTokens, warmup: warmup)
        guard window.isComplete else {
            state.committedWindow = window
            buckets[decision.decodeRowBucket] = state
            return false
        }
        state.committedWindow = nil
        var wall = state.costs[decision.depth] ?? CostState()
        // Use identical EWMA weights for whole-window time and outputs.
        // Clamping time alone would undercharge seed transitions while
        // crediting every extra output, manufacturing apparent profit.
        wall.observe(window.wallTimeNanos, clampInnovation: false)
        state.costs[decision.depth] = wall
        let tokensPerRow = Double(window.committedTokens) / Double(rowCount)
        let previous = state.committedTokensPerRow[decision.depth] ?? tokensPerRow
        state.committedTokensPerRow[decision.depth] =
            previous + Self.costAlpha * (tokensPerRow - previous)
        complete(window.decision, state: &state)
        buckets[decision.decodeRowBucket] = state
        return true
    }

    func observeAcceptance(decodeRowBucket: Int, drafted: Int, accepted: Int) {
        guard decodeRowBucket > 0, drafted > 0 else { return }
        var state = buckets[decodeRowBucket] ?? BucketState()
        state.acceptance.observe(drafted: drafted, accepted: accepted)
        buckets[decodeRowBucket] = state
    }

    func observeCost(decodeRowBucket: Int, depth: Int, wallTimeNanos: UInt64) {
        guard decodeRowBucket > 0, depth >= 0, depth <= maxDepth, wallTimeNanos > 0 else {
            return
        }
        var state = buckets[decodeRowBucket] ?? BucketState()
        var cost = state.costs[depth] ?? CostState()
        cost.observe(wallTimeNanos)
        state.costs[depth] = cost
        buckets[decodeRowBucket] = state
    }

    /// Record one non-overlapping steady ordinary-decode interval. The
    /// engine supplies commit-to-commit time for an unchanged row cohort,
    /// never a chained step's overlapping launch-to-finalize latency.
    func observeCommittedDecodeInterval(decodeRowBucket: Int, wallTimeNanos: UInt64) {
        guard usesCommittedDecodeBaseline, decodeRowBucket > 0, wallTimeNanos > 0 else { return }
        var state = buckets[decodeRowBucket] ?? BucketState()
        state.committedBaseline.observe(wallTimeNanos)
        buckets[decodeRowBucket] = state
    }

    /// Retain one isolated warmup per bucket. Adaptive stateless target-prefix
    /// serving then calibrates its actual chained alternative separately;
    /// stateful/legacy policies continue using the isolated baseline.
    func requiresNonChainedDepthZeroProbe(_ decision: CBv2MTPDepthDecision) -> Bool {
        guard decision.depth == 0, decision.decodeRowBucket > 0 else { return false }
        return buckets[decision.decodeRowBucket]?.costs[0] == nil
    }

    /// Commit one completed controller sample. Positive depths require a
    /// finalized verification at exactly the requested depth. Chained
    /// depth-zero work advances normal-round cadence but never contributes a
    /// wall-cost sample because its elapsed interval overlaps neighboring
    /// graph construction/finalization.
    @discardableResult
    func recordFinalizedStep(
        decision: CBv2MTPDepthDecision,
        actualDepth: Int,
        wallTimeNanos: UInt64,
        costEligible: Bool,
        chained: Bool,
        finalizedPlainWork: Bool,
        finalizedVerification: Bool
    ) -> Bool {
        guard decision.decodeRowBucket > 0,
            actualDepth == decision.depth,
            actualDepth >= 0,
            actualDepth <= maxDepth
        else { return false }

        if actualDepth > 0 {
            guard finalizedVerification, costEligible, !chained, wallTimeNanos > 0 else {
                return false
            }
        } else {
            guard finalizedPlainWork else { return false }
            if chained {
                var state = buckets[decision.decodeRowBucket] ?? BucketState()
                // A warmup baseline must be measured non-chained. Once it
                // exists, completed chained target work may drive the bounded
                // exploration cadence without polluting the cost curve.
                guard state.costs[0] != nil, !decision.isExploration else { return false }
                complete(decision, state: &state)
                buckets[decision.decodeRowBucket] = state
                return true
            }
            guard costEligible, wallTimeNanos > 0 else { return false }
        }

        var state = buckets[decision.decodeRowBucket] ?? BucketState()
        var cost = state.costs[actualDepth] ?? CostState()
        cost.observe(wallTimeNanos)
        state.costs[actualDepth] = cost
        complete(decision, state: &state)
        buckets[decision.decodeRowBucket] = state
        return true
    }

    func activeDepthForTesting(decodeRowBucket: Int) -> Int {
        buckets[decodeRowBucket]?.activeDepth ?? 0
    }

    func probeIntervalForTesting(decodeRowBucket: Int) -> Int {
        buckets[decodeRowBucket]?.probeInterval ?? Self.baseProbeInterval
    }

    func snapshot() -> CBv2MTPControllerSnapshot {
        var inputs: [CBv2MTPCostInput] = []
        for bucket in buckets.keys.sorted() {
            guard let state = buckets[bucket] else { continue }
            for depth in state.costs.keys.sorted() {
                guard let cost = effectiveCost(depth: depth, state: state) else { continue }
                inputs.append(
                    CBv2MTPCostInput(
                        decodeRowBucket: bucket,
                        depth: depth,
                        samples: cost.samples,
                        ewmaWallTimeNanos: UInt64(max(0, cost.ewmaNanos.rounded())),
                        totalWallTimeNanos: cost.totalNanos,
                        ewmaNanosPerCommittedToken: state.committedTokensPerRow[depth].map {
                            UInt64(max(0, (cost.ewmaNanos / $0).rounded()))
                        }))
            }
        }
        let state = buckets[lastDecision.decodeRowBucket]
        return CBv2MTPControllerSnapshot(
            selectedDepth: lastDecision.depth,
            decodeRowBucket: lastDecision.decodeRowBucket,
            conditionalAcceptance: state?.acceptance.trustedRates ?? [],
            costInputs: inputs)
    }

    private func decide(
        plannedDecodeRows: Int, canSpeculate: Bool, mutate: Bool
    ) -> CBv2MTPDepthDecision {
        let bucket = Self.decodeRowBucket(plannedDecodeRows)
        guard bucket > 0 else {
            return finish(
                CBv2MTPDepthDecision(
                    depth: 0, decodeRowBucket: 0, reason: "no_decode_rows",
                    isExploration: false),
                mutate: mutate)
        }
        guard canSpeculate, maxDepth > 0 else {
            if mutate { cancelCommittedWindow(decodeRowBucket: bucket) }
            return finish(
                CBv2MTPDepthDecision(
                    depth: 0, decodeRowBucket: bucket,
                    reason: maxDepth == 0 ? "max_depth_zero" : "ineligible",
                    isExploration: false),
                mutate: mutate)
        }
        if let fixedDepth {
            let depth = fixedDepthByDecodeRows.map { table in
                min(fixedDepth, table[min(plannedDecodeRows, table.count) - 1])
            }
            return finish(
                CBv2MTPDepthDecision(
                    depth: depth ?? fixedDepth, decodeRowBucket: bucket,
                    reason: depth == nil ? "fixed" : "fixed_by_rows", isExploration: false),
                mutate: mutate)
        }

        let state = buckets[bucket] ?? BucketState()
        let limit = min(maxDepth, state.acceptance.frontier + 1)
        let decision: CBv2MTPDepthDecision

        if state.costs[0] == nil {
            decision = CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: bucket, reason: "warmup_baseline",
                isExploration: true)
        } else if usesCommittedDecodeBaseline,
            state.committedBaseline.samples < Self.committedBaselineMinSamples
        {
            // Short requests simply remain ordinary decode. Calibration
            // cannot manufacture samples from seeds, prefill, or idle time.
            decision = CBv2MTPDepthDecision(
                depth: 0, decodeRowBucket: bucket, reason: "warmup_chained_baseline",
                isExploration: false)
        } else if let window = state.committedWindow {
            decision = CBv2MTPDepthDecision(
                depth: min(window.decision.depth, limit), decodeRowBucket: bucket,
                reason: window.decision.isExploration ? "explore_window" : "goodput_window",
                isExploration: window.decision.isExploration)
        } else if let unsampled = (0 ... limit).first(where: { state.costs[$0] == nil }) {
            decision = CBv2MTPDepthDecision(
                depth: unsampled, decodeRowBucket: bucket, reason: "explore_cost",
                isExploration: true)
        } else {
            let current = min(state.activeDepth, limit)
            let currentGoodput = goodput(depth: current, state: state)
            var best = current
            var bestGoodput = currentGoodput
            for depth in 0 ... limit {
                let candidate = goodput(depth: depth, state: state)
                if candidate > bestGoodput {
                    best = depth
                    bestGoodput = candidate
                }
            }

            var selected = current
            var reason = current == 0 ? "unprofitable" : "goodput"
            if best != current {
                if (usesCommittedDecodeBaseline && best == 0)
                    || currentGoodput <= 0
                    || bestGoodput >= currentGoodput * (1 + Self.hysteresisFraction)
                {
                    selected = best
                    reason = best == 0 ? "unprofitable" : "goodput"
                } else {
                    reason = "hysteresis"
                }
            }

            var explore = false
            let nextRounds = state.roundsSinceProbe + 1
            if nextRounds >= state.probeInterval {
                let probe = min(selected + 1, limit)
                if probe > selected {
                    selected = probe
                    reason = "explore_deeper"
                    explore = true
                }
            }
            decision = CBv2MTPDepthDecision(
                depth: selected, decodeRowBucket: bucket, reason: reason,
                isExploration: explore)
        }

        return finish(decision, mutate: mutate)
    }

    private func complete(
        _ decision: CBv2MTPDepthDecision,
        state: inout BucketState
    ) {
        if decision.isExploration {
            state.roundsSinceProbe = 0
            if decision.reason == "explore_deeper" {
                state.probeInterval = min(
                    state.probeInterval * 2, Self.maxProbeInterval)
            }
            return
        }
        if decision.depth != state.activeDepth {
            state.activeDepth = decision.depth
            state.probeInterval = Self.baseProbeInterval
            state.roundsSinceProbe = 0
        } else {
            state.roundsSinceProbe += 1
        }
    }

    private func effectiveCost(depth: Int, state: BucketState) -> CostState? {
        if depth == 0, usesCommittedDecodeBaseline,
            state.committedBaseline.samples >= Self.committedBaselineMinSamples
        {
            return state.committedBaseline
        }
        return state.costs[depth]
    }

    private func goodput(depth: Int, state: BucketState) -> Double {
        if usesCommittedDecodeBaseline, depth > 0,
            let tokens = state.committedTokensPerRow[depth],
            let cost = state.costs[depth], cost.ewmaNanos > 0
        {
            return tokens / cost.ewmaNanos
        }
        guard let cost = effectiveCost(depth: depth, state: state), cost.ewmaNanos > 0 else {
            return 0
        }
        return state.acceptance.expectedCommitted(depth: depth) / cost.ewmaNanos
    }

    private func finish(
        _ decision: CBv2MTPDepthDecision, mutate: Bool
    ) -> CBv2MTPDepthDecision {
        if mutate { lastDecision = decision }
        return decision
    }
}

/// Request-owned conditional acceptance estimates for the stateful MTP marginal
/// depth policy. Hardware cost observations deliberately do not live here.
struct CBv2MTPRequestAcceptanceState: Equatable {
    /// Bounded by each drafter's qualified captured-window contract.
    static let maximumDepth = 7
    private static let alpha = 0.15
    /// Share of the gap to the prior closed per target-only decode step.
    static let relaxationPerStep = 1.0 / 64

    static let prior: [Double] = (0 ..< maximumDepth).map { 0.85 * pow(0.98, Double($0)) }

    private(set) var probabilities: [Double] = CBv2MTPRequestAcceptanceState.prior

    /// One target-only decode step of a row whose depth policy chose no
    /// draft: every estimate moves `relaxationPerStep` of the way back to the
    /// prior. Rounds are the only other source of evidence, so without this
    /// a row that once chose depth zero would never draft again.
    mutating func relaxTowardPrior(steps: Int = 1) {
        guard steps > 0 else { return }
        let keep = pow(1 - Self.relaxationPerStep, Double(steps))
        for position in probabilities.indices {
            probabilities[position] =
                Self.prior[position] + (probabilities[position] - Self.prior[position]) * keep
        }
    }

    /// Records positions whose target outcome was actually observed and, after
    /// a fully accepted round, transfers bounded optimism to the next position.
    /// A truncation (stop, token budget, or common-width clamp) passes
    /// `rejectionObserved: false` and `endedByTruncation: true`, so it never
    /// manufactures either a failure or next-position optimism.
    mutating func observe(
        draftedDepth: Int,
        acceptedDepth: Int,
        rejectionObserved: Bool,
        endedByTruncation: Bool = false
    ) {
        let drafted = min(max(draftedDepth, 0), Self.maximumDepth)
        let accepted = min(max(acceptedDepth, 0), drafted)

        for position in 0 ..< accepted {
            probabilities[position] += Self.alpha * (1.0 - probabilities[position])
        }
        if rejectionObserved, accepted < drafted {
            probabilities[accepted] += Self.alpha * (0.0 - probabilities[accepted])
        } else if !rejectionObserved, !endedByTruncation,
            drafted > 0, accepted == drafted, drafted < Self.maximumDepth,
            probabilities[drafted] < 0.95
        {
            // A fully accepted round is bounded evidence that the hot chain
            // may profitably extend one position farther.
            probabilities[drafted] += Self.alpha * (0.95 - probabilities[drafted])
        }
    }
}

/// Engine-shared raw, nonchained wall-cost estimates for the marginal policy.
/// Callers record the isolated interval itself: seed-attributed cost has no
/// input in this API and therefore cannot contaminate the inferred slope.
struct CBv2MTPRawCostEstimator {
    static let bootstrapHeadStepCostRatio = 0.18
    private static let maximumDepth = CBv2MTPRequestAcceptanceState.maximumDepth
    private static let alpha = 0.3
    private static let clampFraction = 0.25

    private struct Cost {
        var samples = 0
        var ewmaNanos = 0.0

        mutating func observe(_ sample: Double) {
            if samples == 0 {
                ewmaNanos = sample
            } else {
                let limit = CBv2MTPRawCostEstimator.clampFraction * ewmaNanos
                let innovation = min(max(sample - ewmaNanos, -limit), limit)
                ewmaNanos += CBv2MTPRawCostEstimator.alpha * innovation
            }
            samples += 1
        }
    }

    private var costs: [Int: Cost] = [:]
    private var positiveDepthWarmups: Set<Int> = []

    /// Returns whether the raw sample entered the steady-state estimate.
    /// The first isolated sample at each positive depth is a compile/JIT
    /// warm-up: remember that it occurred, but never anchor the clamped EWMA
    /// to it. Depth zero uses its first sample because the target is already
    /// compiled before the nonchained baseline probe.
    @discardableResult
    mutating func observe(
        depth: Int,
        rawWallTimeNanos: Double,
        chained: Bool = false
    ) -> Bool {
        guard depth >= 0, depth <= Self.maximumDepth,
            !chained, rawWallTimeNanos.isFinite, rawWallTimeNanos > 0
        else { return false }

        if depth > 0, positiveDepthWarmups.insert(depth).inserted {
            return false
        }
        var cost = costs[depth] ?? Cost()
        cost.observe(rawWallTimeNanos)
        costs[depth] = cost
        return true
    }

    /// Sample-count-weighted h_k = max(0, (Ck/C0 - 1)/k). Until both C0 and
    /// at least one positive-depth Ck exist, use the measured bootstrap.
    var headStepCostRatio: Double {
        guard let baseline = costs[0], baseline.ewmaNanos.isFinite,
            baseline.ewmaNanos > 0
        else { return Self.bootstrapHeadStepCostRatio }

        var weightedSlope = 0.0
        var weight = 0
        for depth in 1 ... Self.maximumDepth {
            guard let cost = costs[depth],
                cost.samples > 0, cost.ewmaNanos.isFinite, cost.ewmaNanos > 0
            else {
                continue
            }
            let normalizedIncrement =
                cost.ewmaNanos <= baseline.ewmaNanos
                ? 0
                : (cost.ewmaNanos - baseline.ewmaNanos) / baseline.ewmaNanos
            let rawSlope = normalizedIncrement / Double(depth)
            let slope = rawSlope.isFinite ? rawSlope : Double.greatestFiniteMagnitude
            let newWeight = weight + cost.samples
            let fraction = Double(cost.samples) / Double(newWeight)
            // Incremental weighting cannot overflow for nonnegative finite
            // slopes, unlike accumulating `slope * samples`.
            weightedSlope += (slope - weightedSlope) * fraction
            weight = newWeight
        }
        guard weight > 0 else { return Self.bootstrapHeadStepCostRatio }
        return weightedSlope.isFinite ? weightedSlope : Double.greatestFiniteMagnitude
    }

    /// True until a post-warm-up isolated sample exists at `depth`. The engine
    /// may satisfy this with a bounded one-token probe even when confidence
    /// or the provisional cost estimate would otherwise select zero.
    func needsSteadyStateProbe(depth: Int) -> Bool {
        guard depth > 0, depth <= Self.maximumDepth, costs[0] != nil else {
            return false
        }
        return costs[depth] == nil
    }
    func sampleCount(depth: Int) -> Int {
        costs[depth]?.samples ?? 0
    }

    /// Cost of a depth-d round relative to a plain step, for d in 0 ... cap
    /// (index 0 is 1). Measured depths use their estimates; a depth between
    /// two measured ones is interpolated, one past the deepest measured depth
    /// follows the last measured slope, and with no measured depth the linear
    /// `headStepCostRatio` model stands. Round costs flatten with depth (the
    /// first draft costs the most), which a single linear ratio misjudges. The
    /// plain step is capped at the cheapest round measured at least twice: a
    /// plain step cannot cost more than a round, and the depth-zero estimate
    /// rests on one isolated sample.
    func costRatios(upTo cap: Int) -> [Double] {
        let cap = max(0, min(cap, Self.maximumDepth))
        let linear = { (h: Double) in (0 ... cap).map { 1.0 + Double($0) * h } }
        guard let baseline = costs[0], baseline.ewmaNanos.isFinite, baseline.ewmaNanos > 0
        else { return linear(Self.bootstrapHeadStepCostRatio) }
        var measured: [(depth: Int, nanos: Double)] = []
        var plain = baseline.ewmaNanos
        for depth in 1 ... Self.maximumDepth {
            guard let cost = costs[depth], cost.samples > 0, cost.ewmaNanos.isFinite,
                cost.ewmaNanos > 0
            else { continue }
            measured.append((depth, cost.ewmaNanos))
            if cost.samples >= 2 { plain = min(plain, cost.ewmaNanos) }
        }
        guard !measured.isEmpty else { return linear(headStepCostRatio) }
        let points = [(depth: 0, nanos: plain)] + measured
        return (0 ... cap).map { depth in
            if depth == 0 { return 1.0 }
            let nanos: Double
            if let exact = points.first(where: { $0.depth == depth }) {
                nanos = exact.nanos
            } else if let upper = points.firstIndex(where: { $0.depth > depth }) {
                let (a, b) = (points[upper - 1], points[upper])
                nanos =
                    a.nanos + (b.nanos - a.nanos) * Double(depth - a.depth)
                    / Double(b.depth - a.depth)
            } else {
                let last = points[points.count - 1]
                let previous = points[points.count - 2]
                let slope = max(
                    0, (last.nanos - previous.nanos) / Double(last.depth - previous.depth))
                nanos = last.nanos + slope * Double(depth - last.depth)
            }
            let ratio = nanos / plain
            return ratio.isFinite ? max(1.0, ratio) : Double.greatestFiniteMagnitude
        }
    }
}

/// Pure marginal-cost selector. One request supplies its own acceptance
/// probabilities; a caller may share only `headStepCostRatio` across requests.
enum CBv2MTPMarginalDepthPolicy {
    static let maximumDepth = CBv2MTPRequestAcceptanceState.maximumDepth

    static func selectDepth(
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int,
        acceptanceProbabilities: [Double],
        previousTargetTopTwoMargin: Double?,
        headStepCostRatio: Double
    ) -> Int {
        guard offeredDepth > 0, remainingTokens > 1, verificationLimit > 0 else {
            return 0
        }
        let cap = min(
            maximumDepth,
            min(offeredDepth, min(remainingTokens - 1, verificationLimit)))
        guard cap > 0 else { return 0 }

        let h =
            headStepCostRatio.isFinite && headStepCostRatio >= 0
            ? headStepCostRatio
            : CBv2MTPRawCostEstimator.bootstrapHeadStepCostRatio
        var reach = 1.0
        var expected = 0.0
        var depth = 0
        while depth < cap {
            let rawProbability =
                depth < acceptanceProbabilities.count
                ? acceptanceProbabilities[depth]
                : 0
            let probability = cappedAcceptanceProbability(
                position: depth,
                acceptanceProbability: rawProbability,
                previousMargin: previousTargetTopTwoMargin)
            reach *= probability
            let threshold = h * (1.0 + expected) / (1.0 + Double(depth) * h)
            guard reach > threshold else { break }
            expected += reach
            depth += 1
        }
        return depth
    }

    /// The depth with the most expected committed tokens per unit of round
    /// cost: argmax over d of (1 + E(d)) / costRatios[d], where E(d) sums the
    /// capped acceptance reach of the first d drafts and costRatios comes from
    /// `CBv2MTPRawCostEstimator.costRatios(upTo:)` (index 0 is a plain step).
    static func selectDepthByCost(
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int,
        acceptanceProbabilities: [Double],
        previousTargetTopTwoMargin: Double?,
        costRatios: [Double]
    ) -> Int {
        guard offeredDepth > 0, remainingTokens > 1, verificationLimit > 0 else {
            return 0
        }
        let cap = min(
            maximumDepth,
            min(
                offeredDepth, min(remainingTokens - 1, min(verificationLimit, costRatios.count - 1))
            ))
        guard cap > 0 else { return 0 }
        var reach = 1.0
        var expected = 0.0
        var best = 0
        var bestValue = 1.0 / max(costRatios[0], 1.0)
        for depth in 0 ..< cap {
            let rawProbability =
                depth < acceptanceProbabilities.count
                ? acceptanceProbabilities[depth]
                : 0
            reach *= cappedAcceptanceProbability(
                position: depth,
                acceptanceProbability: rawProbability,
                previousMargin: previousTargetTopTwoMargin)
            expected += reach
            let ratio = costRatios[depth + 1]
            guard ratio.isFinite, ratio > 0 else { break }
            let value = (1.0 + expected) / ratio
            if value > bestValue {
                best = depth + 1
                bestValue = value
            }
        }
        return best
    }

    /// One drafting row of a rectangular plan (`selectBatchDepthByCost`).
    struct BatchRow: Equatable {
        let remainingTokens: Int
        let acceptanceProbabilities: [Double]
        let previousTargetTopTwoMargin: Double?
    }

    /// The common depth of a rectangular round whose rows each commit their
    /// own accepted prefix: argmax over d of
    /// (fixedTokenRows + sum over rows of (1 + E_r(d))) / costRatios[d].
    /// `fixedTokenRows` are the plan's other decode rows, one token each at
    /// any depth. With one row and none fixed this is `selectDepthByCost`.
    /// The minimum of the rows' own choices instead lets one weak row stop
    /// every row from drafting, although a weak row still commits its target
    /// token. Every ordinary limit bounds d for the whole rectangle.
    static func selectBatchDepthByCost(
        offeredDepth: Int,
        verificationLimit: Int,
        rows: [BatchRow],
        fixedTokenRows: Int,
        costRatios: [Double]
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0,
            let shortest = rows.map(\.remainingTokens).min(), shortest > 1
        else { return 0 }
        let cap = min(
            maximumDepth,
            min(offeredDepth, min(shortest - 1, min(verificationLimit, costRatios.count - 1))))
        guard cap > 0 else { return 0 }
        let base = Double(rows.count + max(0, fixedTokenRows))
        var reach = [Double](repeating: 1, count: rows.count)
        var expected = 0.0
        var best = 0
        var bestValue = base / max(costRatios[0], 1.0)
        for depth in 0 ..< cap {
            for (index, row) in rows.enumerated() {
                let rawProbability =
                    depth < row.acceptanceProbabilities.count
                    ? row.acceptanceProbabilities[depth]
                    : 0
                reach[index] *= cappedAcceptanceProbability(
                    position: depth,
                    acceptanceProbability: rawProbability,
                    previousMargin: row.previousTargetTopTwoMargin)
                expected += reach[index]
            }
            let ratio = costRatios[depth + 1]
            guard ratio.isFinite, ratio > 0 else { break }
            let value = (base + expected) / ratio
            if value > bestValue {
                best = depth + 1
                bestValue = value
            }
        }
        return best
    }

    /// A cost-confirmation probe is always at most one draft and obeys every
    /// ordinary capacity limit. Whether a probe is due remains engine cadence
    /// state; this helper keeps its depth choice pure and deterministic.
    static func boundedProbeDepth(
        offeredDepth: Int,
        remainingTokens: Int,
        verificationLimit: Int
    ) -> Int {
        guard offeredDepth > 0, remainingTokens > 1, verificationLimit > 0 else {
            return 0
        }
        return min(1, min(offeredDepth, min(remainingTokens - 1, verificationLimit)))
    }

    private static func cappedAcceptanceProbability(
        position: Int,
        acceptanceProbability: Double,
        previousMargin: Double?
    ) -> Double {
        guard acceptanceProbability.isFinite else { return 0 }
        var probability = min(max(acceptanceProbability, 0), 1)
        guard position == 0 || position == 1,
            let margin = previousMargin, margin.isFinite
        else { return probability }

        let divisor = position == 0 ? 2.0 : 3.0
        probability = min(probability, sigmoid(margin / divisor))
        return probability
    }

    private static func sigmoid(_ value: Double) -> Double {
        if value >= 0 {
            return 1.0 / (1.0 + exp(-value))
        }
        let exponential = exp(value)
        return exponential / (1.0 + exponential)
    }
}

/// Configuration for the zero-sync fast-adapting cost-curve depth selector.
///
/// Unlike `CBv2MTPMarginalDepthPolicy`, this policy requires ZERO extra host
/// syncs (no `cbv2TopTwoRows` top-two margin extraction), so it preserves the
/// certified greedy verification head (`CBv2CertifiedTokenRequest`) and works
/// cleanly even when a runner supplies `fixedDraftTokens != nil` as its
/// declared maximum depth.
enum CBv2MTPFastAdaptiveConfig {
    static let maximumDepth = CBv2MTPRequestAcceptanceState.maximumDepth

    /// Compile-time default switch. Off by default on pure `d = 2` (`W = 3`);
    /// opt-in via `INKLING2_ADAPTIVE_DEPTH=1`.
    static let defaultAdaptiveDepth = false

    /// `INKLING2_ADAPTIVE_DEPTH` environment override (`1/true/yes/on` enables,
    /// `0/false/no/off` disables, unset uses `defaultAdaptiveDepth`). Read once.
    static let envAdaptiveDepth: Bool? = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_ADAPTIVE_DEPTH"] else {
            return nil
        }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(normalized) { return true }
        if ["0", "false", "no", "off"].contains(normalized) { return false }
        return nil
    }()

    static func effectiveEnabled(maxDraftTokens: Int) -> Bool {
        guard maxDraftTokens >= 2 else { return false }
        return envAdaptiveDepth ?? defaultAdaptiveDepth
    }

    /// Lower bound on selected draft depth when output budget allows
    /// (`INKLING2_ADAPTIVE_MIN_DEPTH`, default `2`, clamped to `1...maximumDepth`).
    /// Keeping `minDepth >= 2` prevents dropping to `k = 1` on transient prose
    /// rejections while `tail_depth` still clamps cleanly at the end of a stream.
    static let minDepth: Int = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_ADAPTIVE_MIN_DEPTH"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return 2 }
        return min(max(value, 1), maximumDepth)
    }()

    /// Prior pseudocount strength for the per-position Beta-EWMA estimator
    /// (`INKLING2_ADAPTIVE_PRIOR_STRENGTH`, default `2.0` -> adapts within 2-4 rounds).
    static let priorStrength: Double = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_ADAPTIVE_PRIOR_STRENGTH"],
            let value = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value.isFinite, value > 0
        else { return 2.0 }
        return value
    }()

    /// Calibrated relative per-round wall cost `cost(k)` for `k = 1...7`
    /// (index `k - 1`) on M5 Max Inkling 2 Mini (DSpark drafter + 48-visit MoE
    /// verify window, normalized to `cost(1) = 1.0`).
    /// Overridable via comma-separated `INKLING2_ADAPTIVE_COST_CURVE` (7 positive floats).
    static let defaultCostCurve: [Double] = [1.00, 1.10, 1.21, 1.33, 1.46, 1.60, 1.75]

    static let costCurve: [Double] = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_ADAPTIVE_COST_CURVE"] else {
            return defaultCostCurve
        }
        let parsed = raw.split(separator: ",").compactMap {
            Double($0.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        guard parsed.count == maximumDepth, parsed.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            return defaultCostCurve
        }
        return parsed
    }()

    /// Per-token confidence-gated adaptive depth (`INKLING2_CONF_ADAPTIVE`, default `true`
    /// when adaptive depth is active): uses DSpark's exact top-K softmax probabilities from
    /// post-verify speculation to choose the exact verify width `W = 1 + a` (`a in 1...maxDepth`)
    /// per round with online per-request calibration.
    static let confidenceEnabled: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_CONF_ADAPTIVE"] else {
            return false
        }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(normalized)
    }()

    /// Lower bound on confidence-gated depth (`INKLING2_CONF_MIN_DEPTH`, default `1`, keeping
    /// `verify.k >= 1` so post-verify speculation remains 100% pipelined).
    static let confidenceMinDepth: Int = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_CONF_MIN_DEPTH"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return 1 }
        return min(max(value, 1), maximumDepth)
    }()

    /// Exponent shaping raw DSpark top-K softmax probability (`INKLING2_CONF_GAMMA`, default `1.0`).
    static let confidenceGamma: Double = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_CONF_GAMMA"],
            let value = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value.isFinite, value > 0
        else { return 1.0 }
        return value
    }()

    /// Blend weight on the Beta-EWMA positional prior (`INKLING2_CONF_PRIOR_BLEND`, default `0.15`).
    static let confidencePriorBlend: Double = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_CONF_PRIOR_BLEND"],
            let value = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value.isFinite, value >= 0, value <= 1
        else { return 0.15 }
        return value
    }()

    /// Optional relative wall cost of a 0-draft (`W = 1`, 8-expert) ordinary decode round
    /// (`INKLING2_CONF_ZERO_COST`, e.g. `0.80`; `<= 0` disables `k = 0` early exit).
    static let confidenceZeroCost: Double = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_CONF_ZERO_COST"],
            let value = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            value.isFinite, value > 0
        else { return 0.0 }
        return value
    }()
}

/// Request-owned zero-sync fast-adapting Beta-EWMA estimator for conditional
/// draft acceptance probabilities `p_j = P(accept pos j | accepted 1..<j)`.
///
/// Updates strictly from each finalized round's `(drafted, naturalAccepted)`
/// with zero extra host syncs, zero allocations on the hot path, and rapid
/// 2-4 round adaptation across prose (peaks at d2-d3) and code (peaks at d5-d7).
struct CBv2MTPFastAdaptiveRequestState: Equatable {
    static let maximumDepth = CBv2MTPFastAdaptiveConfig.maximumDepth
    /// Exponential decay per observed round (half-life ~3.1 rounds).
    static let decay = 0.80
    /// Calibrated prior conditional acceptance probabilities for positions `1...7`.
    /// With `defaultCostCurve`, Round 1 starts at `k = min(3, maxDepth)`.
    static let priorMeans: [Double] = [0.80, 0.72, 0.64, 0.56, 0.50, 0.45, 0.40]

    private var alpha: [Double] = [Double](repeating: 0, count: maximumDepth)
    private var beta: [Double] = [Double](repeating: 0, count: maximumDepth)
    /// Online calibration ratio `actualHits / predictedHits` for DSpark per-token
    /// top-K softmax probabilities (exponentially decayed per round, zero syncs).
    private var calObsNum: Double = 5.4
    private var calObsDen: Double = 6.0
    private var pendingPredictedProbs: [Double] = []

    /// Record raw per-position DSpark probabilities for the round about to verify so
    /// the subsequent `observe(...)` call updates the online calibration factor `kappa`.
    mutating func recordPendingConfidence(rawProbs: [Float], draftedDepth: Int) {
        let k = min(max(draftedDepth, 0), min(Self.maximumDepth, rawProbs.count))
        let gamma = CBv2MTPFastAdaptiveConfig.confidenceGamma
        pendingPredictedProbs.removeAll(keepingCapacity: true)
        for i in 0 ..< k {
            let p = min(max(Double(rawProbs[i]), 0.01), 0.995)
            pendingPredictedProbs.append(gamma == 1.0 ? p : pow(p, gamma))
        }
    }

    /// Update conditional acceptance posteriors from one finalized verify round.
    /// - Parameters:
    ///   - drafted: Actual draft depth `k` proposed by this round.
    ///   - accepted: Observed accepted draft count (`0...k`).
    ///   - endedByTruncation: True when the committed prefix was cut short by
    ///     `maxTokens`, a stop token, or batch common-width truncation before
    ///     any rejection was observed.
    mutating func observe(drafted: Int, accepted: Int, endedByTruncation: Bool) {
        let k = min(max(drafted, 0), Self.maximumDepth)
        let a = min(max(accepted, 0), k)
        guard k > 0 else { return }

        for position in 0 ..< a {
            alpha[position] = Self.decay * alpha[position] + 1.0
            beta[position] = Self.decay * beta[position]
        }

        if !pendingPredictedProbs.isEmpty {
            let obsPositions = endedByTruncation ? a : min(a + 1, k)
            let count = min(obsPositions, pendingPredictedProbs.count)
            if count > 0 {
                var pred = 0.0
                for i in 0 ..< count { pred += pendingPredictedProbs[i] }
                calObsNum = 0.85 * calObsNum + Double(min(a, count))
                calObsDen = 0.85 * calObsDen + max(pred, 0.25)
            }
            pendingPredictedProbs.removeAll(keepingCapacity: true)
        }

        if !endedByTruncation {
            if a < k {
                // Observed rejection at position `a`: pull down `a` and decay
                // deeper unobserved tail positions toward the prior so a
                // code->prose regime shift adapts immediately.
                alpha[a] = Self.decay * alpha[a]
                beta[a] = Self.decay * beta[a] + 1.0
                if a + 1 < Self.maximumDepth {
                    for tail in (a + 1) ..< Self.maximumDepth {
                        alpha[tail] *= Self.decay
                        beta[tail] *= Self.decay
                    }
                }
            } else if a == k, k < Self.maximumDepth {
                // Full acceptance at depth `k`: bounded optimistic evidence
                // for the frontier position `k` so high-acceptance prompts ramp
                // up smoothly (`3 -> 4 -> 5 -> 6 -> 7`) within 1-2 rounds/step.
                alpha[k] = Self.decay * alpha[k] + 1.0
                beta[k] = Self.decay * beta[k]
            }
        }
    }

    @inline(__always)
    func probability(at position: Int, priorStrength: Double) -> Double {
        guard position >= 0 && position < Self.maximumDepth else { return 0 }
        let priorA = Self.priorMeans[position] * priorStrength
        let total = priorStrength + alpha[position] + beta[position]
        guard total > 0 else { return Self.priorMeans[position] }
        return (priorA + alpha[position]) / total
    }

    /// Maximize `E[committed(k)] / cost(k)` over `k in lower...upper` where
    /// `upper = min(maximumDepth, offeredDepth, verificationLimit, minRemaining - 1)`
    /// and `lower = min(max(1, minDepth), upper)`.
    static func selectDepth(
        states: [CBv2MTPFastAdaptiveRequestState],
        offeredDepth: Int,
        minDepth: Int = CBv2MTPFastAdaptiveConfig.minDepth,
        remainingTokens: [Int],
        verificationLimit: Int,
        costCurve: [Double] = CBv2MTPFastAdaptiveConfig.costCurve,
        priorStrength: Double = CBv2MTPFastAdaptiveConfig.priorStrength
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0, !states.isEmpty,
            states.count == remainingTokens.count,
            let shortestRemaining = remainingTokens.min(), shortestRemaining > 1
        else { return 0 }

        let upper = min(
            maximumDepth,
            min(offeredDepth, min(verificationLimit, min(shortestRemaining - 1, costCurve.count))))
        guard upper >= 1 else { return 0 }
        let lower = min(max(1, minDepth), upper)
        if lower == upper { return lower }

        let rowCount = states.count
        var reach = [Double](repeating: 1.0, count: rowCount)
        var expected = Double(rowCount)
        var bestDepth = lower
        var bestScore = -1.0

        for k in 1 ... upper {
            let pos = k - 1
            for row in 0 ..< rowCount {
                reach[row] *= states[row].probability(at: pos, priorStrength: priorStrength)
                expected += reach[row]
            }
            if k >= lower {
                let cost = costCurve[pos]
                guard cost.isFinite, cost > 0 else { break }
                let score = expected / cost
                if score > bestScore {
                    bestScore = score
                    bestDepth = k
                }
            }
        }
        return bestDepth
    }

    /// Single-row per-round confidence-gated depth selection: maximizes
    /// `E[committed(k) | rawProbs] / cost(k)` over `k in lower...upper` using
    /// DSpark's exact top-K softmax probabilities calibrated by online `kappa`
    /// and blended lightly with the Beta-EWMA positional prior.
    func selectDepthWithConfidence(
        rawProbs: [Float],
        offeredDepth: Int,
        minDepth: Int = CBv2MTPFastAdaptiveConfig.confidenceMinDepth,
        remainingTokens: Int,
        verificationLimit: Int,
        costCurve: [Double] = CBv2MTPFastAdaptiveConfig.costCurve,
        priorStrength: Double = CBv2MTPFastAdaptiveConfig.priorStrength
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0, remainingTokens > 1 else { return 0 }
        let upper = min(
            Self.maximumDepth,
            min(
                offeredDepth,
                min(verificationLimit, min(remainingTokens - 1, min(costCurve.count, rawProbs.count)))))
        guard upper >= 1 else { return 0 }
        let lower = min(max(1, minDepth), upper)
        if lower == upper { return lower }

        let gamma = CBv2MTPFastAdaptiveConfig.confidenceGamma
        let priorBlend = CBv2MTPFastAdaptiveConfig.confidencePriorBlend
        let confWeight = 1.0 - priorBlend
        let zeroCost = CBv2MTPFastAdaptiveConfig.confidenceZeroCost
        let kappa = min(max(calObsNum / max(calObsDen, 1e-6), 0.45), 1.15)

        var reach = 1.0
        var expected = 1.0
        var bestDepth = zeroCost > 0 ? 0 : lower
        var bestScore = zeroCost > 0 ? (1.0 / zeroCost) : -1.0

        for k in 1 ... upper {
            let pos = k - 1
            let pRaw = min(max(Double(rawProbs[pos]), 0.01), 0.995)
            let pShaped = gamma == 1.0 ? pRaw : pow(pRaw, gamma)
            let pConf = min(max(pShaped * kappa, 0.01), 0.995)
            let pPrior = probability(at: pos, priorStrength: priorStrength)
            let p = confWeight * pConf + priorBlend * pPrior
            reach *= p
            expected += reach
            if k >= lower {
                let cost = costCurve[pos]
                guard cost.isFinite, cost > 0 else { break }
                let score = expected / cost
                if score > bestScore {
                    bestScore = score
                    bestDepth = k
                }
            }
        }
        return bestDepth
    }

    /// Single-row zero-allocation fast path of `selectDepth`.
    func selectDepthSingleRow(
        offeredDepth: Int,
        minDepth: Int = CBv2MTPFastAdaptiveConfig.minDepth,
        remainingTokens: Int,
        verificationLimit: Int,
        costCurve: [Double] = CBv2MTPFastAdaptiveConfig.costCurve,
        priorStrength: Double = CBv2MTPFastAdaptiveConfig.priorStrength
    ) -> Int {
        guard offeredDepth > 0, verificationLimit > 0, remainingTokens > 1 else { return 0 }
        let upper = min(
            Self.maximumDepth,
            min(offeredDepth, min(verificationLimit, min(remainingTokens - 1, costCurve.count))))
        guard upper >= 1 else { return 0 }
        let lower = min(max(1, minDepth), upper)
        if lower == upper { return lower }

        var reach = 1.0
        var expected = 1.0
        var bestDepth = lower
        var bestScore = -1.0

        for k in 1 ... upper {
            let pos = k - 1
            reach *= probability(at: pos, priorStrength: priorStrength)
            expected += reach
            if k >= lower {
                let cost = costCurve[pos]
                guard cost.isFinite, cost > 0 else { break }
                let score = expected / cost
                if score > bestScore {
                    bestScore = score
                    bestDepth = k
                }
            }
        }
        return bestDepth
    }
}
