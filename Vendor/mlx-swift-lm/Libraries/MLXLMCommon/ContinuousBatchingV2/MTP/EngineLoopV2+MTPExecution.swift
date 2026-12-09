// Derived from submission 000e11c2-83bd-4beb-b8d7-83ff5fee56c9's EngineLoopV2+MTPExecution.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
// EngineLoopV2+MTPExecution.swift
//
// MTP row classification and lazy MLX graph construction.

import Foundation
import MLX
import MLXFast

/// Fuses non-finite target invalidation (`flags[j] != 0 ? -1 : targets[j]`) and
/// `[drafts, targets]` concatenation into one op so the acceptance packet rides
/// the final target command buffer instead of splitting a tiny trailing CB.
private let cbv2MTPAcceptancePacketKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_acceptance_packet",
    inputNames: ["drafts", "targets", "flags"],
    outputNames: ["packet"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint d = uint(drafts_shape[0]) * uint(drafts_shape[1]);
        const uint t = uint(targets_shape[0]);
        if (i < d) {
            packet[i] = drafts[i];
        } else if (i < d + t) {
            const uint j = i - d;
            packet[i] = flags[j] != 0 ? -1 : targets[j];
        }
        """)

/// The impossible proposal is acceptance-only; the actual draft tensor is unchanged.
private let cbv2MTPRowLimitedPacketKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_row_limited_packet",
    inputNames: ["drafts", "targets", "flags", "rowLimit"],
    outputNames: ["packet"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint d = uint(drafts_shape[0]) * uint(drafts_shape[1]);
        const uint t = uint(targets_shape[0]);
        if (i < d) {
            const int limit = max(rowLimit[0], 1);
            packet[i] = int(i) + 1 >= limit ? -2 : drafts[i];
        } else if (i < d + t) {
            const uint j = i - d;
            packet[i] = flags[j] != 0 ? -1 : targets[j];
        }
        """)

private let cbv2MTPRowLimitedSiblingPacketKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_row_limited_sib_packet",
    inputNames: ["drafts", "targets", "flags", "rowLimit", "sibFlag"],
    outputNames: ["packet"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint d = uint(drafts_shape[0]) * uint(drafts_shape[1]);
        const uint t = uint(targets_shape[0]);
        if (i < d) {
            const int limit = max(rowLimit[0], 1);
            packet[i] = int(i) + 1 >= limit ? -2 : drafts[i];
        } else if (i < d + t) {
            const uint j = i - d;
            packet[i] = flags[j] != 0 ? -1 : targets[j];
        } else if (i == d + t) {
            packet[i] = sibFlag[0];
        }
        """)

private let cbv2MTPRowLimitedDraftsKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_row_limited_drafts", inputNames: ["drafts", "rowLimit"],
    outputNames: ["out"], source: """
        const uint i = thread_position_in_grid.x;
        const int limit = max(rowLimit[0], 1);
        out[i] = int(i) + 1 >= limit ? -2 : drafts[i];
        """)

private let cbv2MTPSkipDoubleSubmitEnabled: Bool = {
    guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_SKIP_DOUBLE_SUBMIT"]
    else { return true }
    return !["0", "false", "no", "off"].contains(
        raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
}()

/// A batch-1 drafter round's P1 inputs (`CBv2MTPP1`): the lookup proposal it arbitrated against (nil when it
/// did not), whether the lookup replaced the draft outright, and the drafter's own outputs for the census.
struct CBv2MTPP1Round {
    var arbitratedLookup: [Int]? = nil
    var lookupReplaced = false
    var drafterIDs: MLXArray? = nil
    var rowCount: MLXArray? = nil
    var probabilities: [MLXArray] = []
}

struct CBv2MTPRowWork {
    let rec: CBv2ScheduledRequest
    let start: Int
    let count: Int
    let samples: Bool
    let isDecode: Bool
    let isSeed: Bool
    /// Non-nil for verify rows: the consumed carry.
    let carry: CBv2MTPCarry?
    /// Verify-produced carry transition that must prime assistant history
    /// before this target-only row processes the carry token.
    let historyCarry: CBv2MTPCarry?
}

struct CBv2MTPGraphBuild {
    let sampledRows: [CBv2RequestID]
    let sampledTokens: MLXArray?
    /// `sampledTokens` plus their non-finite flags (`CBv2NonFiniteLogits`).
    let sampledReadback: MLXArray?
    /// Non-sampling prefill handles retained by the in-flight step.
    let prefillEvalTargets: [MLXArray]
    let asyncEvalTargets: [MLXArray]
    let diagnostics: [CBv2LogitDiagnosticPacket]
    let logprobSegments: [CBv2StepLogprobs]
    let verify: CBv2MTPRoundInFlight.Verify?
    let seedRows: [(id: CBv2RequestID, decodeIndex: Int)]
    let seedHidden: MLXArray?
    let seedPolicyTopTwoValues: MLXArray?
    let recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation]
    let committedObservationRows: [CBv2MTPRoundInFlight.CommittedObservationRow]
    /// The observed token and hidden arrays (and carries), all evaluation
    /// targets of this step.
    let committedObservationArrays: [MLXArray]
    let prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)]
    let prefillCarryTopTwoValues: MLXArray?
}

extension EngineLoopV2 {

    /// Record only the assignments the scheduler demoted. Known capacity
    /// reasons retain their provenance; an unclassified width mismatch means
    /// the reservation changed after MTP planning and is one step-level race.
    func mtpRecordSchedulerDemotions(_ plan: CBv2StepPlan) {
        guard let mtp else { return }
        var sawReservationRace = false
        for assignment in plan.assignments {
            guard let k = mtp.roundMark(for: assignment.id),
                assignment.numTokens != 1 + k
            else { continue }
            switch plan.speculationFallbacks[assignment.id] {
            case .tokenBudget: mtp.recordSkip("token_budget")
            case .kvHeadroom: mtp.recordSkip("kv_headroom")
            case nil: sawReservationRace = true
            }
        }
        if sawReservationRace {
            mtp.recordControllerFallback("step_reservation_race")
        }
    }

    func mtpPrepareRoundWork(
        _ plan: CBv2StepPlan,
        driver mtp: CBv2MTPRoundDriver,
        demoteAllRounds: Bool,
        launchNanos: UInt64
    ) -> [CBv2MTPRowWork] {
        if demoteAllRounds { mtp.discardPrelaunchedDraft() }
        // Native page growth evaluates real buffers. Resolve it BEFORE the
        // metadata commit, then classify only successful rows under that lock.
        var preparedNativeRows: Set<CBv2RequestID>?
        if (backend as? PagedKVBackend)?.nativeModelBinding != nil {
            var ready = Set<CBv2RequestID>()
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id) else { continue }
                rec.stampAdmission(launchNanos: launchNanos)
                if ensureKVState(rec) != nil { ready.insert(id) }
            }
            preparedNativeRows = ready
        }
        if let tracking = nativeShutdownState { guard tracking.beginCommit() else { return [] } }
        defer { nativeShutdownState?.endCommit() }
        var work: [CBv2MTPRowWork] = []
        work.reserveCapacity(plan.assignments.count)

        for (id, assignedTokens) in plan.assignments {
            if let preparedNativeRows, !preparedNativeRows.contains(id) { continue }
            guard let rec = scheduler.record(for: id) else { continue }
            mtp.registerTargetOnlyMedia(rec.request)
            // Admission stamp BEFORE `ensureKVState`, mirroring
            // `executeMixed`: a capacity-requeued row is then already
            // stamped, so its next waiting→running crossing counts as a
            // re-admission on both launch paths (same `readmissions`).
            rec.stampAdmission(launchNanos: launchNanos)
            guard CBv2StepProfiler.time("v2.mtp.prepare.kv", { ensureKVState(rec) }) != nil
            else { continue }
            var count = assignedTokens
            var preserveHistorySeed = false

            if let k = mtp.roundMark(for: id) {
                if demoteAllRounds {
                    if count == 1 + k { scheduler.rollbackComputed(id: id, tokens: k) }
                    count = 1
                    if mtp.tracksPersistentHistory {
                        preserveHistorySeed = true
                    } else {
                        mtp.invalidateCarry(id)
                    }
                } else if count == 1 + k, let carry = mtp.consumeCarry(for: id) {
                    work.append(
                        CBv2MTPRowWork(
                            rec: rec, start: rec.numComputedTokens - count, count: count,
                            samples: true, isDecode: false, isSeed: false,
                            carry: carry, historyCarry: nil))
                    continue
                } else if count == 1 + k {
                    // A marked assignment without a consumable carry demotes
                    // exactly like the scheduler's headroom retry.
                    scheduler.rollbackComputed(id: id, tokens: k)
                    count = 1
                    preserveHistorySeed = mtp.tracksPersistentHistory
                }
            }

            // Mirror executeMixed's row classification. MTP decode-shaped
            // work stays eager; final-token image spans remain prefill work.
            let start = rec.numComputedTokens - count
            let samples = rec.numComputedTokens == rec.effectiveTokenCount
            let finalTokenIsImageSpan =
                multimodalByID[id]?.containsSpan(at: rec.tokens.count - 1) ?? false
            let isDecode =
                count == 1 && samples && start == rec.tokens.count - 1 && !finalTokenIsImageSpan
            work.append(
                CBv2MTPRowWork(
                    rec: rec, start: start, count: count, samples: samples,
                    isDecode: isDecode,
                    isSeed:
                        isDecode && (mtp.isSeedMarked(id) || preserveHistorySeed),
                    carry: nil,
                    historyCarry: mtp.pendingHistoryCarry(for: id)))
        }
        return work
    }

    func mtpBuildRoundGraph(
        _ work: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver, launchNanos: UInt64
    ) throws -> CBv2MTPGraphBuild {
        var cacheInnerState: [MLXArray] = []
        var logprobSegments: [CBv2StepLogprobs] = []
        var diagnostics: [CBv2LogitDiagnosticPacket] = []

        // Plain and seed rows share one eager [B, 1] target batch. Seed rows
        // retain the pre-norm hidden; logits remain identical to plain eager.
        let singleVerify = work.count == 1 && work[0].carry != nil
        let decodeRows: [CBv2MTPRowWork] = singleVerify ? [] : work.filter(\.isDecode)
        var decodeSampled: MLXArray?
        var decodeNonFinite: MLXArray?
        var seedRows: [(id: CBv2RequestID, decodeIndex: Int)] = []
        var seedHidden: MLXArray?
        var seedPolicyTopTwoValues: MLXArray?
        var recurrentEvaluations: [CBv2RequestID: CBv2RecurrentStateEvaluation] = [:]
        var committedObservationRows: [CBv2MTPRoundInFlight.CommittedObservationRow] = []
        var committedObservationEvalTargets: [MLXArray] = []
        var observationsTransferred = false
        defer {
            if !observationsTransferred {
                // Keep detached owners alive until the engine fences already
                // submitted work, then retires the failed cohort explicitly.
                _ = nativeCommit {
                    for observation in committedObservationRows {
                        mtp.restoreAssistantState(observation.assistantState, for: observation.id)
                    }
                }
            }
        }

        @discardableResult
        func observeCommittedTarget(
            row: CBv2MTPRowWork, tokens: MLXArray, hidden: MLXArray
        ) throws -> Bool {
            guard
                let state = try mtpTakeHistoryState(
                    for: row.rec, range: row.start ..< row.start + row.count)
            else { return false }
            retainNativeWork([], owners: [state])
            let observationDrafter = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
            func retainObservationFence() {
                if let observationDrafter {
                    let targets = observationDrafter.evaluationTargets(for: state)
                    if !targets.isEmpty {
                        committedObservationEvalTargets.append(contentsOf: targets)
                    }
                }
            }
            if let carry = row.historyCarry {
                mtp.observeCommittedTarget(
                    id: row.rec.id,
                    observation: CBv2MTPCommittedTargetObservation(
                        tokens: MLXArray([Int32(carry.token)]).reshaped([1, 1]),
                        hidden: carry.hidden),
                    detachedState: state)
                retainObservationFence()
                committedObservationEvalTargets.append(carry.hidden)
            }
            mtp.observeCommittedTarget(
                id: row.rec.id,
                observation: CBv2MTPCommittedTargetObservation(
                    tokens: tokens, hidden: hidden),
                detachedState: state)
            retainObservationFence()
            committedObservationRows.append(
                .init(id: row.rec.id, assistantState: state))
            // Both arrays are evaluated with this step, so history's views of
            // them drop the step's Metal event at finalize.
            committedObservationEvalTargets.append(contentsOf: [tokens, hidden])
            return true
        }
        if !decodeRows.isEmpty {
            let inputs = MLXArray(decodeRows.map { Int32($0.rec.tokens[$0.start]) })
                .reshaped([decodeRows.count, 1])
            var caches = eagerCaches(rowStates: decodeRows.map { kvStates[$0.rec.id]! })
            let diagnosticOffsets =
                logitDiagnostic == nil
                ? nil
                : decodeRows.map {
                    Self.positionOffset(kvStates[$0.rec.id]!)
                }
            var diagnosticTopTwo: (ids: MLXArray, values: MLXArray)?
            let logits: MLXArray
            let hidden: MLXArray?
            // Real hidden rows only. In the opt-in mixed path media uses the
            // ordinary target forward, then logits return to ORIGINAL sampler
            // row order. No zero/duplicate media hidden-state placeholders.
            let hiddenSourceIndices = decodeRows.indices.filter {
                !mtp.requiresTargetOnlyMedia(decodeRows[$0].rec.request)
            }
            let hiddenIndex = Dictionary(
                uniqueKeysWithValues:
                    hiddenSourceIndices.enumerated().map { ($0.element, $0.offset) })
            let recurrentTarget = (mtp.model as? any CBv2RecurrentMTPSteppableModel).flatMap {
                $0.recurrentStateSpec == nil ? nil : $0
            }
            if hiddenSourceIndices.count != decodeRows.count {
                var rowLogits = [MLXArray?](repeating: nil, count: decodeRows.count)
                if !hiddenSourceIndices.isEmpty {
                    let rows = hiddenSourceIndices.map { decodeRows[$0] }
                    let selected = inputs[MLXArray(hiddenSourceIndices.map(Int32.init))]
                    let groupCaches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
                    let output: (logits: MLXArray, lastHidden: MLXArray)
                    if let recurrentTarget {
                        output = try mtpRecurrentForwardWithHidden(
                            rows: rows, tokens: selected, caches: groupCaches,
                            model: recurrentTarget, cacheInnerState: &cacheInnerState,
                            recurrentEvaluations: &recurrentEvaluations)
                    } else {
                        output = try checkedModelForward(phase: Self.mtpDecodePhase(rows)) {
                            mtp.model.forwardWithHidden(tokens: selected, caches: groupCaches)
                        }
                    }
                    hidden = output.lastHidden
                    for (index, source) in hiddenSourceIndices.enumerated() {
                        rowLogits[source] = output.logits[index ..< index + 1, 0..., 0...]
                    }
                    cacheInnerState.append(contentsOf: eagerCacheInnerState(groupCaches))
                } else {
                    hidden = nil
                }
                let mediaIndices = decodeRows.indices.filter { hiddenIndex[$0] == nil }
                let rows = mediaIndices.map { decodeRows[$0] }
                let selected = inputs[MLXArray(mediaIndices.map(Int32.init))]
                let groupCaches = eagerCaches(rowStates: rows.map { kvStates[$0.rec.id]! })
                let output =
                    recurrentTarget == nil
                    ? try checkedModelForward(phase: Self.mtpDecodePhase(rows)) {
                        model.forward(tokens: selected, caches: groupCaches)
                    }
                    : try mtpRecurrentTargetOnlyDecode(
                        rows: rows, tokens: selected, caches: groupCaches,
                        cacheInnerState: &cacheInnerState,
                        recurrentEvaluations: &recurrentEvaluations)
                for (index, source) in mediaIndices.enumerated() {
                    rowLogits[source] = output[index ..< index + 1, 0..., 0...]
                }
                cacheInnerState.append(contentsOf: eagerCacheInnerState(groupCaches))
                let ordered = rowLogits.map { value -> MLXArray in
                    guard let value else {
                        preconditionFailure("missing target-only media sampler row")
                    }
                    return value
                }
                logits = ordered.count == 1 ? ordered[0] : concatenated(ordered, axis: 0)
                // Providers may vend different views per call. Rebind the full
                // cohort only after retaining both groups' actual state roots.
                caches = eagerCaches(rowStates: decodeRows.map { kvStates[$0.rec.id]! })
            } else if let recurrentTarget {
                let output = try mtpRecurrentForwardWithHidden(
                    rows: decodeRows, tokens: inputs, caches: caches, model: recurrentTarget,
                    cacheInnerState: &cacheInnerState,
                    recurrentEvaluations: &recurrentEvaluations)
                logits = output.logits
                hidden = output.lastHidden
            } else {
                let output = try checkedModelForward(phase: Self.mtpDecodePhase(decodeRows)) {
                    mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                }
                logits = output.logits
                hidden = output.lastHidden
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if let capture = prefillFrontierCapture() {
                for (index, row) in decodeRows.enumerated()
                where row.start < row.rec.request.promptTokens.count {
                    capture(row.rec.id, logits[index, -1])
                }
            }
            let lastLogits = logits[0..., -1, 0...]
            // Flag the model's logits before a host sampler can mask them in place.
            decodeNonFinite = CBv2NonFiniteLogits.flags(lastLogits)
            decodeSampled = sampler.sample(
                logits: lastLogits,
                params: decodeRows.map(\.rec.request.sampling),
                requestIDs: decodeRows.map(\.rec.id),
                stepIndex: stepCount,
                pendingSampledTokens: nil,
                rowContext: { decodeRows.map { Self.samplerRow($0.rec) } })
            if let stepLogprobs = sampler.takeStepLogprobs() {
                logprobSegments.append(stepLogprobs)
            }
            for (index, row) in decodeRows.enumerated() where row.isSeed {
                guard let source = hiddenIndex[index] else {
                    preconditionFailure("target-only media was incorrectly seed-marked")
                }
                seedRows.append((id: row.rec.id, decodeIndex: source))
            }
            if !seedRows.isEmpty { seedHidden = hidden }
            // The policy margin informs only a round that this plan's rows
            // could run; a batch-gated seed keeps its carry margin-free.
            if mtp.usesMarginalPolicy, !seedRows.isEmpty,
                mtp.planCanSpeculate || !mtpFeedsHistoryFromOrdinaryDecode
            {
                guard let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding else {
                    preconditionFailure("CBv2 adaptive seed target lacks top-two provider")
                }
                let vocabulary = logits.dim(-1)
                let topTwo = provider.cbv2MTPTopTwo(
                    logits.reshaped([1, decodeRows.count, vocabulary]))
                if logitDiagnostic != nil {
                    diagnosticTopTwo = (
                        topTwo.ids.reshaped([decodeRows.count, 2]),
                        topTwo.values.reshaped([decodeRows.count, 2])
                    )
                }
                let values = topTwo.values.reshaped([decodeRows.count, 1, 2]).asType(.float32)
                seedPolicyTopTwoValues =
                    hiddenSourceIndices.count == decodeRows.count
                    ? values : values[MLXArray(hiddenSourceIndices.map(Int32.init))]
            }
            if let diagnosticOffsets, let diagnostic = logitDiagnostic {
                for (index, row) in decodeRows.enumerated()
                where row.rec.id.raw == diagnostic.configuration.requestID
                    && row.rec.generatedTokenCount == diagnostic.configuration.outputIndex
                {
                    let retainedTopTwo = diagnosticTopTwo.map {
                        (ids: $0.ids[index], values: $0.values[index])
                    }
                    if let packet = makeLogitDiagnostic(
                        logits: logits[index, -1], requestID: row.rec.id,
                        outputIndex: row.rec.generatedTokenCount,
                        phase: row.start < row.rec.request.promptTokens.count
                            ? "prefill"
                            : row.isSeed ? "seed" : "plain",
                        batchIndex: index, batchSize: decodeRows.count,
                        seedToken: row.rec.tokens[row.start], cacheOffset: diagnosticOffsets[index],
                        policyTopTwo: retainedTopTwo)
                    {
                        diagnostics.append(packet)
                    }
                }
            }
            for (index, row) in decodeRows.enumerated() {
                guard let hidden, let source = hiddenIndex[index] else { continue }
                try observeCommittedTarget(
                    row: row,
                    tokens: inputs[index ..< index + 1, 0...],
                    hidden: hidden[source ..< source + 1, 0..., 0...])
            }
        }

        // Chunked prefills remain per-request [1, chunk], matching executeMixed.
        var prefillSampled: [CBv2RequestID: MLXArray] = [:]
        var prefillNonFinite: [CBv2RequestID: MLXArray] = [:]
        var prefillEvalTargets: [MLXArray] = []
        let recurrentPrefill =
            (model as? any CBv2RecurrentSteppableModel)?.recurrentStateSpec != nil
        var prefillCarries: [(id: CBv2RequestID, hidden: MLXArray)] = []
        var prefillCarryTopTwo: [MLXArray] = []
        // A prompt finishing with no other row decoding decodes alone next
        // plan, where its first round's depth policy reads this margin.
        let prefillCarryMargins =
            !singleVerify && mtp.usesMarginalPolicy && decodeRows.isEmpty
            && work.filter { !$0.isDecode && $0.samples }.count == 1
        for row in work where !singleVerify && !row.isDecode && row.carry == nil {
            let rec = row.rec
            let slice = rec.tokens[row.start ..< row.start + row.count]
            let inputs = MLXArray(slice.map(Int32.init)).reshaped([1, row.count])
            let caches = eagerCaches(rowStates: [kvStates[rec.id]!])
            let diagnosticOffset =
                logitDiagnostic == nil ? 0 : Self.positionOffset(kvStates[rec.id]!)
            let requirement: CBv2PrefillRequirement =
                row.samples ? .lastPositionLogits : .evaluationOnly
            let output: MLXArray
            var observedHidden: MLXArray?
            // ONE `multimodalByID` lookup per prefill row; the span test
            // iterates spans without allocating and runs only for rows that
            // carry multimodal input. The row's prefill-chunk timing stamp
            // rides the same binding (mirrors `executeMixed`).
            let multimodal = multimodalByID[rec.id]
            let visionChunk = multimodal?.hasSpans(start: row.start, count: row.count) ?? false
            rec.stampPrefillChunkLaunch(
                tokens: row.count, packed: false, vision: visionChunk,
                stripe: !visionChunk && row.count > scheduler.config.prefillChunkSize,
                launchNanos: launchNanos)
            let certified: CBv2CertifiedTokenRequest? =
                row.samples && !visionChunk
                ? mtpPrefillCertifiedTokenRequest(
                    for: rec,
                    otherLogitReaders: prefillCarryMargins
                        && !mtp.requiresTargetOnlyMedia(rec.request))
                : nil
            if visionChunk, let multimodal {
                let forward = try multimodalChunkForward(
                    tokens: inputs, start: row.start, count: row.count,
                    id: rec.id, multimodal: multimodal, caches: caches,
                    requirement: requirement)
                output = forward.output
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.requiresTargetOnlyMedia(rec.request) {
                // Text chunks/tails of a media request are ordinary target
                // work too; they cannot start a partial assistant history.
                if recurrentPrefill {
                    // Exactly `executeMixed`'s recurrent prompt chunk.
                    let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try targetForward(
                            tokens: inputs, caches: caches, ids: [rec.id],
                            positionIds: rec.request.positionState?.promptSlice(
                                row.start ..< row.start + row.count),
                            requirement: requirement)
                    }
                    output = forward.logits
                    cacheInnerState.append(contentsOf: forward.innerState)
                    recurrentEvaluations.merge(forward.recurrent) { _, _ in
                        preconditionFailure("duplicate recurrent evaluation")
                    }
                } else {
                    output = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try prefillOutput(
                            tokens: inputs, inputEmbeddings: nil, caches: caches,
                            requirement: requirement)
                    }
                }
            } else if mtp.tracksPersistentHistory,
                let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
                recurrentModel.recurrentStateSpec != nil
            {
                guard let recurrentState = recurrentStates[rec.id] else {
                    preconditionFailure("CBv2 recurrent MTP prefill state missing")
                }
                let evaluation: CBv2RecurrentStateEvaluation
                do { evaluation = try recurrentState.bind() } catch {
                    preconditionFailure("CBv2 recurrent MTP prefill bind failed: \(error)")
                }
                let positions = rec.request.positionState?.promptSlice(
                    row.start ..< row.start + row.count)
                let forward = try withQwen4PositionScope(ids: [rec.id], positionIds: positions) {
                    try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                        try checkedModelForward(phase: .prefill) {
                            recurrentModel.forwardWithHiddenForPrefill(
                                tokens: inputs, caches: caches, recurrentState: [evaluation],
                                positionIds: positions, requirement: requirement)
                        }
                    }
                }
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                observedHidden = forward.lastHidden
                do {
                    cacheInnerState.append(contentsOf: try evaluation.evaluate())
                } catch {
                    preconditionFailure(
                        "CBv2 recurrent MTP prefill evaluation failed: \(error)")
                }
                recurrentEvaluations[rec.id] = evaluation
            } else if recurrentPrefill {
                let positions = rec.request.positionState?.promptSlice(
                    row.start ..< row.start + row.count)
                let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    try targetForward(
                        tokens: inputs, caches: caches, ids: [rec.id],
                        positionIds: positions, phase: .prefill)
                }
                output = narrowPrefillOutput(forward.logits, requirement: requirement)
                cacheInnerState.append(contentsOf: forward.innerState)
                recurrentEvaluations.merge(forward.recurrent) { _, _ in
                    preconditionFailure("duplicate recurrent evaluation")
                }
            } else if mtp.tracksPersistentHistory {
                let prefill = mtp.model as? any CBv2MTPPrefillSteppableModel
                let forward = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    try checkedModelForward(phase: .prefill) {
                        if let prefill {
                            return prefill.forwardWithHiddenForPrefill(
                                tokens: inputs, caches: caches, requirement: requirement)
                        }
                        return mtp.model.forwardWithHidden(tokens: inputs, caches: caches)
                    }
                }
                // The opt-in seam projects only the required rows already.
                // Legacy targets still return full [B,L,vocab] logits.
                output =
                    prefill == nil
                    ? narrowPrefillOutput(forward.logits, requirement: requirement)
                    : forward.logits
                observedHidden = forward.lastHidden
            } else {
                output = try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    try prefillOutput(
                        tokens: inputs, inputEmbeddings: nil, caches: caches,
                        requirement: requirement)
                }
            }
            if let observedHidden,
                try observeCommittedTarget(row: row, tokens: inputs, hidden: observedHidden),
                row.samples, mtpSeedsCarryFromPrefill, mtpHistoryEligible(rec)
            {
                // The final prompt row's hidden produced the first token: the
                // exact pair a seed step would otherwise recompute.
                let last = observedHidden.dim(1) - 1
                prefillCarries.append(
                    (id: rec.id, hidden: observedHidden[0..., last ..< last + 1, 0...]))
                if prefillCarryMargins,
                    let provider = mtp.model as? any CBv2MTPPolicyTopTwoProviding
                {
                    prefillCarryTopTwo.append(
                        provider.cbv2MTPTopTwo(output.reshaped([1, 1, output.dim(-1)]))
                            .values.asType(.float32))
                }
            }
            cacheInnerState.append(contentsOf: eagerCacheInnerState(caches))
            if row.samples {
                if let certified, let tokens = certified.tokens, let flags = certified.nonFinite {
                    prefillSampled[rec.id] = tokens
                    prefillNonFinite[rec.id] = flags
                    noteCertifiedStep(certified)
                    continue
                }
                if logitDiagnostic != nil,
                    let packet = makeLogitDiagnostic(
                        logits: output[0], requestID: rec.id, outputIndex: rec.generatedTokenCount,
                        phase: "prefill", batchIndex: 0, batchSize: 1,
                        seedToken: slice.last, cacheOffset: diagnosticOffset)
                {
                    diagnostics.append(packet)
                }
                if let capture = prefillFrontierCapture() {
                    capture(rec.id, output[0])
                }
                prefillNonFinite[rec.id] = CBv2NonFiniteLogits.flags(output)
                prefillSampled[rec.id] = sampler.sample(
                    logits: output,
                    params: [rec.request.sampling],
                    requestIDs: [rec.id],
                    stepIndex: stepCount,
                    pendingSampledTokens: nil,
                    rowContext: { [Self.samplerRow(rec)] })
                if let stepLogprobs = sampler.takeStepLogprobs() {
                    logprobSegments.append(stepLogprobs)
                }
            } else {
                prefillEvalTargets.append(output)
            }
        }

        try CBv2NativePagedMTPWork.current?.finishOrdinaryConstruction()
        let verifyRows = singleVerify ? work : work.filter { $0.carry != nil }
        if verifyRows.isEmpty { mtp.discardPrelaunchedDraft() }
        let verify = try mtpBuildVerifyGraph(
            verifyRows, driver: mtp, cacheInnerState: &cacheInnerState)

        // Plain sampled tokens stay in plan order. Verify rows are finalized
        // from the target-authoritative acceptance packet instead.
        var pieces: [MLXArray] = []
        var flagPieces: [MLXArray] = []
        var sampledRows: [CBv2RequestID] = []
        var decodeIndex = 0
        if !singleVerify {
            for row in work {
                if row.isDecode {
                    pieces.append(decodeSampled![decodeIndex ..< decodeIndex + 1])
                    flagPieces.append(decodeNonFinite![decodeIndex ..< decodeIndex + 1])
                    decodeIndex += 1
                    sampledRows.append(row.rec.id)
                } else if let sampled = prefillSampled[row.rec.id] {
                    pieces.append(sampled)
                    flagPieces.append(prefillNonFinite[row.rec.id]!)
                    sampledRows.append(row.rec.id)
                }
            }
        }
        let sampledTokens: MLXArray? =
            pieces.isEmpty ? nil : (pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0))
        let sampledReadback = sampledTokens.map {
            CBv2NonFiniteLogits.readback(
                tokens: $0,
                flags: flagPieces.count == 1 ? flagPieces[0] : concatenated(flagPieces, axis: 0))
        }

        if let verify { diagnostics.append(contentsOf: verify.diagnostics) }
        var asyncEvalTargets = prefillEvalTargets
        for packet in diagnostics { asyncEvalTargets.append(contentsOf: packet.evaluationTargets) }
        if let sampledTokens { asyncEvalTargets.append(sampledTokens) }
        if let sampledReadback { asyncEvalTargets.append(sampledReadback) }
        for segment in logprobSegments {
            asyncEvalTargets.append(contentsOf: segment.evalTargets)
        }
        if let verify {
            asyncEvalTargets.append(verify.acceptancePacket)
            asyncEvalTargets.append(verify.lastHidden)
            if let logits = verify.constraintLogits { asyncEvalTargets.append(logits) }
            if let logprobs = verify.logprobs {
                asyncEvalTargets.append(
                    contentsOf: [logprobs.chosen, logprobs.topValues, logprobs.topIndices])
            }
            if let shortlistIDs = verify.shortlistIDs {
                asyncEvalTargets.append(shortlistIDs)
            }
            if let policyTopTwoValues = verify.policyTopTwoValues {
                asyncEvalTargets.append(policyTopTwoValues)
            }
        }
        if let seedHidden { asyncEvalTargets.append(seedHidden) }
        if let seedPolicyTopTwoValues {
            asyncEvalTargets.append(seedPolicyTopTwoValues)
        }
        let prefillCarryTopTwoValues =
            prefillCarryTopTwo.isEmpty ? nil : concatenated(prefillCarryTopTwo, axis: 0)
        if let prefillCarryTopTwoValues { asyncEvalTargets.append(prefillCarryTopTwoValues) }
        asyncEvalTargets.append(contentsOf: committedObservationEvalTargets)
        if !cacheInnerState.isEmpty {
            asyncEvalTargets.append(contentsOf: cacheInnerState)
            offsetChainEvalSteps += 1
        }

        observationsTransferred = true
        return CBv2MTPGraphBuild(
            sampledRows: sampledRows,
            sampledTokens: sampledTokens,
            sampledReadback: sampledReadback,
            prefillEvalTargets: prefillEvalTargets,
            asyncEvalTargets: asyncEvalTargets,
            diagnostics: diagnostics,
            logprobSegments: logprobSegments,
            verify: verify,
            seedRows: seedRows,
            seedHidden: seedHidden,
            seedPolicyTopTwoValues: seedPolicyTopTwoValues,
            recurrentEvaluations: recurrentEvaluations,
            committedObservationRows: committedObservationRows,
            committedObservationArrays: committedObservationEvalTargets,
            prefillCarries: prefillCarries,
            prefillCarryTopTwoValues: prefillCarryTopTwoValues)
    }

    /// Detach (or create) the request's persistent assistant state for one
    /// committed target observation; nil when the row owns no history. A row
    /// temporarily in a protected span retains its history. Other ineligible
    /// rows only record a prompt `range` that can leave a prefix checkpoint.
    func mtpTakeHistoryState(
        for rec: CBv2ScheduledRequest, range: Range<Int>? = nil
    ) throws -> (any CBv2MTPRequestState)? {
        guard let mtp, mtp.tracksPersistentHistory,
            mtpHistoryEligible(rec)
                || range.map({ mtpRecordsPromptHistory(rec, range: $0) }) == true
        else { return nil }
        return try mtp.takeOrMakeAssistantState(
            for: rec.id,
            maximumSequenceLength: rec.request.promptTokens.count
                + max(rec.request.maxTokens, 1),
            historicalPrefixPromptTokens: rec.request.prefixCacheEnabled
                && completeCheckpointCapture?.codec.assistant
                    is any CBv2HistoricalMTPPrefixCheckpointCoding
                ? rec.request.promptTokens : nil)
    }

    /// `DARKBLOOM_INKLING2_PROMPT_LOOKUP=0` disables n-gram prompt-lookup drafting (default on).
    static let mtpPromptLookupEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_LOOKUP"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// `DARKBLOOM_INKLING2_PL_SKIP_DSPARK=0` keeps running DSpark on lookup hits (default on).
    static let mtpLookupSkipDSparkEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_SKIP_DSPARK"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// Legacy fixed-N override (`DARKBLOOM_INKLING2_LOOKUP_N`); respected when `PL_MIN_N`/`PL_MAX_N` are unset.
    static let mtpLookupMatch: Int? =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_LOOKUP_N"].flatMap(Int.init)
    /// Multi-N cascade bounds (`DARKBLOOM_INKLING2_PL_MIN_N` / `DARKBLOOM_INKLING2_PL_MAX_N`, default `4...16`).
    static let mtpLookupMinN: Int = {
        if let v = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_MIN_N"].flatMap(Int.init) {
            return max(0, v)
        }
        if ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_MAX_N"] == nil,
            let legacy = mtpLookupMatch
        {
            return max(0, legacy)
        }
        return 4
    }()
    static let mtpLookupMaxN: Int = {
        guard mtpLookupMinN > 0 else { return 0 }
        if let v = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_MAX_N"].flatMap(Int.init) {
            return max(mtpLookupMinN, v)
        }
        if ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_MIN_N"] == nil,
            let legacy = mtpLookupMatch
        {
            return max(mtpLookupMinN, legacy)
        }
        return max(mtpLookupMinN, 16)
    }()
    /// Optional extended lookup draft depth (`DARKBLOOM_INKLING2_PL_EXTEND_K` or `PL_MAX_K`,
    /// default `0` to preserve `f62c46a`'s W=3 fast path with zero `MAXP=4` MoE or overlap penalty).
    static let mtpLookupExtendK: Int = {
        let raw =
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_EXTEND_K"].flatMap(Int.init)
            ?? ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_MAX_K"].flatMap(Int.init)
            ?? 0
        guard raw > 0 else { return 0 }
        return min(raw, min(7, CBv2PagedSpeculation.maxSpeculativeSpan - 1))
    }()
    /// Minimum exact suffix match length to trigger extended lookup depth `PL_EXTEND_K` (default `8`).
    static let mtpLookupExtendMinN: Int = {
        let v = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_EXTEND_MIN_N"].flatMap(Int.init) ?? 8
        return max(3, v)
    }()
    /// `DARKBLOOM_INKLING2_SAM_LOOKUP=0` falls back to linear scan (default on: O(1) suffix index).
    static let mtpSAMLookupEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SAM_LOOKUP"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    nonisolated(unsafe) static let mtpLookupRowLimit = MLXArray([Int32(1 << 20)])

    /// One-pass longest match (`DARKBLOOM_INKLING2_PL_SINGLE_PASS`, default on). `mtpPromptLookup` returns the
    /// cascade's proposal (the largest `n` in `minN...maxN` with an earlier occurrence, its newest occurrence)
    /// from one newest-first scan: at each earlier position holding the history's last token it extends the
    /// match backwards up to `maxN`, keeping the first (newest) position of the longest match, and stops as soon
    /// as a match reaches the cap. The cascade scans the history once per `n`; this scans it once. `0` runs the
    /// cascade loop.
    static let mtpLookupSinglePass: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_SINGLE_PASS"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// O(1) recency-indexed suffix lookup (`CBv2PromptSuffixStore`, up to 16-gram longest match)
    /// with fallback to multi-N recency-first scan when `SAM_LOOKUP=0` or `minN < 3`.
    static func mtpPromptLookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int = mtpLookupMinN, maxN: Int = mtpLookupMaxN,
        requestID: UInt64? = nil
    ) -> [Int]? {
        guard mtpPromptLookupEnabled, minK > 0, maxK >= minK, minN > 0, maxN >= minN else {
            return nil
        }
        if mtpSAMLookupEnabled, minN >= 8, let rid = requestID {
            return CBv2PromptSuffixStore.shared.lookup(
                requestID: rid, confirmed: confirmed, carry: carry,
                minK: minK, maxK: maxK, minN: minN, maxN: maxN,
                extendMinN: mtpLookupExtendMinN)
        }
        let confirmedCount = confirmed.count
        let needsCarry = confirmed.last != carry
        let end = confirmedCount + (needsCarry ? 1 : 0)
        let hiN = min(maxN, end - minK - 1)
        guard hiN >= minN else { return nil }
        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }
            let lastTok = tokenAt(end - 1)
            if mtpLookupSinglePass {
                // An occurrence ending at `p` matches the history's last `m` tokens; the cascade's level `n`
                // takes the newest `p` with `m >= n`, so its answer is the newest `p` of the largest `m`
                // (capped at `hiN`). `p <= end - minK - 1` leaves at least `minK` tokens after it, as the
                // cascade's `start = end - n - minK` does.
                var bestN = 0
                var bestP = -1
                var p = end - minK - 1
                while p >= 0 {
                    if tokenAt(p) == lastTok {
                        var m = 1
                        while m < hiN && m <= p && tokenAt(p - m) == tokenAt(end - 1 - m) {
                            m += 1
                        }
                        if m > bestN {
                            bestN = m
                            bestP = p
                            if m == hiN { break }
                        }
                    }
                    p -= 1
                }
                guard bestN >= minN else { return nil }
                let avail = end - (bestP + 1)
                let take = (bestN >= 3 && maxK > minK && avail >= maxK) ? maxK : minK
                var out: [Int] = []
                out.reserveCapacity(take)
                for i in 0 ..< take {
                    out.append(tokenAt(bestP + 1 + i))
                }
                return out
            }
            for n in stride(from: hiN, through: minN, by: -1) {
                let firstTok = tokenAt(end - n)
                var start = end - n - minK
                while start >= 0 {
                    if tokenAt(start + n - 1) == lastTok && tokenAt(start) == firstTok {
                        var ok = true
                        if n > 2 {
                            var j = 1
                            while j < n - 1 {
                                if tokenAt(start + j) != tokenAt(end - n + j) {
                                    ok = false
                                    break
                                }
                                j += 1
                            }
                        }
                        if ok {
                            let avail = end - (start + n)
                            let take = (n >= mtpLookupExtendMinN && maxK > minK && avail >= maxK) ? maxK : minK
                            var out: [Int] = []
                            out.reserveCapacity(take)
                            for i in 0 ..< take {
                                out.append(tokenAt(start + n + i))
                            }
                            return out
                        }
                    }
                    start -= 1
                }
            }
            return nil
        }
    }

    static func mtpPromptLookup(_ confirmed: [Int], carry: Int, k: Int) -> [Int]? {
        mtpPromptLookup(confirmed, carry: carry, minK: k, maxK: k)
    }

    /// Length of the match `mtpPromptLookup(minK: k, maxK: k)` uses (0 when there is none): the same newest-first
    /// longest match, from one scan of the history.
    static func mtpPromptLookupMatchLength(_ confirmed: [Int], carry: Int, k: Int) -> Int {
        let minN = mtpLookupMinN, maxN = mtpLookupMaxN
        guard mtpPromptLookupEnabled, k > 0, minN > 0, maxN >= minN else { return 0 }
        let confirmedCount = confirmed.count
        let end = confirmedCount + (confirmed.last != carry ? 1 : 0)
        @inline(__always)
        func tokenAt(_ i: Int) -> Int {
            i < confirmedCount ? confirmed[i] : carry
        }
        let hiN = min(maxN, end - k - 1)
        guard hiN >= minN else { return 0 }
        let lastTok = tokenAt(end - 1)
        var bestN = 0
        var p = end - k - 1
        while p >= 0 {
            if tokenAt(p) == lastTok {
                var m = 1
                while m < hiN && m <= p && tokenAt(p - m) == tokenAt(end - 1 - m) {
                    m += 1
                }
                if m > bestN {
                    bestN = m
                    if m == hiN { break }
                }
            }
            p -= 1
        }
        return bestN >= minN ? bestN : 0
    }
    /// Shadow-gated prompt lookup (`DARKBLOOM_INKLING2_LOOKUP_GATE`, default `1`). The proposal is the cascade's
    /// (`mtpPromptLookup`, longest `n` first). Every round's proposal is checked against the tokens the round then
    /// commits, used or not (a shadow check), and the number of its leading tokens that were committed is kept.
    /// `1`: a proposal from a match of `mtpLookupMinN + 1` tokens is used when the last checked proposal had its
    /// first token committed; a proposal from a match of any other length (`mtpLookupMinN`, or `mtpLookupMinN + 2`
    /// and longer) is used only when the last checked proposal was committed in full.
    /// `2`: the request keeps discounted estimates (factor 0.95) of the tokens committed per round: for the lookup
    /// per match class (`n <= 3`, `4`, `5...7`, `>= 8`; every checked proposal, used or not) and for the drafter's
    /// own block (rounds that verified it). A proposal is used when its match is 8 tokens or longer, or when its
    /// class's estimate exceeds the drafter's by more than 0.2 tokens.
    /// Otherwise the round verifies the drafter's block. `0` keeps the plain rule (always used). The target
    /// verifies every proposed token either way.
    static let mtpLookupGateMode: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_LOOKUP_GATE"]?.lowercased() else {
            return 0
        }
        if ["0", "false", "off", "no"].contains(raw) { return 0 }
        return raw == "2" ? 2 : 1
    }()
    static let mtpLookupGate: Bool = mtpLookupGateMode != 0
    /// The gated lookup's last proposal (batch-1 rows): its request, the history length it was made at, its
    /// tokens, and how many leading tokens of the last checked proposal were committed (1 before any check).
    /// Read and written only on the engine loop's thread.
    private struct LookupShadow {
        var request: ObjectIdentifier? = nil
        var length = 0
        var proposal: [Int] = []
        var lastAccepted = 1
        /// Gate mode 2: the request's id (for the readback update), the pending proposal's match class and whether
        /// it was used, and the discounted sums and weights (prior: two rounds at the class's or the drafter's mean).
        var requestID: CBv2RequestID? = nil
        var proposalClass = 0
        var proposalUsed = false
        var lookupSum: [Double] = [2 * 1.05, 2 * 1.15, 2 * 1.30, 2 * 1.64]
        var lookupWeight: [Double] = [2, 2, 2, 2]
        var drafterSum = 2 * 1.25
        var drafterWeight = 2.0
    }
    nonisolated(unsafe) private static var lookupShadow = LookupShadow()

    /// `drafterCold` (P1 mode 4): the request's last drafter round committed no draft, so a match shorter than
    /// 8 tokens is also used.
    static func mtpGatedPromptLookup(
        _ confirmed: [Int], carry: Int, k: Int, request: ObjectIdentifier, drafterCold: Bool = false,
        requestID: CBv2RequestID? = nil
    ) -> [Int]? {
        let proposal = mtpPromptLookup(confirmed, carry: carry, minK: k, maxK: k, requestID: requestID?.raw)
        guard mtpLookupGate else { return proposal }
        let count = confirmed.count
        let end = count + (confirmed.last != carry ? 1 : 0)
        var shadow = lookupShadow
        // A new request (or a reused object address after a finish) never continues a longer history.
        if shadow.request != request || shadow.length > end { shadow = LookupShadow(request: request) }
        shadow.requestID = requestID
        if !shadow.proposal.isEmpty, shadow.length < end {
            var accepted = 0
            while accepted < shadow.proposal.count, shadow.length + accepted < end,
                (shadow.length + accepted < count ? confirmed[shadow.length + accepted] : carry)
                    == shadow.proposal[accepted]
            {
                accepted += 1
            }
            shadow.lastAccepted = accepted
            if mtpLookupGateMode == 2 {
                let c = shadow.proposalClass
                shadow.lookupSum[c] = 0.95 * shadow.lookupSum[c] + Double(accepted)
                shadow.lookupWeight[c] = 0.95 * shadow.lookupWeight[c] + 1
            }
            shadow.proposal = []
            shadow.proposalUsed = false
        }
        guard let proposal else {
            lookupShadow = shadow
            return nil
        }
        // The proposal's match length: the same newest-first longest match the cascade used.
        let n = mtpPromptLookupMatchLength(confirmed, carry: carry, k: k)
        let use: Bool
        if mtpLookupGateMode == 2 {
            let c = n <= 3 ? 0 : (n == 4 ? 1 : (n <= 7 ? 2 : 3))
            use = n >= 8
                || shadow.lookupSum[c] / shadow.lookupWeight[c] > shadow.drafterSum / shadow.drafterWeight + 0.2
            shadow.proposalClass = c
        } else {
            let ff5 = n == mtpLookupMinN + 1 ? shadow.lastAccepted > 0 : shadow.lastAccepted >= k
            use = ff5 || (drafterCold && n < 8)
            if use && !ff5 { CBv2StepProfiler.record("v2.mtp.p1.cold_lookup", seconds: 0) }
        }
        shadow.length = end
        shadow.proposal = proposal
        shadow.proposalUsed = use
        lookupShadow = shadow
        return use ? proposal : nil
    }

    /// Gate mode 2 at a batch-1 round's readback (`host` is its acceptance packet): a round that verified the
    /// drafter's own block (no lookup bypass, no lookup replacement, no P1 pick of the lookup) adds its accepted
    /// draft count to the request's drafter estimate. Host values only; engine-loop thread.
    func mtpAD8ObserveReadback(_ verify: CBv2MTPRoundInFlight.Verify, host: [Int32]) {
        let k = verify.k
        guard verify.rows.count == 1, k > 0, !verify.hasAcceptMask, host.count >= 2 * k + 1, !verify.skippedDrafter,
            Self.lookupShadow.requestID == verify.rows[0].id
        else { return }
        func isBlock(_ tokens: [Int]) -> Bool {
            tokens.count == k && (0 ..< k).allSatisfy { host[$0] == Int32(tokens[$0]) }
        }
        if let round = verify.p1 {
            if round.lookupReplaced { return }
            if let lookup = round.arbitratedLookup, isBlock(lookup) { return }
        } else if Self.lookupShadow.proposalUsed, isBlock(Self.lookupShadow.proposal) {
            return
        }
        var accepted = 0
        if verify.hasSiblingFlag, k == 2, host.count > 2 * k + 1, host[2 * k + 1] != 0 {
            // A sibling root-fork round: host[0] and host[1] are alternative roots; at most one is accepted.
            accepted = (host[k] == host[0] || host[k] == host[1]) ? 1 : 0
        } else {
            while accepted < k, host[k + accepted] == host[accepted] { accepted += 1 }
        }
        Self.lookupShadow.drafterSum = 0.95 * Self.lookupShadow.drafterSum + Double(accepted)
        Self.lookupShadow.drafterWeight = 0.95 * Self.lookupShadow.drafterWeight + 1
    }

    /// P1 exit: a request whose last round arbitrated, took the lookup and committed all of it. Its next round
    /// with a lookup match takes the record's bypass. Engine-loop thread only, as are the trackers below.
    nonisolated(unsafe) static var p1ExitRequest: CBv2RequestID?
    /// P1 mode 4: the last batch-1 round that ran the drafter, and how many drafted tokens it committed.
    nonisolated(unsafe) static var p1LastDrafterRound: (id: CBv2RequestID, committed: Int)?
    nonisolated(unsafe) private static var p1CensusRounds: [CBv2RequestID: Int] = [:]
    nonisolated(unsafe) private static var p1CensusFile: FileHandle?
    nonisolated(unsafe) private static var p1CensusOpened = false

    static func p1DrafterCold(_ id: CBv2RequestID) -> Bool {
        CBv2MTPP1.mode == 4 && p1LastDrafterRound.map { $0.id == id && $0.committed == 0 } == true
    }

    /// The device pick between a confirmed chained draft `[1, k]` and a lookup proposal (P1 modes 1-3, 5-6): the
    /// block's ids `[1, k]` and its row limit `[1]`, both int32 as the packet kernels take them. A lookup block
    /// gets the lookup row limit; a drafter block keeps the drafter's. Nil when the mode's signal is missing.
    static func p1Pick(
        drafted: MLXArray, drafterLimit: MLXArray, lookup: [Int], probabilities: [MLXArray], k: Int
    ) -> (ids: MLXArray, rowLimit: MLXArray, useLookup: MLXArray)? {
        let lookupIDs = MLXArray(lookup.map(Int32.init), [1, k])
        let useLookup: MLXArray
        if !CBv2MTPP1.usesProbability {
            useLookup = drafterLimit .< Int32(3)
        } else {
            guard let p1 = probabilities.first else { return nil }
            useLookup = p1 .< CBv2MTPP1.theta
            if CBv2MTPP1.mode == 3, k == 2 {
                // Per position: the first token is the lookup's when p1 < θ; the second is the lookup's when the
                // chosen first equals the lookup's and the drafter limited the round to two rows. Lookup
                // positions are live; a draft position keeps the drafter's limit.
                let l1 = lookupIDs[0..., 0], l2 = lookupIDs[0..., 1]
                let first = which(useLookup, l1, drafted[0..., 0])
                let lookupSecond = (first .== l1) .&& (drafterLimit .== Int32(2))
                let second = which(lookupSecond, l2, drafted[0..., 1])
                let rowLimit = which(
                    lookupSecond, mtpLookupRowLimit,
                    which(useLookup, maximum(drafterLimit, Int32(2)), drafterLimit))
                return (stacked([first, second], axis: 1), rowLimit, useLookup .|| lookupSecond)
            }
        }
        return (
            which(useLookup, lookupIDs, drafted), which(useLookup, mtpLookupRowLimit, drafterLimit), useLookup
        )
    }

    /// P1 bookkeeping at a batch-1 round's readback; `host` is its acceptance packet. Host values only, except
    /// the census, which reads the drafter's few device scalars (already evaluated with the round).
    func mtpP1ObserveReadback(_ verify: CBv2MTPRoundInFlight.Verify, host: [Int32]) {
        let k = verify.k
        guard verify.rows.count == 1, k > 0, !verify.hasAcceptMask, host.count >= 2 * k + 1 else { return }
        let id = verify.rows[0].id
        var accepted = 0
        while accepted < k, host[k + accepted] == host[accepted] { accepted += 1 }
        if !verify.skippedDrafter { Self.p1LastDrafterRound = (id, accepted) }
        var censusRound = 0
        if CBv2MTPP1.censusPath != nil {
            censusRound = Self.p1CensusRounds[id, default: 0]
            Self.p1CensusRounds[id] = censusRound + 1
        }
        guard let round = verify.p1 else {
            // A bypass round: the lookup block alone, no drafter outputs.
            if CBv2MTPP1.censusPath != nil, verify.skippedDrafter {
                Self.p1CensusWrite(
                    p1CensusLine(
                        id: id, round: censusRound, k: k, drafts: [], probabilities: [], rows: "null",
                        source: "bypass", accepted: accepted))
            }
            return
        }
        var source = round.lookupReplaced ? "lookup" : "drafter"
        if let lookup = round.arbitratedLookup, lookup.count == k {
            if (0 ..< k).allSatisfy({ host[$0] == Int32(lookup[$0]) }) {
                source = "lookup"
                CBv2StepProfiler.record("v2.mtp.p1.lookup", seconds: 0)
                if accepted == k {
                    Self.p1ExitRequest = id
                    CBv2StepProfiler.record("v2.mtp.p1.exit_armed", seconds: 0)
                }
            } else {
                CBv2StepProfiler.record("v2.mtp.p1.drafter", seconds: 0)
            }
        }
        guard CBv2MTPP1.censusPath != nil, let drafterIDs = round.drafterIDs else { return }
        let drafts = drafterIDs.asArray(Int32.self)
        if source == "drafter", let lookup = round.arbitratedLookup, lookup.count == k, host[0] == Int32(lookup[0]),
            drafts.first != host[0]
        {
            source = "mixed"
        }
        func real(_ value: Float) -> String { value.isFinite ? "\(value)" : "null" }
        let probabilities = round.probabilities.map { $0.asArray(Float.self).first.map(real) ?? "null" }
        let rows = round.rowCount.flatMap { $0.asArray(Int32.self).first }.map { "\($0)" } ?? "null"
        Self.p1CensusWrite(
            p1CensusLine(
                id: id, round: censusRound, k: k, drafts: drafts, probabilities: probabilities, rows: rows,
                source: source, accepted: accepted))
    }

    private func p1CensusLine(
        id: CBv2RequestID, round: Int, k: Int, drafts: [Int32], probabilities: [String], rows: String,
        source: String, accepted: Int
    ) -> String {
        let rec = scheduler.record(for: id)
        return "{\"req\":\(id.raw),\"round\":\(round),\"pos\":\(rec?.generatedTokenCount ?? -1)"
            + ",\"plen\":\(rec?.request.promptTokens.count ?? -1),\"k\":\(k)"
            + ",\"d\":[\(drafts.map { "\($0)" }.joined(separator: ","))]"
            + ",\"p\":[\(probabilities.joined(separator: ","))],\"rows\":\(rows)"
            + ",\"src\":\"\(source)\",\"acc\":\(accepted)}\n"
    }

    private static func p1CensusWrite(_ line: String) {
        if !p1CensusOpened, let path = CBv2MTPP1.censusPath {
            p1CensusOpened = true
            if !FileManager.default.fileExists(atPath: path) {
                _ = FileManager.default.createFile(atPath: path, contents: nil)
            }
            p1CensusFile = FileHandle(forWritingAtPath: path)
            _ = try? p1CensusFile?.seekToEnd()
            if p1CensusFile == nil {
                FileHandle.standardError.write(Data("P1 census: cannot open \(path)\n".utf8))
            }
        }
        // One unbuffered write per line.
        try? p1CensusFile?.write(contentsOf: Data(line.utf8))
    }

    /// Whether a row's block proposals may be coupled: a sampled row outside
    /// any grammar. The round must also use exact target-prefix acceptance
    /// (`mtpCoupledBlockSelection`), where the emitted token is the target's
    /// draw whatever is proposed.
    static func mtpCouplesProposals(
        _ params: CBv2SamplingParams, freeSpan: Bool, constrained: Bool
    ) -> Bool {
        params.temperature >= LogitsPipelineV2.greedyEpsilon && !freeSpan && !constrained
    }

    /// The round's coupled proposals, or nil to keep the drafter's own rule
    /// (coupling off, typical acceptance, no target-prefix verify, or no row
    /// that couples). Draft index j of row r is verified against the target's
    /// draw at output index `generatedTokenCount + j`, the verify path's own
    /// step base, so the race uses exactly that draw's noise. Rows that do
    /// not couple race as greedy rows: their argmax.
    func mtpCoupledBlockSelection(
        _ rows: [CBv2MTPRowWork], rowMetadata: [CBv2MTPRoundInFlight.VerifyRow],
        driver mtp: CBv2MTPRoundDriver
    ) -> CBv2MTPBlockProposalSelection? {
        guard mtp.config.coupledProposals, mtp.targetPrefixAcceptance,
            sampler.supportsMTPTargetPrefix, mtp.config.acceptance == .exact
        else { return nil }
        var params: [CBv2SamplingParams] = []
        params.reserveCapacity(rows.count)
        var anyCoupled = false
        for (index, row) in rows.enumerated() {
            var rowParams = row.rec.request.sampling
            if Self.mtpCouplesProposals(
                rowParams, freeSpan: rowMetadata[index].freeSpan != nil,
                constrained: row.rec.request.tokenConstraint != nil)
            {
                anyCoupled = true
            } else {
                rowParams.temperature = 0
            }
            params.append(rowParams)
        }
        guard anyCoupled else { return nil }
        let sampler = self.sampler
        let requestIDs = rows.map(\.rec.id)
        let bases = rows.map(\.rec.generatedTokenCount)
        return CBv2MTPBlockProposalSelection { logits, step in
            guard logits.ndim == 2, logits.dim(0) == requestIDs.count else { return nil }
            let n = logits.dim(0)
            return sampler.mtpCoupledDraftProposal(
                logits: logits.reshaped([n, 1, logits.dim(1)]), params: params,
                requestIDs: requestIDs, stepBases: bases.map { $0 + step }
            )?.reshaped([n])
        }
    }

    private func mtpPrefillCertifiedTokenRequest(
        for rec: CBv2ScheduledRequest, otherLogitReaders: Bool
    ) -> CBv2CertifiedTokenRequest? {
        guard CBv2CertifiedTokenRequest.enabled, !otherLogitReaders,
            logitDiagnostic == nil, prefillFrontierCapture() == nil,
            rec.request.tokenConstraint == nil, rec.request.sampling.topLogprobs == 0,
            rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            !CBv2MTPVerifyPenalties.appliesAny(rec.request.sampling),
            rec.request.sampling.logitBias.isEmpty,
            sampler is CBv2DefaultSampler || sampler is CBv2GreedySampler,
            let certifying = model as? any CBv2CertifiedTokenModel,
            certifying.cbv2SupportsCertifiedTokens
        else { return nil }
        return CBv2CertifiedTokenRequest(
            vocabularySize: certifying.cbv2CertifiedVocabularySize,
            greedy: [true], temperature: nil, noise: nil)
    }

    private func mtpBuildVerifyGraph(
        _ verifyRows: [CBv2MTPRowWork],
        driver mtp: CBv2MTPRoundDriver,
        cacheInnerState: inout [MLXArray]
    ) throws -> CBv2MTPRoundInFlight.Verify? {
        guard !verifyRows.isEmpty else { return nil }
        let draftStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        let k: Int
        if verifyRows.count == 1 {
            k = mtp.roundMark(for: verifyRows[0].rec.id)!
        } else {
            let depths = Set(verifyRows.compactMap { mtp.roundMark(for: $0.rec.id) })
            precondition(depths.count == 1, "CBv2 MTP: one plan must use one uniform depth")
            k = depths.first!
        }
        let batch = verifyRows.count
        var captures: [CBv2MTPRowCapture] = []
        var rowMetadata: [CBv2MTPRoundInFlight.VerifyRow] = []
        rowMetadata.reserveCapacity(batch)
        var assistantOwnersTransferred = false
        var bypassedAssistant = false
        var consumedPrelaunched: CBv2MTPPrelaunchedDraft?
        defer {
            if !assistantOwnersTransferred {
                if let prelaunched = consumedPrelaunched {
                    if !prelaunched.evalTargets.isEmpty { eval(prelaunched.evalTargets) }
                    if let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter {
                        for row in rowMetadata {
                            if let st = row.assistantState { stateful.discardRound(requestState: st) }
                        }
                    }
                } else if bypassedAssistant,
                    let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter
                {
                    for row in rowMetadata {
                        if let st = row.assistantState { stateful.discardRound(requestState: st) }
                    }
                }
                // Draft column zero may already be evaluating. Restore its
                // owner before unwinding; request retirement synchronizes and
                // calls releaseRequestState before returning capacity.
                _ = nativeCommit {
                    for row in rowMetadata {
                        if let state = row.assistantState {
                            mtp.restoreAssistantState(state, for: row.id)
                        }
                    }
                }
            }
        }
        var seedTokens: [Int32] = []
        seedTokens.reserveCapacity(batch)
        var carryHiddens: [MLXArray] = []
        carryHiddens.reserveCapacity(batch)
        // Each capture paired with the row it was gathered from, so
        // `mtpFreezeCaptures` can fence it against that row's own storage.
        var captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)] = []
        if mtp.captureLayers != nil && !mtp.usesRequestStatefulDrafter {
            captures.reserveCapacity(batch)
            captured.reserveCapacity(2 * batch)
        }

        for row in verifyRows {
            let state = kvStates[row.rec.id]!
            let carry = row.carry!
            let storageRows = state.compactMap { $0 }
            if let captureLayers = mtp.captureLayers, !mtp.usesRequestStatefulDrafter {
                // Capture before target verification writes the speculative
                // columns; paged storage is fenced below before those writes.
                let fullRow = state[captureLayers.full]!
                let slidingRow = state[captureLayers.sliding]!
                precondition(
                    fullRow.absoluteOffset == carry.kvOffset,
                    "CBv2 MTP: verify row anchor \(fullRow.absoluteOffset) != carry \(carry.kvOffset)"
                )
                let fullSnapshot = fullRow.snapshot()
                let slidingSnapshot = slidingRow.snapshot()
                captures.append(
                    CBv2MTPRowCapture(
                        fullKeys: fullSnapshot.keys,
                        fullValues: fullSnapshot.values,
                        slidingKeys: slidingSnapshot.keys,
                        slidingValues: slidingSnapshot.values,
                        slidingStart: slidingRow.absoluteOffset - slidingRow.retainedCount,
                        anchor: fullRow.absoluteOffset))
                captured.append((fullRow, fullSnapshot.keys, fullSnapshot.values))
                captured.append((slidingRow, slidingSnapshot.keys, slidingSnapshot.values))
            } else {
                precondition(
                    storageRows.allSatisfy { $0.absoluteOffset == carry.kvOffset },
                    "CBv2 request-stateful MTP target KV is not aligned with its carry")
            }
            rowMetadata.append(
                CBv2MTPRoundInFlight.VerifyRow(
                    id: row.rec.id, storageRows: storageRows,
                    assistantState:
                        mtp.usesRequestStatefulDrafter
                        ? mtp.takeAssistantState(for: row.rec.id) : nil,
                    freeSpan: mtpFreeSpan(row.rec)))
            if let assistantState = rowMetadata.last?.assistantState,
                mtp.drafter is any CBv2MTPRequestStatefulDrafter
            {
                retainNativeWork([], owners: [assistantState])
                try mtp.configureAssistantState(
                    assistantState, id: row.rec.id,
                    maximumSequenceLength: row.rec.request.promptTokens.count
                        + max(row.rec.request.maxTokens, 1))
            }
            seedTokens.append(Int32(carry.token))
            carryHiddens.append(carry.hidden)
        }

        let includesAssistantPrefill = rowMetadata.contains {
            $0.assistantState?.hasPendingPrefillForCostAccounting == true
        }
        if !captured.isEmpty { try mtpFreezeCaptures(captured) }
        let seedColumn = MLXArray(seedTokens, [batch, 1])
        var draftSteps: [MLXArray] = []
        var blockDraftIDs: MLXArray?
        var blockDraftColumns: [MLXArray]?
        var assistantEvalTargets: [MLXArray] = []
        var lookupHit = false
        var skippedDrafter = false
        var externalBypassRefused = false
        var lookupProposal: [Int]?
        if batch == 1, mtp.drafter is any CBv2MTPBatchedBlockDrafter,
            mtp.config.acceptance == .exact,
            verifyRows[0].rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            let carry = verifyRows[0].carry
        {
            lookupProposal =
                mtp.takePlannedLookup(
                    id: verifyRows[0].rec.id, tokensCount: verifyRows[0].rec.tokens.count,
                    carryToken: carry.token, k: k)
                ?? Self.mtpGatedPromptLookup(
                    verifyRows[0].rec.tokens, carry: carry.token, k: k,
                    request: ObjectIdentifier(verifyRows[0].rec),
                    drafterCold: Self.p1DrafterCold(verifyRows[0].rec.id),
                    requestID: verifyRows[0].rec.id)
        }
        var p1Arbitrates = false
        if let blockDrafter = mtp.drafter as? any CBv2MTPBatchedBlockDrafter {
            let states: [any CBv2MTPRequestState] =
                batch == 1
                ? [rowMetadata[0].assistantState!]
                : rowMetadata.map {
                    guard let st = $0.assistantState else {
                        preconditionFailure("CBv2 block MTP assistant state missing for \($0.id)")
                    }
                    return st
                }
            let rowIDs = batch == 1 ? [rowMetadata[0].id] : rowMetadata.map(\.id)
            let detached: [(CBv2RequestID, any CBv2MTPRequestState)] =
                batch == 1
                ? [(rowMetadata[0].id, states[0])]
                : zip(rowMetadata, states).map { ($0.id, $1) }
            // P1: a lookup proposal beside a confirmed chained draft is picked on the device below instead of
            // bypassing the drafter, unless this request's last round took the whole lookup (exit to the bypass).
            if CBv2MTPP1.arbitrates, batch == 1 {
                let exitArmed = Self.p1ExitRequest == rowIDs[0]
                if exitArmed { Self.p1ExitRequest = nil }
                if lookupProposal != nil || CBv2MTPP1.hybrid, Self.mtpLookupSkipDSparkEnabled,
                    blockDrafter is any CBv2MTPExternalDraftBypassing,
                    k == 2 || k == 3 || k == 4, logitDiagnostic == nil,
                    verifyRows[0].rec.request.sampling.topLogprobs == 0,
                    mtp.drafter is any CBv2MTPVerificationRowLimitProvider,
                    (blockDrafter as? any CBv2MTPDraftConfidenceProvider)?.confirmedDraftCarriesConfidence(
                        for: states[0], depth: k, probabilities: CBv2MTPP1.usesProbability) == true
                {
                    // Modes 5-6: beside a chained draft, the raw cascade proposal is arbitrated whether FF5 used it
                    // or not. FF5's gate and shadow already ran above, unchanged.
                    if CBv2MTPP1.hybrid, lookupProposal == nil, mtp.config.acceptance == .exact,
                        verifyRows[0].rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
                        let carry = verifyRows[0].carry
                    {
                        lookupProposal = Self.mtpPromptLookup(
                            verifyRows[0].rec.tokens, carry: carry.token, minK: k, maxK: k)
                    }
                    if lookupProposal != nil {
                        if exitArmed {
                            CBv2StepProfiler.record("v2.mtp.p1.exit_bypass", seconds: 0)
                        } else {
                            p1Arbitrates = true
                        }
                    }
                }
            }
            if !p1Arbitrates, Self.mtpLookupSkipDSparkEnabled, let proposal = lookupProposal,
                let bypassing = blockDrafter as? any CBv2MTPExternalDraftBypassing
            {
                mtp.discardPrelaunchedDraft(detachedStates: detached)
                if bypassing.stageExternalDraftRound(
                    seedHidden: carryHiddens[0], depth: k, requestState: states[0])
                {
                    bypassedAssistant = true
                    lookupHit = true
                    skippedDrafter = true
                    blockDraftIDs = MLXArray(proposal.map(Int32.init), [1, k])
                } else {
                    externalBypassRefused = true
                }
            }
            if !skippedDrafter {
            if let prelaunched = mtp.takePrelaunchedDraft(
                rowIDs: rowIDs, seedTokens: seedTokens, k: k, detachedStates: detached)
            {
                consumedPrelaunched = prelaunched
                blockDraftIDs = prelaunched.draftIDs
                blockDraftColumns = prelaunched.draftColumns
                assistantEvalTargets.append(contentsOf: prelaunched.evalTargets)
                mtp.recordEarlyDraftSubmission()
            } else {
                let seeds =
                    batch == 1 ? [seedColumn] : (0 ..< batch).map { seedColumn[$0 ..< $0 + 1, 0...] }
                let ids: MLXArray
                let coupledSelection: CBv2MTPBlockProposalSelection? =
                    (blockDrafter as? any CBv2MTPCoupledBlockDrafter) != nil
                    ? mtpCoupledBlockSelection(verifyRows, rowMetadata: rowMetadata, driver: mtp)
                    : nil
                let confirmedSpec =
                    cbv2MTPSkipDoubleSubmitEnabled && nativeShutdownState == nil
                    && batch == 1 && coupledSelection == nil
                    && (blockDrafter as? any CBv2MTPPostVerifySpeculating)?
                        .hasConfirmedSpeculation(requestState: states[0], depth: k) == true
                if let coupled = blockDrafter as? any CBv2MTPCoupledBlockDrafter,
                    let selection = coupledSelection
                {
                    ids = coupled.draftBlock(
                        tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k,
                        selection: selection)
                } else {
                    ids = blockDrafter.draftBlock(
                        tokens: seeds, hidden: carryHiddens, requestStates: states, depth: k)
                }
                if confirmedSpec {
                    mtp.recordEarlyDraftSubmission()
                } else {
                    var evalTargets: [MLXArray] = [ids]
                    for st in states { evalTargets.append(contentsOf: blockDrafter.evaluationTargets(for: st)) }
                    retainNativeWork(
                        evalTargets,
                        owners: batch == 1 ? [states[0] as AnyObject] : states.map { $0 as AnyObject })
                    try requireNativeWork()
                    asyncEval(evalTargets)
                    try nativeWorkSubmitted()
                    mtp.recordEarlyDraftSubmission()
                    // Post-verify speculating drafters already started on GPU at
                    // acceptancePacket completion; keep post-finalize deferred
                    // until after target verify submits (`EngineLoopV2.step`).
                    if !(blockDrafter is any CBv2MTPPostVerifySpeculating) {
                        flushPendingMTPPostFinalize()
                    }
                    assistantEvalTargets.append(contentsOf: evalTargets)
                }
                if ids.ndim == 2 && ids.dim(0) == batch && ids.dim(1) == k {
                    blockDraftIDs = ids
                } else {
                    for column in 0 ..< k { draftSteps.append(ids[0..., column]) }
                }
            }
            }
        } else if let stateful = mtp.drafter as? any CBv2MTPRequestStatefulDrafter {
            mtp.discardPrelaunchedDraft()
            draftSteps.reserveCapacity(k)
            var currentTokens = (0 ..< batch).map {
                seedColumn[$0 ..< $0 + 1, 0...]
            }
            var currentHidden = carryHiddens
            for draftIndex in 0 ..< k {
                var nextRows: [MLXArray] = []
                var nextHiddens: [MLXArray] = []
                var stepEvalTargets: [MLXArray] = []
                nextRows.reserveCapacity(batch)
                nextHiddens.reserveCapacity(batch)
                for (index, row) in verifyRows.enumerated() {
                    guard let requestState = rowMetadata[index].assistantState else {
                        preconditionFailure(
                            "CBv2 request-stateful MTP assistant state missing for \(row.rec.id)")
                    }
                    let result = stateful.draftStep(
                        tokens: currentTokens[index],
                        hidden: currentHidden[index],
                        shortlist: draftIndex == 0 ? row.carry!.shortlist : nil,
                        requestState: requestState)
                    let next = result.tokens.reshaped([1])
                    nextRows.append(next)
                    nextHiddens.append(result.hidden)
                    stepEvalTargets.append(next)
                    stepEvalTargets.append(result.hidden)
                    stepEvalTargets.append(
                        contentsOf: stateful.evaluationTargets(for: requestState))
                }
                // Publish the first mutable head-cache generation before
                // constructing a deeper generation, and every generation for a
                // drafter that opts in, so its steps run while the target graph
                // is built. This is nonblocking and joins the round's sole
                // finalize fence.
                if draftIndex == 0 || stateful.submitsEveryDraftStepEarly {
                    retainNativeWork(
                        stepEvalTargets,
                        owners: rowMetadata.compactMap { $0.assistantState.map { $0 as AnyObject } }
                    )
                    try requireNativeWork()
                    asyncEval(stepEvalTargets)
                    try nativeWorkSubmitted()
                    mtp.recordEarlyDraftSubmission()
                    if draftIndex == 0 {
                        flushPendingMTPPostFinalize()
                    }
                }
                assistantEvalTargets.append(contentsOf: stepEvalTargets)
                let stepTokens = concatenated(nextRows, axis: 0)
                draftSteps.append(stepTokens)
                currentTokens = nextRows.map { $0.reshaped([1, 1]) }
                currentHidden = nextHiddens
            }
        } else {
            mtp.discardPrelaunchedDraft()
            let prepared = mtp.drafter.prepare(rows: captures)
            let coupled = (mtp.drafter as? any CBv2MTPCoupledStepDrafter).flatMap { drafter in
                mtpCoupledBlockSelection(verifyRows, rowMetadata: rowMetadata, driver: mtp)
                    .map { (drafter, $0) }
            }
            var draftInput = seedColumn
            var draftHidden = concatenated(carryHiddens, axis: 0)
            for draftIndex in 0 ..< k {
                let (next, nextHidden) =
                    coupled.map { drafter, selection in
                        drafter.draftStep(
                            tokens: draftInput, hidden: draftHidden, prepared: prepared,
                            step: draftIndex, selection: selection)
                    }
                    ?? mtp.drafter.draftStep(
                        tokens: draftInput, hidden: draftHidden, prepared: prepared)
                // Captures are already fenced. Overlap the read-only draft
                // with target graph construction; finalization still joins
                // this token through the acceptance packet. At depth one,
                // nextHidden is unused and need not be materialized.
                if draftIndex == 0 && mtp.drafter.supportsEarlyDraftSubmission {
                    retainNativeWork([next, nextHidden])
                    try requireNativeWork()
                    asyncEval(next)
                    try nativeWorkSubmitted()
                    mtp.recordEarlyDraftSubmission()
                }
                draftSteps.append(next)
                draftInput = next.reshaped([batch, 1])
                draftHidden = nextHidden
            }
        }
        // P1 (`CBv2MTPP1`): keep the drafter's outputs for the census, and on an arbitrated round pick the block
        // and its row limit on the device. Lazy ops only; nothing is read back here.
        var p1Round: CBv2MTPP1Round?
        var p1RowLimit: MLXArray?
        var p1UseLookup: MLXArray?
        if CBv2MTPP1.arbitrates || CBv2MTPP1.censusPath != nil, batch == 1, !skippedDrafter,
            let drafted = blockDraftIDs, let state = rowMetadata[0].assistantState
        {
            let drafterLimit = (mtp.drafter as? any CBv2MTPVerificationRowLimitProvider)?
                .verificationRowLimit(for: state)
            let probabilities =
                (mtp.drafter as? any CBv2MTPDraftConfidenceProvider)?.draftProbabilities(for: state) ?? []
            var round = CBv2MTPP1Round(
                drafterIDs: drafted, rowCount: drafterLimit, probabilities: probabilities)
            if p1Arbitrates, let proposal = lookupProposal, let drafterLimit, drafted.shape == [1, k],
                let pick = Self.p1Pick(
                    drafted: drafted, drafterLimit: drafterLimit, lookup: proposal,
                    probabilities: probabilities, k: k)
            {
                blockDraftIDs = pick.ids
                p1RowLimit = pick.rowLimit
                p1UseLookup = pick.useLookup
                round.arbitratedLookup = proposal
                CBv2StepProfiler.record("v2.mtp.p1.arbitrated", seconds: 0)
            } else if p1Arbitrates {
                CBv2StepProfiler.record("v2.mtp.p1.no_signal", seconds: 0)
            }
            p1Round = round
        }
        // Prompt lookup fallback when `PL_SKIP_DSPARK=0` (or non-bypassing block drafter):
        // replace the drafter's block with the lookup proposal; target still verifies every token.
        if !lookupHit, !externalBypassRefused, p1RowLimit == nil, blockDraftIDs != nil,
            let proposal = lookupProposal
        {
            blockDraftIDs = MLXArray(proposal.map(Int32.init), [1, k])
            lookupHit = true
            p1Round?.lookupReplaced = true
        }
        let draftIDs = blockDraftIDs ?? stacked(draftSteps, axis: 1)
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.draft.build", seconds: CFAbsoluteTimeGetCurrent() - draftStart)
        }

        // Windowed rows stage provisional writes; other supported storage
        // backends implement the transaction hooks as exact no-ops/rollback.
        let verifyStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        try CBv2NativePagedMTPWork.current?.beginVerification(rowMetadata, depth: k)
        for metadata in rowMetadata {
            for sequence in metadata.storageRows { sequence.beginSpeculativeWrite() }
        }
        let targetColumns =
            blockDraftIDs != nil
            ? [seedColumn]
            : ([seedColumn] + (blockDraftColumns ?? draftSteps.map { $0.reshaped([batch, 1]) }))

        let rowLimit: MLXArray?
        if batch == 1, (k == 2 || k == 3 || k == 4), mtp.config.acceptance == .exact,
            logitDiagnostic == nil, verifyRows[0].rec.request.sampling.topLogprobs == 0,
            let state = rowMetadata[0].assistantState,
            let provider = mtp.drafter as? any CBv2MTPVerificationRowLimitProvider
        {
            let drafterLimit = provider.verificationRowLimit(for: state)
            // The drafter's confidence says nothing about a lookup proposal.
            rowLimit = p1RowLimit ?? (lookupHit ? Self.mtpLookupRowLimit : drafterLimit)
        } else {
            rowLimit = nil
        }
        var siblingFlag: MLXArray?
        if batch == 1, k == 2, !lookupHit, mtp.config.acceptance == .exact,
            logitDiagnostic == nil, verifyRows[0].rec.request.sampling.topLogprobs == 0,
            verifyRows[0].rec.request.tokenConstraint == nil,
            verifyRows[0].rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            let state = rowMetadata[0].assistantState,
            let sibProvider = mtp.drafter as? any CBv2MTPSiblingFlagProvider
        {
            siblingFlag = sibProvider.verificationSiblingFlag(for: state)
        } else {
            siblingFlag = nil
        }
        // P1 picked on the device between the drafter's block and a lookup block: a picked lookup block is a token
        // sequence, not two alternative roots, so that round never forks (lazy select, no host read).
        if let flag = siblingFlag, let useLookup = p1UseLookup {
            siblingFlag = which(useLookup, zeros(like: flag), flag)
        }
        let target = try CBv2MTPSiblingVerifyFlag.$current.withValue(siblingFlag.map { .init($0) }) {
            try CBv2MTPVerificationRowLimit.$current.withValue(rowLimit.map { .init($0) }) {
                try mtpBuildTargetVerification(
                    columns: targetColumns, draftBlock: blockDraftIDs, rows: verifyRows, driver: mtp)
            }
        }
        cacheInnerState.append(contentsOf: target.cacheInnerState)
        cacheInnerState.append(contentsOf: assistantEvalTargets)
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.verify.build", seconds: CFAbsoluteTimeGetCurrent() - verifyStart)
        }
        let acceptancePacket: MLXArray
        let hasSiblingFlag = siblingFlag != nil && target.shortlist == nil && target.accept == nil
        if target.shortlist == nil, target.accept == nil, let flags = target.nonFinite,
            draftIDs.ndim == 2, draftIDs.dtype == .int32,
            target.scores.ndim == 1, target.scores.dtype == .int32,
            flags.ndim == 1, flags.dtype == .int32
        {
            let total = draftIDs.dim(0) * draftIDs.dim(1) + target.scores.dim(0) + (hasSiblingFlag ? 1 : 0)
            if hasSiblingFlag, let siblingFlag {
                let lim = rowLimit ?? Self.mtpLookupRowLimit
                acceptancePacket = cbv2MTPRowLimitedSiblingPacketKernel(
                    [draftIDs, target.scores, flags, lim, siblingFlag],
                    grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                    outputShapes: [[total]], outputDTypes: [.int32])[0]
            } else if let rowLimit {
                acceptancePacket = cbv2MTPRowLimitedPacketKernel(
                    [draftIDs, target.scores, flags, rowLimit],
                    grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                    outputShapes: [[total]], outputDTypes: [.int32])[0]
            } else {
                acceptancePacket = cbv2MTPAcceptancePacketKernel(
                    [draftIDs, target.scores, flags],
                    grid: (total, 1, 1),
                    threadGroup: (min(total, 256), 1, 1),
                    outputShapes: [[total]],
                    outputDTypes: [.int32])[0]
            }
        } else {
            let targetScores =
                target.nonFinite.map {
                    CBv2NonFiniteLogits.invalidatingTargets(target.scores, flags: $0)
                } ?? target.scores
            let packetDrafts: MLXArray
            if let rowLimit {
                packetDrafts = cbv2MTPRowLimitedDraftsKernel(
                    [draftIDs, rowLimit], grid: (k, 1, 1), threadGroup: (min(k, 256), 1, 1),
                    outputShapes: [[1, k]], outputDTypes: [.int32])[0]
            } else { packetDrafts = draftIDs }
            var packetParts = [packetDrafts.reshaped([-1]), targetScores.reshaped([-1])]
            if let shortlist = target.shortlist {
                packetParts.append(shortlist.massScaled.reshaped([-1]))
            }
            if let accept = target.accept {
                packetParts.append(accept.asType(.int32).reshaped([-1]))
            }
            if hasSiblingFlag, let siblingFlag {
                packetParts.append(siblingFlag.asType(.int32).reshaped([1]))
            }
            acceptancePacket = concatenated(packetParts, axis: 0)
        }
        assistantOwnersTransferred = true
        var result = CBv2MTPRoundInFlight.Verify(
            k: k,
            rows: rowMetadata,
            acceptancePacket: acceptancePacket,
            draftIDs: draftIDs,
            lastHidden: target.hidden,
            shortlistIDs: target.shortlist?.ids,
            recurrentEvaluations: target.recurrent,
            policyTopTwoValues: target.policyTopTwo?.values,
            hasAcceptMask: target.accept != nil)
        result.constraintLogits = target.constraintLogits
        result.logprobs = target.logprobs
        result.diagnostics = target.diagnostics
        result.includesAssistantPrefill = skippedDrafter ? false : includesAssistantPrefill
        result.skippedDrafter = skippedDrafter
        result.hasSiblingFlag = hasSiblingFlag
        result.p1 = p1Round
        return result
    }

    private static let mtpExtendKWarmLock = NSLock()
    private nonisolated(unsafe) static var mtpExtendKWarmed: Set<String> = []

    /// When `DARKBLOOM_INKLING2_PL_EXTEND_K > 0`, pre-warm all target verify & certified-head
    /// Metal pipelines for `rows = baseDepth + 1` and `rows = EXTEND_K + 1` once per process
    /// before timed decode begins so neither extended lookup rounds nor base-depth rounds can
    /// trigger cold Metal JIT inside timed decode. Zero overhead (`0 ms`) when `EXTEND_K == 0`.
    func warmExtendKVerifyWidthIfNeeded() {
        let extK = Self.mtpLookupExtendK
        guard extK > 0, Self.mtpPromptLookupEnabled, Self.mtpLookupSkipDSparkEnabled,
            nativeShutdownState == nil,
            let mtp, mtp.drafter is any CBv2MTPExternalDraftBypassing
        else { return }
        let baseDepth = mtp.config.fixedDraftTokens ?? mtp.config.maxDraftTokens
        guard extK > baseDepth, baseDepth > 0,
            let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
            recurrentModel.supportsCapturedVerifyWindow,
            let recSpec = recurrentModel.recurrentStateSpec
        else { return }
        let targetID = mtp.model.mtpTargetIdentity ?? ObjectIdentifier(mtp.model)
        let depthsToWarm = [baseDepth, extK].filter { depth in
            let warmKey = "\(targetID):\(depth)"
            return Self.mtpExtendKWarmLock.withLock {
                Self.mtpExtendKWarmed.insert(warmKey).inserted
            }
        }
        guard !depthsToWarm.isEmpty else { return }
        var warmedPacketKernel = false
        for depth in depthsToWarm {
            let width = depth + 1
            guard let seqState = try? backend.makeSequenceState(
                layerKinds: layerKinds, promptLength: width, maxLength: width + 16)
            else { continue }
            let storageRows = seqState.compactMap { $0 }
            guard let recState = try? CBv2RecurrentRequestState(spec: recSpec),
                let ev = try? recState.bind()
            else {
                backend.release(seqState)
                continue
            }
            for row in storageRows { row.beginSpeculativeWrite() }
            let caches = eagerCaches(rowStates: [seqState])
            let serializing = caches.compactMap { $0 as? CBv2MTPRectangularSerializing }
            for c in serializing {
                c.mtpSerializesRectangularAttention = true
                c.mtpBatchesRectangularAttention = mtp.drafter.prefersBatchedRectangularAttention
            }
            let tokens = MLXArray((0 ..< width).map { Int32($0 + 1) }, [1, width])
            let certified: CBv2CertifiedTokenRequest? = {
                guard CBv2CertifiedTokenRequest.enabled,
                    let certifying = model as? any CBv2CertifiedTokenModel,
                    certifying.cbv2SupportsCertifiedTokens
                else { return nil }
                return CBv2CertifiedTokenRequest(
                    vocabularySize: certifying.cbv2CertifiedVocabularySize,
                    greedy: Array(repeating: true, count: width),
                    temperature: nil, noise: nil)
            }()
            let rowLimit: MLXArray? =
                (depth == 2 || depth == 3 || depth == 4) ? Self.mtpLookupRowLimit : nil
            let output = CBv2MTPVerificationRowLimit.$current.withValue(rowLimit.map { .init($0) }) {
                CBv2CertifiedTokenRequest.$current.withValue(certified) {
                    recurrentModel.forwardWithHiddenCaptured(
                        tokens: tokens, caches: caches, recurrentState: [ev], positionIds: nil)
                }
            }
            var targets: [MLXArray] = [output.logits, output.lastHidden]
            if let evalArrs = try? ev.evaluate() { targets.append(contentsOf: evalArrs) }
            targets.append(contentsOf: eagerCacheInnerState(caches))
            if let ct = certified?.tokens, let cf = certified?.nonFinite {
                targets.append(contentsOf: [ct, cf])
            }
            if !warmedPacketKernel {
                let d0 = MLXArray.zeros([1, depth], dtype: .int32)
                let t0 = MLXArray.zeros([width], dtype: .int32)
                let f0 = MLXArray.zeros([width], dtype: .int32)
                let tot = depth + width
                let pkt = cbv2MTPAcceptancePacketKernel(
                    [d0, t0, f0], grid: (tot, 1, 1), threadGroup: (min(tot, 256), 1, 1),
                    outputShapes: [[tot]], outputDTypes: [.int32])[0]
                let sibZero = MLXArray([Int32(0)])
                let sibTot = depth + width + 1
                let sibPkt = cbv2MTPRowLimitedSiblingPacketKernel(
                    [d0, t0, f0, Self.mtpLookupRowLimit, sibZero],
                    grid: (sibTot, 1, 1), threadGroup: (min(sibTot, 256), 1, 1),
                    outputShapes: [[sibTot]], outputDTypes: [.int32])[0]
                targets.append(pkt)
                targets.append(sibPkt)
                warmedPacketKernel = true
            }
            if let limits = (model as? any CBv2DecodeCommandBufferLimitsProviding)?
                .speculativeCommandBufferLimits
            {
                GPU.withCommandBufferLimits(limits) { eval(targets) }
            } else {
                eval(targets)
            }
            try? ev.rollback()
            try? recState.release()
            for c in serializing {
                c.mtpSerializesRectangularAttention = false
                c.mtpBatchesRectangularAttention = false
            }
            for row in storageRows {
                if row.absoluteOffset > 0 { row.rollback(row.absoluteOffset) }
                row.commitSpeculativeWrite()
            }
            _ = cacheProvider.layerCaches(rowStates: [])
            eagerCompositionStale = true
            backend.release(seqState)
        }
        Memory.clearCache()
    }

    /// Freeze the round's pre-write KV captures against the in-place writes
    /// the very same graph is about to perform. See `CBv2MTPCaptureFence`
    /// for the hazard and the mechanism.
    private func mtpFreezeCaptures(
        _ captured: [(row: CBv2SequenceKV, keys: MLXArray, values: MLXArray)]
    ) throws {
        // Contiguous rows are ARC-owned by their views and need nothing.
        // `requiresMaterializedSnapshots` is the bit that already documents
        // exactly this recyclable-storage hazard: true for `PagedKVBackend`,
        // false everywhere else, so contiguous stays byte-identical.
        guard backend.requiresMaterializedSnapshots else { return }
        let unfenceable = CBv2MTPCaptureFence.publish(captured)
        if !unfenceable.isEmpty {
            // The fence contract's blunt fallback: one host sync, counted.
            retainNativeWork(unfenceable)
            try requireNativeWork()
            eval(unfenceable)
            try nativeWorkSubmitted()
            CBv2CoreInstrumentation.recordHostSync()
        }
    }

}
