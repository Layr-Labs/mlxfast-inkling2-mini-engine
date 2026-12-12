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

/// Resolves round `t`'s acceptance packet on device (zero host readback) into
/// round `t+1`'s target verify tokens `[seed, d0, d1]`, starting KV position
/// `qstart = S + 1 + accepted`, positions `[qstart, qstart+1, qstart+2]`,
/// captured recurrent row index `keepIdx` (`0..2`), and `sibBranch2` flag (`0/1`).
private let cbv2MTPDepResolveKernel = MLXFast.metalKernel(
    name: "cbv2_mtp_dep_resolve",
    inputNames: ["packet", "draftsNext", "params"],
    outputNames: ["tokensNext", "qstartNext", "positionsNext", "keepIdx", "sibBranch2"],
    source: """
        const uint tid = thread_position_in_grid.x;
        if (tid == 0u) {
            const int base_pos = params[0];
            const bool has_sib = (params[1] != 0) && (packet_shape[0] > 5);
            const int d0 = packet[0];
            const int d1 = packet[1];
            const int t0 = packet[2];
            const int t1 = packet[3];
            const int t2 = packet[4];
            const bool is_sib = has_sib && (packet[5] != 0);
            int acc = 0;
            int col = 0;
            int sb2 = 0;
            if (is_sib) {
                if (t0 == d0) {
                    acc = 1;
                    col = 1;
                } else if (t0 == d1) {
                    acc = 1;
                    col = 2;
                    sb2 = 1;
                }
            } else {
                if (t0 == d0) {
                    acc = 1;
                    col = 1;
                    if (t1 == d1) {
                        acc = 2;
                        col = 2;
                    }
                }
            }
            const int raw_seed = (col == 0) ? t0 : ((col == 1) ? t1 : t2);
            const int safe_seed = raw_seed > 0 ? raw_seed : 0;
            const int qs = base_pos + 1 + acc;
            tokensNext[0] = safe_seed;
            tokensNext[1] = draftsNext[0];
            tokensNext[2] = draftsNext[1];
            qstartNext[0] = qs;
            positionsNext[0] = qs;
            positionsNext[1] = qs + 1;
            positionsNext[2] = qs + 2;
            keepIdx[0] = col;
            sibBranch2[0] = sb2;
        }
        """)

private let cbv2MTPSkipDoubleSubmitEnabled: Bool = {
    guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_CBV2_MTP_SKIP_DOUBLE_SUBMIT"]
    else { return true }
    return !["0", "false", "no", "off"].contains(
        raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
}()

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

    /// `DARKBLOOM_INKLING2_DEP_WINDOW=0` disables 1-step device-dependent successor target
    /// windows behind in-flight single-stream depth-2 verify rounds (default ON).
    static let mtpDependentWindowEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DEP_WINDOW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PROMPT_LOOKUP=0` disables n-gram prompt-lookup drafting (default on).
    static let mtpPromptLookupEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_LOOKUP"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// `DARKBLOOM_INKLING2_PL_SKIP_DSPARK=0` keeps running DSpark on lookup hits (default on).
    /// Emit a fast-path round's committed tokens at finalize instead of after the
    /// next round is built (`DARKBLOOM_INKLING2_EARLY_EMIT`, default on).
    static let mtpEarlyEmitEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_EARLY_EMIT"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// Emit a terminal round's tokens and audit record before KV rollback/cleanup
    /// on the general finalize path (`DARKBLOOM_INKLING2_FINAL_EMIT_FIRST`, default on).
    static let mtpFinalEmitFirstEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FINAL_EMIT_FIRST"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PL_SPEC` (default 2; 0 = off) also launches the drafter's post-verify
    /// speculation behind a prompt-lookup verify, as after a drafter verify, so the next round
    /// starts behind already-queued GPU work. `1`: the fused speculation; a drafter round takes
    /// it, another lookup round adopts its context K/V (drafter numerics can differ from the
    /// plain path: rounds may change). `2`: only the speculation that reproduces the plain
    /// next-round draft exactly (`CBv2MTPLookupSpeculation`); a lookup round drops it.
    static let mtpLookupSpecMode: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_SPEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap(Int.init).map { (0 ... 2).contains($0) ? $0 : 0 } ?? 2
    }()
    static var mtpLookupSpecEnabled: Bool { mtpLookupSpecMode > 0 }

    static let mtpLookupSkipDSparkEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_SKIP_DSPARK"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// Legacy fixed-N override (`DARKBLOOM_INKLING2_LOOKUP_N`); respected when `PL_MIN_N`/`PL_MAX_N` are unset.
    static let mtpLookupMatch: Int? =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_LOOKUP_N"].flatMap(Int.init)
    /// Multi-N cascade bounds (`DARKBLOOM_INKLING2_PL_MIN_N` / `DARKBLOOM_INKLING2_PL_MAX_N`, default `8...16`).
    /// The longest match wins. Shorter matches propose worse tokens than the drafter they replace.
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
    /// Extended lookup draft depth (`DARKBLOOM_INKLING2_PL_EXTEND_K` or `PL_MAX_K`,
    /// default `3` for long exact suffix matches, `0` to disable).
    static let mtpLookupExtendK: Int = {
        let raw =
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_EXTEND_K"].flatMap(Int.init)
            ?? ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_MAX_K"].flatMap(Int.init)
            ?? 3
        guard raw > 0 else { return 0 }
        return min(raw, min(7, CBv2PagedSpeculation.maxSpeculativeSpan - 1))
    }()
    /// Minimum exact suffix match length to trigger extended lookup depth `PL_EXTEND_K` (default `12`).
    static let mtpLookupExtendMinN: Int = {
        let v = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_EXTEND_MIN_N"].flatMap(Int.init) ?? 12
        return max(3, v)
    }()
    /// Agreement-filtered prompt lookup (`DARKBLOOM_INKLING2_PL_AGREE=0/1/2`, default `1`):
    /// `1` rejects ambiguous short matches (`matchLen < PL_AGREE_MIN_N`, default `5`) whose
    /// competing occurrences disagree on the 1st continuation token; `2` checks first 2 tokens.
    static let mtpLookupAgreeModeEnv: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_AGREE"],
            let v = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            (0 ... 2).contains(v)
        else { return 0 }
        return v
    }()
    @TaskLocal public static var mtpLookupAgreeOverride: Int? = nil
    public static var mtpLookupAgreeActive: Int { mtpLookupAgreeOverride ?? mtpLookupAgreeModeEnv }
    static let mtpLookupAgreeMinN: Int = max(
        4, ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PL_AGREE_MIN_N"].flatMap(Int.init) ?? 5)
    /// `DARKBLOOM_INKLING2_SAM_LOOKUP=0` falls back to linear scan (default on: O(1) suffix index).
    static let mtpSAMLookupEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SAM_LOOKUP"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    nonisolated(unsafe) static let mtpLookupRowLimit = MLXArray([Int32(1 << 20)])

    /// O(1) recency-indexed suffix lookup (`CBv2PromptSuffixStore`, up to 16-gram longest match)
    /// with fallback to multi-N recency-first scan when `SAM_LOOKUP=0` or `minN < 4`.
    static func mtpPromptLookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int = mtpLookupMinN, maxN: Int = mtpLookupMaxN,
        requestID: UInt64? = nil
    ) -> [Int]? {
        guard mtpPromptLookupEnabled, minK > 0, maxK >= minK, minN > 0, maxN >= minN else {
            return nil
        }
        let agreeMode = mtpLookupAgreeActive
        let agreeMinN = mtpLookupAgreeMinN
        if mtpSAMLookupEnabled, minN >= 4, let rid = requestID {
            return CBv2PromptSuffixStore.shared.lookup(
                requestID: rid, confirmed: confirmed, carry: carry,
                minK: minK, maxK: maxK, minN: minN, maxN: maxN,
                extendMinN: mtpLookupExtendMinN,
                agreeMode: agreeMode, agreeMinUncheckedN: agreeMinN)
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
            let agreeCheck2 = agreeMode >= 2 && minK >= 2
            for n in stride(from: hiN, through: minN, by: -1) {
                let firstTok = tokenAt(end - n)
                var start = end - n - minK
                var foundStart = -1
                var next0 = -1
                var next1 = -1
                var ambiguous = false
                let checkAgree = agreeMode > 0 && n < agreeMinN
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
                            if foundStart < 0 {
                                foundStart = start
                                if !checkAgree { break }
                                next0 = tokenAt(start + n)
                                next1 = agreeCheck2 ? tokenAt(start + n + 1) : -1
                            } else {
                                if tokenAt(start + n) != next0
                                    || (agreeCheck2 && tokenAt(start + n + 1) != next1)
                                {
                                    ambiguous = true
                                    break
                                }
                            }
                        }
                    }
                    start -= 1
                }
                if foundStart >= 0 {
                    if ambiguous { return nil }
                    let avail = end - (foundStart + n)
                    let take = (n >= mtpLookupExtendMinN && maxK > minK && avail >= maxK) ? maxK : minK
                    var out: [Int] = []
                    out.reserveCapacity(take)
                    for i in 0 ..< take {
                        out.append(tokenAt(foundStart + n + i))
                    }
                    return out
                }
            }
            return nil
        }
    }

    static func mtpPromptLookup(_ confirmed: [Int], carry: Int, k: Int) -> [Int]? {
        mtpPromptLookup(confirmed, carry: carry, minK: k, maxK: k)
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
                ?? Self.mtpPromptLookup(
                    verifyRows[0].rec.tokens, carry: carry.token, minK: k, maxK: k,
                    requestID: verifyRows[0].rec.id.raw)
        }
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
            if Self.mtpLookupSkipDSparkEnabled, let proposal = lookupProposal,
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
        // Prompt lookup fallback when `PL_SKIP_DSPARK=0` (or non-bypassing block drafter):
        // replace the drafter's block with the lookup proposal; target still verifies every token.
        if !lookupHit, !externalBypassRefused, blockDraftIDs != nil, let proposal = lookupProposal {
            blockDraftIDs = MLXArray(proposal.map(Int32.init), [1, k])
            lookupHit = true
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
            rowLimit = lookupHit ? Self.mtpLookupRowLimit : drafterLimit
        } else {
            rowLimit = nil
        }
        let siblingFlag: MLXArray?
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
        return result
    }

    private static let mtpExtendKWarmLock = NSLock()
    private nonisolated(unsafe) static var mtpExtendKWarmed: Set<String> = []

    /// Pre-warm target verify & certified-head Metal pipelines (both router workspace slots `0`/`1`,
    /// non-empty KV history, sibling-flag paged attention, and acceptance packet kernels) at engine
    /// init (`DARKBLOOM_INKLING2_WARM_VERIFY`, default ON) so timed decode pays zero cold Metal JIT.
    static let mtpWarmVerifyEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_WARM_VERIFY"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Pre-warm target verify & certified-head Metal pipelines for `rows = baseDepth + 1` (when
    /// `DARKBLOOM_INKLING2_WARM_VERIFY` is on) and `rows = EXTEND_K + 1` (when `PL_EXTEND_K > 0`)
    /// once per process before timed decode begins.
    func warmExtendKVerifyWidthIfNeeded() {
        let extK =
            (Self.mtpPromptLookupEnabled && Self.mtpLookupSkipDSparkEnabled)
            ? Self.mtpLookupExtendK : 0
        guard (extK > 0 || Self.mtpWarmVerifyEnabled),
            nativeShutdownState == nil,
            let mtp
        else { return }
        let baseDepth = mtp.config.fixedDraftTokens ?? mtp.config.maxDraftTokens
        guard baseDepth > 0,
            let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
            recurrentModel.supportsCapturedVerifyWindow,
            let recSpec = recurrentModel.recurrentStateSpec
        else { return }
        var requestedDepths: [Int] = []
        if Self.mtpWarmVerifyEnabled || (extK > baseDepth && mtp.drafter is any CBv2MTPExternalDraftBypassing) {
            requestedDepths.append(baseDepth)
        }
        if extK > baseDepth, mtp.drafter is any CBv2MTPExternalDraftBypassing {
            requestedDepths.append(extK)
        }
        guard !requestedDepths.isEmpty else { return }
        let targetID = mtp.model.mtpTargetIdentity ?? ObjectIdentifier(mtp.model)
        let depthsToWarm = requestedDepths.filter { depth in
            let warmKey = "\(targetID):\(depth)"
            return Self.mtpExtendKWarmLock.withLock {
                Self.mtpExtendKWarmed.insert(warmKey).inserted
            }
        }
        guard !depthsToWarm.isEmpty else { return }
        var warmedPacketKernel = false
        let supportsSibling = mtp.drafter is any CBv2MTPSiblingFlagProvider
        for depth in depthsToWarm {
            let width = depth + 1
            guard let seqState = try? backend.makeSequenceState(
                layerKinds: layerKinds, promptLength: width, maxLength: width * 2 + 16)
            else { continue }
            let storageRows = seqState.compactMap { $0 }
            guard let recState = try? CBv2RecurrentRequestState(spec: recSpec) else {
                backend.release(seqState)
                continue
            }
            let caches = eagerCaches(rowStates: [seqState])
            let serializing = caches.compactMap { $0 as? CBv2MTPRectangularSerializing }
            for c in serializing {
                c.mtpSerializesRectangularAttention = true
                c.mtpBatchesRectangularAttention = mtp.drafter.prefersBatchedRectangularAttention
            }
            let tokens = MLXArray((0 ..< width).map { Int32($0 + 1) }, [1, width])
            let rowLimit: MLXArray? =
                (depth == 2 || depth == 3 || depth == 4) ? Self.mtpLookupRowLimit : nil
            let sibZero = MLXArray([Int32(0)])
            // Two passes warm both router workspace slots (1 then 0), both empty and non-empty
            // KV paged-attention paths, and both non-sibling and sibling-flag W=3 kernels.
            for pass in 0 ..< 2 {
                guard let ev = try? recState.bind() else { break }
                let savedOffsets = storageRows.map(\.absoluteOffset)
                for row in storageRows { row.beginSpeculativeWrite() }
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
                let siblingFlag: MLXArray? = (pass == 1 && depth == 2 && supportsSibling) ? sibZero : nil
                let output = CBv2MTPSiblingVerifyFlag.$current.withValue(siblingFlag.map { .init($0) }) {
                    CBv2MTPVerificationRowLimit.$current.withValue(rowLimit.map { .init($0) }) {
                        CBv2CertifiedTokenRequest.$current.withValue(certified) {
                            recurrentModel.forwardWithHiddenCaptured(
                                tokens: tokens, caches: caches, recurrentState: [ev], positionIds: nil)
                        }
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
                    let rlPkt = cbv2MTPRowLimitedPacketKernel(
                        [d0, t0, f0, Self.mtpLookupRowLimit],
                        grid: (tot, 1, 1), threadGroup: (min(tot, 256), 1, 1),
                        outputShapes: [[tot]], outputDTypes: [.int32])[0]
                    let sibTot = depth + width + 1
                    let sibPkt = cbv2MTPRowLimitedSiblingPacketKernel(
                        [d0, t0, f0, Self.mtpLookupRowLimit, sibZero],
                        grid: (sibTot, 1, 1), threadGroup: (min(sibTot, 256), 1, 1),
                        outputShapes: [[sibTot]], outputDTypes: [.int32])[0]
                    targets.append(contentsOf: [pkt, rlPkt, sibPkt, sibZero.asType(.float32)])
                    if Self.mtpDependentWindowEnabled, depth == 2 {
                        let depPrm = MLXArray([Int32(0), Int32(1)], [2])
                        let depOut = cbv2MTPDepResolveKernel(
                            [sibPkt, d0, depPrm],
                            grid: (32, 1, 1), threadGroup: (32, 1, 1),
                            outputShapes: [[1, 3], [1], [1, 3], [1], [1]],
                            outputDTypes: [.int32, .int32, .int32, .int32, .int32])
                        targets.append(contentsOf: depOut)
                    }
                    warmedPacketKernel = true
                }
                if let limits = (model as? any CBv2DecodeCommandBufferLimitsProviding)?
                    .speculativeCommandBufferLimits
                {
                    GPU.withCommandBufferLimits(limits) { eval(targets) }
                } else {
                    eval(targets)
                }
                if Self.mtpDependentWindowEnabled, depth == 2, pass == 0 {
                    PagedSequenceKV.prewarmConditionalSiblingPromotion(rows: storageRows)
                }
                try? ev.rollback()
                if pass == 0 {
                    for row in storageRows { row.commitSpeculativeWrite() }
                } else {
                    for (row, saved) in zip(storageRows, savedOffsets) {
                        if row.absoluteOffset > saved { row.rollback(row.absoluteOffset - saved) }
                        row.commitSpeculativeWrite()
                    }
                }
            }
            if CBv2PrewarmAll.enabled {
                // Kernels a timed round otherwise compiles lazily: the seed/draft join, and the
                // paged segment gather (+ its completion witness) used by history reads.
                var pw: [MLXArray] = []
                let seed = MLXArray.zeros([1, 1], dtype: .int32), db = MLXArray.zeros([1, depth], dtype: .int32)
                pw.append(cbv2MTPJoinSeedDraftKernel(
                    [seed, db], grid: (width, 1, 1), threadGroup: (min(width, 32), 1, 1),
                    outputShapes: [[1, width]], outputDTypes: [.int32])[0])
                eval(pw)
                var pools = Set<ObjectIdentifier>()
                for row in storageRows {
                    guard let paged = row as? PagedSequenceKV,
                        pools.insert(ObjectIdentifier(paged.pool)).inserted
                    else { continue }
                    for group in paged.pool.groups.values {
                        PagedSegmentTransfers.prewarmReads(group: group)
                    }
                }
            }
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

    // MARK: - 1-Step Device-Dependent Successor Target Window

    /// Launch one device-dependent depth-2 target verify window directly behind
    /// an in-flight single-stream verify round + its already-queued DSpark draft,
    /// eliminating host acceptance readback & 48-layer graph-build idle bubbles.
    func mtpLaunchDependentTargetIfEligible(
        after verify: CBv2MTPRoundInFlight.Verify,
        step: CBv2InFlightStep,
        driver mtp: CBv2MTPRoundDriver,
        suppressAfterLookupHit: Bool = false
    ) {
        guard Self.mtpDependentWindowEnabled,
            !suppressAfterLookupHit,
            nativeShutdownState == nil,
            !isDrainingForTesting,
            quantizedStoragePool == nil,
            logitDiagnostic == nil,
            attentionMetadata == nil,
            attentionPacket == nil,
            hybridPrefixCache == nil,
            completeCheckpointCapture == nil,
            scheduler.runningCount == 1,
            scheduler.waitingCount == 0,
            step.sampledRows.isEmpty,
            step.deferredReleases.isEmpty,
            step.logitDiagnostics.isEmpty,
            step.historicalCheckpoints.isEmpty,
            step.nativePagedMTPWork == nil,
            step.pagedAttentionWork == nil,
            let round = step.mtpRound,
            round.dependentSuccessor == nil,
            round.committedObservationRows.isEmpty,
            round.seedHidden == nil,
            round.prefillCarries.isEmpty,
            verify.k == 2,
            verify.rows.count == 1,
            !verify.skippedDrafter,
            !verify.hasAcceptMask,
            verify.shortlistIDs == nil,
            verify.constraintLogits == nil,
            verify.logprobs == nil,
            verify.diagnostics.isEmpty,
            verify.policyTopTwoValues == nil,
            mtp.config.fixedDraftTokens == 2,
            mtp.config.acceptance == .exact,
            !mtp.usesMarginalPolicy,
            !mtp.usesFastAdaptiveDepth,
            mtp.speculativeRoundsSuppression == nil,
            mtp.planDepthLimitForTesting == nil,
            (mtp.config.verificationMode == .rectangular
                || mtp.config.verificationMode == .rectangularExact
                || (mtp.config.verificationMode == .automatic
                    && 3 <= mtp.config.maxAutomaticRectangularTokens)),
            3 <= scheduler.config.maxBatchedTokensPerStep
        else { return }

        let metadata = verify.rows[0]
        let id = metadata.id
        guard !step.discard.contains(id),
            let rec = scheduler.record(for: id),
            !rec.isPaused, !rec.cancelRequested,
            metadata.freeSpan == nil,
            rec.request.tokenConstraint == nil,
            rec.request.stopStrings.isEmpty,
            rec.request.sampling.topLogprobs == 0,
            rec.request.positionState == nil,
            rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            !CBv2MTPVerifyPenalties.appliesAny(rec.request.sampling),
            rec.request.sampling.logitBias.isEmpty,
            !(mtp.config.maxDraftPromptTokens.map {
                $0 > 0 && rec.request.promptTokens.count > $0
            } ?? false)
        else { return }

        // Require enough remaining token budget for BOTH round `t` (up to 3)
        // and round `t+1` (depth 2 needs >= 3 remaining after round `t`).
        let remainingBeforePrev = rec.request.maxTokens - rec.generatedTokenCount
        guard remainingBeforePrev >= 6 else { return }

        guard CBv2CertifiedTokenRequest.enabled,
            let certifying = model as? any CBv2CertifiedTokenModel,
            certifying.cbv2SupportsCertifiedTokens,
            let recurrentModel = mtp.model as? any CBv2RecurrentMTPSteppableModel,
            recurrentModel.recurrentStateSpec != nil,
            recurrentModel.supportsCapturedVerifyWindow,
            let recurrentState = recurrentStates[id],
            let assistantState = metadata.assistantState,
            let previewer = mtp.drafter as? any CBv2MTPDependentTargetSpecPreviewing,
            let preview = previewer.previewSpeculatedDraft(
                requestState: assistantState, verifyDepth: 2, blockDepth: 2,
                requiresSiblingAware: verify.hasSiblingFlag),
            preview.draftIDs.ndim == 2, preview.draftIDs.dim(0) == 1,
            preview.draftIDs.dim(1) == 2, preview.draftIDs.dtype == .int32,
            let prevRange = step.computedRanges[id], prevRange.count == 3,
            let kvState = kvStates[id]
        else { return }

        let prevStart = prevRange.lowerBound
        let minStart = prevStart + 1
        let maxEnd = prevStart + 6
        let pagedRows = metadata.storageRows.compactMap { $0 as? PagedSequenceKV }
        guard pagedRows.count == metadata.storageRows.count, !pagedRows.isEmpty else { return }
        guard
            capacity?.hasHeadroom(
                additionalTokens: rec.capacityTokensForChunk(start: prevStart + 3, count: 3)
            ) ?? true
        else { return }

        // Verify page capacity AND invariant partition geometry across all 3
        // possible starts `S + 1`, `S + 2`, `S + 3` before touching any row.
        for row in pagedRows {
            guard row.canSupportDependentWindow(prevStart: prevStart, maxEnd: maxEnd) else {
                return
            }
            let win = row.windowSize ?? 0
            @inline(__always)
            func partCount(_ qs: Int) -> Int {
                let lo = win > 0 ? max(row.baseOffset, qs - win + 1) : row.baseOffset
                return (qs + 2) / 128 - lo / 128 + 1
            }
            let p0 = partCount(prevStart + 1)
            guard p0 > 0, partCount(prevStart + 2) == p0, partCount(prevStart + 3) == p0 else {
                return
            }
        }

        // Pre-allocate any page needed for `[S + 1, S + 6)` (atomically trimmed
        // on abort before any GPU kernel is submitted).
        func trimAllocatedPagesOnAbort() {
            for row in pagedRows {
                row.finalizeDiscardedDependentPages(maxWrittenEnd: row.writtenHighWater)
            }
        }
        for row in pagedRows {
            guard row.ensureDependentWindowPages(prevStart: prevStart, maxEnd: maxEnd) else {
                trimAllocatedPagesOnAbort()
                return
            }
        }

        let caches = eagerCaches(rowStates: [kvState])
        var pagedCaches: [PagedLayerCache] = []
        pagedCaches.reserveCapacity(caches.count)
        for cache in caches {
            guard let pc = cache as? PagedLayerCache,
                pc.canRunDependentModelAttention(minStart: minStart, maxEnd: maxEnd, queries: 3)
            else {
                trimAllocatedPagesOnAbort()
                return
            }
            pagedCaches.append(pc)
        }
        guard pagedCaches.count == caches.count else {
            trimAllocatedPagesOnAbort()
            return
        }

        // Step 1: Resolve round `t`'s acceptance packet on device (0 host syncs).
        let resolveParams = MLXArray([Int32(prevStart), Int32(verify.hasSiblingFlag ? 1 : 0)], [2])
        let resolved = cbv2MTPDepResolveKernel(
            [verify.acceptancePacket, preview.draftIDs, resolveParams],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, 3], [1], [1, 3], [1], [1]],
            outputDTypes: [.int32, .int32, .int32, .int32, .int32])
        let tokensNext = resolved[0]
        let qstartNext = resolved[1]
        let positionsNext = resolved[2]
        let keepIdx = resolved[3]
        let sibBranch2 = resolved[4]

        // Step 2: If round `t` may have been a sibling root fork, promote KV slot
        // `S + 2 -> S + 1` conditionally on device BEFORE round `t+1` reads/writes.
        var promoFences: [MLXArray] = []
        let performedDeviceSiblingPromotion: Bool
        if verify.hasSiblingFlag {
            guard
                let fences = PagedSequenceKV.promoteSiblingBranch2DeviceConditional(
                    rows: metadata.storageRows, sibBranch2: sibBranch2)
            else {
                trimAllocatedPagesOnAbort()
                return
            }
            promoFences = fences
            performedDeviceSiblingPromotion = true
        } else {
            performedDeviceSiblingPromotion = false
        }

        // Step 3: Bind device-selected recurrent state over round `t`'s captured stack.
        let depEval: CBv2RecurrentStateEvaluation
        do {
            depEval = try recurrentState.bindDeviceSelected(index: keepIdx)
        } catch {
            trimAllocatedPagesOnAbort()
            return
        }

        for cache in pagedCaches {
            cache.mtpSerializesRectangularAttention = true
            cache.mtpBatchesRectangularAttention = mtp.drafter.prefersBatchedRectangularAttention
        }
        defer {
            for cache in pagedCaches {
                cache.mtpSerializesRectangularAttention = false
                cache.mtpBatchesRectangularAttention = false
            }
        }

        let certified = CBv2CertifiedTokenRequest(
            vocabularySize: certifying.cbv2CertifiedVocabularySize,
            greedy: [true, true, true], temperature: nil, noise: nil)
        let depCtx = CBv2MTPDependentTargetContext.Value(
            deviceQueryStart: qstartNext, devicePositions: positionsNext,
            minQueryStart: minStart, maxQueryEnd: maxEnd)
        let verifyDrafts = CBv2MTPVerificationDraftTokens.Value(preview.draftIDs.reshaped([2]))
        let output: (logits: MLXArray, lastHidden: MLXArray)
        do {
            output = try CBv2MTPDependentTargetContext.$current.withValue(depCtx) {
                try CBv2MTPSiblingVerifyFlag.$current.withValue(preview.siblingFlag.map { .init($0) }) {
                    try CBv2MTPVerificationRowLimit.$current.withValue(preview.rowLimit.map { .init($0) }) {
                        try CBv2MTPVerificationDraftTokens.$current.withValue(verifyDrafts) {
                            try CBv2CertifiedTokenRequest.$current.withValue(certified) {
                                try checkedModelForward(phase: .mtpVerification) {
                                    recurrentModel.forwardWithHiddenCaptured(
                                        tokens: tokensNext, caches: caches,
                                        recurrentState: [depEval], positionIds: nil)
                                }
                            }
                        }
                    }
                }
            }
        } catch {
            trimAllocatedPagesOnAbort()
            return
        }

        guard depEval.isCaptured,
            let targets = certified.tokens, let flags = certified.nonFinite,
            targets.ndim == 1, targets.dtype == .int32,
            flags.ndim == 1, flags.dtype == .int32,
            !((backend as? PagedKVBackend)?.pool.writeValidation.isFaulted ?? false)
        else {
            trimAllocatedPagesOnAbort()
            return
        }

        let depRecurrentArrays: [MLXArray]
        do {
            depRecurrentArrays = try depEval.evaluate()
        } catch {
            trimAllocatedPagesOnAbort()
            return
        }

        // Step 4: Build round `t+1`'s acceptance packet (identical layout to `mtpBuildVerifyGraph`).
        let nextHasSib = preview.siblingFlag != nil
        let total = 2 + targets.dim(0) + (nextHasSib ? 1 : 0)
        let nextPacket: MLXArray
        if nextHasSib, let sibFlag = preview.siblingFlag {
            let lim = preview.rowLimit ?? Self.mtpLookupRowLimit
            nextPacket = cbv2MTPRowLimitedSiblingPacketKernel(
                [preview.draftIDs, targets, flags, lim, sibFlag],
                grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                outputShapes: [[total]], outputDTypes: [.int32])[0]
        } else if let rowLimit = preview.rowLimit {
            nextPacket = cbv2MTPRowLimitedPacketKernel(
                [preview.draftIDs, targets, flags, rowLimit],
                grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                outputShapes: [[total]], outputDTypes: [.int32])[0]
        } else {
            nextPacket = cbv2MTPAcceptancePacketKernel(
                [preview.draftIDs, targets, flags],
                grid: (total, 1, 1), threadGroup: (min(total, 256), 1, 1),
                outputShapes: [[total]], outputDTypes: [.int32])[0]
        }

        let cacheState = eagerCacheInnerState(caches)
        var evalTargets: [MLXArray] = [nextPacket, output.lastHidden]
        evalTargets.reserveCapacity(2 + depRecurrentArrays.count + cacheState.count + promoFences.count + preview.evalTargets.count)
        evalTargets.append(contentsOf: depRecurrentArrays)
        evalTargets.append(contentsOf: cacheState)
        evalTargets.append(contentsOf: promoFences)
        evalTargets.append(contentsOf: preview.evalTargets)

        do {
            try withError { fault in
                asyncEval(evalTargets)
                try fault.check()
            }
        } catch {
            try? depEval.rollback()
            trimAllocatedPagesOnAbort()
            return
        }

        let fenceTargets: [MLXArray] = [nextPacket, output.lastHidden] + cacheState + depRecurrentArrays
        round.dependentSuccessor = CBv2MTPDependentTargetSuccessor(
            requestID: id,
            prevStart: prevStart,
            maxWrittenEnd: maxEnd,
            k: 2,
            draftIDs: preview.draftIDs,
            acceptancePacket: nextPacket,
            lastHidden: output.lastHidden,
            recurrentEvaluation: depEval,
            hasSiblingFlag: nextHasSib,
            performedDeviceSiblingPromotion: performedDeviceSiblingPromotion,
            storageRows: metadata.storageRows,
            fenceTargets: fenceTargets)
    }

    /// Fence and discard a queued dependent successor BEFORE round `t` rolls
    /// back or releases KV / recurrent state.
    func discardDependentSuccessor(
        _ dep: CBv2MTPDependentTargetSuccessor, round: CBv2MTPRoundInFlight
    ) {
        round.dependentSuccessor = nil
        round.devicePromotedSiblingBranch2 = dep.performedDeviceSiblingPromotion
        if !dep.fenceTargets.isEmpty {
            eval(dep.fenceTargets)
            CBv2CoreInstrumentation.recordHostSync()
        }
        try? dep.recurrentEvaluation.rollback()
        for sequence in dep.storageRows {
            (sequence as? PagedSequenceKV)?.finalizeDiscardedDependentPages(
                maxWrittenEnd: dep.maxWrittenEnd)
        }
    }

    /// Fence and unwind an already-handed-off dependent successor when the
    /// scheduler plan could not adopt it.
    func discardAdoptedDependentTarget(_ adopted: CBv2MTPAdoptedDependentTarget) {
        let dep = adopted.successor
        if !dep.fenceTargets.isEmpty {
            eval(dep.fenceTargets)
            CBv2CoreInstrumentation.recordHostSync()
        }
        try? dep.recurrentEvaluation.rollback()
        for sequence in dep.storageRows {
            sequence.rollback(3)
            sequence.commitSpeculativeWrite()
            (sequence as? PagedSequenceKV)?.finalizeDiscardedDependentPages(
                maxWrittenEnd: dep.maxWrittenEnd)
        }
        if let kvState = kvStates[adopted.requestID] {
            for cache in eagerCaches(rowStates: [kvState]) {
                (cache as? PagedLayerCache)?.setDependentAdoptedOffset(adopted.startOffset)
            }
        }
    }

    /// Adopt a previously launched 1-step dependent target window as the new
    /// `inFlight` step with zero target graph construction after readback.
    func adoptDependentMTPRound(
        _ adopted: CBv2MTPAdoptedDependentTarget, stepNow: ContinuousClock.Instant
    ) -> (step: CBv2InFlightStep, measurement: CBv2MTPStepMeasurement?)? {
        let dep = adopted.successor
        let id = adopted.requestID
        guard scheduler.hasWork,
            scheduler.runningCount == 1,
            scheduler.waitingCount == 0,
            !isDrainingForTesting,
            let mtp,
            let rec = scheduler.record(for: id),
            !rec.isPaused, !rec.cancelRequested,
            rec.numComputedTokens == adopted.startOffset,
            mtp.hasValidCarry(for: rec),
            let kvState = kvStates[id],
            let blockDrafter = mtp.drafter as? any CBv2MTPBatchedBlockDrafter,
            let speculator = mtp.drafter as? any CBv2MTPPostVerifySpeculating
        else {
            discardAdoptedDependentTarget(adopted)
            return nil
        }

        mtpAdoptingDependentTarget = true
        beginMTPPlan()
        let plan = scheduler.plan()
        mtpAdoptingDependentTarget = false

        guard plan.preemptions.isEmpty,
            plan.assignments.count == 1,
            plan.assignments[0].id == id,
            plan.assignments[0].numTokens == 3,
            rec.numComputedTokens == adopted.startOffset + 3,
            mtp.roundMark(for: id) == 2
        else {
            scheduler.rollback(plan)
            if !plan.preemptions.isEmpty {
                handlePreemptions(plan.preemptions, now: stepNow)
            }
            discardAdoptedDependentTarget(adopted)
            return nil
        }

        guard let carry = mtp.consumeCarry(for: id), carry.kvOffset == adopted.startOffset else {
            scheduler.rollback(plan)
            discardAdoptedDependentTarget(adopted)
            return nil
        }
        guard let assistantState = mtp.takeAssistantState(for: id) else {
            mtp.restoreConsumedCarry(carry, for: id)
            scheduler.rollback(plan)
            discardAdoptedDependentTarget(adopted)
            return nil
        }
        guard speculator.hasConfirmedSpeculation(requestState: assistantState, depth: 2) else {
            mtp.restoreAssistantState(assistantState, for: id)
            mtp.restoreConsumedCarry(carry, for: id)
            scheduler.rollback(plan)
            discardAdoptedDependentTarget(adopted)
            return nil
        }

        let wallStartedNanos = DispatchTime.now().uptimeNanoseconds
        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        markAdmitted(plan, now: stepNow, readmittedFrom: [])
        let measurement = mtpMeasurement(for: plan)

        // Commit the already-evaluated DSpark speculation into assistant state
        // (zero GPU kernels; installs contiguous K/V and advances `written`).
        let seedCol = MLXArray([Int32(carry.token)], [1, 1])
        _ = blockDrafter.draftBlock(
            tokens: [seedCol], hidden: [carry.hidden],
            requestStates: [assistantState], depth: 2)
        mtp.recordEarlyDraftSubmission()
        mtp.recordVerificationStrategy(rectangular: true)

        for cache in eagerCaches(rowStates: [kvState]) {
            (cache as? PagedLayerCache)?.setDependentAdoptedOffset(adopted.startOffset + 3)
        }

        scheduler.markPendingSamples(counts: [(id: id, count: 3)])
        var verify = CBv2MTPRoundInFlight.Verify(
            k: 2,
            rows: [
                CBv2MTPRoundInFlight.VerifyRow(
                    id: id, storageRows: dep.storageRows,
                    assistantState: assistantState, freeSpan: nil)
            ],
            acceptancePacket: dep.acceptancePacket,
            draftIDs: dep.draftIDs,
            lastHidden: dep.lastHidden,
            shortlistIDs: nil,
            recurrentEvaluations: [id: [dep.recurrentEvaluation]],
            policyTopTwoValues: nil,
            hasAcceptMask: false)
        verify.hasSiblingFlag = dep.hasSiblingFlag

        let step = CBv2InFlightStep(
            assignments: [(id: id, numTokens: 3)],
            participants: [id],
            sampledRows: [],
            sampledTokens: nil,
            sampledReadback: nil,
            evalTargets: [],
            computedRanges: [id: adopted.startOffset ..< (adopted.startOffset + 3)],
            wallStartedNanos: wallStartedNanos)
        step.mtpRound = CBv2MTPRoundInFlight(
            verify: verify,
            seedRows: [],
            seedHidden: nil,
            seedPolicyTopTwoValues: nil,
            committedObservationRows: [],
            committedObservationArrays: [],
            prefillCarries: [],
            prefillCarryTopTwoValues: nil)
        step.forwardShapes = shapes
        shapes?.attach()
        return (step, measurement)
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
