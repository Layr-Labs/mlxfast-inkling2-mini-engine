// EngineLoopV2+MTP.swift
//
// Orchestrates one MTP engine step. Eligibility and planning, graph
// construction, finalize-time acceptance, and controller measurement live in
// focused sibling extensions. MTP steps never use compiled decode or chain.

import Foundation
import MLX

extension EngineLoopV2 {

    // Post-verify DSpark cannot run through deferred lookup history. Only
    // borrow read-fenced history. Never start a second transaction.
    private func previewNextLookup(
        _ verify: CBv2MTPRoundInFlight.Verify, driver: CBv2MTPRoundDriver
    ) throws -> CBv2MTPLookupPreview? {
        guard Self.mtpPostVerifySpeculationEnabled, Self.mtpLookupSpecMode == 2,
            driver.usesBurstDepth, nativeShutdownState == nil,
            verify.rows.count == 1, !verify.hasSiblingFlag, !verify.hasAcceptMask,
            verify.constraintLogits == nil, verify.logprobs == nil, verify.diagnostics.isEmpty,
            verify.shortlistIDs == nil, verify.rows[0].freeSpan == nil,
            let rec = scheduler.record(for: verify.rows[0].id),
            !rec.cancelRequested, !rec.isPaused, rec.request.positionState == nil,
            rec.pendingSamples == 4, rec.request.maxTokens - rec.generatedTokenCount >= 8,
            let state = verify.rows[0].assistantState,
            let bound = (cacheProvider as? CBv2LayerCacheBank)?.kvCaches, bound.count >= 2,
            let a = bound[0] as? PagedLayerCache, let b = bound[1] as? PagedLayerCache,
            let projector = driver.drafter as? any CBv2MTPLookupProjecting,
            let workspace = projector.takeLookupWorkspace()
        else { return nil }

        defer { projector.returnLookupWorkspace() }
        guard let ids = CBv2MTPLookupPreview.predict(rec.tokens) else { return nil }
        return try CBv2MTPVerificationRowLimit.$current.withValue(.init(Self.mtpLookupRowLimit)) {
            guard let recurrent = recurrentStates[rec.id],
                let history = CBv2LookupHistory(
                    rows: verify.rows[0].storageRows, state: recurrent, start: rec.numComputedTokens),
                history.bindLookupTables([a, b]),
                let prefix = projector.lookupPrefix(ids: ids, history: history, state: state, workspace: workspace)
            else { return nil }
            // After publishing a read edge, propagate any submission error
            // through the engine's normal failed-step drain.
            try withSpeculativeCommandBuffers {
                try withError { fault in
                    history.publishReadEdges()
                    prefix.publishReuseEdges()
                    asyncEval(prefix.roots)
                    try fault.check()
                }
            }
            return CBv2MTPLookupPreview(rec, state, ids: ids, prefix: prefix)
        }
    }

    /// Execute a plan containing MTP work. Graph construction includes seed
    /// decodes, frozen-KV drafting, target-authoritative verification, ordinary
    /// decode neighbors, and per-request prefill chunks.
    func executeMTPRound(_ plan: CBv2StepPlan) throws -> CBv2InFlightStep? {
        try requireNativeWork()
        let nativeMark = nativeShutdownState?.rootMark ?? 0
        guard let mtp else { return try executeMixed(plan) }
        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        let wallStartedNanos = DispatchTime.now().uptimeNanoseconds
        launchClockNanos = wallStartedNanos
        defer { launchClockNanos = 0 }

        // A per-row reserve retry can demote a round after the step-global
        // preflight. Demote all round rows so the target still sees one L=1
        // batch, and refund every speculative suffix before graph build.
        let demoteAllRounds = plan.assignments.contains { assignment in
            guard let k = mtp.roundMark(for: assignment.id) else { return false }
            return assignment.numTokens != 1 + k
        }
        if demoteAllRounds {
            mtpRecordSchedulerDemotions(plan)
        }

        let buildStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
        let work = mtpPrepareRoundWork(
            plan, driver: mtp, demoteAllRounds: demoteAllRounds,
            launchNanos: wallStartedNanos)
        guard !work.isEmpty else {
            // Undo optimistic scheduler advances before pending samples can
            // block waiting admission.
            _ = nativeCommit { scheduler.rollback(plan) }
            return nil
        }
        let pagedMTPWork: CBv2NativePagedMTPWork?
        do {
            pagedMTPWork = try CBv2NativePagedMTPWork.make(
                backend: backend, states: kvStates, work: work, driver: mtp)
        } catch let refusal as CBv2StepScratchRefusal {
            // Nothing was built: hand every consumed carry back so the
            // deferred rows resume exactly where they stood.
            _ = nativeCommit {
                for row in work {
                    if let carry = row.carry { mtp.restoreConsumedCarry(carry, for: row.rec.id) }
                }
            }
            throw refusal
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.mtp.prepare", seconds: CFAbsoluteTimeGetCurrent() - buildStart)
        }
        do {
            // Timing stamps mirror `executeMixed`: admission was stamped in
            // `mtpPrepareRoundWork` (before `ensureKVState`); solo prefill
            // chunks are stamped inside `mtpBuildRoundGraph`, where each row's
            // multimodal input is already bound (MTP rounds never pack). Only
            // the decode-shaped one-token prompt chunk is stamped here: one
            // compare per decode row, no lookup, no allocation.
            for row in work where row.isDecode && row.start < row.rec.request.promptTokens.count {
                row.rec.stampPrefillChunkLaunch(
                    tokens: 1, packed: false, vision: false, stripe: false,
                    launchNanos: wallStartedNanos)
            }

            let graphStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            let graph = try CBv2NativePagedMTPWork.withConstruction(pagedMTPWork) {
                try mtpBuildRoundGraph(work, driver: mtp, launchNanos: wallStartedNanos)
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.build", seconds: CFAbsoluteTimeGetCurrent() - graphStart)
            }
            scheduler.markPendingSamples(ids: graph.sampledRows)
            if let verify = graph.verify {
                scheduler.markPendingSamples(
                    counts: verify.rows.map { (id: $0.id, count: 1 + verify.k) })
            }
            mtp.recordSeedSteps(graph.seedRows.count)

            let step = CBv2InFlightStep(
                assignments: work.map { (id: $0.rec.id, numTokens: $0.count) },
                participants: Set(work.map(\.rec.id)),
                sampledRows: graph.sampledRows,
                sampledTokens: graph.sampledTokens,
                sampledReadback: graph.sampledReadback,
                evalTargets: graph.prefillEvalTargets,
                computedRanges: Dictionary(
                    uniqueKeysWithValues: work.map {
                        ($0.rec.id, $0.start ..< ($0.start + $0.count))
                    }),
                wallStartedNanos: wallStartedNanos)
            step.logprobSegments = graph.logprobSegments
            step.logitDiagnostics = graph.diagnostics
            step.recurrentEvaluations = graph.recurrentEvaluations
            if hybridPrefixCache != nil || completeCheckpointCapture != nil {
                step.recurrentCheckpointChunkSizes = Dictionary(
                    uniqueKeysWithValues: work.map { ($0.rec.id, $0.rec.plannedPrefillChunkSize) })
            }
            if graph.verify != nil || !graph.seedRows.isEmpty
                || !graph.committedObservationRows.isEmpty
            {
                step.mtpRound = CBv2MTPRoundInFlight(
                    verify: graph.verify,
                    seedRows: graph.seedRows,
                    seedHidden: graph.seedHidden,
                    seedPolicyTopTwoValues: graph.seedPolicyTopTwoValues,
                    committedObservationRows: graph.committedObservationRows,
                    committedObservationArrays: graph.committedObservationArrays,
                    prefillCarries: graph.prefillCarries,
                    prefillCarryTopTwoValues: graph.prefillCarryTopTwoValues)
            }
            step.forwardShapes = shapes
            step.nativePagedMTPWork = pagedMTPWork
            // Capture historical target windows before any later step can mutate
            // their rings. The settled assistant is attached after its real
            // observation fence; this boundary never snapshots speculative state.
            let historicalRoots = try prepareHistoricalCheckpoints(step)
            var evaluationTargets =
                graph.asyncEvalTargets + historicalRoots + (pagedMTPWork?.evaluationTargets ?? [])
            // Co-submit only immutable work. Scope the handle to this verify,
            // including on submission failure, cancellation and fallback.
            var earlyContext: MLXArray?
            if let verify = graph.verify, (verify.k == 2 || verify.k == 3), !verify.skippedDrafter,
                Self.mtpPostVerifySpeculationEnabled, nativeShutdownState == nil,
                verify.rows.count == 1, !verify.hasAcceptMask,
                verify.shortlistIDs == nil, verify.constraintLogits == nil,
                verify.rows[0].freeSpan == nil, let state = verify.rows[0].assistantState,
                let projector = mtp.drafter as? any CBv2MTPEarlyProjecting,
                let projected = projector.projectVerifyFeatures(
                    verify.lastHidden, depth: verify.k, requestState: state)
            {
                earlyContext = projected
                evaluationTargets.append(projected)
            }
            retainNativeWork(
                evaluationTargets,
                owners: [step]
                    + graph.committedObservationRows.map { $0.assistantState as AnyObject }
                    + (graph.verify?.rows.compactMap { $0.assistantState.map { $0 as AnyObject } }
                        ?? []))
            try requireNativeWork()
            let submitStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            try withError { fault in
                asyncEval(evaluationTargets)
                try fault.check()
            }
            evaluationTargets.removeAll(keepingCapacity: false)
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.asyncEval.submit", seconds: CFAbsoluteTimeGetCurrent() - submitStart)
            }
            pagedMTPWork?.publish()
            try nativeWorkSubmitted()
            if let verify = graph.verify {
                mtpSpeculateAfterVerify(verify, driver: mtp, earlyContext: earlyContext)
                if verify.skippedDrafter, verify.k == 3, work.count == 1 {
                    step.mtpRound?.lookupPreview = try previewNextLookup(verify, driver: mtp)
                }
            }
            if CBv2StepProfiler.enabled {
                CBv2StepProfiler.record(
                    "v2.mtp.launch.total", seconds: CFAbsoluteTimeGetCurrent() - buildStart)
            }
            step.nativeRootIDs = nativeShutdownState?.rootIDs(since: nativeMark) ?? []
            shapes?.attach()
            return step
        } catch {
            // The graph-build/submission scope has unwound. Retire only after
            // actual drain; a failed required fence keeps all native owners.
            pagedMTPWork?.discardAfterBuildFailure()
            throw error
        }
    }
}
