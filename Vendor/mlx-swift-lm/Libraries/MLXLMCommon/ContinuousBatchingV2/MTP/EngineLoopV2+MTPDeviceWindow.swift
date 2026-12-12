// One optional target lookahead. The scheduler, assistant and live recurrent
// owner still see one ordinary MTP transaction at a time.
import Foundation
import MLX
import MLXFast
import os

package struct CBv2MTPDeviceDraft {
    let ids: MLXArray
    let limit: MLXArray?
    let sibling: MLXArray?

    package init(ids: MLXArray, limit: MLXArray?, sibling: MLXArray?) {
        self.ids = ids
        self.limit = limit
        self.sibling = sibling
    }
}

package protocol CBv2MTPDeviceDraftProvider {
    func previewVerifyDraft(
        state: any CBv2MTPRequestState, needsSibling: Bool
    ) -> CBv2MTPDeviceDraft?
}

/// With width 3 the next query starts at S+1, S+2 or S+3. Column two
/// means either two accepts, or ONE accept on the second sibling branch.
/// Consume the same masked int32 packet the host walks, never raw draft IDs.
private let verifyOutcome = MLXFast.metalKernel(
    name: "cbv2_verify_device_window",
    inputNames: ["packet", "base"], outputNames: ["positions", "column", "seed", "promote"],
    source: """
        const bool sib = HAS_SIB && packet[5] != 0;
        const bool first = packet[0] == packet[2];
        const bool second = sib && !first && packet[1] == packet[2];
        const int acc = sib ? int(first || second)
                            : int(first) * (1 + int(packet[1] == packet[3]));
        const int col = second ? 2 : acc;
        column[0] = col;
        promote[0] = int(second);
        seed[0] = max(0, packet[2 + col]);
        for (int i = 0; i < 3; ++i) positions[i] = base[0] + 1 + acc + i;
        """)

/// A winning second sibling occupies S+2, the first slot its successor
/// overwrites. Copy it into S+1 behind the group's last write and before any
/// successor reads. Both slots are in one page by construction. Each record
/// belongs to a distinct private page. The group fence chains all segments.
private let promoteVerifySibling = MLXFast.metalKernel(
    name: "cbv2_verify_device_promote",
    inputNames: ["storage", "records", "promote", "previous"], outputNames: ["witness"],
    source: """
        const uint d = thread_position_in_grid.x;
        const uint h = thread_position_in_grid.y;
        const uint r = thread_position_in_grid.z;
        if (d == 0 && h == 0 && r == 0) witness[0] = previous[0] + 1;
        if (!promote[0]) return;
        const int page = records[r * 3 + 1], slot = records[r * 3 + 2];
        const size_t dst = (((size_t)page * H + h) * S + slot) * D + d;
        device T* out = storage;
        out[dst] = storage[dst + D];
        out[VBASE + dst] = storage[VBASE + dst + D];
        """, ensureRowContiguous: false, mutableInputs: ["storage"])

/// Select one row of six pairs of packed captures. A group occupies 25 buffer
/// bindings (one column, twelve inputs and twelve outputs). Each thread copies
/// a scalar without converting it. No concatenation of the three-row stacks.
private let selectVerifyStates = MLXFast.metalKernel(
    name: "cbv2_verify_select_states",
    inputNames: ["column", "c0", "s0", "c1", "s1", "c2", "s2", "c3", "s3", "c4", "s4", "c5", "s5"],
    outputNames: ["co0", "so0", "co1", "so1", "co2", "so2", "co3", "so3", "co4", "so4", "co5", "so5"],
    source: """
        const uint i = thread_position_in_grid.x;
        const uint layer = thread_position_in_grid.y;
        const bool conv = i < CONV;
        const uint dst = conv ? i : i - CONV;
        const uint src = uint(column[0]) * (conv ? CONV : SSM) + dst;
        switch (layer) {
            case 0: if (conv) co0[dst] = c0[src]; else so0[dst] = s0[src]; break;
            case 1: if (conv) co1[dst] = c1[src]; else so1[dst] = s1[src]; break;
            case 2: if (conv) co2[dst] = c2[src]; else so2[dst] = s2[src]; break;
            case 3: if (conv) co3[dst] = c3[src]; else so3[dst] = s3[src]; break;
            case 4: if (conv) co4[dst] = c4[src]; else so4[dst] = s4[src]; break;
            case 5: if (conv) co5[dst] = c5[src]; else so5[dst] = s5[src]; break;
        }
        """)

/// Scoped to synchronous graph construction, including all early layer submits.
package final class CBv2MTPDeviceWindow: @unchecked Sendable {
    @TaskLocal package static var current: CBv2MTPDeviceWindow?
    package let positions: MLXArray
    let minimumStart: Int
    let column: MLXArray
    let seed: MLXArray
    let promote: MLXArray

    static func selectedStates(
        _ layers: [CBv2RecurrentLayerState], column: MLXArray
    ) -> [CBv2RecurrentLayerState]? {
        guard layers.count.isMultiple(of: 6), let c = layers.first?.conv,
            let s = layers.first?.ssm, c.shape.first == 3, s.shape.first == 3,
            c.size >= 9, s.size >= 9, c.size + s.size <= Int(Int32.max)
        else { return nil }
        let conv = c.size / 3, ssm = s.size / 3
        let cShape = c.shape, sShape = s.shape
        let outputs = [[1] + Array(cShape.dropFirst()), [1] + Array(sShape.dropFirst())]
        let outputShapes = Array(repeating: outputs, count: 6).flatMap { $0 }
        let types = Array(repeating: [c.dtype, s.dtype], count: 6).flatMap { $0 }
        var result: [CBv2RecurrentLayerState] = []
        result.reserveCapacity(layers.count)
        for base in stride(from: 0, to: layers.count, by: 6) {
            var inputs = [column]
            inputs.reserveCapacity(13)
            for layer in layers[base ..< base + 6] {
                guard let x = layer.conv, let y = layer.ssm, x.shape == cShape, y.shape == sShape,
                    x.dtype == c.dtype, y.dtype == s.dtype else { return nil }
                inputs.append(x)
                inputs.append(y)
            }
            let out = selectVerifyStates(
                inputs, template: [("CONV", conv), ("SSM", ssm)],
                grid: (conv + ssm, 6, 1), threadGroup: (min(256, conv + ssm), 1, 1),
                outputShapes: outputShapes, outputDTypes: types)
            for index in stride(from: 0, to: 12, by: 2) {
                result.append(.init(conv: out[index], ssm: out[index + 1]))
            }
        }
        return result
    }

    init(start: Int, verify: CBv2MTPRoundInFlight.Verify) {
        minimumStart = start + 1
        let meta = verifyOutcome(
            [verify.acceptancePacket, MLXArray([Int32(start)])],
            template: [("HAS_SIB", verify.hasSiblingFlag)],
            grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[1, 3], [1], [1, 1], [1]],
            outputDTypes: [.int32, .int32, .int32, .int32])
        positions = meta[0]
        column = meta[1]
        seed = meta[2]
        promote = meta[3]
    }

    func stagePromotions(_ rows: [PagedSequenceKV]) {
        let groups = Dictionary(grouping: rows) { ObjectIdentifier($0.pool.group($0.groupKey)) }
        for batch in groups.values {
            let group = batch[0].pool.group(batch[0].groupKey)
            let slots = batch.map { $0.physicalSlot(position: minimumStart) }
            let h = group.key.kvHeads, d = group.key.headDim
            for (segment, triples) in PagedSegmentTransfers.buckets(group: group, slots: slots) {
                group.writeFence = promoteVerifySibling(
                    [segment.storage, PagedSegmentTransfers.records(triples), promote, group.writeFence],
                    template: [
                        ("T", group.dtype), ("H", h), ("D", d), ("S", group.pageSize),
                        ("VBASE", segment.valueOffset),
                    ],
                    grid: (d, h, triples.count / 3), threadGroup: (min(d, 256), 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])[0]
            }
        }
    }
}

/// Lives for a single engineStep, never across a scheduler yield. Holding
/// the private owner also keeps the fork evaluation's unowned owner alive.
final class CBv2MTPStagedVerify {
    let id: CBv2RequestID
    let rows: [PagedSequenceKV]
    let minimumStart: Int
    let tableVersions: [Int]
    let parentGeneration: UInt64
    let draft: CBv2MTPDeviceDraft
    let owner: CBv2RecurrentRequestState
    let fork: CBv2RecurrentRequestState
    let packet: MLXArray
    let hidden: MLXArray
    let roots: [MLXArray]
    let shapes: CBv2ForwardShapeStep?
    var confirmed: (start: Int, seed: Int, column: Int)?

    init(id: CBv2RequestID, rows: [PagedSequenceKV], draft: CBv2MTPDeviceDraft,
        minimumStart: Int, tableVersions: [Int], parentGeneration: UInt64,
        owner: CBv2RecurrentRequestState, fork: CBv2RecurrentRequestState,
        packet: MLXArray, hidden: MLXArray, roots: [MLXArray], shapes: CBv2ForwardShapeStep?)
    {
        self.id = id
        self.rows = rows
        self.minimumStart = minimumStart
        self.tableVersions = tableVersions
        self.parentGeneration = parentGeneration
        self.draft = draft
        self.owner = owner
        self.fork = fork
        self.packet = packet
        self.hidden = hidden
        self.roots = roots
        self.shapes = shapes
    }

    /// A replacement table can still belong to the same Swift row. Recheck
    /// every binding before opening a generation or advancing any cursor.
    func matchesRows(_ metadata: CBv2MTPRoundInFlight.VerifyRow, start: Int) -> Bool {
        guard metadata.storageRows.count == rows.count,
            (minimumStart ... minimumStart + 2).contains(start) else { return false }
        for i in rows.indices {
            let row = rows[i]
            guard (metadata.storageRows[i] as AnyObject) === row, !row.isReleased,
                row.tableVersion == tableVersions[i], row.speculativeBase == start,
                row.absoluteOffset == start, row.frozenHighWater <= start,
                start + 3 <= row.maxLength, !row.pool.writeValidation.isFaulted
            else { return false }
        }
        return true
    }
}

extension EngineLoopV2 {
    private static let chainVerifyEnabled = {
        let raw = ProcessInfo.processInfo.environment["INKLING2_CHAIN_VERIFY"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    private static let chainTrace = OSSignposter(subsystem: "com.darkbloom.engine", category: "cbv2")

    /// A plain draft cannot be reused if the scheduler chooses a prompt
    /// continuation. Prove that no such continuation exists *before* writing
    /// any KV, without indexing unconfirmed tokens in the shared suffix store.
    ///
    /// At most three new tokens are appended. A match of length N therefore
    /// includes the last N-3 known tokens. Its previous occurrence must end
    /// at least two tokens earlier, even for overlapping matches, since every
    /// eligible lookup needs at least two continuation tokens.
    static func canExcludeNextLookup(_ tokens: [Int], minimum: Int) -> Bool {
        if minimum == 0 { return true }
        guard minimum > 3 else { return false }
        let known = minimum - 3
        let prior = tokens.dropLast(2)
        guard prior.count >= known, let last = tokens.last else { return true }
        if known == 1 { return !prior.contains(last) }
        let suffix = tokens.suffix(known)
        for end in stride(from: prior.count - 1, through: known - 1, by: -1) {
            if tokens[end] == last,
                tokens[(end + 1 - known) ... end].elementsEqual(suffix) { return false }
        }
        return true
    }

    /// Called immediately before the parent's acceptance readback. No scheduler
    /// mutation, assistant adoption or live recurrent bind is allowed here.
    func stageNextVerify(_ step: CBv2InFlightStep, beforeWrites: () -> Void) throws {
        guard Self.chainVerifyEnabled, cbv2MTPSkipDoubleSubmitEnabled,
            let mtp, mtp.stagedVerify == nil, mtp.chainBudget.canLaunch,
            step.participants.count == 1, step.discard.isEmpty, nativeShutdownState == nil,
            completeCheckpointCapture == nil, hybridPrefixCache == nil, residentPrefixBackend == nil,
            let round = step.mtpRound, round.committedObservationRows.isEmpty,
            round.seedHidden == nil, round.prefillCarries.isEmpty,
            let v = round.verify, v.rows.count == 1, v.k == 2, !v.skippedDrafter,
            v.constraintLogits == nil, v.logprobs == nil, v.diagnostics.isEmpty,
            !v.hasAcceptMask, v.shortlistIDs == nil, v.policyTopTwoValues == nil,
            v.acceptancePacket.size == (v.hasSiblingFlag ? 6 : 5),
            mtp.usesRequestStatefulDrafter, mtp.config.fixedDraftTokens == 2, !mtp.usesFastAdaptiveDepth,
            mtp.config.acceptance == .exact, !mtp.usesMarginalPolicy,
            [.rectangularExact, .rectangular].contains(mtp.config.verificationMode),
            let preview = mtp.drafter as? any CBv2MTPDeviceDraftProvider,
            let assistant = v.rows[0].assistantState, v.rows[0].freeSpan == nil,
            let rec = scheduler.record(for: v.rows[0].id), !rec.cancelRequested, !rec.isPaused,
            rec.request.maxTokens - rec.generatedTokenCount >= 6,
            rec.request.positionState == nil, rec.request.tokenConstraint == nil,
            rec.request.reasoningBudget == nil, rec.request.stopStrings.isEmpty,
            rec.request.sampling.temperature < LogitsPipelineV2.greedyEpsilon,
            rec.request.sampling.topLogprobs == 0, rec.request.sampling.logitBias.isEmpty,
            !CBv2MTPVerifyPenalties.appliesAny(rec.request.sampling), logitDiagnostic == nil,
            let owner = recurrentStates[rec.id], v.recurrentEvaluations[rec.id]?.count == 1,
            let start = step.computedRanges[rec.id]?.lowerBound,
            start >= 0, start <= Int(Int32.max) - 6, rec.numComputedTokens == start + 3,
            rec.tokens.count == start + 1,
            !Self.mtpPromptLookupEnabled
                || Self.canExcludeNextLookup(rec.tokens, minimum: Self.mtpLookupMinN),
            let rows = v.rows[0].storageRows as? [PagedSequenceKV], !rows.isEmpty,
            rows.allSatisfy({ $0.canStageVerify(after: start) }),
            let draft = preview.previewVerifyDraft(state: assistant, needsSibling: v.hasSiblingFlag)
        else { return }

        let shapes = beginForwardShapeStep()
        defer { endForwardShapeStep(shapes) }
        let trace = Self.chainTrace
        let parent = step.wallStartedNanos
        let span = CBv2StepProfiler.enabled ? trace.beginInterval(
            "MTPDeviceVerify", id: trace.makeSignpostID(),
            "parent=\(parent, privacy: .public)") : nil
        defer { if let span { trace.endInterval("MTPDeviceVerify", span) } }
        try withSpeculativeCommandBuffers {
            let window = CBv2MTPDeviceWindow(start: start, verify: v)
            guard let fork = owner.forkVerify(column: window.column) else { return }
            let work = CBv2MTPRowWork(
                rec: rec, start: start + 1, count: 3, samples: true,
                isDecode: false, isSeed: false, carry: nil, historyCarry: nil)
            let tableVersions = rows.map(\.tableVersion)
            beforeWrites()
            if v.hasSiblingFlag { window.stagePromotions(rows) }
            let target = try CBv2MTPDeviceWindow.$current.withValue(window) {
                try CBv2MTPSiblingVerifyFlag.$current.withValue(draft.sibling.map { .init($0) }) {
                    try CBv2MTPVerificationRowLimit.$current.withValue(draft.limit.map { .init($0) }) {
                        try mtpBuildTargetVerification(
                            columns: [window.seed], draftBlock: draft.ids, rows: [work],
                            driver: mtp, verifyFork: fork.state)
                    }
                }
            }
            let packet = Self.mtpAcceptancePacket(
                target: target, draftIDs: draft.ids, rowLimit: draft.limit,
                siblingFlag: draft.sibling, k: 2)
            let roots = [packet, target.hidden] + target.cacheInnerState
            let staged = CBv2MTPStagedVerify(
                id: rec.id, rows: rows, draft: draft,
                minimumStart: window.minimumStart, tableVersions: tableVersions,
                parentGeneration: fork.parent, owner: owner, fork: fork.state,
                packet: packet, hidden: target.hidden, roots: roots, shapes: shapes)
            try withError { fault in
                asyncEval(roots)
                try fault.check()
            }
            shapes?.attach()
            mtp.stagedVerify = staged
            mtp.chainBudget.launched()
            CBv2StepProfiler.record("v2.mtp.chain.launched", seconds: 0)
        }
    }

    func discardStagedVerify() {
        guard let mtp, let staged = mtp.stagedVerify else { return }
        mtp.stagedVerify = nil
        // No consumer will fence these writes. Complete before reusing pages.
        eval(staged.roots)
        CBv2CoreInstrumentation.recordHostSync()
        mtp.chainBudget.discarded()
        CBv2StepProfiler.record("v2.mtp.chain.discarded", seconds: 0)
    }

    func takeStagedVerify(
        _ work: CBv2MTPRowWork, metadata: CBv2MTPRoundInFlight.VerifyRow,
        draftIDs: MLXArray, limit: MLXArray?, sibling: MLXArray?
    ) throws -> CBv2MTPRoundInFlight.Verify? {
        guard let mtp, let staged = mtp.stagedVerify, staged.id == metadata.id,
            let carry = work.carry, let confirmed = staged.confirmed,
            confirmed.start == carry.kvOffset, confirmed.seed == carry.token,
            work.start == carry.kvOffset, work.count == 3,
            staged.draft.ids === draftIDs, staged.draft.limit === limit,
            staged.draft.sibling === sibling, recurrentStates[metadata.id] === staged.owner,
            staged.matchesRows(metadata, start: work.start),
            let generation = try staged.owner.adoptVerify(
                from: staged.fork, parent: staged.parentGeneration, column: confirmed.column)
        else { return nil }

        for row in staged.rows { row.prepareFusedDecodeWrites(count: 3) }
        try staged.rows[0].pool.writeValidation.check()
        for cache in eagerCaches(rowStates: [kvStates[metadata.id]!]) {
            (cache as? PagedLayerCache)?.adoptChainedVerify()
        }
        mtp.stagedVerify = nil
        mtp.recordVerificationStrategy(rectangular: true)
        CBv2StepProfiler.record("v2.mtp.chain.adopted", seconds: 0)
        var verify = CBv2MTPRoundInFlight.Verify(
            k: 2, rows: [metadata], acceptancePacket: staged.packet, draftIDs: draftIDs,
            lastHidden: staged.hidden, shortlistIDs: nil,
            recurrentEvaluations: [metadata.id: [generation]], policyTopTwoValues: nil,
            hasAcceptMask: false)
        verify.hasSiblingFlag = sibling != nil
        verify.targetSubmitted = true
        return verify
    }
}
