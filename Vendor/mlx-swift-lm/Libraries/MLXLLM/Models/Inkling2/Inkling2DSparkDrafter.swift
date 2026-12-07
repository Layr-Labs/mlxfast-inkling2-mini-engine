import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// CBv2 request-stateful adapter for the Inkling 2 DSpark drafter.
///
/// The target hands every committed position's four captured features
/// (`target_layer_ids`, concatenated: [1, n, 4 * hidden]) through
/// observations, the round seed, and `finalizeRound`. They become the
/// drafter's context K/V in a private paged cache (layers 0 and 2 slide over
/// 1024 positions, layer 1 is full). The first `draftStep` of a round runs the
/// whole block forward and the base logits; each step then advances the
/// Markov head by one token. Context is append-only: drafts never enter the
/// cache, so nothing is rolled back.
public final class Inkling2DSparkDrafter: CBv2MTPRequestStatefulDrafter, @unchecked Sendable {
    public let model: Inkling2DSparkModel
    public let target: any Inkling2DSparkTarget
    public let head: Inkling2DSparkFoldedHead
    private let identity: ObjectIdentifier
    private let draftLimit: Int
    private let verificationMode: CBv2MTPVerificationMode?
    private let perRowCommit: Bool
    private let speculativeBatch: Int?
    /// Positions written per context chunk (the paged windowed write bound).
    static let contextChunk = 512
    /// Test seam: every prefix capture is refused (a lost checkpoint, never a
    /// changed request). Off in production.
    var refusesPrefixCaptureForTesting = false
    /// Certified draft selection over the target's certified head
    /// (`Inkling2DSparkCertifiedUnembed`): the full product's drafts from the
    /// int6 proxy and the rows in reach. Alone it saved about 0.6 ms of GPU per
    /// round but added more host build than that to the exposed draft build, so
    /// rounds were not faster (M5 Max, 2026-11-21); it now runs with
    /// `pipelinedSubmission`. On unless `DARKBLOOM_INKLING2_DSPARK_CERTIFIED` is
    /// 0, off, false or no. Tests set `certifiedOverride`.
    @TaskLocal static var certifiedOverride: Bool? = nil
    static let certifiedFromEnvironment = environmentDefaultOn(
        "DARKBLOOM_INKLING2_DSPARK_CERTIFIED")
    static var certifiedUnembedEnabled: Bool { certifiedOverride ?? certifiedFromEnvironment }

    /// Opt-in switches: "1", "true", "on" or "yes" turn one on; unset is off.
    static func environmentSwitch(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }

    /// Opt-out switches: unset or empty is on; "0", "false", "off" or "no" turn one off.
    static func environmentDefaultOn(_ name: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[name]?.lowercased(), !raw.isEmpty
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    /// Certified rounds submit their context writes, block forward and base-logit
    /// bounds before building the Markov chain, so the GPU starts them while the
    /// host builds the rest. Values are unchanged; only submission order moves.
    /// Measured alone: rounds were not faster (M5 Max and M3 Ultra, 2026-11-21;
    /// slower at depth 7). On unless `DARKBLOOM_INKLING2_DSPARK_PIPELINED` is 0,
    /// off, false or no; the full (uncertified) path never pipelines.
    static let pipelinedSubmission = environmentDefaultOn("DARKBLOOM_INKLING2_DSPARK_PIPELINED")
    /// Step-0 hidden-space folding (`u0 = bf16(block[0] + hiddenOut(latent_0))`), eliminating
    /// the entire 103 MB Step-0 `foldWeight` read! `DARKBLOOM_INKLING2_DSPARK_U0_LINEAR=0` off.
    static let u0LinearEnabled = environmentDefaultOn("DARKBLOOM_INKLING2_DSPARK_U0_LINEAR")

    /// The full path's Markov chain (`markovStep` then `draftTokens`, per
    /// step) as one compiled function: the same ops at their traced dtypes
    /// (fused kernels keep every op's dtype), so the same drafts, built with
    /// one call per round instead of about 29 ops per step and run in fewer
    /// kernels. MLX traces it once per (rows, depth); a new pair pays one
    /// trace on its first round. Off unless
    /// `DARKBLOOM_INKLING2_DSPARK_COMPILED_CHAIN=1`: the draft build fell by
    /// only 0.05-0.15 ms and rounds stayed within noise (M5 Max and M3 Ultra,
    /// 2026-11-21). Tests set `compiledChainOverride`.
    @TaskLocal static var compiledChainOverride: Bool? = nil
    static let compiledChainFromEnvironment = environmentSwitch(
        "DARKBLOOM_INKLING2_DSPARK_COMPILED_CHAIN")
    static var compiledChainEnabled: Bool { compiledChainOverride ?? compiledChainFromEnvironment }

    /// A multi-row round runs each row's block forward over that row's own
    /// context, then stacks the blocks: no right-padding of every row's
    /// context K/V to the longest row, no cross-row concatenation and no
    /// padding mask. Each row's block is the one its lone round builds; the
    /// padded batch can move a draft across a bf16 near-tie, so only drafts
    /// can differ, never a committed token (acceptance is exact). Off unless
    /// `DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS=1` until it is measured: it
    /// trades one copy of every row's context per layer for one block
    /// forward per row. Tests set `rowBlocksOverride`.
    @TaskLocal static var rowBlocksOverride: Bool? = nil
    static let rowBlocksFromEnvironment = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS")
    static var rowBlocksEnabled: Bool { rowBlocksOverride ?? rowBlocksFromEnvironment }

    /// [context [B, depth, 3r] fp32, seeds [B] int32, base logits [B, depth, padded] bf16]
    /// -> [drafts [B, depth] int32]. Built in `init`, not lazily: a drafter
    /// may serve several engines, and Swift's lazy initialisation is not
    /// thread-safe (MLX guards the compiled function's own trace cache).
    private let compiledChain: ([MLXArray]) -> [MLXArray]

    /// The full path's chain, op by op (the compiled function's body).
    static func markovChain(
        model: Inkling2DSparkModel, head: Inkling2DSparkFoldedHead, context: MLXArray,
        seeds: MLXArray, base: MLXArray
    ) -> MLXArray {
        var markov = model.initialMarkovState(batch: context.dim(0))
        var previous = seeds
        var drafts: [MLXArray] = []
        for step in 0 ..< context.dim(1) {
            let next = model.markovStep(
                state: markov, previous: previous, context: context[0..., step, 0...])
            markov = next.state
            previous = model.draftTokens(
                base: base[0..., step, 0...], latent: next.latent, head: head)
            drafts.append(previous)
        }
        return stacked(drafts, axis: 1)
    }

    /// Benchmark seam for round anatomy: drafts are constant zeros with no
    /// block forward or Markov chain (the round's own bookkeeping still runs),
    /// so a round costs the target's verify window alone. Off in production.
    public var benchmarkNullDrafts = false

    /// - Parameters:
    ///   - targetIdentity: must equal the bound steppable model's
    ///     `mtpTargetIdentity`; defaults to the target object.
    ///   - requiredVerificationMode / commitsAcceptedPrefixPerRow: the
    ///     target's verification guarantees, passed through to the engine.
    public init(
        model: Inkling2DSparkModel, target: any Inkling2DSparkTarget,
        head: Inkling2DSparkFoldedHead? = nil, targetIdentity: ObjectIdentifier? = nil,
        maximumDraftTokens: Int? = nil,
        requiredVerificationMode: CBv2MTPVerificationMode? = nil,
        commitsAcceptedPrefixPerRow: Bool = false, maximumSpeculativeBatch: Int? = nil
    ) {
        self.model = model
        self.target = target
        var folded = head ?? model.foldHead(unembedding: target.dsparkUnembedWeight)
        if folded.certified == nil, Self.certifiedUnembedEnabled,
            let certified = target.dsparkCertifiedHead(),
            certified.rows == folded.unembedding.dim(0),
            certified.columns == folded.unembedding.dim(1)
        {
            let unembed = Inkling2DSparkCertifiedUnembed(
                head: certified, cap: model.configuration.finalLogitSoftcapping,
                vocabularySize: model.configuration.vocabularySize, dtype: model.dtype)
            folded.certified = unembed
            // Compile the per-step reach, select, and selectTop2 kernels at load, not in a timed round.
            let warmRows = MLXArray.zeros([1, certified.columns], dtype: .bfloat16)
            let warmBounds = MLXArray.zeros([1, certified.rows], dtype: .float32)
            let warmBias = MLXArray.zeros([1, certified.rows], dtype: .bfloat16)
            let warmSelect = unembed.select(
                rows: warmRows, lower: warmBounds, upper: warmBounds, bias: warmBias)
            let warmTop2 = unembed.selectTop2(
                rows: warmRows, lower: warmBounds, upper: warmBounds, bias: warmBias,
                marginX100: Inkling2DSparkModel.siblingMarginX100)
            let warmZB = unembed.selectTop2ZeroBias(
                rows: warmRows, lower: warmBounds, upper: warmBounds,
                marginX100: Inkling2DSparkModel.siblingMarginX100)
            let warmZBBayes = unembed.selectTop2ZeroBiasBayes(
                rows: warmRows, lower: warmBounds, upper: warmBounds,
                deltaX100: Inkling2DSparkModel.bayesDeltaX100,
                invTCalX1000: Inkling2DSparkModel.bayesInvTCalX1000,
                marginX100: Inkling2DSparkModel.siblingMarginX100)
            let warmBayes0 = unembed.selectTop2Bayes(
                rows: warmRows, lower: warmBounds, upper: warmBounds, bias: warmBias,
                deltaX100: Inkling2DSparkModel.bayesDeltaX100,
                invTCalX1000: Inkling2DSparkModel.bayesInvTCalX1000,
                marginX100: Inkling2DSparkModel.siblingMarginX100)
            var warmList: [MLXArray] = [
                warmSelect, warmTop2.tokens, warmTop2.top2, warmTop2.useSib,
                warmZB.tokens, warmZB.top2, warmZB.useSib,
                warmZBBayes.tokens, warmZBBayes.p1, warmZBBayes.p2,
                warmBayes0.tokens, warmBayes0.p1, warmBayes0.p2,
            ]
            if Inkling2DSparkModel.csStep1Enabled, let foldNorm = folded.foldNorm,
                folded.foldWeight.dtype == .bfloat16,
                folded.foldBias.dtype == .bfloat16, folded.foldWeight.dim(1) % 8 == 0
            {
                let warmLat = MLXArray.zeros([1, folded.foldWeight.dim(1)], dtype: .bfloat16)
                warmList.append(
                    unembed.selectWithCS(
                        rows: warmRows, lower: warmBounds, upper: warmBounds, latent: warmLat,
                        foldWeight: folded.foldWeight, foldBias: folded.foldBias,
                        foldNorm: foldNorm))
                let warmCSBayes = unembed.selectWithCSBayes(
                    rows: warmRows, lower: warmBounds, upper: warmBounds, latent: warmLat,
                    foldWeight: folded.foldWeight, foldBias: folded.foldBias,
                    foldNorm: foldNorm,
                    deltaX100: Inkling2DSparkModel.bayesStep1DeltaX100,
                    invTCalX1000: Inkling2DSparkModel.bayesInvTCalX1000,
                    marginX100: Inkling2DSparkModel.siblingMarginX100)
                warmList += [warmCSBayes.tokens, warmCSBayes.p1]
            }
            eval(warmList)
        }
        self.head = folded
        self.compiledChain = compile(inputs: [], outputs: [], shapeless: false) {
            [model, folded] args in
            [
                Self.markovChain(
                    model: model, head: folded, context: args[0], seeds: args[1], base: args[2])
            ]
        }
        self.identity = targetIdentity ?? ObjectIdentifier(target)
        let blockDrafts = model.configuration.draftTokens
        self.draftLimit = min(max(maximumDraftTokens ?? blockDrafts, 1), blockDrafts)
        self.verificationMode = requiredVerificationMode
        self.perRowCommit = commitsAcceptedPrefixPerRow
        self.speculativeBatch = maximumSpeculativeBatch
    }

    var configuration: Inkling2DSparkConfiguration { model.configuration }

    // MARK: Policy

    public var mtpTargetIdentity: ObjectIdentifier? { identity }
    public var requiredVerificationMode: CBv2MTPVerificationMode? { verificationMode }
    public var maximumDraftTokens: Int? { draftLimit }
    public var maximumSpeculativeBatch: Int? { speculativeBatch }
    /// Acceptance compares drafts with the target's own (pre-sampled) tokens,
    /// so it is exact at any temperature; drafts stay greedy.
    public var supportsTargetPrefixAcceptance: Bool { true }
    public var commitsAcceptedPrefixPerRow: Bool { perRowCommit }
    public var supportsOrdinaryDecodeHistory: Bool { true }
    public var supportsDepthZeroChaining: Bool { true }

    /// Context K/V of all three layers (bf16), plus queued feature rows held
    /// until the next round writes them.
    public var requestStateBytesPerToken: Int {
        let c = configuration
        let kv = 2 * c.numKeyValueHeads * c.headDim * 2 * c.numHiddenLayers
        return kv + c.featureWidth * 2
    }
    public var requestStateTokenGranularity: Int { CBv2PagedDefaults.pageSize }
    public var requestStateTokenAllocationPadding: Int { configuration.blockSize }

    // MARK: State

    final class PagedState {
        let backend: PagedKVBackend
        let rows: [PagedSequenceKV]
        let caches: [PagedLayerCache]
        let maximumSequenceLength: Int
        private var released = false

        init(configuration c: Inkling2DSparkConfiguration, maximumSequenceLength: Int) throws {
            self.maximumSequenceLength = maximumSequenceLength
            let kinds = (0 ..< c.numHiddenLayers).map { index in
                CBv2LayerKind(
                    attention: c.isLocal(layer: index)
                        ? .slidingWindow(c.slidingWindowSize) : .full,
                    headDim: c.headDim, kvHeads: c.numKeyValueHeads,
                    queryHeads: c.numAttentionHeads, modelLayerIndex: index)
            }
            let pageTokens = CBv2PagedDefaults.pageSize
            let pageBytes = 2 * c.numKeyValueHeads * c.headDim * pageTokens * 2
            let fullPages = (maximumSequenceLength + pageTokens - 1) / pageTokens
            let ringPages =
                (c.slidingWindowSize + CBv2PagedSpeculation.maxSpeculativeSpan
                    + Inkling2DSparkDrafter.contextChunk + pageTokens - 1) / pageTokens
            let pages = kinds.reduce(0) { total, kind in
                if case .full = kind.attention { return total + fullPages + 2 }
                return total + min(fullPages, ringPages) + 2
            }
            let segmentBytes = 4 * 1024 * 1024
            var config = PagedKVPoolConfig(
                capacityBytes: pageBytes * pages + segmentBytes, dtype: .bfloat16,
                maxPrefillChunk: Inkling2DSparkDrafter.contextChunk,
                nominalMaxSequenceLength: maximumSequenceLength,
                segmentSizeBytes: segmentBytes,
                layerDTypes: kinds.map { _ in .bfloat16 })
            // The pool charges its grant whole segments (one poison page
            // each, power-of-two sizes, allocation footprint), more than the
            // pages alone past about 41K tokens: grant the row what it charges.
            guard
                let reservation = PagedKVPool.segmentedRowReservationBytes(
                    layerKinds: kinds, maxLength: maximumSequenceLength, config: config)
            else {
                throw CBv2KVError.backendIneligible(
                    reason: "Inkling2 DSpark pool geometry is invalid")
            }
            config.capacityBytes = max(config.capacityBytes, reservation)
            backend = try PagedKVBackend(layerKinds: kinds, config: config)
            let state = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 0, maxLength: maximumSequenceLength)
            rows = state.map { $0 as! PagedSequenceKV }
            caches = backend.makeLayerCaches()
            for (cache, row) in zip(caches, rows) { cache.setRows([row]) }
        }

        var written: Int { rows[0].absoluteOffset }

        func release() {
            guard !released else { return }
            for cache in caches { cache.setRows([]) }
            backend.release(rows.map { $0 as CBv2SequenceKV? })
            released = true
        }

        deinit { release() }
    }

    final class State: CBv2MTPRequestState {
        let owner: ObjectIdentifier
        var paged: PagedState?
        var committedInputCount = 0
        var stagedInputCount = 0
        var released = false
        /// Feature rows [1, n, featureWidth] queued for the context, in order.
        var pending: [MLXArray] = []
        /// The newest observed row; a round seed carries the same position.
        var frontier: MLXArray?
        var plan: Inkling2DSparkMarkovPlan?
        var markovState: MLXArray?
        var blockHidden: MLXArray?
        var lastSiblingFlag: MLXArray?
        var roots: [MLXArray] = []
        /// L1-hot O(1) CPU suffix-match + Token Recycling cache (20 ns/round, 0 DRAM, 0 sync).
        var suffixCache = SuffixProposalCache()
        var suffixIngestedCount = 0
        /// Set by `discardRound`: the cache already holds the seed's position.
        var seedWritten = false
        /// A prefix checkpoint's context, written at the first flush.
        var restored: Inkling2DSparkPrefixCheckpoint?
        /// Prefix-capture context: the request's prompt, installed once before
        /// observation; observed prompt inputs are its identity evidence.
        var prefixContext: [Int32]?
        var prefixMayInstall = true
        /// True until the first round: only prompt history has been observed.
        var promptOnly = true
        var observedTokens: [MLXArray] = []

        init(owner: ObjectIdentifier) { self.owner = owner }

        var pendingRows: Int { pending.reduce(0) { $0 + $1.dim(1) } }
        var hasPendingPrefillForCostAccounting: Bool {
            paged == nil || pendingRows > 8
        }
        var arrays: [MLXArray] {
            (paged?.caches.flatMap { $0.innerState() } ?? []) + pending
                + [frontier, markovState, blockHidden].compactMap { $0 } + roots
                + (restored?.evaluationTargets ?? [])
        }
    }

    private final class Prepared: CBv2MTPPreparedCapture {}

    private func state(_ value: any CBv2MTPRequestState) -> State {
        guard let s = value as? State, s.owner == ObjectIdentifier(self), !s.released else {
            preconditionFailure("Inkling2 DSpark: foreign or released request state")
        }
        return s
    }

    public func makeRequestState() -> any CBv2MTPRequestState {
        State(owner: ObjectIdentifier(self))
    }

    public func configureRequestState(
        _ requestState: any CBv2MTPRequestState, maximumSequenceLength: Int
    ) throws {
        let s = state(requestState)
        guard maximumSequenceLength > 0 else {
            throw CBv2KVError.backendIneligible(
                reason: "Inkling2 DSpark requires a positive sequence bound")
        }
        let bound = maximumSequenceLength + requestStateTokenAllocationPadding
        if let paged = s.paged {
            guard paged.maximumSequenceLength >= bound else {
                throw CBv2KVError.backendIneligible(
                    reason: "Inkling2 DSpark state bound \(paged.maximumSequenceLength) < \(bound)")
            }
            return
        }
        s.paged = try PagedState(configuration: configuration, maximumSequenceLength: bound)
    }

    public func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prepared() }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("Inkling2 DSpark requires request-owned state")
    }

    public func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {
        let s = state(requestState)
        precondition(s.stagedInputCount == 0)
        let n = observation.tokens.dim(1)
        precondition(
            observation.tokens.shape == [1, n]
                && observation.hidden.shape == [1, n, configuration.featureWidth],
            "Inkling2 DSpark observation \(observation.hidden.shape) is not [1, n, features]")
        guard n > 0 else { return }
        s.committedInputCount += n
        if s.promptOnly {
            // Identity evidence matters only while a capture strictly inside
            // the installed prompt is still possible (capturePrefixCheckpoint);
            // past it, or with no capture context, the list would only grow
            // (an ordinary-decode stretch before the first round).
            if let context = s.prefixContext, s.committedInputCount < context.count {
                s.observedTokens.append(observation.tokens)
            } else {
                s.observedTokens = []
            }
        }
        var rows = observation.hidden
        if s.seedWritten && s.frontier == nil {
            // A discarded round already wrote this carry row.
            s.seedWritten = false
            guard n > 1 else { return }
            rows = rows[0..., 1..., 0...]
        }
        let count = rows.dim(1)
        if let frontier = s.frontier { s.pending.append(frontier) }
        if count > 1 { s.pending.append(rows[0..., 0 ..< (count - 1), 0...]) }
        s.frontier = rows[0..., (count - 1) ..< count, 0...]
    }

    /// Writes every queued feature row into the context cache.
    private func flushContext(_ s: State) {
        guard let paged = s.paged else { return }
        if let restored = s.restored {
            writeRestored(restored, into: s)
            s.restored = nil
        }
        guard !s.pending.isEmpty else { return }
        let rows = concatenated(s.pending, axis: 1)
        s.pending = []
        let total = rows.dim(1)
        for start in stride(from: 0, to: total, by: Self.contextChunk) {
            let end = min(start + Self.contextChunk, total)
            let features = rows[0, start ..< end, 0...]
            let position = paged.written
            for (index, cache) in paged.caches.enumerated() {
                let (keys, values) = model.contextKV(
                    layer: index, features: features, start: position)
                s.roots += cache.appendTrusted(keys: keys, values: values)
            }
        }
    }

    /// Writes the queued context and the seed row (the position before the
    /// anchor), and returns the anchor position and each layer's attendable
    /// context K/V (sliding layers hold only their window).
    private func beginRound(_ s: State, seed hidden: MLXArray) -> (
        position: Int, contexts: [(keys: MLXArray, values: MLXArray)]
    ) {
        guard let paged = s.paged else {
            preconditionFailure("Inkling2 DSpark state requires an admitted sequence bound")
        }
        precondition(
            hidden.shape == [1, 1, configuration.featureWidth],
            "Inkling2 DSpark seed hidden \(hidden.shape) is not [1, 1, features]")
        s.promptOnly = false
        s.prefixMayInstall = false
        s.observedTokens = []
        // The seed row replaces the observed frontier (same position).
        s.frontier = nil
        if s.seedWritten {
            s.seedWritten = false
        } else {
            s.pending.append(hidden)
        }
        flushContext(s)
        let contexts = paged.rows.map { row -> (keys: MLXArray, values: MLXArray) in
            let snapshot = row.snapshot()
            return (snapshot.keys, snapshot.values)
        }
        return (paged.written, contexts)
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let s = state(requestState)
        let c = configuration
        precondition(s.stagedInputCount < draftLimit && tokens.shape == [1, 1])
        if s.stagedInputCount == 0 {
            let (position, contexts) = beginRound(s, seed: hidden)
            let anchors = target.dsparkNormedEmbedding(tokens).reshaped(1, c.hiddenSize)
            // Rows 1 ... draftLimit are the only ones a round can read: the
            // plan takes positions 1... and each step returns position step + 1.
            let block = model.blockHidden(
                anchors: anchors, positions: [position],
                contexts: contexts.map { (keys: $0.keys, values: $0.values, mask: nil) },
                lastPositions: 1 ..< (draftLimit + 1))
            s.blockHidden = block
            s.plan = model.markovPlan(
                rows: block,
                markovFeatures: model.markovFeatures(hidden.reshaped(1, c.featureWidth)),
                head: head)
            s.markovState = model.initialMarkovState(batch: 1)
        }
        let step = s.stagedInputCount
        let plan = s.plan!
        let next = model.markovStep(
            state: s.markovState!, previous: tokens.reshaped(1).asType(.int32),
            context: plan.context[0..., step, 0...])
        s.markovState = next.state
        let ids = model.draftTokens(plan: plan, step: step, latent: next.latent, head: head)
        s.stagedInputCount += 1
        s.roots += [ids, next.state]
        // `blockHidden` holds positions 1 ... draftLimit from row 0.
        return (ids, s.blockHidden![0..., step ..< (step + 1), 0...])
    }

    /// Drafts `depth` tokens for every row at once: one block forward over
    /// all rows (contexts padded and masked) and one Markov chain whose base
    /// logits read the unembedding once. Each state stages `depth` inputs, as
    /// `depth` calls of `draftStep` would. Returns [rows, depth] int32.
    public func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int
    ) -> MLXArray {
        draftBlock(
            tokens: tokens, hidden: hidden, requestStates: requestStates, depth: depth,
            coupled: nil)
    }

    /// `draftBlock` whose proposals come from `selection` (coupled drafting,
    /// `CBv2MTPConfig.coupledProposals`): each step forms the full draft
    /// logits and the next Markov step consumes the selected token. Stages
    /// exactly what `draftBlock` stages; the context cache never holds drafts,
    /// so a rejected proposal leaves nothing to roll back.
    public func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int, selection: CBv2MTPBlockProposalSelection
    ) -> MLXArray {
        draftBlock(
            tokens: tokens, hidden: hidden, requestStates: requestStates, depth: depth,
            coupled: selection)
    }

    /// Rounds drafted with a coupled selection (tests).
    var coupledRoundCountForTesting = 0

    private func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int, coupled selection: CBv2MTPBlockProposalSelection?
    ) -> MLXArray {
        let c = configuration
        let batch = requestStates.count
        precondition(
            batch > 0 && tokens.count == batch && hidden.count == batch
                && (1 ... draftLimit).contains(depth))
        let states = requestStates.map { state($0) }
        for s in states { s.lastSiblingFlag = nil }
        if benchmarkNullDrafts {
            // No context writes, block forward or Markov chain: drafter cost zero.
            let result = MLXArray.zeros([batch, depth], dtype: .int32)
            for s in states {
                precondition(s.stagedInputCount == 0)
                s.stagedInputCount = depth
                s.roots.append(result)
            }
            return result
        }
        var positions: [Int] = []
        var rowContexts: [[(keys: MLXArray, values: MLXArray)]] = []
        var pagedContexts: [CBv2DSparkPagedContext]? = nil
        if batch == 1, Inkling2DSparkPagedSDPA.enabled, c.headDim == 128, c.blockSize <= 8,
            model.dtype == .bfloat16 || model.dtype == .float16 || model.dtype == .float32
        {
            let s = states[0]
            precondition(s.stagedInputCount == 0 && tokens[0].shape == [1, 1])
            if let paged = s.paged {
                s.promptOnly = false
                s.prefixMayInstall = false
                s.observedTokens = []
                s.frontier = nil
                if s.seedWritten {
                    s.seedWritten = false
                } else {
                    s.pending.append(hidden[0])
                }
                flushContext(s)
                let ctxs = paged.caches.compactMap { $0.dsparkReadOnlyPagedContext() }
                if ctxs.count == c.numHiddenLayers {
                    positions = [paged.written]
                    pagedContexts = ctxs
                } else {
                    positions = [paged.written]
                    rowContexts = [
                        paged.rows.map { row in
                            let snap = row.snapshot()
                            return (snap.keys, snap.values)
                        }
                    ]
                }
            }
        }
        if positions.isEmpty {
            for (index, s) in states.enumerated() {
                precondition(s.stagedInputCount == 0 && tokens[index].shape == [1, 1])
                let round = beginRound(s, seed: hidden[index])
                positions.append(round.position)
                rowContexts.append(round.contexts)
            }
        }
        let seeds = concatenated(tokens, axis: 0).asType(.int32)
        let anchors = target.dsparkNormedEmbedding(seeds).reshaped(batch, c.hiddenSize)
        let block: MLXArray
        if let pagedContexts {
            block = model.blockHidden(
                anchors: anchors, positions: positions, contexts: [],
                lastPositions: 1 ..< (depth + 1), pagedContexts: pagedContexts)
        } else if batch > 1, Self.rowBlocksEnabled {
            block = concatenated(
                (0 ..< batch).map { row in
                    model.blockHidden(
                        anchors: anchors[row ..< (row + 1)], positions: [positions[row]],
                        contexts: rowContexts[row].map {
                            (keys: $0.keys, values: $0.values, mask: nil)
                        },
                        lastPositions: 1 ..< (depth + 1))
                }, axis: 0)
        } else {
            let contexts = (0 ..< c.numHiddenLayers).map { layer in
                Self.padded(rowContexts.map { $0[layer] }, block: c.blockSize)
            }
            block = model.blockHidden(
                anchors: anchors, positions: positions, contexts: contexts,
                lastPositions: 1 ..< (depth + 1))
        }
        let markovFeats = model.markovFeatures(
            concatenated(hidden, axis: 0).reshaped(batch, c.featureWidth))
        let result: MLXArray
        if selection == nil, batch == 1, depth == 2, Self.siblingEnabled, Self.u0LinearEnabled,
            let certified = head.certified, block.dtype == .bfloat16,
            certified.head.columns == c.hiddenSize, certified.head.rows == head.unembedding.dim(0)
        {
            // Step-0 u0 Linearity (-103 MB zero foldWeight!) + Step-1 169x CS pruning (0.61 MB!):
            // 1. Compute Step-0 latent before proxyBounds (depends only on anchor + block[0]).
            let context = model.markovContext(rows: block, markovFeatures: markovFeats)
            let markov0 = model.initialMarkovState(batch: 1)
            let seed0 = seeds.reshaped(1)
            let next0 = model.markovStep(
                state: markov0, previous: seed0, context: context[0..., 0, 0...])
            let u0 = model.foldedStepHidden(blockRow: block[0..., 0, 0...], latent: next0.latent)
            let row1 = block[0..., 1, 0...]
            let pairRows = concatenated([u0, row1], axis: 0)
            // 2. Single split-plane 4b+2b int6 proxy pass bounds BOTH u0 (step 0) and row1 (step 1).
            let bounds = certified.head.proxyBounds(
                pairRows, proxy: .int6, envelope: certified.identity)
            if Self.pipelinedSubmission {
                asyncEval(
                    [block, context, next0.state, pairRows, bounds.lower, bounds.upper]
                        + states.flatMap(\.arrays))
            }
            if Self.bayesEnabled || Self.samEnabled {
                let s0 = certified.selectTop2ZeroBiasBayes(
                    rows: u0, lower: bounds.lower[0 ..< 1], upper: bounds.upper[0 ..< 1],
                    deltaX100: Inkling2DSparkModel.bayesDeltaX100,
                    invTCalX1000: Inkling2DSparkModel.bayesInvTCalX1000,
                    marginX100: Inkling2DSparkModel.siblingMarginX100)
                let next1 = model.markovStep(
                    state: next0.state, previous: s0.tokens, context: context[0..., 1, 0...])
                let s1: (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray)
                if Inkling2DSparkModel.csStep1Enabled, let foldNorm = head.foldNorm,
                    next1.latent.dtype == .bfloat16, head.foldWeight.dtype == .bfloat16,
                    head.foldBias.dtype == .bfloat16, head.foldWeight.dim(1) % 8 == 0
                {
                    s1 = certified.selectWithCSBayes(
                        rows: row1, lower: bounds.lower[1 ..< 2], upper: bounds.upper[1 ..< 2],
                        latent: next1.latent, foldWeight: head.foldWeight, foldBias: head.foldBias,
                        foldNorm: foldNorm,
                        deltaX100: Inkling2DSparkModel.bayesStep1DeltaX100,
                        invTCalX1000: Inkling2DSparkModel.bayesInvTCalX1000,
                        marginX100: Inkling2DSparkModel.siblingMarginX100)
                } else {
                    let bias1 = addMM(head.foldBias, next1.latent, head.foldWeight.transposed())
                    s1 = certified.selectTop2Bayes(
                        rows: row1, lower: bounds.lower[1 ..< 2], upper: bounds.upper[1 ..< 2],
                        bias: bias1,
                        deltaX100: Inkling2DSparkModel.bayesStep1DeltaX100,
                        invTCalX1000: Inkling2DSparkModel.bayesInvTCalX1000,
                        marginX100: Inkling2DSparkModel.siblingMarginX100)
                }
                result = Self.applySiblingBayesSAM(s0: s0, s1: s1, state: states[0])
            } else {
                let top0 = certified.selectTop2ZeroBias(
                    rows: u0, lower: bounds.lower[0 ..< 1], upper: bounds.upper[0 ..< 1],
                    marginX100: Inkling2DSparkModel.siblingMarginX100)
                let next1 = model.markovStep(
                    state: next0.state, previous: top0.tokens, context: context[0..., 1, 0...])
                let tok1: MLXArray
                if Inkling2DSparkModel.csStep1Enabled, let foldNorm = head.foldNorm,
                    next1.latent.dtype == .bfloat16, head.foldWeight.dtype == .bfloat16,
                    head.foldBias.dtype == .bfloat16, head.foldWeight.dim(1) % 8 == 0
                {
                    tok1 = certified.selectWithCS(
                        rows: row1, lower: bounds.lower[1 ..< 2], upper: bounds.upper[1 ..< 2],
                        latent: next1.latent, foldWeight: head.foldWeight, foldBias: head.foldBias,
                        foldNorm: foldNorm)
                } else {
                    let bias1 = addMM(head.foldBias, next1.latent, head.foldWeight.transposed())
                    tok1 = certified.select(
                        rows: row1, lower: bounds.lower[1 ..< 2], upper: bounds.upper[1 ..< 2],
                        bias: bias1)
                }
                let draft1 = MLX.where(top0.useSib .!= 0, top0.top2, tok1)
                result = stacked([top0.tokens, draft1], axis: 1)
                states[0].lastSiblingFlag = top0.useSib
                states[0].roots.append(top0.useSib)
            }
            for s in states {
                s.stagedInputCount = depth
                s.roots.append(result)
            }
            return result
        }
        let plan = model.markovPlan(rows: block, markovFeatures: markovFeats, head: head)
        if Self.pipelinedSubmission, head.certified != nil {
            // The engine's round submission joins these; nothing waits here.
            asyncEval(
                [block, plan.context] + states.flatMap(\.arrays)
                    + [plan.baseLogits, plan.lower, plan.upper].compactMap { $0 })
        }
        if let selection {
            // Full draft logits per step: the certified plan keeps no base
            // logits, so its rows take one full product here.
            let base =
                plan.baseLogits
                ?? Inkling2DSparkModel.baseProduct(
                    block.reshaped(batch * depth, c.hiddenSize),
                    head.unembedding
                ).reshaped(batch, depth, -1)
            var markov = model.initialMarkovState(batch: batch)
            var previous = seeds.reshaped(batch)
            var drafts: [MLXArray] = []
            for step in 0 ..< depth {
                let next = model.markovStep(
                    state: markov, previous: previous, context: plan.context[0..., step, 0...])
                markov = next.state
                let logits = model.draftLogits(
                    base: base[0..., step, 0...], latent: next.latent, head: head)
                previous =
                    selection.propose(logits, step: step)?.asType(.int32)
                    ?? argMax(logits, axis: -1).asType(.int32)
                drafts.append(previous)
            }
            result = stacked(drafts, axis: 1)
            coupledRoundCountForTesting += 1
        } else if batch == 1, depth == 2, Self.siblingEnabled {
            let markov0 = model.initialMarkovState(batch: 1)
            let seed0 = seeds.reshaped(1)
            let next0 = model.markovStep(
                state: markov0, previous: seed0, context: plan.context[0..., 0, 0...])
            if Self.bayesEnabled || Self.samEnabled {
                let s0 = model.draftTokensWithTop2Bayes(
                    plan: plan, step: 0, latent: next0.latent, head: head,
                    deltaX100: Inkling2DSparkModel.bayesDeltaX100)
                let next1 = model.markovStep(
                    state: next0.state, previous: s0.tokens, context: plan.context[0..., 1, 0...])
                let s1 = model.draftTokensWithTop2Bayes(
                    plan: plan, step: 1, latent: next1.latent, head: head,
                    deltaX100: Inkling2DSparkModel.bayesStep1DeltaX100)
                result = Self.applySiblingBayesSAM(s0: s0, s1: s1, state: states[0])
            } else {
                let top0 = model.draftTokensWithTop2(
                    plan: plan, step: 0, latent: next0.latent, head: head)
                let next1 = model.markovStep(
                    state: next0.state, previous: top0.tokens, context: plan.context[0..., 1, 0...])
                let tok1 = model.draftTokens(
                    plan: plan, step: 1, latent: next1.latent, head: head)
                let draft1 = MLX.where(top0.useSib .!= 0, top0.top2, tok1)
                result = stacked([top0.tokens, draft1], axis: 1)
                states[0].lastSiblingFlag = top0.useSib
                states[0].roots.append(top0.useSib)
            }
        } else if Self.compiledChainEnabled, let base = plan.baseLogits {
            result = compiledChain([plan.context, seeds.reshaped(batch), base])[0]
        } else {
            var markov = model.initialMarkovState(batch: batch)
            var previous = seeds.reshaped(batch)
            var drafts: [MLXArray] = []
            for step in 0 ..< depth {
                let next = model.markovStep(
                    state: markov, previous: previous, context: plan.context[0..., step, 0...])
                markov = next.state
                previous = model.draftTokens(
                    plan: plan, step: step, latent: next.latent, head: head)
                drafts.append(previous)
            }
            result = stacked(drafts, axis: 1)
        }
        for s in states {
            s.stagedInputCount = depth
            s.roots.append(result)
        }
        return result
    }

    /// Right-pads per-row context K/V to one length and masks the padding.
    static func padded(_ rows: [(keys: MLXArray, values: MLXArray)], block: Int) -> (
        keys: MLXArray, values: MLXArray, mask: MLXArray?
    ) {
        let lengths = rows.map { $0.keys.dim(2) }
        let longest = lengths.max() ?? 0
        guard rows.count > 1 else {
            return (rows[0].keys, rows[0].values, nil)
        }
        func pad(_ x: MLXArray, _ length: Int) -> MLXArray {
            guard length < longest else { return x }
            var shape = x.shape
            shape[2] = longest - length
            return concatenated([x, MLXArray.zeros(shape, dtype: x.dtype)], axis: 2)
        }
        let keys = concatenated(
            zip(rows, lengths).map { pad($0.0.keys, $0.1) }, axis: 0)
        let values = concatenated(
            zip(rows, lengths).map { pad($0.0.values, $0.1) }, axis: 0)
        guard lengths.contains(where: { $0 != longest }) else { return (keys, values, nil) }
        let columns = MLXArray(Int32(0) ..< Int32(longest + block)).reshaped(1, -1)
        let limits = MLXArray(lengths.map { Int32($0) }).reshaped(-1, 1)
        let visible = (columns .< limits) .|| (columns .>= Int32(longest))
        return (keys, values, visible.reshaped(rows.count, 1, 1, longest + block))
    }

    public func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] {
        state(requestState).arrays
    }

    public func finalizeRound(
        requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
        committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
    ) {
        let s = state(requestState)
        precondition(
            s.stagedInputCount > 0
                && (1 ... (s.stagedInputCount + 1)).contains(confirmedInputTokens))
        let n = committedDraftTokens.dim(1)
        precondition(
            n <= s.stagedInputCount && n <= confirmedInputTokens - 1
                && committedTargetHidden.shape == [1, n, configuration.featureWidth])
        // Rows 0 ..< n are the anchor and accepted drafts; the next seed
        // carries row n.
        if n > 0 { s.pending.append(committedTargetHidden) }
        s.committedInputCount += confirmedInputTokens
        clearRound(s)
    }

    /// Context writes are committed target truth and stay; the seed row they
    /// include must not be written twice if the carry is replayed.
    public func discardRound(requestState: any CBv2MTPRequestState) {
        let s = state(requestState)
        guard s.stagedInputCount > 0 else { return }
        s.seedWritten = true
        clearRound(s)
    }

    private func clearRound(_ s: State) {
        s.stagedInputCount = 0
        s.plan = nil
        s.markovState = nil
        s.blockHidden = nil
        s.lastSiblingFlag = nil
        s.roots = []
    }

    /// Adaptive R=3 Sibling-2 switch (`DARKBLOOM_INKLING2_DSPARK_SIBLING=0` disables).
    static let siblingEnabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_SIBLING"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "off", "false", "no"].contains(raw)
    }()

    /// S1 Joint-Bayes switch (`p2_0 * c_sib > p1_0 * p1_1`; `DARKBLOOM_INKLING2_DSPARK_BAYES=0` disables).
    static let bayesEnabled: Bool = environmentDefaultOn("DARKBLOOM_INKLING2_DSPARK_BAYES")

    /// S2 Hybrid SAM + Token Recycling switch (`DARKBLOOM_INKLING2_DSPARK_SAM=0` disables).
    static let samEnabled: Bool = environmentDefaultOn("DARKBLOOM_INKLING2_DSPARK_SAM")

    /// EcoSpec sibling cost factor `T_chain / T_sib` (`x100`, default `100` = `1.00`).
    static let bayesCostFactor: Float = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_BAYES_COST_X100"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), v > 0
        {
            return Float(v) * 0.01
        }
        return 1.0
    }()

    /// Unified S1 Joint-Bayes + S2 20 ns SAM decision (shared by both `U0_LINEAR=1` and `=0`).
    private static func applySiblingBayesSAM(
        s0: (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray),
        s1: (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray),
        state: State
    ) -> MLXArray {
        var bestSibTok = s0.top2
        var bestSibProb = s0.p2
        var samAgrees = MLXArray([false], [1])
        var pSamVal: MLXArray? = nil
        if Self.samEnabled {
            let prop = state.suffixCache.query()
            if prop.matchLen >= 3, prop.token >= 0 {
                let rho: Float = prop.matchLen >= 5 ? 0.78 : (prop.matchLen == 4 ? 0.65 : 0.50)
                let samTok = MLXArray([prop.token], [1])
                samAgrees = (s0.tokens .== samTok)
                let samDisagrees = (s0.tokens .!= samTok)
                let pSam = MLX.where(
                    samDisagrees,
                    MLXArray([rho], [1]) * (MLXArray([Float(1.0)], [1]) - s0.p1),
                    MLXArray([Float(0.0)], [1]))
                pSamVal = pSam
                bestSibTok = MLX.where(pSam .> s0.p2, samTok, s0.top2)
                bestSibProb = maximum(s0.p2, pSam)
            }
        }
        let notSamAgrees = logicalNot(samAgrees)
        let distinctSib = (s0.tokens .!= bestSibTok)
        let useSibBool: MLXArray
        if Self.bayesEnabled {
            let cSib = MLXArray([Self.bayesCostFactor], [1])
            let bayesWins = (bestSibProb * cSib) .> (s0.p1 * s1.p1)
            useSibBool = logicalAnd(logicalAnd(bayesWins, distinctSib), notSamAgrees)
        } else {
            let marginSib = logicalAnd(s0.useSib .!= 0, notSamAgrees)
            if let pSam = pSamVal {
                let samRescue = logicalAnd(pSam .> s0.p2, pSam .> MLXArray([Float(0.32)], [1]))
                useSibBool = logicalAnd(
                    logicalAnd(logicalOr(marginSib, samRescue), distinctSib), notSamAgrees)
            } else {
                useSibBool = marginSib
            }
        }
        let useSib = useSibBool.asType(.int32)
        let draft1 = MLX.where(useSib .!= 0, bestSibTok, s1.tokens)
        let result = stacked([s0.tokens, draft1], axis: 1)
        state.lastSiblingFlag = useSib
        state.roots.append(useSib)
        return result
    }

    /// L1-hot 64 KB direct-mapped 3/4-gram SAM + Token Recycling cache (20 ns/round, 0 DRAM).
    struct SuffixProposalCache {
        struct Proposal {
            let token: Int32
            let matchLen: Int32
        }

        private static let tableMask = (1 << 12) - 1
        private var history: [Int32] = []
        private var keys: [UInt64] = [UInt64](repeating: 0, count: 1 << 12)
        private var pos: [Int32] = [Int32](repeating: 0, count: 1 << 12)

        mutating func reset() {
            history.removeAll(keepingCapacity: true)
            for i in 0 ..< keys.count { keys[i] = 0; pos[i] = 0 }
        }

        @inline(__always)
        private static func mix(_ h: UInt64) -> UInt64 {
            var x = h &* 0x9E3779B97F4A7C15
            x ^= x >> 30
            x &*= 0xBF58476D1CE4E5B9
            x ^= x >> 27
            x &*= 0x94D049BB133111EB
            let r = x ^ (x >> 31)
            return r == 0 ? 1 : r
        }

        @inline(__always)
        private static func makeKey(_ tag: UInt64, _ a: Int32, _ b: Int32, _ c: Int32, _ d: Int32 = 0)
            -> UInt64
        {
            let u0 = UInt64(UInt32(bitPattern: a))
            let u1 = UInt64(UInt32(bitPattern: b))
            let u2 = UInt64(UInt32(bitPattern: c))
            let u3 = UInt64(UInt32(bitPattern: d))
            return mix(
                tag ^ (u0 &* 0x517CC1B727220A95) ^ (u1 &* 0x2545F4914F6CDD1D)
                    ^ (u2 &* 0x94D049BB133111EB) ^ (u3 &* 0xD6E8FEB86659FD93))
        }

        @inline(__always)
        private mutating func insert(key: UInt64, nextIndex: Int32) {
            let slot = Int(truncatingIfNeeded: key) & Self.tableMask
            keys[slot] = key
            pos[slot] = nextIndex &+ 1
        }

        @inline(__always)
        private func lookup(key: UInt64) -> Int {
            let slot = Int(truncatingIfNeeded: key) & Self.tableMask
            guard keys[slot] == key else { return -1 }
            return Int(pos[slot]) - 1
        }

        mutating func append(_ slice: ArraySlice<Int>) {
            for raw in slice {
                let t = Int32(truncatingIfNeeded: raw)
                let i = history.count
                history.append(t)
                if i >= 3 {
                    insert(
                        key: Self.makeKey(3, history[i - 3], history[i - 2], history[i - 1]),
                        nextIndex: Int32(i))
                }
                if i >= 4 {
                    insert(
                        key: Self.makeKey(
                            4, history[i - 4], history[i - 3], history[i - 2], history[i - 1]),
                        nextIndex: Int32(i))
                }
            }
        }

        func query() -> Proposal {
            let n = history.count
            if n >= 4 {
                let k4 = Self.makeKey(
                    4, history[n - 4], history[n - 3], history[n - 2], history[n - 1])
                let idx = lookup(key: k4)
                if idx >= 4 && idx < n
                    && history[idx - 4] == history[n - 4]
                    && history[idx - 3] == history[n - 3]
                    && history[idx - 2] == history[n - 2]
                    && history[idx - 1] == history[n - 1]
                {
                    var mlen: Int32 = 4
                    while Int(mlen) < 16 && idx - Int(mlen) - 1 >= 0 && n - Int(mlen) - 1 >= 0
                        && history[idx - Int(mlen) - 1] == history[n - Int(mlen) - 1]
                    {
                        mlen += 1
                    }
                    return Proposal(token: history[idx], matchLen: mlen)
                }
            }
            if n >= 3 {
                let k3 = Self.makeKey(3, history[n - 3], history[n - 2], history[n - 1])
                let idx = lookup(key: k3)
                if idx >= 3 && idx < n
                    && history[idx - 3] == history[n - 3]
                    && history[idx - 2] == history[n - 2]
                    && history[idx - 1] == history[n - 1]
                {
                    return Proposal(token: history[idx], matchLen: 3)
                }
            }
            return Proposal(token: -1, matchLen: 0)
        }
    }

    public func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released
        else { return }
        clearRound(s)
        s.paged?.release()
        s.paged = nil
        s.pending = []
        s.frontier = nil
        s.restored = nil
        s.observedTokens = []
        s.prefixContext = nil
        s.suffixCache.reset()
        s.suffixIngestedCount = 0
        s.committedInputCount = 0
        s.released = true
    }
}

extension Inkling2DSparkDrafter: CBv2MTPSuffixHinting {
    public func updateSuffixHistory(for requestState: any CBv2MTPRequestState, tokens: [Int]) {
        guard Self.samEnabled else { return }
        let s = state(requestState)
        if tokens.count < s.suffixIngestedCount {
            s.suffixCache.reset()
            s.suffixIngestedCount = 0
        }
        guard tokens.count > s.suffixIngestedCount else { return }
        s.suffixCache.append(tokens[s.suffixIngestedCount...])
        s.suffixIngestedCount = tokens.count
    }
}

extension Inkling2DSparkDrafter: CBv2MTPSiblingDrafting {
    public func activeSiblingFlag(for requestState: any CBv2MTPRequestState) -> MLXArray? {
        state(requestState).lastSiblingFlag
    }
}

extension Inkling2DSparkDrafter: CBv2MTPCoupledBlockDrafter {
    /// The engine configuration the drafter ships with: on, up to the
    /// checkpoint's full block (7 drafts), up to eight speculating rows, one
    /// verify window per round. `adaptive` lets the engine's marginal policy
    /// pick each round's depth from the request's measured acceptance and the
    /// measured cost of each window depth (down to plain decode where drafting
    /// does not pay); otherwise every round drafts `maxDraftTokens`. The exactness of
    /// the window is the target's claim (`requiredVerificationMode`).
    /// `coupledProposals` (off by default) lets sampled rows under exact
    /// acceptance propose their verify draw's keyed race instead of the
    /// argmax; output is unchanged.
    public static func defaultMTPConfig(
        maxDraftTokens: Int = 7, adaptive: Bool = true, maxSpeculativeRows: Int = 8,
        coupledProposals: Bool = false
    ) -> CBv2MTPConfig {
        CBv2MTPConfig(
            enabled: true, maxDraftTokens: maxDraftTokens,
            maxSpeculativeBatch: maxSpeculativeRows,
            fixedDraftTokens: adaptive ? nil : maxDraftTokens, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: maxSpeculativeRows * (maxDraftTokens + 1),
            costCurveDepthSelection: true,
            speculativeBatchLimit: maxSpeculativeRows,
            coupledProposals: coupledProposals)
    }
}
