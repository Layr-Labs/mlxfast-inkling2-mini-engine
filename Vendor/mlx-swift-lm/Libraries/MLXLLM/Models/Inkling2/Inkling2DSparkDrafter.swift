import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// CBv2 request-stateful adapter for the Inkling 2 DSpark drafter.
public final class Inkling2DSparkDrafter: CBv2MTPRequestStatefulDrafter, @unchecked Sendable {
    public let model: Inkling2DSparkModel
    public let target: any Inkling2DSparkTarget
    public let head: Inkling2DSparkFoldedHead
    private let identity: ObjectIdentifier
    private let draftLimit: Int
    private let verificationMode: CBv2MTPVerificationMode?
    private let perRowCommit: Bool
    private let speculativeBatch: Int?
    static let contextChunk = 512
    var refusesPrefixCaptureForTesting = false
    @TaskLocal static var certifiedOverride: Bool? = nil
    static let certifiedFromEnvironment = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_CERTIFIED")
    static var certifiedUnembedEnabled: Bool { certifiedOverride ?? certifiedFromEnvironment }

    static let proxyBaseEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_PROXY_BASE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static func environmentSwitch(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }

    static func environmentDefaultOn(_ name: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[name]?.lowercased(), !raw.isEmpty
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    static let fusedMarkovEnabled = environmentDefaultOn("DARKBLOOM_INKLING2_DSPARK_FUSED_MARKOV")
    static let fastContextKVEnabled = environmentDefaultOn("DARKBLOOM_INKLING2_DSPARK_FAST_KV")
    static let pipelinedSubmission = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_PIPELINED")

    @TaskLocal static var compiledChainOverride: Bool? = nil
    static let compiledChainFromEnvironment = environmentSwitch(
        "DARKBLOOM_INKLING2_DSPARK_COMPILED_CHAIN")
    static var compiledChainEnabled: Bool { compiledChainOverride ?? compiledChainFromEnvironment }

    @TaskLocal static var rowBlocksOverride: Bool? = nil
    static let rowBlocksFromEnvironment = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS")
    static var rowBlocksEnabled: Bool { rowBlocksOverride ?? rowBlocksFromEnvironment }

    private let compiledChain: ([MLXArray]) -> [MLXArray]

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

    public var benchmarkNullDrafts = false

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
            folded.certified = .init(
                head: certified, cap: model.configuration.finalLogitSoftcapping,
                vocabularySize: model.configuration.vocabularySize, dtype: model.dtype)
        } else if folded.certified == nil, folded.proxyHead == nil, Self.proxyBaseEnabled,
            let certified = target.dsparkCertifiedHead(),
            certified.rows == folded.unembedding.dim(0),
            certified.columns == folded.unembedding.dim(1)
        {
            folded.proxyHead = certified
            if Inkling2DSparkShortlist.enabled, folded.shortlist == nil,
                let shortlist = Inkling2DSparkShortlist(
                    head: folded, vocabularySize: model.configuration.vocabularySize)
            {
                folded.shortlist = shortlist
                for count in [1, 2, 8] {
                    let hidden = MLXArray.zeros([count, certified.columns], dtype: .bfloat16)
                    let listed = certified.proxyDot(hidden, rows: shortlist.rows)
                    let latent = MLXArray.zeros(
                        [1, model.configuration.markovRank], dtype: model.dtype)
                    eval(shortlist.draftTokens(base: listed[0 ..< 1], latent: latent))
                }
            }
        }
        if Self.fusedMarkovEnabled {
            model.warmShortlistMarkov(head: folded)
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
    public var supportsTargetPrefixAcceptance: Bool { true }
    public var commitsAcceptedPrefixPerRow: Bool { perRowCommit }
    public var supportsOrdinaryDecodeHistory: Bool { true }
    public var supportsDepthZeroChaining: Bool { true }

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
        var speculation: Speculation?

        struct Speculation {
            let verifyDepth: Int
            let blockDepth: Int
            let startWritten: Int
            let ids: MLXArray
            let projectedKV: [(keys: MLXArray, values: MLXArray)]
            var confirmedAccepted: Int? = nil
        }
        var paged: PagedState?
        var committedInputCount = 0
        var stagedInputCount = 0
        var released = false
        var pending: [MLXArray] = []
        var frontier: MLXArray?
        var plan: Inkling2DSparkMarkovPlan?
        var markovState: MLXArray?
        var blockHidden: MLXArray?
        var roots: [MLXArray] = []
        var seedWritten = false
        var restored: Inkling2DSparkPrefixCheckpoint?
        var prefixContext: [Int32]?
        var prefixMayInstall = true
        var promptOnly = true
        var observedTokens: [MLXArray] = []
        var fastK: [MLXArray] = []
        var fastV: [MLXArray] = []
        var fastCap = 0
        var fastWritten = 0

        init(owner: ObjectIdentifier) { self.owner = owner }

        var pendingRows: Int { pending.reduce(0) { $0 + $1.dim(1) } }
        var hasPendingPrefillForCostAccounting: Bool {
            paged == nil || pendingRows > 8
        }
        var arrays: [MLXArray] {
            fastK + fastV + (paged?.caches.flatMap { $0.innerState() } ?? []) + pending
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
        let c = configuration
        let need = bound + c.blockSize
        if Self.fastContextKVEnabled, model.supportsFusedBlockHidden, need <= 4096,
            c.hiddenSize == 2304, c.numHiddenLayers == 3,
            c.numKeyValueHeads == 8, c.headDim == 128,
            model.dtype == .bfloat16, s.prefixContext == nil, s.restored == nil
        {
            let cap = ((need + 63) / 64) * 64
            s.fastCap = cap
            s.fastWritten = 0
            s.fastK = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, cap, 128], dtype: .bfloat16) }
            s.fastV = (0 ..< 3).map { _ in MLXArray.zeros([1, 8, cap, 128], dtype: .bfloat16) }
            eval(s.fastK + s.fastV)
        }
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
        s.speculation = nil
        precondition(s.stagedInputCount == 0)
        let n = observation.tokens.dim(1)
        precondition(
            observation.tokens.shape == [1, n]
                && observation.hidden.shape == [1, n, configuration.featureWidth],
            "Inkling2 DSpark observation \(observation.hidden.shape) is not [1, n, features]")
        guard n > 0 else { return }
        s.committedInputCount += n
        if s.promptOnly {
            if let context = s.prefixContext, s.committedInputCount < context.count {
                s.observedTokens.append(observation.tokens)
            } else {
                s.observedTokens = []
            }
        }
        var rows = observation.hidden
        if s.seedWritten && s.frontier == nil {
            s.seedWritten = false
            guard n > 1 else { return }
            rows = rows[0..., 1..., 0...]
        }
        let count = rows.dim(1)
        if let frontier = s.frontier { s.pending.append(frontier) }
        if count > 1 { s.pending.append(rows[0..., 0 ..< (count - 1), 0...]) }
        s.frontier = rows[0..., (count - 1) ..< count, 0...]
    }

    private func evacuateFastKV(_ s: State) {
        guard !s.fastK.isEmpty else { return }
        if let paged = s.paged, s.fastWritten > 0, paged.written == 0 {
            for start in stride(from: 0, to: s.fastWritten, by: Self.contextChunk) {
                let end = min(start + Self.contextChunk, s.fastWritten)
                for (index, cache) in paged.caches.enumerated() {
                    s.roots += cache.appendTrusted(
                        keys: s.fastK[index][0..., 0..., start ..< end, 0...],
                        values: s.fastV[index][0..., 0..., start ..< end, 0...])
                }
            }
        }
        s.fastK = []; s.fastV = []; s.fastCap = 0; s.fastWritten = 0
    }

    private func flushContext(_ s: State) {
        guard let paged = s.paged else { return }
        if s.prefixContext != nil || s.restored != nil {
            evacuateFastKV(s)
        }
        if let restored = s.restored {
            writeRestored(restored, into: s)
            s.restored = nil
        }
        guard !s.pending.isEmpty else { return }
        let rows = concatenated(s.pending, axis: 1)
        s.pending = []
        let total = rows.dim(1)
        if !s.fastK.isEmpty {
            if s.fastWritten + total <= s.fastCap {
                let empty = MLXArray.zeros([0], dtype: .bfloat16)
                for start in stride(from: 0, to: total, by: Self.contextChunk) {
                    let end = min(start + Self.contextChunk, total)
                    let count = end - start
                    let features = rows[0, start ..< end, 0...]
                    let pos = s.fastWritten
                    let posArr = MLXArray([Int32(pos)])
                    for index in 0 ..< s.fastK.count {
                        let (keys, values) = model.contextKV(
                            layer: index, features: features, start: pos, startScalar: posArr)
                        var kBuf = s.fastK[index]
                        var vBuf = s.fastV[index]
                        s.fastK[index] = empty
                        s.fastV[index] = empty
                        kBuf[0..., 0..., pos ..< (pos + count), 0...] = keys
                        vBuf[0..., 0..., pos ..< (pos + count), 0...] = values
                        s.fastK[index] = kBuf
                        s.fastV[index] = vBuf
                    }
                    s.fastWritten += count
                }
                return
            }
            evacuateFastKV(s)
        }
        for start in stride(from: 0, to: total, by: Self.contextChunk) {
            let end = min(start + Self.contextChunk, total)
            let features = rows[0, start ..< end, 0...]
            let position = paged.written
            let posArr = MLXArray([Int32(position)])
            for (index, cache) in paged.caches.enumerated() {
                let (keys, values) = model.contextKV(
                    layer: index, features: features, start: position, startScalar: posArr)
                s.roots += cache.appendTrusted(keys: keys, values: values)
            }
        }
    }

    private func beginRound(_ s: State, seed hidden: MLXArray) -> (
        position: Int, contexts: [(keys: MLXArray, values: MLXArray)], fastLength: Int?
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
        s.frontier = nil
        if s.seedWritten {
            s.seedWritten = false
        } else {
            s.pending.append(hidden)
        }
        flushContext(s)
        if !s.fastK.isEmpty {
            let contexts = (0 ..< s.fastK.count).map { (keys: s.fastK[$0], values: s.fastV[$0]) }
            return (s.fastWritten, contexts, s.fastWritten)
        }
        let contexts = paged.rows.map { row -> (keys: MLXArray, values: MLXArray) in
            let snapshot = row.snapshot()
            return (snapshot.keys, snapshot.values)
        }
        return (paged.written, contexts, nil)
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let s = state(requestState)
        s.speculation = nil
        let c = configuration
        precondition(s.stagedInputCount < draftLimit && tokens.shape == [1, 1])
        if s.stagedInputCount == 0 {
            let (position, contexts, fastLen) = beginRound(s, seed: hidden)
            let anchors = target.dsparkNormedEmbedding(tokens).reshaped(1, c.hiddenSize)
            let block = model.blockHidden(
                anchors: anchors, positions: [position],
                contexts: contexts.map { (keys: $0.keys, values: $0.values, mask: nil) },
                contextLength: fastLen,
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
        return (ids, s.blockHidden![0..., step ..< (step + 1), 0...])
    }

    public func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int
    ) -> MLXArray {
        draftBlock(
            tokens: tokens, hidden: hidden, requestStates: requestStates, depth: depth,
            coupled: nil)
    }

    public func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int, selection: CBv2MTPBlockProposalSelection
    ) -> MLXArray {
        draftBlock(
            tokens: tokens, hidden: hidden, requestStates: requestStates, depth: depth,
            coupled: selection)
    }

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
        let useFast0 = !states[0].fastK.isEmpty && states[0].prefixContext == nil && states[0].restored == nil
        let currentWritten0 = useFast0 ? states[0].fastWritten : (states[0].paged?.written ?? -1)
        if batch == 1, selection == nil, !benchmarkNullDrafts,
            let spec = states[0].speculation, let accepted = spec.confirmedAccepted,
            spec.blockDepth == depth, states[0].stagedInputCount == 0,
            !states[0].seedWritten, states[0].restored == nil,
            states[0].pendingRows == accepted, let paged = states[0].paged,
            currentWritten0 == spec.startWritten
        {
            let s = states[0]
            s.speculation = nil
            s.promptOnly = false
            s.prefixMayInstall = false
            s.observedTokens = []
            s.frontier = nil
            s.pending = []
            let count = accepted + 1
            if useFast0, s.fastWritten + count <= s.fastCap {
                let pos = s.fastWritten
                let empty = MLXArray.zeros([0], dtype: .bfloat16)
                for index in 0 ..< s.fastK.count {
                    let kv = spec.projectedKV[index]
                    var kBuf = s.fastK[index]
                    var vBuf = s.fastV[index]
                    s.fastK[index] = empty
                    s.fastV[index] = empty
                    kBuf[0..., 0..., pos ..< (pos + count), 0...] = kv.keys[0..., 0..., 0 ..< count, 0...]
                    vBuf[0..., 0..., pos ..< (pos + count), 0...] = kv.values[0..., 0..., 0 ..< count, 0...]
                    s.fastK[index] = kBuf
                    s.fastV[index] = vBuf
                }
                s.fastWritten += count
            } else {
                if useFast0 { evacuateFastKV(s) }
                for (index, cache) in paged.caches.enumerated() {
                    let kv = spec.projectedKV[index]
                    s.roots += cache.appendTrusted(
                        keys: kv.keys[0..., 0..., 0 ..< count, 0...],
                        values: kv.values[0..., 0..., 0 ..< count, 0...])
                }
            }
            CBv2StepProfiler.record("v2.mtp.draft.chained", seconds: 0)
            s.stagedInputCount = depth
            s.roots.append(spec.ids)
            return spec.ids
        }
        for s in states { s.speculation = nil }
        if benchmarkNullDrafts {
            let result = MLXArray.zeros([batch, depth], dtype: .int32)
            for s in states {
                precondition(s.stagedInputCount == 0)
                s.stagedInputCount = depth
                s.roots.append(result)
            }
            return result
        }
        if batch > 1 {
            for s in states where !s.fastK.isEmpty { evacuateFastKV(s) }
        }
        var positions: [Int] = []
        var rowContexts: [[(keys: MLXArray, values: MLXArray)]] = []
        var rowFastLengths: [Int?] = []
        for (index, s) in states.enumerated() {
            precondition(s.stagedInputCount == 0 && tokens[index].shape == [1, 1])
            let round = beginRound(s, seed: hidden[index])
            positions.append(round.position)
            rowContexts.append(round.contexts)
            rowFastLengths.append(round.fastLength)
        }
        let seeds = concatenated(tokens, axis: 0).asType(.int32)
        let anchors = target.dsparkNormedEmbedding(seeds).reshaped(batch, c.hiddenSize)
        let block: MLXArray
        if batch == 1, let fastLen = rowFastLengths[0] {
            block = model.blockHidden(
                anchors: anchors, positions: positions,
                contexts: rowContexts[0].map { (keys: $0.keys, values: $0.values, mask: nil) },
                contextLength: fastLen,
                lastPositions: 1 ..< (depth + 1))
        } else if batch > 1, Self.rowBlocksEnabled {
            block = concatenated(
                (0 ..< batch).map { row in
                    model.blockHidden(
                        anchors: anchors[row ..< (row + 1)], positions: [positions[row]],
                        contexts: rowContexts[row].map {
                            (keys: $0.keys, values: $0.values, mask: nil)
                        },
                        contextLength: rowFastLengths[row],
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
        if selection == nil, !Self.compiledChainEnabled, batch == 1, Self.fusedMarkovEnabled,
            let fused = model.proposeShortlistMarkovChain(
                rows: block,
                lastFeatures: hidden[0].reshaped(1, c.featureWidth),
                seed: seeds,
                head: head)
        {
            for s in states {
                s.stagedInputCount = depth
                s.roots.append(fused)
            }
            return fused
        }
        let plan = model.markovPlan(
            rows: block,
            markovFeatures: model.markovFeatures(
                concatenated(hidden, axis: 0).reshaped(batch, c.featureWidth)),
            head: head)
        if Self.pipelinedSubmission {
            asyncEval(
                [block, plan.context] + states.flatMap(\.arrays)
                    + [plan.baseLogits, plan.lower, plan.upper, plan.listedLogits].compactMap { $0 })
        }
        let result: MLXArray
        if let selection {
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
        if n > 0 { s.pending.append(committedTargetHidden) }
        s.committedInputCount += confirmedInputTokens
        clearRound(s)
    }

    public func discardRound(requestState: any CBv2MTPRequestState) {
        let s = state(requestState)
        s.speculation = nil
        guard s.stagedInputCount > 0 else { return }
        s.seedWritten = true
        clearRound(s)
    }

    private func clearRound(_ s: State) {
        s.stagedInputCount = 0
        s.plan = nil
        s.markovState = nil
        s.blockHidden = nil
        s.roots = []
    }

    public func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released
        else { return }
        clearRound(s)
        s.speculation = nil
        s.paged?.release()
        s.paged = nil
        s.fastK = []; s.fastV = []; s.fastCap = 0; s.fastWritten = 0
        s.pending = []
        s.frontier = nil
        s.restored = nil
        s.observedTokens = []
        s.prefixContext = nil
        s.committedInputCount = 0
        s.released = true
    }
}

extension Inkling2DSparkDrafter: CBv2MTPCoupledBlockDrafter {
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

extension Inkling2DSparkDrafter: CBv2MTPPostVerifySpeculating {
    static let postVerifySpeculationEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_POST_VERIFY_SPEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    public func speculateNextRound(
        targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray, depth k: Int,
        draftDepth: Int, requestState: any CBv2MTPRequestState
    ) -> [MLXArray] {
        guard Self.postVerifySpeculationEnabled, !benchmarkNullDrafts,
            let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            s.speculation == nil, s.stagedInputCount >= k, k > 0,
            s.pending.isEmpty, s.restored == nil, !s.seedWritten,
            let paged = s.paged
        else { return [] }
        let c = configuration
        let n = k + 1
        let useFast =
            !s.fastK.isEmpty && s.prefixContext == nil && s.restored == nil
            && (s.fastWritten + n <= s.fastCap) && model.supportsFusedBlockHidden
        if !s.fastK.isEmpty && !useFast { return [] }
        let start = useFast ? s.fastWritten : paged.written
        guard (useFast || start + n <= c.slidingWindowSize),
            targetHidden.ndim == 3, targetHidden.dim(0) == 1, targetHidden.dim(1) >= n,
            targetHidden.dim(2) == c.featureWidth
        else { return [] }

        let targets = targetTokens.reshaped([1, n]).asType(.int32)
        let drafts = draftTokens.reshaped([1, k]).asType(.int32)
        let match = equal(drafts, targets[0..., 0 ..< k]).asType(.int32)
        let accepted = cumprod(match, axis: 1).sum().asType(.int32)
        let carrySlot = accepted.reshaped([1, 1])
        let seedToken = maximum(takeAlong(targets, carrySlot, axis: 1), MLXArray(Int32(0)))
        let anchor = target.dsparkNormedEmbedding(seedToken).reshaped(1, c.hiddenSize)

        let features = targetHidden[0, 0 ..< n, 0...]
        var projectedKV: [(keys: MLXArray, values: MLXArray)] = []
        projectedKV.reserveCapacity(c.numHiddenLayers)
        var contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)] = []
        contexts.reserveCapacity(c.numHiddenLayers)
        let depth = min(max(draftDepth, 1), draftLimit)
        let position = MLXArray([Int32(start + 1)], [1]) + accepted.reshaped([1])
        let startArr = MLXArray([Int32(start)])
        let rows: MLXArray

        if useFast {
            for layer in 0 ..< c.numHiddenLayers {
                let projected = model.contextKV(
                    layer: layer, features: features, start: start, startScalar: startArr)
                projectedKV.append(projected)
                contexts.append((keys: s.fastK[layer], values: s.fastV[layer], mask: nil))
            }
            rows = model.blockHidden(
                anchors: anchor, positions: [start + 1], contexts: contexts,
                contextLength: start, projectedContexts: projectedKV,
                acceptedNew: accepted.reshaped(1),
                lastPositions: 1 ..< (depth + 1), devicePositions: position)
        } else {
            let slots = MLXArray(Array(Int32(0) ..< Int32(n)))
            let visibleNew = lessEqual(slots, accepted)
            let block = c.blockSize
            for layer in 0 ..< c.numHiddenLayers {
                let projected = model.contextKV(
                    layer: layer, features: features, start: start, startScalar: startArr)
                projectedKV.append(projected)
                let snapshot = paged.rows[layer].snapshot()
                let existing = snapshot.keys.dim(2)
                let columns = concatenated(
                    [
                        MLXArray.ones([existing], type: Bool.self), visibleNew,
                        MLXArray.ones([block], type: Bool.self),
                    ], axis: 0)
                contexts.append(
                    (
                        keys: concatenated([snapshot.keys, projected.keys], axis: 2),
                        values: concatenated([snapshot.values, projected.values], axis: 2),
                        mask: columns.reshaped([1, 1, 1, existing + n + block])
                    ))
            }
            rows = model.blockHidden(
                anchors: anchor, positions: [start + 1], contexts: contexts,
                lastPositions: 1 ..< (depth + 1), devicePositions: position)
        }
        let last = take(targetHidden[0], accepted, axis: 0).reshaped(1, c.featureWidth)
        let ids: MLXArray
        if !Self.compiledChainEnabled, Self.fusedMarkovEnabled,
            let fused = model.proposeShortlistMarkovChain(
                rows: rows, lastFeatures: last, seed: seedToken, head: head)
        {
            ids = fused
        } else {
            let plan = model.markovPlan(
                rows: rows, markovFeatures: model.markovFeatures(last), head: head)
            var markov = model.initialMarkovState(batch: 1)
            var previous = seedToken.reshaped(1)
            var proposals: [MLXArray] = []
            proposals.reserveCapacity(depth)
            for step in 0 ..< depth {
                let next = model.markovStep(
                    state: markov, previous: previous, context: plan.context[0..., step, 0...])
                markov = next.state
                previous = model.draftTokens(
                    plan: plan, step: step, latent: next.latent, head: head)
                proposals.append(previous)
            }
            ids = stacked(proposals, axis: 1)
        }
        s.speculation = State.Speculation(
            verifyDepth: k, blockDepth: depth, startWritten: start, ids: ids,
            projectedKV: projectedKV)
        return [ids] + projectedKV.flatMap { [$0.keys, $0.values] }
    }

    public func confirmSpeculation(
        acceptedDrafts: Int, carryTokenIsTarget: Bool, requestState: any CBv2MTPRequestState
    ) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            var spec = s.speculation, spec.confirmedAccepted == nil,
            carryTokenIsTarget, (0 ... spec.verifyDepth).contains(acceptedDrafts)
        else {
            dropSpeculation(requestState: requestState)
            return
        }
        spec.confirmedAccepted = acceptedDrafts
        s.speculation = spec
    }

    public func dropSpeculation(requestState: any CBv2MTPRequestState) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released
        else { return }
        s.speculation = nil
    }
}
