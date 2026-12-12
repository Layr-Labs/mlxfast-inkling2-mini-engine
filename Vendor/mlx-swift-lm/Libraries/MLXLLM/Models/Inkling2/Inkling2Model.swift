// Inkling 2 (`inkling2_loop`) text model: normed embedding, 24 stored layers
// with layers 6..<18 run three times (passes 2 and 3 restart from the pre-loop
// state and take messages from the previous pass), block attention residuals,
// final residual mix, norm, unembedding and logit softcap. Reference:
// transformers PR 51050 `Inkling2LoopTextModel` (Apache-2.0).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// No-cache full-recompute state: every call attends only its own tokens and
/// keeps no K/V and no convolution state. This is the test oracle path.
public final class Inkling2FullSequenceState: Inkling2StepState {
    public let positions: MLXArray

    /// `positions`: `[B, L]` or `[1, L]`; defaults to `0 ..< L`.
    public init(length: Int, positions: MLXArray? = nil) {
        self.positions =
            positions ?? MLXArray((0 ..< length).map { Int32($0) }).reshaped(1, length)
    }

    public func convState(slot: Int, _ kind: Inkling2ConvKind) -> MLXArray? { nil }
    public func setConvState(
        slot: Int, _ kind: Inkling2ConvKind, _ state: MLXArray, input: MLXArray
    ) {}

    public func attend(slot: Int, _ inputs: Inkling2AttentionInputs) -> MLXArray {
        Inkling2ReferenceAttention.attend(
            inputs, keys: inputs.keys, values: inputs.values, keyPositions: inputs.positions)
    }
}

/// Hidden states captured for the drafter: the partial state entering each
/// requested visit (`[B, L, hidden]`, model dtype), and the final-norm output
/// under the key `visitCount`.
public typealias Inkling2CapturedHidden = [Int: MLXArray]

/// Verification schedules chosen independently by width using synthetic data.
enum Inkling2VerifySchedule: Int, Sendable {
    case stock = 0
    case splitSix = 1
    case splitOne = 2
    case wideOne = 3

    var splitGate: Bool { self == .splitSix || self == .splitOne }
}

private final class Inkling2PreparedModelCell: @unchecked Sendable {
    final class Snapshot: @unchecked Sendable {
        let dtype: DType
        let hidden: Int
        let layers: [Inkling2Kernels.PreparedLayer?]
        private let scheduleLock = NSLock()
        private var attempted = false
        private var chosen: Inkling2VerifySchedule = .stock
        private var reducedWide = false
        var wideSchedule: Inkling2VerifySchedule {
            scheduleLock.withLock { reducedWide ? .wideOne : .stock }
        }
        func chooseWide() { scheduleLock.withLock { reducedWide = true } }
        var schedule: Inkling2VerifySchedule { scheduleLock.withLock { chosen } }
        func claimTrial() -> Bool {
            scheduleLock.withLock {
                if attempted { return false }
                attempted = true
                return true
            }
        }
        func choose(_ candidate: Inkling2VerifySchedule) {
            scheduleLock.withLock { chosen = candidate }
        }
        let messageQuerySrc, messageQueryFP32: MLXArray
        init(_ dtype: DType, _ hidden: Int, _ layers: [Inkling2Kernels.PreparedLayer?], _ src: MLXArray, _ fp32: MLXArray) {
            self.dtype = dtype; self.hidden = hidden; self.layers = layers
            self.messageQuerySrc = src; self.messageQueryFP32 = fp32
        }
    }
    private let lock = NSLock()
    private var current: Snapshot?
    func invalidate() { lock.withLock { current = nil } }

    func snapshot(for model: Inkling2TextModel, dtype: DType, hidden: Int) -> Snapshot {
        let mq = model.messageInput.query
        if let s = lock.withLock({ current }), s.dtype == dtype, s.hidden == hidden, s.messageQuerySrc === mq { return s }
        let prepared = model.layers.map { Inkling2Kernels.prepareLayer($0, dtype: dtype, hidden: hidden) }
        let built = Snapshot(dtype, hidden, prepared, mq, mq.dtype == .float32 ? mq : mq.asType(.float32))
        lock.withLock { current = built }
        return built
    }

    func prepare(for model: Inkling2TextModel, dtype: DType) {
        let s = snapshot(for: model, dtype: dtype, hidden: model.configuration.hiddenSize)
        var v = s.layers.compactMap { $0?.preparedViewsToEval }.flatMap { $0 }
        if s.messageQueryFP32 !== s.messageQuerySrc { v.append(s.messageQueryFP32) }
        if !v.isEmpty { eval(v) }
    }
}

public final class Inkling2TextModel: Module {
    public let configuration: Inkling2TextConfiguration
    @ModuleInfo(key: "embed") var embedding: Embedding
    @ModuleInfo(key: "embed_norm") var embeddingNorm: Inkling2RMSNorm
    let layers: [Inkling2DecoderLayer]
    @ModuleInfo(key: "message_input") var messageInput: Inkling2MessageAttentionResidual
    @ModuleInfo(key: "final_input") var finalInput: Inkling2BlockAttentionResidual
    @ModuleInfo(key: "norm") var norm: Inkling2RMSNorm
    private let _prepared = Inkling2PreparedModelCell()

    public init(_ c: Inkling2TextConfiguration, expertFormat: Inkling2ExpertFormat = .dense) {
        configuration = c
        _embedding.wrappedValue = Embedding(
            embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _embeddingNorm.wrappedValue = Inkling2RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        layers = (0 ..< c.hiddenLayers).map {
            Inkling2DecoderLayer(c, index: $0, expertFormat: expertFormat)
        }
        _messageInput.wrappedValue = Inkling2MessageAttentionResidual(
            loopLayers: c.loopLayerCount, hidden: c.hiddenSize)
        _finalInput.wrappedValue = Inkling2BlockAttentionResidual(hidden: c.hiddenSize, queries: 1)
        _norm.wrappedValue = Inkling2RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func prepareFusedLayers(dtype: DType) { _prepared.prepare(for: self, dtype: dtype) }
    func invalidateDecodeProjections() {
        _prepared.invalidate()
        for layer in layers { layer.invalidatePreparedState() }
    }

    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateDecodeProjections()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    /// Normed token embeddings in the model dtype.
    public func embed(_ tokens: MLXArray) -> MLXArray {
        let raw = embedding(tokens)
        return Inkling2StageFusion.rmsNormCast(embeddingNorm, raw, dtype: raw.dtype)
    }

    /// Runs every visit. `inputs`: normed embeddings `[B, L, hidden]`. Returns
    /// the final-norm hidden state in the model dtype and the requested captures.
    /// Runs one visit alone: `hidden` is the partial state entering it,
    /// `blocks` the completed block states, `messages` (`[B, L, 4, hidden]`)
    /// the previous pass's messages in later loop passes. Oracle checks feed
    /// reference inputs here to test each application in isolation.
    public func runVisit(
        _ visit: Int, hidden: MLXArray, blocks: [MLXArray], messages: MLXArray?,
        state: Inkling2StepState
    ) -> MLXArray {
        let (layer, pass) = configuration.visits[visit]
        return layers[layer](
            hidden, blocks: blocks, messages: messages,
            slot: configuration.slot(layer: layer, pass: pass), state: state)
    }

    /// Messages of every loop layer, `[B, L, loop layers, 4, hidden]`, from the
    /// previous pass's block states (after the pre-loop ones) and final partial state.
    public func loopMessages(previousBlocks: [MLXArray], previousHidden: MLXArray) -> MLXArray {
        messageInput(blocks: previousBlocks, partial: previousHidden)
    }

    /// `norm(final_input(blocks, hidden))` in the model dtype of `hidden`.
    public func finalNorm(blocks: [MLXArray], hidden: MLXArray, dtype: DType) -> MLXArray {
        if Inkling2RowExact.active, Inkling2Kernels.fusedLayerActive,
            hidden.ndim >= 2, Inkling2Kernels.supportsActivation(dtype),
            Inkling2Kernels.supportsActivation(norm.weight.dtype),
            (hidden.dtype == dtype || hidden.dtype == .float32),
            blocks.count <= 6, blocks.allSatisfy({ $0.dtype == dtype && $0.shape == hidden.shape })
        {
            let h = hidden.dim(-1)
            let rows = hidden.size / h
            if h % 32 == 0, rows > 0 {
                let fq = finalInput.query
                let out = Inkling2Kernels.rowMix(
                    partial: hidden.reshaped(rows, h), convolved: nil,
                    blocks: blocks.map { $0.reshaped(rows, h) },
                    queries: fq.dtype == .float32 ? fq : fq.asType(.float32),
                    norms: [norm.weight], gates: false, messages: nil, msg0: 0,
                    eps: norm.eps, dtype: dtype, rows: rows, hidden: h)[0]
                return out.squeezed(axis: 0).reshaped(hidden.shape)
            }
        }
        if !Inkling2RowExact.active,
            let fused = Inkling2ResidualMix.mixNormCast1(
                queries: finalInput.query, states: blocks + [hidden], norm: norm, dtype: dtype)
        {
            return fused
        }
        return Inkling2StageFusion.rmsNormCast(
            norm, finalInput(blocks: blocks, partial: hidden)[.ellipsis, 0, 0...], dtype: dtype)
    }

    private static func envInt(_ key: String) -> Int? {
        ProcessInfo.processInfo.environment[key].flatMap {
            Int($0.trimmingCharacters(in: .whitespacesAndNewlines))
        }
    }

    /// Enlarged command-buffer limits for prefill submissions (`DARKBLOOM_INKLING2_PREFILL_CB_OPS`:
    /// 0 keeps MLX defaults, else `(operations: v, megabytes: 1 << 20)`, default 400).
    static let prefillCommandBufferLimits: GPU.CommandBufferLimits? = {
        guard let v = envInt("DARKBLOOM_INKLING2_PREFILL_CB_OPS") else {
            return GPU.CommandBufferLimits(operations: 400, megabytes: 1 << 20)
        }
        return v > 0 ? GPU.CommandBufferLimits(operations: v, megabytes: 1 << 20) : nil
    }()

    /// Periodic prefill flush cadence: stride (default 12; 0 = single flush at visit 8)
    /// and first visit (default 2 when periodic, 8 when single; 0 disables early flushes).
    static let prefillEarlyStride: Int = max(0, envInt("DARKBLOOM_INKLING2_PREFILL_EARLY_STRIDE") ?? 12)
    static let prefillEarlyFirst: Int = {
        if let v = envInt("DARKBLOOM_INKLING2_PREFILL_EARLY_FIRST") { return max(0, v) }
        return prefillEarlyStride == 0 ? 8 : 2
    }()

    static func withPrefillLimits(_ body: () -> Void) {
        if let limits = prefillCommandBufferLimits {
            GPU.withCommandBufferLimits(limits, body)
        } else {
            body()
        }
    }

    /// `visitOutput` receives each visit's output. When `lastRowOnly` is true,
    /// returns only the last position `[B, 1, hidden]` with zero prefix copies.
    public func callAsFunction(
        embeddings inputs: MLXArray, state: Inkling2StepState, capture: Set<Int> = [],
        visitOutput: ((Int, MLXArray) -> Void)? = nil, lastRowOnly: Bool = false
    ) -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
        runPrepared(
            embeddings: inputs, state: state, capture: capture, visitOutput: visitOutput,
            lastRowOnly: lastRowOnly, owner: _prepared)
    }

    private func runPrepared(
        embeddings inputs: MLXArray, state: Inkling2StepState, capture: Set<Int>,
        visitOutput: ((Int, MLXArray) -> Void)?, lastRowOnly: Bool,
        owner: Inkling2PreparedModelCell, trialSchedule: Inkling2VerifySchedule? = nil,
        coverage: Inkling2Kernels.ScheduleCoverage? = nil
    ) -> (hidden: MLXArray, captured: Inkling2CapturedHidden) {
        let c = configuration
        var captured = Inkling2CapturedHidden()
        var visit = 0
        var hidden = inputs
        var blocks: [MLXArray] = []

        let rowExact = Inkling2RowExact.active
        let isLongPrefill = !rowExact && inputs.dim(1) > 16 && Inkling2Diagnostics.section == nil
        let stepCtx = (rowExact && Inkling2Kernels.fusedLayerActive) ? Inkling2Kernels.StepContext(inputs: inputs, state: state) : nil
        let snap = stepCtx.map { owner.snapshot(for: self, dtype: $0.dtype, hidden: $0.h) }
        let schedule: Inkling2VerifySchedule
        if stepCtx?.l == 3, stepCtx?.capture == true {
            schedule = trialSchedule ?? snap?.schedule ?? .stock
        } else if stepCtx?.l == 4, stepCtx?.capture == true {
            schedule = trialSchedule ?? snap?.wideSchedule ?? .stock
        } else {
            schedule = .stock
        }
        var preparedLayers = snap?.layers
        let engine = stepCtx?.engine ?? (state as? Inkling2EngineStepState)
        let totalVisits = c.visitCount
        let dropPrefix =
            lastRowOnly && Inkling2PromptTail.enabled && !rowExact && capture.isEmpty
            && visitOutput == nil && inputs.ndim == 3 && inputs.dim(1) > 1
            && Inkling2Diagnostics.section == nil
        let early = (rowExact && engine != nil && Inkling2Diagnostics.section == nil)
            ? Inkling2EarlySubmit.plan(length: inputs.dim(1), prefill: false, rowExact: true) : nil
        var nextFlush = early?.first ?? 0
        let flushStride = early?.stride ?? 0
        var nextPrefillFlush = isLongPrefill ? Self.prefillEarlyFirst : 0

        func run(
            _ layer: Int, pass: Int, messages: MLXArray?, flatMessages: MLXArray? = nil,
            factoredMessages: Inkling2FactoredMessages? = nil
        ) {
            if !capture.isEmpty, capture.contains(visit) { captured[visit] = hidden }
            let decoder = layers[layer]
            let slot = c.slot(layer: layer, pass: pass)
            let prep: Inkling2Kernels.PreparedLayer?
            if let step = stepCtx, let candidate = preparedLayers?[layer] {
                if (pass != 0 && visitOutput == nil)
                    || candidate.matches(decoder, dtype: step.dtype, hidden: step.h)
                {
                    prep = candidate
                } else {
                    prep = nil
                    if visitOutput == nil { preparedLayers?[layer] = nil }
                }
            } else {
                prep = nil
            }
            let next: MLXArray
            if let step = stepCtx, let prep,
                let y = Inkling2Kernels.decoderLayer(
                    decoder, prepared: prep, hidden, blocks: blocks,
                    flatMessages: flatMessages, messages: messages, slot: slot, state: state,
                    step: step, verifySchedule: schedule, coverage: coverage)
            {
                next = y
            } else {
                let full = messages ?? flatMessages?.reshaped(inputs.dim(0), inputs.dim(1), 4, inputs.dim(2))
                if dropPrefix && visit == totalVisits - 1 {
                    next = Inkling2PromptTail.$dropPrefix.withValue(true) {
                        decoder(
                            hidden, blocks: blocks, messages: full,
                            factoredMessages: factoredMessages, slot: slot, state: state)
                    }
                } else {
                    next = decoder(
                        hidden, blocks: blocks, messages: full,
                        factoredMessages: factoredMessages, slot: slot, state: state)
                }
            }
            if decoder.isBlockBoundary { blocks.append(hidden) }
            hidden = next
            visitOutput?(visit, next)
            visit += 1
            if nextFlush > 0 && visit == nextFlush && visit < totalVisits {
                engine?.flushEarly(hidden: next)
                nextFlush += flushStride
            } else if nextPrefillFlush > 0 && visit == nextPrefillFlush && visit < totalVisits {
                Self.withPrefillLimits {
                    if let engine { engine.flushEarly(hidden: next) } else { asyncEval(next) }
                }
                nextPrefillFlush = Self.prefillEarlyStride > 0 ? nextPrefillFlush + Self.prefillEarlyStride : 0
            }
        }

        for layer in 0 ..< c.loop.coreStart { run(layer, pass: 0, messages: nil) }
        let preLoopHidden = hidden
        let preLoopBlocks = blocks
        for layer in c.loop.coreStart ..< c.loop.coreEnd { run(layer, pass: 0, messages: nil) }
        for pass in 1 ..< max(c.loop.passes, 1) {
            // The first loop block is the pre-loop partial state; skip it.
            let previousBlocks = Array(blocks[(preLoopBlocks.count + 1)...])
            let previousHidden = hidden
            hidden = preLoopHidden
            blocks = preLoopBlocks
            let precomputedFlat: MLXArray? = stepCtx.flatMap { step in
                snap.flatMap {
                    Inkling2Kernels.loopMessagesFlat(
                        queries: $0.messageQueryFP32, blocks: previousBlocks,
                        partial: previousHidden, launchCache: step.launchCache)
                }
            }
            let precomputed: MLXArray? = (precomputedFlat == nil && rowExact)
                ? Inkling2Kernels.loopMessages(queries: messageInput.query, blocks: previousBlocks, partial: previousHidden) : nil
            let precomputedFactored =
                (!rowExact && precomputedFlat == nil && precomputed == nil
                    && Inkling2StageFusion.active && Inkling2StageFusion.messageGateNormFuseEnabled
                    && Inkling2StageFusion.rmsNormCastFuseEnabled && Inkling2GateInput.enabled
                    && Inkling2ExactFP32.active && Inkling2Diagnostics.section == nil
                    && previousBlocks.count == 1)
                ? Inkling2ResidualMix.prepareLoopMessages(
                    queries: messageInput.query, s0: previousBlocks[0], s1: previousHidden)
                : nil
            for (i, layer) in (c.loop.coreStart ..< c.loop.coreEnd).enumerated() {
                if let precomputedFlat {
                    run(layer, pass: pass, messages: nil, flatMessages: Inkling2Kernels.plane(precomputedFlat, i))
                } else if let pf = precomputedFactored {
                    let f = Inkling2FactoredMessages(
                        s0: pf.s0, s1: pf.s1, inv0: pf.inv0, inv1: pf.inv1,
                        weights: pf.weights[i ..< i + 1].squeezed(axis: 0))
                    run(layer, pass: pass, messages: nil, factoredMessages: f)
                } else {
                    let messages: MLXArray
                    if let precomputed {
                        messages = Inkling2Kernels.plane(precomputed, i)
                    } else if !rowExact {
                        let q = messageInput.query[i ..< i + 1].squeezed(axis: 0)
                        let states = previousBlocks + [previousHidden]
                        messages = Inkling2ResidualMix.supported(queries: q, states: states)
                            ? Inkling2ResidualMix.mix(queries: q, states: states)
                            : messageInput(layer: i, blocks: previousBlocks, partial: previousHidden)
                    } else {
                        messages = messageInput(layer: i, blocks: previousBlocks, partial: previousHidden)
                    }
                    run(layer, pass: pass, messages: messages)
                }
            }
        }
        for layer in c.loop.coreEnd ..< c.hiddenLayers { run(layer, pass: 0, messages: nil) }

        let output: MLXArray
        if dropPrefix, hidden.ndim == 3 {
            output = finalNorm(
                blocks: blocks.map { $0[0..., ($0.dim(1) - 1)..., 0...] },
                hidden: hidden.dim(1) > 1 ? hidden[0..., (hidden.dim(1) - 1)..., 0...] : hidden,
                dtype: inputs.dtype)
        } else {
            output = finalNorm(blocks: blocks, hidden: hidden, dtype: inputs.dtype)
        }
        if !capture.isEmpty, capture.contains(c.visitCount) { captured[c.visitCount] = output }
        if isLongPrefill, let engine {
            Self.withPrefillLimits { engine.flushEarly(hidden: output) }
        }
        return (output, captured)
    }
}

public final class Inkling2Model: Module, LLMModel {
    public let configuration: Inkling2Configuration
    @ModuleInfo(key: "model") public var model: Inkling2TextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    /// Paged attention used by the CBv2 path: the paged kernel by default;
    /// `Inkling2GatheredAttentionCore` is the plain-MLX reference.
    public var pagedAttentionCore: any Inkling2PagedAttentionCore = Inkling2KernelAttentionCore()
    /// Certified greedy unembedding, built on first use (`Inkling2BytesCertified.swift`).
    let certifiedHead = Inkling2CertifiedHeadCell()

    public var vocabularySize: Int { configuration.text.unpaddedVocabularySize }
    public var loraLayers: [Module] { model.layers }

    public init(_ configuration: Inkling2Configuration) {
        self.configuration = configuration
        let text = configuration.text
        _model.wrappedValue = Inkling2TextModel(text)
        _lmHead.wrappedValue = Linear(text.hiddenSize, text.unpaddedVocabularySize, bias: false)
    }

    public convenience init(text: Inkling2TextConfiguration) throws {
        let data = try JSONEncoder().encode(text)
        try self.init(JSONDecoder().decode(Inkling2Configuration.self, from: data))
    }

    /// Prefill products of this model's engine steps: calls of this many rows
    /// (chunk-invariant prefill: any chunking of a prompt, and a restore at
    /// any checkpoint boundary, gives the bits of the one-shot prefill), or
    /// nil for MLX's own kernel choice, which varies with the chunk length, so
    /// engines keep the fixed chunk grid and grid-aligned checkpoints
    /// (`cbv2Capabilities`). An engine reads it when it is built. Default:
    /// `DARKBLOOM_INKLING2_INVARIANT_PREFILL=1` gives
    /// `DARKBLOOM_INKLING2_PREFILL_BLOCK_ROWS` (64) rows, otherwise nil.
    public var invariantPrefillBlockRows: Int? =
        Inkling2RowExact.invariantPrefillDefault ? Inkling2RowExact.prefillBlockRowsDefault : nil

    /// FP32 softcapped logits for normed hidden states.
    public func logits(_ hidden: MLXArray) -> MLXArray {
        if CBv2CertifiedTokenRequest.current != nil {
            let placeholder: MLXArray?
            if Inkling2RowExact.active {
                placeholder = certifiedLogits(hidden)
            } else if hidden.ndim == 3, hidden.dim(1) == 1 {
                placeholder = Inkling2RowExact.$active.withValue(true) { certifiedLogits(hidden) }
            } else if hidden.ndim == 2 {
                placeholder = Inkling2RowExact.$active.withValue(true) {
                    certifiedLogits(hidden.expandedDimensions(axis: 1))
                }.map { $0.squeezed(axis: 1) }
            } else {
                placeholder = nil
            }
            if let placeholder { return placeholder }
        }
        if !Inkling2RowExact.active, invariantPrefillBlockRows == nil,
            let coded = Inkling2BytesProjection.prefillGemv(hidden, lmHead.weight)
        {
            return Inkling2Math.softcap(
                coded.asType(.float32), configuration.text.finalLogitSoftcap)
        }
        return Inkling2RowExact.withPrefill(blockRows: invariantPrefillBlockRows) {
            Inkling2Math.softcap(
                // Prefill needs one row here; 64-row calls keep it cheap and invariant.
                Inkling2RowExact.linear(lmHead, hidden, prefillBlockRows: 64).asType(.float32),
                configuration.text.finalLogitSoftcap)
        }
    }

    /// `logits(hidden)` at the last position, `[B, 1, vocabulary]`.
    /// Under `invariantPrefillBlockRows` keeps the 64-row matrix product for
    /// chunk invariance; otherwise projects only the last row through the
    /// row-exact unembedding kernel (preserving full FP32 softcapped logits
    /// for teacher-forced conformance while cutting 64x lm_head compute).
    func lastPromptLogits(_ hidden: MLXArray) -> MLXArray {
        if let blockRows = invariantPrefillBlockRows {
            return Inkling2RowExact.withPrefill(blockRows: blockRows) {
                let tail = hidden[0..., (hidden.dim(1) - Self.promptHeadRows)..., 0...]
                let product = Inkling2RowExact.linear(lmHead, tail, prefillBlockRows: 64)
                return Inkling2Math.softcap(
                    product[0..., (Self.promptHeadRows - 1)..., 0...].asType(.float32),
                    configuration.text.finalLogitSoftcap)
            }
        }
        let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
        let product = Inkling2RowExact.$active.withValue(true) {
            Inkling2RowExact.linear(lmHead, last)
        }
        let result = Inkling2Math.softcap(
            product.asType(.float32),
            configuration.text.finalLogitSoftcap)
        Inkling2TextModel.withPrefillLimits { asyncEval(result) }
        return result
    }

    /// `embed_norm(embed(tokens))` in the model dtype: the hidden state entering layer 0.
    public func scaledInputEmbeddings(_ tokens: MLXArray) -> MLXArray {
        model.embed(tokens)
    }

    /// One forward over `tokens` or already-normed `inputEmbedding` with `state`
    /// holding K/V history and convolution states.
    public func forward(
        _ tokens: MLXArray?, inputEmbedding: MLXArray? = nil, state: Inkling2StepState,
        capture: Set<Int> = [], visitOutput: ((Int, MLXArray) -> Void)? = nil
    ) -> (logits: MLXArray, captured: Inkling2CapturedHidden) {
        let embeddings = inputEmbedding ?? model.embed(tokens!)
        let (hidden, captured) = model(
            embeddings: embeddings, state: state, capture: capture, visitOutput: visitOutput)
        return (logits(hidden), captured)
    }

    /// Full-recompute forward over `tokens` (or normed `inputEmbedding`), no
    /// cache: the test oracle path.
    public func forwardNoCache(
        _ tokens: MLXArray?, inputEmbedding: MLXArray? = nil, positions: MLXArray? = nil,
        capture: Set<Int> = [], visitOutput: ((Int, MLXArray) -> Void)? = nil
    ) -> (logits: MLXArray, captured: Inkling2CapturedHidden) {
        let length = inputEmbedding?.dim(1) ?? tokens!.dim(1)
        return forward(
            tokens, inputEmbedding: inputEmbedding,
            state: Inkling2FullSequenceState(length: length, positions: positions),
            capture: capture, visitOutput: visitOutput)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        // Paged KV only: the model keeps no contiguous K/V. Without a CBv2 engine
        // cache the forward recomputes the whole sequence it is given.
        precondition(
            cache?.isEmpty ?? true,
            "Inkling 2 serves through the CBv2 paged engine; contiguous KV caches are not supported"
        )
        return forwardNoCache(inputs).logits
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }

    /// `LanguageModel.prepare()`: concatenated attention projections and
    /// message gates per layer (`Inkling2DecoderLayer.prepareForInference`),
    /// plus exact BF16 router weight copies for prefill.
    public func prepare() throws {
        for layer in model.layers {
            layer.prepareForInference()
            Inkling2ExactFP32.warmRouterWeight(layer.mlp.router.weight)
            for gate in layer.controllers?.gates ?? [] {
                _ = Inkling2ExactFP32.exactWeight(gate.forget)
                _ = Inkling2ExactFP32.exactWeight(gate.gain)
            }
        }
        model.prepareFusedLayers(dtype: activationDType)
        if Inkling2MoEPrefill.active, let first = model.layers.first,
            first.mlp.gateSoftcap.isFinite, first.mlp.gateSoftcap > 0,
            first.mlp.upSoftcap.isFinite, first.mlp.upSoftcap > 0
        {
            _ = Inkling2MoEPrefill.constants.activationFactors(
                first.mlp.gateSoftcap, first.mlp.upSoftcap)
        }
        Inkling2BytesProjection.warm(self)
        Inkling2NVFP4Scales5.warm(self)
        Inkling2Kernels.prepareThreeRowGateUp(self)
        model.chooseStartupSchedule(self)
    }

    /// A parameter update anywhere below drops the concatenated projections
    /// until the next `prepare()` (the loader calls it after every update).
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        model.invalidateDecodeProjections()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public var excludedCheckpointNamespaces: [String] { ["model.visual"] }

    // MARK: Checkpoint

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(weights: checkpoint.weights)
        for (index, layer) in model.layers.enumerated() {
            let prefix = "model.layers.\(index).mlp.experts.w13"
            let format: Inkling2ExpertFormat
            if checkpoint.weights["\(prefix).global_scale"] != nil {
                format = .nvfp4
            } else if checkpoint.weights["\(prefix).scales"] != nil {
                format = .mxfp8
            } else {
                format = .dense
            }
            layer.mlp.experts.install(format: format)
        }
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try Inkling2Checkpoint.sanitize(weights, configuration: configuration.text)
    }
}

/// Checkpoint renames and layout conversion (transformers `conversion_mapping.py`
/// `inkling2_loop_text`), keeping the experts' native NVFP4 / MXFP8 bytes.
public enum Inkling2Checkpoint {
    public enum Failure: Error, CustomStringConvertible {
        case malformed(String)
        public var description: String {
            switch self {
            case .malformed(let what): "Inkling2 checkpoint: \(what)"
            }
        }
    }

    /// Keys loaded in FP32 like the reference's `_keep_in_fp32_modules_strict`.
    static func keepsFP32(_ key: String) -> Bool {
        key.hasSuffix("mlp.gate.weight") || key.hasSuffix("mlp.gate.bias")
            || key.contains("attn_sconv.") || key.contains("mlp_sconv.")
            || (key.contains("_sconv.weight") && !key.contains("weight_proj"))
            || key.hasSuffix("static_w")
            || key.hasSuffix("forget_weight") || key.hasSuffix("gain_weight")
            || key.hasSuffix(".query")
    }

    /// `keepVision`: pass `model.visual.*` through unchanged for the VLM wrapper;
    /// the text-only model drops it.
    public static func sanitize(
        _ weights: [String: MLXArray], configuration c: Inkling2TextConfiguration,
        keepVision: Bool = false
    ) throws -> [String: MLXArray] {
        var out = [String: MLXArray]()
        var experts = [String: [String: MLXArray]]()
        var messageQueries: MLXArray?
        var messageKVQueries: MLXArray?

        for (rawKey, value) in weights {
            var key = rawKey
            if key.hasPrefix("model.visual.") || key.hasPrefix("visual.") {
                if keepVision { out[key] = value }
                continue
            }
            if key.hasPrefix("model.llm.") {
                key = "model." + key.dropFirst("model.llm.".count)
            } else if key.hasPrefix("language_model.") {
                key = "model." + key.dropFirst("language_model.".count)
            }
            if key == "model.unembed.weight" {
                out["lm_head.weight"] = value[0 ..< c.unpaddedVocabularySize]
                continue
            }
            if key == "model.middle_cycle_cross_pass_queries" {
                messageQueries = value
                continue
            }
            if key == "model.middle_cycle_cross_pass_kv_queries" {
                messageKVQueries = value
                continue
            }
            if let range = key.range(of: "model.attn_res.attn_queries.") {
                guard let i = Int(key[range.upperBound...]) else {
                    throw Failure.malformed("attention query \(key)")
                }
                out["model.layers.\(i + 1).attention_input.query"] = value.asType(.float32)
                continue
            }
            if let range = key.range(of: "model.attn_res.mlp_queries.") {
                guard let i = Int(key[range.upperBound...]) else {
                    throw Failure.malformed("mlp query \(key)")
                }
                out["model.layers.\(i).mlp_input.query"] = value.asType(.float32)
                continue
            }
            if key == "model.attn_res.output_query" {
                out["model.final_input.query"] = value.asType(.float32)
                continue
            }
            if let range = key.range(of: ".mlp.experts.") {
                let prefix = String(key[..<range.lowerBound])
                experts[prefix, default: [:]][String(key[range.upperBound...])] = value
                continue
            }
            out[key] = keepsFP32(key) ? value.asType(.float32) : value
        }

        if let q = messageQueries, let kv = messageKVQueries {
            // [query, mlp] and [key, value] per loop layer -> [q, k, v, mlp].
            let loop = q.dim(0) / 2
            let qm = q.reshaped(loop, 2, -1)
            let kvm = kv.reshaped(loop, 2, -1)
            out["model.message_input.query"] = concatenated(
                [qm[0..., 0 ..< 1], kvm, qm[0..., 1 ..< 2]], axis: 1
            ).asType(.float32)
        } else if messageQueries != nil || messageKVQueries != nil {
            throw Failure.malformed("message queries need both query tensors")
        }

        for (prefix, tensors) in experts {
            let converted = try convertExperts(tensors, configuration: c, layer: prefix)
            for (name, value) in converted { out["\(prefix).mlp.experts.\(name)"] = value }
        }
        return out
    }

    /// Native bank tensors for `w13` / `w2`: the stored bytes viewed as `uint32`,
    /// the FP8 scale bytes as is, and stored row order (no re-layout).
    static func convertExperts(
        _ t: [String: MLXArray], configuration c: Inkling2TextConfiguration, layer: String
    ) throws -> [String: MLXArray] {
        var out = [String: MLXArray]()
        for bank in ["w13", "w2"] {
            guard let weight = t["\(bank)_weight"] else {
                // Dense exports name the merged banks directly.
                if let dense = t["\(bank).weight"] { out["\(bank).weight"] = dense }
                continue
            }
            if let amax = t["\(bank)_weight_amax"] {
                guard let scale = t["\(bank)_weight_scale"],
                    let denominator = t["\(bank)_weight_outer_scale_denominator"],
                    weight.dtype == .uint8, scale.dtype == .uint8
                else { throw Failure.malformed("\(layer) \(bank) NVFP4 tensors") }
                out["\(bank).weight"] = weight.view(dtype: .uint32)
                out["\(bank).scales"] = scale
                // MLX applies global_scale / (448 * 6); the reference factor is
                // amax / denominator. With the stored denominator 2688 this is amax exactly.
                out["\(bank).global_scale"] =
                    amax.asType(.float32)
                    * (Float(448 * 6) / denominator.asType(.float32).reshaped([]))
            } else if let scale = t["\(bank)_weight_scale"] {
                guard weight.dtype == .uint8, scale.dtype == .uint8 else {
                    throw Failure.malformed("\(layer) \(bank) MXFP8 tensors")
                }
                out["\(bank).weight"] = weight.view(dtype: .uint32)
                out["\(bank).scales"] = scale
            } else {
                out["\(bank).weight"] = weight
            }
        }
        return out
    }
}

// Calibrate only during model preparation. The training-free policy never sees
// any request, generation history, benchmark metric, output token or target.
private extension Inkling2TextModel {
    enum TrialError: Error {
        case budget, geometry, incomplete, unverified, nonfinite
        case coverage(split: Bool, visits: Int, packed: Int, touches: Int)
    }

    struct TrialInput {
        let embeddings: MLXArray
        let liveCount: Int
        let limit: MLXArray
        let sibling: MLXArray
    }

    fileprivate func chooseStartupSchedule(_ wrapper: Inkling2Model) {
        let c = configuration
        guard Device.defaultDevice().deviceType == .gpu,
            wrapper.activationDType == .bfloat16,
            wrapper.pagedAttentionCore is Inkling2KernelAttentionCore,
            c.hiddenSize == 2304, c.kvHeads == 8, c.headDim == 128, c.attentionHeads == 24,
            c.convKernelSize == 4, c.experts == 128, c.expertsPerToken == 8,
            layers.count == 24, c.visitCount == 48, c.slidingWindow >= 128,
            wrapper.vocabularySize >= 8192, Inkling2Diagnostics.section == nil,
            Inkling2Diagnostics.routerIndices == nil, Inkling2Diagnostics.routerSelection == nil,
            Inkling2SiblingVerify.current == nil, CBv2MTPVerificationRowLimit.current == nil,
            Inkling2Kernels.fusedLayerActive, Inkling2Kernels.fusedMlpRouterEnabled,
            Inkling2PagedAttention.fusedAttnPrepActive,
            Inkling2BytesProjection.attnPregateEnabled, Inkling2BytesProjection.oProjPrepackEnabled,
            Inkling2BytesProjection.slcMoeExp == 6,
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SLC_MOE_EXP"] == nil,
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STARTUP_TRIAL"] != "0",
            Memory.memoryLimit - Memory.activeMemory >= 768 * 1024 * 1024
        else { return }
        let target = _prepared.snapshot(for: self, dtype: .bfloat16, hidden: c.hiddenSize)
        guard target.layers.count == 24, target.claimTrial() else { return }
        for item in target.layers {
            guard let p = item, p.dtype == .bfloat16, p.hidden == 2304,
                p.gateUp.inputs == 2304, p.gateUp.outputs == 2304, p.gateUp.experts == 128,
                Inkling2Kernels.canUsePackedPlan(
                    dtype: .bfloat16, rows: 3, experts: 128, topK: 8,
                    gateUp: p.gateUp, down: p.downBank),
                let s = p.gateUp.scales,
                Inkling2NVFP4Scales5.lookup(s, format: p.gateUp.format, k: 2304) != nil
            else { return }
        }
        do {
            let choice = try compareSchedules(wrapper)
            target.choose(choice)
        } catch { return }
        // The three-row decision is final. A failed or inconclusive four-row
        // comparison leaves it untouched and uses six predictions at width four.
        guard Memory.memoryLimit - Memory.activeMemory >= 768 * 1024 * 1024 else { return }
        do {
            let wideChoice = try compareSchedules(wrapper, wide: true)
            if wideChoice == .wideOne { target.chooseWide() }
        } catch { return }
    }

    /// Build a small, independent history. No synthetic KV or prediction
    /// crosses into the model's real prepared layers or a caller-owned cache.
    func compareSchedules(_ wrapper: Inkling2Model, wide: Bool = false) throws -> Inkling2VerifySchedule {
        // The fused router's reusable counters are keyed by router and stream.
        // A private stream keeps even that mutable scratch out of live decoding.
        try MLX.Stream.withNewDefaultStream {
            try self.runStartupComparison(wrapper, wide: wide)
        }
    }

    func runStartupComparison(_ wrapper: Inkling2Model, wide: Bool) throws -> Inkling2VerifySchedule {
        func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
        let begun = now()
        let width = wide ? 4 : 3
        let softLimit: UInt64 = wide ? 1_100_000_000 : 1_950_000_000
        func checkBudget() throws {
            if now() - begun >= softLimit { throw TrialError.budget }
        }
        let c = configuration
        let history = min(502, ((c.slidingWindow - 12) / 16) * 16 + 6)
        let kinds = c.cbv2LayerKinds
        guard kinds.count == 48 else { throw TrialError.geometry }
        let poolConfig = PagedKVPoolConfig(
            pageSize: 16, capacityBytes: 224 * 1024 * 1024, dtype: .bfloat16,
            maxPrefillChunk: 512, nominalMaxSequenceLength: 768, segmentSizeBytes: 64 * 1024 * 1024)
        let backend = try PagedKVBackend(layerKinds: kinds, config: poolConfig)
        let sequence = try backend.makeSequenceState(
            layerKinds: kinds, promptLength: history, maxLength: history + width)
        defer { backend.release(sequence) }
        let rows = sequence.compactMap { $0 as? PagedSequenceKV }
        let caches = backend.makeLayerCaches()
        guard rows.count == 48, caches.count == 48 else { throw TrialError.geometry }

        // Private deterministic samples. Leave MLX's process RNG untouched.
        var seed: UInt64 = 0x7d12_64ac_8e2c_3195
        func sample() -> UInt32 {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return UInt32(truncatingIfNeeded: seed >> 32)
        }
        func values(_ shape: [Int]) -> MLXArray {
            let count = shape.reduce(1, *)
            let v: [Float] = (0 ..< count).map { _ in
                Float(Int(sample() >> 16) - 32768) / 131072
            }
            return MLXArray(v, shape).asType(.bfloat16)
        }
        let k = values([8, history, 128]), v = values([8, history, 128])
        eval(k, v)
        for (i, row) in rows.enumerated() {
            if i % 2 == 0 { _ = row.update(keys: k, values: v) }
            else { _ = row.update(keys: v, values: k) }
            guard row.absoluteOffset == history else { throw TrialError.incomplete }
            caches[i].setRows([row])
        }
        eval(caches.flatMap { $0.innerState() })
        let spec = wrapper.cbv2RecurrentStateSpec
        var committed: [Int: CBv2RecurrentLayerState] = [:]
        var seeds: [MLXArray] = []
        for layer in spec.layers {
            let conv = values(layer.convShape), ssm = values(layer.ssmShape)
            committed[layer.modelLayerIndex] = CBv2RecurrentLayerState(conv: conv, ssm: ssm)
            seeds.append(conv)
            seeds.append(ssm)
        }
        eval(seeds)
        let recurrent = try CBv2RecurrentRequestState(spec: spec, adoptedCommitted: committed)
        defer { try? recurrent.release() }
        let core = Inkling2KernelAttentionCore()
        let trial = Inkling2PreparedModelCell()
        trial.prepare(for: self, dtype: .bfloat16)
        func makeInput(_ live: Int, fork: Bool = false) -> TrialInput {
            let ceiling = UInt32(min(wrapper.vocabularySize - 1, 60000))
            let ids = (0 ..< width).map { _ in Int32(1 + sample() % ceiling) }
            let x = embed(MLXArray(ids, [1, width]))
            let limit = MLXArray([Int32(live)])
            let sibling = MLXArray([Int32(fork ? 1 : 0)])
            eval(x, limit, sibling)
            return TrialInput(embeddings: x, liveCount: live, limit: limit, sibling: sibling)
        }
        let inputs = wide
            ? [makeInput(3), makeInput(4)]
            : [makeInput(1), makeInput(2), makeInput(3, fork: true), makeInput(3)]
        let limits = wrapper.speculativeCommandBufferLimits
        try checkBudget()

        // Each run starts at the same physical offset and committed recurrence.
        // Every prefetch predictor sees the preceding synthetic batch.
        func replay(
            _ input: TrialInput, schedule: Inkling2VerifySchedule, inspect: Bool, cold: Bool = false
        ) throws -> (elapsed: Double, words: [UInt16]) {
            try checkBudget()
            guard input.embeddings.shape == [1, width, 2304],
                (1 ... width).contains(input.liveCount),
                schedule == .stock || ((schedule == .wideOne) == wide)
            else { throw TrialError.geometry }
            let ev = try recurrent.bind()
            var closed = false
            defer { if !closed { try? ev.rollback() } }
            let coverage = Inkling2Kernels.ScheduleCoverage()
            var observed: [MLXArray] = []
            let observer: ((Int, MLXArray) -> Void)? = inspect ? { _, x in observed.append(x) } : nil
            func execute() throws -> (MLXArray, [MLXArray]) {
                let state = Inkling2EngineStepState(
                    configuration: c, caches: caches, kvCaches: caches, pagedCaches: caches,
                    recurrentState: [ev], length: width, positionIds: nil, core: core,
                    dtype: .bfloat16, capturesPositions: true)
                let output = self.runPrepared(
                    embeddings: input.embeddings, state: state, capture: [], visitOutput: observer,
                    lastRowOnly: false, owner: trial, trialSchedule: schedule, coverage: coverage)
                let roots = try ev.evaluate()
                eval([output.hidden] + roots + caches.flatMap { $0.innerState() } + observed)
                return (output.hidden, roots)
            }
            let start = now()
            let (hidden, roots) = try Inkling2RowExact.$active.withValue(true) {
                try Inkling2SiblingVerify.withFlag(input.sibling) {
                    try CBv2MTPVerificationRowLimit.$current.withValue(.init(input.limit)) {
                        if let limits { return try GPU.withCommandBufferLimits(limits, execute) }
                        return try execute()
                    }
                }
            }
            let elapsed = Double(now() - start)
            let split = schedule.splitGate
            guard coverage.visits == 48, coverage.packed == (split ? 48 : 0),
                cold || coverage.touches == 48,
                coverage.earlyReads == (split ? 24 : 0),
                coverage.widePlans == (wide ? 48 : 0),
                coverage.singleTouches == (schedule == .splitOne || schedule == .wideOne ? 48 : 0)
            else {
                throw TrialError.coverage(split: split, visits: coverage.visits,
                    packed: coverage.packed, touches: coverage.touches)
            }
            guard roots.count == 96, hidden.shape == [1, width, 2304],
                rows.allSatisfy({ $0.absoluteOffset == history + width }),
                caches.allSatisfy({ !$0.qwen4HasWriteFault })
            else { throw TrialError.incomplete }
            var words: [UInt16] = []
            if inspect {
                guard observed.count == 48 else { throw TrialError.incomplete }
                let live = input.liveCount
                var check: [MLXArray] = []
                for x in observed + [hidden] {
                    guard x.shape == [1, width, 2304] else { throw TrialError.geometry }
                    check.append(x[0..., 0 ..< live, 0...].reshaped(-1))
                }
                for (i, x) in roots.enumerated() {
                    guard x.shape == [width, 3, i % 2 == 0 ? 2048 : 4608] else { throw TrialError.geometry }
                    check.append(x[0 ..< live].reshaped(-1))
                }
                for row in rows {
                    let snapshot = row.snapshot()
                    guard snapshot.offset == history + width else { throw TrialError.incomplete }
                    for x in [snapshot.keys, snapshot.values] {
                        guard x.shape == [1, 8, history + width, 128] else { throw TrialError.geometry }
                        check.append(x[0..., 0..., history ..< history + live, 0...].reshaped(-1))
                    }
                }
                guard check.count == 241, check.allSatisfy({ $0.dtype == .bfloat16 })
                else { throw TrialError.geometry }
                let all = concatenated(check, axis: 0).view(dtype: .uint16)
                words = all.asArray(UInt16.self)
                guard words.count == live * (49 * 2304 + 48 * (3 * (2048 + 4608) + 2 * 1024)),
                    words.allSatisfy({ ($0 & 0x7f80) != 0x7f80 })
                else { throw TrialError.nonfinite }
            }
            try ev.rollback()
            closed = true
            for (i, row) in rows.enumerated() {
                row.rollback(width)
                guard row.absoluteOffset == history else { throw TrialError.incomplete }
                caches[i].setRows([row])
            }
            try checkBudget()
            return (elapsed, words)
        }

        if wide {
            // Validate both the three-live and all-live four-row paths before
            // timing. Both keep the ordinary gate and QKV dependency.
            for (index, input) in inputs.enumerated() {
                let stock = try replay(input, schedule: .stock, inspect: true, cold: index == 0)
                let light = try replay(input, schedule: .wideOne, inspect: true)
                guard stock.words == light.words else { throw TrialError.unverified }
            }
            var observations: [[Double]] = []
            for block in 0 ..< 3 {
                for reverse in [false, true] {
                    let oneFirst = (block % 2 == 1) != reverse
                    var ordinary: [Double] = [], one: [Double] = []
                    for reduced in [oneFirst, !oneFirst] {
                        for input in inputs {
                            let ns = try replay(
                                input, schedule: reduced ? .wideOne : .stock, inspect: false
                            ).elapsed
                            guard ns.isFinite, ns > 0 else { throw TrialError.incomplete }
                            if reduced { one.append(ns) } else { ordinary.append(ns) }
                        }
                    }
                    observations.append(zip(one, ordinary).map { $0.0 / $0.1 })
                }
            }
            try checkBudget()
            return keepOneForWide(observations) ? .wideOne : .stock
        }

        // Each timed pass starts on the same predictor history, built by the
        // third fixture. A complete rotation includes both orders of each pair.
        // Check all three implementations before collecting any timing evidence.
        for (index, input) in inputs.enumerated() {
            let a = try replay(input, schedule: .stock, inspect: true, cold: index == 0)
            let b = try replay(input, schedule: .splitSix, inspect: true)
            let c = try replay(input, schedule: .splitOne, inspect: true)
            guard a.words == b.words, a.words == c.words else { throw TrialError.unverified }
        }
        let orders: [[Inkling2VerifySchedule]] = [
            [.stock, .splitSix, .splitOne],
            [.splitSix, .splitOne, .stock],
            [.splitOne, .stock, .splitSix],
        ]
        var timings: [[[Double]]] = []
        for order in orders {
            for sequence in [order, Array(order.reversed())] {
                // Every consecutive triplet has one of each arm and input.
                // Keep the input cycle fixed so the router sees the same
                // preceding fixture for all measured instances of an input.
                var elapsed = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
                for row in 0 ..< 3 {
                    for (fixture, input) in inputs.dropFirst().enumerated() {
                        let schedule = sequence[(row + fixture) % 3]
                        let ns = try replay(input, schedule: schedule, inspect: false).elapsed
                        guard ns.isFinite, ns > 0 else { throw TrialError.incomplete }
                        elapsed[schedule.rawValue][fixture] = ns
                    }
                }
                timings.append(elapsed)
            }
        }
        try checkBudget()
        return chooseVerifiedSchedule(timings, orders: orders)
    }

    /// A separate test for the four-row expert read budget. A win at three
    /// rows is neither necessary nor sufficient for reducing this read.
    func keepOneForWide(_ ratios: [[Double]]) -> Bool {
        guard ratios.count == 6, ratios.allSatisfy({ row in
            row.count == 2 && row.allSatisfy({ $0.isFinite && $0 > 0 && $0 < 1.08 })
        }) else { return false }
        func median(_ xs: [Double]) -> Double {
            let sorted = xs.sorted()
            return (sorted[(xs.count - 1) / 2] + sorted[xs.count / 2]) * 0.5
        }
        var paired: [[Double]] = [], before: [Double] = [], after: [Double] = []
        for block in 0 ..< 3 {
            let first = ratios[2 * block], second = ratios[2 * block + 1]
            before += block % 2 == 0 ? second : first
            after += block % 2 == 0 ? first : second
            let values = zip(first, second).map { ($0.0 * $0.1).squareRoot() }
            guard values.allSatisfy({ $0 < 1 }) else { return false }
            paired.append(values)
        }
        let all = paired.flatMap { $0 }
        let center = median(all)
        let spread = median(all.map { abs($0 - center) })
        guard median(before) < 1, median(after) < 1,
            1 - center >= max(0.030, 2 * spread)
        else { return false }
        for i in 0 ..< 2 {
            guard median(paired.map { $0[i] }) <= 0.98 else { return false }
        }
        return true
    }

    /// The two candidate schedules share a split projection. One warms all
    /// six ranked experts and the other warms only the highest-ranked expert.
    /// Both update the same history on every eligible visit.
    func chooseVerifiedSchedule(
        _ timings: [[[Double]]], orders: [[Inkling2VerifySchedule]]
    ) -> Inkling2VerifySchedule {
        guard orders.count == 3, timings.count == 6,
            timings.allSatisfy({ pass in
                pass.count == 3 && pass.allSatisfy({ row in
                    row.count == 3 && row.allSatisfy({ $0.isFinite && $0 > 0 })
                })
            })
        else { return .stock }
        func median(_ xs: [Double]) -> Double {
            let sorted = xs.sorted()
            return (sorted[(xs.count - 1) / 2] + sorted[xs.count / 2]) * 0.5
        }
        // At fixed width an additive effect on log time from the schedule
        // or the input cancels in each triplet's geometric mean. Remove half
        // of the common clock change. Full correction would also spread
        // isolated delays into both other arms. Retain the raw guard below.
        var corrected = timings
        var position = Array(
            repeating: Array(repeating: Array(repeating: -1, count: 3), count: 3),
            count: 6)
        for pass in 0 ..< 6 {
            let order = orders[pass / 2]
            guard order.count == 3, order.contains(.stock), order.contains(.splitSix),
                order.contains(.splitOne)
            else { return .stock }
            let sequence = pass % 2 == 0 ? order : Array(order.reversed())
            for row in 0 ..< 3 {
                var product = 1.0
                for fixture in 0 ..< 3 {
                    let i = sequence[(row + fixture) % 3].rawValue
                    product *= timings[pass][i][fixture]
                }
                let clock: Double = pow(product, 1.0 / 6.0)
                guard clock.isFinite, clock > 0 else { return .stock }
                for fixture in 0 ..< 3 {
                    let i = sequence[(row + fixture) % 3].rawValue
                    corrected[pass][i][fixture] /= clock
                    position[pass][i][fixture] = row
                }
            }
        }
        func wins(
            _ trial: Inkling2VerifySchedule, against reference: Inkling2VerifySchedule,
            minimum: Double
        ) -> Bool {
            let i = trial.rawValue, j = reference.rawValue
            var raw: [Double] = [], before: [Double] = [], after: [Double] = []
            var blocks = Array(repeating: [Double](), count: 3)
            var fixtures = Array(repeating: [Double](), count: 3)
            for pass in 0 ..< 6 {
                for f in 0 ..< 3 {
                    let r = timings[pass][i][f] / timings[pass][j][f]
                    let v = corrected[pass][i][f] / corrected[pass][j][f]
                    guard r >= 0.8, r < 1.08, v >= 0.8, v < 1.08 else { return false }
                    raw.append(r)
                    let d = 2 * (1 - v) / (1 + v)
                    if position[pass][i][f] < position[pass][j][f] {
                        before.append(d)
                    } else {
                        after.append(d)
                    }
                    blocks[pass / 2].append(d)
                    fixtures[f].append(d)
                }
            }
            guard before.count == 9, after.count == 9,
                raw.filter({ $0 < 1 }).count >= 12, median(raw) < 0.995
            else { return false }
            let first = median(before), last = median(after)
            let center = 0.5 * (first + last)
            let all = before + after
            let mad = median(all.map { abs($0 - center) })
            let direct = reference != .stock
            guard first > 0, last > 0,
                all.filter({ $0 > 0 }).count >= (direct ? 12 : 15),
                center >= max(minimum, (direct ? 0.75 : 1.2) * mad)
            else { return false }
            if direct { return true }
            for block in blocks where median(block) <= 0 { return false }
            for fixture in fixtures where median(fixture) <= -0.005 { return false }
            return true
        }
        let six = wins(.splitSix, against: .stock, minimum: 0.010)
        let one = wins(.splitOne, against: .stock, minimum: 0.0175)
        if six {
            if one && wins(.splitOne, against: .splitSix, minimum: 0.005) {
                return .splitOne
            }
            return .splitSix
        }
        return one ? .splitOne : .stock
    }
}
