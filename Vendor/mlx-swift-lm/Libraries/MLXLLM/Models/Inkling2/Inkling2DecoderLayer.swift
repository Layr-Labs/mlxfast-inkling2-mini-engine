// Inkling 2 decoder layer: block attention residual inputs, attention, the
// post-attention and post-MLP short convolutions and the routed MLP; loop
// layers also take messages from the previous pass. Reference: transformers
// PR 51050 `Inkling2Loop{Sliding,Full}{,Loop}DecoderLayer` (Apache-2.0).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Message gates of a loop layer (`controllers.{attn,k,v,mlp}`).
final class Inkling2Controllers: Module {
    @ModuleInfo(key: "attn") var query: Inkling2MessageGate
    @ModuleInfo(key: "k") var key: Inkling2MessageGate
    @ModuleInfo(key: "v") var value: Inkling2MessageGate
    @ModuleInfo(key: "mlp") var mlp: Inkling2MessageGate

    init(hidden: Int, rank: Int) {
        _query.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _key.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _value.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
        _mlp.wrappedValue = Inkling2MessageGate(hidden: hidden, rank: rank)
    }

    var gates: [Inkling2MessageGate] { [query, key, value, mlp] }
}

final class Inkling2DecoderLayer: Module {
    let index: Int
    let isFull: Bool
    let isBlockBoundary: Bool

    @ModuleInfo(key: "attention_input") var attentionInput: Inkling2BlockAttentionResidual?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2BlockAttentionResidual
    @ModuleInfo(key: "attn") var attention: Inkling2Attention
    @ModuleInfo(key: "mlp") var mlp: Inkling2SparseMoE
    /// Sliding layers normalize one attention input; full layers normalize q, k and v separately.
    @ModuleInfo(key: "attn_norm") var inputNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "q_input_norm") var queryNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "k_input_norm") var keyNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "v_input_norm") var valueNorm: Inkling2RMSNorm?
    @ModuleInfo(key: "mlp_norm") var mlpNorm: Inkling2RMSNorm
    @ModuleInfo(key: "attn_sconv") var postAttentionConvolution: Inkling2ShortConvolution
    @ModuleInfo(key: "mlp_sconv") var postMLPConvolution: Inkling2ShortConvolution
    @ModuleInfo(key: "controllers") var controllers: Inkling2Controllers?

    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidatePreparedState()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    /// `LanguageModel.prepare()` for this layer: concatenated attention
    /// projections and message gates.
    func prepareForInference() {
        attention.prepareDecodeProjections()
        for gate in controllers?.gates ?? [] { gate.prepareFusedGates() }
    }

    func invalidatePreparedState() {
        attention.invalidateDecodeProjections()
        for gate in controllers?.gates ?? [] { gate.invalidateFusedGates() }
    }

    /// Prefill chunks of fewer than 64 tokens take MLX's per-row expert
    /// kernels, longer ones the sorted tiled route, so a token's expert output
    /// would depend on its chunk's length. Zero tokens pad short prefill
    /// chunks to 64 rows: every chunk then takes the sorted route, where a
    /// token's result does not depend on the tokens beside it
    /// (Inkling2InvarianceProbeTests). Row-exact steps are unchanged.
    static let prefillExpertMinimumTokens = 64

    static func invariantPrefillExperts(_ mlp: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray {
        let tokens = x.size / x.dim(-1)
        guard !Inkling2RowExact.active, Inkling2RowExact.invariantPrefill,
            tokens < prefillExpertMinimumTokens
        else { return mlp(x) }
        // The grouped prefill kernel is invariant for every chunk length: no padding
        // where it takes the call (not for banks or shapes it does not cover).
        if let y = Inkling2MoEPrefill.sparseMoE(mlp, x) { return y }
        let flat = x.reshaped(tokens, x.dim(-1))
        let padded = concatenated(
            [
                flat,
                MLXArray.zeros(
                    [prefillExpertMinimumTokens - tokens, x.dim(-1)], dtype: x.dtype),
            ], axis: 0)
        let out = mlp(padded.expandedDimensions(axis: 0))
        return out[0, 0 ..< tokens].reshaped(x.shape)
    }

    init(_ c: Inkling2TextConfiguration, index: Int, expertFormat: Inkling2ExpertFormat) {
        self.index = index
        isFull = !c.isSliding(layer: index)
        isBlockBoundary = c.isBlockBoundary(index)
        let hidden = c.hiddenSize
        _attentionInput.wrappedValue =
            index > 0
            ? Inkling2BlockAttentionResidual(hidden: hidden, queries: isFull ? 3 : 1) : nil
        _mlpInput.wrappedValue = Inkling2BlockAttentionResidual(hidden: hidden, queries: 1)
        _attention.wrappedValue = Inkling2Attention(c, layer: index)
        _mlp.wrappedValue = Inkling2SparseMoE(c, format: expertFormat)
        if isFull {
            _queryNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
            _keyNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
            _valueNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
        } else {
            _inputNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
        }
        _mlpNorm.wrappedValue = Inkling2RMSNorm(dimensions: hidden, eps: c.rmsNormEps)
        _postAttentionConvolution.wrappedValue = Inkling2ShortConvolution(
            channels: hidden, kernel: c.convKernelSize)
        _postMLPConvolution.wrappedValue = Inkling2ShortConvolution(
            channels: hidden, kernel: c.convKernelSize)
        _controllers.wrappedValue =
            c.isLoopLayer(index) ? Inkling2Controllers(hidden: hidden, rank: c.loop.gateRank) : nil
    }

    /// `hidden`: the partial block state entering this layer (model dtype).
    /// `blocks`: completed block states. `messages`: `[B, L, 4, hidden]` FP32
    /// (q, k, v, mlp) in loop passes after the first. Returns the next partial
    /// state in the model dtype.
    func callAsFunction(
        _ hidden: MLXArray, blocks: [MLXArray], messages: MLXArray?, slot: Int,
        state: Inkling2StepState
    ) -> MLXArray {
        if Inkling2RowExact.active,
            let y = Inkling2Kernels.decoderLayer(
                self, hidden, blocks: blocks, messages: messages, slot: slot, state: state)
        {
            return y
        }
        let dtype = hidden.dtype
        let message: (Int) -> MLXArray? = { i in messages?[.ellipsis, i, 0...] }

        let queryInput: MLXArray
        let keyInput: MLXArray
        let valueInput: MLXArray
        if isFull {
            if controllers == nil, let attentionInput, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixNormed(
                    queries: attentionInput.query.asType(.float32), states: blocks + [hidden],
                    norms: [queryNorm!, keyNorm!, valueNorm!], outDType: dtype)
            {
                queryInput = fused[.ellipsis, 0, 0...]
                keyInput = fused[.ellipsis, 1, 0...]
                valueInput = fused[.ellipsis, 2, 0...]
            } else if let controllers, let attentionInput, let messages, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixGateInput(
                    queries: attentionInput.query.asType(.float32), states: blocks + [hidden],
                    messages: messages, msg0: 0, gateCount: 3, outDType: controllers.query.down.dtype)
            {
                queryInput = controllers.query.normalized(
                    fused.h[.ellipsis, 0, 0...], message: messages[.ellipsis, 0, 0...],
                    norm: queryNorm!, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 0, 0...])
                keyInput = controllers.key.normalized(
                    fused.h[.ellipsis, 1, 0...], message: messages[.ellipsis, 1, 0...],
                    norm: keyNorm!, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 1, 0...])
                valueInput = controllers.value.normalized(
                    fused.h[.ellipsis, 2, 0...], message: messages[.ellipsis, 2, 0...],
                    norm: valueNorm!, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 2, 0...])
            } else {
                var q = hidden
                var k = hidden
                var v = hidden
                if let attentionInput {
                    let mixed = attentionInput(blocks: blocks, partial: hidden)
                    (q, k, v) = (
                        mixed[.ellipsis, 0, 0...], mixed[.ellipsis, 1, 0...], mixed[.ellipsis, 2, 0...]
                    )
                }
                if let controllers, let mq = message(0), let mk = message(1), let mv = message(2) {
                    queryInput = controllers.query.normalized(q, message: mq, norm: queryNorm!, outDType: dtype)
                    keyInput = controllers.key.normalized(k, message: mk, norm: keyNorm!, outDType: dtype)
                    valueInput = controllers.value.normalized(v, message: mv, norm: valueNorm!, outDType: dtype)
                } else {
                    queryInput = queryNorm!(q).asType(dtype)
                    keyInput = keyNorm!(k).asType(dtype)
                    valueInput = valueNorm!(v).asType(dtype)
                }
            }
        } else {
            let norm = inputNorm!
            if controllers == nil, let attentionInput, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixNormed(
                    queries: attentionInput.query.asType(.float32), states: blocks + [hidden],
                    norms: [norm], outDType: dtype)
            {
                queryInput = fused[.ellipsis, 0, 0...]
                keyInput = queryInput
                valueInput = queryInput
            } else if let controllers, let attentionInput, let messages, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixGateInput(
                    queries: attentionInput.query.asType(.float32), states: blocks + [hidden],
                    messages: messages, msg0: 0, gateCount: 3, outDType: controllers.query.down.dtype)
            {
                let x = fused.h[.ellipsis, 0, 0...]
                queryInput = controllers.query.normalized(
                    x, message: messages[.ellipsis, 0, 0...], norm: norm, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 0, 0...])
                keyInput = controllers.key.normalized(
                    x, message: messages[.ellipsis, 1, 0...], norm: norm, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 1, 0...])
                valueInput = controllers.value.normalized(
                    x, message: messages[.ellipsis, 2, 0...], norm: norm, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 2, 0...])
            } else {
                let x =
                    attentionInput.map { $0(blocks: blocks, partial: hidden)[.ellipsis, 0, 0...] }
                    ?? hidden
                if let controllers, let mq = message(0), let mk = message(1), let mv = message(2) {
                    queryInput = controllers.query.normalized(x, message: mq, norm: norm, outDType: dtype)
                    keyInput = controllers.key.normalized(x, message: mk, norm: norm, outDType: dtype)
                    valueInput = controllers.value.normalized(x, message: mv, norm: norm, outDType: dtype)
                } else {
                    queryInput = norm(x).asType(dtype)
                    keyInput = queryInput
                    valueInput = queryInput
                }
            }
        }

        Inkling2Diagnostics.section?("inputs", [queryInput, keyInput, valueInput])
        let attended = attention(
            query: queryInput, key: keyInput, value: valueInput, slot: slot, state: state)
        Inkling2Diagnostics.section?("attention", [attended])
        var residual: MLXArray
        var mlpBlocks = blocks
        if isBlockBoundary { mlpBlocks.append(hidden) }
        // Inkling2StageFusion: the convolution and the residual add in one kernel, same bits.
        if let fused = Inkling2StageFusion.convolution(
            postAttentionConvolution, attended, tail: isBlockBoundary ? .widened : .added(hidden),
            slot: slot, kind: .postAttention, state: state)
        {
            residual = fused.output
        } else {
            let (convolved, attentionState) = postAttentionConvolution(
                attended, state: state.convState(slot: slot, .postAttention))
            state.setConvState(slot: slot, .postAttention, attentionState, input: attended)
            residual = convolved.asType(.float32)
            if !isBlockBoundary {
                residual = hidden.asType(.float32) + residual
            }
        }
        // The routed MLP stage over `residual` rows: mix, norm, experts, post-MLP
        // convolution and residual. Conv state goes through `state`.
        func routedStage(
            _ residual: MLXArray, _ mlpBlocks: [MLXArray], _ state: Inkling2StepState
        ) -> (output: MLXArray, mlpState: MLXArray) {
            let mlpNormed: MLXArray
            if let controllers, let messages, !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixGateInput(
                    queries: mlpInput.query.asType(.float32), states: mlpBlocks + [residual],
                    messages: messages, msg0: 3, gateCount: 1, outDType: controllers.mlp.down.dtype)
            {
                mlpNormed = controllers.mlp.normalized(
                    fused.h[.ellipsis, 0, 0...], message: messages[.ellipsis, 3, 0...],
                    norm: mlpNorm, outDType: dtype,
                    precomputedInput: fused.gateInputs[.ellipsis, 0, 0...])
            } else if let controllers, let mm = message(3) {
                let mlpIn = mlpInput(blocks: mlpBlocks, partial: residual)[.ellipsis, 0, 0...]
                mlpNormed = controllers.mlp.normalized(
                    mlpIn, message: mm, norm: mlpNorm, outDType: dtype)
            } else if !Inkling2RowExact.active,
                let fused = Inkling2ResidualMix.mixNormed(
                    queries: mlpInput.query.asType(.float32), states: mlpBlocks + [residual],
                    norms: [mlpNorm], outDType: dtype)
            {
                mlpNormed = fused[.ellipsis, 0, 0...]
            } else {
                let mlpIn = mlpInput(blocks: mlpBlocks, partial: residual)[.ellipsis, 0, 0...]
                mlpNormed = mlpNorm(mlpIn).asType(dtype)
            }
            Inkling2Diagnostics.section?("post-attention", [mlpNormed, residual])
            let output: MLXArray
            let mlpState: MLXArray
            if !Inkling2RowExact.active,
                let fused = Inkling2MoEPrefill.sparseMoEWithPostMLP(
                    mlp, mlpNormed, postMLPConvolution, residual: residual, dtype: dtype,
                    slot: slot, state: state)
            {
                (output, mlpState) = (fused.output, fused.next)
            } else {
                let routed = Self.invariantPrefillExperts(mlp, mlpNormed)
                Inkling2Diagnostics.section?("experts", [routed])
                if let fused = Inkling2StageFusion.convolution(
                    postMLPConvolution, routed, tail: .residual(residual, dtype), slot: slot,
                    kind: .postMLP, state: state)
                {
                    (output, mlpState) = (fused.output, fused.next)
                } else {
                    let mixed: MLXArray
                    (mixed, mlpState) = postMLPConvolution(
                        routed, state: state.convState(slot: slot, .postMLP))
                    state.setConvState(slot: slot, .postMLP, mlpState, input: routed)
                    output = (residual + mixed.asType(.float32)).asType(dtype)
                }
            }
            Inkling2Diagnostics.section?("post-mlp", [output, mlpState])
            return (output, mlpState)
        }

        // Last visit of a prompt forward that reads only its last position: the
        // routed stage runs on the tail rows. The last tail row and the next
        // conv state equal the full run's; earlier output rows are never read.
        let length = hidden.dim(1)
        if messages == nil, controllers == nil, hidden.ndim == 3,
            let tail = Inkling2PromptTail.rows(
                layer: index, length: length, kernel: postMLPConvolution.kernel,
                grouped: Inkling2PromptTail.groupedExperts(
                    mlp, rows: postMLPConvolution.kernel, hidden: hidden.dim(2), dtype: dtype))
        {
            let start = length - tail
            let tailState = Inkling2PromptTailState(positions: state.positions)
            let (tailOutput, mlpState) = routedStage(
                residual[0..., start..., 0...], mlpBlocks.map { $0[0..., start..., 0...] },
                tailState)
            state.setConvState(slot: slot, .postMLP, mlpState, input: tailOutput)
            return concatenated([hidden[0..., ..<start, 0...], tailOutput], axis: 1)
        }
        return routedStage(residual, mlpBlocks, state).output
    }
}

/// A prompt forward whose caller reads the last position only
/// (`Inkling2Model.cbv2Forward` without positions) needs, in its last visit,
/// the routed MLP and the post-MLP convolution for the last `kernel` rows:
/// no later visit reads the other rows. K/V, the attention stage and the
/// conv states of every slot still cover all rows.
enum Inkling2PromptTail {
    /// `DARKBLOOM_INKLING2_PROMPT_TAIL=0` keeps every row of the last visit.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_TAIL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PROMPT_TAIL_ROWS` overrides the tail length (cost studies).
    static let rowsOverride: Int? = {
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROMPT_TAIL_ROWS"]
            .flatMap { Int($0) }
    }()

    /// The stored layer whose visit ends the current forward; nil when the
    /// caller reads more than the last position.
    @TaskLocal static var finalLayer: Int? = nil

    /// Whether the grouped prefill kernels take `rows` tokens of this MLP.
    static func groupedExperts(_ mlp: Inkling2SparseMoE, rows: Int, hidden: Int, dtype: DType)
        -> Bool
    {
        guard let gateUp = Inkling2MoEPrefill.Bank(mlp.experts.gateUp),
            let down = Inkling2MoEPrefill.Bank(mlp.experts.down)
        else { return false }
        return Inkling2MoEPrefill.covers(
            rows: rows, hidden: hidden, dtype: dtype, topK: mlp.router.topK, gateUp: gateUp,
            down: down, tile: Inkling2MoEPrefill.tileOverride ?? Inkling2MoEPrefill.defaultTile)
    }

    /// Tail rows for `layer`, or nil when the visit keeps every row. The
    /// grouped prefill kernels (`grouped`) give a pair the same bits in any
    /// call, so the tail is the convolution's reach; other routes keep the
    /// 64-row sorted route.
    static func rows(layer: Int, length: Int, kernel: Int, grouped: Bool) -> Int? {
        guard enabled, !Inkling2RowExact.active, layer == finalLayer, kernel >= 2 else {
            return nil
        }
        let floor = grouped ? kernel : Inkling2DecoderLayer.prefillExpertMinimumTokens
        let rows = max(kernel, rowsOverride ?? floor)
        return length >= 2 * rows ? rows : nil
    }
}

/// Conv states of a tail slice: an empty history in, the next state out.
final class Inkling2PromptTailState: Inkling2StepState {
    let positions: MLXArray

    init(positions: MLXArray) { self.positions = positions }

    func convState(slot: Int, _ kind: Inkling2ConvKind) -> MLXArray? { nil }

    func setConvState(
        slot: Int, _ kind: Inkling2ConvKind, _ state: MLXArray, input: MLXArray
    ) {}

    func attend(slot: Int, _ inputs: Inkling2AttentionInputs) -> MLXArray {
        preconditionFailure("Inkling2PromptTailState does not attend")
    }
}
