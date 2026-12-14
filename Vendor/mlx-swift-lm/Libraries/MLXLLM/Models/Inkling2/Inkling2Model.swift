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

private final class Inkling2PreparedModelCell: @unchecked Sendable {
    final class Snapshot: @unchecked Sendable {
        let dtype: DType
        let hidden: Int
        let layers: [Inkling2Kernels.PreparedLayer?]
        let messageQuerySrc, messageQueryFP32: MLXArray
        init(_ dtype: DType, _ hidden: Int, _ layers: [Inkling2Kernels.PreparedLayer?], _ src: MLXArray, _ fp32: MLXArray) {
            self.dtype = dtype; self.hidden = hidden; self.layers = layers
            self.messageQuerySrc = src; self.messageQueryFP32 = fp32
        }
    }
    private let lock = NSLock()
    private var current: Snapshot?
    private var first: Inkling2TextModel.FirstVisit?
    var firstVisit: Inkling2TextModel.FirstVisit? {
        get { lock.withLock { first } }
        set { lock.withLock { first = newValue } }
    }
    func invalidate() { lock.withLock { current = nil; first = nil } }
    var preparedLayersForWarm: [Inkling2Kernels.PreparedLayer?]? {
        lock.withLock { current?.layers }
    }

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

    /// Prepare shared and distinct QKV plans for supported speculative widths.
    func warmPairedProjections(dtype: DType) {
        guard let layers = _prepared.preparedLayersForWarm else { return }
        Inkling2Kernels.warmPairedProjections(layers, dtype: dtype)
    }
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

    private static let firstVisitEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FIRST_VISIT_TABLE"] != "0"

    private static let firstVisitKernel = MLXFast.metalKernel(
        name: "inkling2_first_visit_gather",
        inputNames: ["ids", "embedRows", "projRows", "liveRows"],
        outputNames: ["hidden", "products"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = thread_position_in_grid.y;
            const int id = ids[r];
            const uint row = uint(id < 0 ? id + V : id);
            if (i >= 1363u || row >= uint(V)) return;
            if (i < 288u) {
                reinterpret_cast<device uint4*>(hidden)[r * 288u + i] =
                    reinterpret_cast<const device uint4*>(embedRows)[row * 288u + i];
            } else if (int(r) < max(1, liveRows[0])) {
                const uint j = i - 288u;
                reinterpret_cast<device uint4*>(products)[r * 1075u + j] =
                    reinterpret_cast<const device uint4*>(projRows)[row * 1075u + j];
            }
            """)

    private static let firstVisitPFKernel = MLXFast.metalKernel(
        name: "inkling2_first_visit_pf_gather",
        inputNames: ["ids", "embedRows", "projRows"],
        outputNames: ["hidden", "products"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = thread_position_in_grid.y;
            const int id = ids[r];
            const uint row = uint(id < 0 ? id + V : id);
            if (i >= 1363u || row >= uint(V)) return;
            if (i < 288u) {
                reinterpret_cast<device uint4*>(hidden)[r * 288u + i] =
                    reinterpret_cast<const device uint4*>(embedRows)[row * 288u + i];
            } else {
                const uint j = i - 288u;
                reinterpret_cast<device uint4*>(products)[r * 1075u + j] =
                    reinterpret_cast<const device uint4*>(projRows)[row * 1075u + j];
            }
            """)

    fileprivate final class FirstVisit: @unchecked Sendable {
        let key: Inkling2BytesProjection.ActivationKey
        let vocabSize: Int
        let embeddings, projected: MLXArray
        let gathers: [Int: MLXFast.MLXFastKernel.Launch]
        let pfEmbeddings: MLXArray
        let pfProjected: MLXArray?
        let pfWeight: MLXArray?
        let pfAllowsAlignedChunks: Bool
        private let pfLock = NSLock()
        private var pfGathers: [Int: MLXFast.MLXFastKernel.Launch]

        init(
            key: Inkling2BytesProjection.ActivationKey, vocabSize: Int,
            embeddings: MLXArray, projected: MLXArray,
            gathers: [Int: MLXFast.MLXFastKernel.Launch],
            pfEmbeddings: MLXArray, pfProjected: MLXArray?, pfWeight: MLXArray?,
            pfAllowsAlignedChunks: Bool, pfGathers: [Int: MLXFast.MLXFastKernel.Launch]
        ) {
            self.key = key; self.vocabSize = vocabSize
            self.embeddings = embeddings; self.projected = projected
            self.gathers = gathers
            self.pfEmbeddings = pfEmbeddings; self.pfProjected = pfProjected
            self.pfWeight = pfWeight; self.pfAllowsAlignedChunks = pfAllowsAlignedChunks
            self.pfGathers = pfGathers
        }

        func gather(_ ids: MLXArray) -> (hidden: MLXArray, products: MLXArray)? {
            guard let launch = gathers[ids.dim(1)] else { return nil }
            let out = launch([ids, embeddings, projected, Inkling2Kernels.liveRowsScalar()])
            return (out[0], out[1])
        }

        func gatherPrefill(_ ids: MLXArray) -> (hidden: MLXArray, products: MLXArray)? {
            guard let pfProjected else { return nil }
            let l = ids.dim(1)
            guard l == 512 || (pfAllowsAlignedChunks && l > 64 && l % 64 == 0) else { return nil }
            let launch = pfLock.withLock {
                if let cached = pfGathers[l] { return cached }
                let built = Inkling2TextModel.firstVisitPFKernel.prepare(
                    template: [("V", vocabSize)], grid: (1408, l, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[1, l, embeddings.dim(-1)], [1, l, pfProjected.dim(-1)]],
                    outputDTypes: [.bfloat16, .bfloat16])
                pfGathers[l] = built
                return built
            }
            let out = launch([ids, pfEmbeddings, pfProjected])
            return (out[0], out[1])
        }
    }

    private var canUseFirstVisit: Bool {
        Self.firstVisitEnabled && !Inkling2PrefillStep.active && Inkling2Diagnostics.section == nil
            && Inkling2Kernels.fusedLayerActive && Inkling2Kernels.narrowOperands
            && Inkling2BytesProjection.active
            && Inkling2StageFusion.active && Inkling2StageFusion.rmsNormCastFuseEnabled
    }

    private var canUseFirstVisitPrefill: Bool {
        Self.firstVisitEnabled && Inkling2PrefillStep.active && !Inkling2RowExact.active
            && !Inkling2RowExact.invariantPrefill && Inkling2Diagnostics.section == nil
            && Inkling2PrefillGEMM.fastActive && Inkling2Fused.concatenationActive
            && Inkling2StageFusion.active && Inkling2StageFusion.rmsNormCastFuseEnabled
    }

    private func firstVisitSources(_ layer: Inkling2DecoderLayer) -> [MLXArray] {
        let a = layer.attention
        return [
            embedding.weight, embeddingNorm.weight, layer.inputNorm!.weight,
            a.queryProjection.weight, a.relativeLinear.weight, a.sinkProjection.weight,
            a.outputGate.weight, a.keyProjection.weight, a.valueProjection.weight,
        ]
    }

    /// The first visit has no incoming blocks or messages. Stop at the
    /// segmented product, before any position, convolution or KV inputs.
    func prepareFirstVisit() {
        let actualV = embedding.weight.dim(0)
        let allowSmall = Inkling2BytesProjection.ActivationKey.testAllowSmallTables && actualV >= 512 && actualV < 201024
        let v = allowSmall ? actualV : 201024
        let h = 2304, n = 8600
        guard canUseFirstVisit, CBv2MTPVerificationRowLimit.current == nil,
            configuration.loop.coreStart > 0, configuration.hiddenSize == h,
            embedding.weight.shape == [v, h], embedding.weight.dtype == .bfloat16,
            embeddingNorm.weight.shape == [h], embeddingNorm.weight.strides[0] == 1,
            embeddingNorm.weight.dtype == .bfloat16 || embeddingNorm.weight.dtype == .float32,
            let layer = layers.first, !layer.isFull, layer.index == 0,
            layer.attentionInput == nil, layer.inputNorm != nil,
            _prepared.firstVisit == nil,
            Inkling2BytesProjection.ActivationKey.hasRoom(bytes: v * (n + h) * 2, largestBuffer: v * n * 2),
            let prep = _prepared.snapshot(for: self, dtype: .bfloat16, hidden: h).layers[0],
            prep.matches(layer, dtype: .bfloat16, hidden: h), let spec = prep.projShared,
            spec.weightType == .bfloat16, spec.sk == 8,
            spec.sizes == [3072, 384, 24, 3072, 1024, 1024],
            let key = Inkling2BytesProjection.ActivationKey(
                firstVisitSources(layer), eps: [embeddingNorm.eps, layer.attention.eps])
        else { return }

        // Use the row-exact decode MMA with the same eight splits, even at
        // vocabulary size. A prefill GEMM would change the reduction order.
        let embeddings = embed(MLXArray(0 ..< v).asType(.int32).reshaped(1, v))
        let x = Inkling2Kernels.rowMix(
            partial: embeddings.reshaped(v, h), convolved: nil, blocks: [], queries: nil,
            norms: prep.inputNorms, gates: false, messages: nil, msg0: 0,
            eps: layer.attention.eps, dtype: .bfloat16, rows: v, hidden: h,
            epsParams: prep.epsParams)[0].reshaped(v, h)
        let projected = Inkling2Kernels.segmentedProduct(
            [x], prepared: spec, dtype: .bfloat16, rows: v, outType: .bfloat16, tryCoded: false)
        eval(embeddings, projected)

        func makeGather(_ rows: Int) -> MLXFast.MLXFastKernel.Launch {
            Self.firstVisitKernel.prepare(
                template: [("V", v)], grid: (1408, rows, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, h], [rows, n]], outputDTypes: [.bfloat16, .bfloat16])
        }

        var gathers = [Int: MLXFast.MLXFastKernel.Launch]()
        if Inkling2BytesProjection.projectionPairsEnabled, let plan = prep.pairedShared {
            for rows in [3, 4] where Inkling2BytesProjection.pairedRows(rows) {
                let launch = makeGather(rows)
                let ids = MLXArray(Array([Int32(0), Int32(v - 1), 63, 64].prefix(rows))).reshaped(1, rows)
                let ref = embed(ids)
                var pairs: MLXArray?
                _ = Inkling2Kernels.rowMix(
                    partial: ref.reshaped(rows, h), convolved: nil, blocks: [], queries: nil,
                    norms: prep.inputNorms, gates: false, messages: nil, msg0: 0,
                    eps: layer.attention.eps, dtype: .bfloat16, rows: rows, hidden: h,
                    epsParams: prep.epsParams, onProjectionPairs: { pairs = $0 }, pairsOnly: true)
                let sample = launch([ids, embeddings, projected, Inkling2Kernels.liveRowsScalar()])
                guard let pairs, let y = plan.product(pairs, rows: rows, touch: nil),
                    (ref.view(dtype: .uint16) .== sample[0].view(dtype: .uint16)).all().item(Bool.self),
                    (y.view(dtype: .uint16) .== sample[1].view(dtype: .uint16)).all().item(Bool.self)
                else { return }
                gathers[rows] = launch
            }
        }
        // Validate W=1 and W=2 against the exact unpaired rowMix + segmentedProduct path.
        for rows in [1, 2] {
            let launch = makeGather(rows)
            let samples: [[Int32]] = rows == 1 ? [[0], [Int32(v - 1)]] : [[0, Int32(v - 1)], [63, 64]]
            var ok = true
            for rawIds in samples {
                let ids = MLXArray(rawIds).reshaped(1, rows)
                let ref = embed(ids)
                let normed = Inkling2Kernels.rowMix(
                    partial: ref.reshaped(rows, h), convolved: nil, blocks: [], queries: nil,
                    norms: prep.inputNorms, gates: false, messages: nil, msg0: 0,
                    eps: layer.attention.eps, dtype: .bfloat16, rows: rows, hidden: h,
                    epsParams: prep.epsParams)[0]
                let y = Inkling2Kernels.segmentedProduct(
                    [Inkling2Kernels.plane(normed, 0)], prepared: spec, dtype: .bfloat16,
                    rows: rows, outType: .bfloat16)
                let sample = launch([ids, embeddings, projected, Inkling2Kernels.liveRowsScalar()])
                let hMatch = (ref.view(dtype: .uint16) .== sample[0].view(dtype: .uint16)).all()
                let yMatch = (y.view(dtype: .uint16) .== sample[1].view(dtype: .uint16)).all()
                eval(hMatch, yMatch)
                if !hMatch.item(Bool.self) || !yMatch.item(Bool.self) { ok = false; break }
            }
            if ok { gathers[rows] = launch }
        }
        guard !gathers.isEmpty else { return }

        // Expansion 1: Separate prefill-exact L=512 Layer-0 table (matching Inkling2PrefillGEMM.fastMatmul).
        var pfEmbeddings = embeddings
        var pfProjected: MLXArray? = nil
        var pfWeight: MLXArray? = nil
        var pfAllowsAlignedChunks = false
        var pfGathers = [Int: MLXFast.MLXFastKernel.Launch]()
        if Inkling2PrefillGEMM.fastActive, Inkling2Fused.concatenationActive,
            let inNorm = layer.inputNorm, let wPF = layer.attention.prefillSharedWeight,
            wPF.dtype == .bfloat16, wPF.ndim == 2, wPF.dim(1) == h, wPF.dim(0) >= n,
            Inkling2BytesProjection.ActivationKey.hasRoom(bytes: v * n * 2, largestBuffer: v * n * 2)
        {
            Inkling2PrefillStep.$active.withValue(true) {
                var pfChunks: [MLXArray] = []
                pfChunks.reserveCapacity((v + 511) / 512)
                var batchOut: [MLXArray] = []
                var batchEmbEq: [MLXArray] = []
                var allEmbMatch = true
                var buildOk = true
                var start = 0
                while start < v {
                    let count = min(512, v - start)
                    let chunkIds: MLXArray
                    if count == 512 {
                        chunkIds = MLXArray(start ..< (start + 512)).asType(.int32).reshaped(1, 512)
                    } else {
                        chunkIds = concatenated(
                            [MLXArray(start ..< v).asType(.int32), MLXArray.zeros([512 - count], dtype: .int32)],
                            axis: 0
                        ).reshaped(1, 512)
                    }
                    let emb512 = embed(chunkIds)
                    let embEq = (emb512[0..., 0 ..< count, 0...].view(dtype: .uint16)
                        .== embeddings[0..., start ..< (start + count), 0...].view(dtype: .uint16)).all()
                    let normed512 = Inkling2StageFusion.rmsNormCast(inNorm, emb512, dtype: .bfloat16)
                    guard let y512 = Inkling2PrefillGEMM.fastMatmul(normed512, transposedWeight: wPF) else {
                        buildOk = false; break
                    }
                    let slice = y512[0..., 0 ..< count, 0 ..< n].reshaped(count, n)
                    pfChunks.append(slice)
                    batchOut.append(slice)
                    batchEmbEq.append(embEq)
                    if batchOut.count >= 16 || start + count >= v {
                        eval(batchOut + batchEmbEq)
                        if batchEmbEq.contains(where: { !$0.item(Bool.self) }) { allEmbMatch = false }
                        batchOut.removeAll(keepingCapacity: true)
                        batchEmbEq.removeAll(keepingCapacity: true)
                    }
                    start += count
                }
                if buildOk {
                    var sepPFEmb: MLXArray? = nil
                    if !allEmbMatch {
                        if Inkling2BytesProjection.ActivationKey.hasRoom(
                            bytes: v * (n + h) * 2, largestBuffer: v * n * 2)
                        {
                            let fullPF = embed(MLXArray(0 ..< v).asType(.int32).reshaped(1, v))
                            eval(fullPF)
                            sepPFEmb = fullPF
                        } else {
                            buildOk = false
                        }
                    }
                    if buildOk {
                        let builtPF = pfChunks.count == 1 ? pfChunks[0] : concatenated(pfChunks, axis: 0)
                        eval(builtPF)
                        pfChunks.removeAll()
                        Memory.clearCache()
                        let useEmb = sepPFEmb ?? embeddings
                        func verifyPF(_ l: Int) -> MLXFast.MLXFastKernel.Launch? {
                            let basePattern: [Int32] = [0, Int32(v - 1), 63, 64, 511, Int32(v - 2)]
                            let raw = (0 ..< l).map { basePattern[$0 % basePattern.count] }
                            let ids = MLXArray(raw).reshaped(1, l)
                            let refEmb = embed(ids)
                            let refNormed = Inkling2StageFusion.rmsNormCast(inNorm, refEmb, dtype: .bfloat16)
                            guard let refY = Inkling2PrefillGEMM.fastMatmul(refNormed, transposedWeight: wPF)
                            else { return nil }
                            let refProd = refY[0..., 0..., 0 ..< n]
                            let launch = Self.firstVisitPFKernel.prepare(
                                template: [("V", v)], grid: (1408, l, 1), threadGroup: (128, 1, 1),
                                outputShapes: [[1, l, h], [1, l, n]], outputDTypes: [.bfloat16, .bfloat16])
                            let sample = launch([ids, useEmb, builtPF])
                            let hMatch = (refEmb.view(dtype: .uint16) .== sample[0].view(dtype: .uint16)).all()
                            let pMatch = (refProd.view(dtype: .uint16) .== sample[1].view(dtype: .uint16)).all()
                            eval(hMatch, pMatch)
                            return (hMatch.item(Bool.self) && pMatch.item(Bool.self)) ? launch : nil
                        }
                        if let launch512 = verifyPF(512) {
                            pfEmbeddings = useEmb
                            pfProjected = builtPF
                            pfWeight = wPF
                            pfGathers[512] = launch512
                            if let launch128 = verifyPF(128) {
                                pfGathers[128] = launch128
                                pfAllowsAlignedChunks = true
                                for lChunk in [192, 256, 320, 384, 448] {
                                    pfGathers[lChunk] = Self.firstVisitPFKernel.prepare(
                                        template: [("V", v)], grid: (1408, lChunk, 1), threadGroup: (128, 1, 1),
                                        outputShapes: [[1, lChunk, h], [1, lChunk, n]],
                                        outputDTypes: [.bfloat16, .bfloat16])
                                }
                            }
                        }
                    }
                }
            }
            Memory.clearCache()
        }

        _prepared.firstVisit = FirstVisit(
            key: key, vocabSize: v, embeddings: embeddings, projected: projected, gathers: gathers,
            pfEmbeddings: pfEmbeddings, pfProjected: pfProjected, pfWeight: pfWeight,
            pfAllowsAlignedChunks: pfAllowsAlignedChunks, pfGathers: pfGathers)
        Memory.clearCache()
    }

    /// Pre-warms per-layer paired QKV pre-product (`binding3`/`binding4`, both `flatPairs: true`
    /// and `flatPairs: false`, plus SLC-touch) and unpaired (`W=1..2`) Metal PSOs at load time so
    /// per-layer `BASE`-templated pipeline states are compiled before scored rounds begin.
    func warmWave16Kernels(dtype: DType) {
        guard CBv2PrewarmAll.enabled, dtype == .bfloat16,
            Device.defaultDevice().deviceType == .gpu,
            Inkling2BytesProjection.active, Inkling2Kernels.narrowOperands
        else { return }
        let snap = _prepared.snapshot(for: self, dtype: dtype, hidden: configuration.hiddenSize)
        let qkvSlcBytes = Inkling2BytesProjection.slcTouchQkvMB > 0
            ? Inkling2BytesProjection.slcTouchQkvMB * 1024 * 1024 : 0
        let dummyDep = MLXArray.zeros([1, configuration.hiddenSize], dtype: .bfloat16)
        var seenUnpaired = Set<String>()
        for case let prep? in snap.layers {
            let variants: [(Inkling2Kernels.PreparedSegments?, Inkling2BytesProjection.PairedProjectionPlan?, Int)] = [
                (prep.projShared, prep.pairedShared, 1),
                (prep.projDistinct, prep.pairedDistinct, 3),
            ]
            for (specOpt, pairedOpt, planes) in variants {
                guard let spec = specOpt, spec.weightType == .bfloat16 else { continue }
                let dummyPairs = MLXArray.zeros([planes, 4, spec.k], dtype: .bfloat16)
                // Warm per-layer paired projection PSOs WITHOUT cross-layer dedup because each
                // bank's `BASE` offset is a Metal template argument.
                if let plan = pairedOpt, Inkling2BytesProjection.projectionPairsEnabled {
                    for rows in [3, 4] where Inkling2BytesProjection.pairedRows(rows) {
                        if let out = plan.product(dummyPairs, rows: rows, touch: nil) {
                            eval(out)
                        }
                        if qkvSlcBytes > 0,
                            let outT = plan.product(
                                dummyPairs, rows: rows, touch: (bytes: qkvSlcBytes, orderDep: dummyDep))
                        {
                            eval(outT)
                        }
                    }
                }
                // Warm the general paired fallback path (`flatPairs: false`) per layer as well.
                for rows in [3, 4] where Inkling2BytesProjection.pairedRows(rows) {
                    let xs = (0 ..< planes).map { _ in MLXArray.zeros([rows, spec.k], dtype: .bfloat16) }
                    if let out = Inkling2BytesProjection.segmentedProduct(
                        xs, spec.segments, outType: .bfloat16, projectionPairs: dummyPairs)
                    {
                        eval(out)
                    }
                }
                guard spec.total >= 4096 else { continue }
                let sig = "\(planes):\(spec.total):\(spec.sizes)"
                guard seenUnpaired.insert(sig).inserted else { continue }
                let dep: MLXArray? = qkvSlcBytes > 0
                    ? Inkling2BytesProjection.cachedPreTile(spec.segments.map(\.weight)).flatMap {
                        Inkling2BytesProjection.slcTouch($0, byteCount: qkvSlcBytes, orderDep: dummyDep)
                    } : nil
                for rows in [1, 2] {
                    let dummyInputs = (0 ..< planes).map { _ in MLXArray.zeros([rows, spec.k], dtype: .bfloat16) }
                    if let out = Inkling2BytesProjection.segmentedProduct(
                        dummyInputs, spec.segments, outType: .bfloat16, projectionPairs: nil, slcDep: nil)
                    {
                        eval(out)
                    }
                    if let dep,
                        let outT = Inkling2BytesProjection.segmentedProduct(
                            dummyInputs, spec.segments, outType: .bfloat16, projectionPairs: nil, slcDep: dep)
                    {
                        eval(outT)
                    }
                }
            }
        }
        Memory.clearCache()
    }

    func firstVisit(_ ids: MLXArray) -> (hidden: MLXArray, products: MLXArray)? {
        guard canUseFirstVisit, Inkling2RowExact.active, ids.dtype == .int32,
            ids.ndim == 2, ids.dim(0) == 1,
            let table = _prepared.firstVisit, let layer = layers.first,
            layer.attentionInput == nil, layer.inputNorm != nil,
            table.key.matches(firstVisitSources(layer), eps: [embeddingNorm.eps, layer.attention.eps])
        else { return nil }
        return table.gather(ids)
    }

    func firstVisitPrefill(_ ids: MLXArray) -> (hidden: MLXArray, products: MLXArray)? {
        guard canUseFirstVisitPrefill, ids.dtype == .int32, ids.ndim == 2, ids.dim(0) == 1,
            let table = _prepared.firstVisit, let pfWeight = table.pfWeight,
            let layer = layers.first, !layer.isFull, layer.index == 0,
            layer.attentionInput == nil, layer.inputNorm != nil,
            layer.attention.prefillSharedWeight === pfWeight,
            table.key.matches(firstVisitSources(layer), eps: [embeddingNorm.eps, layer.attention.eps])
        else { return nil }
        return table.gatherPrefill(ids)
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

    /// Periodic prefill flush cadence: stride (default 6; 0 = single flush at visit 8)
    /// and first visit (default 2 when periodic, 8 when single; 0 disables early flushes).
    static let prefillEarlyStride: Int = max(0, envInt("DARKBLOOM_INKLING2_PREFILL_EARLY_STRIDE") ?? 6)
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
        let c = configuration
        var captured = Inkling2CapturedHidden()
        var visit = 0
        var hidden = inputs
        var blocks: [MLXArray] = []

        let rowExact = Inkling2RowExact.active
        let isLongPrefill = !rowExact && inputs.dim(1) > 16 && Inkling2Diagnostics.section == nil
        let stepCtx = (rowExact && Inkling2Kernels.fusedLayerActive) ? Inkling2Kernels.StepContext(inputs: inputs, state: state) : nil
        let snap = stepCtx.map { _prepared.snapshot(for: self, dtype: $0.dtype, hidden: $0.h) }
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
        let lateFlushStride = early?.lateStride ?? 0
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
                    flatMessages: flatMessages, messages: messages, slot: slot, state: state, step: step)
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
                // Switch only after an existing flush at or beyond halfway.
                nextFlush += visit >= totalVisits - visit ? lateFlushStride : flushStride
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
        if CBv2StepperForward.active == true, Inkling2StepperTopK.enabled,
            !Inkling2RowExact.active, invariantPrefillBlockRows == nil,
            hidden.dtype == .bfloat16, hidden.size == lmHead.weight.dim(1),
            let head = certifiedHeadIfSupported(),
            let row = Inkling2StepperTopK.logits(head: head, hidden: hidden)
        {
            return row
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
        model.warmPairedProjections(dtype: activationDType)
        Inkling2NVFP4Scales5.warm(self)
        Inkling2Kernels.prepareThreeRowGateUp(self)
        model.warmWave16Kernels(dtype: activationDType)
        Inkling2Kernels.warmExpertDecodeCodecs(self)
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
