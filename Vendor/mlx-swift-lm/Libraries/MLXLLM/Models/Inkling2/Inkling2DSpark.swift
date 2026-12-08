import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of the Inkling 2 DSpark drafter (`mtp.safetensors`): an anchor plus
// mask block runs through a small dense transformer whose attention reads K/V
// built from mixed target features, then a recurrent (`rnn_hidden`) Markov
// head proposes the block's tokens one by one. Numerics follow the vLLM and
// sglang ports: fp32 math, one bf16 rounding where their kernels round.

/// fp32 RMSNorm with one rounding by the caller (MLX's fused kernel rounds
/// `x * rms` to the input type before the weight multiply).
@inline(__always)
func inkling2DSparkRMS(_ x: MLXArray, _ weight: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps)
}

/// Direct native-dtype RMSNorm for the speculative drafter (accumulates in FP32
/// inside MLX's Metal kernel without extra FP32 cast/copy dispatches).
@inline(__always)
func inkling2DSparkFastRMS(_ x: MLXArray, _ weight: MLXArray, eps: Float) -> MLXArray {
    let w = weight.dtype == x.dtype ? weight : weight.asType(x.dtype)
    return MLXFast.rmsNorm(x, weight: w, eps: eps)
}

final class Inkling2DSparkAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "k_proj_ctx") var kProjContext: Linear
    @ModuleInfo(key: "v_proj_ctx") var vProjContext: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "k_norm_ctx") var kNormContext: RMSNorm

    init(_ c: Inkling2DSparkConfiguration) {
        let q = c.numAttentionHeads * c.headDim
        let kv = c.numKeyValueHeads * c.headDim
        _qProj.wrappedValue = Linear(c.hiddenSize, q, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _oProj.wrappedValue = Linear(q, c.hiddenSize, bias: false)
        _kProjContext.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _vProjContext.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNormContext.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
    }
}

final class Inkling2DSparkMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ c: Inkling2DSparkConfiguration) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        return downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class Inkling2DSparkLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "dflare_norm") var featureNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: Inkling2DSparkAttention
    @ModuleInfo(key: "mlp") var mlp: Inkling2DSparkMLP

    init(_ c: Inkling2DSparkConfiguration) {
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _featureNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _attention.wrappedValue = Inkling2DSparkAttention(c)
        _mlp.wrappedValue = Inkling2DSparkMLP(c)
    }
}

final class Inkling2DSparkMarkovHead: Module {
    @ModuleInfo(key: "markov_w1") var tokenEmbedding: Embedding
    @ModuleInfo(key: "rnn_proj") var rnnProjection: Linear
    @ModuleInfo(key: "hidden_out") var hiddenOut: Linear
    @ModuleInfo(key: "dflare_norm") var featureNorm: RMSNorm

    init(_ c: Inkling2DSparkConfiguration) {
        let r = c.markovRank
        _tokenEmbedding.wrappedValue = Embedding(
            embeddingCount: c.paddedVocabularySize, dimensions: r)
        _rnnProjection.wrappedValue = Linear(2 * r + 2 * c.hiddenSize, 3 * r, bias: true)
        _hiddenOut.wrappedValue = Linear(r, c.hiddenSize, bias: true)
        _featureNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }
}

/// Target tensors the drafter shares: the normed token embedding of the
/// anchor and the unembedding (LM head) for base logits.
public protocol Inkling2DSparkTarget: AnyObject {
    /// `embed_norm(embed(ids))` for `ids` [B, L]: [B, L, hidden].
    func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray
    /// The unembedding `model.llm.unembed.weight`, [padded vocabulary, hidden].
    var dsparkUnembedWeight: MLXArray { get }
    /// The certified head over `dsparkUnembedWeight` (int6/int8 proxies and the
    /// exact row product), shared with the target's own certified sampling; nil
    /// when unavailable. The drafter then reads the full unembedding.
    func dsparkCertifiedHead() -> Inkling2CertifiedHead?
}

extension Inkling2DSparkTarget {
    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { nil }
}

/// Plain-array target used by tests and drafter-only runs.
public final class Inkling2DSparkArrayTarget: Inkling2DSparkTarget {
    public let embedding: MLXArray
    public let embeddingNorm: MLXArray
    public let unembedding: MLXArray
    public let eps: Float
    public let certifiedHead: Inkling2CertifiedHead?

    public init(
        embedding: MLXArray, embeddingNorm: MLXArray, unembedding: MLXArray, eps: Float,
        certifiedHead: Inkling2CertifiedHead? = nil
    ) {
        self.embedding = embedding
        self.embeddingNorm = embeddingNorm
        self.unembedding = unembedding
        self.eps = eps
        self.certifiedHead = certifiedHead
    }

    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { certifiedHead }

    public func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray {
        inkling2DSparkRMS(embedding[ids], embeddingNorm, eps: eps).asType(embedding.dtype)
    }

    public var dsparkUnembedWeight: MLXArray { unembedding }
}

/// The Markov head folded through the target's unembedding:
/// `foldWeight = unembed @ hidden_out.weight`, `foldBias = unembed @ hidden_out.bias`.
public struct Inkling2DSparkFoldedHead {
    public let unembedding: MLXArray
    public let foldWeight: MLXArray
    public let foldBias: MLXArray
    /// In-memory 4-bit affine quantization of `foldWeight` (drafter-derived only).
    public var foldWeightQuantized: (wq: MLXArray, scales: MLXArray, biases: MLXArray)? = nil
    public var foldQuantGroupSize: Int = 64
    public var foldQuantBits: Int = 4
    /// Shared target certified head for 1-pass `codes6` draft base logits.
    public var proxyHead: Inkling2CertifiedHead? = nil
    /// Rows the proxy draft path scores (nil: the whole vocabulary).
    public var shortlist: Inkling2DSparkShortlist? = nil
    /// Certified base logits (nil: every round reads the full unembedding).
    public var certified: Inkling2DSparkCertifiedUnembed? = nil
}

/// Certified draft selection over the unembedding: drafts equal to the full
/// product's (`rowProduct` base logits, the same bias and softcap, first
/// maximum) while reading the int6 proxy and only the rows in reach.
///
/// Per Markov step and row: the proxy bounds `lo <= b_j <= hi` of the bf16 base
/// logit hold for its FP32 accumulation in any order; bf16 addition is
/// monotone, so `bf16(lo + bias_j) <= s_j <= bf16(hi + bias_j)`; the softcap's
/// monotone envelopes (the GPU's tanh is not monotone everywhere) bound
/// `G(s_j)`. Every row whose upper bound reaches the best lower bound `tau`
/// gets its exact base logit (`exactProducts`, bit-equal to `rowProduct`), and
/// the first maximum among those is the draft: every other row is below `tau`
/// by proof, so it can neither win nor tie.
public struct Inkling2DSparkCertifiedUnembed {
    public let head: Inkling2CertifiedHead
    /// The drafter's softcap `bf16(tanh(f32(s) / cap) * cap)` on every bf16 `s`.
    public let softcap: Inkling2CertifiedHead.Envelope
    /// Bounds of the bf16 base product itself.
    public let identity: Inkling2CertifiedHead.Envelope
    /// Unpadded vocabulary: rows at or above it never win.
    public let vocabularySize: Int
    /// Largest `rows x steps` one proxy read serves.
    public static let rowLimit = 64

    /// Per `(r, j)`: the envelope bounds of `G(bf16(b + bias))` from the bf16
    /// bounds of `b` (bf16 addition is monotone), -inf off the vocabulary.
    /// The grid is exactly `R * N` threads (non-uniform last threadgroup), so
    /// the row count is not a template argument: one pipeline serves every
    /// batch size and the first round of a new row count compiles nothing.
    /// The bf16 sums use MLX's own `bfloat16_t` arithmetic, as the elementwise
    /// path does.
    static let reachKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_reach",
        inputNames: ["lower", "upper", "bias", "envLower", "envUpper"],
        outputNames: ["reachLow", "reachHigh"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint j = i % uint(N);
            if (j >= uint(V)) {
                reachLow[i] = -INFINITY;
                reachHigh[i] = -INFINITY;
                return;
            }
            const bfloat16_t b = bias[i];
            const bfloat16_t lo = static_cast<bfloat16_t>(lower[i]) + b;
            const bfloat16_t hi = static_cast<bfloat16_t>(upper[i]) + b;
            reachLow[i] = envLower[as_type<ushort>(lo)];
            reachHigh[i] = envUpper[as_type<ushort>(hi)];
            """)

    /// Per row (one threadgroup): over the listed rows in that row's reach
    /// (`reachHigh >= tau`, inside the vocabulary), the first maximum of
    /// `table[bf16(exact + bias)]`; MLX's argMax rule for NaN (the first NaN).
    static let selectKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_select",
        inputNames: ["exact", "bias", "table", "reachHigh", "tau", "list", "count"],
        outputNames: ["token"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count[0];
            const float floorTau = tau[r];
            float best = -INFINITY;
            uint index = 0xFFFFFFFFu;
            uint firstNaN = 0xFFFFFFFFu;
            for (uint k = tid; k < total; k += THREADS) {
                const uint j = list[k];
                const size_t at = size_t(r) * N + j;
                if (j >= uint(V) || !(reachHigh[at] >= floorTau)) {
                    continue;
                }
                const bfloat16_t s = exact[at] + bias[at];
                const float f = table[as_type<ushort>(s)];
                if (isnan(f)) {
                    firstNaN = min(firstNaN, j);
                } else if (f > best || (f == best && j < index)) {
                    best = f;
                    index = j;
                }
            }
            threadgroup float bests[THREADS];
            threadgroup uint indices[THREADS];
            threadgroup uint nans[THREADS];
            bests[tid] = best;
            indices[tid] = index;
            nans[tid] = firstNaN;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
                if (tid < half_) {
                    const float ob = bests[tid + half_];
                    const uint oi = indices[tid + half_];
                    if (ob > bests[tid] || (ob == bests[tid] && oi < indices[tid])) {
                        bests[tid] = ob;
                        indices[tid] = oi;
                    }
                    nans[tid] = min(nans[tid], nans[tid + half_]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                token[r] = int(nans[0] != 0xFFFFFFFFu ? nans[0] : indices[0]);
            }
            """)

    /// Greedy drafts [R] int32 for bounds `lower`/`upper` [R, N] of the bf16
    /// base logits of `rows` [R, K], with the step's `bias` [R, N] bf16.
    func select(rows: MLXArray, lower: MLXArray, upper: MLXArray, bias: MLXArray) -> MLXArray {
        let (r, n) = (bias.dim(0), bias.dim(1))
        let reach = Self.reachKernel(
            [lower, upper, bias, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize)],
            grid: (r * n, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, n]], outputDTypes: [.float32, .float32])
        let tau = reach[0].max(axis: -1)
        let list = head.candidates(upper: reach[1], atLeast: tau)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        return Self.selectKernel(
            [exact, bias, softcap.table, reach[1], tau, list.indices, list.count],
            template: [("N", n), ("V", vocabularySize), ("THREADS", 256)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r]], outputDTypes: [.int32])[0]
    }

    public init(head: Inkling2CertifiedHead, cap: Float, vocabularySize: Int, dtype: DType) {
        self.head = head
        self.vocabularySize = vocabularySize
        self.identity = .identity()
        self.softcap = .init { x in
            let logits = x.asType(.float32)
            let capped = cap > 0 ? tanh(logits / cap) * cap : logits
            return capped.asType(dtype)
        }
    }
}

/// One proposal's per-row Markov inputs, built once per block.
struct Inkling2DSparkMarkovPlan {
    /// [B, S, vocabulary] bf16 base logits of the S mask rows (full path).
    let baseLogits: MLXArray?
    /// [B, S, 3r] fp32: `rnn_proj` bias plus its `[hidden, f_rnn]` term.
    let context: MLXArray
    /// Certified path: the mask rows [B, S, hidden] and their proxy bounds
    /// [B, S, vocabulary] (float32 holding bf16 values) of the base product.
    var rows: MLXArray? = nil
    var lower: MLXArray? = nil
    var upper: MLXArray? = nil
    /// Shortlist path: [B, S, M] bf16 proxy base logits of the listed rows.
    var listedLogits: MLXArray? = nil
}

public final class Inkling2DSparkModel: Module {
    public let configuration: Inkling2DSparkConfiguration

    @ModuleInfo(key: "layers") var layers: [Inkling2DSparkLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "markov_head") var markovHead: Inkling2DSparkMarkovHead
    @ParameterInfo(key: "fuse_weight") var fuseWeight: MLXArray
    @ParameterInfo(key: "mask_embed") var maskEmbedding: MLXArray

    /// Derived after loading (`prepareDerivedWeights`).
    private(set) var fuseAlpha: MLXArray?
    private(set) var ropeFrequencies: MLXArray?
    private var rnnStateWeight: MLXArray?
    private var rnnContextWeight: MLXArray?
    private var rnnBias: MLXArray?

    /// Inference-only caches held outside `Module` reflection (`parameters()`,
    /// `leafModules()`, `quantize()`) so the module tree stays unchanged.
    private final class InferenceCache: @unchecked Sendable {
        struct LayerNormWeights {
            let input: MLXArray
            let postAttn: MLXArray
            let feature: MLXArray
            let q: MLXArray
            let k: MLXArray
            let kCtx: MLXArray
        }
        struct FusedLayer {
            let kvContext: QuantizedLinear?
            let qkv: QuantizedLinear?
            let kv: QuantizedLinear?
            let gateUp: QuantizedLinear?
        }
        var layerNorms: [LayerNormWeights] = []
        var finalNormWeight: MLXArray?
        var markovFeatureNormWeight: MLXArray?
        var fuseAlphaRows: [MLXArray] = []
        var fusedLayers: [FusedLayer] = []
        var maskQ0: MLXArray?
        var maskK0: MLXArray?
        var maskV0: MLXArray?
    }
    private let inferenceCache = InferenceCache()

    public init(_ configuration: Inkling2DSparkConfiguration) {
        self.configuration = configuration
        _layers.wrappedValue = (0 ..< configuration.numHiddenLayers).map { _ in
            Inkling2DSparkLayer(configuration)
        }
        _norm.wrappedValue = RMSNorm(
            dimensions: configuration.hiddenSize, eps: configuration.rmsNormEps)
        _markovHead.wrappedValue = Inkling2DSparkMarkovHead(configuration)
        _fuseWeight.wrappedValue = MLXArray.zeros([
            configuration.numHiddenLayers + 1, configuration.featureCount,
        ])
        _maskEmbedding.wrappedValue = MLXArray.zeros([configuration.hiddenSize])
    }

    var eps: Float { configuration.rmsNormEps }
    var dtype: DType { maskEmbedding.dtype }

    // MARK: In-memory quantization

    /// `DARKBLOOM_INKLING2_DSPARK_QUANT`: unset means on; "0","off","false","no" means off.
    static let dsparkQuantEnabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_QUANT"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "off", "false", "no"].contains(raw)
    }()

    /// Attention quantization bits for DSpark (`DARKBLOOM_INKLING2_DSPARK_ATTN_BITS`, default 8).
    static let dsparkAttnBits: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_ATTN_BITS"],
            let v = Int(raw), (v == 4 || v == 8)
        else { return 8 }
        return v
    }()

    /// In-memory 4-bit affine quantization of folded Markov head (`DARKBLOOM_INKLING2_DSPARK_FOLD_Q4=0` disables).
    static let dsparkFoldQuantEnabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FOLD_Q4"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "off", "false", "no"].contains(raw)
    }()

    /// Quantize the drafter's own projections in place: MLP gate/up/down → 4-bit,
    /// attention q/k/v/o and k_proj_ctx/v_proj_ctx → `dsparkAttnBits` (default 4-bit), group 64, affine.
    func applyDSparkQuantization() {
        let attnBits = Self.dsparkAttnBits
        quantize(model: self) { path, _ in
            if path.hasSuffix("gate_proj") || path.hasSuffix("up_proj")
                || path.hasSuffix("down_proj")
            {
                return (groupSize: 64, bits: 4, mode: .affine)
            }
            if path.hasSuffix("q_proj") || path.hasSuffix("k_proj")
                || path.hasSuffix("v_proj") || path.hasSuffix("o_proj")
                || path.hasSuffix("k_proj_ctx") || path.hasSuffix("v_proj_ctx")
            {
                return (groupSize: 64, bits: attnBits, mode: .affine)
            }
            return nil
        }
    }

    /// Concatenate matching in-memory `QuantizedLinear` projections along output rows.
    private static func fuseQuantizedLinears(_ linears: [Linear]) -> QuantizedLinear? {
        var qs: [QuantizedLinear] = []
        qs.reserveCapacity(linears.count)
        for linear in linears {
            guard let q = linear as? QuantizedLinear, q.bias == nil, q.globalScale == nil else {
                return nil
            }
            qs.append(q)
        }
        guard let first = qs.first,
            qs.allSatisfy({
                $0.groupSize == first.groupSize && $0.bits == first.bits && $0.mode == first.mode
                    && ($0.biases != nil) == (first.biases != nil)
            })
        else { return nil }
        let weight = concatenated(qs.map(\.weight), axis: 0)
        let scales = concatenated(qs.map(\.scales), axis: 0)
        let biases: MLXArray? =
            first.biases != nil ? concatenated(qs.compactMap(\.biases), axis: 0) : nil
        let fused = QuantizedLinear(
            weight: weight, bias: nil, scales: scales, biases: biases,
            groupSize: first.groupSize, bits: first.bits, mode: first.mode)
        if let biases {
            eval(weight, scales, biases)
        } else {
            eval(weight, scales)
        }
        return fused
    }

    /// Build cached BF16 norm weights, vectorized alpha weights, fused quantized
    /// projections, and precomputed Layer-0 static mask Q/K/V rows once at load.
    func prepareInferenceCaches() {
        let c = configuration
        let dt = dtype
        var evalList: [MLXArray] = []
        var layerNorms: [InferenceCache.LayerNormWeights] = []
        layerNorms.reserveCapacity(layers.count)
        var fusedLayers: [InferenceCache.FusedLayer] = []
        fusedLayers.reserveCapacity(layers.count)
        for layer in layers {
            let nw = InferenceCache.LayerNormWeights(
                input: layer.inputNorm.weight.asType(dt),
                postAttn: layer.postAttentionNorm.weight.asType(dt),
                feature: layer.featureNorm.weight.asType(dt),
                q: layer.attention.qNorm.weight.asType(dt),
                k: layer.attention.kNorm.weight.asType(dt),
                kCtx: layer.attention.kNormContext.weight.asType(dt))
            layerNorms.append(nw)
            evalList.append(contentsOf: [nw.input, nw.postAttn, nw.feature, nw.q, nw.k, nw.kCtx])
            let attn = layer.attention
            fusedLayers.append(
                InferenceCache.FusedLayer(
                    kvContext: Self.fuseQuantizedLinears([attn.kProjContext, attn.vProjContext]),
                    qkv: Self.fuseQuantizedLinears([attn.qProj, attn.kProj, attn.vProj]),
                    kv: Self.fuseQuantizedLinears([attn.kProj, attn.vProj]),
                    gateUp: Self.fuseQuantizedLinears([layer.mlp.gateProj, layer.mlp.upProj])))
        }
        let finalNW = norm.weight.asType(dt)
        let markovNW = markovHead.featureNorm.weight.asType(dt)
        evalList.append(contentsOf: [finalNW, markovNW])
        var alphaRows: [MLXArray] = []
        if let fuseAlpha {
            alphaRows.reserveCapacity(c.numHiddenLayers + 1)
            for row in 0 ... c.numHiddenLayers {
                let a = fuseAlpha[row].reshaped(1, c.featureCount, 1).asType(dt)
                alphaRows.append(a)
                evalList.append(a)
            }
        }
        inferenceCache.layerNorms = layerNorms
        inferenceCache.finalNormWeight = finalNW
        inferenceCache.markovFeatureNormWeight = markovNW
        inferenceCache.fuseAlphaRows = alphaRows
        inferenceCache.fusedLayers = fusedLayers

        // Precompute Layer-0 Q/K/V for the static mask embedding row once at load.
        if !layers.isEmpty {
            let layer0 = layers[0]
            let w0 = layerNorms[0]
            let hMask = inkling2DSparkFastRMS(
                maskEmbedding.reshaped(1, 1, c.hiddenSize).asType(dt), w0.input, eps: eps)
            let qDim = c.numAttentionHeads * c.headDim
            let kvDim = c.numKeyValueHeads * c.headDim
            let qRaw: MLXArray
            let kRaw: MLXArray
            let vRaw: MLXArray
            if let fusedQKV = fusedLayers[0].qkv {
                let qkv = fusedQKV(hMask)
                qRaw = qkv[0..., 0..., 0 ..< qDim]
                kRaw = qkv[0..., 0..., qDim ..< (qDim + kvDim)]
                vRaw = qkv[0..., 0..., (qDim + kvDim)...]
            } else {
                qRaw = layer0.attention.qProj(hMask)
                kRaw = layer0.attention.kProj(hMask)
                vRaw = layer0.attention.vProj(hMask)
            }
            let mq = inkling2DSparkFastRMS(
                qRaw.reshaped(1, 1, c.numAttentionHeads, c.headDim), w0.q, eps: eps
            ).transposed(0, 2, 1, 3)
            let mk = inkling2DSparkFastRMS(
                kRaw.reshaped(1, 1, c.numKeyValueHeads, c.headDim), w0.k, eps: eps
            ).transposed(0, 2, 1, 3)
            let mv = vRaw.reshaped(1, 1, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
            inferenceCache.maskQ0 = mq
            inferenceCache.maskK0 = mk
            inferenceCache.maskV0 = mv
            evalList.append(contentsOf: [mq, mk, mv])
        } else {
            inferenceCache.maskQ0 = nil
            inferenceCache.maskK0 = nil
            inferenceCache.maskV0 = nil
        }
        eval(evalList)
    }

    /// Weights derived from loaded parameters. Call after every weight update.
    public func prepareDerivedWeights() {
        let c = configuration
        let r = c.markovRank
        fuseAlpha = softmax(fuseWeight.asType(.float32), axis: -1)
        let exponents =
            MLXArray(stride(from: 0, to: c.headDim, by: 2).map { Float($0) })
            / Float(c.headDim)
        ropeFrequencies = pow(MLXArray(c.ropeTheta), exponents)
        let weight = markovHead.rnnProjection.weight.asType(.float32)
        rnnStateWeight = weight[0..., 0 ..< (2 * r)].transposed()
        rnnContextWeight = weight[0..., (2 * r)...].transposed()
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        eval(fuseAlpha!, ropeFrequencies!, rnnStateWeight!, rnnContextWeight!, rnnBias!)
        prepareInferenceCaches()
    }

    /// Folds `hidden_out` into the unembedding in fp32 chunks (the reference
    /// folds in fp64; both round once to bf16). When `dsparkFoldQuantEnabled`
    /// is active, quantizes the folded drafter head to 4-bit affine in memory.
    public func foldHead(unembedding: MLXArray, chunk: Int = 16384) -> Inkling2DSparkFoldedHead {
        let projection = markovHead.hiddenOut.weight.asType(.float32)
        let bias = markovHead.hiddenOut.bias!.asType(.float32)
        let groupSize = 64
        let bits = 4
        let quantizeFold =
            Self.dsparkQuantEnabled && Self.dsparkFoldQuantEnabled
            && projection.dim(1) >= groupSize
            && projection.dim(1) % groupSize == 0
        var weights: [MLXArray] = []
        var wqs: [MLXArray] = []
        var scalesList: [MLXArray] = []
        var biasesList: [MLXArray] = []
        var biases: [MLXArray] = []
        let rows = unembedding.dim(0)
        for start in stride(from: 0, to: rows, by: chunk) {
            let head = unembedding[start ..< min(start + chunk, rows)].asType(.float32)
            let w = matmul(head, projection).asType(unembedding.dtype)
            let b = matmul(head, bias).asType(unembedding.dtype)
            if quantizeFold {
                let (wq, sc, bi) = MLX.quantized(
                    w, groupSize: groupSize, bits: bits, mode: .affine)
                eval(wq, sc, bi!, b)
                wqs.append(wq)
                scalesList.append(sc)
                biasesList.append(bi!)
                biases.append(b)
            } else {
                eval(w, b)
                weights.append(w)
                biases.append(b)
            }
        }
        let foldBias = concatenated(biases, axis: 0)
        if quantizeFold {
            let foldWQ = concatenated(wqs, axis: 0)
            let foldScales = concatenated(scalesList, axis: 0)
            let foldBiases = concatenated(biasesList, axis: 0)
            eval(foldWQ, foldScales, foldBiases, foldBias)
            return .init(
                unembedding: unembedding,
                foldWeight: MLXArray.zeros([0, 0], dtype: unembedding.dtype),
                foldBias: foldBias,
                foldWeightQuantized: (foldWQ, foldScales, foldBiases),
                foldQuantGroupSize: groupSize,
                foldQuantBits: bits)
        }
        let foldWeight = concatenated(weights, axis: 0)
        eval(foldWeight, foldBias)
        return .init(unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias)
    }

    // MARK: Features

    /// RMSNorm of the `fuse_alpha[row]`-weighted sum of the captured target
    /// features. `features` is [N, featureCount * hidden]; returns [N, hidden].
    func mixFeatures(_ features: MLXArray, row: Int, weight: MLXArray) -> MLXArray {
        let c = configuration
        let n = features.dim(0)
        if row < inferenceCache.fuseAlphaRows.count {
            let taps = (features.dtype == dtype ? features : features.asType(dtype))
                .reshaped(n, c.featureCount, c.hiddenSize)
            let mixed = (taps * inferenceCache.fuseAlphaRows[row]).sum(axis: 1)
            return inkling2DSparkFastRMS(mixed, weight, eps: eps)
        }
        let taps = features.reshaped(n, c.featureCount, c.hiddenSize).asType(.float32)
        let alpha = fuseAlpha![row]
        var mixed = taps[0..., 0, 0...] * alpha[0]
        for tap in 1 ..< c.featureCount {
            mixed = mixed + taps[0..., tap, 0...] * alpha[tap]
        }
        return inkling2DSparkRMS(mixed, weight, eps: eps).asType(dtype)
    }

    func rope(_ x: MLXArray, offset: Int) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offset, freqs: ropeFrequencies!)
    }

    func rope(_ x: MLXArray, offsets: MLXArray) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offsets, freqs: ropeFrequencies!)
    }

    /// Context K/V of draft layer `layer` for `features` [N, featureCount *
    /// hidden] at positions `start ..< start + N`: [1, kvHeads, N, headDim].
    public func contextKV(layer index: Int, features: MLXArray, start: Int) -> (
        keys: MLXArray, values: MLXArray
    ) {
        let c = configuration
        let layer = layers[index]
        let n = features.dim(0)
        let hasCache = index < inferenceCache.layerNorms.count
        let featNormW = hasCache ? inferenceCache.layerNorms[index].feature : layer.featureNorm.weight
        let kCtxNormW =
            hasCache ? inferenceCache.layerNorms[index].kCtx : layer.attention.kNormContext.weight
        let context = mixFeatures(features, row: index, weight: featNormW)
        let kvDim = c.numKeyValueHeads * c.headDim
        let kRaw: MLXArray
        let vRaw: MLXArray
        if index < inferenceCache.fusedLayers.count,
            let fusedKV = inferenceCache.fusedLayers[index].kvContext
        {
            let kv = fusedKV(context)
            kRaw = kv[0..., 0 ..< kvDim]
            vRaw = kv[0..., kvDim...]
        } else {
            kRaw = layer.attention.kProjContext(context)
            vRaw = layer.attention.vProjContext(context)
        }
        var keys = kRaw.reshaped(1, n, c.numKeyValueHeads, c.headDim)
        let values = vRaw.reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        keys = inkling2DSparkFastRMS(keys, kCtxNormW, eps: eps).transposed(0, 2, 1, 3)
        return (rope(keys, offset: start), values)
    }

    // MARK: Block

    private func addNorm(_ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        let sum = residual + x
        return (inkling2DSparkFastRMS(sum, weight, eps: eps), sum)
    }

    @inline(__always)
    private func runMLP(layerIndex index: Int, _ h: MLXArray) -> MLXArray {
        let mlp = layers[index].mlp
        if index < inferenceCache.fusedLayers.count,
            let fusedGU = inferenceCache.fusedLayers[index].gateUp
        {
            let gu = fusedGU(h)
            let mid = configuration.intermediateSize
            return mlp.downProj(silu(gu[.ellipsis, 0 ..< mid]) * gu[.ellipsis, mid...])
        }
        return mlp(h)
    }

    /// Final draft hidden [B, N, hidden] for blocks whose anchors have the
    /// normed embeddings `anchors` [B, hidden] and sit at `positions` [B].
    /// `contexts[i]` holds layer i's context K/V [B, kvHeads, T, headDim]
    /// (already window-limited) and an optional additive or boolean mask
    /// [B, 1, block, T + block] for padded rows. `lastPositions` narrows what
    /// the last layer returns: it still builds that layer's K/V (and the
    /// context's) for every block position, because block attention is
    /// bidirectional, but runs Q, the attention output, `o_proj`, the MLP, the
    /// residual adds and the final norm only for those rows. Earlier layers
    /// always run all `block` rows. `nil` (the default) keeps every row, so
    /// `N == block`. `devicePositions` [B] int32 replaces `positions` when the
    /// anchor position is only known on the device (post-verify speculation).
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        lastPositions: Range<Int>? = nil, devicePositions: MLXArray? = nil
    ) -> MLXArray {
        let c = configuration
        let batch = anchors.dim(0)
        let block = c.blockSize
        precondition(
            lastPositions.map { $0.lowerBound >= 0 && $0.upperBound <= block } ?? true,
            "blockHidden last rows \(String(describing: lastPositions)) exceed the block")
        let anchorCol = anchors.reshaped(batch, 1, c.hiddenSize).asType(dtype)
        var x: MLXArray
        if block > 1 {
            let masks = broadcast(
                maskEmbedding.reshaped(1, 1, c.hiddenSize).asType(dtype),
                to: [batch, block - 1, c.hiddenSize])
            x = concatenated([anchorCol, masks], axis: 1)
        } else {
            x = anchorCol
        }
        var residual = x
        var h = x
        let offsets =
            devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        let qDim = c.numAttentionHeads * c.headDim
        let kvDim = c.numKeyValueHeads * c.headDim
        let finalNormW = inferenceCache.finalNormWeight ?? norm.weight
        for (index, layer) in layers.enumerated() {
            // Only the last layer may run on a row subset; its K/V must still
            // cover the whole block. `n` is the row count of this layer's output.
            let fullRows = 0 ..< block
            let rows = index == layers.count - 1 ? (lastPositions ?? fullRows) : fullRows
            let partial = rows.count != block
            let n = rows.count
            let hasCache = index < inferenceCache.layerNorms.count
            let inputNW = hasCache ? inferenceCache.layerNorms[index].input : layer.inputNorm.weight
            let postAttnNW =
                hasCache ? inferenceCache.layerNorms[index].postAttn : layer.postAttentionNorm.weight
            let qNW = hasCache ? inferenceCache.layerNorms[index].q : layer.attention.qNorm.weight
            let kNW = hasCache ? inferenceCache.layerNorms[index].k : layer.attention.kNorm.weight
            let fused =
                index < inferenceCache.fusedLayers.count ? inferenceCache.fusedLayers[index] : nil
            let attention = layer.attention

            var q: MLXArray
            var k: MLXArray
            let v: MLXArray
            if index == 0, block > 1, !partial,
                let maskQ0 = inferenceCache.maskQ0,
                let maskK0 = inferenceCache.maskK0,
                let maskV0 = inferenceCache.maskV0
            {
                // Layer 0 rows 1..<block are identical static `maskEmbedding` rows;
                // only normalize and project the single anchor row per batch element.
                let hAnchor = inkling2DSparkFastRMS(anchorCol, inputNW, eps: eps)
                let qRaw: MLXArray
                let kRaw: MLXArray
                let vRaw: MLXArray
                if let fusedQKV = fused?.qkv {
                    let qkv = fusedQKV(hAnchor)
                    qRaw = qkv[0..., 0..., 0 ..< qDim]
                    kRaw = qkv[0..., 0..., qDim ..< (qDim + kvDim)]
                    vRaw = qkv[0..., 0..., (qDim + kvDim)...]
                } else {
                    qRaw = attention.qProj(hAnchor)
                    kRaw = attention.kProj(hAnchor)
                    vRaw = attention.vProj(hAnchor)
                }
                let qA = inkling2DSparkFastRMS(
                    qRaw.reshaped(batch, 1, c.numAttentionHeads, c.headDim), qNW, eps: eps
                ).transposed(0, 2, 1, 3)
                let kA = inkling2DSparkFastRMS(
                    kRaw.reshaped(batch, 1, c.numKeyValueHeads, c.headDim), kNW, eps: eps
                ).transposed(0, 2, 1, 3)
                let vA = vRaw.reshaped(batch, 1, c.numKeyValueHeads, c.headDim).transposed(
                    0, 2, 1, 3)
                q = concatenated(
                    [qA, broadcast(maskQ0, to: [batch, c.numAttentionHeads, block - 1, c.headDim])],
                    axis: 2)
                k = concatenated(
                    [kA, broadcast(maskK0, to: [batch, c.numKeyValueHeads, block - 1, c.headDim])],
                    axis: 2)
                v = concatenated(
                    [vA, broadcast(maskV0, to: [batch, c.numKeyValueHeads, block - 1, c.headDim])],
                    axis: 2)
            } else {
                if index == 0 {
                    h = inkling2DSparkFastRMS(x, inputNW, eps: eps)
                } else {
                    (h, residual) = addNorm(x, residual, inputNW)
                }
                if !partial, let fusedQKV = fused?.qkv {
                    let qkv = fusedQKV(h)
                    q = qkv[0..., 0..., 0 ..< qDim]
                        .reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    k = qkv[0..., 0..., qDim ..< (qDim + kvDim)]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    v = qkv[0..., 0..., (qDim + kvDim)...]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        .transposed(0, 2, 1, 3)
                } else if partial, let fusedKV = fused?.kv {
                    q = attention.qProj(h[0..., rows, 0...])
                        .reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    let kv = fusedKV(h)
                    k = kv[0..., 0..., 0 ..< kvDim]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    v = kv[0..., 0..., kvDim...]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        .transposed(0, 2, 1, 3)
                } else {
                    q = attention.qProj(partial ? h[0..., rows, 0...] : h)
                        .reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    k = attention.kProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    v = attention.vProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        .transposed(0, 2, 1, 3)
                }
                q = inkling2DSparkFastRMS(q, qNW, eps: eps).transposed(0, 2, 1, 3)
                k = inkling2DSparkFastRMS(k, kNW, eps: eps).transposed(0, 2, 1, 3)
            }
            // RoPE positions are `offset + arange(T)`, so a row slice has to
            // start its angle at that row's position.
            let shift = rows.lowerBound
            if batch == 1, devicePositions == nil {
                q = rope(q, offset: positions[0] + shift)
                k = rope(k, offset: positions[0])
            } else {
                q = rope(q, offsets: offsets + MLXArray(Int32(shift)))
                k = rope(k, offsets: offsets)
            }
            let context = contexts[index]
            let keys = concatenated([context.keys, k], axis: 2)
            let values = concatenated([context.values, v], axis: 2)
            // The mask is [B, 1, block, T + block] (sliced with Q) or
            // [B, 1, 1, T + block] (padding only, broadcast over Q).
            var mask = context.mask
            if partial, let m = mask, m.ndim == 4, m.dim(2) == block {
                mask = m[0..., 0..., rows, 0...]
            }
            let output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: scale, mask: mask)
            let attended = attention.oProj(
                output.transposed(0, 2, 1, 3).reshaped(batch, n, -1))
            (h, residual) = addNorm(
                attended, partial ? residual[0..., rows, 0...] : residual, postAttnNW)
            if index == layers.count - 1, partial {
                // Last layer only: everything past the attention output stays
                // on the requested rows, so finish here.
                return addNorm(runMLP(layerIndex: index, h), residual, finalNormW).0
            }
            x = runMLP(layerIndex: index, h)
        }
        return addNorm(x, residual, finalNormW).0
    }

    // MARK: Markov head

    /// `f_rnn` from the features of the last committed position [B, featureWidth].
    func markovFeatures(_ features: MLXArray) -> MLXArray {
        mixFeatures(
            features, row: configuration.numHiddenLayers,
            weight: inferenceCache.markovFeatureNormWeight ?? markovHead.featureNorm.weight)
    }

    /// Base logits and recurrent context for the mask rows `rows` [B, S, hidden].
    func markovPlan(rows: MLXArray, markovFeatures: MLXArray, head: Inkling2DSparkFoldedHead)
        -> Inkling2DSparkMarkovPlan
    {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let flat = rows.reshaped(batch * steps, hidden)
        let f = broadcast(
            markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
        let inputs = concatenated([rows, f], axis: -1).asType(.float32)
        let context = rnnBias! + matmul(inputs, rnnContextWeight!)
        if let certified = head.certified, flat.dtype == .bfloat16,
            batch * steps <= Inkling2DSparkCertifiedUnembed.rowLimit,
            certified.head.columns == hidden, certified.head.rows == head.unembedding.dim(0)
        {
            // One int6 proxy read bounds every mask row's base logits.
            let bounds = certified.head.proxyBounds(
                flat, proxy: .int6, envelope: certified.identity)
            return .init(
                baseLogits: nil, context: context, rows: rows,
                lower: bounds.lower.reshaped(batch, steps, -1),
                upper: bounds.upper.reshaped(batch, steps, -1))
        }
        let base: MLXArray
        if let proxyHead = head.proxyHead, flat.dtype == .bfloat16,
            (1 ... 64).contains(batch * steps),
            proxyHead.columns == hidden, proxyHead.rows == head.unembedding.dim(0)
        {
            if let shortlist = head.shortlist {
                let raw: MLXArray
                if let c6 = shortlist.codes6, let s6 = shortlist.scales6 {
                    raw = proxyHead.proxyDot(flat, codes6: c6, scales6: s6)
                } else {
                    raw = proxyHead.proxyDot(flat, rows: shortlist.rows)
                }
                let listed = (raw + shortlist.foldBias).reshaped(batch, steps, -1)
                return .init(
                    baseLogits: nil, context: context,
                    listedLogits: listed)
            }
            base = proxyHead.proxyDot(flat).reshaped(batch, steps, -1)
        } else {
            base = Self.baseProduct(flat, head.unembedding).reshaped(batch, steps, -1)
        }
        return .init(baseLogits: base, context: context)
    }

    /// The base logits' product: the row-exact tile the certified path
    /// reproduces (`Inkling2CertifiedHead.exactProducts`) when the kernels
    /// cover it, else MLX's product.
    static func baseProduct(_ rows: MLXArray, _ unembedding: MLXArray) -> MLXArray {
        Inkling2Kernels.rowProduct(rows, transposedWeight: unembedding)
            ?? matmul(rows, unembedding.transposed())
    }

    /// One recurrence step for every row: returns the new state [B, r] and
    /// the latent [B, r].
    func markovStep(state: MLXArray, previous: MLXArray, context: MLXArray) -> (
        state: MLXArray, latent: MLXArray
    ) {
        let r = configuration.markovRank
        let embedded = markovHead.tokenEmbedding(previous.reshaped(-1))
        let inputs = concatenated([state, embedded], axis: -1).asType(.float32)
        let raw = context + matmul(inputs, rnnStateWeight!)
        let gate = sigmoid(raw[0..., 0 ..< r].asType(dtype))
        let candidate = tanh(raw[0..., r ..< (2 * r)].asType(dtype))
        let out = raw[0..., (2 * r)...].asType(dtype)
        let next = gate * state + (1 - gate) * candidate
        return (next, tanh(out))
    }

    @inline(__always)
    private func foldBiasProduct(_ latent: MLXArray, head: Inkling2DSparkFoldedHead) -> MLXArray {
        if let q = head.foldWeightQuantized {
            return head.foldBias
                + quantizedMM(
                    latent.asType(q.scales.dtype), q.wq, scales: q.scales, biases: q.biases,
                    transpose: true, groupSize: head.foldQuantGroupSize, bits: head.foldQuantBits,
                    mode: .affine)
        }
        return addMM(head.foldBias, latent, head.foldWeight.transposed())
    }

    /// Softcapped draft logits over the unpadded vocabulary [B, vocabulary].
    func draftLogits(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let c = configuration
        let bias = foldBiasProduct(latent, head: head)
        var logits = (base + bias).asType(.float32)
        if c.finalLogitSoftcapping > 0 {
            let cap = c.finalLogitSoftcapping
            logits = tanh(logits / cap) * cap
        }
        return logits.asType(dtype)[0..., 0 ..< c.vocabularySize]
    }

    /// Greedy draft ids [B] int32.
    /// Since `tanh(x / cap) * cap` is strictly monotonic for `cap > 0`, argMax
    /// over `base + bias` avoids 4 full-vocabulary (201k) elementwise passes per
    /// draft step while preserving exact target-verified committed tokens.
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let logits = base + foldBiasProduct(latent, head: head)
        let vocab = configuration.vocabularySize
        let sliced = logits.dim(1) == vocab ? logits : logits[0..., 0 ..< vocab]
        return argMax(sliced, axis: -1).asType(.int32)
    }

    /// Greedy draft ids [B] int32 of Markov step `step`: the full product's
    /// draft, through the certified candidates when the plan holds bounds.
    func draftTokens(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead
    ) -> MLXArray {
        if let shortlist = head.shortlist, let listed = plan.listedLogits {
            return shortlist.draftTokensWithBiasedBase(
                biasedBase: listed[0..., step, 0...], latent: latent)
        }
        guard let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        else {
            return draftTokens(base: plan.baseLogits![0..., step, 0...], latent: latent, head: head)
        }
        let bias = foldBiasProduct(latent, head: head)
        return certified.select(
            rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
            upper: upper[0..., step, 0...], bias: bias)
    }

    /// Zero recurrent state for `batch` rows.
    func initialMarkovState(batch: Int) -> MLXArray {
        MLXArray.zeros([batch, configuration.markovRank], dtype: dtype)
    }

    // MARK: Whole proposal (reference path)

    /// Proposes `depth` tokens for one row whose committed context K/V per
    /// layer is `contexts` (window-limited), anchor token `anchor` [1] at
    /// `position`, with `lastFeatures` [1, featureWidth] of position - 1.
    /// Returns ([depth] int32 drafts, [1, block, hidden] draft hidden).
    func propose(
        anchor: MLXArray, position: Int, lastFeatures: MLXArray,
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        target: any Inkling2DSparkTarget, head: Inkling2DSparkFoldedHead, depth: Int
    ) -> (drafts: MLXArray, hidden: MLXArray) {
        let anchors = target.dsparkNormedEmbedding(anchor.reshaped(1, 1)).reshaped(1, -1)
        let hidden = blockHidden(anchors: anchors, positions: [position], contexts: contexts)
        let plan = markovPlan(
            rows: hidden[0..., 1 ... depth, 0...], markovFeatures: markovFeatures(lastFeatures),
            head: head)
        var state = initialMarkovState(batch: 1)
        var previous = anchor.reshaped(1).asType(.int32)
        var drafts: [MLXArray] = []
        for step in 0 ..< depth {
            let next = markovStep(
                state: state, previous: previous, context: plan.context[0..., step, 0...])
            state = next.state
            previous = draftTokens(plan: plan, step: step, latent: next.latent, head: head)
            drafts.append(previous)
        }
        return (concatenated(drafts, axis: 0), hidden)
    }

    // MARK: Loading

    /// Checkpoint names map one to one onto this module tree.
    public func load(weights: [String: MLXArray]) throws {
        let expected = Set(parameters().flattened().map(\.0))
        let provided = Set(weights.keys)
        let missing = expected.subtracting(provided)
        let unexpected = provided.subtracting(expected)
        guard missing.isEmpty, unexpected.isEmpty else {
            throw Inkling2DSparkError.weights(
                "missing \(missing.sorted().prefix(8)), unexpected \(unexpected.sorted().prefix(8))"
            )
        }
        try update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(self)
        prepareDerivedWeights()
    }

    /// Loads `mtp.safetensors` from an Inkling 2 checkpoint directory.
    public static func load(directory: URL) throws -> Inkling2DSparkModel {
        let configuration = try Inkling2DSparkConfiguration.read(
            configURL: directory.appending(component: "config.json"))
        let model = Inkling2DSparkModel(configuration)
        let weights = try loadArrays(url: directory.appending(component: "mtp.safetensors"))
        try model.load(weights: weights)
        if Self.dsparkQuantEnabled {
            model.applyDSparkQuantization()
            // Evaluate packed quantized parameters once so no request pays.
            eval(model.parameters())
            model.prepareInferenceCaches()
        }
        return model
    }
}
