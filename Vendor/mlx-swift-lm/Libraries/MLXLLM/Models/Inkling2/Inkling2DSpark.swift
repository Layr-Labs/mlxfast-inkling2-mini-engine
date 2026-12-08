import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of the Inkling 2 DSpark drafter (`mtp.safetensors`): an anchor plus
// mask block runs through a small dense transformer whose attention reads K/V
// built from mixed target features, then a recurrent (`rnn_hidden`) Markov
// head proposes the block's tokens one by one. Numerics follow the vLLM and
// sglang ports: fp32 math, one bf16 rounding where their kernels round.

/// Native-dtype fused RMSNorm (MLXFast.rmsNorm accumulates in fp32 internally),
/// avoiding redundant fp32 weight/activation casts on every drafter round.
@inline(__always)
func inkling2DSparkRMS(_ x: MLXArray, _ weight: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x, weight: weight, eps: eps)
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
    var fusedKVContext: QuantizedLinear? = nil
    var fusedQKV: QuantizedLinear? = nil
    var fusedKV: QuantizedLinear? = nil

    func prepareFusedContextKV() {
        if let kq = kProjContext as? QuantizedLinear,
            let vq = vProjContext as? QuantizedLinear,
            kq.groupSize == vq.groupSize, kq.bits == vq.bits, kq.mode == vq.mode
        {
            let w = concatenated([kq.weight, vq.weight], axis: 0)
            let s = concatenated([kq.scales, vq.scales], axis: 0)
            let b: MLXArray? =
                if let kb = kq.biases, let vb = vq.biases {
                    concatenated([kb, vb], axis: 0)
                } else { nil }
            eval(w, s)
            if let b { eval(b) }
            fusedKVContext = QuantizedLinear(
                weight: w, bias: nil, scales: s, biases: b,
                groupSize: kq.groupSize, bits: kq.bits, mode: kq.mode)
        }
        if let qq = qProj as? QuantizedLinear,
            let kq = kProj as? QuantizedLinear,
            let vq = vProj as? QuantizedLinear,
            qq.groupSize == kq.groupSize, qq.bits == kq.bits, qq.mode == kq.mode,
            kq.groupSize == vq.groupSize, kq.bits == vq.bits, kq.mode == vq.mode
        {
            let w3 = concatenated([qq.weight, kq.weight, vq.weight], axis: 0)
            let s3 = concatenated([qq.scales, kq.scales, vq.scales], axis: 0)
            let b3: MLXArray? =
                if let qb = qq.biases, let kb = kq.biases, let vb = vq.biases {
                    concatenated([qb, kb, vb], axis: 0)
                } else { nil }
            let w2 = concatenated([kq.weight, vq.weight], axis: 0)
            let s2 = concatenated([kq.scales, vq.scales], axis: 0)
            let b2: MLXArray? =
                if let kb = kq.biases, let vb = vq.biases {
                    concatenated([kb, vb], axis: 0)
                } else { nil }
            eval(w3, s3, w2, s2)
            if let b3 { eval(b3) }
            if let b2 { eval(b2) }
            fusedQKV = QuantizedLinear(
                weight: w3, bias: nil, scales: s3, biases: b3,
                groupSize: qq.groupSize, bits: qq.bits, mode: qq.mode)
            fusedKV = QuantizedLinear(
                weight: w2, bias: nil, scales: s2, biases: b2,
                groupSize: kq.groupSize, bits: kq.bits, mode: kq.mode)
        }
    }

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
    var fusedGateUp: QuantizedLinear? = nil
    private var intermediateSize: Int = 0

    func prepareFusedGateUp() {
        guard let gq = gateProj as? QuantizedLinear,
            let uq = upProj as? QuantizedLinear,
            gq.groupSize == uq.groupSize, gq.bits == uq.bits, gq.mode == uq.mode
        else { return }
        intermediateSize = gq.weight.dim(0)
        let w = concatenated([gq.weight, uq.weight], axis: 0)
        let s = concatenated([gq.scales, uq.scales], axis: 0)
        let b: MLXArray? =
            if let gb = gq.biases, let ub = uq.biases {
                concatenated([gb, ub], axis: 0)
            } else { nil }
        eval(w, s)
        if let b { eval(b) }
        fusedGateUp = QuantizedLinear(
            weight: w, bias: nil, scales: s, biases: b,
            groupSize: gq.groupSize, bits: gq.bits, mode: gq.mode)
    }

    init(_ c: Inkling2DSparkConfiguration) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
<<<<<<< Updated upstream
        let g = gateProj(x)
        let u = upProj(x)
        if let fused = Inkling2DSparkKernels.swiglu(g, u) {
            return downProj(fused)
=======
        let gate: MLXArray
        let up: MLXArray
        if let fusedGateUp {
            let gu = fusedGateUp(x)
            gate = gu[.ellipsis, 0 ..< intermediateSize].asType(.float32)
            up = gu[.ellipsis, intermediateSize...].asType(.float32)
        } else {
            gate = gateProj(x).asType(.float32)
            up = upProj(x).asType(.float32)
>>>>>>> Stashed changes
        }
        // Fused silu(gate) * up in fp32, rounded once.
        return downProj((silu(g.asType(.float32)) * u.asType(.float32)).asType(x.dtype))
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
    private var rnnStateWeightNative: MLXArray?
    private var rnnContextWeight: MLXArray?
    private var rnnContextWeightNative: MLXArray?
    private var rnnBias: MLXArray?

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

    /// Weights derived from loaded parameters. Call after every weight update.
    public func prepareDerivedWeights() {
        let c = configuration
        let r = c.markovRank
        fuseAlpha = softmax(fuseWeight.asType(.float32), axis: -1)
        let exponents =
            MLXArray(stride(from: 0, to: c.headDim, by: 2).map { Float($0) })
            / Float(c.headDim)
        ropeFrequencies = pow(MLXArray(c.ropeTheta), exponents)
        let rawWeight = markovHead.rnnProjection.weight
        let weight = rawWeight.asType(.float32)
        rnnStateWeight = weight[0..., 0 ..< (2 * r)].transposed()
        rnnContextWeight = weight[0..., (2 * r)...].transposed()
        if rawWeight.dtype == .bfloat16 || rawWeight.dtype == .float16 {
            rnnStateWeightNative = rawWeight[0..., 0 ..< (2 * r)]
            rnnContextWeightNative = Self.dsparkQuantEnabled
                ? rawWeight[0..., (2 * r)...].transposed()
                : nil
        } else {
            rnnStateWeightNative = weight[0..., 0 ..< (2 * r)]
            rnnContextWeightNative = nil
        }
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        eval(
            [fuseAlpha!, ropeFrequencies!, rnnStateWeight!, rnnStateWeightNative!,
             rnnContextWeight!, rnnBias!] + [rnnContextWeightNative].compactMap { $0 })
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
        if let fused = Inkling2DSparkKernels.mixFeaturesRMS(
            features, fuseAlpha: fuseAlpha!, row: row, weight: weight,
            featureCount: c.featureCount, hiddenSize: c.hiddenSize, eps: eps, dtype: dtype)
        {
            return fused
        }
        let n = features.dim(0)
        let taps = features.reshaped(n, c.featureCount, c.hiddenSize).asType(.float32)
        let alpha = fuseAlpha![row].reshaped(1, c.featureCount, 1)
        let mixed = (taps * alpha).sum(axis: 1)
        return inkling2DSparkRMS(mixed, weight, eps: eps).asType(dtype)
    }

    func rope(_ x: MLXArray, offset: Int) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offset, freqs: ropeFrequencies!
        )
    }

    func rope(_ x: MLXArray, offsets: MLXArray) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offsets, freqs: ropeFrequencies!
        )
    }

    /// Context K/V of draft layer `layer` for `features` [N, featureCount *
    /// hidden] at positions `start ..< start + N`: [1, kvHeads, N, headDim].
    public func contextKV(layer index: Int, features: MLXArray, start: Int) -> (
        keys: MLXArray, values: MLXArray
    ) {
        let c = configuration
        let layer = layers[index]
        let n = features.dim(0)
        let context = mixFeatures(features, row: index, weight: layer.featureNorm.weight)
<<<<<<< Updated upstream
        let kRaw = layer.attention.kProjContext(context)
        let values = layer.attention.vProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        if let kFused = Inkling2DSparkKernels.kNormRopeTranspose(
            kIn: kRaw, kW: layer.attention.kNormContext.weight, ropeFreqs: ropeFrequencies!,
            start: start, n: n, kvh: c.numKeyValueHeads, headDim: c.headDim, eps: eps,
            dtype: dtype)
        {
            return (kFused, values)
        }
        var keys = kRaw.reshaped(1, n, c.numKeyValueHeads, c.headDim)
=======
        var keys: MLXArray
        let values: MLXArray
        if let fusedKV = layer.attention.fusedKVContext {
            let kvDim = c.numKeyValueHeads * c.headDim
            let kv = fusedKV(context)
            keys = kv[.ellipsis, 0 ..< kvDim].reshaped(1, n, c.numKeyValueHeads, c.headDim)
            values = kv[.ellipsis, kvDim...].reshaped(1, n, c.numKeyValueHeads, c.headDim)
                .transposed(0, 2, 1, 3)
        } else {
            keys = layer.attention.kProjContext(context)
                .reshaped(1, n, c.numKeyValueHeads, c.headDim)
            values = layer.attention.vProjContext(context)
                .reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        }
>>>>>>> Stashed changes
        keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
            .asType(dtype).transposed(0, 2, 1, 3)
        return (rope(keys, offset: start), values)
    }

    // MARK: Block

    private func addNorm(
        _ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray, writeSum: Bool = true
    ) -> (MLXArray, MLXArray) {
        if let fused = Inkling2DSparkKernels.addNorm(
            x, residual, weight: weight, eps: eps, dtype: dtype, writeSum: writeSum)
        {
            return fused
        }
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
    }

    /// Zero-copy `B = 1` paged block forward using `Inkling2DSparkKernels`:
    /// reads committed context K/V directly from `PagedLayerCache` pages (with
    /// optional device-side speculated K/V + `accepted` mask), eliminating all
    /// `row.snapshot()` gathers, KV concatenations, and Q/K/V/O transposes.
    func blockHiddenPaged(
        anchor: MLXArray, position: Int, devicePosition: MLXArray?,
        pages: [CBv2ModelAttentionPages],
        specs: [(keys: MLXArray, values: MLXArray, accepted: MLXArray)]?,
        workspace: Inkling2DSparkKernels.AttentionWorkspace,
        lastPositions: Range<Int>? = nil
    ) -> MLXArray? {
        guard Inkling2DSparkKernels.active, anchor.dim(0) == 1,
            pages.count == layers.count
        else { return nil }
        let c = configuration
        let block = c.blockSize
        guard let initBlock = Inkling2DSparkKernels.initBlockNorm(
            anchors: anchor, maskEmbedding: maskEmbedding, weight: layers[0].inputNorm.weight,
            block: block, eps: eps, dtype: dtype)
        else { return nil }
        var h = initBlock.h
        var residual = initBlock.residual
        var x = residual
        let scale = 1 / Float(c.headDim).squareRoot()
        for (index, layer) in layers.enumerated() {
            let fullRows = 0 ..< block
            let rows = index == layers.count - 1 ? (lastPositions ?? fullRows) : fullRows
            let partial = rows.count != block
            let n = rows.count
            if index > 0 {
                (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
            }
            let attention = layer.attention
            let qIn = attention.qProj(partial ? h[0..., rows, 0...] : h)
            let kIn = attention.kProj(h)
            let vIn = attention.vProj(h).reshaped(block, c.numKeyValueHeads, c.headDim)
            guard
                let qk = Inkling2DSparkKernels.qkNormRope(
                    qIn: qIn, kIn: kIn, qW: attention.qNorm.weight, kW: attention.kNorm.weight,
                    ropeFreqs: ropeFrequencies!, qShift: rows.lowerBound,
                    hostBasePos: position, devicePos: devicePosition,
                    nq: n, block: block, qh: c.numAttentionHeads, kvh: c.numKeyValueHeads,
                    headDim: c.headDim, eps: eps, dtype: dtype),
                let output = Inkling2DSparkKernels.pagedAttention(
                    q: qk.q, blockK: qk.k, blockV: vIn,
                    pages: pages[index], spec: specs?[index],
                    workspace: workspace, scale: scale)
            else { return nil }
            let attended = attention.oProj(output)
            (h, residual) = addNorm(
                attended, partial ? residual[0..., rows, 0...] : residual,
                layer.postAttentionNorm.weight)
            if index == layers.count - 1, partial {
                return addNorm(layer.mlp(h), residual, norm.weight, writeSum: false).0
            }
            x = layer.mlp(h)
        }
        return addNorm(x, residual, norm.weight, writeSum: false).0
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
        let masks = broadcast(
            maskEmbedding.reshaped(1, 1, c.hiddenSize),
            to: [batch, block - 1, c.hiddenSize])
        var x = concatenated(
            [anchors.reshaped(batch, 1, c.hiddenSize).asType(dtype), masks], axis: 1)
        var residual = x
        var h = inkling2DSparkRMS(x, layers[0].inputNorm.weight, eps: eps).asType(dtype)
        let offsets =
            devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        for (index, layer) in layers.enumerated() {
            // Only the last layer may run on a row subset; its K/V must still
            // cover the whole block. `n` is the row count of this layer's output.
            let fullRows = 0 ..< block
            let rows = index == layers.count - 1 ? (lastPositions ?? fullRows) : fullRows
            let partial = rows.count != block
            let n = rows.count
            if index > 0 {
                (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
            }
            let attention = layer.attention
            // Q follows the row subset; K/V stay [B, kvHeads, block, headDim].
            let qDim = c.numAttentionHeads * c.headDim
            let kvDim = c.numKeyValueHeads * c.headDim
            var q: MLXArray
            var k: MLXArray
            let v: MLXArray
            if !partial, let fusedQKV = attention.fusedQKV {
                let qkv = fusedQKV(h)
                q = qkv[.ellipsis, 0 ..< qDim].reshaped(batch, n, c.numAttentionHeads, c.headDim)
                k = qkv[.ellipsis, qDim ..< (qDim + kvDim)]
                    .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                v = qkv[.ellipsis, (qDim + kvDim)...]
                    .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    .transposed(0, 2, 1, 3)
            } else if partial, let fusedKV = attention.fusedKV {
                q = attention.qProj(h[0..., rows, 0...])
                    .reshaped(batch, n, c.numAttentionHeads, c.headDim)
                let kv = fusedKV(h)
                k = kv[.ellipsis, 0 ..< kvDim]
                    .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                v = kv[.ellipsis, kvDim...]
                    .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    .transposed(0, 2, 1, 3)
            } else {
                q = attention.qProj(partial ? h[0..., rows, 0...] : h)
                    .reshaped(batch, n, c.numAttentionHeads, c.headDim)
                k = attention.kProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                v = attention.vProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    .transposed(0, 2, 1, 3)
            }
            q = inkling2DSparkRMS(q, attention.qNorm.weight, eps: eps).asType(dtype)
                .transposed(0, 2, 1, 3)
            k = inkling2DSparkRMS(k, attention.kNorm.weight, eps: eps).asType(dtype)
                .transposed(0, 2, 1, 3)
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
                attended, partial ? residual[0..., rows, 0...] : residual,
                layer.postAttentionNorm.weight)
            if index == layers.count - 1, partial {
                // Last layer only: everything past the attention output stays
                // on the requested rows, so finish here.
                return addNorm(layer.mlp(h), residual, norm.weight).0
            }
            x = layer.mlp(h)
        }
        return addNorm(x, residual, norm.weight).0
    }

    // MARK: Markov head

    /// `f_rnn` from the features of the last committed position [B, featureWidth].
    func markovFeatures(_ features: MLXArray) -> MLXArray {
        mixFeatures(
            features, row: configuration.numHiddenLayers,
            weight: markovHead.featureNorm.weight)
    }

    /// Base logits and recurrent context for the mask rows `rows` [B, S, hidden].
    func markovPlan(rows: MLXArray, markovFeatures: MLXArray, head: Inkling2DSparkFoldedHead)
        -> Inkling2DSparkMarkovPlan
    {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let flat = rows.reshaped(batch * steps, hidden)
        let f = broadcast(
            markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
        let context: MLXArray
        if let nativeW = rnnContextWeightNative, rows.dtype == nativeW.dtype,
            f.dtype == nativeW.dtype
        {
            let inputs = concatenated([rows, f], axis: -1)
            context = rnnBias! + matmul(inputs, nativeW).asType(.float32)
        } else {
            let inputs = concatenated([rows, f], axis: -1).asType(.float32)
            context = rnnBias! + matmul(inputs, rnnContextWeight!)
        }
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
                let listed = proxyHead.proxyDot(flat, rows: shortlist.rows)
                return .init(
                    baseLogits: nil, context: context,
                    listedLogits: listed.reshaped(batch, steps, -1))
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
        if let rnnW = rnnStateWeightNative,
            let fused = Inkling2DSparkKernels.markovStep(
                state: state, previous: previous, context: context,
                w1: markovHead.tokenEmbedding.weight, rnnW: rnnW, rank: r, dtype: dtype)
        {
            return fused
        }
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

    /// Fused 1-pass Q4 affine folded head + base + foldBias + argmax over `0 ..< V` (rank = 256,
    /// groupSize = 64, 4-bit affine, B = 1). Zero `[1, N]` intermediate logit buffer; every lane
    /// reads one uint32 (8 nibbles) coalesced across 32 lanes with no K-loop.
    private static let foldQ4ArgmaxKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_q4_argmax",
        inputNames: ["base", "foldBias", "wq", "scales", "biases", "latent"],
        outputNames: ["tgVal", "tgIdx"],
        source: """
            constexpr int TM = 4;
            constexpr int BM = 8;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tg = threadgroup_position_in_grid.x;
            const uint rowBase = (tg * uint(BM) + sg) * uint(TM);
            const int k0 = int(lane) * 8;
            const uint4 lu = *((const device uint4*)(latent + k0));
            const float x0 = as_type<float>(lu.x << 16);
            const float x1 = as_type<float>(lu.x & 0xFFFF0000u);
            const float x2 = as_type<float>(lu.y << 16);
            const float x3 = as_type<float>(lu.y & 0xFFFF0000u);
            const float x4 = as_type<float>(lu.z << 16);
            const float x5 = as_type<float>(lu.z & 0xFFFF0000u);
            const float x6 = as_type<float>(lu.w << 16);
            const float x7 = as_type<float>(lu.w & 0xFFFF0000u);
            const float xSum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            const int g = int(lane) / 8;

            float bestVal = -INFINITY;
            uint bestIdx = 0u;
            if (rowBase < uint(V)) {
                for (int tm = 0; tm < TM; tm++) {
                    const uint row = rowBase + uint(tm);
                    const uint r = min(row, uint(V - 1));
                    const uint word = wq[size_t(r) * 32u + lane];
                    const float sc = float(scales[size_t(r) * 4u + uint(g)]);
                    const float bi = float(biases[size_t(r) * 4u + uint(g)]);
                    float d = float(word & 0xFu) * x0;
                    d = fma(float((word >> 4) & 0xFu), x1, d);
                    d = fma(float((word >> 8) & 0xFu), x2, d);
                    d = fma(float((word >> 12) & 0xFu), x3, d);
                    d = fma(float((word >> 16) & 0xFu), x4, d);
                    d = fma(float((word >> 20) & 0xFu), x5, d);
                    d = fma(float((word >> 24) & 0xFu), x6, d);
                    d = fma(float(word >> 28), x7, d);
                    const float tot = simd_sum(fma(d, sc, bi * xSum));
                    if (lane == 0 && row < uint(V)) {
                        const float b = float(static_cast<bfloat16_t>(
                            float(foldBias[row]) + float(static_cast<bfloat16_t>(tot))));
                        const float val = float(static_cast<bfloat16_t>(float(base[row]) + b));
                        if (val > bestVal || (val == bestVal && row < bestIdx)) {
                            bestVal = val;
                            bestIdx = row;
                        }
                    }
                }
            }
            threadgroup float sVal[BM];
            threadgroup uint sIdx[BM];
            if (lane == 0) {
                sVal[sg] = bestVal;
                sIdx[sg] = bestIdx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane == 0) {
                float bv = sVal[0];
                uint bi = sIdx[0];
                for (int s = 1; s < BM; s++) {
                    const float ov = sVal[s];
                    const uint oi = sIdx[s];
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                tgVal[tg] = bv;
                tgIdx[tg] = bi;
            }
            """)

    /// Final 1-TG reduction over per-TG `(tgVal, tgIdx)` maxima -> `[1]` int32.
    private static let foldArgmaxFinalKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_final",
        inputNames: ["tgVal", "tgIdx"],
        outputNames: ["out"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            for (uint i = tid; i < uint(G); i += 256u) {
                const float ov = tgVal[i];
                const uint oi = tgIdx[i];
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            threadgroup float sv[256];
            threadgroup uint si[256];
            sv[tid] = bv;
            si[tid] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 128u; h > 0u; h >>= 1) {
                if (tid < h) {
                    const float ov = sv[tid + h];
                    const uint oi = si[tid + h];
                    if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                        sv[tid] = ov;
                        si[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                out[0] = int(si[0]);
            }
            """)

    /// Final 1-TG reduction over per-TG `(tgVal, tgIdx)` maxima mapped directly through `tokens` -> `[1]` int32.
    private static let foldArgmaxListedFinalKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_listed_final",
        inputNames: ["tgVal", "tgIdx", "tokens"],
        outputNames: ["out"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            for (uint i = tid; i < uint(G); i += 256u) {
                const float ov = tgVal[i];
                const uint oi = tgIdx[i];
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            threadgroup float sv[256];
            threadgroup uint si[256];
            sv[tid] = bv;
            si[tid] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 128u; h > 0u; h >>= 1) {
                if (tid < h) {
                    const float ov = sv[tid + h];
                    const uint oi = si[tid + h];
                    if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                        sv[tid] = ov;
                        si[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                out[0] = tokens[si[0]];
            }
            """)

    /// Fused 1-pass Q4 affine folded-head + base + foldBias + argmax + shortlist token lookup (`B = 1`).
    static func foldQ4ArgmaxListed(
        base: MLXArray, foldBias: MLXArray, wq: MLXArray, scales: MLXArray, biases: MLXArray,
        latent: MLXArray, tokens: MLXArray, bits: Int, groupSize: Int
    ) -> MLXArray? {
        let count = tokens.dim(0)
        guard base.dim(0) == 1, base.dim(1) == count, latent.dim(0) == 1, latent.dim(1) == 256,
            base.dtype == .bfloat16, foldBias.dtype == .bfloat16,
            bits == 4, groupSize == 64,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16, count > 0
        else { return nil }
        let groups = (count + 31) / 32
        let l1 = Self.cachedFoldLaunch(FoldArgmaxKey(kind: 1, v: count, g: groups)) {
            Self.foldQ4ArgmaxKernel.prepare(
                template: [("V", count)],
                grid: (groups * 32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[groups], [groups]], outputDTypes: [.float32, .uint32])
        }
        let l2 = Self.cachedFoldLaunch(FoldArgmaxKey(kind: 3, v: count, g: groups)) {
            Self.foldArgmaxListedFinalKernel.prepare(
                template: [("G", groups)],
                grid: (256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.int32])
        }
        let partials = l1([
            base, foldBias, wq, scales, biases, latent.asType(.bfloat16),
        ])
        return l2(partials + [tokens])[0]
    }

    private struct FoldArgmaxKey: Hashable {
        var kind: Int
        var v: Int
        var g: Int
    }
    private static let foldArgmaxLock = NSLock()
    nonisolated(unsafe) private static var foldArgmaxCache:
        [FoldArgmaxKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedFoldLaunch(
        _ key: FoldArgmaxKey, _ make: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        foldArgmaxLock.withLock {
            if let existing = foldArgmaxCache[key] { return existing }
            let built = make()
            foldArgmaxCache[key] = built
            return built
        }
    }

    /// Greedy draft ids [B] int32.
    /// Since `tanh(x / cap) * cap` is strictly monotonic for `cap > 0`, argMax
    /// over `base + bias` avoids 4 full-vocabulary (201k) elementwise passes per
    /// draft step while preserving exact target-verified committed tokens.
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let vocab = configuration.vocabularySize
        if base.dim(0) == 1, latent.dim(0) == 1, latent.dim(1) == 256,
            base.dtype == .bfloat16, head.foldBias.dtype == .bfloat16,
            let q = head.foldWeightQuantized,
            head.foldQuantBits == 4, head.foldQuantGroupSize == 64,
            q.scales.dtype == .bfloat16, q.biases.dtype == .bfloat16
        {
            let groups = (vocab + 31) / 32
            let l1 = Self.cachedFoldLaunch(FoldArgmaxKey(kind: 1, v: vocab, g: groups)) {
                Self.foldQ4ArgmaxKernel.prepare(
                    template: [("V", vocab)],
                    grid: (groups * 32, 8, 1), threadGroup: (32, 8, 1),
                    outputShapes: [[groups], [groups]], outputDTypes: [.float32, .uint32])
            }
            let l2 = Self.cachedFoldLaunch(FoldArgmaxKey(kind: 2, v: vocab, g: groups)) {
                Self.foldArgmaxFinalKernel.prepare(
                    template: [("G", groups)],
                    grid: (256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[1]], outputDTypes: [.int32])
            }
            let partials = l1([
                base, head.foldBias, q.wq, q.scales, q.biases, latent.asType(.bfloat16),
            ])
            return l2(partials)[0]
        }
        let logits = base + foldBiasProduct(latent, head: head)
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
            return shortlist.draftTokens(base: listed[0..., step, 0...], latent: latent)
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
            for layer in model.layers {
                layer.attention.prepareFusedContextKV()
                layer.mlp.prepareFusedGateUp()
            }
            // Evaluate packed quantized parameters once so no request pays.
            eval(model.parameters())
        }
        return model
    }
}
