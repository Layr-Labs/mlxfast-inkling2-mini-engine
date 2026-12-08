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
        let gate = gateProj(x).asType(.float32)
        let up = upProj(x).asType(.float32)
        // Fused silu(gate) * up in fp32, rounded once.
        return downProj((silu(gate) * up).asType(x.dtype))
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
    /// Exact per-vocab L1 envelope `||foldWeight_q[j]||_1 + eps` (`[vocabSize]` fp32)
    /// for exact `B_max` candidate pruning over `latent = tanh(out) in [-1, 1]^256`.
    public var foldBMax: MLXArray? = nil
    /// Shared target certified head for 1-pass `codes6` draft base logits.
    public var proxyHead: Inkling2CertifiedHead? = nil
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
    /// Row-major contiguous `[2*r, 3*r]` float32 copy of `rnnStateWeight` for the
    /// single-kernel fused Markov chain.
    private var rnnStateWeightContig: MLXArray?
    private var rnnContextWeight: MLXArray?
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

    /// Candidate count per Markov step for fused `B_max`-pruned Markov chain
    /// (`DARKBLOOM_INKLING2_MARKOV_TOPK`, valid: 256, 512, 1024; default 1024).
    static let markovCandidateCount: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MARKOV_TOPK"],
            let v = Int(raw), v == 256 || v == 512 || v == 1024
        else { return 1024 }
        return v
    }()

    /// Zero-sync GPU confidence-adaptive verify depth (`DARKBLOOM_INKLING2_ADAPTIVE_DEPTH=1` enables).
    /// Defaults to off until calibrated on M5 Max live prompts; fused `B_max`-pruned Markov chain
    /// remains on by default with 100% identical draft acceptance.
    static let adaptiveDepthEnabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_DEPTH"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return false }
        return ["1", "on", "true", "yes"].contains(raw)
    }()

    /// Cumulative acceptance threshold for GPU adaptive verify depth
    /// (`DARKBLOOM_INKLING2_ADAPTIVE_THRESH`, default 0.35).
    static let adaptiveThreshold: Float = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_THRESH"],
            let v = Float(raw), v.isFinite, v > 0, v < 1
        else { return 0.35 }
        return v
    }()

    /// Margin sigmoid slope `a` in `p = sigmoid(a * margin + b)`
    /// (`DARKBLOOM_INKLING2_ADAPTIVE_SLOPE`, default 0.65).
    static let adaptiveSlope: Float = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_SLOPE"],
            let v = Float(raw), v.isFinite, v > 0
        else { return 0.65 }
        return v
    }()

    /// Margin sigmoid bias `b` in `p = sigmoid(a * margin + b)`
    /// (`DARKBLOOM_INKLING2_ADAPTIVE_BIAS`, default 0.20).
    static let adaptiveBias: Float = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_BIAS"],
            let v = Float(raw), v.isFinite
        else { return 0.20 }
        return v
    }()

    /// Minimum active verify rows (`1 ..< D+2`) for GPU adaptive verify depth
    /// (`DARKBLOOM_INKLING2_ADAPTIVE_MIN_ACTIVE`, default 2 = seed + 1 draft).
    static let adaptiveMinActive: Int = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ADAPTIVE_MIN_ACTIVE"],
            let v = Int(raw), v >= 1, v <= 8
        else { return 2 }
        return v
    }()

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
        rnnStateWeightContig = contiguous(rnnStateWeight!)
        rnnContextWeight = weight[0..., (2 * r)...].transposed()
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        eval(
            fuseAlpha!, ropeFrequencies!, rnnStateWeight!, rnnStateWeightContig!,
            rnnContextWeight!, rnnBias!)
        Memory.clearCache()
    }

    /// Folds `hidden_out` into the unembedding in fp32 chunks (the reference
    /// folds in fp64; both round once to bf16). When `dsparkFoldQuantEnabled`
    /// is active, quantizes the folded drafter head to 4-bit affine in memory
    /// and precomputes exact per-vocab `foldBMax[j] = ||foldWeight_q[j]||_1 + eps`.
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
        var bMaxList: [MLXArray] = []
        var biases: [MLXArray] = []
        let rows = unembedding.dim(0)
        for start in stride(from: 0, to: rows, by: chunk) {
            let head = unembedding[start ..< min(start + chunk, rows)].asType(.float32)
            let w = matmul(head, projection).asType(unembedding.dtype)
            let b = matmul(head, bias).asType(unembedding.dtype)
            if quantizeFold {
                let (wq, sc, bi) = MLX.quantized(
                    w, groupSize: groupSize, bits: bits, mode: .affine)
                let dq = MLX.dequantized(
                    wq, scales: sc, biases: bi, groupSize: groupSize, bits: bits, mode: .affine)
                let bm = sum(abs(dq.asType(.float32)), axis: -1) + Float(1e-3)
                eval(wq, sc, bi!, b, bm)
                wqs.append(wq)
                scalesList.append(sc)
                biasesList.append(bi!)
                bMaxList.append(bm)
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
            let fullBMax = concatenated(bMaxList, axis: 0)
            let vocab = min(configuration.vocabularySize, rows)
            let foldBMax = contiguous(fullBMax[0 ..< vocab])
            eval(foldWQ, foldScales, foldBiases, foldBias, foldBMax)
            Memory.clearCache()
            return .init(
                unembedding: unembedding,
                foldWeight: MLXArray.zeros([0, 0], dtype: unembedding.dtype),
                foldBias: foldBias,
                foldWeightQuantized: (foldWQ, foldScales, foldBiases),
                foldQuantGroupSize: groupSize,
                foldQuantBits: bits,
                foldBMax: foldBMax)
        }
        let foldWeight = concatenated(weights, axis: 0)
        eval(foldWeight, foldBias)
        Memory.clearCache()
        return .init(unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias)
    }

    // MARK: Features

    /// RMSNorm of the `fuse_alpha[row]`-weighted sum of the captured target
    /// features. `features` is [N, featureCount * hidden]; returns [N, hidden].
    func mixFeatures(_ features: MLXArray, row: Int, weight: MLXArray) -> MLXArray {
        let c = configuration
        let n = features.dim(0)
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
            x.asType(.float32), dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offset, freqs: ropeFrequencies!
        ).asType(dtype)
    }

    func rope(_ x: MLXArray, offsets: MLXArray) -> MLXArray {
        MLXFast.RoPE(
            x.asType(.float32), dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offsets, freqs: ropeFrequencies!
        ).asType(dtype)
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
        var keys = layer.attention.kProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim)
        let values = layer.attention.vProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
            .asType(dtype).transposed(0, 2, 1, 3)
        return (rope(keys, offset: start), values)
    }

    // MARK: Block

    private func addNorm(_ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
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
            var q = attention.qProj(partial ? h[0..., rows, 0...] : h)
                .reshaped(batch, n, c.numAttentionHeads, c.headDim)
            var k = attention.kProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
            let v = attention.vProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                .transposed(0, 2, 1, 3)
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

    // MARK: Fused B_max-pruned Markov Chain + Zero-Sync Adaptive Depth

    /// Per-step parallel candidate selector over `scores = base + foldBias` (`[R, V]` bf16):
    /// `G` threadgroups of 256 threads per row scan disjoint strided slices of `[0, V)`,
    /// extract each slice's top-`M` (`G * M <= 1024`) candidates with zero atomics, and record
    /// the exact `B_max` lower bound `max_j(score[j] - bMax[j])` per slice.
    private static let selectMarkovCandidatesKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_select_markov_cands",
        inputNames: ["scores", "bMax"],
        outputNames: ["candIDs", "candScores", "partialTauLo"],
        source: """
            const uint tg = threadgroup_position_in_grid.x;
            const uint r = tg / uint(G);
            const uint g = tg % uint(G);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;

            float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            uint ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            float localMaxLo = -INFINITY;

            const size_t rowBase = size_t(r) * uint(V);
            for (uint j = g * 256u + tid; j < uint(V); j += uint(G) * 256u) {
                const float s = float(scores[rowBase + j]);
                localMaxLo = max(localMaxLo, s - bMax[j]);
                if (s > tv[3] || (s == tv[3] && j < ti[3])) {
                    int pos = 3;
                    while (pos > 0 && (s > tv[pos - 1] || (s == tv[pos - 1] && j < ti[pos - 1]))) {
                        tv[pos] = tv[pos - 1];
                        ti[pos] = ti[pos - 1];
                        pos--;
                    }
                    tv[pos] = s;
                    ti[pos] = j;
                }
            }

            threadgroup float tg_v[8];
            threadgroup uint tg_i[8];
            threadgroup uint tg_t[8];
            threadgroup uint tg_win;

            float sgLo = simd_max(localMaxLo);
            if (lane == 0) {
                tg_v[sg] = sgLo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bestLo = tg_v[0];
                for (uint s = 1u; s < 8u; s++) {
                    bestLo = max(bestLo, tg_v[s]);
                }
                partialTauLo[size_t(r) * uint(G) + g] = bestLo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int cursor = 0;
            const size_t outBase = (size_t(r) * uint(G) + g) * uint(M);
            for (int m = 0; m < M; m++) {
                float sv = cursor < 4 ? tv[cursor] : -INFINITY;
                uint si = cursor < 4 ? ti[cursor] : 0xFFFFFFFFu;
                uint st = tid;
                for (ushort off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_down(sv, off);
                    const uint oi = simd_shuffle_down(si, off);
                    const uint ot = simd_shuffle_down(st, off);
                    if (ov > sv || (ov == sv && oi < si)) {
                        sv = ov;
                        si = oi;
                        st = ot;
                    }
                }
                if (lane == 0) {
                    tg_v[sg] = sv;
                    tg_i[sg] = si;
                    tg_t[sg] = st;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float bv = tg_v[0];
                    uint bi = tg_i[0];
                    uint bt = tg_t[0];
                    for (uint s = 1u; s < 8u; s++) {
                        if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                            bv = tg_v[s];
                            bi = tg_i[s];
                            bt = tg_t[s];
                        }
                    }
                    candIDs[outBase + uint(m)] = bi;
                    candScores[outBase + uint(m)] = bv;
                    tg_win = bt;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == tg_win) {
                    cursor++;
                }
            }
            """)

    /// Single-kernel fused Markov chain across all `D` draft steps (one 256-thread threadgroup
    /// per batch row): runs GRU state update, exact `B_max` candidate pruning, Q4 `foldWeight`
    /// scoring ONLY on surviving candidates (`<= 1024`), exact top-2 softcapped margin, and
    /// zero-sync GPU confidence-adaptive verify depth (`activeLen in [minActive, D + 1]`).
    private static let markovChainFusedKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_chain_fused",
        inputNames: [
            "context", "seeds", "w1", "rnnStateW", "candIDs", "candScores", "partialTauLo",
            "bMax", "foldWQ", "foldScales", "foldBiases", "params",
        ],
        outputNames: ["draftIDs", "activeLen", "margins"],
        source: """
            const uint b = threadgroup_position_in_grid.y;
            const uint B = uint(seeds_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;

            threadgroup float tg_state[256];
            threadgroup float tg_emb[256];
            threadgroup float tg_latent[256];
            threadgroup float tg_sgsum[8];
            threadgroup float tg_latent_gsum[4];
            threadgroup float tg_b1[256];
            threadgroup uint tg_i1[256];
            threadgroup float tg_b2[256];
            threadgroup uint tg_prev;
            threadgroup float tg_tau_lo;
            threadgroup float tg_cum_p;
            threadgroup int tg_active;
            threadgroup int tg_alive;
            threadgroup int tg_stop;

            tg_state[tid] = 0.0f;
            if (tid == 0) {
                tg_prev = uint(seeds[b]);
                tg_cum_p = 1.0f;
                const int minActive = max(1, min(D + 1, int(params[4])));
                tg_active = (B == 1u && params[5] > 0.5f) ? minActive : (D + 1);
                tg_alive = (B == 1u && params[5] > 0.5f) ? 1 : 0;
                tg_stop = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int step = 0; step < D; step++) {
                if (tg_stop != 0) {
                    break;
                }
                const uint prevTok = tg_prev;
                tg_emb[tid] = float(w1[size_t(prevTok) * 256u + tid]);

                const uint rowIdx = b * uint(D) + uint(step);
                if (tid < 32u) {
                    float tlo = (tid < uint(G)) ? partialTauLo[size_t(rowIdx) * uint(G) + tid] : -INFINITY;
                    tlo = simd_max(tlo);
                    if (tid == 0u) {
                        tg_tau_lo = tlo;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const size_t ctxBase = size_t(rowIdx) * 768u;
                float r0 = context[ctxBase + tid];
                float r1 = context[ctxBase + 256u + tid];
                float r2 = context[ctxBase + 512u + tid];

                for (uint k = 0u; k < 256u; k++) {
                    const float x = tg_state[k];
                    const device float* wr = rnnStateW + size_t(k) * 768u;
                    r0 = fma(x, wr[tid], r0);
                    r1 = fma(x, wr[256u + tid], r1);
                    r2 = fma(x, wr[512u + tid], r2);
                }
                for (uint k = 0u; k < 256u; k++) {
                    const float x = tg_emb[k];
                    const device float* wr = rnnStateW + size_t(256u + k) * 768u;
                    r0 = fma(x, wr[tid], r0);
                    r1 = fma(x, wr[256u + tid], r1);
                    r2 = fma(x, wr[512u + tid], r2);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float g_in = float(static_cast<bfloat16_t>(r0));
                const float c_in = float(static_cast<bfloat16_t>(r1));
                const float o_in = float(static_cast<bfloat16_t>(r2));
                const float gate = float(static_cast<bfloat16_t>(
                    1.0f / (1.0f + metal::precise::exp(-g_in))));
                const float cand = float(static_cast<bfloat16_t>(metal::precise::tanh(c_in)));
                const float st = float(static_cast<bfloat16_t>(
                    gate * tg_state[tid] + (1.0f - gate) * cand));
                tg_state[tid] = st;
                const float lat = float(static_cast<bfloat16_t>(metal::precise::tanh(o_in)));
                tg_latent[tid] = lat;

                const float sgSum = simd_sum(lat);
                if (lane == 0u) {
                    tg_sgsum[sg] = sgSum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u) {
                    tg_latent_gsum[tid] = tg_sgsum[tid * 2u] + tg_sgsum[tid * 2u + 1u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float b1 = -INFINITY;
                uint i1 = 0xFFFFFFFFu;
                float b2 = -INFINITY;
                const size_t candBase = size_t(rowIdx) * uint(K);
                const float tauLo = tg_tau_lo;

                for (uint idx = tid; idx < uint(K); idx += 256u) {
                    const uint j = candIDs[candBase + idx];
                    if (j >= uint(V)) {
                        continue;
                    }
                    const float s = candScores[candBase + idx];
                    if (idx > 0u && s + bMax[j] < tauLo) {
                        continue;
                    }
                    const device uint* wrow = foldWQ + size_t(j) * 32u;
                    float dot = 0.0f;
                    for (uint g = 0u; g < 4u; g++) {
                        float acc = 0.0f;
                        const threadgroup float* lx = tg_latent + g * 64u;
                        for (uint w = 0u; w < 8u; w++) {
                            const uint packed = wrow[g * 8u + w];
                            const uint base = w * 8u;
                            acc = fma(float(packed & 0xFu), lx[base + 0u], acc);
                            acc = fma(float((packed >> 4u) & 0xFu), lx[base + 1u], acc);
                            acc = fma(float((packed >> 8u) & 0xFu), lx[base + 2u], acc);
                            acc = fma(float((packed >> 12u) & 0xFu), lx[base + 3u], acc);
                            acc = fma(float((packed >> 16u) & 0xFu), lx[base + 4u], acc);
                            acc = fma(float((packed >> 20u) & 0xFu), lx[base + 5u], acc);
                            acc = fma(float((packed >> 24u) & 0xFu), lx[base + 6u], acc);
                            acc = fma(float((packed >> 28u) & 0xFu), lx[base + 7u], acc);
                        }
                        const float sc = float(foldScales[size_t(j) * 4u + g]);
                        const float bi = float(foldBiases[size_t(j) * 4u + g]);
                        dot = fma(sc, acc, fma(bi, tg_latent_gsum[g], dot));
                    }
                    const float logit = s + dot;
                    if (logit > b1 || (logit == b1 && j < i1)) {
                        b2 = max(b2, b1);
                        b1 = logit;
                        i1 = j;
                    } else {
                        b2 = max(b2, logit);
                    }
                }

                tg_b1[tid] = b1;
                tg_i1[tid] = i1;
                tg_b2[tid] = b2;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint h = 128u; h > 0u; h >>= 1u) {
                    if (tid < h) {
                        const float ob1 = tg_b1[tid + h];
                        const uint oi1 = tg_i1[tid + h];
                        const float ob2 = tg_b2[tid + h];
                        if (ob1 > tg_b1[tid] || (ob1 == tg_b1[tid] && oi1 < tg_i1[tid])) {
                            tg_b2[tid] = max(max(tg_b2[tid], tg_b1[tid]), ob2);
                            tg_b1[tid] = ob1;
                            tg_i1[tid] = oi1;
                        } else {
                            tg_b2[tid] = max(tg_b2[tid], max(ob1, ob2));
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tid == 0u) {
                    const uint picked = (tg_i1[0] != 0xFFFFFFFFu) ? tg_i1[0] : candIDs[candBase];
                    draftIDs[size_t(b) * uint(D) + uint(step)] = int(picked);
                    tg_prev = picked;

                    const float cap = params[0];
                    const float top1 = tg_b1[0];
                    const float top2 = tg_b2[0];
                    const float sc1 = cap > 0.0f ? cap * metal::precise::tanh(top1 / cap) : top1;
                    const float sc2 = (top2 > -1e30f)
                        ? (cap > 0.0f ? cap * metal::precise::tanh(top2 / cap) : top2)
                        : (sc1 - 30.0f);
                    const float margin = max(0.0f, sc1 - sc2);
                    margins[size_t(b) * uint(D) + uint(step)] = margin;

                    if (B == 1u && params[5] > 0.5f) {
                        const float p = 1.0f / (1.0f + metal::precise::exp(-(params[1] * margin + params[2])));
                        tg_cum_p *= p;
                        if (tg_alive != 0) {
                            if (tg_cum_p >= params[3]) {
                                tg_active = max(tg_active, step + 2);
                            } else {
                                tg_alive = 0;
                            }
                        }
                        if (tg_alive == 0 && (step + 1) >= (tg_active - 1)) {
                            for (int rest = step + 1; rest < D; rest++) {
                                draftIDs[size_t(b) * uint(D) + uint(rest)] = 0;
                                margins[size_t(b) * uint(D) + uint(rest)] = 0.0f;
                            }
                            tg_stop = 1;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (b == 0u && tid == 0u) {
                activeLen[0] = (B == 1u && params[5] > 0.5f) ? tg_active : (D + 1);
            }
            """)

    /// Whether the single-kernel `B_max`-pruned fused Markov chain can run for this head/block.
    func canRunFusedMarkov(head: Inkling2DSparkFoldedHead, block: MLXArray) -> Bool {
        let c = configuration
        return c.markovRank == 256
            && head.foldQuantBits == 4
            && head.foldQuantGroupSize == 64
            && head.foldWeightQuantized != nil
            && head.foldBMax != nil
            && head.certified == nil
            && head.proxyHead != nil
            && head.proxyHead!.columns == c.hiddenSize
            && head.proxyHead!.rows == head.unembedding.dim(0)
            && c.vocabularySize >= Self.markovCandidateCount
            && rnnStateWeightContig != nil
            && block.dtype == .bfloat16
            && (1 ... 64).contains(block.dim(0) * block.dim(1))
    }

    /// Runs `proxyDotWithBias` + `selectMarkovCandidates` + 1-kernel `markovChainFused`
    /// for all `depth` draft steps at once, returning `[B, depth]` int32 drafts and
    /// `[1]` int32 active verify length (when `B == 1` and adaptive depth is enabled).
    func fusedMarkovDraft(
        rows: MLXArray, markovFeatures: MLXArray, seeds: MLXArray, head: Inkling2DSparkFoldedHead
    ) -> (draftIDs: MLXArray, activeLen: MLXArray?) {
        let c = configuration
        let (batch, depth, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let totalRows = batch * depth
        let flat = rows.reshaped(totalRows, hidden)
        let f = broadcast(
            markovFeatures.reshaped(batch, 1, hidden), to: [batch, depth, hidden])
        let inputs = concatenated([rows, f], axis: -1).asType(.float32)
        let context = rnnBias! + matmul(inputs, rnnContextWeight!)

        let vocab = c.vocabularySize
        let scores = head.proxyHead!.proxyDotWithBias(
            flat, foldBias: head.foldBias, vocabSize: vocab)
        let bMax = head.foldBMax!
        let groups = 32
        let candCount = Self.markovCandidateCount
        let perGroup = candCount / groups

        let selected = Self.selectMarkovCandidatesKernel(
            [scores, bMax],
            template: [("V", vocab), ("G", groups), ("M", perGroup)],
            grid: (totalRows * groups * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[totalRows, candCount], [totalRows, candCount], [totalRows, groups]],
            outputDTypes: [.uint32, .float32, .float32])

        let q = head.foldWeightQuantized!
        let adaptiveOn: Float = (batch == 1 && Self.adaptiveDepthEnabled) ? 1.0 : 0.0
        let params = MLXArray([
            c.finalLogitSoftcapping,
            Self.adaptiveSlope,
            Self.adaptiveBias,
            Self.adaptiveThreshold,
            Float(Self.adaptiveMinActive),
            adaptiveOn,
        ])
        let chainOut = Self.markovChainFusedKernel(
            [
                context, seeds.asType(.int32), markovHead.tokenEmbedding.weight,
                rnnStateWeightContig!, selected[0], selected[1], selected[2], bMax,
                q.wq, q.scales, q.biases, params,
            ],
            template: [("D", depth), ("V", vocab), ("K", candCount), ("G", groups)],
            grid: (256, batch, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[batch, depth], [1], [batch, depth]],
            outputDTypes: [.int32, .int32, .float32])
        return (chainOut[0], (batch == 1 && Self.adaptiveDepthEnabled) ? chainOut[1] : nil)
    }

    /// Pre-compiles `selectMarkovCandidatesKernel` and `markovChainFusedKernel` for every
    /// depth `1 ... maxDepth` once at startup so no request pays Metal JIT compile mid-generation.
    func warmFusedMarkov(head: Inkling2DSparkFoldedHead, maxDepth: Int) {
        let dummyRow = MLXArray.zeros([1, 1, configuration.hiddenSize], dtype: dtype)
        guard canRunFusedMarkov(head: head, block: dummyRow) else { return }
        let dummyFeatures = MLXArray.zeros([1, configuration.hiddenSize], dtype: dtype)
        let dummySeed = MLXArray([Int32(0)])
        for d in 1 ... max(1, min(maxDepth, configuration.draftTokens)) {
            let rows = MLXArray.zeros([1, d, configuration.hiddenSize], dtype: dtype)
            let out = fusedMarkovDraft(
                rows: rows, markovFeatures: dummyFeatures, seeds: dummySeed, head: head)
            if let activeLen = out.activeLen {
                eval(out.draftIDs, activeLen)
            } else {
                eval(out.draftIDs)
            }
        }
        Memory.clearCache()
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
            Memory.clearCache()
        }
        return model
    }
}
