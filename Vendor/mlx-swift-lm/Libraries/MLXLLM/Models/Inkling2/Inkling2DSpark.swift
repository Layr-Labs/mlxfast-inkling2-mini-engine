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

    /// Fused on-load (quantized or BF16) Q+K+V projection (`[qDim + 2*kvDim, hidden]`),
    /// non-`@ModuleInfo` so building it never touches `ModuleInfo` setters.
    var fusedQKV: Linear? = nil
    /// Fused on-load (quantized or BF16) K_ctx+V_ctx projection (`[2*kvDim, hidden]`).
    var fusedKVCtx: Linear? = nil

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

    func quantizeProjections(bits: Int, groupSize: Int, activationDType: DType) {
        if Inkling2DSparkModel.fusedBlockEnabled, fusedQKV == nil,
            !(qProj is QuantizedLinear), !(kProj is QuantizedLinear), !(vProj is QuantizedLinear),
            qProj.bias == nil, kProj.bias == nil, vProj.bias == nil
        {
            let stackedQKV = concatenated([qProj.weight, kProj.weight, vProj.weight], axis: 0)
            if bits > 0 {
                if let qkv = Inkling2DSparkModel.quantizeWeight(
                    stackedQKV, bits: bits, groupSize: groupSize, activationDType: activationDType)
                {
                    fusedQKV = qkv
                }
            } else {
                eval(stackedQKV)
                fusedQKV = Linear(weight: stackedQKV, bias: nil)
            }
        }
        if Inkling2DSparkModel.fusedBlockEnabled, fusedKVCtx == nil,
            !(kProjContext is QuantizedLinear), !(vProjContext is QuantizedLinear),
            kProjContext.bias == nil, vProjContext.bias == nil
        {
            let stackedKV = concatenated([kProjContext.weight, vProjContext.weight], axis: 0)
            if bits > 0 {
                if let kv = Inkling2DSparkModel.quantizeWeight(
                    stackedKV, bits: bits, groupSize: groupSize, activationDType: activationDType)
                {
                    fusedKVCtx = kv
                }
            } else {
                eval(stackedKV)
                fusedKVCtx = Linear(weight: stackedKV, bias: nil)
            }
        }
        var updates: [(String, Module)] = []
        if let q = Inkling2DSparkModel.quantizeLinear(qProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("q_proj", q))
        }
        if let k = Inkling2DSparkModel.quantizeLinear(kProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("k_proj", k))
        }
        if let v = Inkling2DSparkModel.quantizeLinear(vProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("v_proj", v))
        }
        if let o = Inkling2DSparkModel.quantizeLinear(oProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("o_proj", o))
        }
        if let kc = Inkling2DSparkModel.quantizeLinear(kProjContext, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("k_proj_ctx", kc))
        }
        if let vc = Inkling2DSparkModel.quantizeLinear(vProjContext, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("v_proj_ctx", vc))
        }
        if !updates.isEmpty {
            update(modules: ModuleChildren.unflattened(updates))
        }
    }
}

final class Inkling2DSparkMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    /// Fused on-load (quantized or BF16) gate+up projection (`[2*intermediate, hidden]`).
    var fusedGateUp: Linear? = nil

    init(_ c: Inkling2DSparkConfiguration) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if Inkling2DSparkModel.fusedBlockEnabled, let gu = fusedGateUp {
            let combined = gu(x)
            let inter = combined.dim(-1) / 2
            let flat = combined.reshaped(-1, 2 * inter)
            let n = flat.dim(0)
            let act = Inkling2DSparkModel.fusedSwiGLUKernel(
                [flat],
                template: [("T", x.dtype), ("I", inter)],
                grid: ((n * inter + 255) / 256 * 256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[n, inter]],
                outputDTypes: [x.dtype])[0]
            var outShape = x.shape
            outShape[outShape.count - 1] = inter
            return downProj(act.reshaped(outShape))
        }
        let gate = gateProj(x).asType(.float32)
        let up = upProj(x).asType(.float32)
        // silu(gate) * up in fp32, rounded once.
        return downProj((gate / (1 + exp(-gate)) * up).asType(x.dtype))
    }

    func quantizeProjections(bits: Int, groupSize: Int, activationDType: DType) {
        if Inkling2DSparkModel.fusedBlockEnabled, fusedGateUp == nil,
            !(gateProj is QuantizedLinear), !(upProj is QuantizedLinear),
            gateProj.bias == nil, upProj.bias == nil
        {
            let stacked = concatenated([gateProj.weight, upProj.weight], axis: 0)
            if bits > 0 {
                if let gu = Inkling2DSparkModel.quantizeWeight(
                    stacked, bits: bits, groupSize: groupSize, activationDType: activationDType)
                {
                    fusedGateUp = gu
                }
            } else {
                eval(stacked)
                fusedGateUp = Linear(weight: stacked, bias: nil)
            }
        }
        var updates: [(String, Module)] = []
        if let g = Inkling2DSparkModel.quantizeLinear(gateProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("gate_proj", g))
        }
        if let u = Inkling2DSparkModel.quantizeLinear(upProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("up_proj", u))
        }
        if let d = Inkling2DSparkModel.quantizeLinear(downProj, bits: bits, groupSize: groupSize, activationDType: activationDType) {
            updates.append(("down_proj", d))
        }
        if !updates.isEmpty {
            update(modules: ModuleChildren.unflattened(updates))
        }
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
    /// Prefix-screened unembedding `[draftVocab, hidden]` (nil = use `unembedding`).
    public var draftUnembedding: MLXArray? = nil
    /// Row-wise symmetric int8 quantized `foldWeight[0 ..< draftVocab]` and per-row fp32 scales.
    public var foldWeightQ8: MLXArray? = nil
    public var foldScaleQ8: MLXArray? = nil
    public var foldBiasDraft: MLXArray? = nil
    public var draftVocabSize: Int? = nil
    /// Certified base logits (nil: every round reads the full unembedding).
    public var certified: Inkling2DSparkCertifiedUnembed? = nil
    /// Read-only handle to the target's already-resident certified int6 proxy
    /// for fast 6-bit prefix base logits during drafting (never alters target verification).
    public var baseProxyHead: Inkling2CertifiedHead? = nil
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
    private(set) var ropeInvFreqs: MLXArray?
    private var epsArray: MLXArray?
    private var rnnStateWeight: MLXArray?
    private var rnnStateWeightRowMajor: MLXArray?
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

    /// Weights derived from loaded parameters. Call after every weight update.
    public func prepareDerivedWeights() {
        let c = configuration
        let r = c.markovRank
        fuseAlpha = softmax(fuseWeight.asType(.float32), axis: -1)
        let exponents =
            MLXArray(stride(from: 0, to: c.headDim, by: 2).map { Float($0) })
            / Float(c.headDim)
        ropeFrequencies = pow(MLXArray(c.ropeTheta), exponents)
        ropeInvFreqs = contiguous((1.0 / ropeFrequencies!).asType(.float32))
        epsArray = MLXArray([c.rmsNormEps], [1])
        let weight = markovHead.rnnProjection.weight.asType(.float32)
        let stateRowMajor = contiguous(weight[0..., 0 ..< (2 * r)])
        rnnStateWeightRowMajor = stateRowMajor
        rnnStateWeight = stateRowMajor.transposed()
        rnnContextWeight = weight[0..., (2 * r)...].transposed()
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        eval(
            fuseAlpha!, ropeFrequencies!, ropeInvFreqs!, epsArray!, stateRowMajor,
            rnnStateWeight!, rnnContextWeight!, rnnBias!)
    }

    /// Prefix draft vocabulary size (tiktoken BPE frequency prefix).
    /// `DARKBLOOM_INKLING2_DSPARK_DRAFT_VOCAB`: 0 disables (full vocabulary, default).
    /// Exact by construction: drafts are always valid IDs and target verification scores full vocab.
    static let draftVocabLimit: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_DRAFT_VOCAB"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces))
        else { return 0 }
        return max(0, v)
    }()

    /// Affine quantization bit-width for the 3-layer DSpark drafter MLP (381 MB BF16 -> ~191 MB at
    /// 8-bit gs=64, preserving >97% draft parity; drafts only propose, target verifies bit-identically).
    /// `DARKBLOOM_INKLING2_DSPARK_MLP_BITS`: default 8; 4 = aggressive; 0 = off (BF16).
    static let drafterMLPBits: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_MLP_BITS"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces))
        else { return 8 }
        return [0, 4, 8].contains(v) ? v : 8
    }()

    /// Affine quantization bit-width for the 3-layer DSpark drafter attention projections.
    /// Real 606 MB mtp.safetensors sweep proved `MLP=8, ATTN=0 (BF16)` achieves 100.0% step-0
    /// parity and 97.5% top-1 parity with 1.62x speedup while keeping fused BF16 QKV/KVctx.
    /// `DARKBLOOM_INKLING2_DSPARK_ATTN_BITS`: default 0 (BF16); 8 or 4 optional.
    static let drafterAttentionBits: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_ATTN_BITS"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces))
        else { return 0 }
        return [0, 4, 8].contains(v) ? v : 0
    }()

    /// Fused DSpark drafter block kernels + concatenated QKV/KVctx/GateUp quantized projections
    /// (`DARKBLOOM_INKLING2_DSPARK_FUSED_BLOCK=0` disables). Collapses ~180 launches -> ~24/round.
    static let fusedBlockEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FUSED_BLOCK"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Reuse the target's already-resident certified int6 proxy (`codes6`/`scales6`) for fast
    /// prefix drafter base logits (`453 MB -> 170 MB/round`; target verification stays bit-exact).
    /// `DARKBLOOM_INKLING2_DSPARK_BASE_PROXY=0` disables back to BF16 prefix base logits.
    static let baseProxyEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_BASE_PROXY"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static func quantizeWeight(
        _ w: MLXArray, bits: Int, groupSize: Int = 64, activationDType: DType
    ) -> QuantizedLinear? {
        guard bits > 0, w.ndim == 2, w.dim(1) >= groupSize, w.dim(1) % groupSize == 0,
            (w.dim(1) * bits) % 32 == 0,
            [.bfloat16, .float16, .float32].contains(w.dtype)
        else { return nil }
        let (packed, scales, biases) = MLX.quantized(
            w, groupSize: groupSize, bits: bits, mode: .affine)
        guard let biases else { return nil }
        let q = QuantizedLinear(
            weight: packed, bias: nil, scales: scales.asType(activationDType),
            biases: biases.asType(activationDType), groupSize: groupSize, bits: bits,
            mode: .affine)
        q.freeze()
        eval(q.parameters())
        return q
    }

    static func quantizeLinear(
        _ linear: Linear, bits: Int, groupSize: Int = 64, activationDType: DType
    ) -> QuantizedLinear? {
        guard bits > 0, !(linear is QuantizedLinear), linear.bias == nil else { return nil }
        return quantizeWeight(
            linear.weight, bits: bits, groupSize: groupSize, activationDType: activationDType)
    }

    /// Extra non-`@ModuleInfo` fused projection & RoPE arrays to include in residency sets.
    func extraResidentArrays() -> [MLXArray] {
        var extra: [MLXArray] = []
        if let f = ropeInvFreqs { extra.append(f) }
        if let e = epsArray { extra.append(e) }
        for layer in layers {
            if let qkv = layer.attention.fusedQKV {
                extra.append(contentsOf: qkv.parameters().flattened().map(\.1))
            }
            if let kv = layer.attention.fusedKVCtx {
                extra.append(contentsOf: kv.parameters().flattened().map(\.1))
            }
            if let gu = layer.mlp.fusedGateUp {
                extra.append(contentsOf: gu.parameters().flattened().map(\.1))
            }
        }
        return extra
    }

    // MARK: Fused DSpark Block Metal Kernels

    /// 1-kernel fused SwiGLU on concatenated `[N, 2*I]` gate+up projection output -> `[N, I]`.
    static let fusedSwiGLUKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_swiglu",
        inputNames: ["gateUp"],
        outputNames: ["out"],
        source: """
            const uint idx = thread_position_in_grid.x;
            const uint total = uint(gateUp_shape[0]) * uint(I);
            if (idx >= total) { return; }
            const uint r = idx / uint(I);
            const uint c = idx % uint(I);
            const size_t base = size_t(r) * uint(2 * I);
            const float g = float(gateUp[base + c]);
            const float u = float(gateUp[base + uint(I) + c]);
            out[idx] = static_cast<T>((g / (1.0f + metal::exp(-g))) * u);
            """)

    /// 1-kernel fused residual add + FP32 RMSNorm:
    /// `sum = f32(residual) + f32(x)`, `sumOut = T(sum)`, `normed = T(rms(sum, w, eps))`.
    static let fusedAddRMSKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_rms",
        inputNames: ["x", "residual", "weight", "prm"],
        outputNames: ["normed", "sumOut"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = tid >> 5;
            const uint lane = tid & 31u;
            const size_t rowBase = size_t(r) * uint(H);
            threadgroup float s_sum[H];
            float acc = 0.0f;
            for (uint e = tid; e < uint(H); e += 256u) {
                const float s = float(residual[rowBase + e]) + float(x[rowBase + e]);
                s_sum[e] = s;
                sumOut[rowBase + e] = static_cast<T>(s);
                acc = fma(s, s, acc);
            }
            const float sgVal = simd_sum(acc);
            threadgroup float sgSums[8];
            if (lane == 0u) { sgSums[sg] = sgVal; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            if (tid < 8u) { total = sgSums[tid]; }
            total = simd_sum(total);
            if (tid == 0u) { sgSums[0] = metal::rsqrt(total / float(H) + prm[0]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float invRms = sgSums[0];
            for (uint e = tid; e < uint(H); e += 256u) {
                normed[rowBase + e] = static_cast<T>(s_sum[e] * invRms * float(weight[e]));
            }
            """)

    /// 1-kernel fused 4-tap feature mix + FP32 RMSNorm: `[N, F * H]` -> `[N, H]`.
    static let fusedMixRMSKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_rms",
        inputNames: ["features", "alpha", "weight", "prm"],
        outputNames: ["out"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = tid >> 5;
            const uint lane = tid & 31u;
            const size_t rowBase = size_t(r) * uint(F * H);
            threadgroup float s_mix[H];
            float a[F];
            for (int t = 0; t < F; t++) { a[t] = alpha[t]; }
            float acc = 0.0f;
            for (uint e = tid; e < uint(H); e += 256u) {
                float v = 0.0f;
                for (int t = 0; t < F; t++) {
                    v = fma(float(features[rowBase + size_t(t) * uint(H) + e]), a[t], v);
                }
                s_mix[e] = v;
                acc = fma(v, v, acc);
            }
            const float sgVal = simd_sum(acc);
            threadgroup float sgSums[8];
            if (lane == 0u) { sgSums[sg] = sgVal; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            if (tid < 8u) { total = sgSums[tid]; }
            total = simd_sum(total);
            if (tid == 0u) { sgSums[0] = metal::rsqrt(total / float(H) + prm[0]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float invRms = sgSums[0];
            const size_t outBase = size_t(r) * uint(H);
            for (uint e = tid; e < uint(H); e += 256u) {
                out[outBase + e] = static_cast<T>(s_mix[e] * invRms * float(weight[e]));
            }
            """)

    /// 1-kernel fused QKV split + per-head FP32 RMSNorm + NeoX RoPE + [B, H, L, D] transpose.
    /// Supports device-side per-batch `pos[b]` int32 for zero-sync post-verify outcome drafting.
    static let fusedQKVNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_qkv_norm_rope",
        inputNames: ["qkv", "qNorm", "kNorm", "invFreq", "pos", "prm"],
        outputNames: ["qOut", "kOut", "vOut"],
        source: """
            constexpr uint HALF = uint(D) >> 1;
            const uint hIdx = threadgroup_position_in_grid.x;
            const uint bl = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_threadgroup;
            const uint b = bl / uint(L);
            const uint l = bl % uint(L);
            const uint stride = uint(QH + 2 * KVH) * uint(D);
            const size_t inBase = size_t(bl) * stride + size_t(hIdx) * uint(D);
            if (hIdx >= uint(QH + KVH)) {
                const uint vh = hIdx - uint(QH + KVH);
                const size_t outBase = ((size_t(b) * uint(KVH) + vh) * uint(L) + l) * uint(D);
                for (uint d = lane; d < uint(D); d += 32u) {
                    vOut[outBase + d] = qkv[inBase + d];
                }
                return;
            }
            const bool isQ = hIdx < uint(QH);
            const uint hh = isQ ? hIdx : (hIdx - uint(QH));
            const device WT* nw = isQ ? qNorm : kNorm;
            float acc = 0.0f;
            for (uint d = lane; d < uint(D); d += 32u) {
                const float v = float(qkv[inBase + d]);
                acc = fma(v, v, acc);
            }
            const float invRms = metal::rsqrt(simd_sum(acc) / float(D) + prm[0]);
            const float p = float(pos[b] + int(l));
            const size_t outBase =
                ((size_t(b) * uint(isQ ? QH : KVH) + hh) * uint(L) + l) * uint(D);
            device T* dst = isQ ? qOut : kOut;
            for (uint j = lane; j < HALF; j += 32u) {
                const float x1 = float(static_cast<T>(float(qkv[inBase + j]) * invRms * float(nw[j])));
                const float x2 = float(static_cast<T>(float(qkv[inBase + j + HALF]) * invRms * float(nw[j + HALF])));
                const float theta = p * invFreq[j];
                const float c = metal::fast::cos(theta);
                const float s = metal::fast::sin(theta);
                dst[outBase + j] = static_cast<T>(x1 * c - x2 * s);
                dst[outBase + j + HALF] = static_cast<T>(x1 * s + x2 * c);
            }
            """)

    /// 1-kernel fused context KV split + K_ctx per-head RMSNorm + NeoX RoPE + [1, KVH, N, D] transpose.
    static let fusedKVCtxNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_kv_ctx_norm_rope",
        inputNames: ["kvCtx", "kNorm", "invFreq", "pos", "prm"],
        outputNames: ["kOut", "vOut"],
        source: """
            constexpr uint HALF = uint(D) >> 1;
            const uint hIdx = threadgroup_position_in_grid.x;
            const uint n = threadgroup_position_in_grid.y;
            const uint N = uint(kvCtx_shape[0]);
            const uint lane = thread_index_in_threadgroup;
            const uint stride = uint(2 * KVH) * uint(D);
            const size_t inBase = size_t(n) * stride + size_t(hIdx) * uint(D);
            if (hIdx >= uint(KVH)) {
                const uint vh = hIdx - uint(KVH);
                const size_t outBase = (size_t(vh) * N + n) * uint(D);
                for (uint d = lane; d < uint(D); d += 32u) {
                    vOut[outBase + d] = kvCtx[inBase + d];
                }
                return;
            }
            float acc = 0.0f;
            for (uint d = lane; d < uint(D); d += 32u) {
                const float v = float(kvCtx[inBase + d]);
                acc = fma(v, v, acc);
            }
            const float invRms = metal::rsqrt(simd_sum(acc) / float(D) + prm[0]);
            const float p = float(pos[0] + int(n));
            const size_t outBase = (size_t(hIdx) * N + n) * uint(D);
            for (uint j = lane; j < HALF; j += 32u) {
                const float x1 = float(static_cast<T>(float(kvCtx[inBase + j]) * invRms * float(kNorm[j])));
                const float x2 = float(static_cast<T>(float(kvCtx[inBase + j + HALF]) * invRms * float(kNorm[j + HALF])));
                const float theta = p * invFreq[j];
                const float c = metal::fast::cos(theta);
                const float s = metal::fast::sin(theta);
                kOut[outBase + j] = static_cast<T>(x1 * c - x2 * s);
                kOut[outBase + j + HALF] = static_cast<T>(x1 * s + x2 * c);
            }
            """)

    /// Quantizes the 3-layer DSpark drafter MLP (4-bit) and attention (8-bit) projections in place
    /// during untimed initialization (idempotent; skips already-quantized or small test shapes).
    public func quantizeDrafterIfNeeded() {
        let mlpBits = Self.drafterMLPBits
        let attnBits = Self.drafterAttentionBits
        let fuse = Self.fusedBlockEnabled
        guard mlpBits > 0 || attnBits > 0 || fuse else { return }
        let actType = dtype
        for layer in layers {
            if mlpBits > 0 || fuse {
                layer.mlp.quantizeProjections(
                    bits: mlpBits, groupSize: 64, activationDType: actType)
            }
            if attnBits > 0 || fuse {
                layer.attention.quantizeProjections(
                    bits: attnBits, groupSize: 64, activationDType: actType)
            }
        }
    }

    /// Fused single-kernel Markov GRU state step (`DARKBLOOM_INKLING2_DSPARK_FUSED_STATE=0` disables).
    /// Collapses token gather + concat + 768x512 GEMV + context add + sigmoid/tanh/mix into 1 launch.
    static let fusedMarkovStateEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FUSED_STATE"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let fusedMarkovStateKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_state",
        inputNames: ["state", "previous", "context", "tokenEmbed", "wState"],
        outputNames: ["nextState", "latent"],
        source: """
            const uint group = threadgroup_position_in_grid.x;
            const uint b = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = tid >> 5;
            const uint lane = tid & 31u;
            const uint tok = uint(previous[b]);
            threadgroup float s_in[2 * R];
            for (uint j = tid; j < uint(R); j += 256u) {
                s_in[j] = float(state[size_t(b) * uint(R) + j]);
                s_in[uint(R) + j] = float(tokenEmbed[size_t(tok) * uint(R) + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint i = group * 8u + sg;
            if (i >= uint(R)) {
                return;
            }
            const device float *wg = wState + size_t(i) * uint(2 * R);
            const device float *wc = wState + size_t(uint(R) + i) * uint(2 * R);
            const device float *wo = wState + size_t(uint(2 * R) + i) * uint(2 * R);
            float accG = 0.0f;
            float accC = 0.0f;
            float accO = 0.0f;
            for (uint j = lane; j < uint(2 * R); j += 32u) {
                const float xv = s_in[j];
                accG = fma(xv, wg[j], accG);
                accC = fma(xv, wc[j], accC);
                accO = fma(xv, wo[j], accO);
            }
            const float dotG = simd_sum(accG);
            const float dotC = simd_sum(accC);
            const float dotO = simd_sum(accO);
            if (lane == 0u) {
                const size_t cBase = size_t(b) * uint(3 * R);
                const float rg = float(static_cast<T>(context[cBase + i] + dotG));
                const float rc = float(static_cast<T>(context[cBase + uint(R) + i] + dotC));
                const float ro = float(static_cast<T>(context[cBase + uint(2 * R) + i] + dotO));
                const float g = float(static_cast<T>(1.0f / (1.0f + metal::exp(-rg))));
                const float c = float(static_cast<T>(metal::tanh(rc)));
                const float l = float(static_cast<T>(metal::tanh(ro)));
                nextState[size_t(b) * uint(R) + i] = static_cast<T>(g * s_in[i] + (1.0f - g) * c);
                latent[size_t(b) * uint(R) + i] = static_cast<T>(l);
            }
            """)

    /// Symmetric per-row int8 fused Markov argmax (`DARKBLOOM_INKLING2_DSPARK_MARKOV_Q8=0` disables).
    static let q8MarkovEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_MARKOV_Q8"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Stage 1: fused int8 Markov fold dot + base/bias add + argmax + 3-register online
    /// softmax confidence partials (zero [V] DRAM writes, exact same token IDs as argmax).
    static let q8MarkovPartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_q8_partial",
        inputNames: ["base", "latent", "foldQ8", "foldScale", "foldBias"],
        outputNames: ["partVal", "partIdx", "partCMax", "partSecond", "partSumExp"],
        source: """
            const uint group = threadgroup_position_in_grid.x;
            const uint b = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = tid >> 5;
            const uint lane = tid & 31u;
            constexpr uint REG_CHUNKS = (uint(R) % 128u == 0u && uint(R) <= 512u) ? (uint(R) / 128u) : 0u;
            float4 r_lat[REG_CHUNKS > 0u ? REG_CHUNKS : 1u];
            threadgroup float s_lat[REG_CHUNKS == 0u ? R : 1];
            if constexpr (REG_CHUNKS > 0u) {
                const size_t lBase = size_t(b) * uint(R);
                #pragma unroll
                for (uint c = 0u; c < REG_CHUNKS; ++c) {
                    const uint j = c * 128u + lane * 4u;
                    r_lat[c] = float4(
                        float(latent[lBase + j]),
                        float(latent[lBase + j + 1u]),
                        float(latent[lBase + j + 2u]),
                        float(latent[lBase + j + 3u]));
                }
            } else {
                for (uint j = tid; j < uint(R); j += 256u) {
                    s_lat[j] = float(latent[size_t(b) * uint(R) + j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const float softcap = float(CAP_X100) * 0.01f;
            const float invCap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
            float best = -INFINITY;
            uint bestIdx = 0u;
            float cBest = -INFINITY;
            float second = -INFINITY;
            float sumExp = 0.0f;
            const size_t baseRow = size_t(b) * uint(base_shape[1]);
            for (uint v = group * 8u + sg; v < uint(V); v += uint(GROUPS) * 8u) {
                const device int8_t *wrow = foldQ8 + size_t(v) * uint(R);
                float acc = 0.0f;
                if constexpr (REG_CHUNKS > 0u) {
                    #pragma unroll
                    for (uint c = 0u; c < REG_CHUNKS; ++c) {
                        const char4 q = *(const device char4 *)(wrow + c * 128u + lane * 4u);
                        acc = fma(float(q.x), r_lat[c].x, acc);
                        acc = fma(float(q.y), r_lat[c].y, acc);
                        acc = fma(float(q.z), r_lat[c].z, acc);
                        acc = fma(float(q.w), r_lat[c].w, acc);
                    }
                } else {
                    for (uint j = lane * 4u; j < uint(R); j += 128u) {
                        const char4 q = *(const device char4 *)(wrow + j);
                        acc += float(q.x) * s_lat[j]
                             + float(q.y) * s_lat[j + 1u]
                             + float(q.z) * s_lat[j + 2u]
                             + float(q.w) * s_lat[j + 3u];
                    }
                }
                const float dot = simd_sum(acc);
                if (lane == 0u) {
                    const float val = float(base[baseRow + v])
                        + float(foldBias[v]) + dot * foldScale[v];
                    if (!isnan(val)) {
                        if (val > best || (val == best && v < bestIdx)) {
                            if (!CONF) second = best;
                            best = val;
                            bestIdx = v;
                        } else if (!CONF && val > second) {
                            second = val;
                        }
                        if (CONF) {
                            const float c = softcap > 0.0f ? softcap * metal::tanh(val * invCap) : val;
                            if (sumExp == 0.0f) {
                                cBest = c;
                                sumExp = 1.0f;
                            } else if (c > cBest) {
                                sumExp = sumExp * metal::exp(cBest - c) + 1.0f;
                                second = cBest;
                                cBest = c;
                            } else {
                                sumExp += metal::exp(c - cBest);
                                second = metal::max(second, c);
                            }
                        }
                    }
                }
            }

            threadgroup float sgVal[8];
            threadgroup uint sgIdx[8];
            threadgroup float sgCMax[8];
            threadgroup float sgSec[8];
            threadgroup float sgSum[8];
            if (lane == 0u) {
                sgVal[sg] = best;
                sgIdx[sg] = bestIdx;
                sgSec[sg] = second;
                if (CONF) {
                    sgCMax[sg] = cBest;
                    sgSum[sg] = sumExp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float gb = sgVal[0];
                uint gi = sgIdx[0];
                float gc = CONF ? sgCMax[0] : gb;
                float gs = sgSec[0];
                float ge = CONF ? sgSum[0] : 0.0f;
                for (uint s = 1u; s < 8u; ++s) {
                    const float sv = sgVal[s];
                    const uint si = sgIdx[s];
                    const float os = sgSec[s];
                    if (sv > gb || (sv == gb && si < gi)) {
                        if (!CONF) gs = metal::max(gb, os);
                        gb = sv;
                        gi = si;
                    } else if (!CONF) {
                        gs = metal::max(gs, sv);
                    }
                    if (CONF) {
                        const float oc = sgCMax[s];
                        const float oe = sgSum[s];
                        if (oe > 0.0f) {
                            if (ge == 0.0f) {
                                gc = oc;
                                gs = os;
                                ge = oe;
                            } else if (oc > gc) {
                                gs = metal::max(gc, os);
                                ge = ge * metal::exp(gc - oc) + oe;
                                gc = oc;
                            } else {
                                gs = metal::max(gs, oc);
                                ge = ge + oe * metal::exp(oc - gc);
                            }
                        }
                    }
                }
                const size_t outAt = size_t(b) * uint(GROUPS) + group;
                partVal[outAt] = gb;
                partIdx[outAt] = gi;
                partCMax[outAt] = CONF ? gc : gb;
                partSecond[outAt] = gs;
                partSumExp[outAt] = ge;
            }
            """)

    /// Stage 2: reduce `GROUPS` (128) partial argmax + online-softmax entries to
    /// `[B]` int32 draft token ids and `[B, 2]` fp32 `(p1 = 1/sumExp, margin = cMax - second)`.
    static let q8MarkovFinalizeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_q8_finalize",
        inputNames: ["partVal", "partIdx", "partCMax", "partSecond", "partSumExp"],
        outputNames: ["token", "conf"],
        source: """
            const uint b = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const size_t off = size_t(b) * uint(GROUPS) + tid;
            threadgroup float vals[GROUPS];
            threadgroup uint idxs[GROUPS];
            threadgroup float cmaxs[GROUPS];
            threadgroup float secs[GROUPS];
            threadgroup float sums[GROUPS];
            vals[tid] = partVal[off];
            idxs[tid] = partIdx[off];
            cmaxs[tid] = partCMax[off];
            secs[tid] = partSecond[off];
            sums[tid] = partSumExp[off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = uint(GROUPS) >> 1; stride > 0u; stride >>= 1) {
                if (tid < stride) {
                    const float ov = vals[tid + stride];
                    const uint oi = idxs[tid + stride];
                    const float oc = cmaxs[tid + stride];
                    const float os = secs[tid + stride];
                    const float oe = sums[tid + stride];
                    const float me = sums[tid];
                    if (ov > vals[tid] || (ov == vals[tid] && oi < idxs[tid])) {
                        if (me == 0.0f && oe == 0.0f) secs[tid] = metal::max(vals[tid], os);
                        vals[tid] = ov;
                        idxs[tid] = oi;
                    } else if (me == 0.0f && oe == 0.0f) {
                        secs[tid] = metal::max(secs[tid], ov);
                    }
                    if (oe > 0.0f) {
                        const float mc = cmaxs[tid];
                        const float ms = secs[tid];
                        if (me == 0.0f) {
                            cmaxs[tid] = oc;
                            secs[tid] = os;
                            sums[tid] = oe;
                        } else if (oc > mc) {
                            secs[tid] = metal::max(mc, os);
                            sums[tid] = me * metal::exp(mc - oc) + oe;
                            cmaxs[tid] = oc;
                        } else {
                            secs[tid] = metal::max(ms, oc);
                            sums[tid] = me + oe * metal::exp(oc - mc);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                token[b] = int(idxs[0]);
                const float se = sums[0];
                if (se > 0.0f) {
                    const float p1 = 1.0f / se;
                    const float margin = isfinite(secs[0]) ? (cmaxs[0] - secs[0]) : 30.0f;
                    conf[size_t(b) * 2u] = p1;
                    conf[size_t(b) * 2u + 1u] = margin;
                } else {
                    const float cap = float(CAP_X100) * 0.01f;
                    const float c1 = cap > 0.0f ? cap * metal::tanh(vals[0] / cap) : vals[0];
                    const float c2 = (isfinite(secs[0]) && cap > 0.0f)
                        ? cap * metal::tanh(secs[0] / cap) : secs[0];
                    const float margin = isfinite(secs[0]) ? (c1 - c2) : 30.0f;
                    const float p1Upper = 1.0f / (1.0f + metal::exp(-margin));
                    conf[size_t(b) * 2u] = p1Upper;
                    conf[size_t(b) * 2u + 1u] = margin;
                }
            }
            """)

    /// Folds `hidden_out` into the unembedding in fp32 chunks (the reference
    /// folds in fp64; both round once to bf16), and precomputes the SLC-friendly
    /// prefix-screened symmetric int8 fold matrix for fused Markov argmax.
    public func foldHead(unembedding: MLXArray, chunk: Int = 16384) -> Inkling2DSparkFoldedHead {
        let projection = markovHead.hiddenOut.weight.asType(.float32)
        let bias = markovHead.hiddenOut.bias!.asType(.float32)
        var weights: [MLXArray] = []
        var biases: [MLXArray] = []
        let rows = unembedding.dim(0)
        for start in stride(from: 0, to: rows, by: chunk) {
            let head = unembedding[start ..< min(start + chunk, rows)].asType(.float32)
            let w = matmul(head, projection).asType(unembedding.dtype)
            let b = matmul(head, bias).asType(unembedding.dtype)
            eval(w, b)
            weights.append(w)
            biases.append(b)
        }
        let foldWeight = concatenated(weights, axis: 0)
        let foldBias = concatenated(biases, axis: 0)
        eval(foldWeight, foldBias)

        let fullVocab = min(configuration.vocabularySize, rows)
        let limit = Self.draftVocabLimit
        let draftVocab = (limit > 0 && limit < fullVocab) ? limit : fullVocab
        // Zero-copy row-major prefix view avoids a redundant ~453 MB resident copy.
        let draftUnembed: MLXArray? =
            draftVocab < rows ? unembedding[0 ..< draftVocab] : nil
        let draftBias: MLXArray? =
            draftVocab < rows ? contiguous(foldBias[0 ..< draftVocab]) : nil

        var q8Weight: MLXArray? = nil
        var q8Scale: MLXArray? = nil
        let rank = foldWeight.dim(1)
        if Self.q8MarkovEnabled, rank % 4 == 0, rank <= 512 {
            let sub = foldWeight[0 ..< draftVocab].asType(.float32)
            let amax = abs(sub).max(axis: -1)
            let scale = maximum(amax / Float(127.0), MLXArray(Float(1e-8)))
            let quantized = clip(
                round(sub / scale.expandedDimensions(axis: -1)), min: -127, max: 127
            ).asType(.int8)
            q8Weight = contiguous(quantized)
            q8Scale = contiguous(scale)
            eval(q8Weight!, q8Scale!)
        }
        if let draftUnembed { eval(draftUnembed) }
        if let draftBias { eval(draftBias) }

        return .init(
            unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias,
            draftUnembedding: draftUnembed, foldWeightQ8: q8Weight, foldScaleQ8: q8Scale,
            foldBiasDraft: draftBias, draftVocabSize: draftVocab)
    }

    // MARK: Features

    /// RMSNorm of the `fuse_alpha[row]`-weighted sum of the captured target
    /// features. `features` is [N, featureCount * hidden]; returns [N, hidden].
    func mixFeatures(_ features: MLXArray, row: Int, weight: MLXArray) -> MLXArray {
        let c = configuration
        let n = features.dim(0)
        if Self.fusedBlockEnabled, c.hiddenSize <= 4096, let alphaAll = fuseAlpha,
            let epsArr = epsArray, features.dtype == dtype
        {
            return Self.fusedMixRMSKernel(
                [features, alphaAll[row], weight, epsArr],
                template: [
                    ("T", dtype), ("WT", weight.dtype),
                    ("H", c.hiddenSize), ("F", c.featureCount),
                ],
                grid: (n * 256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[n, c.hiddenSize]],
                outputDTypes: [dtype])[0]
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
        if Self.fusedBlockEnabled, let fusedKV = layer.attention.fusedKVCtx,
            let invFreq = ropeInvFreqs, let epsArr = epsArray,
            c.headDim % 2 == 0
        {
            let kv = fusedKV(context)
            let pos = MLXArray([Int32(start)], [1])
            let out = Self.fusedKVCtxNormRoPEKernel(
                [kv, layer.attention.kNormContext.weight, invFreq, pos, epsArr],
                template: [
                    ("T", dtype), ("WT", layer.attention.kNormContext.weight.dtype),
                    ("KVH", c.numKeyValueHeads), ("D", c.headDim),
                ],
                grid: (2 * c.numKeyValueHeads * 32, n, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [
                    [1, c.numKeyValueHeads, n, c.headDim],
                    [1, c.numKeyValueHeads, n, c.headDim],
                ],
                outputDTypes: [dtype, dtype])
            return (out[0], out[1])
        }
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
        let hDim = x.dim(-1)
        if Self.fusedBlockEnabled, hDim <= 4096, let epsArr = epsArray,
            x.dtype == dtype, residual.dtype == dtype
        {
            let flatX = x.reshaped(-1, hDim)
            let flatR = residual.reshaped(-1, hDim)
            let n = flatX.dim(0)
            let out = Self.fusedAddRMSKernel(
                [flatX, flatR, weight, epsArr],
                template: [("T", dtype), ("WT", weight.dtype), ("H", hDim)],
                grid: (n * 256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[n, hDim], [n, hDim]],
                outputDTypes: [dtype, dtype])
            return (out[0].reshaped(x.shape), out[1].reshaped(x.shape))
        }
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
    }

    /// Final draft hidden [B, block, hidden] for blocks whose anchors have the
    /// normed embeddings `anchors` [B, hidden] and sit at `positions` [B] (or
    /// device-computed `devicePositions` `[B]` int32 for post-verify outcome speculation).
    /// `contexts[i]` holds layer i's context K/V [B, kvHeads, T, headDim]
    /// (already window-limited) and an optional additive or boolean mask
    /// [B, 1, block, T + block] for padded rows.
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        devicePositions: MLXArray? = nil,
        outputSlice: Range<Int>? = nil
    ) -> MLXArray {
        let c = configuration
        let batch = anchors.dim(0)
        let block = c.blockSize
        let masks = broadcast(
            maskEmbedding.reshaped(1, 1, c.hiddenSize),
            to: [batch, block - 1, c.hiddenSize])
        var x = concatenated(
            [anchors.reshaped(batch, 1, c.hiddenSize).asType(dtype), masks], axis: 1)
        var residual = x
        var h = inkling2DSparkRMS(x, layers[0].inputNorm.weight, eps: eps).asType(dtype)
        let offsets = devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        let canFuseQKV =
            Self.fusedBlockEnabled && ropeInvFreqs != nil && epsArray != nil && c.headDim % 2 == 0
        for (index, layer) in layers.enumerated() {
            if index > 0 {
                (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
            }
            let attention = layer.attention
            let q: MLXArray
            let k: MLXArray
            let v: MLXArray
            if canFuseQKV, let fusedQKV = attention.fusedQKV,
                let invFreq = ropeInvFreqs, let epsArr = epsArray
            {
                let qkv = fusedQKV(h)
                let out = Self.fusedQKVNormRoPEKernel(
                    [qkv, attention.qNorm.weight, attention.kNorm.weight, invFreq, offsets, epsArr],
                    template: [
                        ("T", dtype), ("WT", attention.qNorm.weight.dtype),
                        ("QH", c.numAttentionHeads), ("KVH", c.numKeyValueHeads),
                        ("L", block), ("D", c.headDim),
                    ],
                    grid: ((c.numAttentionHeads + 2 * c.numKeyValueHeads) * 32, batch * block, 1),
                    threadGroup: (32, 1, 1),
                    outputShapes: [
                        [batch, c.numAttentionHeads, block, c.headDim],
                        [batch, c.numKeyValueHeads, block, c.headDim],
                        [batch, c.numKeyValueHeads, block, c.headDim],
                    ],
                    outputDTypes: [dtype, dtype, dtype])
                q = out[0]
                k = out[1]
                v = out[2]
            } else {
                var q0 = attention.qProj(h).reshaped(batch, block, c.numAttentionHeads, c.headDim)
                var k0 = attention.kProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                v = attention.vProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    .transposed(0, 2, 1, 3)
                q0 = inkling2DSparkRMS(q0, attention.qNorm.weight, eps: eps).asType(dtype)
                    .transposed(0, 2, 1, 3)
                k0 = inkling2DSparkRMS(k0, attention.kNorm.weight, eps: eps).asType(dtype)
                    .transposed(0, 2, 1, 3)
                if devicePositions == nil, batch == 1 {
                    q = rope(q0, offset: positions[0])
                    k = rope(k0, offset: positions[0])
                } else {
                    q = rope(q0, offsets: offsets)
                    k = rope(k0, offsets: offsets)
                }
            }
            let context = contexts[index]
            let keys = concatenated([context.keys, k], axis: 2)
            let values = concatenated([context.values, v], axis: 2)
            // Last-layer row-trim: only outputSlice rows (e.g. 1..depth = 2 rows for mtp2)
            // are read by markovPlan; K/V stay full-block so attention is 100% bit-identical.
            let isTrimmedLast = (index == layers.count - 1) && (outputSlice != nil)
            let qOut = isTrimmedLast ? q[0..., 0..., outputSlice!, 0...] : q
            let maskOut: MLXArray? = {
                guard let m = context.mask else { return nil }
                return (isTrimmedLast && m.dim(2) == block) ? m[0..., 0..., outputSlice!, 0...] : m
            }()
            let outLen = isTrimmedLast ? outputSlice!.count : block
            let output = MLXFast.scaledDotProductAttention(
                queries: qOut, keys: keys, values: values, scale: scale, mask: maskOut)
            let attended = attention.oProj(
                output.transposed(0, 2, 1, 3).reshaped(batch, outLen, -1))
            let resIn = isTrimmedLast ? residual[0..., outputSlice!, 0...] : residual
            (h, residual) = addNorm(attended, resIn, layer.postAttentionNorm.weight)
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
        if !(Self.q8MarkovEnabled && head.foldWeightQ8 != nil),
            let certified = head.certified, flat.dtype == .bfloat16,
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
        if Self.baseProxyEnabled, let proxy = head.baseProxyHead, flat.dtype == .bfloat16,
            (1 ... 64).contains(flat.dim(0)), proxy.columns == hidden
        {
            let limit = head.draftVocabSize ?? min(configuration.vocabularySize, proxy.rows)
            if limit > 0, limit <= proxy.rows {
                let base = proxy.proxyProducts(flat, limit: limit).reshaped(batch, steps, -1)
                return .init(baseLogits: base, context: context)
            }
        }
        let baseHead = head.draftUnembedding ?? head.unembedding
        let base = Self.baseProduct(flat, baseHead).reshaped(batch, steps, -1)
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
        if Self.fusedMarkovStateEnabled,
            let wRow = rnnStateWeightRowMajor,
            r <= 512,
            state.dtype == markovHead.tokenEmbedding.weight.dtype,
            context.dtype == .float32
        {
            let batch = state.dim(0)
            let groups = (r + 7) / 8
            let prev = previous.reshaped(batch).asType(.int32)
            let out = Self.fusedMarkovStateKernel(
                [state, prev, context, markovHead.tokenEmbedding.weight, wRow],
                template: [("T", state.dtype), ("R", r)],
                grid: (groups * 256, batch, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[batch, r], [batch, r]],
                outputDTypes: [state.dtype, state.dtype])
            return (out[0], out[1])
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

    /// Softcapped draft logits over the unpadded (or prefix-sliced) vocabulary [B, V].
    func draftLogits(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let c = configuration
        let cols = base.dim(-1)
        let foldW = cols < head.foldWeight.dim(0) ? head.foldWeight[0 ..< cols] : head.foldWeight
        let foldB = cols < head.foldBias.dim(0) ? head.foldBias[0 ..< cols] : head.foldBias
        let bias = addMM(foldB, latent, foldW.transposed())
        var logits = (base + bias).asType(.float32)
        if c.finalLogitSoftcapping > 0 {
            let cap = c.finalLogitSoftcapping
            logits = tanh(logits / cap) * cap
        }
        return logits.asType(dtype)[0..., 0 ..< min(c.vocabularySize, cols)]
    }

    /// Greedy draft ids `[B]` int32 and draft confidence `[B, 2]` fp32 (`(p1, margin)`).
    /// Uses fused int8 Markov argmax + 3-register online softmax (zero [V] DRAM writes)
    /// when `head.foldWeightQ8` is built; falls back to plain argMax + softmax otherwise.
    func draftTokensWithConfidence(
        base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead,
        computeConfidence: Bool = true
    ) -> (tokens: MLXArray, confidence: MLXArray) {
        if Self.q8MarkovEnabled,
            let q8 = head.foldWeightQ8,
            let scale = head.foldScaleQ8,
            let v = head.draftVocabSize,
            v > 0, base.dim(-1) >= v,
            latent.dim(-1) == q8.dim(1), q8.dim(1) % 4 == 0
        {
            let batch = base.dim(0)
            let rank = q8.dim(1)
            let groups = 128
            let capX100 = max(0, Int((configuration.finalLogitSoftcapping * 100.0).rounded()))
            let bias = head.foldBiasDraft ?? head.foldBias
            let partials = Self.q8MarkovPartialKernel(
                [base, latent, q8, scale, bias],
                template: [
                    ("V", v), ("R", rank), ("GROUPS", groups), ("CAP_X100", capX100),
                    ("CONF", computeConfidence),
                ],
                grid: (groups * 256, batch, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    [batch, groups], [batch, groups], [batch, groups], [batch, groups],
                    [batch, groups],
                ],
                outputDTypes: [.float32, .uint32, .float32, .float32, .float32])
            let finalized = Self.q8MarkovFinalizeKernel(
                partials,
                template: [("GROUPS", groups), ("CAP_X100", capX100)],
                grid: (batch * groups, 1, 1),
                threadGroup: (groups, 1, 1),
                outputShapes: [[batch], [batch, 2]],
                outputDTypes: [.int32, .float32])
            return (finalized[0], finalized[1])
        }
        let v = min(head.draftVocabSize ?? configuration.vocabularySize, base.dim(-1))
        let foldW =
            v < head.foldWeight.dim(0) ? head.foldWeight[0 ..< v] : head.foldWeight
        let foldB =
            head.foldBiasDraft
            ?? (v < head.foldBias.dim(0) ? head.foldBias[0 ..< v] : head.foldBias)
        let bias = addMM(foldB, latent, foldW.transposed())
        let raw = (base[0..., 0 ..< v] + bias).asType(.float32)
        let ids = argMax(raw, axis: -1).asType(.int32)
        guard computeConfidence else {
            return (ids, MLXArray.zeros([base.dim(0), 2], dtype: .float32))
        }
        let cap = configuration.finalLogitSoftcapping
        let capped = cap > 0 ? tanh(raw / cap) * cap : raw
        let maxVal = capped.max(axis: -1, keepDims: true)
        let p1 = 1.0 / sum(exp(capped - maxVal), axis: -1, keepDims: true)
        let conf = concatenated([p1, MLXArray.zeros(p1.shape, dtype: .float32)], axis: -1)
        return (ids, conf)
    }

    /// Zero-sync GPU 5-gram/4-gram history suffix assist (`DARKBLOOM_INKLING2_DSPARK_SUFFIX_ASSIST=0` disables).
    /// Overrides uncertain DSpark draft tokens (`p1 < 0.80` on 5-gram, `p1 < 0.65` on 4-gram)
    /// directly on the GPU without any blocking host `eval()`.
    static let suffixAssistEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_SUFFIX_ASSIST"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// 1-threadgroup (256-thread) zero-sync GPU 5-gram / 4-gram suffix matcher.
    /// Scans `hist[0..<H]` for the most recent exact 5-gram or 4-gram matching the
    /// post-verify frontier `hist ++ targets[0...acc]` and emits `[4]` int32:
    /// `[matchLen (0, 4, or 5), nextTok0, nextTok1, hasNextTok1]`.
    static let suffixMatchKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_suffix_match",
        inputNames: ["hist", "targets", "accepted"],
        outputNames: ["out"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const int H = hist_shape[0];
            const int acc = accepted[0];
            int t[5];
            for (int m = 0; m < 5; ++m) {
                const int idx = 4 - m;
                if (m <= acc) {
                    t[idx] = targets[acc - m];
                } else {
                    const int hpos = H - (m - acc);
                    t[idx] = (hpos >= 0 && hpos < H) ? hist[hpos] : -1;
                }
            }
            uint best = 0u;
            if (t[1] >= 0 && t[2] >= 0 && t[3] >= 0 && t[4] >= 0) {
                for (int pos = 3 + (int)tid; pos < H - 1; pos += 256) {
                    if (hist[pos] == t[4] && hist[pos - 1] == t[3]
                        && hist[pos - 2] == t[2] && hist[pos - 3] == t[1])
                    {
                        const uint len =
                            (pos >= 4 && t[0] >= 0 && hist[pos - 4] == t[0]) ? 5u : 4u;
                        const uint prio = (len << 20u) | uint(pos);
                        if (prio > best) best = prio;
                    }
                }
            }
            threadgroup uint sbest[256];
            sbest[tid] = best;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride && sbest[tid + stride] > sbest[tid]) {
                    sbest[tid] = sbest[tid + stride];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const uint win = sbest[0];
                if (win == 0u) {
                    out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0;
                } else {
                    const int mlen = int(win >> 20u);
                    const int pos = int(win & 0xFFFFFu);
                    out[0] = mlen;
                    out[1] = hist[pos + 1];
                    const bool has1 = (pos + 2 < H);
                    out[2] = has1 ? hist[pos + 2] : 0;
                    out[3] = has1 ? 1 : 0;
                }
            }
            """)

    /// Greedy draft ids `[B]` int32 (pure-argmax fast path without softmax tanh/exp).
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        draftTokensWithConfidence(
            base: base, latent: latent, head: head, computeConfidence: false).tokens
    }

    /// Greedy draft ids `[B]` int32 and confidence `[B, 2]` fp32 of Markov step `step`.
    func draftTokensWithConfidence(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead, computeConfidence: Bool = true
    ) -> (tokens: MLXArray, confidence: MLXArray) {
        guard let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        else {
            return draftTokensWithConfidence(
                base: plan.baseLogits![0..., step, 0...], latent: latent, head: head,
                computeConfidence: computeConfidence)
        }
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
        let ids = certified.select(
            rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
            upper: upper[0..., step, 0...], bias: bias)
        let batch = ids.dim(0)
        let neutral = MLXArray.full([batch, 2], values: MLXArray(Float(1.0)), dtype: .float32)
        return (ids, neutral)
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
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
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
        return model
    }
}
