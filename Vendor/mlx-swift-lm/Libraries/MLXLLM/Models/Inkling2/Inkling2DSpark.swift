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
        // silu(gate) * up in fp32, rounded once.
        return downProj((gate / (1 + exp(-gate)) * up).asType(x.dtype))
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
    /// Certified base logits (nil: every round reads the full unembedding or approx int6).
    public var certified: Inkling2DSparkCertifiedUnembed? = nil
    /// Shared certified head for single-pass int6 approximate base logits (reuses existing
    /// `codes6` read-only with zero extra copies of `lm_head`).
    public var approxBaseHead: Inkling2CertifiedHead? = nil
    /// In-memory quantized `foldWeight` (group_size = 64, affine Q4/Q8) for the fused argmax kernel.
    let foldWeightQ: MLXArray?
    let foldScalesQ: MLXArray?
    let foldBiasesQ: MLXArray?
    let foldBits: Int

    public init(
        unembedding: MLXArray, foldWeight: MLXArray, foldBias: MLXArray,
        certified: Inkling2DSparkCertifiedUnembed? = nil,
        approxBaseHead: Inkling2CertifiedHead? = nil
    ) {
        self.unembedding = unembedding
        self.foldWeight = foldWeight
        self.foldBias = foldBias
        self.certified = certified
        self.approxBaseHead = approxBaseHead
        self.foldWeightQ = nil
        self.foldScalesQ = nil
        self.foldBiasesQ = nil
        self.foldBits = 16
    }

    init(
        unembedding: MLXArray, foldWeight: MLXArray, foldBias: MLXArray,
        certified: Inkling2DSparkCertifiedUnembed? = nil,
        approxBaseHead: Inkling2CertifiedHead? = nil,
        foldWeightQ: MLXArray?, foldScalesQ: MLXArray?, foldBiasesQ: MLXArray?, foldBits: Int
    ) {
        self.unembedding = unembedding
        self.foldWeight = foldWeight
        self.foldBias = foldBias
        self.certified = certified
        self.approxBaseHead = approxBaseHead
        self.foldWeightQ = foldWeightQ
        self.foldScalesQ = foldScalesQ
        self.foldBiasesQ = foldBiasesQ
        self.foldBits = foldBits
    }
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
    private var fuseAlphaRows: [MLXArray] = []
    private(set) var ropeFrequencies: MLXArray?
    private var rnnStateWeight: MLXArray?
    private var rnnContextWeight: MLXArray?
    private var rnnRowWeight: MLXArray?
    private var rnnFeatWeight: MLXArray?
    private var rnnBias: MLXArray?
    private var maskBlock: MLXArray?
    private var derivedLayers: [DerivedLayerWeights] = []

    /// In-memory affine quantized linear projection (group_size = 64).
    struct QuantizedLinearWeights {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let outFeatures: Int
        let inFeatures: Int
        let bits: Int
    }

    /// Derived fused/quantized weights for one DSpark transformer layer.
    struct DerivedLayerWeights {
        let qkv: QuantizedLinearWeights?
        let q: QuantizedLinearWeights?
        let kv: QuantizedLinearWeights?
        let o: QuantizedLinearWeights?
        let gateUp: QuantizedLinearWeights?
        let down: QuantizedLinearWeights?
        let kvContext: QuantizedLinearWeights?
    }

    // MARK: Environment switches (A/B knobs)

    private static func parseBitsEnv(_ name: String, default fallback: Int) -> Int {
        guard let raw = ProcessInfo.processInfo.environment[name], let v = Int(raw),
            v == 4 || v == 8 || v == 16
        else { return fallback }
        return v
    }

    private static func boolEnvDefaultOn(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }

    /// Quantization bit-width for DSpark MLP weights (`INKLING2_DSPARK_BITS`: 4, 8, or 16; default 4).
    static let dsparkBits: Int = parseBitsEnv("INKLING2_DSPARK_BITS", default: 4)
    /// Quantization bit-width for DSpark attention and context projections (`INKLING2_DSPARK_ATTN_BITS`: 4, 8, or 16; default 8).
    static let dsparkAttnBits: Int = parseBitsEnv("INKLING2_DSPARK_ATTN_BITS", default: 8)
    /// Quantization bit-width for `foldWeight` (`INKLING2_DSPARK_FOLD_BITS`: 4, 8, or 16; default 8).
    static let dsparkFoldBits: Int = parseBitsEnv("INKLING2_DSPARK_FOLD_BITS", default: 8)
    /// Bit-width for DSpark base logits (`INKLING2_DSPARK_BASE_BITS`: 6, 8, or 16; default 6).
    /// `INKLING2_DSPARK_APPROX_BASE=0` maps to 16 (full bf16 unembedding).
    static let dsparkBaseBits: Int = {
        guard boolEnvDefaultOn("INKLING2_DSPARK_APPROX_BASE") else { return 16 }
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_DSPARK_BASE_BITS"],
            let v = Int(raw), v == 6 || v == 8 || v == 16
        else { return 6 }
        return v
    }()
    /// Use shared `Inkling2CertifiedHead.approximateBaseLogits` (int6 or int8) when available.
    static var approxBaseEnabled: Bool { dsparkBaseBits == 6 || dsparkBaseBits == 8 }
    /// Enable custom fused Metal kernels for DSpark (`INKLING2_DSPARK_FUSED_KERNELS`, default ON).
    static let fusedKernelsEnabled: Bool = boolEnvDefaultOn("INKLING2_DSPARK_FUSED_KERNELS")
    /// Trim final-layer Q, SDPA, O, MLP, and final norm to `1 ... activeDepth` (`DARKBLOOM_INKLING2_DSPARK_LAST_TRIM`, default ON).
    static let lastLayerTrimEnabled: Bool = boolEnvDefaultOn("DARKBLOOM_INKLING2_DSPARK_LAST_TRIM")

    // MARK: Custom Metal kernels

    private static let metalHeader = "#include <metal_simdgroup_matrix>\n"

    /// Fused `M = 1...8` affine Q4/Q8 (`group_size = 64`) GEMM using hardware 8x8 bfloat MMAs
    /// with optional fused SwiGLU epilogue (`SILU_MUL = true`, interleaved `[gate; up]` rows).
    private static let q4GemmKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q4_gemm",
        inputNames: ["x", "wq", "scales", "biases"],
        outputNames: ["out"],
        source: """
            const int M = int(x_shape[0]);
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int ks = sg % SK;
            const int ns = sg / SK;
            const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8;
            const int valid = nb < N ? min(8, N - nb) : 0;
            threadgroup float buf[SK * NSG * 64];
            threadgroup float* mine = buf + (ks * NSG + ns) * 64;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            const uint xo0 = uint(min(fn, M - 1)) * uint(K);
            const uint xo1 = uint(min(fn + 1, M - 1)) * uint(K);
            if (valid > 0) {
                const int row = nb + min(fm, valid - 1);
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int g = ks; g < K / 64; g += SK) {
                    const float sc = float(scales[size_t(row) * (K / 64) + g]);
                    const float bi = float(biases[size_t(row) * (K / 64) + g]);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int s = g * 2 + half_;
                        const int k0 = s * 32 + (fn / 2) * 8;
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        if (BITS == 4) {
                            const uint word = wq[size_t(row) * (K / 8) + (k0 / 8)];
                            A0.thread_elements()[0] = static_cast<T>(fma(sc, float(word & 0xFu), bi));
                            A0.thread_elements()[1] = static_cast<T>(fma(sc, float((word >> 4) & 0xFu), bi));
                            A1.thread_elements()[0] = static_cast<T>(fma(sc, float((word >> 8) & 0xFu), bi));
                            A1.thread_elements()[1] = static_cast<T>(fma(sc, float((word >> 12) & 0xFu), bi));
                            A2.thread_elements()[0] = static_cast<T>(fma(sc, float((word >> 16) & 0xFu), bi));
                            A2.thread_elements()[1] = static_cast<T>(fma(sc, float((word >> 20) & 0xFu), bi));
                            A3.thread_elements()[0] = static_cast<T>(fma(sc, float((word >> 24) & 0xFu), bi));
                            A3.thread_elements()[1] = static_cast<T>(fma(sc, float((word >> 28) & 0xFu), bi));
                        } else {
                            const uint2 words = ((const device uint2*)wq)[size_t(row) * (K / 8) + (k0 / 8)];
                            A0.thread_elements()[0] = static_cast<T>(fma(sc, float(words.x & 0xFFu), bi));
                            A0.thread_elements()[1] = static_cast<T>(fma(sc, float((words.x >> 8) & 0xFFu), bi));
                            A1.thread_elements()[0] = static_cast<T>(fma(sc, float((words.x >> 16) & 0xFFu), bi));
                            A1.thread_elements()[1] = static_cast<T>(fma(sc, float((words.x >> 24) & 0xFFu), bi));
                            A2.thread_elements()[0] = static_cast<T>(fma(sc, float(words.y & 0xFFu), bi));
                            A2.thread_elements()[1] = static_cast<T>(fma(sc, float((words.y >> 8) & 0xFFu), bi));
                            A3.thread_elements()[0] = static_cast<T>(fma(sc, float((words.y >> 16) & 0xFFu), bi));
                            A3.thread_elements()[1] = static_cast<T>(fma(sc, float((words.y >> 24) & 0xFFu), bi));
                        }
                        const int kx = s * 32 + (fm / 2) * 8;
                        const uint4 u = *((const device uint4*)(x + xo0 + kx));
                        const uint4 v = *((const device uint4*)(x + xo1 + kx));
                        simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
                        B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh));
                        B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
                        B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh));
                        B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
                        B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh));
                        B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
                        B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh));
                        B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
                        simdgroup_multiply_accumulate(acc, A0, B0, acc);
                        simdgroup_multiply_accumulate(acc, A1, B1, acc);
                        simdgroup_multiply_accumulate(acc, A2, B2, acc);
                        simdgroup_multiply_accumulate(acc, A3, B3, acc);
                    }
                }
                simdgroup_store(acc, mine, 8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (SILU_MUL) {
                for (int e = int(thread_index_in_threadgroup); e < NSG * 32;
                     e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7;
                    const int p = (e >> 3) & 3;
                    const int sn = e >> 5;
                    const int outCol = int(threadgroup_position_in_grid.x) * 4 * NSG + sn * 4 + p;
                    if (c >= M || outCol >= (N / 2)) {
                        continue;
                    }
                    const int atG = (2 * p) * 8 + c;
                    const int atU = (2 * p + 1) * 8 + c;
                    float gVal = buf[(0 * NSG + sn) * 64 + atG];
                    float uVal = buf[(0 * NSG + sn) * 64 + atU];
                    for (int s = 1; s < SK; s++) {
                        gVal += buf[(s * NSG + sn) * 64 + atG];
                        uVal += buf[(s * NSG + sn) * 64 + atU];
                    }
                    const float y = (gVal / (1.0f + exp(-gVal))) * uVal;
                    out[size_t(c) * (N / 2) + outCol] = static_cast<T>(y);
                }
            } else {
                for (int e = int(thread_index_in_threadgroup); e < NSG * 64;
                     e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7;
                    const int nl = (e >> 3) & 7;
                    const int sn = e >> 6;
                    const int outRow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                    if (c >= M || outRow >= N) {
                        continue;
                    }
                    const int at = nl * 8 + c;
                    float val = buf[(0 * NSG + sn) * 64 + at];
                    for (int s = 1; s < SK; s++) {
                        val += buf[(s * NSG + sn) * 64 + at];
                    }
                    out[size_t(c) * N + outRow] = static_cast<T>(val);
                }
            }
            """,
        header: metalHeader)

    /// Fused `sum = fp32(residual) + fp32(x)`, `newResidual = bf16(sum)`,
    /// `normed = bf16(rmsNorm(sum, weight, eps))`. One TG of 256 threads per row (D <= 4096).
    private static let addNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_norm",
        inputNames: ["x", "residual", "weight"],
        outputNames: ["normed", "newResidual"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const float eps = as_type<float>(uint(EPS_BITS));
            const size_t base = size_t(row) * D;
            float vals[16];
            float ss = 0.0f;
            int cnt = 0;
            for (uint d = tid; d < uint(D); d += 256u) {
                const float s = float(residual[base + d]) + float(x[base + d]);
                vals[cnt++] = s;
                newResidual[base + d] = static_cast<bfloat16_t>(s);
                ss = fma(s, s, ss);
            }
            ss = simd_sum(ss);
            threadgroup float smem[8];
            if (lane == 0u) {
                smem[sg] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = (tid < 8u) ? smem[tid] : 0.0f;
            if (sg == 0u) {
                total = simd_sum(total);
                if (lane == 0u) {
                    smem[0] = rsqrt(total / float(D) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float invRms = smem[0];
            int idx = 0;
            for (uint d = tid; d < uint(D); d += 256u) {
                normed[base + d] = static_cast<bfloat16_t>(vals[idx++] * invRms * float(weight[d]));
            }
            """)

    /// Fused single-input FP32 RMSNorm to bf16 (one TG of 256 threads per row, D <= 4096).
    private static let rmsNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_rms_norm",
        inputNames: ["x", "weight"],
        outputNames: ["normed"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const float eps = as_type<float>(uint(EPS_BITS));
            const size_t base = size_t(row) * D;
            float vals[16];
            float ss = 0.0f;
            int cnt = 0;
            for (uint d = tid; d < uint(D); d += 256u) {
                const float v = float(x[base + d]);
                vals[cnt++] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            threadgroup float smem[8];
            if (lane == 0u) {
                smem[sg] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = (tid < 8u) ? smem[tid] : 0.0f;
            if (sg == 0u) {
                total = simd_sum(total);
                if (lane == 0u) {
                    smem[0] = rsqrt(total / float(D) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float invRms = smem[0];
            int idx = 0;
            for (uint d = tid; d < uint(D); d += 256u) {
                normed[base + d] = static_cast<bfloat16_t>(vals[idx++] * invRms * float(weight[d]));
            }
            """)

    /// Fused `mixFeatures`: alpha-weighted sum of `F` target feature taps + FP32 RMSNorm -> bf16.
    /// One TG of 256 threads per row (D <= 4096).
    private static let mixFeaturesKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_features",
        inputNames: ["features", "alphaRow", "weight"],
        outputNames: ["out"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const float eps = as_type<float>(uint(EPS_BITS));
            float a[F];
            #pragma unroll
            for (int tap = 0; tap < F; tap++) {
                a[tap] = alphaRow[tap];
            }
            const size_t fBase = size_t(row) * F * D;
            float vals[16];
            float ss = 0.0f;
            int cnt = 0;
            for (uint d = tid; d < uint(D); d += 256u) {
                float m = float(features[fBase + d]) * a[0];
                #pragma unroll
                for (int tap = 1; tap < F; tap++) {
                    m = fma(float(features[fBase + size_t(tap) * D + d]), a[tap], m);
                }
                vals[cnt++] = m;
                ss = fma(m, m, ss);
            }
            ss = simd_sum(ss);
            threadgroup float smem[8];
            if (lane == 0u) {
                smem[sg] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = (tid < 8u) ? smem[tid] : 0.0f;
            if (sg == 0u) {
                total = simd_sum(total);
                if (lane == 0u) {
                    smem[0] = rsqrt(total / float(D) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float invRms = smem[0];
            const size_t oBase = size_t(row) * D;
            int idx = 0;
            for (uint d = tid; d < uint(D); d += 256u) {
                out[oBase + d] = static_cast<bfloat16_t>(vals[idx++] * invRms * float(weight[d]));
            }
            """)

    /// Fused `qNorm + kNorm + RoPE + transpose` for either fused `qkv [B, BLOCK, (QH+2*KVH)*HD]`
    /// (`SPLIT == false`) or split `q [B, Q_ROWS, QH*HD]` + `kv [B, BLOCK, 2*KVH*HD]` (`SPLIT == true`).
    private static let qkvNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_qkv_norm_rope",
        inputNames: ["q", "kv", "qNorm", "kNorm", "freqs", "positions"],
        outputNames: ["qOut", "kOut", "vOut"],
        source: """
        constexpr uint HALF = uint(HD / 2);
        const uint B = uint(q_shape[0]), Q_ROWS = uint(q_shape[1]), BLOCK = uint(kv_shape[1]);
        const uint tg = threadgroup_position_in_grid.x, i = thread_index_in_threadgroup;
        bool isQ;
        uint b, tok, outHead;
        float x1, x2;
        if (!SPLIT) {
            constexpr uint TOTAL_H = uint(QH + 2 * KVH);
            const uint head = tg % TOTAL_H, bt = tg / TOTAL_H;
            tok = bt % BLOCK;
            b = bt / BLOCK;
            const size_t inBase = (size_t(bt) * TOTAL_H + head) * uint(HD);
            if (head >= uint(QH + KVH)) {
                const size_t oBase = ((size_t(b) * uint(KVH) + (head - uint(QH + KVH))) * BLOCK + tok) * uint(HD);
                vOut[oBase + i] = q[inBase + i];
                vOut[oBase + i + HALF] = q[inBase + i + HALF];
                return;
            }
            isQ = head < uint(QH);
            outHead = isQ ? head : (head - uint(QH));
            x1 = float(q[inBase + i]);
            x2 = float(q[inBase + i + HALF]);
        } else {
            const uint qTotal = B * Q_ROWS * uint(QH);
            isQ = tg < qTotal;
            if (isQ) {
                outHead = tg % uint(QH);
                const uint bt = tg / uint(QH);
                tok = bt % Q_ROWS;
                b = bt / Q_ROWS;
                const size_t inBase = (size_t(bt) * uint(QH) + outHead) * uint(HD);
                x1 = float(q[inBase + i]);
                x2 = float(q[inBase + i + HALF]);
            } else {
                const uint kvTg = tg - qTotal, kvH2 = uint(2 * KVH);
                const uint head = kvTg % kvH2, bt = kvTg / kvH2;
                tok = bt % BLOCK;
                b = bt / BLOCK;
                const size_t inBase = (size_t(bt) * kvH2 + head) * uint(HD);
                if (head >= uint(KVH)) {
                    const size_t oBase = ((size_t(b) * uint(KVH) + (head - uint(KVH))) * BLOCK + tok) * uint(HD);
                    vOut[oBase + i] = kv[inBase + i];
                    vOut[oBase + i + HALF] = kv[inBase + i + HALF];
                    return;
                }
                outHead = head;
                x1 = float(kv[inBase + i]);
                x2 = float(kv[inBase + i + HALF]);
            }
        }
        float ss = simd_sum(fma(x1, x1, x2 * x2));
        threadgroup float smem[4];
        if (thread_index_in_simdgroup == 0u) { smem[simdgroup_index_in_threadgroup] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < HALF / 32u; s++) { total += smem[s]; }
        const float invRms = rsqrt(total / float(HD) + as_type<float>(uint(EPS_BITS)));
        const device bfloat16_t* nw = isQ ? qNorm : kNorm;
        const float n1 = float(static_cast<bfloat16_t>(x1 * invRms * float(nw[i])));
        const float n2 = float(static_cast<bfloat16_t>(x2 * invRms * float(nw[i + HALF])));
        const float theta = float(positions[b] + (isQ ? Q_OFFSET : 0) + int(tok)) / freqs[i];
        const float c = metal::fast::cos(theta), s = metal::fast::sin(theta);
        const bfloat16_t r1 = static_cast<bfloat16_t>(n1 * c - n2 * s);
        const bfloat16_t r2 = static_cast<bfloat16_t>(n1 * s + n2 * c);
        if (isQ) {
            const size_t oBase = ((size_t(b) * uint(QH) + outHead) * Q_ROWS + tok) * uint(HD);
            qOut[oBase + i] = r1;
            qOut[oBase + i + HALF] = r2;
        } else {
            const size_t oBase = ((size_t(b) * uint(KVH) + outHead) * BLOCK + tok) * uint(HD);
            kOut[oBase + i] = r1;
            kOut[oBase + i + HALF] = r2;
        }
        """)

    /// Fused `kNormContext + RoPE + transpose` over `[N, 2 * KVH * HD]` -> `[1, KVH, N, HD]` K & V.
    private static let ctxKVNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_ctx_kv_norm_rope",
        inputNames: ["kv", "kNorm", "freqs", "startPos"],
        outputNames: ["kOut", "vOut"],
        source: """
            constexpr uint HALF = uint(HD / 2);
            constexpr uint TOTAL_H = uint(2 * KVH);
            const uint N = uint(kv_shape[0]);
            const uint tg = threadgroup_position_in_grid.x;
            const uint i = thread_index_in_threadgroup;
            const uint head = tg % TOTAL_H;
            const uint tok = tg / TOTAL_H;
            const size_t inBase = (size_t(tok) * TOTAL_H + head) * HD;
            if (head >= uint(KVH)) {
                const uint vh = head - uint(KVH);
                const size_t oBase = (size_t(vh) * N + tok) * HD;
                vOut[oBase + i] = kv[inBase + i];
                vOut[oBase + i + HALF] = kv[inBase + i + HALF];
                return;
            }
            const float x1 = float(kv[inBase + i]);
            const float x2 = float(kv[inBase + i + HALF]);
            float ss = fma(x1, x1, x2 * x2);
            ss = simd_sum(ss);
            threadgroup float smem[4];
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (lane == 0u) {
                smem[sg] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            constexpr uint NSG_NORM = HALF / 32u;
            float total = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < NSG_NORM; s++) {
                total += smem[s];
            }
            const float eps = as_type<float>(uint(EPS_BITS));
            const float invRms = rsqrt(total / float(HD) + eps);
            const float n1 = float(static_cast<bfloat16_t>(x1 * invRms * float(kNorm[i])));
            const float n2 = float(static_cast<bfloat16_t>(x2 * invRms * float(kNorm[i + HALF])));
            const float pos = float(startPos[0] + int(tok));
            const float theta = pos / freqs[i];
            const float c = metal::fast::cos(theta);
            const float s = metal::fast::sin(theta);
            const size_t oBase = (size_t(head) * N + tok) * HD;
            kOut[oBase + i] = static_cast<bfloat16_t>(n1 * c - n2 * s);
            kOut[oBase + i + HALF] = static_cast<bfloat16_t>(n1 * s + n2 * c);
            """)

    /// Fused FlashDecoding Stage 1 for DSpark `B = 1`, `BLOCK = 8`, `D = 128`:
    /// attends directly into pre-allocated contiguous context KV `[1, KVH, CAP, 128]` plus
    /// `[1, KVH, 8, 128]` block KV with ZERO copy and ZERO concatenation. Each TG handles
    /// 1 KV head × 1 KV split across all `GQA` query heads × 8 block queries simultaneously.
    private static let sdpaPartKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_part",
        inputNames: ["q", "ctxK", "ctxV", "blkK", "blkV", "meta"],
        outputNames: ["pOut", "pMax", "pSum"],
        source: """
            constexpr int D = 128;
            constexpr int BLOCK = 8;
            constexpr int BK = 16;
            const uint tg = threadgroup_position_in_grid.x;
            const uint kvh = tg / uint(SPLIT_K);
            const uint sp = tg % uint(SPLIT_K);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tid = thread_index_in_threadgroup;
            const uint qh = kvh * uint(GQA) + sg;
            const int cap = int(ctxK_shape[2]);
            const int startSlot = meta[0];
            const int ctxLen = meta[1];
            const int totalT = ctxLen + BLOCK;
            const int chunk = (totalT + SPLIT_K - 1) / SPLIT_K;
            const int tStart = int(sp) * chunk;
            const int tEnd = min(totalT, tStart + chunk);
            const float scale = rsqrt(float(D));

            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);

            threadgroup bfloat16_t tgK[BK * D];
            threadgroup float tgV[BK * D];
            threadgroup float tgS[GQA * BLOCK * BK];
            threadgroup float tgM[GQA * BLOCK];
            threadgroup float tgL[GQA * BLOCK];
            threadgroup float tgAlpha[GQA * BLOCK];

            if (lane < uint(BLOCK)) {
                tgM[sg * BLOCK + lane] = -INFINITY;
                tgL[sg * BLOCK + lane] = 0.0f;
            }
            const device bfloat16_t* qPtr = q + size_t(qh) * BLOCK * D;
            simdgroup_matrix<bfloat16_t, 8, 8> qTile[16];
            simdgroup_float8x8 oTile[16];
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                simdgroup_load(qTile[c], qPtr + c * 8, D);
                oTile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device bfloat16_t* ctxKHead = ctxK + size_t(kvh) * cap * D;
            const device bfloat16_t* ctxVHead = ctxV + size_t(kvh) * cap * D;
            const device bfloat16_t* blkKHead = blkK + size_t(kvh) * BLOCK * D;
            const device bfloat16_t* blkVHead = blkV + size_t(kvh) * BLOCK * D;

            for (int t0 = tStart; t0 < tEnd; t0 += BK) {
                const int tileLen = min(BK, tEnd - t0);
                for (int idx = int(tid); idx < BK * (D / 8); idx += GQA * 32) {
                    const int tk = idx >> 4;
                    const int d8 = (idx & 15) << 3;
                    const int t = t0 + tk;
                    if (t < tEnd) {
                        const device bfloat16_t* kSrc = (t < ctxLen)
                            ? (ctxKHead + size_t(startSlot + t) * D + d8)
                            : (blkKHead + size_t(t - ctxLen) * D + d8);
                        const device bfloat16_t* vSrc = (t < ctxLen)
                            ? (ctxVHead + size_t(startSlot + t) * D + d8)
                            : (blkVHead + size_t(t - ctxLen) * D + d8);
                        *((threadgroup uint4*)(tgK + tk * D + d8)) = *((const device uint4*)kSrc);
                        const uint4 vu = *((const device uint4*)vSrc);
                        threadgroup float4* vDst = (threadgroup float4*)(tgV + tk * D + d8);
                        vDst[0] = float4(
                            as_type<float>(vu.x << 16), as_type<float>(vu.x & 0xFFFF0000u),
                            as_type<float>(vu.y << 16), as_type<float>(vu.y & 0xFFFF0000u));
                        vDst[1] = float4(
                            as_type<float>(vu.z << 16), as_type<float>(vu.z & 0xFFFF0000u),
                            as_type<float>(vu.w << 16), as_type<float>(vu.w & 0xFFFF0000u));
                    } else {
                        *((threadgroup uint4*)(tgK + tk * D + d8)) = uint4(0u);
                        threadgroup float4* vDst = (threadgroup float4*)(tgV + tk * D + d8);
                        vDst[0] = float4(0.0f);
                        vDst[1] = float4(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (int c = 0; c < 16; c++) {
                    simdgroup_matrix<bfloat16_t, 8, 8> k0, k1;
                    simdgroup_load(k0, tgK + 0 * D + c * 8, D, ulong2(0, 0), true);
                    simdgroup_load(k1, tgK + 8 * D + c * 8, D, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, qTile[c], k0, s0);
                    simdgroup_multiply_accumulate(s1, qTile[c], k1, s1);
                }
                threadgroup float* myS = tgS + sg * BLOCK * BK;
                simdgroup_store(s0, myS + 0, BK);
                simdgroup_store(s1, myS + 8, BK);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint row = lane >> 2;
                const uint col4 = (lane & 3u) << 2;
                float sv[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int col = int(col4) + j;
                    sv[j] = (col < tileLen) ? (myS[row * BK + col] * scale) : -INFINITY;
                }
                float rmax = max(max(sv[0], sv[1]), max(sv[2], sv[3]));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 2));
                const float mOld = tgM[sg * BLOCK + row];
                const float mNew = max(mOld, rmax);
                const float alpha = (mOld == -INFINITY || !isfinite(mNew)) ? 0.0f : exp(mOld - mNew);
                float pv[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int col = int(col4) + j;
                    pv[j] = (col < tileLen && isfinite(mNew)) ? exp(sv[j] - mNew) : 0.0f;
                    myS[row * BK + col] = pv[j];
                }
                float rsum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 2);
                if ((lane & 3u) == 0u) {
                    tgM[sg * BLOCK + row] = mNew;
                    tgL[sg * BLOCK + row] = tgL[sg * BLOCK + row] * alpha + rsum;
                    tgAlpha[sg * BLOCK + row] = alpha;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const float alphaLane = tgAlpha[sg * BLOCK + fm];
                #pragma unroll
                for (int c = 0; c < 16; c++) {
                    oTile[c].thread_elements()[0] *= alphaLane;
                    oTile[c].thread_elements()[1] *= alphaLane;
                }
                simdgroup_float8x8 p0, p1;
                simdgroup_load(p0, myS + 0, BK);
                simdgroup_load(p1, myS + 8, BK);
                #pragma unroll
                for (int c = 0; c < 16; c++) {
                    simdgroup_float8x8 v0, v1;
                    simdgroup_load(v0, tgV + 0 * D + c * 8, D);
                    simdgroup_load(v1, tgV + 8 * D + c * 8, D);
                    simdgroup_multiply_accumulate(oTile[c], p0, v0, oTile[c]);
                    simdgroup_multiply_accumulate(oTile[c], p1, v1, oTile[c]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            device float* oDst = pOut + size_t(qh * uint(SPLIT_K) + sp) * BLOCK * D;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                simdgroup_store(oTile[c], oDst + c * 8, D);
            }
            if (lane < uint(BLOCK)) {
                const size_t sIdx = size_t(qh * uint(SPLIT_K) + sp) * BLOCK + lane;
                pMax[sIdx] = tgM[sg * BLOCK + lane];
                pSum[sIdx] = tgL[sg * BLOCK + lane];
            }
            """,
        header: metalHeader)

    /// Zero-threadgroup-memory SIMD FlashDecoding Stage 1 for trimmed final-layer attention:
    /// attends `Q_ROWS` (`1 ... 7`) queries against contiguous `ctxK/ctxV` + `K_BLOCK = 8` KV.
    private static let sdpaPartTrimKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_part_trim",
        inputNames: ["q", "ctxK", "ctxV", "blkK", "blkV", "meta"],
        outputNames: ["pOut", "pMax", "pSum"],
        source: """
        constexpr int D = 128;
        const uint tg = threadgroup_position_in_grid.x;
        const uint kvh = tg / uint(SPLIT_K), sp = tg % uint(SPLIT_K);
        const uint lane = thread_index_in_simdgroup, d4 = lane * 4u;
        const uint qh = kvh * uint(GQA) + simdgroup_index_in_threadgroup;
        const int cap = int(ctxK_shape[2]), startSlot = meta[0], ctxLen = meta[1];
        const int totalT = ctxLen + K_BLOCK, chunk = (totalT + SPLIT_K - 1) / SPLIT_K;
        const int tStart = int(sp) * chunk, tEnd = min(totalT, tStart + chunk);
        const float scale = rsqrt(float(D));
        const device bfloat16_t* qHead = q + size_t(qh) * uint(Q_ROWS) * uint(D) + d4;
        float4 qReg[Q_ROWS], oReg[Q_ROWS];
        float mReg[Q_ROWS], lReg[Q_ROWS];
        #pragma unroll
        for (int r = 0; r < Q_ROWS; r++) {
            const uint2 qu = *((const device uint2*)(qHead + size_t(r) * uint(D)));
            qReg[r] = float4(as_type<float>(qu.x << 16), as_type<float>(qu.x & 0xFFFF0000u),
                             as_type<float>(qu.y << 16), as_type<float>(qu.y & 0xFFFF0000u)) * scale;
            oReg[r] = float4(0.0f);
            mReg[r] = -INFINITY;
            lReg[r] = 0.0f;
        }
        const device bfloat16_t* ctxKHead = ctxK + size_t(kvh) * uint(cap) * uint(D) + d4;
        const device bfloat16_t* ctxVHead = ctxV + size_t(kvh) * uint(cap) * uint(D) + d4;
        const device bfloat16_t* blkKHead = blkK + size_t(kvh) * uint(K_BLOCK) * uint(D) + d4;
        const device bfloat16_t* blkVHead = blkV + size_t(kvh) * uint(K_BLOCK) * uint(D) + d4;
        for (int t = tStart; t < tEnd; t++) {
            const bool inCtx = t < ctxLen;
            const size_t off = (inCtx ? size_t(startSlot + t) : size_t(t - ctxLen)) * uint(D);
            const uint2 ku = *((const device uint2*)((inCtx ? ctxKHead : blkKHead) + off));
            const uint2 vu = *((const device uint2*)((inCtx ? ctxVHead : blkVHead) + off));
            const float4 kv = float4(as_type<float>(ku.x << 16), as_type<float>(ku.x & 0xFFFF0000u),
                                     as_type<float>(ku.y << 16), as_type<float>(ku.y & 0xFFFF0000u));
            const float4 vv = float4(as_type<float>(vu.x << 16), as_type<float>(vu.x & 0xFFFF0000u),
                                     as_type<float>(vu.y << 16), as_type<float>(vu.y & 0xFFFF0000u));
            #pragma unroll
            for (int r = 0; r < Q_ROWS; r++) {
                const float score = simd_sum(dot(qReg[r], kv));
                if (isfinite(score)) {
                    const float mOld = mReg[r];
                    if (mOld == -INFINITY) {
                        mReg[r] = score; lReg[r] = 1.0f; oReg[r] = vv;
                    } else if (score > mOld) {
                        const float alpha = exp(mOld - score);
                        mReg[r] = score;
                        lReg[r] = fma(lReg[r], alpha, 1.0f);
                        oReg[r] = fma(oReg[r], float4(alpha), vv);
                    } else {
                        const float p = exp(score - mOld);
                        lReg[r] += p;
                        oReg[r] = fma(vv, float4(p), oReg[r]);
                    }
                }
            }
        }
        device float* oDst = pOut + size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS) * uint(D) + d4;
        #pragma unroll
        for (int r = 0; r < Q_ROWS; r++) { *((device float4*)(oDst + size_t(r) * uint(D))) = oReg[r]; }
        if (lane == 0u) {
            const size_t sBase = size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS);
            #pragma unroll
            for (int r = 0; r < Q_ROWS; r++) {
                pMax[sBase + uint(r)] = mReg[r];
                pSum[sBase + uint(r)] = lReg[r];
            }
        }
        """)

    /// FlashDecoding Stage 2 merge: combines `SPLIT_K` splits for any `Q_ROWS` (`1 ... 8`)
    /// and writes `[1, Q_ROWS, QH * D]` directly in post-transpose layout ready for `oProj`.
    private static let sdpaMergeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_merge",
        inputNames: ["pOut", "pMax", "pSum"],
        outputNames: ["out"],
        source: """
            constexpr int D = 128;
            const uint Q_ROWS = uint(pMax_shape[2]);
            const uint gid = thread_position_in_grid.x;
            const uint total = Q_ROWS * uint(QH * D);
            if (gid >= total) {
                return;
            }
            const uint d = gid % uint(D);
            const uint qh = (gid / uint(D)) % uint(QH);
            const uint tok = gid / uint(QH * D);
            float mMax = -INFINITY;
            #pragma unroll
            for (int sp = 0; sp < SPLIT_K; sp++) {
                const float m = pMax[size_t(qh * uint(SPLIT_K) + uint(sp)) * Q_ROWS + tok];
                mMax = max(mMax, m);
            }
            float lTot = 0.0f;
            float acc = 0.0f;
            #pragma unroll
            for (int sp = 0; sp < SPLIT_K; sp++) {
                const size_t sIdx = size_t(qh * uint(SPLIT_K) + uint(sp)) * Q_ROWS + tok;
                const float l = pSum[sIdx];
                if (l > 0.0f) {
                    const float w = exp(pMax[sIdx] - mMax);
                    lTot = fma(l, w, lTot);
                    acc = fma(pOut[sIdx * uint(D) + d], w, acc);
                }
            }
            out[gid] = static_cast<bfloat16_t>(lTot > 0.0f ? (acc / lTot) : 0.0f);
            """)

    /// Fused Markov GRU step: embedding gather + concat `[state, emb]` + `context + inputs @ W` +
    /// sigmoid/tanh gate update -> `(nextState, latent)`. One TG of `R = 256` threads per batch row.
    private static let markovGruKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_gru",
        inputNames: ["state", "previous", "context", "tokenEmb", "rnnStateW"],
        outputNames: ["nextState", "latent"],
        source: """
            const uint b = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const int tok = previous[b];
            threadgroup float inp[2 * R];
            const float st = float(state[size_t(b) * R + tid]);
            inp[tid] = st;
            inp[R + tid] = float(tokenEmb[size_t(tok) * R + tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float acc0 = context[size_t(b) * (3 * R) + tid];
            float acc1 = context[size_t(b) * (3 * R) + R + tid];
            float acc2 = context[size_t(b) * (3 * R) + 2 * R + tid];
            for (int k = 0; k < 2 * R; k++) {
                const float v = inp[k];
                const device float* row = rnnStateW + size_t(k) * (3 * R);
                acc0 = fma(v, row[tid], acc0);
                acc1 = fma(v, row[R + tid], acc1);
                acc2 = fma(v, row[2 * R + tid], acc2);
            }
            const float g_bf = float(static_cast<bfloat16_t>(acc0));
            const float c_bf = float(static_cast<bfloat16_t>(acc1));
            const float o_bf = float(static_cast<bfloat16_t>(acc2));
            const float gate = float(static_cast<bfloat16_t>(1.0f / (1.0f + exp(-g_bf))));
            const float cand = float(static_cast<bfloat16_t>(tanh(c_bf)));
            const float nextS = gate * st + (1.0f - gate) * cand;
            nextState[size_t(b) * R + tid] = static_cast<bfloat16_t>(nextS);
            latent[size_t(b) * R + tid] = static_cast<bfloat16_t>(tanh(o_bf));
            """)

    /// Fused Stage-1 Q4/Q8/BF16 `foldWeight` dot + `base` + `foldBias` + per-TG argmax over
    /// `0 ..< V` (`R = 256`, `group_size = 64`). Zero `[V]` logit buffer allocation or writeback!
    private static let foldArgmaxPartKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_part",
        inputNames: ["base", "latent", "foldBias", "foldW", "foldScales", "foldBiases"],
        outputNames: ["partVal", "partIdx"],
        source: """
            constexpr uint SG_PER_TG = 8u;
            const uint tg = threadgroup_position_in_grid.x;
            const uint b = tg / uint(GROUPS);
            const uint gIdx = tg % uint(GROUPS);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tid = thread_index_in_threadgroup;

            // Load this lane's 8 elements of latent[b, lane*8 ..< lane*8+8] once into registers.
            const uint4 lu = *((const device uint4*)(latent + size_t(b) * 256u + lane * 8u));
            const float x0 = as_type<float>(lu.x << 16);
            const float x1 = as_type<float>(lu.x & 0xFFFF0000u);
            const float x2 = as_type<float>(lu.y << 16);
            const float x3 = as_type<float>(lu.y & 0xFFFF0000u);
            const float x4 = as_type<float>(lu.z << 16);
            const float x5 = as_type<float>(lu.z & 0xFFFF0000u);
            const float x6 = as_type<float>(lu.w << 16);
            const float x7 = as_type<float>(lu.w & 0xFFFF0000u);
            const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            const float xs1 = x1 * (1.0f / 16.0f);
            const float xs2 = x2 * (1.0f / 256.0f);
            const float xs3 = x3 * (1.0f / 4096.0f);
            const float xs5 = x5 * (1.0f / 16.0f);
            const float xs6 = x6 * (1.0f / 256.0f);
            const float xs7 = x7 * (1.0f / 4096.0f);
            const uint grp = lane >> 3;

            float bestVal = -INFINITY;
            uint bestIdx = 0xFFFFFFFFu;
            const uint sgGlobal = gIdx * SG_PER_TG + sg;
            const uint sgStride = uint(GROUPS) * SG_PER_TG;
            const device bfloat16_t* baseRow = base + size_t(b) * N_PAD;

            for (uint j = sgGlobal; j < uint(V); j += sgStride) {
                float partial;
                if (BITS == 4) {
                    const uint word = ((const device uint*)foldW)[size_t(j) * 32u + lane];
                    const uint lo16 = word & 0xFFFFu;
                    const uint hi16 = word >> 16;
                    float qd = float(lo16 & 0x000Fu) * x0;
                    qd = fma(float(lo16 & 0x00F0u), xs1, qd);
                    qd = fma(float(lo16 & 0x0F00u), xs2, qd);
                    qd = fma(float(lo16 & 0xF000u), xs3, qd);
                    qd = fma(float(hi16 & 0x000Fu), x4, qd);
                    qd = fma(float(hi16 & 0x00F0u), xs5, qd);
                    qd = fma(float(hi16 & 0x0F00u), xs6, qd);
                    qd = fma(float(hi16 & 0xF000u), xs7, qd);
                    const float sc = float(foldScales[size_t(j) * 4u + grp]);
                    const float bi = float(foldBiases[size_t(j) * 4u + grp]);
                    partial = fma(sc, qd, bi * xsum);
                } else if (BITS == 8) {
                    const uint2 words = ((const device uint2*)foldW)[size_t(j) * 32u + lane];
                    float qd = float(words.x & 0xFFu) * x0;
                    qd = fma(float((words.x >> 8) & 0xFFu), x1, qd);
                    qd = fma(float((words.x >> 16) & 0xFFu), x2, qd);
                    qd = fma(float((words.x >> 24) & 0xFFu), x3, qd);
                    qd = fma(float(words.y & 0xFFu), x4, qd);
                    qd = fma(float((words.y >> 8) & 0xFFu), x5, qd);
                    qd = fma(float((words.y >> 16) & 0xFFu), x6, qd);
                    qd = fma(float((words.y >> 24) & 0xFFu), x7, qd);
                    const float sc = float(foldScales[size_t(j) * 4u + grp]);
                    const float bi = float(foldBiases[size_t(j) * 4u + grp]);
                    partial = fma(sc, qd, bi * xsum);
                } else {
                    const uint4 wu = ((const device uint4*)foldW)[size_t(j) * 32u + lane];
                    partial = as_type<float>(wu.x << 16) * x0;
                    partial = fma(as_type<float>(wu.x & 0xFFFF0000u), x1, partial);
                    partial = fma(as_type<float>(wu.y << 16), x2, partial);
                    partial = fma(as_type<float>(wu.y & 0xFFFF0000u), x3, partial);
                    partial = fma(as_type<float>(wu.z << 16), x4, partial);
                    partial = fma(as_type<float>(wu.z & 0xFFFF0000u), x5, partial);
                    partial = fma(as_type<float>(wu.w << 16), x6, partial);
                    partial = fma(as_type<float>(wu.w & 0xFFFF0000u), x7, partial);
                }
                const float total = simd_sum(partial);
                if (lane == 0u) {
                    const float score = float(baseRow[j]) + float(foldBias[j]) + total;
                    if (score > bestVal || (score == bestVal && j < bestIdx)) {
                        bestVal = score;
                        bestIdx = j;
                    }
                }
            }
            threadgroup float tgVal[SG_PER_TG];
            threadgroup uint tgIdx[SG_PER_TG];
            if (lane == 0u) {
                tgVal[sg] = bestVal;
                tgIdx[sg] = bestIdx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = tgVal[0];
                uint bi = tgIdx[0];
                #pragma unroll
                for (uint s = 1u; s < SG_PER_TG; s++) {
                    const float ov = tgVal[s];
                    const uint oi = tgIdx[s];
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                partVal[tg] = bv;
                partIdx[tg] = bi;
            }
            """)

    /// Fused Stage-2 argmax reduction over `GROUPS` partial `(val, idx)` pairs -> `[B]` int32.
    private static let foldArgmaxFinalKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_final",
        inputNames: ["partVal", "partIdx"],
        outputNames: ["token"],
        source: """
            const uint b = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const size_t base = size_t(b) * uint(GROUPS);
            float bestVal = -INFINITY;
            uint bestIdx = 0xFFFFFFFFu;
            for (uint i = tid; i < uint(GROUPS); i += 256u) {
                const float v = partVal[base + i];
                const uint idx = partIdx[base + i];
                if (v > bestVal || (v == bestVal && idx < bestIdx)) {
                    bestVal = v;
                    bestIdx = idx;
                }
            }
            threadgroup float smVal[256];
            threadgroup uint smIdx[256];
            smVal[tid] = bestVal;
            smIdx[tid] = bestIdx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = 128u; half_ > 0u; half_ >>= 1) {
                if (tid < half_) {
                    const float ov = smVal[tid + half_];
                    const uint oi = smIdx[tid + half_];
                    if (ov > smVal[tid] || (ov == smVal[tid] && oi < smIdx[tid])) {
                        smVal[tid] = ov;
                        smIdx[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                token[b] = int(smIdx[0] == 0xFFFFFFFFu ? 0u : smIdx[0]);
            }
            """)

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

    private static func quantizeWeight(_ w: MLXArray, bits: Int) -> QuantizedLinearWeights? {
        guard bits == 4 || bits == 8, w.ndim == 2, w.dtype == .bfloat16, w.dim(1) % 64 == 0
        else { return nil }
        let (wq, scales, biases) = MLX.quantized(w, groupSize: 64, bits: bits, mode: .affine)
        guard let biases else { return nil }
        return QuantizedLinearWeights(
            weight: wq, scales: scales, biases: biases,
            outFeatures: w.dim(0), inFeatures: w.dim(1), bits: bits)
    }

    /// Weights derived from loaded parameters. Call after every weight update.
    public func prepareDerivedWeights() {
        let c = configuration
        let r = c.markovRank
        let alpha = softmax(fuseWeight.asType(.float32), axis: -1)
        fuseAlpha = alpha
        fuseAlphaRows = (0 ..< (c.numHiddenLayers + 1)).map { alpha[$0] }
        let exponents =
            MLXArray(stride(from: 0, to: c.headDim, by: 2).map { Float($0) })
            / Float(c.headDim)
        ropeFrequencies = pow(MLXArray(c.ropeTheta), exponents)
        let weight = markovHead.rnnProjection.weight.asType(.float32)
        rnnStateWeight = weight[0..., 0 ..< (2 * r)].transposed()
        let ctxW = weight[0..., (2 * r)...].transposed()
        rnnContextWeight = ctxW
        rnnRowWeight = ctxW[0 ..< c.hiddenSize, 0...]
        rnnFeatWeight = ctxW[c.hiddenSize..., 0...]
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        maskBlock = broadcast(
            maskEmbedding.reshaped(1, 1, c.hiddenSize),
            to: [1, c.blockSize - 1, c.hiddenSize])

        var toEval: [MLXArray] = [
            alpha, ropeFrequencies!, rnnStateWeight!, ctxW, rnnRowWeight!, rnnFeatWeight!,
            rnnBias!, maskBlock!,
        ] + fuseAlphaRows

        // In-memory on-load Q4/Q8 re-quantization of the DSpark drafter weights (explicitly
        // permitted by contract §4.4; leaves mtp.safetensors untouched on disk). Engaged only
        // for full-size bf16 models (hidden >= 512, intermediate >= 512) so tiny oracle unit
        // tests keep exact bf16 numerics.
        if dtype == .bfloat16, c.hiddenSize >= 512, c.hiddenSize % 64 == 0,
            c.intermediateSize >= 512, c.intermediateSize % 64 == 0,
            (Self.dsparkBits != 16 || Self.dsparkAttnBits != 16)
        {
            let attnBits = Self.dsparkAttnBits
            let mlpBits = Self.dsparkBits
            var built: [DerivedLayerWeights] = []
            built.reserveCapacity(c.numHiddenLayers)
            for (index, layer) in layers.enumerated() {
                let attn = layer.attention
                let qkvQ: QuantizedLinearWeights?
                let qOnlyQ: QuantizedLinearWeights?
                let kvOnlyQ: QuantizedLinearWeights?
                if index == layers.count - 1 && Self.lastLayerTrimEnabled {
                    // Separate quantized Q and fused KV on the final layer adds zero memory vs
                    // fused QKV and lets trimmed rounds compute Q only for `1 ... activeDepth`.
                    qkvQ = nil
                    qOnlyQ = Self.quantizeWeight(attn.qProj.weight, bits: attnBits)
                    let kvW = concatenated([attn.kProj.weight, attn.vProj.weight], axis: 0)
                    kvOnlyQ = Self.quantizeWeight(kvW, bits: attnBits)
                } else {
                    let qkvW = concatenated(
                        [attn.qProj.weight, attn.kProj.weight, attn.vProj.weight], axis: 0)
                    qkvQ = Self.quantizeWeight(qkvW, bits: attnBits)
                    qOnlyQ = nil
                    kvOnlyQ = nil
                }
                let oQ = Self.quantizeWeight(attn.oProj.weight, bits: attnBits)
                let kvCtxW = concatenated(
                    [attn.kProjContext.weight, attn.vProjContext.weight], axis: 0)
                let kvCtxQ = Self.quantizeWeight(kvCtxW, bits: attnBits)
                // Interleave [gate[0], up[0], gate[1], up[1], ...] for single-pass fused SwiGLU.
                let guW = stacked([layer.mlp.gateProj.weight, layer.mlp.upProj.weight], axis: 1)
                    .reshaped(2 * c.intermediateSize, c.hiddenSize)
                let guQ = Self.quantizeWeight(guW, bits: mlpBits)
                let downQ = Self.quantizeWeight(layer.mlp.downProj.weight, bits: mlpBits)
                for q in [qkvQ, qOnlyQ, kvOnlyQ, oQ, guQ, downQ, kvCtxQ].compactMap({ $0 }) {
                    toEval += [q.weight, q.scales, q.biases]
                }
                built.append(
                    DerivedLayerWeights(
                        qkv: qkvQ, q: qOnlyQ, kv: kvOnlyQ, o: oQ, gateUp: guQ, down: downQ,
                        kvContext: kvCtxQ))
            }
            derivedLayers = built
        } else {
            derivedLayers = []
        }
        eval(toEval)
    }

    /// Folds `hidden_out` into the unembedding in fp32 chunks (the reference
    /// folds in fp64; both round once to bf16), and builds in-memory Q4/Q8 `foldWeight`
    /// for the fused Markov argmax kernel when eligible.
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
        let bits = Self.dsparkFoldBits
        if unembedding.dtype == .bfloat16, configuration.markovRank >= 64,
            configuration.markovRank % 64 == 0, bits == 4 || bits == 8
        {
            let (wq, scales, qBiases) = MLX.quantized(
                foldWeight, groupSize: 64, bits: bits, mode: .affine)
            if let qBiases {
                eval(wq, scales, qBiases)
                return Inkling2DSparkFoldedHead(
                    unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias,
                    foldWeightQ: wq, foldScalesQ: scales, foldBiasesQ: qBiases, foldBits: bits)
            }
        }
        return Inkling2DSparkFoldedHead(
            unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias)
    }

    // MARK: Quantized linear helper

    private func quantizedLinear(
        _ x: MLXArray, _ q: QuantizedLinearWeights, siluMul: Bool = false
    ) -> MLXArray {
        let shape = x.shape
        let k = q.inFeatures
        let m = shape.dropLast().reduce(1, *)
        let flat = x.reshaped(m, k)
        let outCols = siluMul ? q.outFeatures / 2 : q.outFeatures
        let outFlat: MLXArray
        if Self.fusedKernelsEnabled, m >= 1, m <= 8, flat.dtype == .bfloat16,
            k % 256 == 0, q.outFeatures % 8 == 0
        {
            let sk = (q.outFeatures < 4096 && k >= 2048) ? 4 : 2
            let nsg = sk == 4 ? 2 : 4
            let groups = (q.outFeatures + 8 * nsg - 1) / (8 * nsg)
            let threads = 32 * sk * nsg
            outFlat = Self.q4GemmKernel(
                [flat, q.weight, q.scales, q.biases],
                template: [
                    ("T", DType.bfloat16), ("BITS", q.bits), ("K", k), ("N", q.outFeatures),
                    ("NSG", nsg), ("SK", sk), ("SILU_MUL", siluMul),
                ],
                grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])[0]
        } else {
            let mm = quantizedMM(
                flat, q.weight, scales: q.scales, biases: q.biases,
                transpose: true, groupSize: 64, bits: q.bits, mode: .affine)
            if siluMul {
                let gu = mm.reshaped(m, outCols, 2)
                let g = gu[0..., 0..., 0].asType(.float32)
                let u = gu[0..., 0..., 1].asType(.float32)
                outFlat = (g / (1 + exp(-g)) * u).asType(flat.dtype)
            } else {
                outFlat = mm
            }
        }
        return outFlat.reshaped(Array(shape.dropLast()) + [outCols])
    }

    // MARK: Features

    /// RMSNorm of the `fuse_alpha[row]`-weighted sum of the captured target
    /// features. `features` is [N, featureCount * hidden]; returns [N, hidden].
    func mixFeatures(_ features: MLXArray, row: Int, weight: MLXArray) -> MLXArray {
        let c = configuration
        let n = features.dim(0)
        if Self.fusedKernelsEnabled, features.dtype == .bfloat16, weight.dtype == .bfloat16,
            dtype == .bfloat16, c.hiddenSize <= 4096, row < fuseAlphaRows.count, n > 0
        {
            return Self.mixFeaturesKernel(
                [features, fuseAlphaRows[row], weight],
                template: [
                    ("F", c.featureCount), ("D", c.hiddenSize), ("EPS_BITS", Int(eps.bitPattern)),
                ],
                grid: (n * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[n, c.hiddenSize]], outputDTypes: [.bfloat16])[0]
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
        if index < derivedLayers.count, let kvCtxQ = derivedLayers[index].kvContext {
            let kv = quantizedLinear(context, kvCtxQ)
            if Self.fusedKernelsEnabled, kv.dtype == .bfloat16,
                layer.attention.kNormContext.weight.dtype == .bfloat16,
                c.headDim % 64 == 0, c.headDim <= 256
            {
                let half = c.headDim / 2
                let totalHeads = 2 * c.numKeyValueHeads
                let out = Self.ctxKVNormRoPEKernel(
                    [kv, layer.attention.kNormContext.weight, ropeFrequencies!, MLXArray([Int32(start)])],
                    template: [
                        ("KVH", c.numKeyValueHeads), ("HD", c.headDim),
                        ("EPS_BITS", Int(eps.bitPattern)),
                    ],
                    grid: (n * totalHeads * half, 1, 1), threadGroup: (half, 1, 1),
                    outputShapes: [
                        [1, c.numKeyValueHeads, n, c.headDim],
                        [1, c.numKeyValueHeads, n, c.headDim],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16])
                return (out[0], out[1])
            }
            let kvWidth = c.numKeyValueHeads * c.headDim
            var keys = kv[0..., 0 ..< kvWidth].reshaped(1, n, c.numKeyValueHeads, c.headDim)
            let values = kv[0..., kvWidth...].reshaped(1, n, c.numKeyValueHeads, c.headDim)
                .transposed(0, 2, 1, 3)
            keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
                .asType(dtype).transposed(0, 2, 1, 3)
            return (rope(keys, offset: start), values)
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

    private func rmsNormFused(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        let c = configuration
        if Self.fusedKernelsEnabled, x.dtype == .bfloat16, weight.dtype == .bfloat16,
            dtype == .bfloat16, c.hiddenSize <= 4096
        {
            let shape = x.shape
            let rows = shape.dropLast().reduce(1, *)
            let out = Self.rmsNormKernel(
                [x.reshaped(rows, c.hiddenSize), weight],
                template: [("D", c.hiddenSize), ("EPS_BITS", Int(eps.bitPattern))],
                grid: (rows * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, c.hiddenSize]], outputDTypes: [.bfloat16])[0]
            return out.reshaped(shape)
        }
        return inkling2DSparkRMS(x, weight, eps: eps).asType(dtype)
    }

    private func addNorm(_ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        let c = configuration
        if Self.fusedKernelsEnabled, x.dtype == .bfloat16, residual.dtype == .bfloat16,
            weight.dtype == .bfloat16, dtype == .bfloat16, c.hiddenSize <= 4096
        {
            let shape = x.shape
            let rows = shape.dropLast().reduce(1, *)
            let out = Self.addNormKernel(
                [x.reshaped(rows, c.hiddenSize), residual.reshaped(rows, c.hiddenSize), weight],
                template: [("D", c.hiddenSize), ("EPS_BITS", Int(eps.bitPattern))],
                grid: (rows * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, c.hiddenSize], [rows, c.hiddenSize]],
                outputDTypes: [.bfloat16, .bfloat16])
            return (out[0].reshaped(shape), out[1].reshaped(shape))
        }
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
    }

    private func finishQKV(
        _ qRaw: MLXArray, _ kRaw: MLXArray, _ vRaw: MLXArray, attention: Inkling2DSparkAttention,
        qOffset: Int, positions: [Int], offsets: MLXArray
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let batch = qRaw.dim(0)
        var q = inkling2DSparkRMS(qRaw, attention.qNorm.weight, eps: eps).asType(dtype)
            .transposed(0, 2, 1, 3)
        var k = inkling2DSparkRMS(kRaw, attention.kNorm.weight, eps: eps).asType(dtype)
            .transposed(0, 2, 1, 3)
        let v = vRaw.transposed(0, 2, 1, 3)
        if batch == 1 {
            q = rope(q, offset: positions[0] + qOffset)
            k = rope(k, offset: positions[0])
        } else {
            q = rope(q, offsets: qOffset == 0 ? offsets : offsets + Int32(qOffset))
            k = rope(k, offsets: offsets)
        }
        return (q, k, v)
    }

    private func projectQKV(
        layer index: Int, _ hFull: MLXArray, hTrim: MLXArray? = nil, qOffset: Int = 0,
        positions: [Int], offsets: MLXArray
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let c = configuration
        let attention = layers[index].attention
        let hQ = hTrim ?? hFull
        let (batch, block, qRows) = (hFull.dim(0), hFull.dim(1), hQ.dim(1))
        let canFused =
            Self.fusedKernelsEnabled && attention.qNorm.weight.dtype == .bfloat16
            && attention.kNorm.weight.dtype == .bfloat16 && c.headDim % 64 == 0 && c.headDim <= 256
        func launchFused(_ qIn: MLXArray, _ kvIn: MLXArray, split: Bool) -> (MLXArray, MLXArray, MLXArray) {
            let half = c.headDim / 2
            let totalTGs =
                split
                ? batch * (qRows * c.numAttentionHeads + block * 2 * c.numKeyValueHeads)
                : batch * block * (c.numAttentionHeads + 2 * c.numKeyValueHeads)
            let out = Self.qkvNormRoPEKernel(
                [qIn, kvIn, attention.qNorm.weight, attention.kNorm.weight, ropeFrequencies!, offsets],
                template: [
                    ("QH", c.numAttentionHeads), ("KVH", c.numKeyValueHeads), ("HD", c.headDim),
                    ("SPLIT", split), ("Q_OFFSET", qOffset), ("EPS_BITS", Int(eps.bitPattern)),
                ],
                grid: (totalTGs * half, 1, 1), threadGroup: (half, 1, 1),
                outputShapes: [
                    [batch, c.numAttentionHeads, qRows, c.headDim],
                    [batch, c.numKeyValueHeads, block, c.headDim],
                    [batch, c.numKeyValueHeads, block, c.headDim],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
            return (out[0], out[1], out[2])
        }
        if index < derivedLayers.count {
            let d = derivedLayers[index]
            if let qQ = d.q, let kvQ = d.kv {
                let qRaw = quantizedLinear(hQ, qQ)
                let kvRaw = quantizedLinear(hFull, kvQ)
                if canFused, qRaw.dtype == .bfloat16, kvRaw.dtype == .bfloat16 {
                    return launchFused(qRaw, kvRaw, split: true)
                }
                let kvW = c.numKeyValueHeads * c.headDim
                return finishQKV(
                    qRaw.reshaped(batch, qRows, c.numAttentionHeads, c.headDim),
                    kvRaw[0..., 0..., 0 ..< kvW].reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    kvRaw[0..., 0..., kvW...].reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    attention: attention, qOffset: qOffset, positions: positions, offsets: offsets)
            }
            if let qkvQ = d.qkv {
                let qkv = quantizedLinear(hFull, qkvQ)
                if canFused, qkv.dtype == .bfloat16, hTrim == nil {
                    return launchFused(qkv, qkv, split: false)
                }
                let qW = c.numAttentionHeads * c.headDim
                let kvW = c.numKeyValueHeads * c.headDim
                let (q, k, v) = finishQKV(
                    qkv[0..., 0..., 0 ..< qW].reshaped(batch, block, c.numAttentionHeads, c.headDim),
                    qkv[0..., 0..., qW ..< (qW + kvW)]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    qkv[0..., 0..., (qW + kvW)...]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    attention: attention, qOffset: 0, positions: positions, offsets: offsets)
                return hTrim == nil ? (q, k, v) : (q[0..., 0..., qOffset ..< (qOffset + qRows), 0...], k, v)
            }
        }
        return finishQKV(
            attention.qProj(hQ).reshaped(batch, qRows, c.numAttentionHeads, c.headDim),
            attention.kProj(hFull).reshaped(batch, block, c.numKeyValueHeads, c.headDim),
            attention.vProj(hFull).reshaped(batch, block, c.numKeyValueHeads, c.headDim),
            attention: attention, qOffset: qOffset, positions: positions, offsets: offsets)
    }

    private func projectO(layer index: Int, _ attendedFlat: MLXArray) -> MLXArray {
        if index < derivedLayers.count, let oQ = derivedLayers[index].o {
            return quantizedLinear(attendedFlat, oQ)
        }
        return layers[index].attention.oProj(attendedFlat)
    }

    private func forwardMLP(layer index: Int, _ h: MLXArray) -> MLXArray {
        if index < derivedLayers.count,
            let guQ = derivedLayers[index].gateUp,
            let downQ = derivedLayers[index].down
        {
            let mid = quantizedLinear(h, guQ, siluMul: true)
            return quantizedLinear(mid, downQ)
        }
        return layers[index].mlp(h)
    }

    /// Final draft hidden (`[B, block, hidden]` when `activeDepth == nil`, or `[B, activeDepth, hidden]`
    /// mask rows `1 ... activeDepth` when non-nil, trimming the final layer for `activeDepth < block - 1`).
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        activeDepth: Int? = nil
    ) -> MLXArray {
        let c = configuration
        let (batch, block) = (anchors.dim(0), c.blockSize)
        precondition(activeDepth == nil || (1 ..< block).contains(activeDepth!))
        let trimActive =
            Self.lastLayerTrimEnabled
            ? activeDepth.flatMap { ($0 >= 1 && $0 < block - 1) ? $0 : nil } : nil
        let masks =
            (batch == 1 && maskBlock != nil)
            ? maskBlock!
            : broadcast(
                maskEmbedding.reshaped(1, 1, c.hiddenSize),
                to: [batch, block - 1, c.hiddenSize])
        var x = concatenated(
            [anchors.reshaped(batch, 1, c.hiddenSize).asType(dtype), masks], axis: 1)
        var residual = x
        var h = rmsNormFused(x, layers[0].inputNorm.weight)
        let offsets = MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        for (index, layer) in layers.enumerated() {
            if index > 0 { (h, residual) = addNorm(x, residual, layer.inputNorm.weight) }
            let context = contexts[index]
            let isTrim = index == layers.count - 1 && trimActive != nil
            let qRows = isTrim ? trimActive! : block
            let (q, k, v) = projectQKV(
                layer: index, h, hTrim: isTrim ? h[0..., 1 ... qRows, 0...] : nil,
                qOffset: isTrim ? 1 : 0, positions: positions, offsets: offsets)
            let keys = concatenated([context.keys, k], axis: 2)
            let values = concatenated([context.values, v], axis: 2)
            let mask =
                (isTrim && context.mask?.ndim == 4 && context.mask?.dim(2) == block)
                ? context.mask![0..., 0..., 1 ... qRows, 0...] : context.mask
            let output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: scale, mask: mask)
            let attended = projectO(
                layer: index, output.transposed(0, 2, 1, 3).reshaped(batch, qRows, -1))
            let resCur = isTrim ? residual[0..., 1 ... qRows, 0...] : residual
            (h, residual) = addNorm(attended, resCur, layer.postAttentionNorm.weight)
            x = forwardMLP(layer: index, h)
        }
        let out = addNorm(x, residual, norm.weight).0
        return (trimActive == nil && activeDepth != nil) ? out[0..., 1 ... activeDepth!, 0...] : out
    }

    /// Zero-copy `B = 1` block forward reading directly from pre-allocated contiguous context
    /// K/V buffers via fused FlashDecoding. Supports `activeDepth` final-layer row trim.
    func blockHiddenContiguous(
        anchor: MLXArray, position: Int,
        contexts: [(keys: MLXArray, values: MLXArray, startSlot: Int, ctxLen: Int)],
        activeDepth: Int? = nil
    ) -> MLXArray {
        let c = configuration
        let block = c.blockSize
        precondition(activeDepth == nil || (1 ..< block).contains(activeDepth!))
        let canFusedSDPA =
            Self.fusedKernelsEnabled && dtype == .bfloat16 && block == 8 && c.headDim == 128
            && c.numAttentionHeads % c.numKeyValueHeads == 0
        guard canFusedSDPA else {
            let sliced = contexts.map { ctx -> (keys: MLXArray, values: MLXArray, mask: MLXArray?) in
                let endSlot = ctx.startSlot + ctx.ctxLen
                return (
                    keys: ctx.keys[0..., 0..., ctx.startSlot ..< endSlot, 0...],
                    values: ctx.values[0..., 0..., ctx.startSlot ..< endSlot, 0...],
                    mask: nil
                )
            }
            return blockHidden(
                anchors: anchor, positions: [position], contexts: sliced, activeDepth: activeDepth)
        }
        let trimActive =
            Self.lastLayerTrimEnabled
            ? activeDepth.flatMap { ($0 >= 1 && $0 < block - 1) ? $0 : nil } : nil
        let gqa = c.numAttentionHeads / c.numKeyValueHeads
        let masks =
            maskBlock
            ?? broadcast(
                maskEmbedding.reshaped(1, 1, c.hiddenSize), to: [1, block - 1, c.hiddenSize])
        var x = concatenated([anchor.reshaped(1, 1, c.hiddenSize).asType(dtype), masks], axis: 1)
        var residual = x
        var h = rmsNormFused(x, layers[0].inputNorm.weight)
        let offsets = MLXArray([Int32(position)])
        for (index, layer) in layers.enumerated() {
            if index > 0 { (h, residual) = addNorm(x, residual, layer.inputNorm.weight) }
            let ctx = contexts[index]
            let meta = MLXArray([Int32(ctx.startSlot), Int32(ctx.ctxLen)])
            let isTrim = index == layers.count - 1 && trimActive != nil
            let qRows = isTrim ? trimActive! : block
            let sk = isTrim ? 8 : 4
            let (q, k, v) = projectQKV(
                layer: index, h, hTrim: isTrim ? h[0..., 1 ... qRows, 0...] : nil,
                qOffset: isTrim ? 1 : 0, positions: [position], offsets: offsets)
            let part =
                isTrim
                ? Self.sdpaPartTrimKernel(
                    [q, ctx.keys, ctx.values, k, v, meta],
                    template: [("GQA", gqa), ("SPLIT_K", sk), ("Q_ROWS", qRows), ("K_BLOCK", block)],
                    grid: (c.numKeyValueHeads * sk * gqa * 32, 1, 1),
                    threadGroup: (gqa * 32, 1, 1),
                    outputShapes: [
                        [c.numAttentionHeads, sk, qRows, c.headDim],
                        [c.numAttentionHeads, sk, qRows],
                        [c.numAttentionHeads, sk, qRows],
                    ],
                    outputDTypes: [.float32, .float32, .float32])
                : Self.sdpaPartKernel(
                    [q, ctx.keys, ctx.values, k, v, meta],
                    template: [("GQA", gqa), ("SPLIT_K", sk)],
                    grid: (c.numKeyValueHeads * sk * gqa * 32, 1, 1),
                    threadGroup: (gqa * 32, 1, 1),
                    outputShapes: [
                        [c.numAttentionHeads, sk, block, c.headDim],
                        [c.numAttentionHeads, sk, block],
                        [c.numAttentionHeads, sk, block],
                    ],
                    outputDTypes: [.float32, .float32, .float32])
            let mergeTotal = qRows * c.numAttentionHeads * c.headDim
            let attendedFlat = Self.sdpaMergeKernel(
                part,
                template: [("QH", c.numAttentionHeads), ("SPLIT_K", sk)],
                grid: ((mergeTotal + 127) / 128 * 128, 1, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[1, qRows, c.numAttentionHeads * c.headDim]],
                outputDTypes: [.bfloat16])[0]
            let attended = projectO(layer: index, attendedFlat)
            let resCur = isTrim ? residual[0..., 1 ... qRows, 0...] : residual
            (h, residual) = addNorm(attended, resCur, layer.postAttentionNorm.weight)
            x = forwardMLP(layer: index, h)
        }
        let out = addNorm(x, residual, norm.weight).0
        return (trimActive == nil && activeDepth != nil) ? out[0..., 1 ... activeDepth!, 0...] : out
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
        let context: MLXArray
        if let rowW = rnnRowWeight, let featW = rnnFeatWeight {
            let featTerm = (rnnBias! + matmul(markovFeatures.asType(.float32), featW))
                .expandedDimensions(axis: 1)
            context = featTerm + matmul(rows.asType(.float32), rowW)
        } else {
            let f = broadcast(
                markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
            let inputs = concatenated([rows, f], axis: -1).asType(.float32)
            context = rnnBias! + matmul(inputs, rnnContextWeight!)
        }
        if let certified = head.certified, flat.dtype == .bfloat16,
            batch * steps <= Inkling2DSparkCertifiedUnembed.rowLimit,
            certified.head.columns == hidden, certified.head.rows == head.unembedding.dim(0)
        {
            // Exact certified path: one int6 proxy read bounds every mask row's base logits.
            let bounds = certified.head.proxyBounds(
                flat, proxy: .int6, envelope: certified.identity)
            return .init(
                baseLogits: nil, context: context, rows: rows,
                lower: bounds.lower.reshaped(batch, steps, -1),
                upper: bounds.upper.reshaped(batch, steps, -1))
        }
        if Self.approxBaseEnabled, let approx = head.approxBaseHead, flat.dtype == .bfloat16,
            approx.columns == hidden, approx.rows == head.unembedding.dim(0)
        {
            // Fast approximate path: single-pass int6/int8 read over shared codes6/codes8 (zero extra weights).
            let base = approx.approximateBaseLogits(flat, bits: Self.dsparkBaseBits)
                .reshaped(batch, steps, -1)
            return .init(baseLogits: base, context: context)
        }
        let base = Self.baseProduct(flat, head.unembedding).reshaped(batch, steps, -1)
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
        let batch = state.dim(0)
        if Self.fusedKernelsEnabled, r == 256, state.dtype == .bfloat16, dtype == .bfloat16,
            markovHead.tokenEmbedding.weight.dtype == .bfloat16, context.dtype == .float32,
            let rnnStateW = rnnStateWeight
        {
            let prev = previous.reshaped(batch).asType(.int32)
            let out = Self.markovGruKernel(
                [state, prev, context, markovHead.tokenEmbedding.weight, rnnStateW],
                template: [("R", r)],
                grid: (batch * r, 1, 1), threadGroup: (r, 1, 1),
                outputShapes: [[batch, r], [batch, r]],
                outputDTypes: [.bfloat16, .bfloat16])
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

    /// Softcapped draft logits over the unpadded vocabulary [B, vocabulary].
    func draftLogits(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let c = configuration
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
        var logits = (base + bias).asType(.float32)
        if c.finalLogitSoftcapping > 0 {
            let cap = c.finalLogitSoftcapping
            logits = tanh(logits / cap) * cap
        }
        return logits.asType(dtype)[0..., 0 ..< c.vocabularySize]
    }

    /// Greedy draft ids [B] int32.
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let c = configuration
        if Self.fusedKernelsEnabled, c.markovRank == 256,
            base.dtype == .bfloat16, latent.dtype == .bfloat16, head.foldBias.dtype == .bfloat16
        {
            let batch = base.dim(0)
            let nPad = base.dim(1)
            let groups = 512
            let bits: Int
            let wInput: MLXArray
            let sInput: MLXArray
            let bInput: MLXArray
            if let wq = head.foldWeightQ, let sq = head.foldScalesQ, let bq = head.foldBiasesQ {
                bits = head.foldBits
                wInput = wq
                sInput = sq
                bInput = bq
            } else if head.foldWeight.dtype == .bfloat16 {
                bits = 16
                wInput = head.foldWeight
                sInput = head.foldBias
                bInput = head.foldBias
            } else {
                return argMax(draftLogits(base: base, latent: latent, head: head), axis: -1)
                    .asType(.int32)
            }
            let part = Self.foldArgmaxPartKernel(
                [base, latent, head.foldBias, wInput, sInput, bInput],
                template: [
                    ("V", c.vocabularySize), ("N_PAD", nPad), ("GROUPS", groups), ("BITS", bits),
                ],
                grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[batch * groups], [batch * groups]],
                outputDTypes: [.float32, .uint32])
            return Self.foldArgmaxFinalKernel(
                part,
                template: [("GROUPS", groups)],
                grid: (batch * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[batch]], outputDTypes: [.int32])[0]
        }
        return argMax(draftLogits(base: base, latent: latent, head: head), axis: -1).asType(.int32)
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
