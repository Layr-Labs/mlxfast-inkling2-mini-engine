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
    /// Shortlist of vocabulary rows the approximate draft path scores (nil: full vocabulary).
    public var shortlist: Inkling2DSparkShortlist? = nil
    /// In-memory quantized `foldWeight` (group_size = 64, affine Q4/Q8) for the fused argmax kernel.
    let foldWeightQ: MLXArray?
    let foldScalesQ: MLXArray?
    let foldBiasesQ: MLXArray?
    let foldBits: Int

    public init(
        unembedding: MLXArray, foldWeight: MLXArray, foldBias: MLXArray,
        certified: Inkling2DSparkCertifiedUnembed? = nil,
        approxBaseHead: Inkling2CertifiedHead? = nil,
        shortlist: Inkling2DSparkShortlist? = nil
    ) {
        self.unembedding = unembedding
        self.foldWeight = foldWeight
        self.foldBias = foldBias
        self.certified = certified
        self.approxBaseHead = approxBaseHead
        self.shortlist = shortlist
        self.foldWeightQ = nil
        self.foldScalesQ = nil
        self.foldBiasesQ = nil
        self.foldBits = 16
    }

    init(
        unembedding: MLXArray, foldWeight: MLXArray, foldBias: MLXArray,
        certified: Inkling2DSparkCertifiedUnembed? = nil,
        approxBaseHead: Inkling2CertifiedHead? = nil,
        shortlist: Inkling2DSparkShortlist? = nil,
        foldWeightQ: MLXArray?, foldScalesQ: MLXArray?, foldBiasesQ: MLXArray?, foldBits: Int
    ) {
        self.unembedding = unembedding
        self.foldWeight = foldWeight
        self.foldBias = foldBias
        self.certified = certified
        self.approxBaseHead = approxBaseHead
        self.shortlist = shortlist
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
    /// Shortlist path: [B, S, M] bf16 approximate base logits of the listed rows.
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
    private var fuseAlphaRows: [MLXArray] = []
    private(set) var ropeFrequencies: MLXArray?
    private var rnnStateWeight: MLXArray?
    private var rnnStateWeightBF16: MLXArray?
    private var rnnContextWeight: MLXArray?
    private var rnnContextWeightBF16: MLXArray?
    private var rnnRowWeight: MLXArray?
    private var rnnFeatWeight: MLXArray?
    private var rnnBias: MLXArray?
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
    /// Quantization bit-width for `foldWeight` (`INKLING2_DSPARK_FOLD_BITS`: 4, 8, or 16; default 4).
    static let dsparkFoldBits: Int = parseBitsEnv("INKLING2_DSPARK_FOLD_BITS", default: 4)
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
    /// Exact BF16 top-K refinement count for approximate DSpark draft argmax
    /// (`INKLING2_DSPARK_TOPK_REFINE`: 0 = off, default 32, max 64).
    static let topKRefine: Int = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_DSPARK_TOPK_REFINE"]
        else { return 32 }
        if ["false", "off", "no"].contains(raw.lowercased()) { return 0 }
        guard let v = Int(raw) else { return 32 }
        return max(0, min(v, 64))
    }()
    /// Enable custom fused Metal kernels for DSpark (`INKLING2_DSPARK_FUSED_KERNELS`, default ON).
    static let fusedKernelsEnabled: Bool = boolEnvDefaultOn("INKLING2_DSPARK_FUSED_KERNELS")
    /// Trim final-layer Q, SDPA, O, MLP, and final norm to `1 ... activeDepth` (`DARKBLOOM_INKLING2_DSPARK_LAST_TRIM`, default ON).
    static let lastLayerTrimEnabled: Bool = boolEnvDefaultOn("DARKBLOOM_INKLING2_DSPARK_LAST_TRIM")

    // MARK: Custom Metal kernels

    private struct LaunchKey: Hashable { let kind, a, b, c, d: Int }

    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count > 2048 { cache.removeAll() }
                let built = make(); cache[key] = built; return built
            }
        }
    }

    private static let launchCache = LaunchCache()
    @inline(__always)
    private static func runCached(
        _ kind: Int, _ a: Int, _ b: Int, _ c: Int, _ d: Int, _ inputs: [MLXArray],
        _ make: () -> MLXFast.MLXFastKernel.Launch
    ) -> [MLXArray] { launchCache.launch(LaunchKey(kind: kind, a: a, b: b, c: c, d: d), make)(inputs) }

    private static let metalHeader = """
        #include <metal_simdgroup_matrix>
        static inline __attribute__((always_inline)) void dspark_u4_bf16(
            uint4 u, thread float4& lo, thread float4& hi) {
            lo = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
            hi = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                        as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u));
        }
        static inline __attribute__((always_inline)) uint dspark_pack2(float a, float b) {
            return uint(as_type<ushort>(static_cast<bfloat16_t>(a)))
                | (uint(as_type<ushort>(static_cast<bfloat16_t>(b))) << 16);
        }
        static inline __attribute__((always_inline)) uint4 dspark_pack8(float4 a, float4 b) {
            return uint4(dspark_pack2(a.x, a.y), dspark_pack2(a.z, a.w),
                         dspark_pack2(b.x, b.y), dspark_pack2(b.z, b.w));
        }
        static inline __attribute__((always_inline)) float dspark_inv_rms(
            float ss, uint sg, uint lane, int D, float eps, threadgroup float* smem) {
            ss = simd_sum(ss);
            if (lane == 0u) smem[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return smem[0];
        }
        static inline __attribute__((always_inline)) void dspark_write_norm(
            uint idx, const device uint4* w4, device uint4* out4, float4 a0, float4 a1, float inv) {
            float4 w0, w1;
            dspark_u4_bf16(w4[idx], w0, w1);
            out4[idx] = dspark_pack8(a0 * inv * w0, a1 * inv * w1);
        }
        static inline __attribute__((always_inline)) bool dspark_better(
            float av, uint ai, float bv, uint bi) {
            if (ai == 0xFFFFFFFFu || isnan(av)) return false;
            if (bi == 0xFFFFFFFFu || isnan(bv)) return true;
            return (av > bv) || (av == bv && ai < bi);
        }
        """ + "\n"

    /// Fused `M = 1...8` affine Q4/Q8 (`group_size = 64`) GEMM using hardware 8x8 bfloat MMAs
    /// with coalesced 64-bit/128-bit group weight loads, zero-TG-memory `SK == 1` register epilogue,
    /// and optional fused SwiGLU (`SILU_MUL = true`, interleaved `[gate; up]` rows).
    private static let q4GemmKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q4_gemm",
        inputNames: ["x", "wq", "scales", "biases"],
        outputNames: ["out"],
        source: """
        const int M = int(x_shape[0]);
        const uint lane = thread_index_in_simdgroup;
        const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
        const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8;
        const int valid = nb < N ? min(8, N - nb) : 0;
        threadgroup float buf[SK > 1 ? SK * NSG * 64 : 1];
        threadgroup float* mine = buf + (ks * NSG + ns) * 64;
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint q = uint(fn >> 1), lane0 = lane & ~9u, sh = uint(fm & 1) * 16u;
        const uint xo0 = uint(min(fn, M - 1)) * uint(K), xo1 = uint(min(fn + 1, M - 1)) * uint(K);
        if (valid > 0) {
            const int row = nb + min(fm, valid - 1);
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int g = ks; g < K / 64; g += SK) {
                const float sc = float(scales[size_t(row) * (K / 64) + g]);
                const float bi = float(biases[size_t(row) * (K / 64) + g]);
                uint2 w64 = uint2(0u);
                uint4 w128 = uint4(0u);
                if constexpr (BITS == 4) w64 = ((const device uint2*)wq)[size_t(row) * (K / 16) + g * 4 + int(q)];
                else w128 = ((const device uint4*)wq)[size_t(row) * (K / 16) + g * 4 + int(q)];
                #pragma unroll
                for (int half_ = 0; half_ < 2; half_++) {
                    const uint src = lane0 | (half_ ? ((q >= 2u) ? 9u : 8u) : ((q >= 2u) ? 1u : 0u));
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                    if constexpr (BITS == 4) {
                        const uint wLo = simd_shuffle(w64.x, src), wHi = simd_shuffle(w64.y, src);
                        const uint w = (q & 1u) ? wHi : wLo;
                        A0.thread_elements()[0] = static_cast<T>(fma(sc, float(w & 0xFu), bi));
                        A0.thread_elements()[1] = static_cast<T>(fma(sc, float((w >> 4) & 0xFu), bi));
                        A1.thread_elements()[0] = static_cast<T>(fma(sc, float((w >> 8) & 0xFu), bi));
                        A1.thread_elements()[1] = static_cast<T>(fma(sc, float((w >> 12) & 0xFu), bi));
                        A2.thread_elements()[0] = static_cast<T>(fma(sc, float((w >> 16) & 0xFu), bi));
                        A2.thread_elements()[1] = static_cast<T>(fma(sc, float((w >> 20) & 0xFu), bi));
                        A3.thread_elements()[0] = static_cast<T>(fma(sc, float((w >> 24) & 0xFu), bi));
                        A3.thread_elements()[1] = static_cast<T>(fma(sc, float((w >> 28) & 0xFu), bi));
                    } else {
                        const uint wx0 = simd_shuffle(w128.x, src), wx1 = simd_shuffle(w128.y, src);
                        const uint wx2 = simd_shuffle(w128.z, src), wx3 = simd_shuffle(w128.w, src);
                        const uchar4 c0 = as_type<uchar4>((q & 1u) ? wx2 : wx0);
                        const uchar4 c1 = as_type<uchar4>((q & 1u) ? wx3 : wx1);
                        A0.thread_elements()[0] = static_cast<T>(fma(sc, float(c0.x), bi));
                        A0.thread_elements()[1] = static_cast<T>(fma(sc, float(c0.y), bi));
                        A1.thread_elements()[0] = static_cast<T>(fma(sc, float(c0.z), bi));
                        A1.thread_elements()[1] = static_cast<T>(fma(sc, float(c0.w), bi));
                        A2.thread_elements()[0] = static_cast<T>(fma(sc, float(c1.x), bi));
                        A2.thread_elements()[1] = static_cast<T>(fma(sc, float(c1.y), bi));
                        A3.thread_elements()[0] = static_cast<T>(fma(sc, float(c1.z), bi));
                        A3.thread_elements()[1] = static_cast<T>(fma(sc, float(c1.w), bi));
                    }
                    const int kx = (g * 2 + half_) * 32 + (fm / 2) * 8;
                    const uint4 u = *((const device uint4*)(x + xo0 + kx));
                    const uint4 v = *((const device uint4*)(x + xo1 + kx));
                    B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh)); B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
                    B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh)); B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
                    B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh)); B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
                    B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh)); B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
                    simdgroup_multiply_accumulate(acc, A0, B0, acc);
                    simdgroup_multiply_accumulate(acc, A1, B1, acc);
                    simdgroup_multiply_accumulate(acc, A2, B2, acc);
                    simdgroup_multiply_accumulate(acc, A3, B3, acc);
                }
            }
            if constexpr (SK == 1) {
                const float v0 = acc.thread_elements()[0], v1 = acc.thread_elements()[1];
                if constexpr (SILU_MUL) {
                    const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
                    if ((fm & 1) == 0 && fm + 1 < valid) {
                        const int oc = (nb + fm) >> 1;
                        if (fn < M) out[size_t(fn) * (N / 2) + oc] = static_cast<T>((v0 / (1.0f + exp(-v0))) * u0);
                        if (fn + 1 < M) out[size_t(fn + 1) * (N / 2) + oc] = static_cast<T>((v1 / (1.0f + exp(-v1))) * u1);
                    }
                } else if (fm < valid) {
                    const int orow = nb + fm;
                    if (fn < M) out[size_t(fn) * N + orow] = static_cast<T>(v0);
                    if (fn + 1 < M) out[size_t(fn + 1) * N + orow] = static_cast<T>(v1);
                }
            } else { simdgroup_store(acc, mine, 8); }
        }
        if constexpr (SK > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (SILU_MUL) {
                for (int e = int(thread_index_in_threadgroup); e < NSG * 32; e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7, p = (e >> 3) & 3, sn = e >> 5;
                    const int oc = int(threadgroup_position_in_grid.x) * 4 * NSG + sn * 4 + p;
                    if (c >= M || oc >= (N / 2)) continue;
                    const int atG = (2 * p) * 8 + c, atU = (2 * p + 1) * 8 + c;
                    float gv = buf[sn * 64 + atG], uv = buf[sn * 64 + atU];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) { gv += buf[(s * NSG + sn) * 64 + atG]; uv += buf[(s * NSG + sn) * 64 + atU]; }
                    out[size_t(c) * (N / 2) + oc] = static_cast<T>((gv / (1.0f + exp(-gv))) * uv);
                }
            } else {
                for (int e = int(thread_index_in_threadgroup); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7, nl = (e >> 3) & 7, sn = e >> 6;
                    const int orow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                    if (c >= M || orow >= N) continue;
                    const int at = nl * 8 + c;
                    float val = buf[sn * 64 + at];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) val += buf[(s * NSG + sn) * 64 + at];
                    out[size_t(c) * N + orow] = static_cast<T>(val);
                }
            }
        }
        """,
        header: metalHeader)

    /// Fused `sum = fp32(residual) + fp32(x)`, optional `newResidual = bf16(sum)` (`WRITE_SUM`),
    /// `normed = bf16(rmsNorm(sum, weight, eps))`. Vectorized 128-bit (D % 8 == 0, D <= 4096).
    private static let addNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_norm",
        inputNames: ["x", "residual", "weight"],
        outputNames: ["normed", "newResidual"],
        source: """
        constexpr uint D8 = uint(D / 8);
        const uint tid = thread_index_in_threadgroup;
        const size_t base8 = size_t(threadgroup_position_in_grid.x) * D8;
        const device uint4* x4 = (const device uint4*)x + base8;
        const device uint4* r4 = (const device uint4*)residual + base8;
        const device uint4* w4 = (const device uint4*)weight;
        device uint4* no4 = (device uint4*)normed + base8;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
        float ss = 0.0f;
        if (tid < D8) {
            float4 x0, x1, r0, r1;
            dspark_u4_bf16(x4[tid], x0, x1); dspark_u4_bf16(r4[tid], r0, r1);
            a0 = r0 + x0; a1 = r1 + x1;
            if constexpr (WRITE_SUM) { ((device uint4*)newResidual + base8)[tid] = dspark_pack8(a0, a1); }
            ss += dot(a0, a0) + dot(a1, a1);
        }
        if (tid + 256u < D8) {
            const uint i1 = tid + 256u;
            float4 x0, x1, r0, r1;
            dspark_u4_bf16(x4[i1], x0, x1); dspark_u4_bf16(r4[i1], r0, r1);
            b0 = r0 + x0; b1 = r1 + x1;
            if constexpr (WRITE_SUM) { ((device uint4*)newResidual + base8)[i1] = dspark_pack8(b0, b1); }
            ss += dot(b0, b0) + dot(b1, b1);
        }
        threadgroup float smem[8];
        const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
        if (tid < D8) dspark_write_norm(tid, w4, no4, a0, a1, inv);
        if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, no4, b0, b1, inv);
        """,
        header: metalHeader)

    /// Fused block init (`[anchor, maskEmbed x (BLOCK-1)]` -> `residual` + layer-0 RMSNorm `normed`).
    /// Vectorized 128-bit (`D % 8 == 0, D <= 4096`), eliminates `concatenated` launch and `maskBlock`.
    private static let initBlockNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_init_block_norm",
        inputNames: ["anchor", "maskEmbed", "weight"],
        outputNames: ["normed", "residual"],
        source: """
        constexpr uint D8 = uint(D / 8);
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
        const uint b = r / uint(BLOCK), pos = r % uint(BLOCK);
        const device uint4* s4 = (pos == 0u)
            ? ((const device uint4*)anchor + size_t(b) * D8) : (const device uint4*)maskEmbed;
        const device uint4* w4 = (const device uint4*)weight;
        device uint4* r4 = (device uint4*)residual + size_t(r) * D8;
        device uint4* n4 = (device uint4*)normed + size_t(r) * D8;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
        float ss = 0.0f;
        if (tid < D8) {
            const uint4 u = s4[tid]; r4[tid] = u;
            dspark_u4_bf16(u, a0, a1); ss += dot(a0, a0) + dot(a1, a1);
        }
        if (tid + 256u < D8) {
            const uint i1 = tid + 256u;
            const uint4 u = s4[i1]; r4[i1] = u;
            dspark_u4_bf16(u, b0, b1); ss += dot(b0, b0) + dot(b1, b1);
        }
        threadgroup float smem[8];
        const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
        if (tid < D8) dspark_write_norm(tid, w4, n4, a0, a1, inv);
        if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, n4, b0, b1, inv);
        """,
        header: metalHeader)

    /// Fused `mixFeatures`: alpha-weighted sum of `F` target feature taps + FP32 RMSNorm -> bf16.
    private static let mixFeaturesKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_features",
        inputNames: ["features", "alphaRow", "weight"],
        outputNames: ["out"],
        source: """
        constexpr uint D8 = uint(D / 8);
        const uint row = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
        const device uint4* f4 = (const device uint4*)features + size_t(row) * uint(F) * D8;
        const device uint4* w4 = (const device uint4*)weight;
        device uint4* o4 = (device uint4*)out + size_t(row) * D8;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
        float ss = 0.0f;
        if (tid < D8) {
            for (int tap = 0; tap < F; tap++) {
                float4 f0, f1; dspark_u4_bf16(f4[size_t(tap) * D8 + tid], f0, f1);
                const float4 al = float4(alphaRow[tap]);
                a0 = fma(f0, al, a0); a1 = fma(f1, al, a1);
            }
            ss += dot(a0, a0) + dot(a1, a1);
        }
        if (tid + 256u < D8) {
            const uint i1 = tid + 256u;
            for (int tap = 0; tap < F; tap++) {
                float4 f0, f1; dspark_u4_bf16(f4[size_t(tap) * D8 + i1], f0, f1);
                const float4 al = float4(alphaRow[tap]);
                b0 = fma(f0, al, b0); b1 = fma(f1, al, b1);
            }
            ss += dot(b0, b0) + dot(b1, b1);
        }
        threadgroup float smem[8];
        const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
        if (tid < D8) dspark_write_norm(tid, w4, o4, a0, a1, inv);
        if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, o4, b0, b1, inv);
        """,
        header: metalHeader)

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

    /// Fused FlashDecoding Stage 1 (`B = 1`, `BLOCK = 8`, `D = 128`): zero-alloca / zero-spill
    /// (streams L1-resident Q, bf16 `tgV`/`tgP` for 2x MMA throughput & < 11 KB TG mem, scalar `o0..o15`).
    private static let sdpaPartKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_part",
        inputNames: ["q", "ctxK", "ctxV", "blkK", "blkV", "meta"],
        outputNames: ["pOut", "pMax", "pSum"],
        source: """
        constexpr int D = 128, BLOCK = 8, BK = 16;
        const uint tg = threadgroup_position_in_grid.x;
        const uint kvh = tg / uint(SPLIT_K), sp = tg % uint(SPLIT_K);
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
        const uint qh = kvh * uint(GQA) + sg;
        const int cap = int(ctxK_shape[2]), startSlot = meta[0], ctxLen = meta[1];
        const int totalT = ctxLen + BLOCK, chunk = (totalT + SPLIT_K - 1) / SPLIT_K;
        const int tStart = int(sp) * chunk, tEnd = min(totalT, tStart + chunk);
        const float scale = rsqrt(float(D));
        const int fm = ((int(lane) / 4) & 4) + ((int(lane) / 2) % 4);
        threadgroup bfloat16_t tgK[BK * D], tgV[BK * D], tgP[GQA * BLOCK * BK];
        threadgroup float tgS[GQA * BLOCK * BK], tgM[GQA * BLOCK], tgL[GQA * BLOCK], tgAlpha[GQA * BLOCK];
        if (lane < uint(BLOCK)) { tgM[sg * BLOCK + lane] = -INFINITY; tgL[sg * BLOCK + lane] = 0.0f; }
        const device bfloat16_t* qPtr = q + size_t(qh) * BLOCK * D;
        #define OINIT(k) simdgroup_float8x8 o##k = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        OINIT(0) OINIT(1) OINIT(2) OINIT(3) OINIT(4) OINIT(5) OINIT(6) OINIT(7)
        OINIT(8) OINIT(9) OINIT(10) OINIT(11) OINIT(12) OINIT(13) OINIT(14) OINIT(15)
        #undef OINIT
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device bfloat16_t* ctxKHead = ctxK + size_t(kvh) * cap * D;
        const device bfloat16_t* ctxVHead = ctxV + size_t(kvh) * cap * D;
        const device bfloat16_t* blkKHead = blkK + size_t(kvh) * BLOCK * D;
        const device bfloat16_t* blkVHead = blkV + size_t(kvh) * BLOCK * D;
        threadgroup float* myS = tgS + sg * BLOCK * BK;
        threadgroup bfloat16_t* myP = tgP + sg * BLOCK * BK;
        for (int t0 = tStart; t0 < tEnd; t0 += BK) {
            const int tileLen = min(BK, tEnd - t0);
            for (int idx = int(tid); idx < BK * (D / 8); idx += GQA * 32) {
                const int tk = idx >> 4, d8 = (idx & 15) << 3, t = t0 + tk;
                if (t < tEnd) {
                    const bool inCtx = t < ctxLen;
                    const size_t off = (inCtx ? size_t(startSlot + t) : size_t(t - ctxLen)) * D + d8;
                    *((threadgroup uint4*)(tgK + tk * D + d8)) = *((const device uint4*)((inCtx ? ctxKHead : blkKHead) + off));
                    *((threadgroup uint4*)(tgV + tk * D + d8)) = *((const device uint4*)((inCtx ? ctxVHead : blkVHead) + off));
                } else {
                    *((threadgroup uint4*)(tgK + tk * D + d8)) = uint4(0u);
                    *((threadgroup uint4*)(tgV + tk * D + d8)) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int c = 0; c < 16; c++) {
                simdgroup_matrix<bfloat16_t, 8, 8> qm, k0, k1;
                simdgroup_load(qm, qPtr + c * 8, D);
                simdgroup_load(k0, tgK + c * 8, D, ulong2(0, 0), true);
                simdgroup_load(k1, tgK + 8 * D + c * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qm, k0, s0);
                simdgroup_multiply_accumulate(s1, qm, k1, s1);
            }
            simdgroup_store(s0, myS, BK); simdgroup_store(s1, myS + 8, BK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint row = lane >> 2;
            const int c0 = int((lane & 3u) << 2);
            const float sv0 = (c0 + 0 < tileLen) ? (myS[row * BK + c0 + 0] * scale) : -INFINITY;
            const float sv1 = (c0 + 1 < tileLen) ? (myS[row * BK + c0 + 1] * scale) : -INFINITY;
            const float sv2 = (c0 + 2 < tileLen) ? (myS[row * BK + c0 + 2] * scale) : -INFINITY;
            const float sv3 = (c0 + 3 < tileLen) ? (myS[row * BK + c0 + 3] * scale) : -INFINITY;
            float rmax = max(max(sv0, sv1), max(sv2, sv3));
            rmax = max(rmax, simd_shuffle_xor(rmax, 1)); rmax = max(rmax, simd_shuffle_xor(rmax, 2));
            const float mOld = tgM[sg * BLOCK + row], mNew = max(mOld, rmax);
            const float alpha = (mOld == -INFINITY || !isfinite(mNew)) ? 0.0f : exp(mOld - mNew);
            const bool okM = isfinite(mNew);
            const float pv0 = (c0 + 0 < tileLen && okM) ? exp(sv0 - mNew) : 0.0f;
            const float pv1 = (c0 + 1 < tileLen && okM) ? exp(sv1 - mNew) : 0.0f;
            const float pv2 = (c0 + 2 < tileLen && okM) ? exp(sv2 - mNew) : 0.0f;
            const float pv3 = (c0 + 3 < tileLen && okM) ? exp(sv3 - mNew) : 0.0f;
            myP[row * BK + c0 + 0] = static_cast<bfloat16_t>(pv0); myP[row * BK + c0 + 1] = static_cast<bfloat16_t>(pv1);
            myP[row * BK + c0 + 2] = static_cast<bfloat16_t>(pv2); myP[row * BK + c0 + 3] = static_cast<bfloat16_t>(pv3);
            float rsum = (pv0 + pv1) + (pv2 + pv3);
            rsum += simd_shuffle_xor(rsum, 1); rsum += simd_shuffle_xor(rsum, 2);
            if ((lane & 3u) == 0u) {
                tgM[sg * BLOCK + row] = mNew; tgL[sg * BLOCK + row] = tgL[sg * BLOCK + row] * alpha + rsum;
                tgAlpha[sg * BLOCK + row] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float aL = tgAlpha[sg * BLOCK + fm];
            simdgroup_matrix<bfloat16_t, 8, 8> p0, p1, v0, v1;
            simdgroup_load(p0, myP, BK); simdgroup_load(p1, myP + 8, BK);
            #define SACC(oi, ci) oi.thread_elements()[0] *= aL; oi.thread_elements()[1] *= aL; \
                simdgroup_load(v0, tgV + (ci) * 8, D); simdgroup_load(v1, tgV + 8 * D + (ci) * 8, D); \
                simdgroup_multiply_accumulate(oi, p0, v0, oi); simdgroup_multiply_accumulate(oi, p1, v1, oi);
            SACC(o0,0) SACC(o1,1) SACC(o2,2) SACC(o3,3) SACC(o4,4) SACC(o5,5) SACC(o6,6) SACC(o7,7)
            SACC(o8,8) SACC(o9,9) SACC(o10,10) SACC(o11,11) SACC(o12,12) SACC(o13,13) SACC(o14,14) SACC(o15,15)
            #undef SACC
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float* oDst = pOut + size_t(qh * uint(SPLIT_K) + sp) * BLOCK * D;
        #define OST(oi, ci) simdgroup_store(oi, oDst + (ci) * 8, D);
        OST(o0,0) OST(o1,1) OST(o2,2) OST(o3,3) OST(o4,4) OST(o5,5) OST(o6,6) OST(o7,7)
        OST(o8,8) OST(o9,9) OST(o10,10) OST(o11,11) OST(o12,12) OST(o13,13) OST(o14,14) OST(o15,15)
        #undef OST
        if (lane < uint(BLOCK)) {
            const size_t sIdx = size_t(qh * uint(SPLIT_K) + sp) * BLOCK + lane;
            pMax[sIdx] = tgM[sg * BLOCK + lane]; pSum[sIdx] = tgL[sg * BLOCK + lane];
        }
        """,
        header: metalHeader)

    /// Zero-threadgroup-memory, zero-alloca SIMD FlashDecoding Stage 1 for trimmed final-layer
    /// attention: attends `Q_ROWS` (`1 ... 7`) queries against contiguous `ctxK/ctxV` + `K_BLOCK = 8`.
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
        #define TRIM_DECL(k) \
            float4 q##k = float4(0.0f), o##k = float4(0.0f); \
            float m##k = -INFINITY, l##k = 0.0f; \
            if constexpr (Q_ROWS > k) { \
                const uint2 qu = *((const device uint2*)(qHead + size_t(k) * uint(D))); \
                q##k = float4(as_type<float>(qu.x << 16), as_type<float>(qu.x & 0xFFFF0000u), \
                              as_type<float>(qu.y << 16), as_type<float>(qu.y & 0xFFFF0000u)) * scale; \
            }
        TRIM_DECL(0) TRIM_DECL(1) TRIM_DECL(2) TRIM_DECL(3) TRIM_DECL(4) TRIM_DECL(5) TRIM_DECL(6)
        #undef TRIM_DECL
        const device bfloat16_t* ctxKHead = ctxK + size_t(kvh) * uint(cap) * uint(D) + d4;
        const device bfloat16_t* ctxVHead = ctxV + size_t(kvh) * uint(cap) * uint(D) + d4;
        const device bfloat16_t* blkKHead = blkK + size_t(kvh) * uint(K_BLOCK) * uint(D) + d4;
        const device bfloat16_t* blkVHead = blkV + size_t(kvh) * uint(K_BLOCK) * uint(D) + d4;
        #define TRIM_STEP(k) \
            if constexpr (Q_ROWS > k) { \
                const float score = simd_sum(dot(q##k, kv)); \
                if (isfinite(score)) { \
                    if (m##k == -INFINITY) { \
                        m##k = score; l##k = 1.0f; o##k = vv; \
                    } else if (score > m##k) { \
                        const float alpha = exp(m##k - score); \
                        m##k = score; \
                        l##k = fma(l##k, alpha, 1.0f); \
                        o##k = fma(o##k, float4(alpha), vv); \
                    } else { \
                        const float p = exp(score - m##k); \
                        l##k += p; \
                        o##k = fma(vv, float4(p), o##k); \
                    } \
                } \
            }
        for (int t = tStart; t < tEnd; t++) {
            const bool inCtx = t < ctxLen;
            const size_t off = (inCtx ? size_t(startSlot + t) : size_t(t - ctxLen)) * uint(D);
            const uint2 ku = *((const device uint2*)((inCtx ? ctxKHead : blkKHead) + off));
            const uint2 vu = *((const device uint2*)((inCtx ? ctxVHead : blkVHead) + off));
            const float4 kv = float4(as_type<float>(ku.x << 16), as_type<float>(ku.x & 0xFFFF0000u),
                                     as_type<float>(ku.y << 16), as_type<float>(ku.y & 0xFFFF0000u));
            const float4 vv = float4(as_type<float>(vu.x << 16), as_type<float>(vu.x & 0xFFFF0000u),
                                     as_type<float>(vu.y << 16), as_type<float>(vu.y & 0xFFFF0000u));
            TRIM_STEP(0) TRIM_STEP(1) TRIM_STEP(2) TRIM_STEP(3) TRIM_STEP(4) TRIM_STEP(5) TRIM_STEP(6)
        }
        #undef TRIM_STEP
        device float* oDst = pOut + size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS) * uint(D) + d4;
        const size_t sBase = size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS);
        #define TRIM_OUT(k) \
            if constexpr (Q_ROWS > k) { \
                *((device float4*)(oDst + size_t(k) * uint(D))) = o##k; \
                if (lane == 0u) { pMax[sBase + uint(k)] = m##k; pSum[sBase + uint(k)] = l##k; } \
            }
        TRIM_OUT(0) TRIM_OUT(1) TRIM_OUT(2) TRIM_OUT(3) TRIM_OUT(4) TRIM_OUT(5) TRIM_OUT(6)
        #undef TRIM_OUT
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

    /// Fused native-BF16 Markov context: `bias + feat @ featW^T + rows @ rowW^T` -> `[B, S, C]` fp32.
    private static let markovContextKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_context",
        inputNames: ["rows", "feat", "ctxW", "bias"],
        outputNames: ["out"],
        source: """
    constexpr uint H8 = uint(H / 8);
    const uint S = uint(rows_shape[1]), sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint tg = threadgroup_position_in_grid.x, tgsPerB = (uint(C) + 3u) >> 2;
    const uint b = tg / tgsPerB, c = (tg % tgsPerB) * 4u + sg;
    if (c >= uint(C)) return;
    const device uint4* rw4 = (const device uint4*)(ctxW + size_t(c) * uint(2 * H)), *fw4 = rw4 + H8;
    const device uint4* f4 = (const device uint4*)(feat + size_t(b) * uint(H));
    const device uint4* r4 = (const device uint4*)(rows + size_t(b) * S * uint(H));
    float fAcc = 0.0f;
    for (uint i = lane; i < H8; i += 32u) {
        float4 w0, w1, x0, x1;
        dspark_u4_bf16(fw4[i], w0, w1); dspark_u4_bf16(f4[i], x0, x1);
        fAcc += dot(w0, x0) + dot(w1, x1);
    }
    const float baseVal = bias[c] + simd_sum(fAcc);
    if (S == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        for (uint i = lane; i < H8; i += 32u) {
            float4 w0, w1, x0, x1;
            dspark_u4_bf16(rw4[i], w0, w1);
            dspark_u4_bf16(r4[i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
            dspark_u4_bf16(r4[H8 + i], x0, x1); a1 += dot(w0, x0) + dot(w1, x1);
        }
        const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1);
        if (lane == 0u) { const size_t ob = size_t(b) * 2u * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; }
    } else {
        for (uint s = 0u; s < S; s++) {
            float a0 = 0.0f;
            for (uint i = lane; i < H8; i += 32u) {
                float4 w0, w1, x0, x1;
                dspark_u4_bf16(rw4[i], w0, w1);
                dspark_u4_bf16(r4[size_t(s) * H8 + i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
            }
            const float v0 = baseVal + simd_sum(a0);
            if (lane == 0u) out[(size_t(b) * S + s) * uint(C) + c] = v0;
        }
    }
    """,
        header: metalHeader)

    /// Fused Markov GRU step: 64 TGs/batch (`4` sg/TG), 128-bit `uint4` loads over BF16 `[3R, 2R]`.
    private static let markovGruKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_gru",
        inputNames: ["state", "previous", "context", "tokenEmb", "rnnStateW"],
        outputNames: ["nextState", "latent"],
        source: """
    constexpr uint R8 = uint(R / 8), K8 = uint(2 * R / 8), TGS_PER_B = uint(R / 4);
    const uint tg = threadgroup_position_in_grid.x, b = tg / TGS_PER_B;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
    const uint c = (tg % TGS_PER_B) * 4u + sg;
    const int tok = previous[b];
    threadgroup float4 inp[2 * R / 4];
    if (tid < R8) {
        float4 a, d; dspark_u4_bf16(((const device uint4*)(state + size_t(b) * uint(R)))[tid], a, d);
        inp[2u * tid] = a; inp[2u * tid + 1u] = d;
    } else if (tid < K8) {
        const uint idx = tid - R8;
        float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[idx], a, d);
        inp[2u * tid] = a; inp[2u * tid + 1u] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* r0 = (const device uint4*)(rnnStateW + size_t(c) * uint(2 * R));
    const device uint4* r1 = (const device uint4*)(rnnStateW + size_t(c + uint(R)) * uint(2 * R));
    const device uint4* r2 = (const device uint4*)(rnnStateW + size_t(c + uint(2 * R)) * uint(2 * R));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const float4 x0 = inp[2u * i], x1 = inp[2u * i + 1u];
        float4 w0, w1;
        dspark_u4_bf16(r0[i], w0, w1); a0 += dot(x0, w0) + dot(x1, w1);
        dspark_u4_bf16(r1[i], w0, w1); a1 += dot(x0, w0) + dot(x1, w1);
        dspark_u4_bf16(r2[i], w0, w1); a2 += dot(x0, w0) + dot(x1, w1);
    }
    const size_t cb = size_t(b) * uint(3 * R) + c;
    const float acc0 = context[cb] + simd_sum(a0), acc1 = context[cb + uint(R)] + simd_sum(a1), acc2 = context[cb + uint(2 * R)] + simd_sum(a2);
    if (lane == 0u) {
        const float g_in = float(static_cast<bfloat16_t>(acc0)), y = 1.0f / (1.0f + exp(abs(g_in)));
        const float gate = float(static_cast<bfloat16_t>(g_in < 0.0f ? y : 1.0f - y));
        const float cand = float(static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc1)))));
        const float sold = float(state[size_t(b) * uint(R) + c]);
        nextState[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(gate * sold + (1.0f - gate) * cand);
        latent[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc2))));
    }
    """,
        header: metalHeader)

    /// Fused 64-TG `uint4` Markov GRU step with GPU-side cumulative-probability early-exit:
    /// skips all weight/embedding reads and writes nothing when `inProb[b] < gateParams[3]`.
    private static let markovGruEarlyKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_gru_early",
        inputNames: ["state", "previous", "context", "tokenEmb", "rnnStateW", "inProb", "gateParams"],
        outputNames: ["nextState", "latent"],
        source: """
    constexpr uint R8 = uint(R / 8), K8 = uint(2 * R / 8), TGS_PER_B = uint(R / 4);
    const uint tg = threadgroup_position_in_grid.x, b = tg / TGS_PER_B;
    if (inProb[b] < gateParams[3]) return;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
    const uint c = (tg % TGS_PER_B) * 4u + sg;
    const int tok = previous[b];
    threadgroup float4 inp[2 * R / 4];
    if (tid < R8) {
        float4 a, d; dspark_u4_bf16(((const device uint4*)(state + size_t(b) * uint(R)))[tid], a, d);
        inp[2u * tid] = a; inp[2u * tid + 1u] = d;
    } else if (tid < K8) {
        const uint idx = tid - R8;
        float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[idx], a, d);
        inp[2u * tid] = a; inp[2u * tid + 1u] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* r0 = (const device uint4*)(rnnStateW + size_t(c) * uint(2 * R));
    const device uint4* r1 = (const device uint4*)(rnnStateW + size_t(c + uint(R)) * uint(2 * R));
    const device uint4* r2 = (const device uint4*)(rnnStateW + size_t(c + uint(2 * R)) * uint(2 * R));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const float4 x0 = inp[2u * i], x1 = inp[2u * i + 1u];
        float4 w0, w1;
        dspark_u4_bf16(r0[i], w0, w1); a0 += dot(x0, w0) + dot(x1, w1);
        dspark_u4_bf16(r1[i], w0, w1); a1 += dot(x0, w0) + dot(x1, w1);
        dspark_u4_bf16(r2[i], w0, w1); a2 += dot(x0, w0) + dot(x1, w1);
    }
    const size_t cb = size_t(b) * uint(3 * R) + c;
    const float acc0 = context[cb] + simd_sum(a0), acc1 = context[cb + uint(R)] + simd_sum(a1), acc2 = context[cb + uint(2 * R)] + simd_sum(a2);
    if (lane == 0u) {
        const float g_in = float(static_cast<bfloat16_t>(acc0)), y = 1.0f / (1.0f + exp(abs(g_in)));
        const float gate = float(static_cast<bfloat16_t>(g_in < 0.0f ? y : 1.0f - y));
        const float cand = float(static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc1)))));
        const float sold = float(state[size_t(b) * uint(R) + c]);
        nextState[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(gate * sold + (1.0f - gate) * cand);
        latent[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc2))));
    }
    """,
        header: metalHeader)

    /// Fused Stage-1 Q4/Q8/BF16 `foldWeight` dot + `base` + `foldBias` + per-TG top-`OUT_PER_TG`
    /// over `0 ..< V` (`R = 256`, `group_size = 64`), `TM = 4`. When `OUT_PER_TG > 1` (exact top-K
    /// refinement), uses 4 KB-page strided quads (32 rows/TG/wave, spreading top-16K BPE tokens
    /// across all TGs) and per-SG top-2 -> per-TG top-4 distinct candidates.
    private static let foldArgmaxPartKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_part",
        inputNames: ["base", "latent", "foldBias", "foldW", "foldScales", "foldBiases"],
        outputNames: ["partVal", "partIdx"],
        source: """
        constexpr uint SG_PER_TG = 8u;
        const uint tg = threadgroup_position_in_grid.x, b = tg / uint(GROUPS), gIdx = tg % uint(GROUPS);
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
        float4 xv0, xv1;
        dspark_u4_bf16(*((const device uint4*)(latent + size_t(b) * 256u + lane * 8u)), xv0, xv1);
        const float xsum = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
        const float xs1 = xv0.y * (1.0f / 16.0f), xs2 = xv0.z * (1.0f / 256.0f), xs3 = xv0.w * (1.0f / 4096.0f);
        const float xs5 = xv1.y * (1.0f / 16.0f), xs6 = xv1.z * (1.0f / 256.0f), xs7 = xv1.w * (1.0f / 4096.0f);
        const uint grp = lane >> 3;
        float bestVal = -INFINITY, secVal = -INFINITY;
        uint bestIdx = 0xFFFFFFFFu, secIdx = 0xFFFFFFFFu;
        const uint totalQuads = (uint(V) + 3u) >> 2;
        uint qStart, qEnd, qStep;
        if constexpr (OUT_PER_TG > 1) {
            qStart = gIdx * SG_PER_TG + sg; qEnd = totalQuads; qStep = uint(GROUPS) * SG_PER_TG;
        } else {
            const uint quadsPerTg = (totalQuads + uint(GROUPS) - 1u) / uint(GROUPS);
            qStart = gIdx * quadsPerTg + sg; qEnd = min(totalQuads, (gIdx + 1u) * quadsPerTg); qStep = SG_PER_TG;
        }
        const device bfloat16_t* baseRow = base + size_t(b) * N_PAD;
        for (uint qIdx = qStart; qIdx < qEnd; qIdx += qStep) {
            const uint j0 = qIdx << 2;
            const uint r0 = j0, r1 = min(j0 + 1u, uint(V - 1)), r2 = min(j0 + 2u, uint(V - 1)), r3 = min(j0 + 3u, uint(V - 1));
            float p0, p1, p2, p3;
            if constexpr (BITS == 4) {
                const device uint* fw = (const device uint*)foldW;
                const uint w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                const uint w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                #define FQ4(oP, w, r) { \
                    const uint lo = (w) & 0xFFFFu, hi = (w) >> 16; \
                    float qd = fma(float(lo & 0x00F0u), xs1, float(lo & 0x000Fu) * xv0.x); \
                    qd = fma(float(lo & 0x0F00u), xs2, qd); qd = fma(float(lo & 0xF000u), xs3, qd); \
                    qd = fma(float(hi & 0x000Fu), xv1.x, qd); qd = fma(float(hi & 0x00F0u), xs5, qd); \
                    qd = fma(float(hi & 0x0F00u), xs6, qd); qd = fma(float(hi & 0xF000u), xs7, qd); \
                    oP = fma(float(foldScales[size_t(r) * 4u + grp]), qd, float(foldBiases[size_t(r) * 4u + grp]) * xsum); }
                FQ4(p0, w0, r0) FQ4(p1, w1, r1) FQ4(p2, w2, r2) FQ4(p3, w3, r3)
                #undef FQ4
            } else if constexpr (BITS == 8) {
                const device uint2* fw = (const device uint2*)foldW;
                const uint2 w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                const uint2 w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                #define FQ8(oP, w, r) oP = fma(float(foldScales[size_t(r) * 4u + grp]), \
                    dot(float4(as_type<uchar4>((w).x)), xv0) + dot(float4(as_type<uchar4>((w).y)), xv1), \
                    float(foldBiases[size_t(r) * 4u + grp]) * xsum);
                FQ8(p0, w0, r0) FQ8(p1, w1, r1) FQ8(p2, w2, r2) FQ8(p3, w3, r3)
                #undef FQ8
            } else {
                const device uint4* fw = (const device uint4*)foldW;
                const uint4 w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                const uint4 w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                #define FB(oP, w) { float4 a, c; dspark_u4_bf16(w, a, c); oP = dot(a, xv0) + dot(c, xv1); }
                FB(p0, w0) FB(p1, w1) FB(p2, w2) FB(p3, w3)
                #undef FB
            }
            const float t0 = simd_sum(p0), t1 = simd_sum(p1), t2 = simd_sum(p2), t3 = simd_sum(p3);
            if (lane == 0u) {
                #define FUPD(off, tot) if (j0 + (off) < uint(V)) { \
                    const uint jj = j0 + (off); \
                    const float sc = float(baseRow[jj]) + float(foldBias[jj]) + (tot); \
                    if constexpr (OUT_PER_TG > 1) { \
                        if (dspark_better(sc, jj, bestVal, bestIdx)) { secVal = bestVal; secIdx = bestIdx; bestVal = sc; bestIdx = jj; } \
                        else if (dspark_better(sc, jj, secVal, secIdx)) { secVal = sc; secIdx = jj; } \
                    } else if (dspark_better(sc, jj, bestVal, bestIdx)) { bestVal = sc; bestIdx = jj; } }
                FUPD(0u, t0) FUPD(1u, t1) FUPD(2u, t2) FUPD(3u, t3)
                #undef FUPD
            }
        }
        threadgroup float tgVal[OUT_PER_TG > 1 ? 16 : 8];
        threadgroup uint tgIdx[OUT_PER_TG > 1 ? 16 : 8];
        if (lane == 0u) {
            if constexpr (OUT_PER_TG > 1) {
                tgVal[2u * sg] = bestVal; tgIdx[2u * sg] = bestIdx;
                tgVal[2u * sg + 1u] = secVal; tgIdx[2u * sg + 1u] = secIdx;
            } else {
                tgVal[sg] = bestVal; tgIdx[sg] = bestIdx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (OUT_PER_TG > 1) {
            if (sg == 0u) {
                float v = (lane < 16u) ? tgVal[lane] : -INFINITY;
                uint idx = (lane < 16u) ? tgIdx[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (uint k = 0u; k < uint(OUT_PER_TG); k++) {
                    float bv = v; uint bi = idx;
                    #pragma unroll
                    for (ushort d = 8; d > 0; d >>= 1) {
                        const float ov = simd_shuffle_xor(bv, d); const uint oi = simd_shuffle_xor(bi, d);
                        if (dspark_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) { partVal[tg * uint(OUT_PER_TG) + k] = bv; partIdx[tg * uint(OUT_PER_TG) + k] = bi; }
                    if (bi != 0xFFFFFFFFu && idx == bi) { v = -INFINITY; idx = 0xFFFFFFFFu; }
                }
            }
        } else if (tid == 0u) {
            float bv = tgVal[0]; uint bi = tgIdx[0];
            #pragma unroll
            for (uint s = 1u; s < SG_PER_TG; s++) {
                if (dspark_better(tgVal[s], tgIdx[s], bv, bi)) { bv = tgVal[s]; bi = tgIdx[s]; }
            }
            partVal[tg] = bv; partIdx[tg] = bi;
        }
        """,
        header: metalHeader)

    /// Stage-1 Q4/Q8/BF16 `foldWeight` dot + per-TG top-`OUT_PER_TG` with GPU-side early-exit:
    /// returns immediately with 0 DRAM reads when `inProb[b] < gateParams[3]`.
    private static let foldArgmaxPartEarlyKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_part_early",
        inputNames: [
            "base", "latent", "foldBias", "foldW", "foldScales", "foldBiases", "inProb",
            "gateParams",
        ],
        outputNames: ["partVal", "partIdx"],
        source: """
        constexpr uint SG_PER_TG = 8u;
        const uint tg = threadgroup_position_in_grid.x, b = tg / uint(GROUPS), gIdx = tg % uint(GROUPS);
        if (inProb[b] < gateParams[3]) return;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
        float4 xv0, xv1;
        dspark_u4_bf16(*((const device uint4*)(latent + size_t(b) * 256u + lane * 8u)), xv0, xv1);
        const float xsum = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
        const float xs1 = xv0.y * (1.0f / 16.0f), xs2 = xv0.z * (1.0f / 256.0f), xs3 = xv0.w * (1.0f / 4096.0f);
        const float xs5 = xv1.y * (1.0f / 16.0f), xs6 = xv1.z * (1.0f / 256.0f), xs7 = xv1.w * (1.0f / 4096.0f);
        const uint grp = lane >> 3;
        float bestVal = -INFINITY, secVal = -INFINITY;
        uint bestIdx = 0xFFFFFFFFu, secIdx = 0xFFFFFFFFu;
        const uint totalQuads = (uint(V) + 3u) >> 2;
        uint qStart, qEnd, qStep;
        if constexpr (OUT_PER_TG > 1) {
            qStart = gIdx * SG_PER_TG + sg; qEnd = totalQuads; qStep = uint(GROUPS) * SG_PER_TG;
        } else {
            const uint quadsPerTg = (totalQuads + uint(GROUPS) - 1u) / uint(GROUPS);
            qStart = gIdx * quadsPerTg + sg; qEnd = min(totalQuads, (gIdx + 1u) * quadsPerTg); qStep = SG_PER_TG;
        }
        const device bfloat16_t* baseRow = base + size_t(b) * N_PAD;
        for (uint qIdx = qStart; qIdx < qEnd; qIdx += qStep) {
            const uint j0 = qIdx << 2;
            const uint r0 = j0, r1 = min(j0 + 1u, uint(V - 1)), r2 = min(j0 + 2u, uint(V - 1)), r3 = min(j0 + 3u, uint(V - 1));
            float p0, p1, p2, p3;
            if constexpr (BITS == 4) {
                const device uint* fw = (const device uint*)foldW;
                const uint w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                const uint w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                #define FQ4(oP, w, r) { \
                    const uint lo = (w) & 0xFFFFu, hi = (w) >> 16; \
                    float qd = fma(float(lo & 0x00F0u), xs1, float(lo & 0x000Fu) * xv0.x); \
                    qd = fma(float(lo & 0x0F00u), xs2, qd); qd = fma(float(lo & 0xF000u), xs3, qd); \
                    qd = fma(float(hi & 0x000Fu), xv1.x, qd); qd = fma(float(hi & 0x00F0u), xs5, qd); \
                    qd = fma(float(hi & 0x0F00u), xs6, qd); qd = fma(float(hi & 0xF000u), xs7, qd); \
                    oP = fma(float(foldScales[size_t(r) * 4u + grp]), qd, float(foldBiases[size_t(r) * 4u + grp]) * xsum); }
                FQ4(p0, w0, r0) FQ4(p1, w1, r1) FQ4(p2, w2, r2) FQ4(p3, w3, r3)
                #undef FQ4
            } else if constexpr (BITS == 8) {
                const device uint2* fw = (const device uint2*)foldW;
                const uint2 w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                const uint2 w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                #define FQ8(oP, w, r) oP = fma(float(foldScales[size_t(r) * 4u + grp]), \
                    dot(float4(as_type<uchar4>((w).x)), xv0) + dot(float4(as_type<uchar4>((w).y)), xv1), \
                    float(foldBiases[size_t(r) * 4u + grp]) * xsum);
                FQ8(p0, w0, r0) FQ8(p1, w1, r1) FQ8(p2, w2, r2) FQ8(p3, w3, r3)
                #undef FQ8
            } else {
                const device uint4* fw = (const device uint4*)foldW;
                const uint4 w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                const uint4 w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                #define FB(oP, w) { float4 a, c; dspark_u4_bf16(w, a, c); oP = dot(a, xv0) + dot(c, xv1); }
                FB(p0, w0) FB(p1, w1) FB(p2, w2) FB(p3, w3)
                #undef FB
            }
            const float t0 = simd_sum(p0), t1 = simd_sum(p1), t2 = simd_sum(p2), t3 = simd_sum(p3);
            if (lane == 0u) {
                #define FUPD(off, tot) if (j0 + (off) < uint(V)) { \
                    const uint jj = j0 + (off); \
                    const float sc = float(baseRow[jj]) + float(foldBias[jj]) + (tot); \
                    if constexpr (OUT_PER_TG > 1) { \
                        if (dspark_better(sc, jj, bestVal, bestIdx)) { secVal = bestVal; secIdx = bestIdx; bestVal = sc; bestIdx = jj; } \
                        else if (dspark_better(sc, jj, secVal, secIdx)) { secVal = sc; secIdx = jj; } \
                    } else if (dspark_better(sc, jj, bestVal, bestIdx)) { bestVal = sc; bestIdx = jj; } }
                FUPD(0u, t0) FUPD(1u, t1) FUPD(2u, t2) FUPD(3u, t3)
                #undef FUPD
            }
        }
        threadgroup float tgVal[OUT_PER_TG > 1 ? 16 : 8];
        threadgroup uint tgIdx[OUT_PER_TG > 1 ? 16 : 8];
        if (lane == 0u) {
            if constexpr (OUT_PER_TG > 1) {
                tgVal[2u * sg] = bestVal; tgIdx[2u * sg] = bestIdx;
                tgVal[2u * sg + 1u] = secVal; tgIdx[2u * sg + 1u] = secIdx;
            } else {
                tgVal[sg] = bestVal; tgIdx[sg] = bestIdx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (OUT_PER_TG > 1) {
            if (sg == 0u) {
                float v = (lane < 16u) ? tgVal[lane] : -INFINITY;
                uint idx = (lane < 16u) ? tgIdx[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (uint k = 0u; k < uint(OUT_PER_TG); k++) {
                    float bv = v; uint bi = idx;
                    #pragma unroll
                    for (ushort d = 8; d > 0; d >>= 1) {
                        const float ov = simd_shuffle_xor(bv, d); const uint oi = simd_shuffle_xor(bi, d);
                        if (dspark_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) { partVal[tg * uint(OUT_PER_TG) + k] = bv; partIdx[tg * uint(OUT_PER_TG) + k] = bi; }
                    if (bi != 0xFFFFFFFFu && idx == bi) { v = -INFINITY; idx = 0xFFFFFFFFu; }
                }
            }
        } else if (tid == 0u) {
            float bv = tgVal[0]; uint bi = tgIdx[0];
            #pragma unroll
            for (uint s = 1u; s < SG_PER_TG; s++) {
                if (dspark_better(tgVal[s], tgIdx[s], bv, bi)) { bv = tgVal[s]; bi = tgIdx[s]; }
            }
            partVal[tg] = bv; partIdx[tg] = bi;
        }
        """,
        header: metalHeader)

    /// Fused Stage-2 exact BF16 top-K refinement: selects exact top `K_TOP` candidates from `M`
    /// Stage-1 partials, maps through `tokenMap` when `HAS_MAP == true`, scores them with exact
    /// read-only BF16 `unembedding` + BF16 `foldWeight` + `foldBias` in FP32 across 16 simdgroups
    /// (32 GPRs, 0 B spill, ~160 KB DRAM for K=32), and returns the exact argmax token `[B]` int32.
    private static let exactTopKArgmaxKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_exact_topk_argmax",
        inputNames: [
            "partVal", "partIdx", "unembedding", "hiddenRow", "foldWeight", "latent", "foldBias",
            "tokenMap",
        ],
        outputNames: ["token"],
        source: """
        constexpr int NSG = 16, THREADS = 512, ITEMS = (M + THREADS - 1) / THREADS;
        constexpr int K_LIM = K_TOP < M ? K_TOP : M;
        const uint b = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        threadgroup uint4 tgH[K_DIM / 8], tgL[32];
        const device uint4* hSrc = (const device uint4*)(hiddenRow + size_t(b) * uint(K_DIM));
        for (uint i = tid; i < uint(K_DIM / 8); i += uint(THREADS)) tgH[i] = hSrc[i];
        if (tid < 32u) tgL[tid] = ((const device uint4*)(latent + size_t(b) * 256u))[tid];
        const size_t pBase = size_t(b) * uint(M);
        float lv[ITEMS]; uint li[ITEMS];
        float mv = -INFINITY; uint mi = 0xFFFFFFFFu; int mslot = 0;
        #pragma unroll
        for (int it = 0; it < ITEMS; it++) {
            const uint pos = tid + uint(it) * uint(THREADS);
            lv[it] = (pos < uint(M)) ? partVal[pBase + pos] : -INFINITY;
            li[it] = (pos < uint(M)) ? partIdx[pBase + pos] : 0xFFFFFFFFu;
            if (dspark_better(lv[it], li[it], mv, mi)) { mv = lv[it]; mi = li[it]; mslot = it; }
        }
        threadgroup float smVal[2][NSG];
        threadgroup uint smIdx[2][NSG], smTid[2][NSG], candTok[K_LIM];
        for (int k = 0; k < K_LIM; k++) {
            float sv = mv; uint si = mi; uint st = tid;
            #pragma unroll
            for (ushort d = 16; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(sv, d);
                const uint oi = simd_shuffle_xor(si, d), ot = simd_shuffle_xor(st, d);
                if (dspark_better(ov, oi, sv, si)) { sv = ov; si = oi; st = ot; }
            }
            const int cur = k & 1;
            if (lane == 0u) { smVal[cur][sg] = sv; smIdx[cur][sg] = si; smTid[cur][sg] = st; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gv = (lane < uint(NSG)) ? smVal[cur][lane] : -INFINITY;
            uint gi = (lane < uint(NSG)) ? smIdx[cur][lane] : 0xFFFFFFFFu;
            uint gt = (lane < uint(NSG)) ? smTid[cur][lane] : 0u;
            #pragma unroll
            for (ushort d = 8; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(gv, d);
                const uint oi = simd_shuffle_xor(gi, d), ot = simd_shuffle_xor(gt, d);
                if (dspark_better(ov, oi, gv, gi)) { gv = ov; gi = oi; gt = ot; }
            }
            const uint winIdx = simd_broadcast_first(gi), winTid = simd_broadcast_first(gt);
            if (tid == 0u) candTok[k] = (HAS_MAP && winIdx != 0xFFFFFFFFu) ? tokenMap[winIdx] : winIdx;
            if (winIdx != 0xFFFFFFFFu && tid == winTid) {
                const int drop = mslot;
                mv = -INFINITY; mi = 0xFFFFFFFFu; mslot = 0;
                #pragma unroll
                for (int it = 0; it < ITEMS; it++) {
                    if (it == drop) { lv[it] = -INFINITY; li[it] = 0xFFFFFFFFu; }
                    else if (dspark_better(lv[it], li[it], mv, mi)) { mv = lv[it]; mi = li[it]; mslot = it; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sgBestVal = -INFINITY;
        uint sgBestIdx = 0xFFFFFFFFu;
        for (int k = int(sg); k < K_LIM; k += NSG) {
            const uint tok = candTok[k];
            if (tok == 0xFFFFFFFFu) continue;
            const device uint4* w4 = (const device uint4*)(unembedding + size_t(tok) * uint(K_DIM));
            float acc = 0.0f;
            for (uint i = lane; i < uint(K_DIM / 8); i += 32u) {
                float4 w0, w1, h0, h1;
                dspark_u4_bf16(w4[i], w0, w1);
                dspark_u4_bf16(tgH[i], h0, h1);
                acc += dot(w0, h0) + dot(w1, h1);
            }
            {
                float4 fw0, fw1, l0, l1;
                dspark_u4_bf16(((const device uint4*)(foldWeight + size_t(tok) * 256u))[lane], fw0, fw1);
                dspark_u4_bf16(tgL[lane], l0, l1);
                acc += dot(fw0, l0) + dot(fw1, l1);
            }
            const float score = simd_sum(acc) + float(foldBias[tok]);
            if (lane == 0u && dspark_better(score, tok, sgBestVal, sgBestIdx)) {
                sgBestVal = score; sgBestIdx = tok;
            }
        }
        if (lane == 0u) { smVal[0][sg] = sgBestVal; smIdx[0][sg] = sgBestIdx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < uint(NSG)) ? smVal[0][lane] : -INFINITY;
            uint gi = (lane < uint(NSG)) ? smIdx[0][lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort d = 8; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(gv, d); const uint oi = simd_shuffle_xor(gi, d);
                if (dspark_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0u) token[b] = int(gi == 0xFFFFFFFFu ? (HAS_MAP ? tokenMap[0] : 0u) : gi);
        }
        """,
        header: metalHeader)

    /// Exact BF16 top-K refinement with piggybacked exact softcapped top-2 margin and
    /// GPU-side cumulative-probability early-exit (`HAS_EARLY`): reuses `smVal[1][NSG]`
    /// (identical 32-GPR / 0-spill footprint on `applegpu_g17s`!).
    private static let exactTopKArgmaxMarginKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_exact_topk_argmax_margin",
        inputNames: [
            "partVal", "partIdx", "unembedding", "hiddenRow", "foldWeight", "latent", "foldBias",
            "tokenMap", "gateParams", "inProb",
        ],
        outputNames: ["token", "marginOut", "outProb"],
        source: """
        constexpr int NSG = 16, THREADS = 512, ITEMS = (M + THREADS - 1) / THREADS;
        constexpr int K_LIM = K_TOP < M ? K_TOP : M;
        const uint b = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        if constexpr (HAS_EARLY) {
            if (inProb[b] < gateParams[3]) {
                if (tid == 0u) {
                    token[b] = 0;
                    marginOut[b] = -1.0f;
                    outProb[b] = 0.0f;
                }
                return;
            }
        }
        threadgroup uint4 tgH[K_DIM / 8], tgL[32];
        const device uint4* hSrc = (const device uint4*)(hiddenRow + size_t(b) * uint(K_DIM));
        for (uint i = tid; i < uint(K_DIM / 8); i += uint(THREADS)) tgH[i] = hSrc[i];
        if (tid < 32u) tgL[tid] = ((const device uint4*)(latent + size_t(b) * 256u))[tid];
        const size_t pBase = size_t(b) * uint(M);
        float lv[ITEMS]; uint li[ITEMS];
        float mv = -INFINITY; uint mi = 0xFFFFFFFFu; int mslot = 0;
        #pragma unroll
        for (int it = 0; it < ITEMS; it++) {
            const uint pos = tid + uint(it) * uint(THREADS);
            lv[it] = (pos < uint(M)) ? partVal[pBase + pos] : -INFINITY;
            li[it] = (pos < uint(M)) ? partIdx[pBase + pos] : 0xFFFFFFFFu;
            if (dspark_better(lv[it], li[it], mv, mi)) { mv = lv[it]; mi = li[it]; mslot = it; }
        }
        threadgroup float smVal[2][NSG];
        threadgroup uint smIdx[2][NSG], smTid[2][NSG], candTok[K_LIM];
        for (int k = 0; k < K_LIM; k++) {
            float sv = mv; uint si = mi; uint st = tid;
            #pragma unroll
            for (ushort d = 16; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(sv, d);
                const uint oi = simd_shuffle_xor(si, d), ot = simd_shuffle_xor(st, d);
                if (dspark_better(ov, oi, sv, si)) { sv = ov; si = oi; st = ot; }
            }
            const int cur = k & 1;
            if (lane == 0u) { smVal[cur][sg] = sv; smIdx[cur][sg] = si; smTid[cur][sg] = st; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gv = (lane < uint(NSG)) ? smVal[cur][lane] : -INFINITY;
            uint gi = (lane < uint(NSG)) ? smIdx[cur][lane] : 0xFFFFFFFFu;
            uint gt = (lane < uint(NSG)) ? smTid[cur][lane] : 0u;
            #pragma unroll
            for (ushort d = 8; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(gv, d);
                const uint oi = simd_shuffle_xor(gi, d), ot = simd_shuffle_xor(gt, d);
                if (dspark_better(ov, oi, gv, gi)) { gv = ov; gi = oi; gt = ot; }
            }
            const uint winIdx = simd_broadcast_first(gi), winTid = simd_broadcast_first(gt);
            if (tid == 0u) candTok[k] = (HAS_MAP && winIdx != 0xFFFFFFFFu) ? tokenMap[winIdx] : winIdx;
            if (winIdx != 0xFFFFFFFFu && tid == winTid) {
                const int drop = mslot;
                mv = -INFINITY; mi = 0xFFFFFFFFu; mslot = 0;
                #pragma unroll
                for (int it = 0; it < ITEMS; it++) {
                    if (it == drop) { lv[it] = -INFINITY; li[it] = 0xFFFFFFFFu; }
                    else if (dspark_better(lv[it], li[it], mv, mi)) { mv = lv[it]; mi = li[it]; mslot = it; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sgBestVal = -INFINITY, sgSecVal = -INFINITY;
        uint sgBestIdx = 0xFFFFFFFFu;
        for (int k = int(sg); k < K_LIM; k += NSG) {
            const uint tok = candTok[k];
            if (tok == 0xFFFFFFFFu) continue;
            const device uint4* w4 = (const device uint4*)(unembedding + size_t(tok) * uint(K_DIM));
            float acc = 0.0f;
            for (uint i = lane; i < uint(K_DIM / 8); i += 32u) {
                float4 w0, w1, h0, h1;
                dspark_u4_bf16(w4[i], w0, w1);
                dspark_u4_bf16(tgH[i], h0, h1);
                acc += dot(w0, h0) + dot(w1, h1);
            }
            {
                float4 fw0, fw1, l0, l1;
                dspark_u4_bf16(((const device uint4*)(foldWeight + size_t(tok) * 256u))[lane], fw0, fw1);
                dspark_u4_bf16(tgL[lane], l0, l1);
                acc += dot(fw0, l0) + dot(fw1, l1);
            }
            const float score = simd_sum(acc) + float(foldBias[tok]);
            if (lane == 0u) {
                if (dspark_better(score, tok, sgBestVal, sgBestIdx)) {
                    sgSecVal = max(sgSecVal, sgBestVal);
                    sgBestVal = score; sgBestIdx = tok;
                } else {
                    sgSecVal = max(sgSecVal, score);
                }
            }
        }
        if (lane == 0u) {
            smVal[0][sg] = sgBestVal;
            smIdx[0][sg] = sgBestIdx;
            smVal[1][sg] = sgSecVal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < uint(NSG)) ? smVal[0][lane] : -INFINITY;
            uint gi = (lane < uint(NSG)) ? smIdx[0][lane] : 0xFFFFFFFFu;
            float gv2 = (lane < uint(NSG)) ? smVal[1][lane] : -INFINITY;
            #pragma unroll
            for (ushort d = 8; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(gv, d);
                const uint oi = simd_shuffle_xor(gi, d);
                const float ov2 = simd_shuffle_xor(gv2, d);
                if (dspark_better(ov, oi, gv, gi)) {
                    gv2 = max(max(gv2, gv), ov2);
                    gv = ov; gi = oi;
                } else {
                    gv2 = max(gv2, max(ov, ov2));
                }
            }
            if (lane == 0u) {
                token[b] = int(gi == 0xFFFFFFFFu ? (HAS_MAP ? tokenMap[0] : 0u) : gi);
                const float cap = gateParams[0];
                const float sc1 = cap > 0.0f ? cap * metal::precise::tanh(gv / cap) : gv;
                const float sc2 = (gv2 > -1e30f)
                    ? (cap > 0.0f ? cap * metal::precise::tanh(gv2 / cap) : gv2)
                    : (sc1 - 30.0f);
                const float m = max(0.0f, sc1 - sc2);
                marginOut[b] = m;
                const float p = 1.0f / (1.0f + exp(-(gateParams[1] * m + gateParams[2])));
                outProb[b] = (HAS_EARLY ? inProb[b] : 1.0f) * p;
            }
        }
        """,
        header: metalHeader)

    /// Fallback Stage-2 top-2 margin reduction over `M = GROUPS * 2` partials when `topKRefine == 0`.
    private static let foldArgmaxFinalMarginKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_final_margin",
        inputNames: ["partVal", "partIdx", "tokenMap", "gateParams", "inProb"],
        outputNames: ["token", "marginOut", "outProb"],
        source: """
        const uint b = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        if constexpr (HAS_EARLY) {
            if (inProb[b] < gateParams[3]) {
                if (tid == 0u) { token[b] = 0; marginOut[b] = -1.0f; outProb[b] = 0.0f; }
                return;
            }
        }
        const size_t base = size_t(b) * uint(M);
        float bestVal = -INFINITY, secVal = -INFINITY; uint bestIdx = 0xFFFFFFFFu;
        for (uint i = tid; i < uint(M); i += 256u) {
            const float v = partVal[base + i]; const uint idx = partIdx[base + i];
            if (dspark_better(v, idx, bestVal, bestIdx)) {
                secVal = max(secVal, bestVal); bestVal = v; bestIdx = idx;
            } else {
                secVal = max(secVal, v);
            }
        }
        #pragma unroll
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(bestVal, d);
            const uint oi = simd_shuffle_xor(bestIdx, d);
            const float ov2 = simd_shuffle_xor(secVal, d);
            if (dspark_better(ov, oi, bestVal, bestIdx)) {
                secVal = max(max(secVal, bestVal), ov2); bestVal = ov; bestIdx = oi;
            } else {
                secVal = max(secVal, max(ov, ov2));
            }
        }
        threadgroup float smVal[8], smSec[8]; threadgroup uint smIdx[8];
        if (lane == 0u) { smVal[sg] = bestVal; smIdx[sg] = bestIdx; smSec[sg] = secVal; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = smVal[0], bv2 = smSec[0]; uint bi = smIdx[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; s++) {
                if (dspark_better(smVal[s], smIdx[s], bv, bi)) {
                    bv2 = max(max(bv2, bv), smSec[s]); bv = smVal[s]; bi = smIdx[s];
                } else {
                    bv2 = max(bv2, max(smVal[s], smSec[s]));
                }
            }
            const uint tok = (bi == 0xFFFFFFFFu) ? (HAS_MAP ? tokenMap[0] : 0u) : (HAS_MAP ? tokenMap[bi] : bi);
            token[b] = int(tok);
            const float cap = gateParams[0];
            const float sc1 = cap > 0.0f ? cap * metal::precise::tanh(bv / cap) : bv;
            const float sc2 = (bv2 > -1e30f)
                ? (cap > 0.0f ? cap * metal::precise::tanh(bv2 / cap) : bv2)
                : (sc1 - 30.0f);
            const float m = max(0.0f, sc1 - sc2);
            marginOut[b] = m;
            const float p = 1.0f / (1.0f + exp(-(gateParams[1] * m + gateParams[2])));
            outProb[b] = (HAS_EARLY ? inProb[b] : 1.0f) * p;
        }
        """,
        header: metalHeader)

    /// Fused Stage-2 argmax reduction over `GROUPS` partial `(val, idx)` pairs -> `[B]` int32,
    /// mapping through `tokenMap` when `HAS_MAP == true`.
    private static let foldArgmaxFinalKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_argmax_final",
        inputNames: ["partVal", "partIdx", "tokenMap"],
        outputNames: ["token"],
        source: """
        const uint b = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const size_t base = size_t(b) * uint(GROUPS);
        float bestVal = -INFINITY; uint bestIdx = 0xFFFFFFFFu;
        for (uint i = tid; i < uint(GROUPS); i += 256u) {
            const float v = partVal[base + i]; const uint idx = partIdx[base + i];
            if (dspark_better(v, idx, bestVal, bestIdx)) { bestVal = v; bestIdx = idx; }
        }
        #pragma unroll
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(bestVal, d); const uint oi = simd_shuffle_xor(bestIdx, d);
            if (dspark_better(ov, oi, bestVal, bestIdx)) { bestVal = ov; bestIdx = oi; }
        }
        threadgroup float smVal[8]; threadgroup uint smIdx[8];
        if (lane == 0u) { smVal[sg] = bestVal; smIdx[sg] = bestIdx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = smVal[0]; uint bi = smIdx[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; s++) {
                if (dspark_better(smVal[s], smIdx[s], bv, bi)) { bv = smVal[s]; bi = smIdx[s]; }
            }
            const uint tok = (bi == 0xFFFFFFFFu) ? (HAS_MAP ? tokenMap[0] : 0u) : (HAS_MAP ? tokenMap[bi] : bi);
            token[b] = int(tok);
        }
        """,
        header: metalHeader)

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
        let rawRnnW = markovHead.rnnProjection.weight
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        var toEval: [MLXArray] = [alpha, ropeFrequencies!, rnnBias!] + fuseAlphaRows
        if rawRnnW.dtype == .bfloat16 {
            let s = contiguous(rawRnnW[0..., 0 ..< (2 * r)]), ctx = contiguous(rawRnnW[0..., (2 * r)...])
            rnnStateWeightBF16 = s; rnnContextWeightBF16 = ctx
            rnnStateWeight = nil; rnnContextWeight = nil; rnnRowWeight = nil; rnnFeatWeight = nil
            toEval += [s, ctx]
        } else {
            let w = rawRnnW.asType(.float32), s = contiguous(w[0..., 0 ..< (2 * r)].transposed())
            let ctx = w[0..., (2 * r)...].transposed()
            let rw = ctx[0 ..< c.hiddenSize, 0...], fw = ctx[c.hiddenSize..., 0...]
            rnnStateWeight = s; rnnContextWeight = ctx; rnnRowWeight = rw; rnnFeatWeight = fw
            rnnStateWeightBF16 = nil; rnnContextWeightBF16 = nil
            toEval += [s, ctx, rw, fw]
        }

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
            let sk: Int
            let nsg: Int
            if q.outFeatures >= 8192 {
                sk = 1
                nsg = 4
            } else if q.outFeatures >= 4096 {
                sk = 2
                nsg = 2
            } else {
                sk = k >= 2048 ? 4 : 2
                nsg = 1
            }
            let groups = (q.outFeatures + 8 * nsg - 1) / (8 * nsg), threads = 32 * sk * nsg
            let flags = (q.bits << 8) | (nsg << 4) | (sk << 1) | (siluMul ? 1 : 0)
            outFlat = Self.runCached(1, m, k, q.outFeatures, flags, [flat, q.weight, q.scales, q.biases]) {
                Self.q4GemmKernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("BITS", q.bits), ("K", k), ("N", q.outFeatures),
                        ("NSG", nsg), ("SK", sk), ("SILU_MUL", siluMul),
                    ],
                    grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])
            }[0]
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
            dtype == .bfloat16, c.hiddenSize % 8 == 0, c.hiddenSize <= 4096,
            row < fuseAlphaRows.count, n > 0
        {
            let eb = Int(eps.bitPattern)
            return Self.runCached(4, n, c.featureCount, c.hiddenSize, eb, [features, fuseAlphaRows[row], weight]) {
                Self.mixFeaturesKernel.prepare(
                    template: [("F", c.featureCount), ("D", c.hiddenSize), ("EPS_BITS", eb)],
                    grid: (n * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n, c.hiddenSize]], outputDTypes: [.bfloat16])
            }[0]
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
                let half = c.headDim / 2, totalHeads = 2 * c.numKeyValueHeads, eb = Int(eps.bitPattern)
                let out = Self.runCached(6, n, c.numKeyValueHeads, c.headDim, eb, [
                    kv, layer.attention.kNormContext.weight, ropeFrequencies!, MLXArray([Int32(start)]),
                ]) {
                    Self.ctxKVNormRoPEKernel.prepare(
                        template: [("KVH", c.numKeyValueHeads), ("HD", c.headDim), ("EPS_BITS", eb)],
                        grid: (n * totalHeads * half, 1, 1), threadGroup: (half, 1, 1),
                        outputShapes: [[1, c.numKeyValueHeads, n, c.headDim], [1, c.numKeyValueHeads, n, c.headDim]],
                        outputDTypes: [.bfloat16, .bfloat16])
                }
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

    func initBlockNorm(anchors: MLXArray) -> (h: MLXArray, residual: MLXArray) {
        let c = configuration, (batch, block) = (anchors.dim(0), c.blockSize)
        let anc = anchors.dtype == dtype ? anchors : anchors.asType(dtype), nw = layers[0].inputNorm.weight
        if Self.fusedKernelsEnabled, dtype == .bfloat16, anc.dtype == .bfloat16,
            maskEmbedding.dtype == .bfloat16, nw.dtype == .bfloat16, c.hiddenSize % 8 == 0, c.hiddenSize <= 4096
        {
            let eb = Int(eps.bitPattern)
            let out = Self.runCached(3, batch, block, c.hiddenSize, eb, [anc.reshaped(batch, c.hiddenSize), maskEmbedding, nw]) {
                Self.initBlockNormKernel.prepare(
                    template: [("D", c.hiddenSize), ("BLOCK", block), ("EPS_BITS", eb)],
                    grid: (batch * block * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch, block, c.hiddenSize], [batch, block, c.hiddenSize]], outputDTypes: [.bfloat16, .bfloat16])
            }
            return (out[0], out[1])
        }
        let masks = broadcast(maskEmbedding.reshaped(1, 1, c.hiddenSize), to: [batch, block - 1, c.hiddenSize])
        let residual = concatenated([anc.reshaped(batch, 1, c.hiddenSize), masks], axis: 1)
        return (inkling2DSparkRMS(residual, nw, eps: eps).asType(dtype), residual)
    }

    private func addNorm(_ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray, writeSum: Bool = true) -> (MLXArray, MLXArray) {
        let c = configuration
        if Self.fusedKernelsEnabled, x.dtype == .bfloat16, residual.dtype == .bfloat16,
            weight.dtype == .bfloat16, dtype == .bfloat16, c.hiddenSize % 8 == 0, c.hiddenSize <= 4096
        {
            let shape = x.shape, rows = shape.dropLast().reduce(1, *), eb = Int(eps.bitPattern)
            let out = Self.runCached(2, rows, c.hiddenSize, eb, writeSum ? 1 : 0, [
                x.reshaped(rows, c.hiddenSize), residual.reshaped(rows, c.hiddenSize), weight,
            ]) {
                Self.addNormKernel.prepare(
                    template: [("D", c.hiddenSize), ("EPS_BITS", eb), ("WRITE_SUM", writeSum)],
                    grid: (rows * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows, c.hiddenSize], writeSum ? [rows, c.hiddenSize] : [1]], outputDTypes: [.bfloat16, .bfloat16])
            }
            return (out[0].reshaped(shape), writeSum ? out[1].reshaped(shape) : out[1])
        }
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
    }

    private func finishQKV(
        _ qRaw: MLXArray, _ kRaw: MLXArray, _ vRaw: MLXArray, attention: Inkling2DSparkAttention,
        qOffset: Int, positions: [Int], offsets: MLXArray, useDeviceOffsets: Bool = false
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let batch = qRaw.dim(0)
        var q = inkling2DSparkRMS(qRaw, attention.qNorm.weight, eps: eps).asType(dtype)
            .transposed(0, 2, 1, 3)
        var k = inkling2DSparkRMS(kRaw, attention.kNorm.weight, eps: eps).asType(dtype)
            .transposed(0, 2, 1, 3)
        let v = vRaw.transposed(0, 2, 1, 3)
        if batch == 1 && !useDeviceOffsets {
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
        positions: [Int], offsets: MLXArray, useDeviceOffsets: Bool = false
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let c = configuration
        let attention = layers[index].attention
        let hQ = hTrim ?? hFull
        let (batch, block, qRows) = (hFull.dim(0), hFull.dim(1), hQ.dim(1))
        let canFused =
            Self.fusedKernelsEnabled && attention.qNorm.weight.dtype == .bfloat16
            && attention.kNorm.weight.dtype == .bfloat16 && c.headDim % 64 == 0 && c.headDim <= 256
        func launchFused(_ qIn: MLXArray, _ kvIn: MLXArray, split: Bool) -> (MLXArray, MLXArray, MLXArray) {
            let half = c.headDim / 2, eb = Int(eps.bitPattern)
            let totalTGs =
                split
                ? batch * (qRows * c.numAttentionHeads + block * 2 * c.numKeyValueHeads)
                : batch * block * (c.numAttentionHeads + 2 * c.numKeyValueHeads)
            let out = Self.runCached(
                5, (batch << 12) | (qRows << 6) | block,
                (c.numAttentionHeads << 12) | (c.numKeyValueHeads << 6) | (split ? 1 : 0),
                (c.headDim << 8) | qOffset, eb,
                [qIn, kvIn, attention.qNorm.weight, attention.kNorm.weight, ropeFrequencies!, offsets]
            ) {
                Self.qkvNormRoPEKernel.prepare(
                    template: [
                        ("QH", c.numAttentionHeads), ("KVH", c.numKeyValueHeads), ("HD", c.headDim),
                        ("SPLIT", split), ("Q_OFFSET", qOffset), ("EPS_BITS", eb),
                    ],
                    grid: (totalTGs * half, 1, 1), threadGroup: (half, 1, 1),
                    outputShapes: [
                        [batch, c.numAttentionHeads, qRows, c.headDim],
                        [batch, c.numKeyValueHeads, block, c.headDim],
                        [batch, c.numKeyValueHeads, block, c.headDim],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
            }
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
                    attention: attention, qOffset: qOffset, positions: positions, offsets: offsets,
                    useDeviceOffsets: useDeviceOffsets)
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
                    attention: attention, qOffset: 0, positions: positions, offsets: offsets,
                    useDeviceOffsets: useDeviceOffsets)
                return hTrim == nil ? (q, k, v) : (q[0..., 0..., qOffset ..< (qOffset + qRows), 0...], k, v)
            }
        }
        return finishQKV(
            attention.qProj(hQ).reshaped(batch, qRows, c.numAttentionHeads, c.headDim),
            attention.kProj(hFull).reshaped(batch, block, c.numKeyValueHeads, c.headDim),
            attention.vProj(hFull).reshaped(batch, block, c.numKeyValueHeads, c.headDim),
            attention: attention, qOffset: qOffset, positions: positions, offsets: offsets,
            useDeviceOffsets: useDeviceOffsets)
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
    /// `devicePositions` `[B]` int32 replaces `positions` for post-verify device-side speculation.
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        activeDepth: Int? = nil, devicePositions: MLXArray? = nil
    ) -> MLXArray {
        let c = configuration
        let (batch, block) = (anchors.dim(0), c.blockSize)
        precondition(activeDepth == nil || (1 ..< block).contains(activeDepth!))
        let trimActive =
            Self.lastLayerTrimEnabled
            ? activeDepth.flatMap { ($0 >= 1 && $0 < block - 1) ? $0 : nil } : nil
        var (h, residual) = initBlockNorm(anchors: anchors)
        var x = residual
        let offsets =
            devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        for (index, layer) in layers.enumerated() {
            if index > 0 { (h, residual) = addNorm(x, residual, layer.inputNorm.weight) }
            let context = contexts[index]
            let isTrim = index == layers.count - 1 && trimActive != nil
            let qRows = isTrim ? trimActive! : block
            let (q, k, v) = projectQKV(
                layer: index, h, hTrim: isTrim ? h[0..., 1 ... qRows, 0...] : nil,
                qOffset: isTrim ? 1 : 0, positions: positions, offsets: offsets,
                useDeviceOffsets: devicePositions != nil)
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
        let out = addNorm(x, residual, norm.weight, writeSum: false).0
        return (trimActive == nil && activeDepth != nil) ? out[0..., 1 ... activeDepth!, 0...] : out
    }

    /// Whether this model can run the fused contiguous-KV FlashDecoding SDPA kernels.
    var canUseFusedContiguousSDPA: Bool {
        let c = configuration
        return Self.fusedKernelsEnabled && dtype == .bfloat16 && c.blockSize == 8
            && c.headDim == 128 && c.numAttentionHeads % c.numKeyValueHeads == 0
    }

    /// Zero-copy `B = 1` block forward reading directly from pre-allocated contiguous context
    /// K/V buffers via fused FlashDecoding. Supports `activeDepth` final-layer row trim and
    /// optional device-side `devicePositions` (`[1]` int32) + per-layer `contextMetas` (`[2]` int32
    /// `[startSlot, ctxLen]`) for post-verify speculation.
    func blockHiddenContiguous(
        anchor: MLXArray, position: Int,
        contexts: [(keys: MLXArray, values: MLXArray, startSlot: Int, ctxLen: Int)],
        activeDepth: Int? = nil, devicePositions: MLXArray? = nil,
        contextMetas: [MLXArray]? = nil
    ) -> MLXArray {
        let c = configuration
        let block = c.blockSize
        precondition(activeDepth == nil || (1 ..< block).contains(activeDepth!))
        guard canUseFusedContiguousSDPA else {
            precondition(contextMetas == nil, "dynamic contextMetas requires fused contiguous SDPA")
            let sliced = contexts.map { ctx -> (keys: MLXArray, values: MLXArray, mask: MLXArray?) in
                let endSlot = ctx.startSlot + ctx.ctxLen
                return (
                    keys: ctx.keys[0..., 0..., ctx.startSlot ..< endSlot, 0...],
                    values: ctx.values[0..., 0..., ctx.startSlot ..< endSlot, 0...],
                    mask: nil
                )
            }
            return blockHidden(
                anchors: anchor, positions: [position], contexts: sliced, activeDepth: activeDepth,
                devicePositions: devicePositions)
        }
        let trimActive =
            Self.lastLayerTrimEnabled
            ? activeDepth.flatMap { ($0 >= 1 && $0 < block - 1) ? $0 : nil } : nil
        let gqa = c.numAttentionHeads / c.numKeyValueHeads
        var (h, residual) = initBlockNorm(anchors: anchor)
        var x = residual
        let offsets = devicePositions?.reshaped(1).asType(.int32) ?? MLXArray([Int32(position)])
        for (index, layer) in layers.enumerated() {
            if index > 0 { (h, residual) = addNorm(x, residual, layer.inputNorm.weight) }
            let ctx = contexts[index]
            let meta = contextMetas?[index] ?? MLXArray([Int32(ctx.startSlot), Int32(ctx.ctxLen)])
            let isTrim = index == layers.count - 1 && trimActive != nil
            let qRows = isTrim ? trimActive! : block
            let sk = isTrim ? 8 : 4
            let (q, k, v) = projectQKV(
                layer: index, h, hTrim: isTrim ? h[0..., 1 ... qRows, 0...] : nil,
                qOffset: isTrim ? 1 : 0, positions: [position], offsets: offsets,
                useDeviceOffsets: devicePositions != nil)
            let part = Self.runCached(
                isTrim ? 8 : 7, c.numAttentionHeads, c.numKeyValueHeads,
                isTrim ? ((qRows << 8) | block) : block, sk, [q, ctx.keys, ctx.values, k, v, meta]
            ) {
                isTrim
                ? Self.sdpaPartTrimKernel.prepare(
                    template: [("GQA", gqa), ("SPLIT_K", sk), ("Q_ROWS", qRows), ("K_BLOCK", block)],
                    grid: (c.numKeyValueHeads * sk * gqa * 32, 1, 1), threadGroup: (gqa * 32, 1, 1),
                    outputShapes: [
                        [c.numAttentionHeads, sk, qRows, c.headDim],
                        [c.numAttentionHeads, sk, qRows], [c.numAttentionHeads, sk, qRows],
                    ],
                    outputDTypes: [.float32, .float32, .float32])
                : Self.sdpaPartKernel.prepare(
                    template: [("GQA", gqa), ("SPLIT_K", sk)],
                    grid: (c.numKeyValueHeads * sk * gqa * 32, 1, 1), threadGroup: (gqa * 32, 1, 1),
                    outputShapes: [
                        [c.numAttentionHeads, sk, block, c.headDim],
                        [c.numAttentionHeads, sk, block], [c.numAttentionHeads, sk, block],
                    ],
                    outputDTypes: [.float32, .float32, .float32])
            }
            let mergeTotal = qRows * c.numAttentionHeads * c.headDim
            let attendedFlat = Self.runCached(9, qRows, c.numAttentionHeads, c.headDim, sk, part) {
                Self.sdpaMergeKernel.prepare(
                    template: [("QH", c.numAttentionHeads), ("SPLIT_K", sk)],
                    grid: ((mergeTotal + 127) / 128 * 128, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[1, qRows, c.numAttentionHeads * c.headDim]],
                    outputDTypes: [.bfloat16])
            }[0]
            let attended = projectO(layer: index, attendedFlat)
            let resCur = isTrim ? residual[0..., 1 ... qRows, 0...] : residual
            (h, residual) = addNorm(attended, resCur, layer.postAttentionNorm.weight)
            x = forwardMLP(layer: index, h)
        }
        let out = addNorm(x, residual, norm.weight, writeSum: false).0
        return (trimActive == nil && activeDepth != nil) ? out[0..., 1 ... activeDepth!, 0...] : out
    }

    // MARK: Markov head

    /// `f_rnn` from the features of the last committed position [B, featureWidth].
    func markovFeatures(_ features: MLXArray) -> MLXArray {
        mixFeatures(
            features, row: configuration.numHiddenLayers,
            weight: markovHead.featureNorm.weight)
    }

    func markovContext(rows: MLXArray, markovFeatures: MLXArray) -> MLXArray {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2)), outCols = 3 * configuration.markovRank
        if Self.fusedKernelsEnabled, let ctxW = rnnContextWeightBF16,
            rows.dtype == .bfloat16, markovFeatures.dtype == .bfloat16, hidden % 8 == 0, hidden > 0, steps > 0
        {
            let tgsPerB = (outCols + 3) / 4
            return Self.runCached(10, batch, steps, hidden, outCols, [rows, markovFeatures, ctxW, rnnBias!]) {
                Self.markovContextKernel.prepare(
                    template: [("H", hidden), ("C", outCols)], grid: (batch * tgsPerB * 128, 1, 1),
                    threadGroup: (128, 1, 1), outputShapes: [[batch, steps, outCols]], outputDTypes: [.float32])
            }[0]
        }
        if let rowW = rnnRowWeight, let featW = rnnFeatWeight {
            return (rnnBias! + matmul(markovFeatures.asType(.float32), featW)).expandedDimensions(axis: 1)
                + matmul(rows.asType(.float32), rowW)
        }
        let f = broadcast(markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
        let inputs = concatenated([rows, f], axis: -1)
        if let ctxW = rnnContextWeightBF16 {
            return rnnBias! + (inputs.dtype == .bfloat16
                ? matmul(inputs, ctxW.transposed()).asType(.float32)
                : matmul(inputs.asType(.float32), ctxW.asType(.float32).transposed()))
        }
        return rnnBias! + matmul(inputs.asType(.float32), rnnContextWeight!)
    }

    /// Base logits and recurrent context for the mask rows `rows` [B, S, hidden].
    func markovPlan(rows: MLXArray, markovFeatures: MLXArray, head: Inkling2DSparkFoldedHead)
        -> Inkling2DSparkMarkovPlan
    {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let flat = rows.reshaped(batch * steps, hidden)
        let context = markovContext(rows: rows, markovFeatures: markovFeatures)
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
            if let shortlist = head.shortlist {
                // Shortlist approximate path: single-pass int6/int8 read over listed rows only.
                let listed = approx.approximateBaseLogits(
                    flat, bits: Self.dsparkBaseBits, rows: shortlist.rows
                ).reshaped(batch, steps, -1)
                return .init(
                    baseLogits: nil, context: context, rows: Self.topKRefine > 0 ? rows : nil,
                    listedLogits: listed)
            }
            // Fast approximate path: single-pass int6/int8 read over shared codes6/codes8 (zero extra weights).
            let base = approx.approximateBaseLogits(flat, bits: Self.dsparkBaseBits)
                .reshaped(batch, steps, -1)
            return .init(
                baseLogits: base, context: context, rows: Self.topKRefine > 0 ? rows : nil)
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
            let rnnStateW = rnnStateWeightBF16
        {
            let prev = previous.reshaped(batch).asType(.int32), tgsPerB = r / 4
            let out = Self.runCached(11, batch, r, 0, 0, [
                state, prev, context, markovHead.tokenEmbedding.weight, rnnStateW,
            ]) {
                Self.markovGruKernel.prepare(
                    template: [("R", r)],
                    grid: (batch * tgsPerB * 128, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[batch, r], [batch, r]], outputDTypes: [.bfloat16, .bfloat16])
            }
            return (out[0], out[1])
        }
        let embedded = markovHead.tokenEmbedding(previous.reshaped(-1))
        let inputs = concatenated([state, embedded], axis: -1).asType(.float32)
        let stateW = rnnStateWeight ?? rnnStateWeightBF16!.asType(.float32).transposed()
        let raw = context + matmul(inputs, stateW)
        let gate = sigmoid(raw[0..., 0 ..< r].asType(dtype))
        let candidate = tanh(raw[0..., r ..< (2 * r)].asType(dtype))
        let out = raw[0..., (2 * r)...].asType(dtype)
        let next = gate * state + (1 - gate) * candidate
        return (next, tanh(out))
    }

    /// One recurrence step with optional GPU early-exit (`inProb < gateParams[3]`) on `#155`'s
    /// 64-TG `uint4` BF16 Markov GRU kernel.
    func markovStepEarly(
        state: MLXArray, previous: MLXArray, context: MLXArray,
        inProb: MLXArray?, gateParams: MLXArray
    ) -> (state: MLXArray, latent: MLXArray) {
        let r = configuration.markovRank
        let batch = state.dim(0)
        if let inProb, Self.fusedKernelsEnabled, r == 256, state.dtype == .bfloat16,
            dtype == .bfloat16, markovHead.tokenEmbedding.weight.dtype == .bfloat16,
            context.dtype == .float32, let rnnStateW = rnnStateWeightBF16
        {
            let prev = previous.reshaped(batch).asType(.int32), tgsPerB = r / 4
            let out = Self.runCached(15, batch, r, 0, 0, [
                state, prev, context, markovHead.tokenEmbedding.weight, rnnStateW, inProb,
                gateParams,
            ]) {
                Self.markovGruEarlyKernel.prepare(
                    template: [("R", r)],
                    grid: (batch * tgsPerB * 128, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[batch, r], [batch, r]], outputDTypes: [.bfloat16, .bfloat16])
            }
            return (out[0], out[1])
        }
        return markovStep(state: state, previous: previous, context: context)
    }

    /// Cached 4-float GPU gate parameter vector `[softcap, slope, bias, earlyStopProb]`.
    private static let confidenceGateParamsLock = NSLock()
    nonisolated(unsafe) private static var cachedGateParams: [Float: MLXArray] = [:]

    func confidenceGateParams() -> MLXArray {
        let cap = configuration.finalLogitSoftcapping
        return Self.confidenceGateParamsLock.withLock {
            if let hit = Self.cachedGateParams[cap] { return hit }
            let arr = MLXArray([
                cap,
                Float(CBv2MTPConfidenceGate.slope),
                Float(CBv2MTPConfidenceGate.bias),
                CBv2MTPConfidenceGate.earlyStopProb,
            ])
            eval(arr)
            Self.cachedGateParams[cap] = arr
            return arr
        }
    }

    /// Whether the fused drafter head can emit exact top-2 margins for confidence gating.
    func supportsConfidenceMargins(head: Inkling2DSparkFoldedHead) -> Bool {
        guard Self.fusedKernelsEnabled, configuration.markovRank == 256, head.certified == nil
        else { return false }
        if let sl = head.shortlist {
            return sl.foldBias.dtype == .bfloat16
        }
        return head.foldBias.dtype == .bfloat16
            && (head.foldWeightQ != nil || head.foldWeight.dtype == .bfloat16)
    }

    /// Greedy draft id `[1]` int32, softcapped exact top-2 margin `[1]` fp32, and cumulative
    /// acceptance probability `[1]` fp32 with optional GPU early-exit (`inProb != nil`).
    func draftTokenAndMargin(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead, inProb: MLXArray?, gateParams: MLXArray
    ) -> (token: MLXArray, margin: MLXArray, outProb: MLXArray)? {
        let base: MLXArray
        let shortlist: Inkling2DSparkShortlist?
        if let sl = head.shortlist, let listed = plan.listedLogits {
            base = listed[0..., step, 0...]
            shortlist = sl
        } else if head.certified == nil, let baseAll = plan.baseLogits {
            base = baseAll[0..., step, 0...]
            shortlist = nil
        } else {
            return nil
        }
        return draftTokenAndMargin(
            base: base, latent: latent, head: head, hiddenRow: plan.rows?[0..., step, 0...],
            shortlist: shortlist, inProb: inProb, gateParams: gateParams)
    }

    func draftTokenAndMargin(
        base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead,
        hiddenRow: MLXArray? = nil, shortlist: Inkling2DSparkShortlist? = nil,
        inProb: MLXArray? = nil, gateParams: MLXArray
    ) -> (token: MLXArray, margin: MLXArray, outProb: MLXArray)? {
        let c = configuration
        guard Self.fusedKernelsEnabled, c.markovRank == 256,
            base.dtype == .bfloat16, latent.dtype == .bfloat16
        else { return nil }
        let batch = base.dim(0)
        let nPad = base.dim(1)
        let vocabCount: Int
        let groups: Int
        let bits: Int
        let wInput: MLXArray
        let sInput: MLXArray
        let bInput: MLXArray
        let biasInput: MLXArray
        let hasMap: Bool
        if let shortlist {
            guard shortlist.foldBias.dtype == .bfloat16, nPad >= shortlist.count else { return nil }
            vocabCount = shortlist.count
            groups = vocabCount >= 8192 ? 256 : max(1, (vocabCount + 31) / 32)
            bits = shortlist.bits
            wInput = shortlist.foldWeight
            sInput = shortlist.foldScales
            bInput = shortlist.foldBiases
            biasInput = shortlist.foldBias
            hasMap = true
        } else if head.foldBias.dtype == .bfloat16 {
            vocabCount = c.vocabularySize
            groups = 512
            biasInput = head.foldBias
            hasMap = false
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
                return nil
            }
        } else {
            return nil
        }
        let hasEarly = inProb != nil
        let probIn = inProb ?? gateParams
        let topK = Self.topKRefine
        if topK > 0, Self.dsparkBaseBits < 16, let hiddenRow,
            hiddenRow.dtype == .bfloat16, head.unembedding.dtype == .bfloat16,
            head.foldWeight.dtype == .bfloat16, head.foldBias.dtype == .bfloat16,
            hiddenRow.dim(1) == head.unembedding.dim(1),
            hiddenRow.dim(1) % 8 == 0, hiddenRow.dim(1) <= 4096,
            head.unembedding.dim(0) >= c.vocabularySize,
            head.foldWeight.dim(0) >= c.vocabularySize,
            head.foldWeight.dim(1) == 256
        {
            let outPerTg = 4, totalCands = groups * outPerTg
            let partKey = (groups << 12) | (bits << 4) | outPerTg
            let part: [MLXArray]
            if let inProb {
                part = Self.runCached(
                    16, batch, vocabCount, nPad, partKey,
                    [base, latent, biasInput, wInput, sInput, bInput, inProb, gateParams]
                ) {
                    Self.foldArgmaxPartEarlyKernel.prepare(
                        template: [
                            ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups),
                            ("BITS", bits), ("OUT_PER_TG", outPerTg),
                        ],
                        grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[batch * totalCands], [batch * totalCands]],
                        outputDTypes: [.float32, .uint32])
                }
            } else {
                part = Self.runCached(
                    12, batch, vocabCount, nPad, partKey,
                    [base, latent, biasInput, wInput, sInput, bInput]
                ) {
                    Self.foldArgmaxPartKernel.prepare(
                        template: [
                            ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups),
                            ("BITS", bits), ("OUT_PER_TG", outPerTg),
                        ],
                        grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[batch * totalCands], [batch * totalCands]],
                        outputDTypes: [.float32, .uint32])
                }
            }
            let refineKey = (hiddenRow.dim(1) << 2) | (hasMap ? 2 : 0) | (hasEarly ? 1 : 0)
            let out = Self.runCached(
                17, batch, totalCands, topK, refineKey,
                [
                    part[0], part[1], head.unembedding, hiddenRow, head.foldWeight, latent,
                    head.foldBias, shortlist?.rows ?? part[1], gateParams, probIn,
                ]
            ) {
                Self.exactTopKArgmaxMarginKernel.prepare(
                    template: [
                        ("M", totalCands), ("K_TOP", topK), ("K_DIM", hiddenRow.dim(1)),
                        ("HAS_MAP", hasMap), ("HAS_EARLY", hasEarly),
                    ],
                    grid: (batch * 512, 1, 1), threadGroup: (512, 1, 1),
                    outputShapes: [[batch], [batch], [batch]],
                    outputDTypes: [.int32, .float32, .float32])
            }
            return (out[0], out[1], out[2])
        }
        let outPerTg = 2, totalCands = groups * outPerTg
        let partKey = (groups << 12) | (bits << 4) | outPerTg
        let part: [MLXArray]
        if let inProb {
            part = Self.runCached(
                16, batch, vocabCount, nPad, partKey,
                [base, latent, biasInput, wInput, sInput, bInput, inProb, gateParams]
            ) {
                Self.foldArgmaxPartEarlyKernel.prepare(
                    template: [
                        ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups),
                        ("BITS", bits), ("OUT_PER_TG", outPerTg),
                    ],
                    grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch * totalCands], [batch * totalCands]],
                    outputDTypes: [.float32, .uint32])
            }
        } else {
            part = Self.runCached(
                12, batch, vocabCount, nPad, partKey,
                [base, latent, biasInput, wInput, sInput, bInput]
            ) {
                Self.foldArgmaxPartKernel.prepare(
                    template: [
                        ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups),
                        ("BITS", bits), ("OUT_PER_TG", outPerTg),
                    ],
                    grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch * totalCands], [batch * totalCands]],
                    outputDTypes: [.float32, .uint32])
            }
        }
        let finalKey = (hasMap ? 2 : 0) | (hasEarly ? 1 : 0)
        let out = Self.runCached(
            18, batch, totalCands, finalKey, 0,
            [part[0], part[1], shortlist?.rows ?? part[1], gateParams, probIn]
        ) {
            Self.foldArgmaxFinalMarginKernel.prepare(
                template: [("M", totalCands), ("HAS_MAP", hasMap), ("HAS_EARLY", hasEarly)],
                grid: (batch * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[batch], [batch], [batch]],
                outputDTypes: [.int32, .float32, .float32])
        }
        return (out[0], out[1], out[2])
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
    func draftTokens(
        base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead,
        hiddenRow: MLXArray? = nil, shortlist: Inkling2DSparkShortlist? = nil
    ) -> MLXArray {
        let c = configuration
        if Self.fusedKernelsEnabled, c.markovRank == 256,
            base.dtype == .bfloat16, latent.dtype == .bfloat16
        {
            let batch = base.dim(0)
            let nPad = base.dim(1)
            let vocabCount: Int
            let groups: Int
            let bits: Int
            let wInput: MLXArray
            let sInput: MLXArray
            let bInput: MLXArray
            let biasInput: MLXArray
            let hasMap: Bool
            if let shortlist {
                guard shortlist.foldBias.dtype == .bfloat16, nPad >= shortlist.count else {
                    return shortlist.draftTokens(base: base, latent: latent)
                }
                vocabCount = shortlist.count
                groups = vocabCount >= 8192 ? 256 : max(1, (vocabCount + 31) / 32)
                bits = shortlist.bits
                wInput = shortlist.foldWeight
                sInput = shortlist.foldScales
                bInput = shortlist.foldBiases
                biasInput = shortlist.foldBias
                hasMap = true
            } else if head.foldBias.dtype == .bfloat16 {
                vocabCount = c.vocabularySize
                groups = 512
                biasInput = head.foldBias
                hasMap = false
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
            } else {
                return argMax(draftLogits(base: base, latent: latent, head: head), axis: -1)
                    .asType(.int32)
            }
            let topK = Self.topKRefine
            if topK > 0, Self.dsparkBaseBits < 16, let hiddenRow,
                hiddenRow.dtype == .bfloat16, head.unembedding.dtype == .bfloat16,
                head.foldWeight.dtype == .bfloat16, head.foldBias.dtype == .bfloat16,
                hiddenRow.dim(1) == head.unembedding.dim(1),
                hiddenRow.dim(1) % 8 == 0, hiddenRow.dim(1) <= 4096,
                head.unembedding.dim(0) >= c.vocabularySize,
                head.foldWeight.dim(0) >= c.vocabularySize,
                head.foldWeight.dim(1) == 256
            {
                let outPerTg = 4, totalCands = groups * outPerTg
                let part = Self.runCached(
                    12, batch, vocabCount, nPad, (groups << 12) | (bits << 4) | outPerTg,
                    [base, latent, biasInput, wInput, sInput, bInput]
                ) {
                    Self.foldArgmaxPartKernel.prepare(
                        template: [
                            ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups),
                            ("BITS", bits), ("OUT_PER_TG", outPerTg),
                        ],
                        grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[batch * totalCands], [batch * totalCands]],
                        outputDTypes: [.float32, .uint32])
                }
                return Self.runCached(
                    13, batch, totalCands, topK, (hiddenRow.dim(1) << 1) | (hasMap ? 1 : 0),
                    [
                        part[0], part[1], head.unembedding, hiddenRow, head.foldWeight, latent,
                        head.foldBias, shortlist?.rows ?? part[1],
                    ]
                ) {
                    Self.exactTopKArgmaxKernel.prepare(
                        template: [
                            ("M", totalCands), ("K_TOP", topK), ("K_DIM", hiddenRow.dim(1)),
                            ("HAS_MAP", hasMap),
                        ],
                        grid: (batch * 512, 1, 1), threadGroup: (512, 1, 1),
                        outputShapes: [[batch]], outputDTypes: [.int32])
                }[0]
            }
            let part = Self.runCached(
                12, batch, vocabCount, nPad, (groups << 12) | (bits << 4) | 1,
                [base, latent, biasInput, wInput, sInput, bInput]
            ) {
                Self.foldArgmaxPartKernel.prepare(
                    template: [
                        ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups), ("BITS", bits),
                        ("OUT_PER_TG", 1),
                    ],
                    grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch * groups], [batch * groups]],
                    outputDTypes: [.float32, .uint32])
            }
            return Self.runCached(
                14, batch, groups, hasMap ? 1 : 0, 0,
                [part[0], part[1], shortlist?.rows ?? part[1]]
            ) {
                Self.foldArgmaxFinalKernel.prepare(
                    template: [("GROUPS", groups), ("HAS_MAP", hasMap)],
                    grid: (batch * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch]], outputDTypes: [.int32])
            }[0]
        }
        if let shortlist {
            return shortlist.draftTokens(base: base, latent: latent)
        }
        return argMax(draftLogits(base: base, latent: latent, head: head), axis: -1).asType(.int32)
    }

    /// Greedy draft ids [B] int32 of Markov step `step`: shortlist-accelerated approximate + exact
    /// top-K path when active, certified candidates when the plan holds bounds, else full vocab.
    func draftTokens(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead
    ) -> MLXArray {
        if let shortlist = head.shortlist, let listed = plan.listedLogits {
            return draftTokens(
                base: listed[0..., step, 0...], latent: latent, head: head,
                hiddenRow: plan.rows?[0..., step, 0...], shortlist: shortlist)
        }
        guard let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        else {
            return draftTokens(
                base: plan.baseLogits![0..., step, 0...], latent: latent, head: head,
                hiddenRow: plan.rows?[0..., step, 0...])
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
