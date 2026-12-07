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

/// Inference-only concatenated projection weights for DSpark (`fusedQKV`, `fusedKV`,
/// `fusedKVContext`, `fusedGateUp`). Non-`@ModuleInfo` so checkpoint keys/loading are untouched.
final class Inkling2DSparkFusedLinear: @unchecked Sendable {
    enum Storage {
        case dense(weight: MLXArray)
        case quantized(
            weight: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int,
            mode: QuantizationMode)
    }
    let storage: Storage
    let splits: [Int]

    init?(_ layers: [Linear]) {
        guard layers.count >= 2, layers.allSatisfy({ $0.bias == nil }) else { return nil }
        var offsets: [Int] = []
        var total = 0
        if let q0 = layers[0] as? QuantizedLinear {
            var ws: [MLXArray] = []
            var ss: [MLXArray] = []
            var bs: [MLXArray] = []
            let hasBias = q0.biases != nil
            for l in layers {
                guard let q = l as? QuantizedLinear,
                    q.groupSize == q0.groupSize, q.bits == q0.bits, q.mode == q0.mode,
                    (q.biases != nil) == hasBias
                else { return nil }
                ws.append(q.weight)
                ss.append(q.scales)
                if let b = q.biases { bs.append(b) }
                total += q.weight.dim(0)
                offsets.append(total)
            }
            let wCat = concatenated(ws, axis: 0)
            let sCat = concatenated(ss, axis: 0)
            let bCat = hasBias ? concatenated(bs, axis: 0) : nil
            if let bCat { eval(wCat, sCat, bCat) } else { eval(wCat, sCat) }
            storage = .quantized(
                weight: wCat, scales: sCat, biases: bCat,
                groupSize: q0.groupSize, bits: q0.bits, mode: q0.mode)
            splits = Array(offsets.dropLast())
            return
        }
        guard layers.allSatisfy({ ObjectIdentifier(type(of: $0)) == ObjectIdentifier(Linear.self) })
        else { return nil }
        let dt = layers[0].weight.dtype
        guard layers.allSatisfy({ $0.weight.dtype == dt }) else { return nil }
        var ws: [MLXArray] = []
        for l in layers {
            ws.append(l.weight)
            total += l.weight.dim(0)
            offsets.append(total)
        }
        let wCat = concatenated(ws, axis: 0)
        eval(wCat)
        storage = .dense(weight: wCat)
        splits = Array(offsets.dropLast())
    }

    @inline(__always)
    func projectRaw(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let w):
            return matmul(x, w.transposed())
        case .quantized(let w, let s, let b, let gs, let bits, let mode):
            return quantizedMM(
                x, w, scales: s, biases: b, transpose: true, groupSize: gs, bits: bits, mode: mode)
        }
    }

    func project(_ x: MLXArray) -> [MLXArray] {
        return split(projectRaw(x), indices: splits, axis: -1)
    }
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

    var _fusedQKV: Inkling2DSparkFusedLinear?
    var _fusedKV: Inkling2DSparkFusedLinear?
    var _fusedKVContext: Inkling2DSparkFusedLinear?

    func rebuildFused() {
        _fusedQKV = Inkling2DSparkFusedLinear([qProj, kProj, vProj])
        _fusedKV = Inkling2DSparkFusedLinear([kProj, vProj])
        _fusedKVContext = Inkling2DSparkFusedLinear([kProjContext, vProjContext])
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

    var _fusedGateUp: Inkling2DSparkFusedLinear?

    func rebuildFused() {
        _fusedGateUp = Inkling2DSparkFusedLinear([gateProj, upProj])
    }

    init(_ c: Inkling2DSparkConfiguration) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if Inkling2DSparkModel.dsparkFusedProjEnabled, Inkling2DSparkModel.dsparkMetalFuseEnabled,
            let fused = _fusedGateUp
        {
            return downProj(Inkling2DSparkModel.fusedSiluMul(fused.projectRaw(x)))
        }
        let gate: MLXArray
        let up: MLXArray
        if Inkling2DSparkModel.dsparkFusedProjEnabled, let fused = _fusedGateUp {
            let parts = fused.project(x)
            gate = parts[0].asType(.float32)
            up = parts[1].asType(.float32)
        } else {
            gate = gateProj(x).asType(.float32)
            up = upProj(x).asType(.float32)
        }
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

    /// Concatenated DSpark projections (`_fusedQKV`, `_fusedKV`, `_fusedKVContext`, `_fusedGateUp`;
    /// `-11` `quantizedMM` launches/round; `DARKBLOOM_INKLING2_DSPARK_FUSED_PROJ=0` off).
    static let dsparkFusedProjEnabled: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FUSED_PROJ"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }()

    /// Zero-JIT fused DSpark Metal kernels (mixFeatures, addNorm, siluMul, QKV/KV/Q Norm+RoPE+Transpose;
    /// opt-in via `DARKBLOOM_INKLING2_DSPARK_METAL_FUSE=1`, default off — M4 ABAB showed flat vs `FUSED_PROJ=1`).
    static let dsparkMetalFuseEnabled: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_METAL_FUSE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty
        else { return false }
        return ["1", "true", "on", "yes"].contains(raw)
    }()

    private var _cachedEpsPrm: MLXArray?

    func rebuildFusedProjections() {
        guard Self.dsparkFusedProjEnabled else { return }
        for layer in layers {
            layer.attention.rebuildFused()
            layer.mlp.rebuildFused()
        }
    }

    static let mixFeaturesNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_features_norm",
        inputNames: ["features", "alpha", "weight", "prm"],
        outputNames: ["out"],
        source: """
            const uint n = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            float vals[MAX_E];
            float ss = 0.0f;
            int count = 0;
            const size_t base = size_t(n) * uint(F) * uint(H);
            for (uint d = tid; d < uint(H); d += 256u) {
                float acc = 0.0f;
                for (uint tap = 0u; tap < uint(F); ++tap) {
                    acc += float(features[base + size_t(tap) * uint(H) + d]) * alpha[tap];
                }
                vals[count++] = acc;
                ss += acc * acc;
            }
            ss = simd_sum(ss);
            threadgroup float tg[8];
            if (lane == 0u) { tg[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { total += tg[s]; }
            const float inv = metal::precise::rsqrt(total / float(H) + prm[0]);
            int k = 0;
            const size_t outBase = size_t(n) * uint(H);
            for (uint d = tid; d < uint(H); d += 256u) {
                out[outBase + d] = static_cast<T>(vals[k++] * inv * float(weight[d]));
            }
            """)

    static let addRMSNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_rmsnorm",
        inputNames: ["x", "residual", "weight", "prm"],
        outputNames: ["normed", "resOut"],
        source: """
            const uint r = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            float vals[MAX_E];
            float ss = 0.0f;
            int count = 0;
            const size_t base = size_t(r) * uint(H);
            for (uint d = tid; d < uint(H); d += 256u) {
                const float s = float(residual[base + d]) + float(x[base + d]);
                resOut[base + d] = static_cast<T>(s);
                vals[count++] = s;
                ss += s * s;
            }
            ss = simd_sum(ss);
            threadgroup float tg[8];
            if (lane == 0u) { tg[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { total += tg[s]; }
            const float inv = metal::precise::rsqrt(total / float(H) + prm[0]);
            int k = 0;
            for (uint d = tid; d < uint(H); d += 256u) {
                normed[base + d] = static_cast<T>(vals[k++] * inv * float(weight[d]));
            }
            """)

    static let siluMulKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_silu_mul",
        inputNames: ["gu"],
        outputNames: ["out"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = thread_position_in_grid.y;
            if (i >= uint(I)) { return; }
            const size_t base = size_t(r) * uint(2 * I);
            const float g = float(gu[base + i]);
            const float u = float(gu[base + uint(I) + i]);
            const float sg = g * (1.0f / (1.0f + metal::exp(-g)));
            out[size_t(r) * uint(I) + i] = static_cast<T>(sg * u);
            """)

    static func fusedSiluMul(_ gu: MLXArray) -> MLXArray {
        let shape = gu.shape
        let twoI = shape[shape.count - 1]
        let inter = twoI / 2
        let rows = gu.size / twoI
        let out = siluMulKernel(
            [gu.reshaped(rows, twoI)],
            template: [("T", gu.dtype), ("I", inter)],
            grid: ((inter + 255) / 256 * 256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, inter]],
            outputDTypes: [gu.dtype])[0]
        var outShape = shape
        outShape[outShape.count - 1] = inter
        return out.reshaped(outShape)
    }

    static let qkvNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_qkv_norm_rope",
        inputNames: ["qkv", "qWeight", "kWeight", "freqs", "offsets", "prm"],
        outputNames: ["qOut", "kOut", "vOut"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint h = threadgroup_position_in_grid.y;
            const uint bt = threadgroup_position_in_grid.z;
            const uint tlen = uint(qkv_shape[1]);
            const uint b = bt / tlen;
            const uint t = bt % tlen;
            const uint totalH = uint(QH) + 2u * uint(KVH);
            const size_t inBase = (size_t(bt) * totalH + size_t(h)) * 128u;
            const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
            if (h >= uint(QH) + uint(KVH)) {
                const uint vh = h - uint(QH) - uint(KVH);
                const size_t vBase = ((size_t(b) * uint(KVH) + size_t(vh)) * tlen + size_t(t)) * 128u;
                vOut[vBase + d0] = qkv[inBase + d0];
                vOut[vBase + d1] = qkv[inBase + d1];
                vOut[vBase + d2] = qkv[inBase + d2];
                vOut[vBase + d3] = qkv[inBase + d3];
                return;
            }
            const bool isQ = (h < uint(QH));
            const device WT* nw = isQ ? qWeight : kWeight;
            const float v0 = float(qkv[inBase + d0]);
            const float v1 = float(qkv[inBase + d1]);
            const float v2 = float(qkv[inBase + d2]);
            const float v3 = float(qkv[inBase + d3]);
            const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + prm[0]);
            const float x0 = float(static_cast<T>(v0 * inv * float(nw[d0])));
            const float x1 = float(static_cast<T>(v1 * inv * float(nw[d1])));
            const float x2 = float(static_cast<T>(v2 * inv * float(nw[d2])));
            const float x3 = float(static_cast<T>(v3 * inv * float(nw[d3])));
            const float L = float(offsets[b] + int(t));
            const float th0 = L * (1.0f / freqs[d0]);
            const float th1 = L * (1.0f / freqs[d1]);
            const float c0 = metal::fast::cos(th0), s0 = metal::fast::sin(th0);
            const float c1 = metal::fast::cos(th1), s1 = metal::fast::sin(th1);
            if (isQ) {
                const size_t qBase = ((size_t(b) * uint(QH) + size_t(h)) * tlen + size_t(t)) * 128u;
                qOut[qBase + d0] = static_cast<T>(x0 * c0 - x2 * s0);
                qOut[qBase + d2] = static_cast<T>(x0 * s0 + x2 * c0);
                qOut[qBase + d1] = static_cast<T>(x1 * c1 - x3 * s1);
                qOut[qBase + d3] = static_cast<T>(x1 * s1 + x3 * c1);
            } else {
                const uint kh = h - uint(QH);
                const size_t kBase = ((size_t(b) * uint(KVH) + size_t(kh)) * tlen + size_t(t)) * 128u;
                kOut[kBase + d0] = static_cast<T>(x0 * c0 - x2 * s0);
                kOut[kBase + d2] = static_cast<T>(x0 * s0 + x2 * c0);
                kOut[kBase + d1] = static_cast<T>(x1 * c1 - x3 * s1);
                kOut[kBase + d3] = static_cast<T>(x1 * s1 + x3 * c1);
            }
            """)

    static let kvNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_kv_norm_rope",
        inputNames: ["kv", "kWeight", "freqs", "offsets", "prm"],
        outputNames: ["kOut", "vOut"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint h = threadgroup_position_in_grid.y;
            const uint bt = threadgroup_position_in_grid.z;
            const uint tlen = uint(kv_shape[1]);
            const uint b = bt / tlen;
            const uint t = bt % tlen;
            const size_t inBase = (size_t(bt) * (2u * uint(KVH)) + size_t(h)) * 128u;
            const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
            if (h >= uint(KVH)) {
                const uint vh = h - uint(KVH);
                const size_t vBase = ((size_t(b) * uint(KVH) + size_t(vh)) * tlen + size_t(t)) * 128u;
                vOut[vBase + d0] = kv[inBase + d0];
                vOut[vBase + d1] = kv[inBase + d1];
                vOut[vBase + d2] = kv[inBase + d2];
                vOut[vBase + d3] = kv[inBase + d3];
                return;
            }
            const float v0 = float(kv[inBase + d0]);
            const float v1 = float(kv[inBase + d1]);
            const float v2 = float(kv[inBase + d2]);
            const float v3 = float(kv[inBase + d3]);
            const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + prm[0]);
            const float x0 = float(static_cast<T>(v0 * inv * float(kWeight[d0])));
            const float x1 = float(static_cast<T>(v1 * inv * float(kWeight[d1])));
            const float x2 = float(static_cast<T>(v2 * inv * float(kWeight[d2])));
            const float x3 = float(static_cast<T>(v3 * inv * float(kWeight[d3])));
            const float L = float(offsets[b] + int(t));
            const float th0 = L * (1.0f / freqs[d0]);
            const float th1 = L * (1.0f / freqs[d1]);
            const float c0 = metal::fast::cos(th0), s0 = metal::fast::sin(th0);
            const float c1 = metal::fast::cos(th1), s1 = metal::fast::sin(th1);
            const size_t kBase = ((size_t(b) * uint(KVH) + size_t(h)) * tlen + size_t(t)) * 128u;
            kOut[kBase + d0] = static_cast<T>(x0 * c0 - x2 * s0);
            kOut[kBase + d2] = static_cast<T>(x0 * s0 + x2 * c0);
            kOut[kBase + d1] = static_cast<T>(x1 * c1 - x3 * s1);
            kOut[kBase + d3] = static_cast<T>(x1 * s1 + x3 * c1);
            """)

    static let qNormRoPEKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q_norm_rope",
        inputNames: ["q", "qWeight", "freqs", "offsets", "prm"],
        outputNames: ["qOut"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint h = threadgroup_position_in_grid.y;
            const uint bt = threadgroup_position_in_grid.z;
            const uint tlen = uint(q_shape[1]);
            const uint b = bt / tlen;
            const uint t = bt % tlen;
            const size_t inBase = (size_t(bt) * uint(QH) + size_t(h)) * 128u;
            const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
            const float v0 = float(q[inBase + d0]);
            const float v1 = float(q[inBase + d1]);
            const float v2 = float(q[inBase + d2]);
            const float v3 = float(q[inBase + d3]);
            const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + prm[0]);
            const float x0 = float(static_cast<T>(v0 * inv * float(qWeight[d0])));
            const float x1 = float(static_cast<T>(v1 * inv * float(qWeight[d1])));
            const float x2 = float(static_cast<T>(v2 * inv * float(qWeight[d2])));
            const float x3 = float(static_cast<T>(v3 * inv * float(qWeight[d3])));
            const float L = float(offsets[b] + int(t));
            const float th0 = L * (1.0f / freqs[d0]);
            const float th1 = L * (1.0f / freqs[d1]);
            const float c0 = metal::fast::cos(th0), s0 = metal::fast::sin(th0);
            const float c1 = metal::fast::cos(th1), s1 = metal::fast::sin(th1);
            const size_t qBase = ((size_t(b) * uint(QH) + size_t(h)) * tlen + size_t(t)) * 128u;
            qOut[qBase + d0] = static_cast<T>(x0 * c0 - x2 * s0);
            qOut[qBase + d2] = static_cast<T>(x0 * s0 + x2 * c0);
            qOut[qBase + d1] = static_cast<T>(x1 * c1 - x3 * s1);
            qOut[qBase + d3] = static_cast<T>(x1 * s1 + x3 * c1);
            """)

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
        _cachedEpsPrm = MLXArray([Float(c.rmsNormEps), 0, 0, 0, 0, 0, 0, 0])
        eval(
            fuseAlpha!, ropeFrequencies!, rnnStateWeight!, rnnContextWeight!, rnnBias!,
            _cachedEpsPrm!)
        rebuildFusedProjections()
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
        if Self.dsparkMetalFuseEnabled, n > 0, c.hiddenSize <= 4096, let epsPrm = _cachedEpsPrm,
            features.dtype == dtype
        {
            let maxE = (c.hiddenSize + 255) / 256
            return Self.mixFeaturesNormKernel(
                [features.reshaped(n, c.featureCount, c.hiddenSize), fuseAlpha![row], weight, epsPrm],
                template: [
                    ("T", dtype), ("WT", weight.dtype), ("F", c.featureCount),
                    ("H", c.hiddenSize), ("MAX_E", maxE),
                ],
                grid: (256, n, 1),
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
        if Self.dsparkFusedProjEnabled, Self.dsparkMetalFuseEnabled, n > 0, c.headDim == 128,
            let fused = layer.attention._fusedKVContext, let epsPrm = _cachedEpsPrm,
            let freqs = ropeFrequencies
        {
            let kvRaw = fused.projectRaw(context).reshaped(1, n, 2 * c.numKeyValueHeads * 128)
            let off = MLXArray([Int32(start)])
            let out = Self.kvNormRoPEKernel(
                [kvRaw, layer.attention.kNormContext.weight, freqs, off, epsPrm],
                template: [
                    ("T", dtype), ("WT", layer.attention.kNormContext.weight.dtype),
                    ("KVH", c.numKeyValueHeads),
                ],
                grid: (32, 2 * c.numKeyValueHeads, n),
                threadGroup: (32, 1, 1),
                outputShapes: [
                    [1, c.numKeyValueHeads, n, 128], [1, c.numKeyValueHeads, n, 128],
                ],
                outputDTypes: [dtype, dtype])
            return (out[0], out[1])
        }
        var keys: MLXArray
        let values: MLXArray
        if Self.dsparkFusedProjEnabled, let fused = layer.attention._fusedKVContext {
            let kv = fused.project(context)
            keys = kv[0].reshaped(1, n, c.numKeyValueHeads, c.headDim)
            values = kv[1].reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        } else {
            keys = layer.attention.kProjContext(context)
                .reshaped(1, n, c.numKeyValueHeads, c.headDim)
            values = layer.attention.vProjContext(context)
                .reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        }
        keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
            .asType(dtype).transposed(0, 2, 1, 3)
        return (rope(keys, offset: start), values)
    }

    // MARK: Block

    private func addNorm(_ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        let hDim = x.dim(-1)
        if Self.dsparkMetalFuseEnabled, hDim <= 4096, x.size > 0, let epsPrm = _cachedEpsPrm,
            x.dtype == dtype, residual.dtype == dtype
        {
            let rows = x.size / hDim
            let maxE = (hDim + 255) / 256
            let out = Self.addRMSNormKernel(
                [x.reshaped(rows, hDim), residual.reshaped(rows, hDim), weight, epsPrm],
                template: [
                    ("T", dtype), ("WT", weight.dtype), ("H", hDim), ("MAX_E", maxE),
                ],
                grid: (256, rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows, hDim], [rows, hDim]],
                outputDTypes: [dtype, dtype])
            return (out[0].reshaped(x.shape), out[1].reshaped(x.shape))
        }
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
    /// `N == block`.
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        lastPositions: Range<Int>? = nil,
        pagedContexts: [CBv2DSparkPagedContext]? = nil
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
        let offsets = MLXArray(positions.map { Int32($0) })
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
            var q: MLXArray
            var k: MLXArray
            let v: MLXArray
            let shift = rows.lowerBound
            if Self.dsparkFusedProjEnabled, Self.dsparkMetalFuseEnabled, c.headDim == 128,
                let epsPrm = _cachedEpsPrm, let freqs = ropeFrequencies,
                attention.qNorm.weight.dtype == attention.kNorm.weight.dtype,
                !partial, let fusedQKV = attention._fusedQKV
            {
                let qkvRaw = fusedQKV.projectRaw(h)
                let out = Self.qkvNormRoPEKernel(
                    [qkvRaw, attention.qNorm.weight, attention.kNorm.weight, freqs, offsets, epsPrm],
                    template: [
                        ("T", dtype), ("WT", attention.qNorm.weight.dtype),
                        ("QH", c.numAttentionHeads), ("KVH", c.numKeyValueHeads),
                    ],
                    grid: (32, c.numAttentionHeads + 2 * c.numKeyValueHeads, batch * block),
                    threadGroup: (32, 1, 1),
                    outputShapes: [
                        [batch, c.numAttentionHeads, block, 128],
                        [batch, c.numKeyValueHeads, block, 128],
                        [batch, c.numKeyValueHeads, block, 128],
                    ],
                    outputDTypes: [dtype, dtype, dtype])
                (q, k, v) = (out[0], out[1], out[2])
            } else if Self.dsparkFusedProjEnabled, Self.dsparkMetalFuseEnabled, c.headDim == 128,
                let epsPrm = _cachedEpsPrm, let freqs = ropeFrequencies,
                partial, let fusedKV = attention._fusedKV
            {
                let qRaw = attention.qProj(h[0..., rows, 0...])
                let qOff = shift == 0 ? offsets : (offsets + MLXArray(Int32(shift)))
                q = Self.qNormRoPEKernel(
                    [qRaw, attention.qNorm.weight, freqs, qOff, epsPrm],
                    template: [
                        ("T", dtype), ("WT", attention.qNorm.weight.dtype),
                        ("QH", c.numAttentionHeads),
                    ],
                    grid: (32, c.numAttentionHeads, batch * n),
                    threadGroup: (32, 1, 1),
                    outputShapes: [[batch, c.numAttentionHeads, n, 128]],
                    outputDTypes: [dtype])[0]
                let kvRaw = fusedKV.projectRaw(h)
                let kvOut = Self.kvNormRoPEKernel(
                    [kvRaw, attention.kNorm.weight, freqs, offsets, epsPrm],
                    template: [
                        ("T", dtype), ("WT", attention.kNorm.weight.dtype),
                        ("KVH", c.numKeyValueHeads),
                    ],
                    grid: (32, 2 * c.numKeyValueHeads, batch * block),
                    threadGroup: (32, 1, 1),
                    outputShapes: [
                        [batch, c.numKeyValueHeads, block, 128],
                        [batch, c.numKeyValueHeads, block, 128],
                    ],
                    outputDTypes: [dtype, dtype])
                (k, v) = (kvOut[0], kvOut[1])
            } else {
                if Self.dsparkFusedProjEnabled, !partial, let fusedQKV = attention._fusedQKV {
                    let parts = fusedQKV.project(h)
                    q = parts[0].reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    k = parts[1].reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    v = parts[2].reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        .transposed(0, 2, 1, 3)
                } else if Self.dsparkFusedProjEnabled, let fusedKV = attention._fusedKV {
                    q = attention.qProj(partial ? h[0..., rows, 0...] : h)
                        .reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    let kv = fusedKV.project(h)
                    k = kv[0].reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    v = kv[1].reshaped(batch, block, c.numKeyValueHeads, c.headDim)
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
                if batch == 1 {
                    q = rope(q, offset: positions[0] + shift)
                    k = rope(k, offset: positions[0])
                } else {
                    q = rope(q, offsets: offsets + MLXArray(Int32(shift)))
                    k = rope(k, offsets: offsets)
                }
            }
            let output: MLXArray
            if batch == 1, let pCtx = pagedContexts?[index],
                let pagedOut = Inkling2DSparkPagedSDPA.attend(
                    queries: q, blkK: k, blkV: v, context: pCtx, scale: scale)
            {
                output = pagedOut
            } else {
                let context = contexts[index]
                let keys = concatenated([context.keys, k], axis: 2)
                let values = concatenated([context.values, v], axis: 2)
                // The mask is [B, 1, block, T + block] (sliced with Q) or
                // [B, 1, 1, T + block] (padding only, broadcast over Q).
                var mask = context.mask
                if partial, let m = mask, m.ndim == 4, m.dim(2) == block {
                    mask = m[0..., 0..., rows, 0...]
                }
                output = MLXFast.scaledDotProductAttention(
                    queries: q, keys: keys, values: values, scale: scale, mask: mask)
            }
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

    /// Recurrent context `[B, S, 3r]` fp32 for mask rows `rows` `[B, S, hidden]` (without unembed).
    func markovContext(rows: MLXArray, markovFeatures: MLXArray) -> MLXArray {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let f = broadcast(
            markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
        let inputs = concatenated([rows, f], axis: -1).asType(.float32)
        return rnnBias! + matmul(inputs, rnnContextWeight!)
    }

    /// ALGO-1 Step-0 algebraic linearity: `u0 = bf16(blockRow + hiddenOut(latent))`,
    /// eliminating Step-0's `foldWeight` projection + `base + bias` add AND eliminating
    /// 4-bit `foldWeight` quantization noise on `d0_1`.
    func foldedStepHidden(blockRow: MLXArray, latent: MLXArray) -> MLXArray {
        let hw = markovHead.hiddenOut.weight.asType(.float32)
        let hb = markovHead.hiddenOut.bias!.asType(.float32)
        let delta = addMM(hb, latent.asType(.float32), hw.transposed())
        return (blockRow.asType(.float32) + delta).asType(blockRow.dtype)
    }

    /// Computes base logits `[B, S, N]` for pre-folded rows (`step 0 = u0`, `steps 1... = block[1...]`)
    /// in ONE single `proxyDot` (or `baseProduct`) pass.
    func markovBaseLogits(rows: MLXArray, head: Inkling2DSparkFoldedHead) -> MLXArray {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let flat = rows.reshaped(batch * steps, hidden)
        if let proxyHead = head.proxyHead, flat.dtype == .bfloat16,
            (1 ... 64).contains(batch * steps),
            proxyHead.columns == hidden, proxyHead.rows == head.unembedding.dim(0)
        {
            return proxyHead.proxyDot(flat).reshaped(batch, steps, -1)
        }
        return Self.baseProduct(flat, head.unembedding).reshaped(batch, steps, -1)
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

    /// Stage 1: Fused 1-pass `base + bias -> argMax` over `V` vocab entries
    /// (eliminates intermediate `[B, V]` write/read; 1.19x faster than `base + bias -> argMax`).
    static let argMaxSumPartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_argmax_sum_partial",
        inputNames: ["base", "bias"],
        outputNames: ["pVal", "pIdx"],
        source: """
            const uint b = threadgroup_position_in_grid.y;
            const uint g = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint stride = uint(GROUPS) * 256u;
            const size_t rowOff = size_t(b) * uint(PADDED);
            float v1 = -INFINITY;
            uint i1 = 0u;
            for (uint idx = g * 256u + tid; idx < uint(V); idx += stride) {
                const float x = float(base[rowOff + idx]) + float(bias[rowOff + idx]);
                if (!isnan(x) && (x > v1 || (x == v1 && idx < i1))) {
                    v1 = x;
                    i1 = idx;
                }
            }
            threadgroup float sv[256];
            threadgroup uint si[256];
            sv[tid] = v1; si[tid] = i1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float ov = sv[tid + s];
                    const uint oi = si[tid + s];
                    if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                        sv[tid] = ov;
                        si[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const size_t outAt = size_t(b) * uint(GROUPS) + g;
                pVal[outAt] = sv[0];
                pIdx[outAt] = si[0];
            }
            """)

    static let argMaxSumFinalizeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_argmax_sum_finalize",
        inputNames: ["pVal", "pIdx"],
        outputNames: ["tok"],
        source: """
            const uint b = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const size_t off = size_t(b) * uint(GROUPS) + tid;
            threadgroup float sv[GROUPS];
            threadgroup uint si[GROUPS];
            sv[tid] = pVal[off]; si[tid] = pIdx[off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = uint(GROUPS) >> 1; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float ov = sv[tid + s];
                    const uint oi = si[tid + s];
                    if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                        sv[tid] = ov;
                        si[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                tok[b] = int(si[0]);
            }
            """)

    /// Greedy draft ids [B] int32 via 1-pass fused `base + bias -> argMax` (eliminates `[B, V]` temp).
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let bias = foldBiasProduct(latent, head: head).asType(base.dtype)
        let batch = base.dim(0)
        let padded = base.dim(-1)
        let v = min(configuration.vocabularySize, padded)
        let groups = 128
        let partials = Self.argMaxSumPartialKernel(
            [base, bias],
            template: [("T", base.dtype), ("V", v), ("PADDED", padded), ("GROUPS", groups)],
            grid: (groups * 256, batch, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[batch, groups], [batch, groups]],
            outputDTypes: [.float32, .uint32])
        return Self.argMaxSumFinalizeKernel(
            partials,
            template: [("GROUPS", groups)],
            grid: (batch * groups, 1, 1),
            threadGroup: (groups, 1, 1),
            outputShapes: [[batch]],
            outputDTypes: [.int32])[0]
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
            model.rebuildFusedProjections()
        }
        return model
    }
}

/// H-SYS-2A: Zero-copy Split-K Paged SDPA for Inkling 2 DSpark (`B=1, D=128, NQ<=8`).
/// Reads context KV directly from `PagedSequenceKV` segments + block KV in one split pass,
/// eliminating 3x `row.snapshot()` gathers + 3x `concatenated([context.keys, k])` copies per round.
public enum Inkling2DSparkPagedSDPA {

    /// Kill-switch: `DARKBLOOM_INKLING2_DSPARK_PAGED_SDPA=0` reverts to snapshot+concat.
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_PAGED_SDPA"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    public static let partitionTokens = 64

    static let splitKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_paged_sdpa_split",
        inputNames: ["q", "blkK", "blkV", "seg0", "seg1", "tables", "info", "fence"],
        outputNames: ["partM", "partL", "partO"],
        source: """
            const int hq = int(threadgroup_position_in_grid.x);
            const int part = int(threadgroup_position_in_grid.y);
            const uint simd_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;

            const int ctx_start = info[0];
            const int ctx_len = info[1];
            const int table_len = info[2];
            const int num_parts = info[3];
            const float scale_log2 = as_type<float>(info[4]);
            const int nq = info[5];
            const int blk_len = info[6];
            const int gqa = info[7];
            const int kvh_count = info[8];
            const size_t voff0 = (size_t)uint(info[9]);
            const size_t voff1 = (size_t)uint(info[10]);
            const int kvh = hq / gqa;
            const int fence_guard = (fence[0] == 0x7fffffff) ? 1 : 0;

            const int total_len = ctx_len + blk_len + fence_guard;
            const int p_start = part * PTOK;
            const int p_end = min(p_start + PTOK, total_len);

            const int q0 = int(simd_id);
            const int q1 = int(simd_id) + 4;
            if (q0 >= nq) return;
            const bool has1 = (q1 < nq);

            const int d_off = int(lane) * 4;
            const size_t q_head_stride = (size_t)nq * uint(D);
            const float4 qv0 = dsp_load4(q + (size_t)hq * q_head_stride + (size_t)q0 * uint(D) + (size_t)d_off);
            const float4 qv1 = has1
                ? dsp_load4(q + (size_t)hq * q_head_stride + (size_t)q1 * uint(D) + (size_t)d_off)
                : float4(0.0f);

            float m0 = -INFINITY, l0 = 0.0f;
            float4 o0 = float4(0.0f);
            float m1 = -INFINITY, l1 = 0.0f;
            float4 o1 = float4(0.0f);

            const size_t page_elems = (size_t)kvh_count * 16u * uint(D);
            int cached_lpg = -1;
            int cached_entry = 0;

            for (int idx = p_start; idx < p_end; ++idx) {
                const device T* kp;
                const device T* vp;
                if (idx < ctx_len) {
                    const int abs_pos = ctx_start + idx;
                    const int lpg = (abs_pos >> 4) % table_len;
                    if (lpg != cached_lpg) {
                        cached_lpg = lpg;
                        cached_entry = tables[lpg];
                    }
                    const int b = min(cached_entry >> 24, 1);
                    const int lp = cached_entry & 0xFFFFFF;
                    const int slot = abs_pos & 15;
                    const device T* base_seg = (b == 1) ? seg1 : seg0;
                    const size_t voff = (b == 1) ? voff1 : voff0;
                    const size_t elem_off = (size_t)lp * page_elems
                        + ((size_t)kvh * 16u + (size_t)slot) * uint(D) + (size_t)d_off;
                    kp = base_seg + elem_off;
                    vp = kp + voff;
                } else {
                    const int b_idx = idx - ctx_len;
                    const size_t off = ((size_t)kvh * (size_t)blk_len + (size_t)b_idx) * uint(D) + (size_t)d_off;
                    kp = blkK + off;
                    vp = blkV + off;
                }

                const float4 kv = dsp_load4(kp);
                const float4 vv = dsp_load4(vp);

                const float s0 = simd_sum(dot(qv0, kv)) * scale_log2;
                if (idx == p_start) {
                    m0 = s0;
                    l0 = 1.0f;
                    o0 = vv;
                } else {
                    const float mn0 = max(m0, s0);
                    const float a0 = fast::exp2(m0 - mn0);
                    const float b0 = fast::exp2(s0 - mn0);
                    o0 = o0 * a0 + vv * b0;
                    l0 = l0 * a0 + b0;
                    m0 = mn0;
                }

                if (has1) {
                    const float s1 = simd_sum(dot(qv1, kv)) * scale_log2;
                    if (idx == p_start) {
                        m1 = s1;
                        l1 = 1.0f;
                        o1 = vv;
                    } else {
                        const float mn1 = max(m1, s1);
                        const float a1 = fast::exp2(m1 - mn1);
                        const float b1 = fast::exp2(s1 - mn1);
                        o1 = o1 * a1 + vv * b1;
                        l1 = l1 * a1 + b1;
                        m1 = mn1;
                    }
                }
            }

            const size_t out_base = ((size_t)hq * (size_t)num_parts + (size_t)part) * (size_t)nq;
            if (lane == 0) {
                partM[out_base + (size_t)q0] = m0;
                partL[out_base + (size_t)q0] = l0;
                if (has1) {
                    partM[out_base + (size_t)q1] = m1;
                    partL[out_base + (size_t)q1] = l1;
                }
            }
            device float* po0 = partO + (out_base + (size_t)q0) * uint(D) + (size_t)d_off;
            po0[0] = o0.x; po0[1] = o0.y; po0[2] = o0.z; po0[3] = o0.w;
            if (has1) {
                device float* po1 = partO + (out_base + (size_t)q1) * uint(D) + (size_t)d_off;
                po1[0] = o1.x; po1[1] = o1.y; po1[2] = o1.z; po1[3] = o1.w;
            }
            """,
        header: """
            #include <metal_stdlib>
            #include <metal_simdgroup>
            using namespace metal;

            template <typename T>
            inline float4 dsp_load4(const device T* p) {
                if constexpr (metal::is_same_v<T, bfloat>) {
                    const uint2 u = *((const device uint2*)p);
                    return float4(
                        as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
                } else if constexpr (metal::is_same_v<T, half>) {
                    return float4(*((const device half4*)p));
                } else {
                    return *((const device float4*)p);
                }
            }
            """)

    static let mergeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_paged_sdpa_merge",
        inputNames: ["partM", "partL", "partO", "info"],
        outputNames: ["out"],
        source: """
            const int hq = int(threadgroup_position_in_grid.x);
            const int qi = int(threadgroup_position_in_grid.y);
            const uint lane = thread_index_in_simdgroup;
            const int num_parts = info[3];
            const int nq = info[5];
            const int d_off = int(lane) * 4;

            float m = -INFINITY;
            float l = 0.0f;
            float4 o = float4(0.0f);

            for (int p = 0; p < num_parts; ++p) {
                const size_t idx = ((size_t)hq * (size_t)num_parts + (size_t)p) * (size_t)nq + (size_t)qi;
                const float pm = partM[idx];
                const float pl = partL[idx];
                if (pl == 0.0f) continue;
                const device float* pop = partO + idx * uint(D) + (size_t)d_off;
                const float4 po = float4(pop[0], pop[1], pop[2], pop[3]);
                if (l == 0.0f) {
                    m = pm;
                    l = pl;
                    o = po;
                } else {
                    const float mn = max(m, pm);
                    const float a = fast::exp2(m - mn);
                    const float b = fast::exp2(pm - mn);
                    o = o * a + po * b;
                    l = l * a + pl * b;
                    m = mn;
                }
            }

            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            const float4 res = o * inv_l;
            device T* dst = out + ((size_t)hq * (size_t)nq + (size_t)qi) * uint(D) + (size_t)d_off;
            dst[0] = T(res.x);
            dst[1] = T(res.y);
            dst[2] = T(res.z);
            dst[3] = T(res.w);
            """,
        header: """
            #include <metal_stdlib>
            using namespace metal;
            """)

    public static func attend(
        queries: MLXArray, blkK: MLXArray, blkV: MLXArray,
        context: CBv2DSparkPagedContext, scale: Float
    ) -> MLXArray? {
        guard enabled,
            queries.ndim == 4, queries.dim(0) == 1,
            queries.dim(3) == 128,
            queries.dim(2) >= 1, queries.dim(2) <= 8,
            queries.dtype == .bfloat16 || queries.dtype == .float16 || queries.dtype == .float32,
            blkK.dtype == queries.dtype, blkV.dtype == queries.dtype,
            context.seg0.dtype == queries.dtype
        else { return nil }

        let hq = queries.dim(1)
        let nq = queries.dim(2)
        let d = queries.dim(3)
        let blkLen = blkK.dim(2)
        let gqa = hq / context.kvHeads
        let totalLen = context.ctxLen + blkLen
        let numParts = max(1, (totalLen + partitionTokens - 1) / partitionTokens)
        let scaleLog2Bits = Int32(bitPattern: (scale * Float(M_LOG2E)).bitPattern)
        let info = MLXArray([
            Int32(context.ctxStart), Int32(context.ctxLen), Int32(context.tableLen),
            Int32(numParts), scaleLog2Bits, Int32(nq), Int32(blkLen),
            Int32(gqa), Int32(context.kvHeads), context.voff0, context.voff1,
        ], [11])

        let split = splitKernel(
            [queries, blkK, blkV, context.seg0, context.seg1, context.tables, info, context.writeFence],
            template: [("T", queries.dtype), ("D", d), ("PTOK", partitionTokens)],
            grid: (hq * 128, numParts, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[hq, numParts, nq], [hq, numParts, nq], [hq, numParts, nq, d]],
            outputDTypes: [.float32, .float32, .float32])

        return mergeKernel(
            [split[0], split[1], split[2], info],
            template: [("T", queries.dtype), ("D", d)],
            grid: (hq * 32, nq, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[1, hq, nq, d]],
            outputDTypes: [queries.dtype])[0]
    }
}
