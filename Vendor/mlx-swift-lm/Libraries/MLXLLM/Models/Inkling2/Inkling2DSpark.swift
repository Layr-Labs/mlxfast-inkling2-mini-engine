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
    /// Upper-rounded per-row L2 norms `[N]` fp32 of `foldWeight` (0.8 MB) for 169x Cauchy-Schwarz pruning.
    public var foldNorm: MLXArray? = nil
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

    /// Fused reach + `(tau1, tau2)` partial reduction: computes `reachHigh` and
    /// each threadgroup's top-2 lower bounds `(pLo1, pLo2)` without materializing
    /// `reachLow` `[R, N]` in global memory.
    static let reachTau2PartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_reach_tau2_partial",
        inputNames: ["lower", "upper", "bias", "envLower", "envUpper"],
        outputNames: ["reachHigh", "pLo1", "pLo2"],
        source: """
            const uint r = threadgroup_position_in_grid.y;
            const uint g = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint stride = uint(GROUPS) * 256u;
            const size_t rowOff = size_t(r) * uint(N);
            float lo1 = -INFINITY;
            float lo2 = -INFINITY;
            for (uint j = g * 256u + tid; j < uint(N); j += stride) {
                const size_t at = rowOff + j;
                if (j >= uint(V)) {
                    reachHigh[at] = -INFINITY;
                    continue;
                }
                const bfloat16_t b = bias[at];
                const bfloat16_t lo = static_cast<bfloat16_t>(lower[at]) + b;
                const bfloat16_t hi = static_cast<bfloat16_t>(upper[at]) + b;
                const float rlo = envLower[as_type<ushort>(lo)];
                reachHigh[at] = envUpper[as_type<ushort>(hi)];
                if (!isnan(rlo)) {
                    if (rlo > lo1) {
                        lo2 = lo1;
                        lo1 = rlo;
                    } else if (rlo > lo2) {
                        lo2 = rlo;
                    }
                }
            }
            threadgroup float s1[256];
            threadgroup float s2[256];
            s1[tid] = lo1;
            s2[tid] = lo2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float o1 = s1[tid + s];
                    const float o2 = s2[tid + s];
                    if (o1 > s1[tid]) {
                        s2[tid] = max(s1[tid], o2);
                        s1[tid] = o1;
                    } else if (o1 > s2[tid]) {
                        s2[tid] = o1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const size_t outAt = size_t(r) * uint(GROUPS) + g;
                pLo1[outAt] = s1[0];
                pLo2[outAt] = s2[0];
            }
            """)

    /// Finalizes `(tau1, tau2)` per row and emits `tauSib = max(tau1 - margin, tau2)`:
    /// certifies exact `tok1`, exact `useSib`, and exact `tok2` whenever `useSib == 1`
    /// (and exact `tok2` unconditionally whenever `tau2 >= tau1 - margin`, incl. `FORCE_SIBLING`).
    static let tau2FinalizeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_tau2_finalize",
        inputNames: ["pLo1", "pLo2"],
        outputNames: ["tauSib"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const size_t off = size_t(r) * uint(GROUPS) + tid;
            threadgroup float s1[GROUPS];
            threadgroup float s2[GROUPS];
            s1[tid] = pLo1[off];
            s2[tid] = pLo2[off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = uint(GROUPS) >> 1; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float o1 = s1[tid + s];
                    const float o2 = s2[tid + s];
                    if (o1 > s1[tid]) {
                        s2[tid] = max(s1[tid], o2);
                        s1[tid] = o1;
                    } else if (o1 > s2[tid]) {
                        s2[tid] = o1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const float thresh = float(MARGIN_X100) * 0.01f;
                tauSib[r] = max(s1[0] - thresh, s2[0]);
            }
            """)

    /// Per row (one threadgroup): exact `(tok1, tok2, useSib)` over the certified
    /// candidate list (`reachHigh >= tauSib`, inside vocabulary), using softcap `table`.
    static let selectTop2Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_select_top2",
        inputNames: ["exact", "bias", "table", "reachHigh", "tauSib", "list", "count"],
        outputNames: ["tok1", "tok2", "useSib"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count[0];
            const float floorTau = tauSib[r];
            float v1 = -INFINITY, v2 = -INFINITY;
            uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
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
                } else if (f > v1 || (f == v1 && j < i1)) {
                    v2 = v1; i2 = i1;
                    v1 = f;  i1 = j;
                } else if (f > v2 || (f == v2 && j < i2)) {
                    v2 = f;  i2 = j;
                }
            }
            threadgroup float sv1[THREADS], sv2[THREADS];
            threadgroup uint si1[THREADS], si2[THREADS];
            threadgroup uint nans[THREADS];
            sv1[tid] = v1; si1[tid] = i1;
            sv2[tid] = v2; si2[tid] = i2;
            nans[tid] = firstNaN;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
                if (tid < half_) {
                    const float ov1 = sv1[tid + half_], ov2 = sv2[tid + half_];
                    const uint oi1 = si1[tid + half_], oi2 = si2[tid + half_];
                    if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi1 < si1[tid])) {
                        const float old1 = sv1[tid]; const uint oldi1 = si1[tid];
                        sv1[tid] = ov1; si1[tid] = oi1;
                        if (old1 > ov2 || (old1 == ov2 && oldi1 < oi2)) {
                            sv2[tid] = old1; si2[tid] = oldi1;
                        } else {
                            sv2[tid] = ov2; si2[tid] = oi2;
                        }
                    } else if (ov1 > sv2[tid] || (ov1 == sv2[tid] && oi1 < si2[tid])) {
                        sv2[tid] = ov1; si2[tid] = oi1;
                    }
                    nans[tid] = min(nans[tid], nans[tid + half_]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                const bool hasNaN = nans[0] != 0xFFFFFFFFu;
                const uint win1 = hasNaN ? nans[0] : si1[0];
                const uint win2 = (si2[0] != 0xFFFFFFFFu) ? si2[0] : win1;
                tok1[r] = int(win1);
                tok2[r] = int(win2);
                const float thresh = float(MARGIN_X100) * 0.01f;
                const bool validPair =
                    !hasNaN && isfinite(sv1[0]) && isfinite(sv2[0]) && (win1 != win2);
                useSib[r] = (validPair && (sv1[0] - sv2[0]) < thresh) ? 1 : 0;
            }
            """)

    /// Zero-bias reach + `(tau1, tau2)` partial reduction (for Step-0 u0-folded hidden rows,
    /// eliminating the entire 103 MB `foldWeight` read and 0.4 MB bias read).
    static let reachTau2ZeroBiasPartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_reach_tau2_zb_partial",
        inputNames: ["lower", "upper", "envLower", "envUpper"],
        outputNames: ["reachHigh", "pLo1", "pLo2"],
        source: """
            const uint r = threadgroup_position_in_grid.y;
            const uint g = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint stride = uint(GROUPS) * 256u;
            const size_t rowOff = size_t(r) * uint(N);
            float lo1 = -INFINITY;
            float lo2 = -INFINITY;
            for (uint j = g * 256u + tid; j < uint(N); j += stride) {
                const size_t at = rowOff + j;
                if (j >= uint(V)) {
                    reachHigh[at] = -INFINITY;
                    continue;
                }
                const bfloat16_t lo = static_cast<bfloat16_t>(lower[at]);
                const bfloat16_t hi = static_cast<bfloat16_t>(upper[at]);
                const float rlo = envLower[as_type<ushort>(lo)];
                reachHigh[at] = envUpper[as_type<ushort>(hi)];
                if (!isnan(rlo)) {
                    if (rlo > lo1) {
                        lo2 = lo1;
                        lo1 = rlo;
                    } else if (rlo > lo2) {
                        lo2 = rlo;
                    }
                }
            }
            threadgroup float s1[256];
            threadgroup float s2[256];
            s1[tid] = lo1;
            s2[tid] = lo2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float o1 = s1[tid + s];
                    const float o2 = s2[tid + s];
                    if (o1 > s1[tid]) {
                        s2[tid] = max(s1[tid], o2);
                        s1[tid] = o1;
                    } else if (o1 > s2[tid]) {
                        s2[tid] = o1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const size_t outAt = size_t(r) * uint(GROUPS) + g;
                pLo1[outAt] = s1[0];
                pLo2[outAt] = s2[0];
            }
            """)

    /// Zero-bias exact `(tok1, tok2, useSib)` selection over certified candidates.
    static let selectTop2ZeroBiasKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_select_top2_zb",
        inputNames: ["exact", "table", "reachHigh", "tauSib", "list", "count"],
        outputNames: ["tok1", "tok2", "useSib"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count[0];
            const float floorTau = tauSib[r];
            float v1 = -INFINITY, v2 = -INFINITY;
            uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
            uint firstNaN = 0xFFFFFFFFu;
            for (uint k = tid; k < total; k += THREADS) {
                const uint j = list[k];
                const size_t at = size_t(r) * N + j;
                if (j >= uint(V) || !(reachHigh[at] >= floorTau)) {
                    continue;
                }
                const bfloat16_t s = exact[at];
                const float f = table[as_type<ushort>(s)];
                if (isnan(f)) {
                    firstNaN = min(firstNaN, j);
                } else if (f > v1 || (f == v1 && j < i1)) {
                    v2 = v1; i2 = i1;
                    v1 = f;  i1 = j;
                } else if (f > v2 || (f == v2 && j < i2)) {
                    v2 = f;  i2 = j;
                }
            }
            threadgroup float sv1[THREADS], sv2[THREADS];
            threadgroup uint si1[THREADS], si2[THREADS];
            threadgroup uint nans[THREADS];
            sv1[tid] = v1; si1[tid] = i1;
            sv2[tid] = v2; si2[tid] = i2;
            nans[tid] = firstNaN;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
                if (tid < half_) {
                    const float ov1 = sv1[tid + half_], ov2 = sv2[tid + half_];
                    const uint oi1 = si1[tid + half_], oi2 = si2[tid + half_];
                    if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi1 < si1[tid])) {
                        const float old1 = sv1[tid]; const uint oldi1 = si1[tid];
                        sv1[tid] = ov1; si1[tid] = oi1;
                        if (old1 > ov2 || (old1 == ov2 && oldi1 < oi2)) {
                            sv2[tid] = old1; si2[tid] = oldi1;
                        } else {
                            sv2[tid] = ov2; si2[tid] = oi2;
                        }
                    } else if (ov1 > sv2[tid] || (ov1 == sv2[tid] && oi1 < si2[tid])) {
                        sv2[tid] = ov1; si2[tid] = oi1;
                    }
                    nans[tid] = min(nans[tid], nans[tid + half_]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                const bool hasNaN = nans[0] != 0xFFFFFFFFu;
                const uint win1 = hasNaN ? nans[0] : si1[0];
                const uint win2 = (si2[0] != 0xFFFFFFFFu) ? si2[0] : win1;
                tok1[r] = int(win1);
                tok2[r] = int(win2);
                const float thresh = float(MARGIN_X100) * 0.01f;
                const bool validPair =
                    !hasNaN && isfinite(sv1[0]) && isfinite(sv2[0]) && (win1 != win2);
                useSib[r] = (validPair && (sv1[0] - sv2[0]) < thresh) ? 1 : 0;
            }
            """)

    /// Cauchy-Schwarz foldWeight pruner (103 MB -> 0.8 MB scan -> ~0.61 MB indexed GEMV = 169x!):
    /// bounds `bias_j = bf16(foldBias[j] + latent . foldWeight[j])` soundly via `||foldWeight_j||_2 * ||latent||_2`.
    static let csPrunePartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_cs_prune_partial",
        inputNames: ["baseLo", "baseHi", "foldBias", "foldNorm", "latNorm", "envLower", "envUpper"],
        outputNames: ["reachHigh", "pTau"],
        source: """
            const uint r = threadgroup_position_in_grid.y;
            const uint g = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const float ln = latNorm[r];
            const bool lnFin = isfinite(ln);
            const uint stride = uint(GROUPS) * 256u;
            const size_t rowOff = size_t(r) * uint(N);
            float best = -INFINITY;
            for (uint j = g * 256u + tid; j < uint(N); j += stride) {
                const size_t at = rowOff + j;
                if (j >= uint(V)) {
                    reachHigh[at] = -INFINITY;
                    continue;
                }
                float rl;
                float rh;
                if (!lnFin) {
                    rl = envLower[0xFF80u];
                    rh = envUpper[0x7F80u];
                } else {
                    const float fb = float(foldBias[j]);
                    const float rad = foldNorm[j] * ln;
                    const float m = (fabs(fb) + rad) * 1e-4f + 1e-30f;
                    const float blo = (fb - rad) - m;
                    const float bhi = (fb + rad) + m;
                    if (isnan(blo) || isnan(bhi)) {
                        rl = envLower[0xFF80u];
                        rh = envUpper[0x7F80u];
                    } else {
                        const bfloat16_t slo = static_cast<bfloat16_t>(baseLo[at]) + static_cast<bfloat16_t>(blo);
                        const bfloat16_t shi = static_cast<bfloat16_t>(baseHi[at]) + static_cast<bfloat16_t>(bhi);
                        rl = envLower[as_type<ushort>(slo)];
                        rh = envUpper[as_type<ushort>(shi)];
                    }
                }
                reachHigh[at] = rh;
                if (!isnan(rl)) {
                    best = max(best, rl);
                }
            }
            threadgroup float sMax[256];
            sMax[tid] = best;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) {
                    sMax[tid] = max(sMax[tid], sMax[tid + s]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                pTau[size_t(r) * uint(GROUPS) + g] = sMax[0];
            }
            """)

    static let csTauFinalizeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_cs_tau_finalize",
        inputNames: ["pTau"],
        outputNames: ["tau"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            threadgroup float sMax[GROUPS];
            sMax[tid] = pTau[size_t(r) * uint(GROUPS) + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = uint(GROUPS) >> 1; s > 0u; s >>= 1) {
                if (tid < s) {
                    sMax[tid] = max(sMax[tid], sMax[tid + s]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                tau[r] = sMax[0] - float(DELTA_X100) * 0.01f;
            }
            """)

    /// Unified exact `(tok1, tok2, p1, p2, useSib)` over certified candidates using 2-pass
    /// candidate partition function `Z_cand = sum exp((f - best1) / T_cal)` (<1 us, 0 extra DRAM).
    static let selectTop2BayesKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_select_top2_bayes",
        inputNames: ["exact", "bias", "table", "reachHigh", "tauSib", "list", "count"],
        outputNames: ["tok1", "tok2", "p1Out", "p2Out", "useSib"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count[0];
            const float floorTau = tauSib[r];
            float v1 = -INFINITY, v2 = -INFINITY;
            uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
            uint firstNaN = 0xFFFFFFFFu;
            for (uint k = tid; k < total; k += uint(THREADS)) {
                const uint j = list[k];
                const size_t at = size_t(r) * uint(N) + j;
                if (j >= uint(V) || !(reachHigh[at] >= floorTau)) {
                    continue;
                }
                const bfloat16_t s = ZERO_BIAS ? exact[at] : (exact[at] + bias[at]);
                const float f = table[as_type<ushort>(s)];
                if (isnan(f)) {
                    firstNaN = min(firstNaN, j);
                } else if (f > v1 || (f == v1 && j < i1)) {
                    v2 = v1; i2 = i1;
                    v1 = f;  i1 = j;
                } else if (f > v2 || (f == v2 && j < i2)) {
                    v2 = f;  i2 = j;
                }
            }
            threadgroup float sv1[THREADS], sv2[THREADS];
            threadgroup uint si1[THREADS], si2[THREADS];
            threadgroup uint nans[THREADS];
            sv1[tid] = v1; si1[tid] = i1;
            sv2[tid] = v2; si2[tid] = i2;
            nans[tid] = firstNaN;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = uint(THREADS) >> 1; half_ > 0u; half_ >>= 1) {
                if (tid < half_) {
                    const float ov1 = sv1[tid + half_], ov2 = sv2[tid + half_];
                    const uint oi1 = si1[tid + half_], oi2 = si2[tid + half_];
                    if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi1 < si1[tid])) {
                        const float old1 = sv1[tid]; const uint oldi1 = si1[tid];
                        sv1[tid] = ov1; si1[tid] = oi1;
                        if (old1 > ov2 || (old1 == ov2 && oldi1 < oi2)) {
                            sv2[tid] = old1; si2[tid] = oldi1;
                        } else {
                            sv2[tid] = ov2; si2[tid] = oi2;
                        }
                    } else if (ov1 > sv2[tid] || (ov1 == sv2[tid] && oi1 < si2[tid])) {
                        sv2[tid] = ov1; si2[tid] = oi1;
                    }
                    nans[tid] = min(nans[tid], nans[tid + half_]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float best1 = sv1[0];
            const float best2 = sv2[0];
            const float invT = float(INV_TCAL_X1000) * 0.001f;
            float localZ = 0.0f;
            if (isfinite(best1)) {
                for (uint k = tid; k < total; k += uint(THREADS)) {
                    const uint j = list[k];
                    const size_t at = size_t(r) * uint(N) + j;
                    if (j >= uint(V) || !(reachHigh[at] >= floorTau)) {
                        continue;
                    }
                    const bfloat16_t s = ZERO_BIAS ? exact[at] : (exact[at] + bias[at]);
                    const float f = table[as_type<ushort>(s)];
                    if (!isnan(f)) {
                        localZ += metal::fast::exp((f - best1) * invT);
                    }
                }
            }
            sv1[tid] = localZ;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = uint(THREADS) >> 1; half_ > 0u; half_ >>= 1) {
                if (tid < half_) {
                    sv1[tid] += sv1[tid + half_];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const bool hasNaN = nans[0] != 0xFFFFFFFFu;
                const uint win1 = hasNaN ? nans[0] : si1[0];
                const uint win2 = (si2[0] != 0xFFFFFFFFu) ? si2[0] : win1;
                tok1[r] = int(win1);
                tok2[r] = int(win2);
                const float z = max(sv1[0], 1.0f);
                const bool validPair =
                    !hasNaN && isfinite(best1) && isfinite(best2) && (win1 != win2);
                p1Out[r] = hasNaN ? 1.0f : (1.0f / z);
                p2Out[r] = validPair ? (metal::fast::exp((best2 - best1) * invT) / z) : 0.0f;
                const float thresh = float(MARGIN_X100) * 0.01f;
                useSib[r] = (validPair && (best1 - best2) < thresh) ? 1 : 0;
            }
            """)

    /// Indexed `foldBias + latent @ foldWeight[list].T` computed ONLY on the Cauchy-Schwarz survivors
    /// (~1,197 rows = 0.61 MB vs 103 MB dense addMM!). Supports any `RDIM % 8 == 0` and any `count <= N`.
    static let indexedBiasKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_indexed_bias",
        inputNames: ["latent", "foldWeight", "foldBias", "list", "count"],
        outputNames: ["biasOut"],
        source: """
            const uint r = threadgroup_position_in_grid.y;
            const uint sgIdx = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tgIdx = threadgroup_position_in_grid.x;
            const uint total = count[0];
            const uint stride = uint(GROUPS * SG_PER_TG);
            const device T* lrow = latent + size_t(r) * uint(RDIM);
            for (uint idx = tgIdx * uint(SG_PER_TG) + sgIdx; idx < total; idx += stride) {
                const uint row = list[idx];
                const device T* wrow = foldWeight + size_t(row) * uint(RDIM);
                float acc = 0.0f;
                for (int k = int(lane) * 8; k < RDIM; k += 256) {
                    const ink2_v8 wv = ink2_load8<T>(wrow + k);
                    const ink2_v8 lv = ink2_load8<T>(lrow + k);
                    acc = fma(wv.lo.x, lv.lo.x, acc); acc = fma(wv.lo.y, lv.lo.y, acc);
                    acc = fma(wv.lo.z, lv.lo.z, acc); acc = fma(wv.lo.w, lv.lo.w, acc);
                    acc = fma(wv.hi.x, lv.hi.x, acc); acc = fma(wv.hi.y, lv.hi.y, acc);
                    acc = fma(wv.hi.z, lv.hi.z, acc); acc = fma(wv.hi.w, lv.hi.w, acc);
                }
                const float dot = ink2_simd_total(acc);
                if (lane == 0u) {
                    biasOut[size_t(r) * uint(N) + row] = static_cast<T>(float(foldBias[row]) + dot);
                }
            }
            """,
        header: Inkling2Kernels.header)

    /// Certified exact `(tok1, tok2, useSib)` [R] int32 for pre-folded zero-bias rows `u0`.
    func selectTop2ZeroBias(
        rows: MLXArray, lower: MLXArray, upper: MLXArray, marginX100: Int
    ) -> (tokens: MLXArray, top2: MLXArray, useSib: MLXArray) {
        let (r, n) = (lower.dim(0), lower.dim(1))
        let groups = 128
        let reach = Self.reachTau2ZeroBiasPartialKernel(
            [lower, upper, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", groups)],
            grid: (groups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, groups], [r, groups]],
            outputDTypes: [.float32, .float32, .float32])
        let tauSib = Self.tau2FinalizeKernel(
            [reach[1], reach[2]],
            template: [("GROUPS", groups), ("MARGIN_X100", marginX100)],
            grid: (r * groups, 1, 1), threadGroup: (groups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list = head.candidates(upper: reach[0], atLeast: tauSib)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        let out = Self.selectTop2ZeroBiasKernel(
            [exact, softcap.table, reach[0], tauSib, list.indices, list.count],
            template: [
                ("N", n), ("V", vocabularySize), ("THREADS", 256), ("MARGIN_X100", marginX100),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r], [r]], outputDTypes: [.int32, .int32, .int32])
        return (out[0], out[1], out[2])
    }

    /// Stage-2 exact-bias refinement over CS survivors `list1[0..<count1]`: computes exact
    /// softcap envelope bounds with exact `biasOut[r, j]` and reduces tight `pTau2` so
    /// `exactProducts` NEVER runs on unrefined CS survivors (fixes +9.44 ms flat-unembed blowup!).
    static let csRefinePartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_cs_refine_partial",
        inputNames: ["baseLo", "baseHi", "biasOut", "envLower", "envUpper", "list1", "count1"],
        outputNames: ["reachHigh2", "pTau2"],
        source: """
            const uint r = threadgroup_position_in_grid.y;
            const uint g = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count1[0];
            const uint stride = uint(GROUPS) * 256u;
            const size_t rowOff = size_t(r) * uint(N);
            float best = -INFINITY;
            for (uint k = g * 256u + tid; k < total; k += stride) {
                const uint j = list1[k];
                const size_t at = rowOff + j;
                if (j >= uint(V)) {
                    reachHigh2[at] = -INFINITY;
                    continue;
                }
                const bfloat16_t b = biasOut[at];
                const bfloat16_t slo = static_cast<bfloat16_t>(baseLo[at]) + b;
                const bfloat16_t shi = static_cast<bfloat16_t>(baseHi[at]) + b;
                const float rl = envLower[as_type<ushort>(slo)];
                const float rh = envUpper[as_type<ushort>(shi)];
                reachHigh2[at] = rh;
                if (!isnan(rl)) {
                    best = max(best, rl);
                }
            }
            threadgroup float sMax[256];
            sMax[tid] = best;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) {
                    sMax[tid] = max(sMax[tid], sMax[tid + s]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                pTau2[size_t(r) * uint(GROUPS) + g] = sMax[0];
            }
            """)

    /// 1-TG exact-bias compact over `list1[0..<count1]`: shrinks `list1` (~1,197 or 200k flat)
    /// to exact `list2` (~5-20 rows!) before `exactProducts` touches BF16 `unembedding`.
    static let csRefineCompactKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_cs_refine_compact",
        inputNames: ["reachHigh2", "tau2", "list1", "count1"],
        outputNames: ["list2", "count2"],
        source: """
            constexpr uint NT = 256u;
            const uint tid = thread_index_in_threadgroup;
            const int R = int(tau2_shape[0]);
            const uint total = count1[0];
            if (tid == 0u) {
                atomic_store_explicit(&count2[0], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            for (uint k = tid; k < total; k += NT) {
                const uint j = list1[k];
                bool keep = false;
                for (int r = 0; r < R; r++) {
                    const float rh = reachHigh2[size_t(r) * uint(N) + j];
                    keep = keep || (rh >= tau2[r]) || isnan(rh);
                }
                if (keep) {
                    const uint p = atomic_fetch_add_explicit(&count2[0], 1u, memory_order_relaxed);
                    atomic_store_explicit(&list2[p], j, memory_order_relaxed);
                }
            }
            """,
        atomicOutputs: true)

    /// Certified exact `(tok1, tok2, p1, p2, useSib)` for pre-folded zero-bias Step-0 `u0`.
    func selectTop2ZeroBiasBayes(
        rows: MLXArray, lower: MLXArray, upper: MLXArray,
        deltaX100: Int, invTCalX1000: Int, marginX100: Int
    ) -> (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray) {
        let (r, n) = (lower.dim(0), lower.dim(1))
        let groups = 128
        let reach = Self.reachTau2ZeroBiasPartialKernel(
            [lower, upper, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", groups)],
            grid: (groups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, groups], [r, groups]],
            outputDTypes: [.float32, .float32, .float32])
        let tauEff = Self.tau2FinalizeKernel(
            [reach[1], reach[2]],
            template: [("GROUPS", groups), ("MARGIN_X100", deltaX100)],
            grid: (r * groups, 1, 1), threadGroup: (groups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list = head.candidates(upper: reach[0], atLeast: tauEff)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        let out = Self.selectTop2BayesKernel(
            [exact, exact, softcap.table, reach[0], tauEff, list.indices, list.count],
            template: [
                ("N", n), ("V", vocabularySize), ("THREADS", 256), ("ZERO_BIAS", true),
                ("INV_TCAL_X1000", invTCalX1000), ("MARGIN_X100", marginX100),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r], [r], [r], [r]],
            outputDTypes: [.int32, .int32, .float32, .float32, .int32])
        return (out[0], out[1], out[2], out[3], out[4])
    }

    /// Certified exact `(tok1, tok2, p1, p2, useSib)` with 2-stage CS `foldWeight` refinement.
    func selectWithCSBayes(
        rows: MLXArray, lower: MLXArray, upper: MLXArray, latent: MLXArray,
        foldWeight: MLXArray, foldBias: MLXArray, foldNorm: MLXArray,
        deltaX100: Int, invTCalX1000: Int, marginX100: Int
    ) -> (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray) {
        let (r, n) = (lower.dim(0), lower.dim(1))
        let rDim = foldWeight.dim(1)
        let groups = 128
        let latNorm = Inkling2CertifiedHead.upperNorm(latent)
        let prune = Self.csPrunePartialKernel(
            [lower, upper, foldBias, foldNorm, latNorm, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", groups)],
            grid: (groups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, groups]],
            outputDTypes: [.float32, .float32])
        let tau1 = Self.csTauFinalizeKernel(
            [prune[1]],
            template: [("GROUPS", groups), ("DELTA_X100", deltaX100)],
            grid: (r * groups, 1, 1), threadGroup: (groups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list1 = head.candidates(upper: prune[0], atLeast: tau1)
        let biasGroups = 256
        let sgPerTG = 4
        let biasOut = Self.indexedBiasKernel(
            [latent, foldWeight, foldBias, list1.indices, list1.count],
            template: [
                ("T", DType.bfloat16), ("N", n), ("RDIM", rDim), ("SG_PER_TG", sgPerTG),
                ("GROUPS", biasGroups),
            ],
            grid: (biasGroups * sgPerTG * 32, r, 1), threadGroup: (sgPerTG * 32, 1, 1),
            outputShapes: [[r, n]], outputDTypes: [.bfloat16])[0]
        let refGroups = 32
        let refine = Self.csRefinePartialKernel(
            [lower, upper, biasOut, softcap.lower, softcap.upper, list1.indices, list1.count],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", refGroups)],
            grid: (refGroups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, refGroups]],
            outputDTypes: [.float32, .float32])
        let tau2 = Self.csTauFinalizeKernel(
            [refine[1]],
            template: [("GROUPS", refGroups), ("DELTA_X100", deltaX100)],
            grid: (r * refGroups, 1, 1), threadGroup: (refGroups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list2Out = Self.csRefineCompactKernel(
            [refine[0], tau2, list1.indices, list1.count],
            template: [("N", n)],
            grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[n], [1]], outputDTypes: [.uint32, .uint32])
        let exact = head.exactProducts(rows, indices: list2Out[0], count: list2Out[1])
        let out = Self.selectTop2BayesKernel(
            [exact, biasOut, softcap.table, refine[0], tau2, list2Out[0], list2Out[1]],
            template: [
                ("N", n), ("V", vocabularySize), ("THREADS", 256), ("ZERO_BIAS", false),
                ("INV_TCAL_X1000", invTCalX1000), ("MARGIN_X100", marginX100),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r], [r], [r], [r]],
            outputDTypes: [.int32, .int32, .float32, .float32, .int32])
        return (out[0], out[1], out[2], out[3], out[4])
    }

    /// Certified exact `(tok1, tok2, p1, p2, useSib)` with precomputed `bias`.
    func selectTop2Bayes(
        rows: MLXArray, lower: MLXArray, upper: MLXArray, bias: MLXArray,
        deltaX100: Int, invTCalX1000: Int, marginX100: Int
    ) -> (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray) {
        let (r, n) = (bias.dim(0), bias.dim(1))
        let groups = 128
        let reach = Self.reachTau2PartialKernel(
            [lower, upper, bias, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", groups)],
            grid: (groups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, groups], [r, groups]],
            outputDTypes: [.float32, .float32, .float32])
        let tauEff = Self.tau2FinalizeKernel(
            [reach[1], reach[2]],
            template: [("GROUPS", groups), ("MARGIN_X100", deltaX100)],
            grid: (r * groups, 1, 1), threadGroup: (groups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list = head.candidates(upper: reach[0], atLeast: tauEff)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        let out = Self.selectTop2BayesKernel(
            [exact, bias, softcap.table, reach[0], tauEff, list.indices, list.count],
            template: [
                ("N", n), ("V", vocabularySize), ("THREADS", 256), ("ZERO_BIAS", false),
                ("INV_TCAL_X1000", invTCalX1000), ("MARGIN_X100", marginX100),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r], [r], [r], [r]],
            outputDTypes: [.int32, .int32, .float32, .float32, .int32])
        return (out[0], out[1], out[2], out[3], out[4])
    }

    /// Certified exact greedy token [R] int32 using 2-stage Cauchy-Schwarz `foldWeight` pruning:
    /// Stage 1 prunes `foldWeight` via `||foldWeight_j||_2 * ||latent||_2` (169x on peaked text),
    /// Stage 2 refines with exact `biasOut` before `exactProducts` (0 blowup even on flat text!).
    func selectWithCS(
        rows: MLXArray, lower: MLXArray, upper: MLXArray, latent: MLXArray,
        foldWeight: MLXArray, foldBias: MLXArray, foldNorm: MLXArray
    ) -> MLXArray {
        let (r, n) = (lower.dim(0), lower.dim(1))
        let rDim = foldWeight.dim(1)
        let groups = 128
        let latNorm = Inkling2CertifiedHead.upperNorm(latent)
        let prune = Self.csPrunePartialKernel(
            [lower, upper, foldBias, foldNorm, latNorm, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", groups)],
            grid: (groups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, groups]],
            outputDTypes: [.float32, .float32])
        let tau1 = Self.csTauFinalizeKernel(
            [prune[1]],
            template: [("GROUPS", groups), ("DELTA_X100", 0)],
            grid: (r * groups, 1, 1), threadGroup: (groups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list1 = head.candidates(upper: prune[0], atLeast: tau1)
        let biasGroups = 256
        let sgPerTG = 4
        let biasOut = Self.indexedBiasKernel(
            [latent, foldWeight, foldBias, list1.indices, list1.count],
            template: [
                ("T", DType.bfloat16), ("N", n), ("RDIM", rDim), ("SG_PER_TG", sgPerTG),
                ("GROUPS", biasGroups),
            ],
            grid: (biasGroups * sgPerTG * 32, r, 1), threadGroup: (sgPerTG * 32, 1, 1),
            outputShapes: [[r, n]], outputDTypes: [.bfloat16])[0]
        // Stage 2: exact-bias refinement shrinks list1 -> exact list2 (~5-20 rows) before exactProducts!
        let refGroups = 32
        let refine = Self.csRefinePartialKernel(
            [lower, upper, biasOut, softcap.lower, softcap.upper, list1.indices, list1.count],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", refGroups)],
            grid: (refGroups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, refGroups]],
            outputDTypes: [.float32, .float32])
        let tau2 = Self.csTauFinalizeKernel(
            [refine[1]],
            template: [("GROUPS", refGroups), ("DELTA_X100", 0)],
            grid: (r * refGroups, 1, 1), threadGroup: (refGroups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list2Out = Self.csRefineCompactKernel(
            [refine[0], tau2, list1.indices, list1.count],
            template: [("N", n)],
            grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[n], [1]], outputDTypes: [.uint32, .uint32])
        let exact = head.exactProducts(rows, indices: list2Out[0], count: list2Out[1])
        return Self.selectKernel(
            [exact, biasOut, softcap.table, refine[0], tau2, list2Out[0], list2Out[1]],
            template: [("N", n), ("V", vocabularySize), ("THREADS", 256)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r]], outputDTypes: [.int32])[0]
    }

    /// Certified exact `(tok1, tok2, useSib)` [R] int32 using `tauSib = max(tau1 - margin, tau2)`.
    func selectTop2(
        rows: MLXArray, lower: MLXArray, upper: MLXArray, bias: MLXArray, marginX100: Int
    ) -> (tokens: MLXArray, top2: MLXArray, useSib: MLXArray) {
        let (r, n) = (bias.dim(0), bias.dim(1))
        let groups = 128
        let reach = Self.reachTau2PartialKernel(
            [lower, upper, bias, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize), ("GROUPS", groups)],
            grid: (groups * 256, r, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, groups], [r, groups]],
            outputDTypes: [.float32, .float32, .float32])
        let tauSib = Self.tau2FinalizeKernel(
            [reach[1], reach[2]],
            template: [("GROUPS", groups), ("MARGIN_X100", marginX100)],
            grid: (r * groups, 1, 1), threadGroup: (groups, 1, 1),
            outputShapes: [[r]], outputDTypes: [.float32])[0]
        let list = head.candidates(upper: reach[0], atLeast: tauSib)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        let out = Self.selectTop2Kernel(
            [exact, bias, softcap.table, reach[0], tauSib, list.indices, list.count],
            template: [
                ("N", n), ("V", vocabularySize), ("THREADS", 256), ("MARGIN_X100", marginX100),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r], [r]], outputDTypes: [.int32, .int32, .int32])
        return (out[0], out[1], out[2])
    }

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

    /// Quantize the drafter's own projections in place: MLP gate/up/down → 4-bit,
    /// attention q/k/v/o and k_proj_ctx/v_proj_ctx → 8-bit, group 64, affine.
    func applyDSparkQuantization() {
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
                return (groupSize: 64, bits: 8, mode: .affine)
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
        let weight = markovHead.rnnProjection.weight.asType(.float32)
        rnnStateWeight = weight[0..., 0 ..< (2 * r)].transposed()
        rnnContextWeight = weight[0..., (2 * r)...].transposed()
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        eval(fuseAlpha!, ropeFrequencies!, rnnStateWeight!, rnnContextWeight!, rnnBias!)
    }

    /// Folds `hidden_out` into the unembedding in fp32 chunks (the reference
    /// folds in fp64; both round once to bf16).
    /// Cauchy-Schwarz Step-1 `foldWeight` pruning (`DARKBLOOM_INKLING2_DSPARK_CS_STEP1=1` opts in;
    /// gated until Rev 2 M4 ABAB proves positive speedup).
    static let csStep1Enabled: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_CS_STEP1"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty
        else { return false }
        return ["1", "on", "true", "yes"].contains(raw)
    }()

    public func foldHead(unembedding: MLXArray, chunk: Int = 16384) -> Inkling2DSparkFoldedHead {
        let projection = markovHead.hiddenOut.weight.asType(.float32)
        let bias = markovHead.hiddenOut.bias!.asType(.float32)
        var weights: [MLXArray] = []
        var biases: [MLXArray] = []
        var norms: [MLXArray] = []
        let rows = unembedding.dim(0)
        for start in stride(from: 0, to: rows, by: chunk) {
            let head = unembedding[start ..< min(start + chunk, rows)].asType(.float32)
            let w = matmul(head, projection).asType(unembedding.dtype)
            let b = matmul(head, bias).asType(unembedding.dtype)
            let wf = w.asType(.float32)
            let n2 = sqrt(sum(wf * wf, axis: -1)) * Float(1.001) + Float(1e-6)
            eval(w, b, n2)
            weights.append(w)
            biases.append(b)
            norms.append(n2)
        }
        let foldWeight = concatenated(weights, axis: 0)
        let foldBias = concatenated(biases, axis: 0)
        let foldNorm = concatenated(norms, axis: 0)
        eval(foldWeight, foldBias, foldNorm)
        return .init(
            unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias,
            foldNorm: foldNorm)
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
            if batch == 1 {
                q = rope(q, offset: positions[0] + shift)
                k = rope(k, offset: positions[0])
            } else {
                q = rope(q, offsets: offsets + MLXArray(Int32(shift)))
                k = rope(k, offsets: offsets)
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

    /// Recurrent context `[B, S, 3r]` fp32 for mask rows `rows` `[B, S, hidden]`.
    func markovContext(rows: MLXArray, markovFeatures: MLXArray) -> MLXArray {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let f = broadcast(
            markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
        let inputs = concatenated([rows, f], axis: -1).asType(.float32)
        return rnnBias! + matmul(inputs, rnnContextWeight!)
    }

    /// Fold Step-0 Markov head projection into hidden space before unembedding:
    /// `u0 = bf16(blockRow + hiddenOut(latent))` (`[B, hidden]`, eliminates 103 MB `foldWeight` read!).
    func foldedStepHidden(blockRow: MLXArray, latent: MLXArray) -> MLXArray {
        let delta =
            matmul(latent.asType(.float32), markovHead.hiddenOut.weight.asType(.float32).transposed())
            + markovHead.hiddenOut.bias!.asType(.float32)
        return (blockRow.asType(.float32) + delta).asType(blockRow.dtype)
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

    /// Margin threshold (x100) for engaging R=3 Adaptive Sibling-2 (`margin < 0.60`
    /// guarantees `p2 > 0.55 * p1` & `p1 < 0.645` with zero 200k softmax).
    static let siblingMarginX100: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FORCE_SIBLING"]?
            .trimmingCharacters(in: .whitespaces).lowercased(),
            ["1", "true", "on", "yes"].contains(raw)
        {
            return 100_000
        }
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_SIBLING_MARGIN_X100"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), v >= 0
        {
            return v
        }
        return 60
    }()

    /// Stage 1: Fused 1-pass `base + bias` + `(top1, top2)` reduction over `V` vocab entries
    /// (eliminates intermediate `[B, V]` write/read; 1.19x faster than `base + bias -> argMax`).
    static let top2PartialKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_top2_partial",
        inputNames: ["base", "bias"],
        outputNames: ["pVal1", "pIdx1", "pVal2", "pIdx2"],
        source: """
            const uint b = threadgroup_position_in_grid.y;
            const uint g = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint stride = uint(GROUPS) * 256u;
            const size_t rowOff = size_t(b) * uint(PADDED);
            float v1 = -INFINITY, v2 = -INFINITY;
            uint i1 = 0u, i2 = 0u;
            for (uint idx = g * 256u + tid; idx < uint(V); idx += stride) {
                const float x = float(base[rowOff + idx]) + float(bias[rowOff + idx]);
                if (!isnan(x)) {
                    if (x > v1 || (x == v1 && idx < i1)) {
                        v2 = v1; i2 = i1;
                        v1 = x;  i1 = idx;
                    } else if (x > v2 || (x == v2 && idx < i2)) {
                        v2 = x;  i2 = idx;
                    }
                }
            }
            threadgroup float sv1[256], sv2[256];
            threadgroup uint si1[256], si2[256];
            sv1[tid] = v1; si1[tid] = i1;
            sv2[tid] = v2; si2[tid] = i2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float ov1 = sv1[tid + s], ov2 = sv2[tid + s];
                    const uint oi1 = si1[tid + s], oi2 = si2[tid + s];
                    if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi1 < si1[tid])) {
                        const float old1 = sv1[tid]; const uint oldi1 = si1[tid];
                        sv1[tid] = ov1; si1[tid] = oi1;
                        if (old1 > ov2 || (old1 == ov2 && oldi1 < oi2)) {
                            sv2[tid] = old1; si2[tid] = oldi1;
                        } else {
                            sv2[tid] = ov2; si2[tid] = oi2;
                        }
                    } else if (ov1 > sv2[tid] || (ov1 == sv2[tid] && oi1 < si2[tid])) {
                        sv2[tid] = ov1; si2[tid] = oi1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                const size_t outAt = size_t(b) * uint(GROUPS) + g;
                pVal1[outAt] = sv1[0]; pIdx1[outAt] = si1[0];
                pVal2[outAt] = sv2[0]; pIdx2[outAt] = si2[0];
            }
            """)

    /// Stage 2: Finalize 128 partial `(top1, top2)` entries, apply scalar softcap ONLY to
    /// `(v1, v2)`, and emit `[B]` int32 `tok1`, `tok2`, and GPU `useSib` (`margin < thresh`).
    static let top2FinalizeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_top2_finalize",
        inputNames: ["pVal1", "pIdx1", "pVal2", "pIdx2"],
        outputNames: ["tok1", "tok2", "useSib"],
        source: """
            const uint b = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const size_t off = size_t(b) * uint(GROUPS) + tid;
            threadgroup float sv1[GROUPS], sv2[GROUPS];
            threadgroup uint si1[GROUPS], si2[GROUPS];
            sv1[tid] = pVal1[off]; si1[tid] = pIdx1[off];
            sv2[tid] = pVal2[off]; si2[tid] = pIdx2[off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = uint(GROUPS) >> 1; s > 0u; s >>= 1) {
                if (tid < s) {
                    const float ov1 = sv1[tid + s], ov2 = sv2[tid + s];
                    const uint oi1 = si1[tid + s], oi2 = si2[tid + s];
                    if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi1 < si1[tid])) {
                        const float old1 = sv1[tid]; const uint oldi1 = si1[tid];
                        sv1[tid] = ov1; si1[tid] = oi1;
                        if (old1 > ov2 || (old1 == ov2 && oldi1 < oi2)) {
                            sv2[tid] = old1; si2[tid] = oldi1;
                        } else {
                            sv2[tid] = ov2; si2[tid] = oi2;
                        }
                    } else if (ov1 > sv2[tid] || (ov1 == sv2[tid] && oi1 < si2[tid])) {
                        sv2[tid] = ov1; si2[tid] = oi1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                tok1[b] = int(si1[0]);
                tok2[b] = int(si2[0]);
                const float cap = float(CAP_X100) * 0.01f;
                const float c1 = cap > 0.0f ? cap * metal::tanh(sv1[0] / cap) : sv1[0];
                const float c2 = (isfinite(sv2[0]) && cap > 0.0f)
                    ? cap * metal::tanh(sv2[0] / cap) : sv2[0];
                const float margin = isfinite(sv2[0]) ? (c1 - c2) : 30.0f;
                const float thresh = float(MARGIN_X100) * 0.01f;
                useSib[b] = (isfinite(sv2[0]) && si1[0] != si2[0] && margin < thresh) ? 1 : 0;
            }
            """)

    /// Fused 1-pass greedy `(top1, top2, useSib)` over `base + bias` (100% exact vs
    /// `argMax((base + bias)[0..., 0..<V])` and 1.19x faster, zero 200k softmax).
    func draftTokensWithTop2(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> (tokens: MLXArray, top2: MLXArray, useSib: MLXArray)
    {
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed()).asType(base.dtype)
        let batch = base.dim(0)
        let padded = base.dim(-1)
        let v = min(configuration.vocabularySize, padded)
        let groups = 128
        let capX100 = max(0, Int((configuration.finalLogitSoftcapping * 100.0).rounded()))
        let partials = Self.top2PartialKernel(
            [base, bias],
            template: [("T", base.dtype), ("V", v), ("PADDED", padded), ("GROUPS", groups)],
            grid: (groups * 256, batch, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[batch, groups], [batch, groups], [batch, groups], [batch, groups]],
            outputDTypes: [.float32, .uint32, .float32, .uint32])
        let finalized = Self.top2FinalizeKernel(
            partials,
            template: [
                ("GROUPS", groups), ("CAP_X100", capX100),
                ("MARGIN_X100", Self.siblingMarginX100),
            ],
            grid: (batch * groups, 1, 1),
            threadGroup: (groups, 1, 1),
            outputShapes: [[batch], [batch], [batch]],
            outputDTypes: [.int32, .int32, .int32])
        return (finalized[0], finalized[1], finalized[2])
    }

    /// Greedy draft ids [B] int32 via fused 1-pass `base + bias` reduction.
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        draftTokensWithTop2(base: base, latent: latent, head: head).tokens
    }

    /// Greedy draft `(top1, top2, useSib)` [B] int32 of Markov step `step`: works on
    /// both the certified path (`(tau1, tau2)` exact `selectTop2`) and the full path.
    func draftTokensWithTop2(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead
    ) -> (tokens: MLXArray, top2: MLXArray, useSib: MLXArray) {
        guard let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        else {
            return draftTokensWithTop2(
                base: plan.baseLogits![0..., step, 0...], latent: latent, head: head)
        }
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
        return certified.selectTop2(
            rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
            upper: upper[0..., step, 0...], bias: bias, marginX100: Self.siblingMarginX100)
    }

    /// Joint-Bayes S1 tuning knobs (1-build ABAB ablation on mac-mini-m4).
    static let bayesDeltaX100: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_BAYES_DELTA_X100"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), v >= 0
        {
            return v
        }
        return 150
    }()

    static let bayesStep1DeltaX100: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_BAYES_STEP1_DELTA_X100"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), v >= 0
        {
            return v
        }
        return 100
    }()

    static let bayesInvTCalX1000: Int = {
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_INV_TCAL_X1000"],
            let v = Int(raw.trimmingCharacters(in: .whitespaces)), v > 0
        {
            return v
        }
        return 1000
    }()

    /// Greedy draft `(top1, top2, p1, p2, useSibMargin)` of Markov step `step`:
    /// composes Rev-2 `CS_STEP1` when enabled with certified `Z_cand` softmax.
    func draftTokensWithTop2Bayes(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead, deltaX100: Int
    ) -> (tokens: MLXArray, top2: MLXArray, p1: MLXArray, p2: MLXArray, useSib: MLXArray) {
        if let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        {
            if step > 0, Self.csStep1Enabled, let foldNorm = head.foldNorm,
                latent.dtype == .bfloat16, head.foldWeight.dtype == .bfloat16,
                head.foldBias.dtype == .bfloat16, head.foldWeight.dim(1) % 8 == 0
            {
                return certified.selectWithCSBayes(
                    rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
                    upper: upper[0..., step, 0...], latent: latent,
                    foldWeight: head.foldWeight, foldBias: head.foldBias, foldNorm: foldNorm,
                    deltaX100: deltaX100, invTCalX1000: Self.bayesInvTCalX1000,
                    marginX100: Self.siblingMarginX100)
            }
            let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
            return certified.selectTop2Bayes(
                rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
                upper: upper[0..., step, 0...], bias: bias,
                deltaX100: deltaX100, invTCalX1000: Self.bayesInvTCalX1000,
                marginX100: Self.siblingMarginX100)
        }
        let t = draftTokensWithTop2(
            base: plan.baseLogits![0..., step, 0...], latent: latent, head: head)
        let batch = t.tokens.dim(0)
        let isSib = t.useSib .!= 0
        let p1 = MLX.where(isSib, MLXArray(Float(0.45)), MLXArray(Float(0.80))).reshaped(batch)
        let p2 = MLX.where(isSib, MLXArray(Float(0.35)), MLXArray(Float(0.10))).reshaped(batch)
        return (t.tokens, t.top2, p1, p2, t.useSib)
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
        if Self.csStep1Enabled, let foldNorm = head.foldNorm,
            latent.dtype == .bfloat16, head.foldWeight.dtype == .bfloat16,
            head.foldBias.dtype == .bfloat16, head.foldWeight.dim(1) % 8 == 0
        {
            return certified.selectWithCS(
                rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
                upper: upper[0..., step, 0...], latent: latent,
                foldWeight: head.foldWeight, foldBias: head.foldBias, foldNorm: foldNorm)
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
        if Self.dsparkQuantEnabled {
            model.applyDSparkQuantization()
            // Evaluate packed quantized parameters once so no request pays.
            eval(model.parameters())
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
                return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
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
