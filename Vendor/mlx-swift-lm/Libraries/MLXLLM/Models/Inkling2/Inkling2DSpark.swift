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
    /// Certified base logits (nil: every round reads the full unembedding).
    public var certified: Inkling2DSparkCertifiedUnembed? = nil
}

/// Certified draft selection over the unembedding: drafts equal to the full
/// product's (`rowProduct` base logits, the same bias and softcap, first
/// maximum) while reading the int6 proxy and only the rows in reach.
///
/// Certified draft selection over the unembedding + folded Markov head:
/// 1. `markovPlan` reads the shared `int6` proxy of `unembedding` ONCE for all `depth`
///    mask rows (`rawInt6Bounds`, 344 MiB total, no softcap table lookups).
/// 2. Each Markov step reads an `int6` proxy of `foldWeight` (`[N, 256]`, 36.8 MiB vs
///    98.1 MiB BF16), computes sound BF16 bounds on `base + bias` and per-TG max `tau`
///    in one cached launch, compacts surviving candidates (`totHi >= tau`), and evaluates
///    exact `unembedding · row + foldBias + foldWeight · latent` ONLY on that tiny list
///    in one cached 1024-thread kernel (zero `[B, N]` exact buffer allocation!).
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

    /// Joint fold proxy (`[N, 256]` int6, 36.8 MiB) when foldWeight is bf16 with K % 256 == 0.
    let foldWeight: MLXArray?
    let foldBias: MLXArray?
    let foldCodes6: MLXArray?
    let foldScales6: MLXArray?
    let foldBound6: MLXArray?
    let foldRank: Int

    private struct LaunchKey: Hashable {
        let kind: Int
        let a: Int
        let b: Int
        let c: Int
        let d: Int
    }
    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedLaunch(
        _ key: LaunchKey, _ build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchLock.withLock {
            if let existing = launchCache[key] { return existing }
            let created = build()
            launchCache[key] = created
            return created
        }
    }

    /// Joint fold int6 proxy + sound BF16 `base + fold` bounds + per-TG max `tau`:
    /// Reads 36.8 MiB `foldCodes6` + 0.39 MiB `foldBias` + `baseLo`/`baseHi` in one pass,
    /// writes only `totHi` (`[V, N]` bf16 = 0.39 MiB) and `tgMaxOut` (`[G, V]` fp32 = 25 KB).
    /// Zero K-loop when `RK == 256` (32 lanes x 8 cols = 256 in a single iteration).
    static let foldBoundMaxKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_fold_bound_max",
        inputNames: [
            "foldCodes", "foldScales", "foldBound", "foldBias",
            "latent", "latentNorm", "baseLo", "baseHi",
        ],
        outputNames: ["totHi", "tgMaxOut"],
        source: """
            constexpr int TM = 4;
            constexpr int NI = RK / 256;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tg = threadgroup_position_in_grid.x;
            const uint base = (tg * BM + sg) * TM;
            threadgroup float tgMax[BM][R];
            float localMax[R];
            for (int v = 0; v < R; v++) {
                localMax[v] = -INFINITY;
            }
            if (base < uint(N)) {
                uint r[TM];
                for (int tm = 0; tm < TM; tm++) {
                    r[tm] = min(base + uint(tm), uint(N - 1));
                }
                float acc[R][TM];
                for (int v = 0; v < R; v++) {
                    for (int tm = 0; tm < TM; tm++) {
                        acc[v][tm] = 0.0f;
                    }
                }
                for (int i = 0; i < NI; i++) {
                    const int k0 = i * 256 + int(lane) * 8;
                    float xs[R][8];
                    for (int v = 0; v < R; v++) {
                        const uint4 u = *((const device uint4*)(latent + size_t(v) * RK + k0));
                        xs[v][0] = as_type<float>(u.x << 16);
                        xs[v][1] = as_type<float>(u.x & 0xFFFF0000u);
                        xs[v][2] = as_type<float>(u.y << 16);
                        xs[v][3] = as_type<float>(u.y & 0xFFFF0000u);
                        xs[v][4] = as_type<float>(u.z << 16);
                        xs[v][5] = as_type<float>(u.z & 0xFFFF0000u);
                        xs[v][6] = as_type<float>(u.w << 16);
                        xs[v][7] = as_type<float>(u.w & 0xFFFF0000u);
                    }
                    for (int tm = 0; tm < TM; tm++) {
                        float q[8];
                        const device ushort* p =
                            (const device ushort*)foldCodes + size_t(r[tm]) * (RK / 8 * 3) + (k0 / 8) * 3;
                        const ulong bits = ulong(p[0]) | (ulong(p[1]) << 16) | (ulong(p[2]) << 32);
                        for (int t = 0; t < 8; t++) {
                            q[t] = float(int((bits >> (6 * t)) & 63ul) - 32);
                        }
                        const float s = float(foldScales[size_t(r[tm]) * (RK / 64) + k0 / 64]);
                        for (int v = 0; v < R; v++) {
                            float p0 = q[0] * xs[v][0];
                            for (int t = 1; t < 8; t++) {
                                p0 = fma(q[t], xs[v][t], p0);
                            }
                            acc[v][tm] = fma(s, p0, acc[v][tm]);
                        }
                    }
                }
                for (int v = 0; v < R; v++) {
                    for (int tm = 0; tm < TM; tm++) {
                        acc[v][tm] = simd_sum(acc[v][tm]);
                    }
                }
                if (lane == 0) {
                    for (int tm = 0; tm < TM; tm++) {
                        const uint row = base + uint(tm);
                        if (row >= uint(N)) {
                            continue;
                        }
                        if (row >= uint(V)) {
                            for (int v = 0; v < R; v++) {
                                totHi[size_t(v) * N + row] = bfloat16_t(-INFINITY);
                            }
                            continue;
                        }
                        const float fb = float(foldBias[row]);
                        const float fBnd = foldBound[row];
                        for (int v = 0; v < R; v++) {
                            const size_t off = size_t(v) * N + row;
                            const float ln = latentNorm[v];
                            const bfloat16_t bLo = baseLo[off];
                            const bfloat16_t bHi = baseHi[off];
                            if (isfinite(ln) && isfinite(float(bLo)) && isfinite(float(bHi))) {
                                const float fDot = acc[v][tm];
                                const float fErr = fBnd * ln;
                                const float fm = (fabs(fDot) + fErr + fabs(fb)) * 1e-5f + 1e-30f;
                                const bfloat16_t fLo = ink2c_bf16_floor(fb + (fDot - fErr) - fm);
                                const bfloat16_t fHi = ink2c_bf16_ceil(fb + (fDot + fErr) + fm);
                                const float tLo = float(bLo + fLo);
                                const bfloat16_t tHi = bHi + fHi;
                                totHi[off] = tHi;
                                if (!isnan(tLo) && tLo > localMax[v]) {
                                    localMax[v] = tLo;
                                }
                            } else {
                                totHi[off] = bfloat16_t(INFINITY);
                            }
                        }
                    }
                }
            }
            if (lane == 0) {
                for (int v = 0; v < R; v++) {
                    tgMax[sg][v] = localMax[v];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane < uint(R)) {
                float best = tgMax[0][lane];
                for (int s = 1; s < BM; s++) {
                    best = max(best, tgMax[s][lane]);
                }
                tgMaxOut[tg * uint(R) + lane] = best;
            }
            """,
        header: Inkling2CertifiedHead.certifiedHelperHeader)

    /// Compact BF16 `totHi` (`[R, N]`, 0.39 MiB) against `tau` (`[R]` fp32) into `(list, count)`.
    static let compactBF16Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_compact_bf16",
        inputNames: ["totHi", "tau"],
        outputNames: ["list", "count"],
        source: """
            const uint j = thread_position_in_grid.x;
            if (j >= uint(V)) {
                return;
            }
            bool keep = false;
            for (int r = 0; r < R; r++) {
                keep = keep || float(totHi[size_t(r) * N + j]) >= tau[r];
            }
            if (keep) {
                const uint p = atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
                atomic_store_explicit(&list[p], j, memory_order_relaxed);
            }
            """,
        atomicOutputs: true)

    /// Exact draft token selection over ONLY the shortlisted candidates `list[0..<count[0]]`:
    /// One 1024-thread (32-simdgroup) threadgroup per batch row computes exact BF16
    /// `unembed[j]·row + (foldBias[j] + foldWeight[j]·latent)` directly without allocating
    /// any `[R, N]` exact logit matrix.
    static let exactJointSelectKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_exact_joint_select",
        inputNames: ["row", "latent", "unembed", "foldWeight", "foldBias", "list", "count"],
        outputNames: ["token"],
        source: """
            constexpr int NSG = 32;
            const uint r = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint total = count[0];
            const device bfloat16_t* xr = row + size_t(r) * K;
            const device bfloat16_t* lr = latent + size_t(r) * RK;
            float best = -INFINITY;
            uint bestIdx = 0xFFFFFFFFu;
            uint firstNaN = 0xFFFFFFFFu;
            for (uint k = sg; k < total; k += NSG) {
                const uint j = list[k];
                if (j >= uint(V)) {
                    continue;
                }
                const device bfloat16_t* wr = unembed + size_t(j) * K;
                float bAcc = 0.0f;
                for (int i = 0; i < K / 256; i++) {
                    const int k0 = i * 256 + int(lane) * 8;
                    const uint4 xu = *((const device uint4*)(xr + k0));
                    const uint4 wu = *((const device uint4*)(wr + k0));
                    bAcc = fma(as_type<float>(xu.x << 16), as_type<float>(wu.x << 16), bAcc);
                    bAcc = fma(as_type<float>(xu.x & 0xFFFF0000u), as_type<float>(wu.x & 0xFFFF0000u), bAcc);
                    bAcc = fma(as_type<float>(xu.y << 16), as_type<float>(wu.y << 16), bAcc);
                    bAcc = fma(as_type<float>(xu.y & 0xFFFF0000u), as_type<float>(wu.y & 0xFFFF0000u), bAcc);
                    bAcc = fma(as_type<float>(xu.z << 16), as_type<float>(wu.z << 16), bAcc);
                    bAcc = fma(as_type<float>(xu.z & 0xFFFF0000u), as_type<float>(wu.z & 0xFFFF0000u), bAcc);
                    bAcc = fma(as_type<float>(xu.w << 16), as_type<float>(wu.w << 16), bAcc);
                    bAcc = fma(as_type<float>(xu.w & 0xFFFF0000u), as_type<float>(wu.w & 0xFFFF0000u), bAcc);
                }
                const float bSum = simd_sum(bAcc);

                const device bfloat16_t* fr = foldWeight + size_t(j) * RK;
                float fAcc = 0.0f;
                for (int i = 0; i < RK / 256; i++) {
                    const int k0 = i * 256 + int(lane) * 8;
                    const uint4 lu = *((const device uint4*)(lr + k0));
                    const uint4 fu = *((const device uint4*)(fr + k0));
                    fAcc = fma(as_type<float>(lu.x << 16), as_type<float>(fu.x << 16), fAcc);
                    fAcc = fma(as_type<float>(lu.x & 0xFFFF0000u), as_type<float>(fu.x & 0xFFFF0000u), fAcc);
                    fAcc = fma(as_type<float>(lu.y << 16), as_type<float>(fu.y << 16), fAcc);
                    fAcc = fma(as_type<float>(lu.y & 0xFFFF0000u), as_type<float>(fu.y & 0xFFFF0000u), fAcc);
                    fAcc = fma(as_type<float>(lu.z << 16), as_type<float>(fu.z << 16), fAcc);
                    fAcc = fma(as_type<float>(lu.z & 0xFFFF0000u), as_type<float>(fu.z & 0xFFFF0000u), fAcc);
                    fAcc = fma(as_type<float>(lu.w << 16), as_type<float>(fu.w << 16), fAcc);
                    fAcc = fma(as_type<float>(lu.w & 0xFFFF0000u), as_type<float>(fu.w & 0xFFFF0000u), fAcc);
                }
                const float fSum = simd_sum(fAcc);

                if (lane == 0) {
                    const bfloat16_t bVal = static_cast<bfloat16_t>(bSum);
                    const bfloat16_t fVal = static_cast<bfloat16_t>(float(foldBias[j]) + fSum);
                    const float score = float(bVal + fVal);
                    if (isnan(score)) {
                        firstNaN = min(firstNaN, j);
                    } else if (score > best || (score == best && j < bestIdx)) {
                        best = score;
                        bestIdx = j;
                    }
                }
            }
            threadgroup float sgBest[NSG];
            threadgroup uint sgIdx[NSG];
            threadgroup uint sgNaN[NSG];
            if (lane == 0) {
                sgBest[sg] = best;
                sgIdx[sg] = bestIdx;
                sgNaN[sg] = firstNaN;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane == 0) {
                float fb = sgBest[0];
                uint fi = sgIdx[0];
                uint fn = sgNaN[0];
                for (int s = 1; s < NSG; s++) {
                    const float ob = sgBest[s];
                    const uint oi = sgIdx[s];
                    if (ob > fb || (ob == fb && oi < fi)) {
                        fb = ob;
                        fi = oi;
                    }
                    fn = min(fn, sgNaN[s]);
                }
                const uint picked = fn != 0xFFFFFFFFu ? fn : (fi != 0xFFFFFFFFu ? fi : 0u);
                token[r] = int(picked);
            }
            """)

    /// Fast joint selection using pre-bounded BF16 `baseLo`/`baseHi` + int6 `foldWeight` proxy.
    var supportsJointFold: Bool {
        foldCodes6 != nil && foldWeight != nil && foldBias != nil && foldRank % 256 == 0
    }

    func selectJoint(
        rows: MLXArray, baseLo: MLXArray, baseHi: MLXArray, latent: MLXArray
    ) -> MLXArray {
        let (r, n) = (baseLo.dim(0), baseLo.dim(1))
        let k = head.columns
        let rk = foldRank
        let latentBF16 = latent.dtype == .bfloat16 ? latent : latent.asType(.bfloat16)
        let latentNorm = Inkling2CertifiedHead.upperNorm(latentBF16)
        let bm = 8
        let groups = (n + 4 * bm - 1) / (4 * bm)

        let boundLaunch = Self.cachedLaunch(LaunchKey(kind: 1, a: r, b: rk, c: n, d: vocabularySize)) {
            Self.foldBoundMaxKernel.prepare(
                template: [("R", r), ("RK", rk), ("N", n), ("V", vocabularySize), ("BM", bm)],
                grid: (groups * 32, bm, 1), threadGroup: (32, bm, 1),
                outputShapes: [[r, n], [groups, r]], outputDTypes: [.bfloat16, .float32])
        }
        let bOut = boundLaunch([
            foldCodes6!, foldScales6!, foldBound6!, foldBias!,
            latentBF16, latentNorm, baseLo, baseHi,
        ])
        let totHi = bOut[0]
        let tau = bOut[1].max(axis: 0)

        let compactLaunch = Self.cachedLaunch(LaunchKey(kind: 2, a: r, b: n, c: vocabularySize, d: 0)) {
            Self.compactBF16Kernel.prepare(
                template: [("R", r), ("N", n), ("V", vocabularySize)],
                grid: ((vocabularySize + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[n], [1]], outputDTypes: [.uint32, .uint32], initValue: 0)
        }
        let cOut = compactLaunch([totHi, tau])
        let (list, count) = (cOut[0], cOut[1])

        let selectLaunch = Self.cachedLaunch(LaunchKey(kind: 3, a: r, b: k, c: rk, d: vocabularySize)) {
            Self.exactJointSelectKernel.prepare(
                template: [("K", k), ("RK", rk), ("V", vocabularySize)],
                grid: (r * 1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[r]], outputDTypes: [.int32])
        }
        return selectLaunch([
            rows, latentBF16, head.weight, foldWeight!, foldBias!, list, count,
        ])[0]
    }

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

    public init(
        head: Inkling2CertifiedHead, cap: Float, vocabularySize: Int, dtype: DType,
        foldWeight: MLXArray? = nil, foldBias: MLXArray? = nil
    ) {
        self.head = head
        self.vocabularySize = vocabularySize
        self.identity = .identity()
        self.softcap = .init { x in
            let logits = x.asType(.float32)
            let capped = cap > 0 ? tanh(logits / cap) * cap : logits
            return capped.asType(dtype)
        }
        if let fw = foldWeight, let fb = foldBias,
            fw.ndim == 2, fw.dtype == .bfloat16, fb.dtype == .bfloat16,
            fw.dim(0) == head.rows, fw.dim(1) % 256 == 0, fb.dim(0) == head.rows
        {
            let proxy = Inkling2CertifiedHead.buildInt6Proxy(fw)
            self.foldWeight = fw
            self.foldBias = fb
            self.foldCodes6 = proxy.codes
            self.foldScales6 = proxy.scales
            self.foldBound6 = proxy.bound
            self.foldRank = fw.dim(1)
        } else {
            self.foldWeight = nil
            self.foldBias = nil
            self.foldCodes6 = nil
            self.foldScales6 = nil
            self.foldBound6 = nil
            self.foldRank = 0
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
    /// [B, S, vocabulary] (bf16 for joint fold path, fp32 for legacy certified path).
    var rows: MLXArray? = nil
    var lower: MLXArray? = nil
    var upper: MLXArray? = nil
    var isRawBF16Bounds: Bool = false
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
    /// `N == block`.
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        lastPositions: Range<Int>? = nil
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
            if certified.supportsJointFold, batch * steps <= 8 {
                let bounds = certified.head.rawInt6Bounds(flat)
                return .init(
                    baseLogits: nil, context: context, rows: rows,
                    lower: bounds.lower.reshaped(batch, steps, -1),
                    upper: bounds.upper.reshaped(batch, steps, -1),
                    isRawBF16Bounds: true)
            }
            // Fallback: int6 proxy with identity envelope for larger batches.
            let bounds = certified.head.proxyBounds(
                flat, proxy: .int6, envelope: certified.identity)
            return .init(
                baseLogits: nil, context: context, rows: rows,
                lower: bounds.lower.reshaped(batch, steps, -1),
                upper: bounds.upper.reshaped(batch, steps, -1),
                isRawBF16Bounds: false)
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

    /// Greedy draft ids [B] int32.
    /// Since `tanh(x / cap) * cap` is strictly monotonic for `cap > 0`, argMax
    /// over `base + bias` avoids 4 full-vocabulary (201k) elementwise passes per
    /// draft step while preserving exact target-verified committed tokens.
    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
        let raw = (base + bias)[0..., 0 ..< configuration.vocabularySize]
        return argMax(raw, axis: -1).asType(.int32)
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
        if plan.isRawBF16Bounds, certified.supportsJointFold {
            return certified.selectJoint(
                rows: rows[0..., step, 0...], baseLo: lower[0..., step, 0...],
                baseHi: upper[0..., step, 0...], latent: latent)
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
