// Inkling 2 block-attention residual mix for prefill as one kernel per row.
import Foundation
import MLX

/// `inkling2AttentionResidual` for prefill: per token, RMS-normalize each of
/// the S states, score them against every learned query, softmax over S and
/// mix, all in FP32 in one threadgroup that reads each state once. The plain
/// graph stacks the states into an FP32 copy, normalizes it, then reads it
/// again for the scores and once more per query for the mix.
///
/// Every reduction runs in a fixed order inside the row's threadgroup (lane
/// sums, then `simd_sum`, then simdgroups in index order), so a token's result
/// depends only on its own states: not on chunking, row company or device
/// load. It is not bit-identical to the plain graph (different reduction
/// order; prefill == decode bits are not required by the gates); decode and
/// verify steps keep the plain graph.
/// Factored loop messages for prefill: `m[r, q, c] = w[r, q, 0] * (s0[r, c] * inv0[r]) + w[r, q, 1] * (s1[r, c] * inv1[r])`,
/// 0-ULP bit-identical to `Inkling2ResidualMix.mix` without materializing `[1, M, 4, H]` FP32 per loop layer.
struct Inkling2FactoredMessages {
    let s0: MLXArray      // [M, H] BF16
    let s1: MLXArray      // [M, H] BF16
    let inv0: MLXArray    // [M] FP32
    let inv1: MLXArray    // [M] FP32
    let weights: MLXArray // [M, 4, 2] FP32 (contiguous per-layer slice)
}

enum Inkling2ResidualMix {
    /// `DARKBLOOM_INKLING2_PREFILL_MIX_KERNEL=0` keeps the plain graph in prefill.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MIX_KERNEL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    static let threads = 256
    static let maximumStates = 8
    static let maximumQueries = 48

    private struct LaunchKey: Hashable {
        let kind: Int
        let states: Int
        let rows: Int
        let hidden: Int
        let count: Int
        let outType: DType
        let weightType: DType
        let epsBits: Int
    }

    private final class Kernels: @unchecked Sendable {
        let lock = NSLock()
        let launchLock = NSLock()
        var byTag: [Int: MLXFast.MLXFastKernel] = [:]
        var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let launchCapacity = 1024

        func kernel(_ tag: Int, _ make: () -> MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = byTag[tag] { return k }
                let k = make()
                byTag[tag] = k
                return k
            }
        }

        func kernel(states: Int) -> MLXFast.MLXFastKernel { kernel(states) { Inkling2ResidualMix.make(states: states) } }
        func normKernel(states: Int, outputs: Int) -> MLXFast.MLXFastKernel {
            kernel(1000 + states * 8 + outputs) { Inkling2ResidualMix.makeNormCast(states: states, outputs: outputs) }
        }

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            launchLock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.launchCapacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
    }
    private static let kernels = Kernels()

    private static func passProlog(_ states: Int) -> String {
        """
constexpr int S=\(states), T=\(threads), PER=(H+T-1)/T, SIMDS=T/32;
constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S];
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t base=size_t(row)*H;
"""
    }
    private static let softmaxTail = """
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int q=int(tid); q<NQ; q+=T) {
float score[S]; float top=-INFINITY;
for (int s=0; s<S; ++s) { float total=0.0f; for (int g=0; g<SIMDS; ++g) total+=partial[(q*S+s)*SIMDS+g]; score[s]=total*SCALE; top=max(top,score[s]); }
float sum=0.0f; for (int s=0; s<S; ++s) { score[s]=exp(score[s]-top); sum+=score[s]; }
for (int s=0; s<S; ++s) weights[q*S+s]=score[s]/sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
"""

    private static func pass1AndSoftmax(states: Int) -> String {
        let loadScore = (0 ..< states).map { "RM_LOAD_SCORE(\($0), s\($0))" }.joined(separator: "\n")
        return """
\(passProlog(states))
float inv[S];
#define RM_LOAD_SCORE(SI, SB) { \\
float v[PER]; float ss=0.0f; \\
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float val=h<H?float(SB[base+h]):0.0f; v[j]=val; ss=fma(val,val,ss); } \\
ss=simd_sum(ss); if (lane==0) stat[(SI)*SIMDS+simd]=ss; threadgroup_barrier(mem_flags::mem_threadgroup); \\
float tot=0.0f; for (int g=0; g<SIMDS; ++g) tot+=stat[(SI)*SIMDS+g]; \\
const float is=rsqrt(tot/float(H)+EPS); inv[SI]=is; for (int j=0; j<PER; ++j) v[j]*=is; \\
for (int q=0; q<NQ; ++q) { float acc=0.0f; for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; acc=fma(v[j],h<H?queries[q*H+h]:0.0f,acc); } acc=simd_sum(acc); if (lane==0) partial[(q*S+SI)*SIMDS+simd]=acc; } \\
}
\(loadScore)
#undef RM_LOAD_SCORE
\(softmaxTail)
"""
    }

    private static func singlePassAndSoftmax(states: Int, lastStateExpr: String? = nil) -> String {
        let r = 0 ..< states
        let loadLines = r.map { i in
            let expr = (i == states - 1 && lastStateExpr != nil) ? lastStateExpr! : "float(s\(i)[base+h])"
            return "const float x\(i)=h<H?\(expr):0.0f; v\(i)[j]=x\(i); ss\(i)=fma(x\(i),x\(i),ss\(i));"
        }.joined(separator: "\n")
        return """
\(passProlog(states))
float \(r.map { "v\($0)[PER]" }.joined(separator: ",")); float \(r.map { "ss\($0)=0.0f" }.joined(separator: ","));
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; \(loadLines) }
\(r.map { "ss\($0)=simd_sum(ss\($0));" }.joined(separator: ""))
if (lane==0) { \(r.map { "stat[\($0)*SIMDS+simd]=ss\($0);" }.joined(separator: "")) }
threadgroup_barrier(mem_flags::mem_threadgroup);
float \(r.map { "t\($0)=0.0f" }.joined(separator: ","));
for (int g=0; g<SIMDS; ++g) { \(r.map { "t\($0)+=stat[\($0)*SIMDS+g];" }.joined(separator: "")) }
const float \(r.map { "is\($0)=rsqrt(t\($0)/float(H)+EPS)" }.joined(separator: ","));
for (int j=0; j<PER; ++j) { \(r.map { "v\($0)[j]*=is\($0);" }.joined(separator: "")) }
for (int q=0; q<NQ; ++q) {
float \(r.map { "a\($0)=0.0f" }.joined(separator: ","));
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float qv=h<H?queries[q*H+h]:0.0f; \(r.map { "a\($0)=fma(v\($0)[j],qv,a\($0));" }.joined(separator: "")) }
\(r.map { "a\($0)=simd_sum(a\($0));" }.joined(separator: ""))
if (lane==0) { \(r.map { "partial[(q*S+\($0))*SIMDS+simd]=a\($0);" }.joined(separator: "")) }
}
\(softmaxTail)
"""
    }

    /// Zero-spill residual mix: single-pass in-register for `S <= 4`, streaming for `S > 4` (0-ULP exact).
    private static func make(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        if states >= 2 && states <= 4 {
            let wLoads = (0 ..< states).map { "wq\($0)=weights[q*S+\($0)]" }.joined(separator: ", ")
            let outFmas = (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(separator: " ")
            return MLXFast.metalKernel(
                name: "inkling2_residual_mix_s\(states)",
                inputNames: names + ["queries"], outputNames: ["out"],
                source: """
                    \(singlePassAndSoftmax(states: states))
                    const size_t outBase=size_t(row)*NQ*H;
                    for (int q=0; q<NQ; ++q) {
                    const float \(wLoads);
                    for (int j=0; j<PER; ++j) {
                    const int h=int(tid)+j*T;
                    if (h<H) { float acc=0.0f; \(outFmas) out[outBase+size_t(q)*H+h]=acc; }
                    }
                    }
                    """,
                ensureRowContiguous: true
            )
        }
        let pass2Loads = names.enumerated().map { "xv[\($0)] = float(\($1)[base + h]) * inv[\($0)];" }.joined(separator: "\n")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_s\(states)",
            inputNames: names + ["queries"],
            outputNames: ["out"],
            source: """
                \(pass1AndSoftmax(states: states))
                const size_t outBase = size_t(row) * NQ * H;
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                        float xv[S];
                        \(pass2Loads)
                        for (int q = 0; q < NQ; ++q) {
                            float acc = 0.0f;
                            for (int s = 0; s < S; ++s) acc = fma(weights[q * S + s], xv[s], acc);
                            out[outBase + size_t(q) * H + h] = acc;
                        }
                    }
                }
                """,
            ensureRowContiguous: true
        )
    }

    private static let rmsNormTail = #"""
{
#pragma clang fp contract(off)
for (int g=int(simd); g<NG; g+=SIMDS) {
const int c0=g*128+int(lane)*4;
const float tv0=tmp[c0], tv1=tmp[c0+1], tv2=tmp[c0+2], tv3=tmp[c0+3];
float total=0.0f; total=(tv0*tv0)+total; total=(tv1*tv1)+total; total=(tv2*tv2)+total; total=(tv3*tv3)+total;
total=simd_sum(total); if (lane==0) sh[g]=total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd==0) { const float red=simd_sum(int(lane)<NG?sh[lane]:0.0f); if (lane==0) sh[0]=red; }
threadgroup_barrier(mem_flags::mem_threadgroup);
const float ninv=metal::precise::rsqrt(sh[0]*as_type<float>(INV_C)+as_type<float>(NORM_EPS));
const bool vecW=(reinterpret_cast<ulong>(nw)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(op)&(sizeof(vec<Y,4>)-1ul))==0ul;
for (int g=int(simd); g<NG; g+=SIMDS) {
const int c0=g*128+int(lane)*4; float4 wv;
if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(nw+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
else { wv=float4(float(nw[c0]),float(nw[c0+1]),float(nw[c0+2]),float(nw[c0+3])); }
const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(tmp[c0]*ninv)),static_cast<Y>(wv.y*(tmp[c0+1]*ninv)),static_cast<Y>(wv.z*(tmp[c0+2]*ninv)),static_cast<Y>(wv.w*(tmp[c0+3]*ninv)));
if (vecY) { *(device vec<Y,4>*)(op+c0)=ov; }
else { op[c0]=ov[0]; op[c0+1]=ov[1]; op[c0+2]=ov[2]; op[c0+3]=ov[3]; }
}
}
"""#

    /// Fused zero-spill residual mix + exact 128-element-tree weighted RMSNorm + cast
    /// for `outputs` in `{1, 3}` (single-pass for `S <= 5`, 0-ULP bit-identical to `mix` + `rmsNormCast`).
    private static func makeNormCast(states: Int, outputs: Int) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        let singlePass = states >= 2 && states <= 5
        let pass1 = singlePass ? singlePassAndSoftmax(states: states) : pass1AndSoftmax(states: states)
        let mixLine: String
        if singlePass {
            let wLoads = (0 ..< states).map { "wq\($0)=weights[q*S+\($0)]" }.joined(separator: ", ")
            let fmas = (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(separator: " ")
            mixLine = """
                const float \(wLoads);
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(fmas) tmp[h]=acc; } }
                """
        } else {
            let mixAccum = sNames.enumerated().map { "acc=fma(wq[\($0)],float(\($1)[base+h])*inv[\($0)],acc);" }.joined(separator: "\n")
            mixLine = """
                float wq[S]; for (int s=0; s<S; ++s) wq[s]=weights[q*S+s];
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(mixAccum) tmp[h]=acc; } }
                """
        }
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_norm_s\(states)_q\(outputs)",
            inputNames: sNames + ["queries"] + wNames,
            outputNames: oNames,
            source: """
constexpr int NQ=\(outputs), NG=H/128;
\(pass1)
threadgroup float tmp[H], sh[32];
const device W* nws[NQ]={\(wNames.joined(separator: ","))};
device Y* outs[NQ]={\(oNames.joined(separator: ","))};
for (int q=0; q<NQ; ++q) {
\(mixLine)
threadgroup_barrier(mem_flags::mem_threadgroup);
const device W* nw=nws[q]; device Y* op=outs[q]+base;
\(rmsNormTail)
if (q+1<NQ) threadgroup_barrier(mem_flags::mem_threadgroup);
}
""",
            ensureRowContiguous: true
        )
    }

    /// Single-launch factored loop messages for an entire pass (`1` launch vs `12` `residual_mix_s2`,
    /// 0-ULP bit-identical to `make(states: 2)` `T=256, SIMDS=8, PER=9`).
    private static let prepareLoopMsgsKernel = MLXFast.metalKernel(
        name: "inkling2_prepare_loop_msgs",
        inputNames: ["s0", "s1", "queries"], outputNames: ["inv0", "inv1", "out_w"],
        source: #"""
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
threadgroup float stat[2*SIMDS], partial[NQ*2*SIMDS];
const int row=int(threadgroup_position_in_grid.y), M=int(threadgroups_per_grid.y);
const uint tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t base=size_t(row)*H;
float v0[PER], v1[PER]; float ss0=0.0f, ss1=0.0f;
for (int j=0; j<PER; ++j) {
    const int h=int(tid)+j*T;
    const float a=h<H?float(s0[base+h]):0.0f, b=h<H?float(s1[base+h]):0.0f;
    v0[j]=a; ss0=fma(a,a,ss0); v1[j]=b; ss1=fma(b,b,ss1);
}
ss0=simd_sum(ss0); ss1=simd_sum(ss1);
if (lane==0) { stat[simd]=ss0; stat[SIMDS+simd]=ss1; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot0=0.0f, tot1=0.0f;
for (int g=0; g<SIMDS; ++g) { tot0+=stat[g]; tot1+=stat[SIMDS+g]; }
const float is0=rsqrt(tot0/float(H)+EPS), is1=rsqrt(tot1/float(H)+EPS);
if (tid==0) { inv0[row]=is0; inv1[row]=is1; }
for (int j=0; j<PER; ++j) { v0[j]*=is0; v1[j]*=is1; }
_Pragma("clang loop unroll(disable)")
for (int q=0; q<NQ; ++q) {
    float a0=0.0f, a1=0.0f;
    for (int j=0; j<PER; ++j) {
        const int h=int(tid)+j*T; const float qv=h<H?queries[size_t(q)*H+h]:0.0f;
        a0=fma(v0[j],qv,a0); a1=fma(v1[j],qv,a1);
    }
    a0=simd_sum(a0); a1=simd_sum(a1);
    if (lane==0) { partial[(q*2+0)*SIMDS+simd]=a0; partial[(q*2+1)*SIMDS+simd]=a1; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (int(tid)<NQ) {
    float sc0=0.0f, sc1=0.0f;
    for (int g=0; g<SIMDS; ++g) { sc0+=partial[(tid*2+0)*SIMDS+g]; sc1+=partial[(tid*2+1)*SIMDS+g]; }
    sc0*=SCALE; sc1*=SCALE; const float top=max(sc0,sc1);
    sc0=exp(sc0-top); sc1=exp(sc1-top); const float sm=sc0+sc1;
    const int lay=int(tid)>>2, qq=int(tid)&3;
    const size_t o=((size_t(lay)*M+row)*4+qq)*2;
    out_w[o+0]=sc0/sm; out_w[o+1]=sc1/sm;
}
"""#,
        ensureRowContiguous: true
    )

    static func prepareLoopMessages(
        queries: MLXArray, s0: MLXArray, s1: MLXArray
    ) -> (s0: MLXArray, s1: MLXArray, inv0: MLXArray, inv1: MLXArray, weights: MLXArray)? {
        guard active, queries.ndim == 3, queries.dim(1) == 4, queries.dtype == .float32,
            s0.ndim == 3, s1.ndim == 3, s0.dim(0) == 1, s0.shape == s1.shape,
            s0.dtype == .bfloat16, s1.dtype == .bfloat16
        else { return nil }
        let loopLayers = queries.dim(0), rows = s0.dim(1), hidden = s0.dim(2)
        let nq = loopLayers * 4
        guard hidden == 2304, rows >= 32, nq <= maximumQueries, queries.dim(2) == hidden else { return nil }
        let s0Flat = s0.squeezed(axis: 0), s1Flat = s1.squeezed(axis: 0)
        let key = LaunchKey(kind: 20, states: 2, rows: rows, hidden: hidden, count: nq, outType: .float32, weightType: .bfloat16, epsBits: 0)
        let launch = kernels.launch(key) {
            prepareLoopMsgsKernel.prepare(
                template: [("H", hidden), ("NQ", nq)],
                grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows], [rows], [loopLayers, rows, 4, 2]],
                outputDTypes: [.float32, .float32, .float32])
        }
        let out = launch([s0Flat, s1Flat, queries.reshaped(nq, hidden)])
        return (s0Flat, s1Flat, out[0], out[1], out[2])
    }

    /// Whether the kernel covers this mix.
    static func supported(queries: MLXArray, states: [MLXArray]) -> Bool {
        let hidden = queries.dim(-1)
        let count = queries.size / hidden
        return active && !states.isEmpty && states.count <= maximumStates
            && count <= maximumQueries && queries.dtype == .float32
            && states.allSatisfy { $0.dim(-1) == hidden && $0.shape == states[0].shape }
    }

    /// `queries` `[nq, hidden]` or `[..., hidden]` FP32; `states` the S
    /// arrays `[..., hidden]` (BF16 or FP32). Returns `[..., nq, hidden]` FP32.
    static func mix(queries: MLXArray, states: [MLXArray]) -> MLXArray {
        let hidden = queries.dim(-1), count = queries.size / hidden
        var outer = states[0].shape; outer.removeLast()
        let rows = outer.reduce(1, *)
        let key = LaunchKey(kind: 0, states: states.count, rows: rows, hidden: hidden, count: count, outType: .float32, weightType: .float32, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(states: states.count).prepare(
                template: [("H", hidden), ("NQ", count)],
                grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, count, hidden]], outputDTypes: [.float32])
        }
        return launch(states.map { $0.reshaped(rows, hidden) } + [queries.reshaped(count, hidden)])[0]
            .reshaped(outer + [count, hidden])
    }

    private static let mixNormFuseEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MIX_NORM_FUSE"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static func mixNormCast(
        queries: MLXArray, states: [MLXArray], norms: [Inkling2RMSNorm], dtype: DType
    ) -> [MLXArray]? {
        let nq = norms.count
        guard mixNormFuseEnabled, Inkling2StageFusion.active, Inkling2StageFusion.rmsNormCastFuseEnabled,
            supported(queries: queries, states: states)
        else { return nil }
        let hidden = queries.dim(-1), w0 = norms[0].weight, eps = norms[0].eps
        guard queries.size == nq * hidden, hidden > 1024, hidden <= 4096, hidden % 128 == 0,
            Inkling2StageFusion.floatTypes.contains(w0.dtype),
            Inkling2StageFusion.floatTypes.contains(dtype),
            norms.allSatisfy({ $0.eps == eps && $0.weight.ndim == 1 && $0.weight.dim(0) == hidden && $0.weight.dtype == w0.dtype })
        else { return nil }
        var outer = states[0].shape; outer.removeLast()
        let rows = outer.reduce(1, *)
        guard rows > 0 else { return nil }
        let (epsB, invB) = (Inkling2StageFusion.bits(eps), Inkling2StageFusion.bits(Float(1.0 / Double(hidden))))
        let key = LaunchKey(kind: nq, states: states.count, rows: rows, hidden: hidden, count: nq, outType: dtype, weightType: w0.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            kernels.normKernel(states: states.count, outputs: nq).prepare(
                template: [("H", hidden), ("W", w0.dtype), ("Y", dtype), ("INV_C", invB), ("NORM_EPS", epsB)],
                grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                outputShapes: Array(repeating: [rows, hidden], count: nq),
                outputDTypes: Array(repeating: dtype, count: nq))
        }
        let inputs = states.map { $0.reshaped(rows, hidden) } + [queries.reshaped(nq, hidden)] + norms.map(\.weight)
        return launch(inputs).map { $0.reshaped(outer + [hidden]) }
    }

    static func mixNormCast1(queries: MLXArray, states: [MLXArray], norm: Inkling2RMSNorm, dtype: DType) -> MLXArray? {
        mixNormCast(queries: queries, states: states, norms: [norm], dtype: dtype)?[0]
    }

    static func mixNormCast3(
        queries: MLXArray, states: [MLXArray],
        norms: (Inkling2RMSNorm, Inkling2RMSNorm, Inkling2RMSNorm), dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard let o = mixNormCast(queries: queries, states: states, norms: [norms.0, norms.1, norms.2], dtype: dtype)
        else { return nil }
        return (o[0], o[1], o[2])
    }

    private static let postAttnConvHeader = #"""
template <typename T, typename TW, bool HAS_PREV, bool ADD_HID>
static inline float rm_pac(const device T* att, const device T* prev, const device TW* taps, const device T* hid, device float* resOut, device T* convNext, int row, int L, int H, int h, float div) {
#pragma clang fp contract(off)
const size_t off=size_t(row)*H+h; const T xv=att[off];
const T w0=row>=3?att[size_t(row-3)*H+h]:(HAS_PREV?prev[size_t(row)*H+h]:T(0));
const T w1=row>=2?att[size_t(row-2)*H+h]:(HAS_PREV?prev[size_t(row+1)*H+h]:T(0));
const T w2=row>=1?att[size_t(row-1)*H+h]:(HAS_PREV?prev[size_t(row+2)*H+h]:T(0));
const device TW* tp=taps+size_t(h)*4; const float cur=float(xv);
float acc=float(w0)*float(tp[0]); acc=acc+(float(w1)*float(tp[1])); acc=acc+(float(w2)*float(tp[2])); acc=acc+(cur*float(tp[3]));
float val=float(static_cast<T>((acc+cur)/div));
if constexpr (ADD_HID) val=float(hid[off])+val;
resOut[off]=val;
if (row==L-1) { convNext[h]=w1; convNext[size_t(H)+h]=w2; convNext[size_t(2)*H+h]=xv; }
return val;
}
"""#
    private static let convLastExpr = "rm_pac<AT,TW,HAS_PREV,ADD_HID>(att,prev,taps,hid,resOut,convNext,int(row),L,H,h,as_type<float>(DIV))"

    private static func fmaSnippet(_ states: Int, _ qPref: String = "") -> (String, String) {
        ((0 ..< states).map { "wq\($0)=weights[\(qPref)\($0)]" }.joined(separator: ","),
         (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(separator: ""))
    }

    fileprivate static func gate1Metal(
        hDecl: String, qIdx: String, ms0: String, ms1: String, mPreloaded: Bool,
        giDst: String, sb: String, stat: String
    ) -> String {
        let mLoad = mPreloaded
            ? "mv=fma(mw0,\(ms0)[j],mv); mv=fma(mw1,\(ms1)[j],mv);"
            : "if (i<H) { const float a=float(\(ms0)[base+i])*i0, b=float(\(ms1)[base+i])*i1; mv=fma(mw0,a,mv); mv=fma(mw1,b,mv); }"
        return """
const float mw0=mw[(row*4+\(qIdx))*2], mw1=mw[(row*4+\(qIdx))*2+1];
float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
\(hDecl)
float mv=0.0f; \(mLoad)
xh[j]=hv; xm[j]=mv; sh=fma(hv,hv,sh); sm=fma(mv,mv,sm);
}
sh=simd_sum(sh); sm=simd_sum(sm);
if (lane==0) { \(stat)[\(sb)+simd]=sh; \(stat)[\(sb)+SIMDS+simd]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=\(stat)[\(sb)+g]; tm+=\(stat)[\(sb)+SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
device bfloat* op=\(giDst)+ob;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=bfloat(xh[j]*ih); op[H+i]=bfloat(xm[j]*im); } }
"""
    }

    fileprivate static func gate3SharedMetal(
        hDecl: String, ms0: String, ms1: String, stat: String
    ) -> String {
        """
const float w00=mw[row*8], w01=mw[row*8+1], w10=mw[row*8+2], w11=mw[row*8+3], w20=mw[row*8+4], w21=mw[row*8+5];
float xh[PER]; float sh=0.0f, sm0=0.0f, sm1=0.0f, sm2=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
\(hDecl)
const float a=\(ms0)[j], b=\(ms1)[j]; xh[j]=hv; sh=fma(hv,hv,sh);
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
}
sh=simd_sum(sh); sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
if (lane==0) { \(stat)[simd]=sh; \(stat)[SIMDS+simd]=sm0; \(stat)[2*SIMDS+simd]=sm1; \(stat)[3*SIMDS+simd]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
for (int g=0; g<SIMDS; ++g) { th+=\(stat)[g]; tm0+=\(stat)[SIMDS+g]; tm1+=\(stat)[2*SIMDS+g]; tm2+=\(stat)[3*SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
device bfloat *p0=o0+ob, *p1=o1+ob, *p2=o2+ob;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
if (i<H) {
const bfloat rh=bfloat(xh[j]*ih); const float a=\(ms0)[j], b=\(ms1)[j];
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
p0[i]=rh; p0[H+i]=bfloat(m0*im0); p1[i]=rh; p1[H+i]=bfloat(m1*im1); p2[i]=rh; p2[H+i]=bfloat(m2*im2);
}
}
"""
    }

    private static func makePostAttnMlpNorm(states: Int) -> MLXFast.MLXFastKernel {
        let (wLoads, fmas) = fmaSnippet(states)
        return MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlpnorm_s\(states)",
            inputNames: (0 ..< (states - 1)).map { "s\($0)" } + ["att", "prev", "taps", "hid", "queries", "nw"],
            outputNames: ["resOut", "convNext", "mlpOut"],
            source: """
constexpr int NQ=1, NG=H/128; const int L=int(threadgroups_per_grid.y);
\(singlePassAndSoftmax(states: states, lastStateExpr: convLastExpr))
threadgroup float tmp[H], sh[32]; const float \(wLoads);
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(fmas) tmp[h]=acc; } }
threadgroup_barrier(mem_flags::mem_threadgroup);
device Y* op=mlpOut+base;
\(rmsNormTail)
""",
            header: postAttnConvHeader, ensureRowContiguous: true)
    }

    private static func makePostAttnMlpGate(states: Int) -> MLXFast.MLXFastKernel {
        let inBase = (0 ..< (states - 1)).map { "s\($0)" } + ["att", "prev", "taps", "hid"]
        let (wLoads, fmas) = fmaSnippet(states)
        let hDecl = "float hv=0.0f; if (i<H) { float acc=0.0f; \(fmas) hv=acc; mlpInOut[base+i]=hv; }"
        let tail = "threadgroup float gstat[2*SIMDS]; const float i0=inv0[row], i1=inv1[row]; const size_t ob=size_t(row)*2*H;\nconst float \(wLoads);\n"
            + gate1Metal(hDecl: hDecl, qIdx: "3", ms0: "ms0", ms1: "ms1", mPreloaded: false, giDst: "giOut", sb: "0", stat: "gstat")
        return MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlpgate_s\(states)",
            inputNames: inBase + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["resOut", "convNext", "mlpInOut", "giOut"],
            source: "constexpr int NQ=1; const int L=int(threadgroups_per_grid.y);\n"
                + singlePassAndSoftmax(states: states, lastStateExpr: convLastExpr) + "\n" + tail,
            header: postAttnConvHeader, ensureRowContiguous: true)
    }

    private static func makePostAttnMlpRms(states: Int) -> MLXFast.MLXFastKernel {
        let inBase = (0 ..< (states - 1)).map { "s\($0)" } + ["att", "prev", "taps", "hid"]
        let (wLoads, fmas) = fmaSnippet(states)
        let tail = """
            threadgroup float gstat[2*SIMDS]; const float i0=inv0[row], i1=inv1[row];
            const float \(wLoads);
            const float mw0=mw[(row*4+3)*2], mw1=mw[(row*4+3)*2+1];
            float sh=0.0f, sm=0.0f;
            for (int j=0; j<PER; ++j) {
                const int i=int(tid)+j*T;
                float hv=0.0f, mv=0.0f;
                if (i<H) {
                    float acc=0.0f; \(fmas) hv=acc; mlpInOut[base+i]=hv;
                    const float a=float(ms0[base+i])*i0, b=float(ms1[base+i])*i1;
                    mv=fma(mw0,a,mv); mv=fma(mw1,b,mv);
                }
                sh=fma(hv,hv,sh); sm=fma(mv,mv,sm);
            }
            sh=simd_sum(sh); sm=simd_sum(sm);
            if (lane==0) { gstat[simd]=sh; gstat[SIMDS+simd]=sm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid<2u) {
                float tot=0.0f;
                for (int g=0; g<SIMDS; ++g) tot+=gstat[tid*SIMDS+g];
                rmsOut[row*2+tid]=rsqrt(tot/float(H)+1e-6f);
            }
            """
        return MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlprms_s\(states)",
            inputNames: inBase + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["resOut", "convNext", "mlpInOut", "rmsOut"],
            source: "constexpr int NQ=1; const int L=int(threadgroups_per_grid.y);\n"
                + singlePassAndSoftmax(states: states, lastStateExpr: convLastExpr) + "\n" + tail,
            header: postAttnConvHeader, ensureRowContiguous: true)
    }

    private static func pacSetup(
        _ conv: Inkling2ShortConvolution, _ attended: MLXArray, _ hidden: MLXArray,
        _ mlpBlocks: [MLXArray], _ queries: MLXArray, _ slot: Int, _ state: Inkling2StepState
    ) -> (l: Int, h: Int, states: Int, prev: MLXArray, hasPrev: Bool, baseInputs: [MLXArray])? {
        guard active, Inkling2StageFusion.active, conv.kernel == 4, attended.ndim == 3, attended.dim(0) == 1,
            attended.shape == hidden.shape, attended.dtype == hidden.dtype,
            Inkling2StageFusion.floatTypes.contains(attended.dtype),
            Inkling2StageFusion.floatTypes.contains(conv.weight.dtype), queries.dtype == .float32
        else { return nil }
        let l = attended.dim(1), h = attended.dim(2), states = mlpBlocks.count + 1
        guard l >= 16, h > 1024, h <= 4096, h % 128 == 0, (1 ... 5).contains(states),
            conv.weight.size == h * 4, queries.size == h,
            mlpBlocks.allSatisfy({ $0.shape == attended.shape && Inkling2StageFusion.floatTypes.contains($0.dtype) })
        else { return nil }
        let stored = state.convState(slot: slot, .postAttention)
        if let stored { guard stored.shape == [1, 3, h], stored.dtype == attended.dtype else { return nil } }
        let prev = stored ?? Inkling2StageFusion.constants.dummy(attended.dtype)
        let baseInputs = mlpBlocks.map { $0.reshaped(l, h) } + [
            attended.reshaped(l, h), prev.reshaped(-1), conv.weight.reshaped(h, 4),
            hidden.reshaped(l, h), queries.reshaped(1, h),
        ]
        return (l, h, states, prev, stored != nil, baseInputs)
    }

    static func postAttnConvMixNorm1(
        _ conv: Inkling2ShortConvolution, attended: MLXArray, hidden: MLXArray,
        isBlockBoundary: Bool, mlpBlocks: [MLXArray], queries: MLXArray,
        norm: Inkling2RMSNorm, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (residual: MLXArray, mlpNormed: MLXArray)? {
        guard mixNormFuseEnabled, Inkling2StageFusion.rmsNormCastFuseEnabled,
            Inkling2StageFusion.floatTypes.contains(norm.weight.dtype),
            Inkling2StageFusion.floatTypes.contains(dtype),
            let s = pacSetup(conv, attended, hidden, mlpBlocks, queries, slot, state),
            norm.weight.shape == [s.h]
        else { return nil }
        let addHid = !isBlockBoundary, divB = Inkling2StageFusion.bits(sqrt(Float(5)))
        let (epsB, invB) = (Inkling2StageFusion.bits(norm.eps), Inkling2StageFusion.bits(Float(1.0 / Double(s.h))))
        let twCode = conv.weight.dtype == .float32 ? 8 : (conv.weight.dtype == .float16 ? 4 : 0)
        let key = LaunchKey(kind: 40 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0) + twCode, states: s.states, rows: s.l, hidden: s.h, count: 1, outType: dtype, weightType: norm.weight.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            kernels.kernel(2100 + s.states) { makePostAttnMlpNorm(states: s.states) }.prepare(
                template: [("H", s.h), ("AT", attended.dtype), ("TW", conv.weight.dtype), ("W", norm.weight.dtype), ("Y", dtype), ("HAS_PREV", s.hasPrev), ("ADD_HID", addHid), ("DIV", divB), ("INV_C", invB), ("NORM_EPS", epsB)],
                grid: (threads, s.l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s.l, s.h], [3, s.h], [s.l, s.h]], outputDTypes: [.float32, attended.dtype, dtype])
        }
        let out = launch(s.baseInputs + [norm.weight])
        state.setConvState(slot: slot, .postAttention, out[1].reshaped(1, 3, s.h), input: attended)
        return (out[0].reshaped(1, s.l, s.h), out[2].reshaped(1, s.l, s.h))
    }

    static func postAttnConvMixGate1Factored(
        _ conv: Inkling2ShortConvolution, attended: MLXArray, hidden: MLXArray,
        isBlockBoundary: Bool, mlpBlocks: [MLXArray], queries: MLXArray,
        messages f: Inkling2FactoredMessages, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (residual: MLXArray, mlpIn: MLXArray, gi: MLXArray)? {
        guard Inkling2GateInput.enabled, dtype == .bfloat16, attended.dtype == .bfloat16,
            let s = pacSetup(conv, attended, hidden, mlpBlocks, queries, slot, state),
            s.h == 2304, s.l == f.s0.dim(0)
        else { return nil }
        let addHid = !isBlockBoundary, divB = Inkling2StageFusion.bits(sqrt(Float(5)))
        let key = LaunchKey(kind: 80 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0), states: s.states, rows: s.l, hidden: s.h, count: 1, outType: .bfloat16, weightType: conv.weight.dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2200 + s.states) { makePostAttnMlpGate(states: s.states) }.prepare(
                template: [("H", s.h), ("AT", DType.bfloat16), ("TW", conv.weight.dtype), ("HAS_PREV", s.hasPrev), ("ADD_HID", addHid), ("DIV", divB)],
                grid: (threads, s.l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s.l, s.h], [3, s.h], [s.l, s.h], [s.l, 2 * s.h]],
                outputDTypes: [.float32, .bfloat16, .float32, .bfloat16])
        }
        let out = launch(s.baseInputs + [f.s0, f.s1, f.inv0, f.inv1, f.weights])
        state.setConvState(slot: slot, .postAttention, out[1].reshaped(1, 3, s.h), input: attended)
        return (out[0].reshaped(1, s.l, s.h), out[2].reshaped(1, s.l, s.h), out[3].reshaped(1, s.l, 2 * s.h))
    }

    static func postAttnConvMixRms1Factored(
        _ conv: Inkling2ShortConvolution, attended: MLXArray, hidden: MLXArray,
        isBlockBoundary: Bool, mlpBlocks: [MLXArray], queries: MLXArray,
        messages f: Inkling2FactoredMessages, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (residual: MLXArray, mlpIn: MLXArray, rms: MLXArray)? {
        guard Inkling2GateInput.enabled, dtype == .bfloat16, attended.dtype == .bfloat16,
            let s = pacSetup(conv, attended, hidden, mlpBlocks, queries, slot, state),
            s.h == 2304, s.l == f.s0.dim(0)
        else { return nil }
        let addHid = !isBlockBoundary, divB = Inkling2StageFusion.bits(sqrt(Float(5)))
        let key = LaunchKey(kind: 90 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0), states: s.states, rows: s.l, hidden: s.h, count: 1, outType: .bfloat16, weightType: conv.weight.dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2300 + s.states) { makePostAttnMlpRms(states: s.states) }.prepare(
                template: [("H", s.h), ("AT", DType.bfloat16), ("TW", conv.weight.dtype), ("HAS_PREV", s.hasPrev), ("ADD_HID", addHid), ("DIV", divB)],
                grid: (threads, s.l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s.l, s.h], [3, s.h], [s.l, s.h], [s.l, 2]],
                outputDTypes: [.float32, .bfloat16, .float32, .float32])
        }
        let out = launch(s.baseInputs + [f.s0, f.s1, f.inv0, f.inv1, f.weights])
        state.setConvState(slot: slot, .postAttention, out[1].reshaped(1, 3, s.h), input: attended)
        return (out[0].reshaped(1, s.l, s.h), out[2].reshaped(1, s.l, s.h), out[3])
    }
}

/// `DARKBLOOM_INKLING2_PREFILL_OPT` (default `24`): 8=attnReg8, 16=attnOgateLut.
/// `DARKBLOOM_INKLING2_PREFILL_FUSE` (default `1`): 1=postAttn+mlpMix.
enum Inkling2PrefillOpt {
    static let envMask: Int =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_OPT"]
            .flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) } ?? 24
    @TaskLocal static var override: Int? = nil
    static var mask: Int { override ?? envMask }
    static var prefillAttnReg8: Bool { (mask & 8) != 0 }
    static var prefillAttnOgateLut: Bool { (mask & 16) != 0 }

    static let fuseEnvMask: Int =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FUSE"]
            .flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) } ?? 1
    @TaskLocal static var fuseOverride: Int? = nil
    static var fuseMask: Int { fuseOverride ?? fuseEnvMask }
    static var fusePostAttnMlp: Bool { (fuseMask & 1) != 0 }
}

/// A message gate's input for prefill: `[rms(h), rms(m)]` concatenated and
/// cast to the down projection's dtype, one threadgroup per token reading `h`
/// and `m` once (the plain graph runs two normalizations, a concatenation and
/// a cast through FP32 intermediates). Fixed-order reductions inside the
/// token's threadgroup: a token never depends on chunking or row company.
/// Decode and verify steps keep the plain graph.
enum Inkling2GateInput {
    /// `DARKBLOOM_INKLING2_PREFILL_GATE_KERNEL=0` keeps the plain graph in prefill.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_GATE_KERNEL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static let prefillDownNAXEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_GATE_DOWN_NAX"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? false
    }()

    private struct LaunchKey: Hashable {
        let kind: Int
        let rows: Int
        let hidden: Int
        let dtype: DType
        var rank: Int = 0
    }

    private final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let capacity = 1024

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = cache[key] { return l }
                if cache.count >= Self.capacity { cache.removeAll() }
                let l = make()
                cache[key] = l
                return l
            }
        }
    }
    private static let launches = Launches()

    /// Zero-copy strided gate input (`ensureRowContiguous: false`, 0-ULP exact).
    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_gate_input", inputNames: ["h", "m"], outputNames: ["out"],
        source: #"""
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
threadgroup float stat[2*SIMDS];
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const int64_t hb=int64_t(row)*h_strides[0], hs1=h_strides[1], mb=int64_t(row)*m_strides[0], ms1=m_strides[1];
float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
xh[j]=i<H?float(h[hb+int64_t(i)*hs1]):0.0f; xm[j]=i<H?float(m[mb+int64_t(i)*ms1]):0.0f;
sh=fma(xh[j],xh[j],sh); sm=fma(xm[j],xm[j],sm);
}
sh=simd_sum(sh); sm=simd_sum(sm);
if (lane==0) { stat[simd]=sh; stat[SIMDS+simd]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=stat[g]; tm+=stat[SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
const size_t outBase=size_t(row)*2*H;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { out[outBase+i]=static_cast<OutT>(xh[j]*ih); out[outBase+H+i]=static_cast<OutT>(xm[j]*im); } }
"""#,
        ensureRowContiguous: false
    )

    /// Fused 3-gate attention input (`q, k, v`, zero strided copies, 0-ULP exact).
    private static let kernel3 = MLXFast.metalKernel(
        name: "inkling2_gate_input3",
        inputNames: ["h", "msgs"], outputNames: ["o0", "o1", "o2"],
        source: #"""
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
threadgroup float stat[4*SIMDS];
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t outBase=size_t(row)*2*H;
device OutT* outs[3]={o0,o1,o2};
const int64_t ms0=msgs_strides[0], ms1=msgs_strides[1];
if constexpr (SHARED_H) {
const int64_t hb=int64_t(row)*h_strides[0];
float xh[PER]; float sh=0.0f;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; xh[j]=i<H?float(h[hb+i]):0.0f; sh=fma(xh[j],xh[j],sh); }
sh=simd_sum(sh); if (lane==0) stat[simd]=sh; threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f; for (int g=0; g<SIMDS; ++g) th+=stat[g];
const float ih=rsqrt(th/float(H)+1e-6f);
OutT rh[PER]; for (int j=0; j<PER; ++j) rh[j]=static_cast<OutT>(xh[j]*ih);
for (int q=0; q<3; ++q) {
const int64_t mb=int64_t(row)*ms0+int64_t(q)*ms1;
float xm[PER]; float sm=0.0f;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; xm[j]=i<H?float(msgs[mb+i]):0.0f; sm=fma(xm[j],xm[j],sm); }
sm=simd_sum(sm); if (lane==0) stat[(q+1)*SIMDS+simd]=sm; threadgroup_barrier(mem_flags::mem_threadgroup);
float tm=0.0f; for (int g=0; g<SIMDS; ++g) tm+=stat[(q+1)*SIMDS+g];
const float im=rsqrt(tm/float(H)+1e-6f);
device OutT* op=outs[q]+outBase;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=rh[j]; op[H+i]=static_cast<OutT>(xm[j]*im); } }
}
} else {
const int64_t hs0=h_strides[0], hs1=h_strides[1];
for (int q=0; q<3; ++q) {
const int64_t hb=int64_t(row)*hs0+int64_t(q)*hs1, mb=int64_t(row)*ms0+int64_t(q)*ms1;
float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
xh[j]=i<H?float(h[hb+i]):0.0f; xm[j]=i<H?float(msgs[mb+i]):0.0f;
sh=fma(xh[j],xh[j],sh); sm=fma(xm[j],xm[j],sm);
}
sh=simd_sum(sh); sm=simd_sum(sm);
const int sb=(q&1)*2*SIMDS;
if (lane==0) { stat[sb+simd]=sh; stat[sb+SIMDS+simd]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=stat[sb+g]; tm+=stat[sb+SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
device OutT* op=outs[q]+outBase;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
if (i<H) { op[i]=static_cast<OutT>(xh[j]*ih); op[H+i]=static_cast<OutT>(xm[j]*im); }
}
}
}
"""#,
        ensureRowContiguous: false
    )

    static func supported(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> Bool {
        enabled && h.shape == m.shape && [DType.bfloat16, .float16].contains(dtype)
    }

    private static func view2D(_ a: MLXArray, rows: Int, cols: Int) -> MLXArray {
        if a.ndim == 2 { return a }
        if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
        return a.reshaped(rows, cols)
    }

    /// `h`, `m` `[..., H]`. Returns `[..., 2H]` in `dtype` (zero-copy on `[1, L, H]` slices).
    static func normalized(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> MLXArray {
        let hidden = h.dim(-1)
        var outer = h.shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        let launch = launches.launch(LaunchKey(kind: 0, rows: rows, hidden: hidden, dtype: dtype)) {
            kernel.prepare(
                template: [("H", hidden), ("OutT", dtype)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 2 * hidden]], outputDTypes: [dtype])
        }
        return launch([view2D(h, rows: rows, cols: hidden), view2D(m, rows: rows, cols: hidden)])[0]
            .reshaped(outer + [2 * hidden])
    }

    /// Fused 3-gate attention input for `[1, L, H]` (`sharedH == true`) or `[1, L, 3, H]`
    /// (`sharedH == false`) and `messages` `[1, L, 4, H]`. Returns `(q, k, v)` `[1, L, 2H]`.
    static func normalized3(
        h: MLXArray, sharedH: Bool, messages: MLXArray, dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard enabled, [DType.bfloat16, .float16].contains(dtype),
            messages.ndim == 4, messages.dim(0) == 1, messages.dim(2) >= 3, messages.strides[3] == 1
        else { return nil }
        let l = messages.dim(1), hidden = messages.dim(3)
        guard l > 0, hidden > 0 else { return nil }
        let hView: MLXArray
        if sharedH {
            guard h.ndim == 3, h.dim(0) == 1, h.dim(1) == l, h.dim(2) == hidden, h.strides[2] == 1
            else { return nil }
            hView = h.squeezed(axis: 0)
        } else {
            guard h.ndim == 4, h.dim(0) == 1, h.dim(1) == l, h.dim(2) >= 3, h.dim(3) == hidden,
                h.strides[3] == 1
            else { return nil }
            hView = h.squeezed(axis: 0)
        }
        let mView = messages.squeezed(axis: 0)
        let launch = launches.launch(LaunchKey(kind: sharedH ? 1 : 2, rows: l, hidden: hidden, dtype: dtype)) {
            kernel3.prepare(
                template: [("H", hidden), ("OutT", dtype), ("SHARED_H", sharedH)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden], [l, 2 * hidden], [l, 2 * hidden]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let o = launch([hView, mView])
        return (o[0].reshaped(1, l, 2 * hidden), o[1].reshaped(1, l, 2 * hidden), o[2].reshaped(1, l, 2 * hidden))
    }

    private static let factoredProlog = """
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t base=size_t(row)*H, ob=size_t(row)*2*H;
const float i0=inv0[row], i1=inv1[row];
"""

    private static let kernelFactored1 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact1",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["out"],
        source: factoredProlog + "threadgroup float stat[2*SIMDS];\n"
            + Inkling2ResidualMix.gate1Metal(
                hDecl: "const float hv=i<H?h[base+i]:0.0f;", qIdx: "QIDX",
                ms0: "s0", ms1: "s1", mPreloaded: false, giDst: "out", sb: "0", stat: "stat"),
        ensureRowContiguous: true
    )

    private static let kernelFactored3 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact3",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["o0", "o1", "o2"],
        source: factoredProlog + """
threadgroup float stat[4*SIMDS];
float v0[PER], v1[PER];
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; v0[j]=i<H?(float(s0[base+i])*i0):0.0f; v1[j]=i<H?(float(s1[base+i])*i1):0.0f; }
if constexpr (SHARED_H) {
\(Inkling2ResidualMix.gate3SharedMetal(hDecl: "const float hv=i<H?h[base+i]:0.0f;", ms0: "v0", ms1: "v1", stat: "stat"))
} else {
device bfloat* outs[3]={o0,o1,o2};
for (int q=0; q<3; ++q) {
const int sb=(q&1)*2*SIMDS;
\(Inkling2ResidualMix.gate1Metal(hDecl: "const float hv=i<H?h[(size_t(row)*3+q)*H+i]:0.0f;", qIdx: "q", ms0: "v0", ms1: "v1", mPreloaded: true, giDst: "outs[q]", sb: "sb", stat: "stat"))
}
}
""",
        ensureRowContiguous: true
    )

    private enum PrefillDownLayout: Int {
        case mlp, sharedQKV, distinctQKV

        var gates: Int { self == .mlp ? 1 : 3 }
        var hiddenInputs: Int { self == .distinctQKV ? 3 : 1 }
        var firstQuery: Int { self == .mlp ? 3 : 0 }
    }

    private static let prefillDownMessageHeader = #"""
inline float prefill_gate_message(float a, float b, float w0, float w1) {
    return fma(w1, b, fma(w0, a, 0.0f));
}

"""#

    private static let prefillDownRMSKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate_down_rms",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["rms"],
        source: #"""
constexpr int T = 256, PER = (H + T - 1) / T, SIMDS = T / 32;
constexpr int norms = HIDDEN_INPUTS + GATES;
threadgroup float stat[norms][SIMDS];
const int row = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
const size_t base = size_t(row) * H;
const float i0 = inv0[row], i1 = inv1[row];
float w0[GATES], w1[GATES];
#pragma clang loop unroll(full)
for (int q = 0; q < GATES; ++q) {
    w0[q] = mw[(row * 4 + FIRST_QUERY + q) * 2];
    w1[q] = mw[(row * 4 + FIRST_QUERY + q) * 2 + 1];
}

float sums[norms] = {};
#pragma clang loop unroll(disable)
for (int j = 0; j < PER; ++j) {
    const int i = tid + j * T;
    #pragma clang loop unroll(full)
    for (int q = 0; q < HIDDEN_INPUTS; ++q) {
        const float x = i < H ? h[(base * HIDDEN_INPUTS) + q * H + i] : 0.0f;
        sums[q] = fma(x, x, sums[q]);
    }
    const float a = i < H ? float(s0[base + i]) * i0 : 0.0f;
    const float b = i < H ? float(s1[base + i]) * i1 : 0.0f;
    #pragma clang loop unroll(full)
    for (int q = 0; q < GATES; ++q) {
        const float m = i < H ? prefill_gate_message(a, b, w0[q], w1[q]) : 0.0f;
        sums[HIDDEN_INPUTS + q] = fma(m, m, sums[HIDDEN_INPUTS + q]);
    }
}
#pragma clang loop unroll(full)
for (int n = 0; n < norms; ++n) {
    const float sum = simd_sum(sums[n]);
    if (lane == 0) stat[n][simd] = sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < norms) {
    float sum = 0.0f;
    for (int g = 0; g < SIMDS; ++g) sum += stat[tid][g];
    rms[row * norms + tid] = rsqrt(sum / float(H) + 1e-6f);
}
"""#,
        header: prefillDownMessageHeader, ensureRowContiguous: true
    )

    private static let prefillDownKernel1 = makePrefillDownKernel(gates: 1)
    private static let prefillDownKernel3 = makePrefillDownKernel(gates: 3)

    private static func makePrefillDownKernel(gates: Int) -> MLXFast.MLXFastKernel {
        let downNames = (0 ..< gates).map { "d\($0)" }
        let outNames = (0 ..< gates).map { "o\($0)" }
        return MLXFast.metalKernel(
            name: "inkling2_prefill_gate_down_nax\(gates)",
            inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw", "rms"] + downNames,
            outputNames: outNames,
            source: #"""
using Extents = metal::dextents<int32_t, 2>;
using Strides = metal::array<int32_t, 2>;
using Tensor = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
using PartialTensor = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
constexpr int BM = 32, BN = 32, BK = 64, KS = 4, K = 2 * H;
constexpr int norms = HIDDEN_INPUTS + GATES;
const int m0 = int(threadgroup_position_in_grid.x) * BM;
const int n0 = int(threadgroup_position_in_grid.y) * BN;
const int gate = int(threadgroup_position_in_grid.z);
const int rows = rms_shape[0];
const int kGroup = int(simdgroup_index_in_threadgroup);
const int hiddenInput = HIDDEN_INPUTS == 1 ? 0 : gate;
const int query = FIRST_QUERY + gate;
const device bfloat* downs[GATES] = {\#(downNames.joined(separator: ", "))};
device bfloat* outs[GATES] = {\#(outNames.joined(separator: ", "))};
Tensor weights((device bfloat*)downs[gate] + size_t(n0) * K,
    Extents(K, BN), Strides{1, K});

// Match the thin NAX GEMM's cooperative tile and split-K order.
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    BM, BN, BK, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
using Tile = decltype(weights.template slice<BK, BN>(0, 0));
auto acc = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

auto load_a = [&](int row, int col) -> bfloat {
    if (row >= rows) return bfloat(0.0f);
    if (col < H) {
        const size_t index = (size_t(row) * HIDDEN_INPUTS + hiddenInput) * H + col;
        return bfloat(h[index] * rms[row * norms + hiddenInput]);
    }
    const size_t index = size_t(row) * H + col - H;
    const float v0 = float(s0[index]) * inv0[row], v1 = float(s1[index]) * inv1[row];
    const float m = prefill_gate_message(v0, v1, mw[(row * 4 + query) * 2], mw[(row * 4 + query) * 2 + 1]);
    return bfloat(m * rms[row * norms + HIDDEN_INPUTS + gate]);
};

for (int it = 0; it < (K / BK + KS - 1) / KS; ++it) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + kGroup) * BK;
    if (k >= K) continue;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < a.get_capacity(); ++i) {
        const auto idx = a.get_multidimensional_index(i);
        a[i] = load_a(m0 + idx[1], k + idx[0]);
    }
    auto b = weights.template slice<BK, BN>(k, 0);
    op.run(a, b, acc);
}

threadgroup float partials[(KS - 1) * BM * BN];
if (kGroup > 0) {
    PartialTensor p(partials + (kGroup - 1) * BM * BN, Extents(BN, BM), Strides{1, BN});
    acc.store(p);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (kGroup != 0) return;
for (int g = 0; g < KS - 1; ++g) {
    PartialTensor p(partials + g * BM * BN, Extents(BN, BM), Strides{1, BN});
    auto part = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    part.load(p);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += part[i];
}

auto out = op.template get_destination_cooperative_tensor<Tile, Tile, bfloat>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < acc.get_capacity(); ++i) out[i] = bfloat(acc[i]);
Tensor dst(outs[gate] + size_t(m0) * RANK + n0,
    Extents(BN, rows - m0), Strides{1, RANK});
if (m0 + BM <= rows) {
    out.store(dst.template slice<BN, BM>(0, 0));
} else {
    out.store(dst);
}
"""#,
            header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                + prefillDownMessageHeader,
            ensureRowContiguous: true
        )
    }

    static func canPrefillDownMLP(rows: Int, hidden: Int, weight: MLXArray, dtype: DType) -> Bool {
        enabled && prefillDownNAXEnabled && dtype == .bfloat16
            && !Inkling2RowExact.active && !Inkling2RowExact.invariantPrefill
            && Inkling2PagedAttention.neuralAcceleratorsAvailable
            && (64 ..< 2048).contains(rows) && rows % 32 == 0 && hidden > 0 && hidden % 64 == 0
            && weight.dtype == .bfloat16 && weight.ndim == 2 && weight.dim(1) == 2 * hidden
            && weight.dim(0) > 0 && weight.dim(0) <= 64 && weight.dim(0) % 32 == 0
    }

    private static func prefillDown(
        h: MLXArray, layout: PrefillDownLayout, messages f: Inkling2FactoredMessages,
        weights: [MLXArray], dtype: DType, precomputedRms: MLXArray? = nil
    ) -> [MLXArray]? {
        guard enabled, prefillDownNAXEnabled, dtype == .bfloat16, h.dtype == .float32,
            !Inkling2RowExact.active, !Inkling2RowExact.invariantPrefill,
            Inkling2PagedAttention.neuralAcceleratorsAvailable
        else { return nil }
        let rows = f.s0.dim(0), hidden = f.s0.dim(1), rank = weights[0].dim(0)
        guard (64 ..< 2048).contains(rows), rows % 32 == 0, hidden > 0, hidden % 64 == 0,
            rank > 0, rank <= 64, rank % 32 == 0,
            weights.allSatisfy({ $0.dtype == .bfloat16 && $0.shape == [rank, 2 * hidden] }),
            h.shape == (layout.hiddenInputs == 1 ? [1, rows, hidden] : [1, rows, 3, hidden])
        else { return nil }
        let inputs = [h.squeezed(axis: 0), f.s0, f.s1, f.inv0, f.inv1, f.weights]
        let template: [(String, any KernelTemplateArg)] = [
            ("H", hidden), ("GATES", layout.gates), ("HIDDEN_INPUTS", layout.hiddenInputs),
            ("FIRST_QUERY", layout.firstQuery),
        ]
        let rmsArr: [MLXArray]
        if let precomputedRms, precomputedRms.shape == [rows, layout.hiddenInputs + layout.gates],
            precomputedRms.dtype == .float32
        {
            rmsArr = [precomputedRms]
        } else {
            let rmsLaunch = launches.launch(
                LaunchKey(kind: 23 + layout.rawValue, rows: rows, hidden: hidden, dtype: dtype)
            ) {
                prefillDownRMSKernel.prepare(
                    template: template, grid: (256, rows, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows, layout.hiddenInputs + layout.gates]], outputDTypes: [.float32])
            }
            rmsArr = rmsLaunch(inputs)
        }
        let downLaunch = launches.launch(
            LaunchKey(kind: 26 + layout.rawValue, rows: rows, hidden: hidden, dtype: dtype, rank: rank)
        ) {
            let kernel = layout == .mlp ? prefillDownKernel1 : prefillDownKernel3
            return kernel.prepare(
                template: template + [("RANK", rank)],
                grid: (((rows + 31) / 32) * 128, rank / 32, layout.gates), threadGroup: (128, 1, 1),
                outputShapes: Array(repeating: [1, rows, rank], count: layout.gates),
                outputDTypes: Array(repeating: .bfloat16, count: layout.gates))
        }
        return downLaunch(inputs + rmsArr + weights)
    }

    static func down3Factored(
        h: MLXArray, sharedH: Bool, messages: Inkling2FactoredMessages,
        weights: (MLXArray, MLXArray, MLXArray), dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        if let g = prefillDown(
            h: h, layout: sharedH ? .sharedQKV : .distinctQKV, messages: messages,
            weights: [weights.0, weights.1, weights.2], dtype: dtype)
        {
            return (g[0], g[1], g[2])
        }
        guard let inputs = normalized3Factored(
            h: h, sharedH: sharedH, messages: messages, dtype: weights.0.dtype)
        else { return nil }
        return (
            Inkling2RowExact.matmul(inputs.0, transposedWeight: weights.0),
            Inkling2RowExact.matmul(inputs.1, transposedWeight: weights.1),
            Inkling2RowExact.matmul(inputs.2, transposedWeight: weights.2)
        )
    }

    static func downMLPFactored(
        h: MLXArray, messages: Inkling2FactoredMessages, weight: MLXArray, dtype: DType,
        precomputedRms: MLXArray? = nil
    ) -> MLXArray? {
        if let g = prefillDown(
            h: h, layout: .mlp, messages: messages, weights: [weight], dtype: dtype,
            precomputedRms: precomputedRms)
        {
            return g[0]
        }
        guard let input = normalizedFactored(h: h, messages: messages, qIndex: 3, dtype: weight.dtype)
        else { return nil }
        return Inkling2RowExact.matmul(input, transposedWeight: weight)
    }

    static func normalizedFactored(
        h: MLXArray, messages f: Inkling2FactoredMessages, qIndex: Int, dtype: DType
    ) -> MLXArray? {
        guard enabled, dtype == .bfloat16, h.dtype == .float32, h.ndim == 3, h.dim(0) == 1,
            h.dim(2) == 2304, h.dim(1) == f.s0.dim(0)
        else { return nil }
        let l = h.dim(1), hidden = 2304
        let launch = launches.launch(LaunchKey(kind: 10 + qIndex, rows: l, hidden: hidden, dtype: dtype)) {
            kernelFactored1.prepare(
                template: [("H", hidden), ("QIDX", qIndex)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden]], outputDTypes: [.bfloat16])
        }
        return launch([h.squeezed(axis: 0), f.s0, f.s1, f.inv0, f.inv1, f.weights])[0].reshaped(1, l, 2 * hidden)
    }

    static func normalized3Factored(
        h: MLXArray, sharedH: Bool, messages f: Inkling2FactoredMessages, dtype: DType
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard enabled, dtype == .bfloat16, h.dtype == .float32 else { return nil }
        let l = f.s0.dim(0), hidden = f.s0.dim(1)
        guard hidden == 2304, l > 0 else { return nil }
        let hView: MLXArray
        if sharedH {
            guard h.ndim == 3, h.dim(0) == 1, h.dim(1) == l, h.dim(2) == hidden else { return nil }
            hView = h.squeezed(axis: 0)
        } else {
            guard h.ndim == 4, h.dim(0) == 1, h.dim(1) == l, h.dim(2) == 3, h.dim(3) == hidden else { return nil }
            hView = h.squeezed(axis: 0)
        }
        let launch = launches.launch(LaunchKey(kind: sharedH ? 21 : 22, rows: l, hidden: hidden, dtype: dtype)) {
            kernelFactored3.prepare(
                template: [("H", hidden), ("SHARED_H", sharedH)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden], [l, 2 * hidden], [l, 2 * hidden]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        let o = launch([hView, f.s0, f.s1, f.inv0, f.inv1, f.weights])
        return (o[0].reshaped(1, l, 2 * hidden), o[1].reshaped(1, l, 2 * hidden), o[2].reshaped(1, l, 2 * hidden))
    }
}
