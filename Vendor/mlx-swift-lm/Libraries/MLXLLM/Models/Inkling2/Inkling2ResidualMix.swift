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

    /// `DARKBLOOM_INKLING2_PAR_RMS_FOLD=0` disables parallel-lane RMS fold + `rsqrt` (`simd_shuffle`
    /// broadcast) in `singlePassAndSoftmax`, `gate1Metal`, and `gate3SharedMetal` (0-ULP, default ON).
    static let parRmsFoldEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PAR_RMS_FOLD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_RM_COMPACT_BF16=0` keeps FP32 state arrays and dual-read `rmsNormTail`
    /// in `Inkling2ResidualMix` (0-ULP, default ON: BF16 state storage drops `S=4,5` below 64 GPRs).
    static let compactBF16Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_RM_COMPACT_BF16"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PAC_STREAM=0` or `DARKBLOOM_INKLING2_PAC_STREAM_BT=1` disables the `BT=4`
    /// streaming conv window in `postAttnConvMixNorm1` / `postAttnConvMixGate1Factored` (0-ULP, default `4`).
    static let pacStreamBT: Int = {
        let env = ProcessInfo.processInfo.environment
        if let raw = env["DARKBLOOM_INKLING2_PAC_STREAM"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            ["0", "false", "off", "no"].contains(raw)
        {
            return 1
        }
        if let raw = env["DARKBLOOM_INKLING2_PAC_STREAM_BT"],
            let v = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            [1, 2, 4, 8].contains(v)
        {
            return v
        }
        return 4
    }()

    /// `DARKBLOOM_INKLING2_LOOP_MSG_BM2=0` keeps `BM=1` in `prepareLoopMsgsKernel` (0-ULP, default ON).
    static let loopMsgBM2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_LOOP_MSG_BM2"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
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
        func normKernel(states: Int, outputs: Int, compactBF16: Bool) -> MLXFast.MLXFastKernel {
            kernel(1000 + states * 16 + outputs * 2 + (compactBF16 ? 1 : 0)) {
                Inkling2ResidualMix.makeNormCast(states: states, outputs: outputs, compactBF16: compactBF16)
            }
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
constexpr bool EXACT_H=(H==PER*T);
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
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float val=(EXACT_H||h<H)?float(SB[base+h]):0.0f; v[j]=val; ss=fma(val,val,ss); } \\
ss=simd_sum(ss); if (lane==0) stat[(SI)*SIMDS+simd]=ss; threadgroup_barrier(mem_flags::mem_threadgroup); \\
float tot=0.0f; for (int g=0; g<SIMDS; ++g) tot+=stat[(SI)*SIMDS+g]; \\
const float is=rsqrt(tot/float(H)+EPS); inv[SI]=is; for (int j=0; j<PER; ++j) v[j]*=is; \\
for (int q=0; q<NQ; ++q) { float acc=0.0f; for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; acc=fma(v[j],(EXACT_H||h<H)?queries[q*H+h]:0.0f,acc); } acc=simd_sum(acc); if (lane==0) partial[(q*S+SI)*SIMDS+simd]=acc; } \\
}
\(loadScore)
#undef RM_LOAD_SCORE
\(softmaxTail)
"""
    }

    private static func singlePassValExpr(_ i: Int, compactCount: Int) -> String {
        i < compactCount ? "(float(v\(i)[j])*is\(i))" : "v\(i)[j]"
    }

    private static func singlePassAndSoftmax(
        states: Int, lastStateExpr: String? = nil, compactCount: Int = 0, includeProlog: Bool = true
    ) -> String {
        let r = 0 ..< states
        let declBF = compactCount > 0
            ? "bfloat \((0 ..< compactCount).map { "v\($0)[PER]" }.joined(separator: ",")); " : ""
        let declFP = compactCount < states
            ? "float \((compactCount ..< states).map { "v\($0)[PER]" }.joined(separator: ",")); " : ""
        let loadLines = r.map { i in
            if i < compactCount {
                return "const bfloat b\(i)=(EXACT_H||h<H)?s\(i)[base+h]:bfloat(0.0f); v\(i)[j]=b\(i); const float x\(i)=float(b\(i)); ss\(i)=fma(x\(i),x\(i),ss\(i));"
            }
            let expr = (i == states - 1 && lastStateExpr != nil) ? lastStateExpr! : "float(s\(i)[base+h])"
            return "const float x\(i)=(EXACT_H||h<H)?\(expr):0.0f; v\(i)[j]=x\(i); ss\(i)=fma(x\(i),x\(i),ss\(i));"
        }.joined(separator: "\n")
        let rmsFold: String
        if parRmsFoldEnabled {
            rmsFold = """
if (lane==0) { \(r.map { "stat[simd*S+\($0)]=ss\($0);" }.joined(separator: "")) }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _iv=0.0f;
if (lane<uint(S)) {
float _tot=0.0f; for (int g=0; g<SIMDS; ++g) _tot+=stat[g*S+int(lane)];
_iv=rsqrt(_tot/float(H)+EPS);
}
const float \(r.map { "is\($0)=simd_shuffle(_iv,ushort(\($0)))" }.joined(separator: ","));
"""
        } else {
            rmsFold = """
if (lane==0) { \(r.map { "stat[\($0)*SIMDS+simd]=ss\($0);" }.joined(separator: "")) }
threadgroup_barrier(mem_flags::mem_threadgroup);
float \(r.map { "t\($0)=0.0f" }.joined(separator: ","));
for (int g=0; g<SIMDS; ++g) { \(r.map { "t\($0)+=stat[\($0)*SIMDS+g];" }.joined(separator: "")) }
const float \(r.map { "is\($0)=rsqrt(t\($0)/float(H)+EPS)" }.joined(separator: ","));
"""
        }
        let scaleFP = compactCount < states
            ? "for (int j=0; j<PER; ++j) { \((compactCount ..< states).map { "v\($0)[j]*=is\($0);" }.joined(separator: "")) }\n"
            : ""
        let prolog = includeProlog ? "\(passProlog(states))\n" : ""
        return """
\(prolog)\(declBF)\(declFP)float \(r.map { "ss\($0)=0.0f" }.joined(separator: ","));
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; \(loadLines) }
\(r.map { "ss\($0)=simd_sum(ss\($0));" }.joined(separator: ""))
\(rmsFold)
\(scaleFP)for (int q=0; q<NQ; ++q) {
float \(r.map { "a\($0)=0.0f" }.joined(separator: ","));
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float qv=(EXACT_H||h<H)?queries[q*H+h]:0.0f; \(r.map { "a\($0)=fma(\(singlePassValExpr($0, compactCount: compactCount)),qv,a\($0));" }.joined(separator: "")) }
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

    private static let rmsNormTailLegacy = #"""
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

    private static let rmsNormTailFast = #"""
{
#pragma clang fp contract(off)
constexpr int ITERS_N=(NG+SIMDS-1)/SIMDS;
float4 tv[ITERS_N];
for (int it=0; it<ITERS_N; ++it) {
const int g=int(simd)+it*SIMDS;
if (g<NG) {
const int c0=g*128+int(lane)*4;
const float4 v=*(const threadgroup float4*)(tmp+c0);
tv[it]=v;
float total=0.0f; total=(v.x*v.x)+total; total=(v.y*v.y)+total; total=(v.z*v.z)+total; total=(v.w*v.w)+total;
total=simd_sum(total); if (lane==0) sh[g]=total;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd==0) { const float red=simd_sum(int(lane)<NG?sh[lane]:0.0f); if (lane==0) sh[0]=metal::precise::rsqrt(red*as_type<float>(INV_C)+as_type<float>(NORM_EPS)); }
threadgroup_barrier(mem_flags::mem_threadgroup);
const float ninv=sh[0];
const bool vecW=(reinterpret_cast<ulong>(nw)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(op)&(sizeof(vec<Y,4>)-1ul))==0ul;
for (int it=0; it<ITERS_N; ++it) {
const int g=int(simd)+it*SIMDS;
if (g<NG) {
const int c0=g*128+int(lane)*4; const float4 v=tv[it]; float4 wv;
if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(nw+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
else { wv=float4(float(nw[c0]),float(nw[c0+1]),float(nw[c0+2]),float(nw[c0+3])); }
const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(v.x*ninv)),static_cast<Y>(wv.y*(v.y*ninv)),static_cast<Y>(wv.z*(v.z*ninv)),static_cast<Y>(wv.w*(v.w*ninv)));
if (vecY) { *(device vec<Y,4>*)(op+c0)=ov; }
else { op[c0]=ov[0]; op[c0+1]=ov[1]; op[c0+2]=ov[2]; op[c0+3]=ov[3]; }
}
}
}
"""#

    private static var rmsNormTail: String { compactBF16Enabled ? rmsNormTailFast : rmsNormTailLegacy }

    /// Fused zero-spill residual mix + exact 128-element-tree weighted RMSNorm + cast
    /// for `outputs` in `{1, 3}` (single-pass for `S <= 5`, 0-ULP bit-identical to `mix` + `rmsNormCast`).
    private static func makeNormCast(states: Int, outputs: Int, compactBF16: Bool) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        let singlePass = states >= 2 && states <= 5
        let compactCount = (singlePass && compactBF16) ? states : 0
        let pass1 = singlePass
            ? singlePassAndSoftmax(states: states, compactCount: compactCount)
            : pass1AndSoftmax(states: states)
        let mixLine: String
        if singlePass {
            let wLoads = (0 ..< states).map { "wq\($0)=weights[q*S+\($0)]" }.joined(separator: ", ")
            let fmas = (0 ..< states).map { "acc=fma(wq\($0),\(singlePassValExpr($0, compactCount: compactCount)),acc);" }.joined(separator: " ")
            mixLine = """
                const float \(wLoads);
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (EXACT_H||h<H) { float acc=0.0f; \(fmas) tmp[h]=acc; } }
                """
        } else {
            let mixAccum = sNames.enumerated().map { "acc=fma(wq[\($0)],float(\($1)[base+h])*inv[\($0)],acc);" }.joined(separator: "\n")
            mixLine = """
                float wq[S]; for (int s=0; s<S; ++s) wq[s]=weights[q*S+s];
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (EXACT_H||h<H) { float acc=0.0f; \(mixAccum) tmp[h]=acc; } }
                """
        }
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_norm_s\(states)_q\(outputs)\(compactBF16 ? "_bf" : "")",
            inputNames: sNames + ["queries"] + wNames,
            outputNames: oNames,
            source: """
constexpr int NQ=\(outputs), NG=H/128;
\(pass1)
alignas(16) threadgroup float tmp[H]; threadgroup float sh[32];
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

    /// 2-row-per-TG factored loop messages (`2x` fewer `queries` L2 reads, 2x parallel softmax, 0-ULP exact).
    private static let prepareLoopMsgsBM2Kernel = MLXFast.metalKernel(
        name: "inkling2_prepare_loop_msgs_bm2",
        inputNames: ["s0", "s1", "queries"], outputNames: ["inv0", "inv1", "out_w"],
        source: #"""
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
constexpr bool EXACT_H=(H==PER*T);
constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
threadgroup float stat[4*SIMDS], partial0[NQ*2*SIMDS], partial1[NQ*2*SIMDS];
const int M=s0_shape[0], row0=int(threadgroup_position_in_grid.y)*2;
if (row0>=M) return;
const int row1=row0+1; const bool has1=(row1<M);
const uint tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t base0=size_t(row0)*H, base1=size_t(row1)*H;
float v00[PER], v01[PER], v10[PER], v11[PER];
float ss00=0.0f, ss01=0.0f, ss10=0.0f, ss11=0.0f;
for (int j=0; j<PER; ++j) {
    const int h=int(tid)+j*T;
    const float a0=(EXACT_H||h<H)?float(s0[base0+h]):0.0f, b0=(EXACT_H||h<H)?float(s1[base0+h]):0.0f;
    v00[j]=a0; ss00=fma(a0,a0,ss00); v01[j]=b0; ss01=fma(b0,b0,ss01);
    if (has1) {
        const float a1=(EXACT_H||h<H)?float(s0[base1+h]):0.0f, b1=(EXACT_H||h<H)?float(s1[base1+h]):0.0f;
        v10[j]=a1; ss10=fma(a1,a1,ss10); v11[j]=b1; ss11=fma(b1,b1,ss11);
    }
}
ss00=simd_sum(ss00); ss01=simd_sum(ss01);
if (has1) { ss10=simd_sum(ss10); ss11=simd_sum(ss11); }
if (lane==0) { stat[simd*4+0]=ss00; stat[simd*4+1]=ss01; stat[simd*4+2]=ss10; stat[simd*4+3]=ss11; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _iv=0.0f;
if (lane<4u) {
    float _tot=0.0f; for (int g=0; g<SIMDS; ++g) _tot+=stat[g*4+int(lane)];
    _iv=rsqrt(_tot/float(H)+EPS);
}
const float is00=simd_shuffle(_iv,ushort(0)), is01=simd_shuffle(_iv,ushort(1));
const float is10=simd_shuffle(_iv,ushort(2)), is11=simd_shuffle(_iv,ushort(3));
if (tid==0) {
    inv0[row0]=is00; inv1[row0]=is01;
    if (has1) { inv0[row1]=is10; inv1[row1]=is11; }
}
for (int j=0; j<PER; ++j) {
    v00[j]*=is00; v01[j]*=is01;
    if (has1) { v10[j]*=is10; v11[j]*=is11; }
}
_Pragma("clang loop unroll(disable)")
for (int q=0; q<NQ; ++q) {
    float a00=0.0f, a01=0.0f, a10=0.0f, a11=0.0f;
    const size_t qb=size_t(q)*H;
    for (int j=0; j<PER; ++j) {
        const int h=int(tid)+j*T; const float qv=(EXACT_H||h<H)?queries[qb+h]:0.0f;
        a00=fma(v00[j],qv,a00); a01=fma(v01[j],qv,a01);
        if (has1) { a10=fma(v10[j],qv,a10); a11=fma(v11[j],qv,a11); }
    }
    a00=simd_sum(a00); a01=simd_sum(a01);
    if (lane==0) { partial0[(q*2+0)*SIMDS+simd]=a00; partial0[(q*2+1)*SIMDS+simd]=a01; }
    if (has1) {
        a10=simd_sum(a10); a11=simd_sum(a11);
        if (lane==0) { partial1[(q*2+0)*SIMDS+simd]=a10; partial1[(q*2+1)*SIMDS+simd]=a11; }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (int(tid)<NQ) {
    float sc0=0.0f, sc1=0.0f;
    for (int g=0; g<SIMDS; ++g) { sc0+=partial0[(tid*2+0)*SIMDS+g]; sc1+=partial0[(tid*2+1)*SIMDS+g]; }
    sc0*=SCALE; sc1*=SCALE; const float top=max(sc0,sc1);
    sc0=exp(sc0-top); sc1=exp(sc1-top); const float sm=sc0+sc1;
    const int lay=int(tid)>>2, qq=int(tid)&3;
    const size_t o=((size_t(lay)*M+row0)*4+qq)*2;
    out_w[o+0]=sc0/sm; out_w[o+1]=sc1/sm;
} else if (has1 && int(tid)<2*NQ) {
    const int q=int(tid)-NQ;
    float sc0=0.0f, sc1=0.0f;
    for (int g=0; g<SIMDS; ++g) { sc0+=partial1[(q*2+0)*SIMDS+g]; sc1+=partial1[(q*2+1)*SIMDS+g]; }
    sc0*=SCALE; sc1*=SCALE; const float top=max(sc0,sc1);
    sc0=exp(sc0-top); sc1=exp(sc1-top); const float sm=sc0+sc1;
    const int lay=q>>2, qq=q&3;
    const size_t o=((size_t(lay)*M+row1)*4+qq)*2;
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
        let useBM2 = loopMsgBM2Enabled && nq * 2 <= threads
        let key = LaunchKey(kind: useBM2 ? 21 : 20, states: 2, rows: rows, hidden: hidden, count: nq, outType: .float32, weightType: .bfloat16, epsBits: 0)
        let launch = kernels.launch(key) {
            if useBM2 {
                return prepareLoopMsgsBM2Kernel.prepare(
                    template: [("H", hidden), ("NQ", nq)],
                    grid: (threads, (rows + 1) / 2, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[rows], [rows], [loopLayers, rows, 4, 2]],
                    outputDTypes: [.float32, .float32, .float32])
            }
            return prepareLoopMsgsKernel.prepare(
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
        let allBF16 = compactBF16Enabled && states.allSatisfy { $0.dtype == .bfloat16 }
        let key = LaunchKey(kind: nq + (allBF16 ? 10 : 0), states: states.count, rows: rows, hidden: hidden, count: nq, outType: dtype, weightType: w0.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            kernels.normKernel(states: states.count, outputs: nq, compactBF16: allBF16).prepare(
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
template <typename T, typename TW, bool ADD_HID>
static inline float rm_pac_step(
    thread T& w0, thread T& w1, thread T& w2,
    const device T* att, const device TW* taps, bool vecTaps,
    const device T* hid, device float* resOut, size_t off, int h, float div) {
#pragma clang fp contract(off)
const T xv=att[off];
float4 tv;
if (vecTaps) {
const vec<TW,4> t4=*(const device vec<TW,4>*)(taps+size_t(h)*4);
tv=float4(float(t4[0]),float(t4[1]),float(t4[2]),float(t4[3]));
} else {
const device TW* tp=taps+size_t(h)*4;
tv=float4(float(tp[0]),float(tp[1]),float(tp[2]),float(tp[3]));
}
const float cur=float(xv);
float acc=float(w0)*tv.x; acc=acc+(float(w1)*tv.y); acc=acc+(float(w2)*tv.z); acc=acc+(cur*tv.w);
float val=float(static_cast<T>((acc+cur)/div));
if constexpr (ADD_HID) val=float(hid[off])+val;
resOut[off]=val;
w0=w1; w1=w2; w2=xv;
return val;
}
"""#
    private static let convStepExpr = "rm_pac_step<AT,TW,ADD_HID>(win0[j],win1[j],win2[j],att,taps,vecTaps,hid,resOut,base+h,h,div)"

    private static func fmaSnippet(_ states: Int, _ qPref: String = "", compactCount: Int = 0) -> (String, String) {
        ((0 ..< states).map { "wq\($0)=weights[\(qPref)\($0)]" }.joined(separator: ","),
         (0 ..< states).map { "acc=fma(wq\($0),\(singlePassValExpr($0, compactCount: compactCount)),acc);" }.joined(separator: ""))
    }

    private static func pacStreamProlog(_ states: Int) -> String {
        """
constexpr int S=\(states), T=\(threads), PER=(H+T-1)/T, SIMDS=T/32;
constexpr bool EXACT_H=(H==PER*T);
constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
const int L=att_shape[0], t0=int(threadgroup_position_in_grid.y)*BT;
if (t0>=L) return;
const int tEnd=min(L,t0+BT);
const uint tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const bool vecTaps=(reinterpret_cast<ulong>(taps)&(sizeof(vec<TW,4>)-1ul))==0ul;
const float div=as_type<float>(DIV);
AT win0[PER], win1[PER], win2[PER];
for (int j=0; j<PER; ++j) {
const int h=int(tid)+j*T;
if (EXACT_H||h<H) {
win0[j]=t0>=3?att[size_t(t0-3)*H+h]:(HAS_PREV?prev[size_t(t0)*H+h]:AT(0));
win1[j]=t0>=2?att[size_t(t0-2)*H+h]:(HAS_PREV?prev[size_t(t0+1)*H+h]:AT(0));
win2[j]=t0>=1?att[size_t(t0-1)*H+h]:(HAS_PREV?prev[size_t(t0+2)*H+h]:AT(0));
}
}
"""
    }

    private static let pacConvNextEpilog = """
if (tEnd==L) {
for (int j=0; j<PER; ++j) {
const int h=int(tid)+j*T;
if (EXACT_H||h<H) { convNext[h]=win0[j]; convNext[size_t(H)+h]=win1[j]; convNext[size_t(2)*H+h]=win2[j]; }
}
}
"""

    fileprivate static func gate1Metal(
        hDecl: String, qIdx: String, ms0: String, ms1: String, mPreloaded: Bool,
        giDst: String, sb: String, stat: String
    ) -> String {
        let mLoad = mPreloaded
            ? "mv=fma(mw0,\(ms0)[j],mv); mv=fma(mw1,\(ms1)[j],mv);"
            : "if (i<H) { const float a=float(\(ms0)[base+i])*i0, b=float(\(ms1)[base+i])*i1; mv=fma(mw0,a,mv); mv=fma(mw1,b,mv); }"
        let fold = parRmsFoldEnabled
            ? """
if (lane==0) { \(stat)[\(sb)+simd*2]=sh; \(stat)[\(sb)+simd*2+1]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _giv=0.0f;
if (lane<2u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=\(stat)[\(sb)+g*2+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
const float ih=simd_shuffle(_giv,ushort(0)), im=simd_shuffle(_giv,ushort(1));
"""
            : """
if (lane==0) { \(stat)[\(sb)+simd]=sh; \(stat)[\(sb)+SIMDS+simd]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=\(stat)[\(sb)+g]; tm+=\(stat)[\(sb)+SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
"""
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
\(fold)
device bfloat* op=\(giDst)+ob;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=bfloat(xh[j]*ih); op[H+i]=bfloat(xm[j]*im); } }
"""
    }

    fileprivate static func gate3SharedMetal(
        hDecl: String, ms0: String, ms1: String, stat: String
    ) -> String {
        let fold = parRmsFoldEnabled
            ? """
if (lane==0) { \(stat)[simd*4]=sh; \(stat)[simd*4+1]=sm0; \(stat)[simd*4+2]=sm1; \(stat)[simd*4+3]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _giv=0.0f;
if (lane<4u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=\(stat)[g*4+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
const float ih=simd_shuffle(_giv,ushort(0)), im0=simd_shuffle(_giv,ushort(1)), im1=simd_shuffle(_giv,ushort(2)), im2=simd_shuffle(_giv,ushort(3));
"""
            : """
if (lane==0) { \(stat)[simd]=sh; \(stat)[SIMDS+simd]=sm0; \(stat)[2*SIMDS+simd]=sm1; \(stat)[3*SIMDS+simd]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
for (int g=0; g<SIMDS; ++g) { th+=\(stat)[g]; tm0+=\(stat)[SIMDS+g]; tm1+=\(stat)[2*SIMDS+g]; tm2+=\(stat)[3*SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
"""
        return """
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
\(fold)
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

    private static func makePostAttnMlpNorm(states: Int, compactBF16: Bool) -> MLXFast.MLXFastKernel {
        let compactCount = compactBF16 ? (states - 1) : 0
        let (wLoads, fmas) = fmaSnippet(states, compactCount: compactCount)
        return MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlpnorm_s\(states)\(compactBF16 ? "_bf" : "")",
            inputNames: (0 ..< (states - 1)).map { "s\($0)" } + ["att", "prev", "taps", "hid", "queries", "nw"],
            outputNames: ["resOut", "convNext", "mlpOut"],
            source: """
constexpr int NQ=1, NG=H/128;
\(pacStreamProlog(states))
threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S];
alignas(16) threadgroup float tmp[H]; threadgroup float sh[32];
for (int row=t0; row<tEnd; ++row) {
const size_t base=size_t(row)*H;
{
\(singlePassAndSoftmax(states: states, lastStateExpr: convStepExpr, compactCount: compactCount, includeProlog: false))
const float \(wLoads);
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (EXACT_H||h<H) { float acc=0.0f; \(fmas) tmp[h]=acc; } }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
device Y* op=mlpOut+base;
\(rmsNormTail)
if (row+1<tEnd) threadgroup_barrier(mem_flags::mem_threadgroup);
}
\(pacConvNextEpilog)
""",
            header: postAttnConvHeader, ensureRowContiguous: true)
    }

    private static func makePostAttnMlpGate(states: Int, compactBF16: Bool) -> MLXFast.MLXFastKernel {
        let compactCount = compactBF16 ? (states - 1) : 0
        let inBase = (0 ..< (states - 1)).map { "s\($0)" } + ["att", "prev", "taps", "hid"]
        let (wLoads, fmas) = fmaSnippet(states, compactCount: compactCount)
        let fold = parRmsFoldEnabled
            ? """
if (lane==0) { gstat[simd*2]=sh; gstat[simd*2+1]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _giv=0.0f;
if (lane<2u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=gstat[g*2+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
const float ih=simd_shuffle(_giv,ushort(0)), im=simd_shuffle(_giv,ushort(1));
"""
            : """
if (lane==0) { gstat[simd]=sh; gstat[SIMDS+simd]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=gstat[g]; tm+=gstat[SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
"""
        return MLXFast.metalKernel(
            name: "inkling2_pf_pac_mlpgate_s\(states)\(compactBF16 ? "_bf" : "")",
            inputNames: inBase + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["resOut", "convNext", "mlpInOut", "giOut"],
            source: """
constexpr int NQ=1;
\(pacStreamProlog(states))
threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S], gstat[2*SIMDS];
for (int row=t0; row<tEnd; ++row) {
const size_t base=size_t(row)*H, ob=size_t(row)*2*H;
float xh[PER]; float sh=0.0f;
{
\(singlePassAndSoftmax(states: states, lastStateExpr: convStepExpr, compactCount: compactCount, includeProlog: false))
const float \(wLoads);
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
float hv=0.0f; if (EXACT_H||i<H) { float acc=0.0f; \(fmas) hv=acc; mlpInOut[base+i]=hv; }
xh[j]=hv; sh=fma(hv,hv,sh);
}
}
const float i0=inv0[row], i1=inv1[row];
const float mw0=mw[(row*4+3)*2], mw1=mw[(row*4+3)*2+1];
float xm[PER]; float sm=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
float mv=0.0f;
if (EXACT_H||i<H) { const float a=float(ms0[base+i])*i0, b=float(ms1[base+i])*i1; mv=fma(mw0,a,mv); mv=fma(mw1,b,mv); }
xm[j]=mv; sm=fma(mv,mv,sm);
}
sh=simd_sum(sh); sm=simd_sum(sm);
\(fold)
device bfloat* op=giOut+ob;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (EXACT_H||i<H) { op[i]=bfloat(xh[j]*ih); op[H+i]=bfloat(xm[j]*im); } }
if (row+1<tEnd) threadgroup_barrier(mem_flags::mem_threadgroup);
}
\(pacConvNextEpilog)
""",
            header: postAttnConvHeader, ensureRowContiguous: true)
    }

    private static func pacSetup(
        _ conv: Inkling2ShortConvolution, _ attended: MLXArray, _ hidden: MLXArray,
        _ mlpBlocks: [MLXArray], _ queries: MLXArray, _ slot: Int, _ state: Inkling2StepState
    ) -> (l: Int, h: Int, states: Int, prev: MLXArray, hasPrev: Bool, allBlocksBF16: Bool, baseInputs: [MLXArray])? {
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
        let allBlocksBF16 = compactBF16Enabled && mlpBlocks.allSatisfy { $0.dtype == .bfloat16 }
        let baseInputs = mlpBlocks.map { $0.reshaped(l, h) } + [
            attended.reshaped(l, h), prev.reshaped(-1), conv.weight.reshaped(h, 4),
            hidden.reshaped(l, h), queries.reshaped(1, h),
        ]
        return (l, h, states, prev, stored != nil, allBlocksBF16, baseInputs)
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
        let bt = pacStreamBT
        let chunks = (s.l + bt - 1) / bt
        let key = LaunchKey(
            kind: 40 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0) + twCode + (s.allBlocksBF16 ? 16 : 0) + bt * 64,
            states: s.states, rows: s.l, hidden: s.h, count: 1, outType: dtype, weightType: norm.weight.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            kernels.kernel(2100 + s.states + (s.allBlocksBF16 ? 10 : 0)) {
                makePostAttnMlpNorm(states: s.states, compactBF16: s.allBlocksBF16)
            }.prepare(
                template: [
                    ("H", s.h), ("AT", attended.dtype), ("TW", conv.weight.dtype), ("W", norm.weight.dtype), ("Y", dtype),
                    ("HAS_PREV", s.hasPrev), ("ADD_HID", addHid), ("BT", bt), ("DIV", divB), ("INV_C", invB), ("NORM_EPS", epsB),
                ],
                grid: (threads, chunks, 1), threadGroup: (threads, 1, 1),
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
        let bt = pacStreamBT
        let chunks = (s.l + bt - 1) / bt
        let key = LaunchKey(
            kind: 80 + (s.hasPrev ? 2 : 0) + (addHid ? 1 : 0) + (s.allBlocksBF16 ? 8 : 0) + bt * 16,
            states: s.states, rows: s.l, hidden: s.h, count: 1, outType: .bfloat16, weightType: conv.weight.dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2200 + s.states + (s.allBlocksBF16 ? 10 : 0)) {
                makePostAttnMlpGate(states: s.states, compactBF16: s.allBlocksBF16)
            }.prepare(
                template: [("H", s.h), ("AT", DType.bfloat16), ("TW", conv.weight.dtype), ("HAS_PREV", s.hasPrev), ("ADD_HID", addHid), ("BT", bt), ("DIV", divB)],
                grid: (threads, chunks, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s.l, s.h], [3, s.h], [s.l, s.h], [s.l, 2 * s.h]],
                outputDTypes: [.float32, .bfloat16, .float32, .bfloat16])
        }
        let out = launch(s.baseInputs + [f.s0, f.s1, f.inv0, f.inv1, f.weights])
        state.setConvState(slot: slot, .postAttention, out[1].reshaped(1, 3, s.h), input: attended)
        return (out[0].reshaped(1, s.l, s.h), out[2].reshaped(1, s.l, s.h), out[3].reshaped(1, s.l, 2 * s.h))
    }

    private static func makeAttnMixGate3(states: Int, compactBF16: Bool) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let compactCount = compactBF16 ? states : 0
        let (wLoadsS, fmasS) = fmaSnippet(states, compactCount: compactCount)
        let (wLoadsQ, fmasQ) = fmaSnippet(states, "q*S+", compactCount: compactCount)
        let fold4 = parRmsFoldEnabled
            ? """
if (lane==0) { gstat[simd*4]=sh; gstat[simd*4+1]=sm0; gstat[simd*4+2]=sm1; gstat[simd*4+3]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _giv=0.0f;
if (lane<4u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=gstat[g*4+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
const float ih=simd_shuffle(_giv,ushort(0)), im0=simd_shuffle(_giv,ushort(1)), im1=simd_shuffle(_giv,ushort(2)), im2=simd_shuffle(_giv,ushort(3));
"""
            : """
if (lane==0) { gstat[simd]=sh; gstat[SIMDS+simd]=sm0; gstat[2*SIMDS+simd]=sm1; gstat[3*SIMDS+simd]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
for (int g=0; g<SIMDS; ++g) { th+=gstat[g]; tm0+=gstat[SIMDS+g]; tm1+=gstat[2*SIMDS+g]; tm2+=gstat[3*SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
"""
        let fold3 = parRmsFoldEnabled
            ? """
if (lane==0) { mstat[simd*3]=sm0; mstat[simd*3+1]=sm1; mstat[simd*3+2]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _miv=0.0f;
if (lane<3u) { float _mt=0.0f; for (int g=0; g<SIMDS; ++g) _mt+=mstat[g*3+int(lane)]; _miv=rsqrt(_mt/float(H)+1e-6f); }
const float im0=simd_shuffle(_miv,ushort(0)), im1=simd_shuffle(_miv,ushort(1)), im2=simd_shuffle(_miv,ushort(2));
"""
            : """
if (lane==0) { mstat[simd]=sm0; mstat[SIMDS+simd]=sm1; mstat[2*SIMDS+simd]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float tm0=0.0f, tm1=0.0f, tm2=0.0f;
for (int g=0; g<SIMDS; ++g) { tm0+=mstat[g]; tm1+=mstat[SIMDS+g]; tm2+=mstat[2*SIMDS+g]; }
const float im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
"""
        return MLXFast.metalKernel(
            name: "inkling2_pf_attnmix_gate3_s\(states)\(compactBF16 ? "_bf" : "")",
            inputNames: sNames + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["hOut", "o0", "o1", "o2"],
            source: """
constexpr int NQ=SHARED_H?1:3;
\(passProlog(states))
const size_t ob=size_t(row)*2*H;
threadgroup float gstat[4*SIMDS], mstat[3*SIMDS];
if constexpr (SHARED_H) {
float xh[PER]; float sh=0.0f;
{
\(singlePassAndSoftmax(states: states, compactCount: compactCount, includeProlog: false))
const float \(wLoadsS);
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
float hv=0.0f; if (EXACT_H||i<H) { float acc=0.0f; \(fmasS) hv=acc; hOut[base+i]=hv; }
xh[j]=hv; sh=fma(hv,hv,sh);
}
}
const float i0=inv0[row], i1=inv1[row];
const float w00=mw[row*8], w01=mw[row*8+1], w10=mw[row*8+2], w11=mw[row*8+3], w20=mw[row*8+4], w21=mw[row*8+5];
float mv0[PER], mv1[PER]; float sm0=0.0f, sm1=0.0f, sm2=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
const float a=(EXACT_H||i<H)?(float(ms0[base+i])*i0):0.0f, b=(EXACT_H||i<H)?(float(ms1[base+i])*i1):0.0f;
mv0[j]=a; mv1[j]=b;
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
}
sh=simd_sum(sh); sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
\(fold4)
device bfloat *p0=o0+ob, *p1=o1+ob, *p2=o2+ob;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
if (EXACT_H||i<H) {
const bfloat rh=bfloat(xh[j]*ih); const float a=mv0[j], b=mv1[j];
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
p0[i]=rh; p0[H+i]=bfloat(m0*im0); p1[i]=rh; p1[H+i]=bfloat(m1*im1); p2[i]=rh; p2[H+i]=bfloat(m2*im2);
}
}
} else {
{
\(singlePassAndSoftmax(states: states, compactCount: compactCount, includeProlog: false))
device bfloat* outs[3]={o0,o1,o2};
for (int q=0; q<3; ++q) {
const float \(wLoadsQ);
float xh[PER]; float sh=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
float hv=0.0f; if (EXACT_H||i<H) { float acc=0.0f; \(fmasQ) hv=acc; hOut[(size_t(row)*3+q)*H+i]=hv; }
xh[j]=hv; sh=fma(hv,hv,sh);
}
sh=simd_sum(sh);
const int sb=(q&1)*SIMDS;
if (lane==0) gstat[sb+simd]=sh;
threadgroup_barrier(mem_flags::mem_threadgroup);
float ih=0.0f;
if (lane==0) { float th=0.0f; for (int g=0; g<SIMDS; ++g) th+=gstat[sb+g]; ih=rsqrt(th/float(H)+1e-6f); }
ih=simd_broadcast(ih,0);
device bfloat* op=outs[q]+ob;
for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (EXACT_H||i<H) op[i]=bfloat(xh[j]*ih); }
}
}
const float i0=inv0[row], i1=inv1[row];
const float w00=mw[row*8], w01=mw[row*8+1], w10=mw[row*8+2], w11=mw[row*8+3], w20=mw[row*8+4], w21=mw[row*8+5];
float mv0[PER], mv1[PER]; float sm0=0.0f, sm1=0.0f, sm2=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
const float a=(EXACT_H||i<H)?(float(ms0[base+i])*i0):0.0f, b=(EXACT_H||i<H)?(float(ms1[base+i])*i1):0.0f;
mv0[j]=a; mv1[j]=b;
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
}
sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
\(fold3)
device bfloat *p0=o0+ob+H, *p1=o1+ob+H, *p2=o2+ob+H;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
if (EXACT_H||i<H) {
const float a=mv0[j], b=mv1[j];
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
p0[i]=bfloat(m0*im0); p1[i]=bfloat(m1*im1); p2[i]=bfloat(m2*im2);
}
}
}
""",
            ensureRowContiguous: true)
    }

    /// 0-ULP fused `attentionInput` residual mix + `Inkling2GateInput.normalized3Factored` (saves 1 launch + FP32 h DRAM read).
    static func attnMixGate3Factored(
        queries: MLXArray, states: [MLXArray], sharedH: Bool,
        messages f: Inkling2FactoredMessages, dtype: DType
    ) -> (h: MLXArray, gi0: MLXArray, gi1: MLXArray, gi2: MLXArray)? {
        guard active, Inkling2GateInput.enabled, dtype == .bfloat16, queries.dtype == .float32,
            (1 ... 5).contains(states.count)
        else { return nil }
        let l = f.s0.dim(0), h = f.s0.dim(1), nq = sharedH ? 1 : 3
        guard h == 2304, l > 0, queries.size == nq * h,
            states.allSatisfy({
                $0.ndim == 3 && $0.dim(0) == 1 && $0.dim(1) == l && $0.dim(2) == h
                    && $0.dtype == states[0].dtype && Inkling2StageFusion.floatTypes.contains($0.dtype)
            })
        else { return nil }
        let inputs = states.map { $0.reshaped(l, h) }
            + [queries.reshaped(nq, h), f.s0, f.s1, f.inv0, f.inv1, f.weights]
        let hShape = sharedH ? [l, h] : [l, 3, h]
        let allBF16 = compactBF16Enabled && states[0].dtype == .bfloat16
        let key = LaunchKey(kind: 90 + (sharedH ? 1 : 0) + (allBF16 ? 4 : 0), states: states.count, rows: l, hidden: h, count: nq, outType: .bfloat16, weightType: states[0].dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2300 + states.count + (allBF16 ? 10 : 0)) {
                makeAttnMixGate3(states: states.count, compactBF16: allBF16)
            }.prepare(
                template: [("H", h), ("SHARED_H", sharedH)],
                grid: (threads, l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [hShape, [l, 2 * h], [l, 2 * h], [l, 2 * h]],
                outputDTypes: [.float32, .bfloat16, .bfloat16, .bfloat16])
        }
        let out = launch(inputs)
        let hRes = sharedH ? out[0].reshaped(1, l, h) : out[0].reshaped(1, l, 3, h)
        return (hRes, out[1].reshaped(1, l, 2 * h), out[2].reshaped(1, l, 2 * h), out[3].reshaped(1, l, 2 * h))
    }

    private static func makeAttnMixGate3Shared(states: Int, compactBF16: Bool) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let compactCount = compactBF16 ? states : 0
        let (wLoadsS, fmasS) = fmaSnippet(states, compactCount: compactCount)
        let fold = parRmsFoldEnabled
            ? """
if (lane==0) { gstat[simd*4]=sh; gstat[simd*4+1]=sm0; gstat[simd*4+2]=sm1; gstat[simd*4+3]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float _giv=0.0f;
if (lane<4u) { float _gt=0.0f; for (int g=0; g<SIMDS; ++g) _gt+=gstat[g*4+int(lane)]; _giv=rsqrt(_gt/float(H)+1e-6f); }
const float ih=simd_shuffle(_giv,ushort(0)), im0=simd_shuffle(_giv,ushort(1)), im1=simd_shuffle(_giv,ushort(2)), im2=simd_shuffle(_giv,ushort(3));
"""
            : """
if (lane==0) { gstat[simd]=sh; gstat[SIMDS+simd]=sm0; gstat[2*SIMDS+simd]=sm1; gstat[3*SIMDS+simd]=sm2; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
for (int g=0; g<SIMDS; ++g) { th+=gstat[g]; tm0+=gstat[SIMDS+g]; tm1+=gstat[2*SIMDS+g]; tm2+=gstat[3*SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
"""
        return MLXFast.metalKernel(
            name: "inkling2_pf_attnmix_gate3_shared_s\(states)\(compactBF16 ? "_bf" : "")",
            inputNames: sNames + ["queries", "ms0", "ms1", "inv0", "inv1", "mw"],
            outputNames: ["hOut", "rhOut", "m0Out", "m1Out", "m2Out"],
            source: """
constexpr int NQ=1;
\(passProlog(states))
threadgroup float gstat[4*SIMDS];
float xh[PER]; float sh=0.0f;
{
\(singlePassAndSoftmax(states: states, compactCount: compactCount, includeProlog: false))
const float \(wLoadsS);
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
float hv=0.0f; if (EXACT_H||i<H) { float acc=0.0f; \(fmasS) hv=acc; hOut[base+i]=hv; }
xh[j]=hv; sh=fma(hv,hv,sh);
}
}
const float i0=inv0[row], i1=inv1[row];
const float w00=mw[row*8], w01=mw[row*8+1], w10=mw[row*8+2], w11=mw[row*8+3], w20=mw[row*8+4], w21=mw[row*8+5];
float mv0[PER], mv1[PER]; float sm0=0.0f, sm1=0.0f, sm2=0.0f;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
const float a=(EXACT_H||i<H)?(float(ms0[base+i])*i0):0.0f, b=(EXACT_H||i<H)?(float(ms1[base+i])*i1):0.0f;
mv0[j]=a; mv1[j]=b;
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
}
sh=simd_sum(sh); sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
\(fold)
device bfloat *prh=rhOut+base, *pm0=m0Out+base, *pm1=m1Out+base, *pm2=m2Out+base;
for (int j=0; j<PER; ++j) {
const int i=int(tid)+j*T;
if (EXACT_H||i<H) {
prh[i]=bfloat(xh[j]*ih);
const float a=mv0[j], b=mv1[j];
float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
pm0[i]=bfloat(m0*im0); pm1[i]=bfloat(m1*im1); pm2[i]=bfloat(m2*im2);
}
}
""",
            ensureRowContiguous: true)
    }

    /// 0-ULP shared-H sliding attention mix + gate input emitting one `rh` plane + 3 `m` planes
    /// (avoids writing duplicate `rh` 3x across 20 sliding visits -> -94.4 MB BF16 stores).
    static func attnMixGate3SharedFactored(
        queries: MLXArray, states: [MLXArray],
        messages f: Inkling2FactoredMessages, dtype: DType
    ) -> (h: MLXArray, rh: MLXArray, m0: MLXArray, m1: MLXArray, m2: MLXArray)? {
        guard active, Inkling2GateInput.enabled, dtype == .bfloat16, queries.dtype == .float32,
            (1 ... 5).contains(states.count)
        else { return nil }
        let l = f.s0.dim(0), h = f.s0.dim(1)
        guard h == 2304, l >= 32, queries.size == h,
            states.allSatisfy({
                $0.ndim == 3 && $0.dim(0) == 1 && $0.dim(1) == l && $0.dim(2) == h
                    && $0.dtype == states[0].dtype && Inkling2StageFusion.floatTypes.contains($0.dtype)
            })
        else { return nil }
        let inputs = states.map { $0.reshaped(l, h) }
            + [queries.reshaped(1, h), f.s0, f.s1, f.inv0, f.inv1, f.weights]
        let allBF16 = compactBF16Enabled && states[0].dtype == .bfloat16
        let key = LaunchKey(kind: 92 + (allBF16 ? 4 : 0), states: states.count, rows: l, hidden: h, count: 1, outType: .bfloat16, weightType: states[0].dtype, epsBits: 0)
        let launch = kernels.launch(key) {
            kernels.kernel(2400 + states.count + (allBF16 ? 10 : 0)) {
                makeAttnMixGate3Shared(states: states.count, compactBF16: allBF16)
            }.prepare(
                template: [("H", h)],
                grid: (threads, l, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[l, h], [l, h], [l, h], [l, h], [l, h]],
                outputDTypes: [.float32, .bfloat16, .bfloat16, .bfloat16, .bfloat16])
        }
        let out = launch(inputs)
        return (
            out[0].reshaped(1, l, h), out[1].reshaped(1, l, h),
            out[2].reshaped(1, l, h), out[3].reshaped(1, l, h), out[4].reshaped(1, l, h)
        )
    }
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

    private struct LaunchKey: Hashable {
        let kind: Int
        let rows: Int
        let hidden: Int
        let dtype: DType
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
