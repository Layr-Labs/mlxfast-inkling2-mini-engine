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
        var convTag = ""
    }

    private final class Kernels: @unchecked Sendable {
        let lock = NSLock()
        let launchLock = NSLock()
        var byStates: [Int: MLXFast.MLXFastKernel] = [:]
        var normByKey: [Int: MLXFast.MLXFastKernel] = [:]
        var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let launchCapacity = 1024

        func kernel(states: Int, conv: Bool = false) -> MLXFast.MLXFastKernel {
            let tag = states + (conv ? 1000 : 0)
            return lock.withLock {
                if let k = byStates[tag] { return k }
                let k = Inkling2ResidualMix.make(states: states, conv: conv)
                byStates[tag] = k
                return k
            }
        }

        func normKernel(states: Int, outputs: Int, conv: Bool = false) -> MLXFast.MLXFastKernel {
            let tag = states * 8 + outputs + (conv ? 1000 : 0)
            return lock.withLock {
                if let k = normByKey[tag] { return k }
                let k = Inkling2ResidualMix.makeNormCast(states: states, outputs: outputs, conv: conv)
                normByKey[tag] = k
                return k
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

    private static func pass1AndSoftmax(states: Int) -> String {
        let loadScore = (0 ..< states).map { "RM_LOAD_SCORE(\($0), s\($0))" }.joined(separator: "\n")
        return """
        constexpr int S=\(states), T=\(threads), PER=(H+T-1)/T, SIMDS=T/32;
        constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
        threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S];
        const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
        const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
        const size_t base=size_t(row)*H; float inv[S];
        #define RM_LOAD_SCORE(SI, SB) { \\
        float v[PER]; float ss=0.0f; \\
        for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; const float val=h<H?float(SB[base+h]):0.0f; v[j]=val; ss=fma(val,val,ss); } \\
        ss=simd_sum(ss); if (lane==0) stat[(SI)*SIMDS+simd]=ss; threadgroup_barrier(mem_flags::mem_threadgroup); \\
        float tot=0.0f; for (int g=0; g<SIMDS; ++g) tot+=stat[(SI)*SIMDS+g]; \\
        const float is=rsqrt(tot/float(H)+EPS); inv[SI]=is; \\
        for (int j=0; j<PER; ++j) v[j]*=is; \\
        for (int q=0; q<NQ; ++q) { float acc=0.0f; for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; acc=fma(v[j],h<H?queries[q*H+h]:0.0f,acc); } acc=simd_sum(acc); if (lane==0) partial[(q*S+SI)*SIMDS+simd]=acc; } \\
        }
        \(loadScore)
        #undef RM_LOAD_SCORE
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q=int(tid); q<NQ; q+=T) {
        float score[S]; float top=-INFINITY;
        for (int s=0; s<S; ++s) { float total=0.0f; for (int g=0; g<SIMDS; ++g) total+=partial[(q*S+s)*SIMDS+g]; score[s]=total*SCALE; top=max(top,score[s]); }
        float sum=0.0f;
        for (int s=0; s<S; ++s) { score[s]=exp(score[s]-top); sum+=score[s]; }
        for (int s=0; s<S; ++s) weights[q*S+s]=score[s]/sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    }

    /// Single-pass in-register `pass1 + softmax` for `states <= 5`: loads each
    /// state ONCE into `v0..v{S-1}[PER]` (`T=256, SIMDS=8, PER=9`, 1 barrier for
    /// all norms, 0-ULP bit-identical to `pass1AndSoftmax`, 0 B spill on `g17s` & `g15d`).
    private static func singlePassAndSoftmax(states: Int) -> String {
        let vDecls = (0 ..< states).map { "v\($0)[PER]" }.joined(separator: ", ")
        let ssDecls = (0 ..< states).map { "ss\($0)=0.0f" }.joined(separator: ", ")
        let loadLines = (0 ..< states).map {
            "const float x\($0)=h<H?float(s\($0)[base+h]):0.0f; v\($0)[j]=x\($0); ss\($0)=fma(x\($0),x\($0),ss\($0));"
        }.joined(separator: "\n")
        let simdSS = (0 ..< states).map { "ss\($0)=simd_sum(ss\($0));" }.joined(separator: " ")
        let statStore = (0 ..< states).map { "stat[\($0)*SIMDS+simd]=ss\($0);" }.joined(separator: " ")
        let totDecls = (0 ..< states).map { "t\($0)=0.0f" }.joined(separator: ", ")
        let totAdds = (0 ..< states).map { "t\($0)+=stat[\($0)*SIMDS+g];" }.joined(separator: " ")
        let isDecls = (0 ..< states).map { "is\($0)=rsqrt(t\($0)/float(H)+EPS)" }.joined(separator: ", ")
        let scaleVs = (0 ..< states).map { "v\($0)[j]*=is\($0);" }.joined(separator: " ")
        let accDecls = (0 ..< states).map { "a\($0)=0.0f" }.joined(separator: ", ")
        let accFmas = (0 ..< states).map { "a\($0)=fma(v\($0)[j],qv,a\($0));" }.joined(separator: " ")
        let accSums = (0 ..< states).map { "a\($0)=simd_sum(a\($0));" }.joined(separator: " ")
        let partStore = (0 ..< states).map { "partial[(q*S+\($0))*SIMDS+simd]=a\($0);" }.joined(separator: " ")
        return """
        constexpr int S=\(states), T=\(threads), PER=(H+T-1)/T, SIMDS=T/32;
        constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
        threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S];
        const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
        const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
        const size_t base=size_t(row)*H;
        float \(vDecls); float \(ssDecls);
        for (int j=0; j<PER; ++j) {
        const int h=int(tid)+j*T;
        \(loadLines)
        }
        \(simdSS)
        if (lane==0) { \(statStore) }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float \(totDecls);
        for (int g=0; g<SIMDS; ++g) { \(totAdds) }
        const float \(isDecls);
        for (int j=0; j<PER; ++j) { \(scaleVs) }
        for (int q=0; q<NQ; ++q) {
        float \(accDecls);
        for (int j=0; j<PER; ++j) {
        const int h=int(tid)+j*T; const float qv=h<H?queries[q*H+h]:0.0f;
        \(accFmas)
        }
        \(accSums)
        if (lane==0) { \(partStore) }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q=int(tid); q<NQ; q+=T) {
        float score[S]; float top=-INFINITY;
        for (int s=0; s<S; ++s) { float total=0.0f; for (int g=0; g<SIMDS; ++g) total+=partial[(q*S+s)*SIMDS+g]; score[s]=total*SCALE; top=max(top,score[s]); }
        float sum=0.0f;
        for (int s=0; s<S; ++s) { score[s]=exp(score[s]-top); sum+=score[s]; }
        for (int s=0; s<S; ++s) weights[q*S+s]=score[s]/sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    }

    /// Zero-spill residual mix: single-pass in-register for `S <= 4`, streaming for `S > 4` (0-ULP exact).
    /// `conv`: the last state is computed in-kernel by `convPrologue` (see `convMix`).
    private static func make(states: Int, conv: Bool = false) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        let io = convIO(names: names, outputs: ["out"], conv: conv)
        let prologue = conv ? convPrologue(last: names[states - 1]) : ""
        let tag = conv ? "inkling2_conv_mix_s\(states)" : "inkling2_residual_mix_s\(states)"
        if states >= 2 && states <= 4 {
            let wLoads = (0 ..< states).map { "wq\($0)=weights[q*S+\($0)]" }.joined(separator: ", ")
            let outFmas = (0 ..< states).map { "acc=fma(wq\($0),v\($0)[j],acc);" }.joined(separator: " ")
            return MLXFast.metalKernel(
                name: tag,
                inputNames: io.inputs + ["queries"], outputNames: io.outputs,
                source: """
                    \(prologue)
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
            name: tag,
            inputNames: io.inputs + ["queries"],
            outputNames: io.outputs,
            source: """
                \(prologue)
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

    /// Fused zero-spill residual mix + exact 128-element-tree weighted RMSNorm + cast
    /// for `outputs` in `{1, 3}` (single-pass for `S <= 5`, 0-ULP bit-identical to `mix` + `rmsNormCast`).
    private static func makeNormCast(states: Int, outputs: Int, conv: Bool = false) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        let io = convIO(names: sNames, outputs: oNames, conv: conv)
        let prologue = conv ? convPrologue(last: sNames[states - 1]) : ""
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
            name: conv
                ? "inkling2_conv_mix_norm_s\(states)_q\(outputs)"
                : "inkling2_residual_mix_norm_s\(states)_q\(outputs)",
            inputNames: io.inputs + ["queries"] + wNames,
            outputNames: io.outputs,
            source: """
\(prologue)
constexpr int NQ=\(outputs), NG=H/128;
\(pass1)
threadgroup float tmp[H], sh[32];
const device W* nws[NQ]={\(wNames.joined(separator: ","))};
device Y* outs[NQ]={\(oNames.joined(separator: ","))};
for (int q=0; q<NQ; ++q) {
\(mixLine)
threadgroup_barrier(mem_flags::mem_threadgroup);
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
const device W* nw=nws[q]; device Y* op=outs[q]+base;
const bool vecW=(reinterpret_cast<ulong>(nw)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(outs[q])&(sizeof(vec<Y,4>)-1ul))==0ul;
for (int g=int(simd); g<NG; g+=SIMDS) {
const int c0=g*128+int(lane)*4; float4 wv;
if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(nw+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
else { wv=float4(float(nw[c0]),float(nw[c0+1]),float(nw[c0+2]),float(nw[c0+3])); }
const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(tmp[c0]*ninv)),static_cast<Y>(wv.y*(tmp[c0+1]*ninv)),static_cast<Y>(wv.z*(tmp[c0+2]*ninv)),static_cast<Y>(wv.w*(tmp[c0+3]*ninv)));
if (vecY) { *(device vec<Y,4>*)(op+c0)=ov; }
else { op[c0]=ov[0]; op[c0+1]=ov[1]; op[c0+2]=ov[2]; op[c0+3]=ov[3]; }
}
}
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

    // MARK: - Post-attention convolution fused into the MLP-input mix

    /// `DARKBLOOM_INKLING2_CONV_MIX_FUSE=0` keeps the separate post-attention
    /// convolution kernel ahead of the MLP-input mix.
    static let convMixEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CONV_MIX_FUSE"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// The last state becomes an output the prologue writes (the FP32 residual).
    static func convIO(names: [String], outputs: [String], conv: Bool)
        -> (inputs: [String], outputs: [String])
    {
        guard conv else { return (names, outputs) }
        return (
            Array(names.dropLast()) + ["cx", "cprev", "ctaps", "cother"],
            outputs + [names[names.count - 1], "cnext"]
        )
    }

    /// `StageFusion.convolutionPrefillKernel` for one row, per channel, with the
    /// same FP32 operations in the same order: writes the residual row to `last`
    /// (read back below by the thread that wrote it) and the conv state rows.
    static func convPrologue(last: String) -> String {
        """
        {
        #pragma clang fp contract(off)
        constexpr int CVT=\(threads), CVPER=(H+CVT-1)/CVT, CHM=CK-1;
        const int cvRow=int(threadgroup_position_in_grid.y), cvTid=int(thread_position_in_threadgroup.x);
        const int cvB=cvRow/CL, cvT=cvRow-cvB*CL;
        const float cvDiv=as_type<float>(CDIV);
        for (int j=0; j<CVPER; ++j) {
        const int h=cvTid+j*CVT;
        if (h<H) {
        float tp[CK], win[CHM];
        _Pragma("clang loop unroll(full)") for (int i=0; i<CK; ++i) tp[i]=float(ctaps[size_t(h)*CK+i]);
        _Pragma("clang loop unroll(full)") for (int i=0; i<CHM; ++i) {
        const int r=cvT-CHM+i;
        win[i]=r>=0?float(cx[size_t(cvB*CL+r)*H+h]):(CHAS_PREV?float(cprev[size_t(cvB*CHM+r+CHM)*H+h]):0.0f);
        }
        const CT xc=cx[size_t(cvRow)*H+h];
        const float cur=float(xc);
        float acc=win[0]*tp[0];
        _Pragma("clang loop unroll(full)") for (int i=1; i<CHM; ++i) acc=acc+(win[i]*tp[i]);
        acc=acc+(cur*tp[CHM]);
        const float cvv=(acc+cur)/cvDiv;
        float val=float(static_cast<CT>(cvv));
        if (CTAIL!=0) val=float(cother[size_t(cvRow)*H+h])+val;
        \(last)[size_t(cvRow)*H+h]=val;
        if (cvT>=CL-CHM) cnext[size_t(cvB*CHM+(cvT-(CL-CHM)))*H+h]=xc;
        }
        }
        threadgroup_barrier(mem_flags::mem_device);
        }
        """
    }

    /// `StageFusion.convolution(conv, x, tail: other.map(.added) ?? .widened)`
    /// followed by `mixNormCast1(queries, blocks + [residual], norm)` (norm given)
    /// or `mix(queries, blocks + [residual])` (norm nil), as one kernel. Covers
    /// exactly the calls where both would take their prefill kernels
    /// (`convolutionPrefillKernel` and the mix kernels), so the bits are theirs.
    /// Stores the post-attention conv state as the convolution does.
    static func convMix(
        _ conv: Inkling2ShortConvolution, attended x: MLXArray, other: MLXArray?,
        blocks: [MLXArray], queries: MLXArray, norm: Inkling2RMSNorm?, dtype: DType,
        slot: Int, state: Inkling2StepState
    ) -> (residual: MLXArray, mixed: MLXArray)? {
        let fusion = Inkling2StageFusion.self
        guard convMixEnabled, active, fusion.active, fusion.convPrefillStreamEnabled,
            x.ndim == 3, fusion.floatTypes.contains(x.dtype)
        else { return nil }
        let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
        let k = conv.kernel
        guard k >= 2, k <= 8, l >= 16, c >= 8, c % 4 == 0, b * l > 0,
            conv.weight.size == c * k, fusion.floatTypes.contains(conv.weight.dtype)
        else { return nil }
        if let other {
            guard other.shape == x.shape, fusion.floatTypes.contains(other.dtype) else { return nil }
        }
        let stored = state.convState(slot: slot, .postAttention)
        if let stored {
            guard stored.shape == [b, k - 1, c], stored.dtype == x.dtype else { return nil }
        }
        // `supported` with the residual `[b, l, c]` FP32 as the last state.
        let hidden = queries.dim(-1), count = queries.size / hidden
        guard hidden == c, blocks.count + 1 <= maximumStates, count <= maximumQueries,
            queries.dtype == .float32, blocks.allSatisfy({ $0.shape == x.shape })
        else { return nil }
        let states = blocks.count + 1
        let rows = b * l
        if let norm {
            let w = norm.weight
            guard mixNormFuseEnabled, fusion.rmsNormCastFuseEnabled, count == 1,
                hidden > 1024, hidden <= 4096, hidden % 128 == 0,
                fusion.floatTypes.contains(w.dtype), fusion.floatTypes.contains(dtype),
                w.ndim == 1, w.dim(0) == hidden
            else { return nil }
        }
        let other0 = other ?? fusion.constants.floats
        let prev = stored ?? fusion.constants.dummy(x.dtype)
        let convTemplate: [(String, any KernelTemplateArg)] = [
            ("CL", l), ("CK", k), ("CT", x.dtype), ("CO", other0.dtype),
            ("CTAIL", other == nil ? 0 : 1), ("CHAS_PREV", stored != nil),
            ("CDIV", fusion.bits(sqrt(Float(k + 1)))),
        ]
        let convInputs = [x, prev, conv.weight, other0]
        let blockInputs = blocks.map { $0.reshaped(rows, hidden) }
        let convTag = "\(l):\(k):\(x.dtype):\(conv.weight.dtype):\(other0.dtype):\(other != nil):\(stored != nil)"
        let out: [MLXArray]
        if let norm {
            let w = norm.weight
            let (epsB, invB) = (fusion.bits(norm.eps), fusion.bits(Float(1.0 / Double(hidden))))
            let key = LaunchKey(
                kind: 100, states: states, rows: rows, hidden: hidden, count: 1, outType: dtype,
                weightType: w.dtype, epsBits: epsB, convTag: convTag)
            let launch = kernels.launch(key) {
                kernels.normKernel(states: states, outputs: 1, conv: true).prepare(
                    template: [
                        ("H", hidden), ("W", w.dtype), ("Y", dtype), ("INV_C", invB), ("NORM_EPS", epsB),
                    ] + convTemplate,
                    grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[rows, hidden], [rows, hidden], [b, k - 1, c]],
                    outputDTypes: [dtype, .float32, x.dtype])
            }
            out = launch(blockInputs + convInputs + [queries.reshaped(1, hidden), w])
        } else {
            let key = LaunchKey(
                kind: 200, states: states, rows: rows, hidden: hidden, count: count, outType: .float32,
                weightType: .float32, epsBits: 0, convTag: convTag)
            let launch = kernels.launch(key) {
                kernels.kernel(states: states, conv: true).prepare(
                    template: [("H", hidden), ("NQ", count)] + convTemplate,
                    grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[rows, count, hidden], [rows, hidden], [b, k - 1, c]],
                    outputDTypes: [.float32, .float32, x.dtype])
            }
            out = launch(blockInputs + convInputs + [queries.reshaped(count, hidden)])
        }
        state.setConvState(slot: slot, .postAttention, out[2], input: x)
        let mixed = norm != nil ? out[0].reshaped(b, l, hidden) : out[0].reshaped(b, l, count, hidden)
        return (out[1].reshaped(b, l, c), mixed)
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

    /// 0-ULP bit-identical `T=256, SIMDS=8, PER=9` gate input reading factored `(s0, s1, inv0, inv1, mw)` directly
    /// (4x less message DRAM traffic than reading `[M, 4, H]` FP32, 0 B spill on `g17s` & `g15d`).
    private static let kernelFactored1 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact1",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["out"],
        source: #"""
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
threadgroup float stat[2*SIMDS];
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t base=size_t(row)*H, ob=size_t(row)*2*H;
const float i0=inv0[row], i1=inv1[row], w0=mw[(row*4+QIDX)*2+0], w1=mw[(row*4+QIDX)*2+1];
float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
for (int j=0; j<PER; ++j) {
    const int i=int(tid)+j*T;
    const float hv=i<H?h[base+i]:0.0f;
    float mv=0.0f;
    if (i<H) {
        const float v0=float(s0[base+i])*i0, v1=float(s1[base+i])*i1;
        mv=fma(w0,v0,mv); mv=fma(w1,v1,mv);
    }
    xh[j]=hv; xm[j]=mv;
    sh=fma(hv,hv,sh); sm=fma(mv,mv,sm);
}
sh=simd_sum(sh); sm=simd_sum(sm);
if (lane==0) { stat[simd]=sh; stat[SIMDS+simd]=sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=stat[g]; tm+=stat[SIMDS+g]; }
const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
for (int j=0; j<PER; ++j) {
    const int i=int(tid)+j*T;
    if (i<H) { out[ob+i]=bfloat(xh[j]*ih); out[ob+H+i]=bfloat(xm[j]*im); }
}
"""#,
        ensureRowContiguous: true
    )

    private static let kernelFactored3 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact3",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["o0", "o1", "o2"],
        source: #"""
constexpr int T=256, PER=(H+T-1)/T, SIMDS=T/32;
threadgroup float stat[4*SIMDS];
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
const size_t base=size_t(row)*H, ob=size_t(row)*2*H;
const float i0=inv0[row], i1=inv1[row];
float v0[PER], v1[PER];
for (int j=0; j<PER; ++j) {
    const int i=int(tid)+j*T;
    v0[j]=i<H?(float(s0[base+i])*i0):0.0f;
    v1[j]=i<H?(float(s1[base+i])*i1):0.0f;
}
if constexpr (SHARED_H && PF) {
    const float w00=mw[(row*4+0)*2+0], w01=mw[(row*4+0)*2+1];
    const float w10=mw[(row*4+1)*2+0], w11=mw[(row*4+1)*2+1];
    const float w20=mw[(row*4+2)*2+0], w21=mw[(row*4+2)*2+1];
    float xh[PER]; float sh=0.0f, sm0=0.0f, sm1=0.0f, sm2=0.0f;
    for (int j=0; j<PER; ++j) {
        const int i=int(tid)+j*T;
        const float hv=i<H?h[base+i]:0.0f, a=v0[j], b=v1[j];
        xh[j]=hv; sh=fma(hv,hv,sh);
        float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0); sm0=fma(m0,m0,sm0);
        float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1); sm1=fma(m1,m1,sm1);
        float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2); sm2=fma(m2,m2,sm2);
    }
    sh=simd_sum(sh); sm0=simd_sum(sm0); sm1=simd_sum(sm1); sm2=simd_sum(sm2);
    if (lane==0) { stat[simd]=sh; stat[SIMDS+simd]=sm0; stat[2*SIMDS+simd]=sm1; stat[3*SIMDS+simd]=sm2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float th=0.0f, tm0=0.0f, tm1=0.0f, tm2=0.0f;
    for (int g=0; g<SIMDS; ++g) { th+=stat[g]; tm0+=stat[SIMDS+g]; tm1+=stat[2*SIMDS+g]; tm2+=stat[3*SIMDS+g]; }
    const float ih=rsqrt(th/float(H)+1e-6f);
    const float im0=rsqrt(tm0/float(H)+1e-6f), im1=rsqrt(tm1/float(H)+1e-6f), im2=rsqrt(tm2/float(H)+1e-6f);
    device bfloat *p0=o0+ob, *p1=o1+ob, *p2=o2+ob;
    for (int j=0; j<PER; ++j) {
        const int i=int(tid)+j*T;
        if (i<H) {
            const bfloat rh=bfloat(xh[j]*ih); const float a=v0[j], b=v1[j];
            float m0=0.0f; m0=fma(w00,a,m0); m0=fma(w01,b,m0);
            float m1=0.0f; m1=fma(w10,a,m1); m1=fma(w11,b,m1);
            float m2=0.0f; m2=fma(w20,a,m2); m2=fma(w21,b,m2);
            p0[i]=rh; p0[H+i]=bfloat(m0*im0); p1[i]=rh; p1[H+i]=bfloat(m1*im1); p2[i]=rh; p2[H+i]=bfloat(m2*im2);
        }
    }
} else if constexpr (SHARED_H) {
    device bfloat* outs[3]={o0,o1,o2};
    float xh[PER]; float sh=0.0f;
    for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; xh[j]=i<H?h[base+i]:0.0f; sh=fma(xh[j],xh[j],sh); }
    sh=simd_sum(sh); if (lane==0) stat[simd]=sh; threadgroup_barrier(mem_flags::mem_threadgroup);
    float th=0.0f; for (int g=0; g<SIMDS; ++g) th+=stat[g];
    const float ih=rsqrt(th/float(H)+1e-6f);
    bfloat rh[PER]; for (int j=0; j<PER; ++j) rh[j]=bfloat(xh[j]*ih);
    for (int q=0; q<3; ++q) {
        const float w0=mw[(row*4+q)*2+0], w1=mw[(row*4+q)*2+1];
        float xm[PER]; float sm=0.0f;
        for (int j=0; j<PER; ++j) {
            float mv=0.0f; mv=fma(w0,v0[j],mv); mv=fma(w1,v1[j],mv);
            xm[j]=mv; sm=fma(mv,mv,sm);
        }
        sm=simd_sum(sm); if (lane==0) stat[(q+1)*SIMDS+simd]=sm; threadgroup_barrier(mem_flags::mem_threadgroup);
        float tm=0.0f; for (int g=0; g<SIMDS; ++g) tm+=stat[(q+1)*SIMDS+g];
        const float im=rsqrt(tm/float(H)+1e-6f);
        device bfloat* op=outs[q]+ob;
        for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=rh[j]; op[H+i]=bfloat(xm[j]*im); } }
    }
} else {
    device bfloat* outs[3]={o0,o1,o2};
    for (int q=0; q<3; ++q) {
        const size_t hb=(size_t(row)*3+q)*H;
        const float w0=mw[(row*4+q)*2+0], w1=mw[(row*4+q)*2+1];
        float xh[PER], xm[PER]; float sh=0.0f, sm=0.0f;
        for (int j=0; j<PER; ++j) {
            const int i=int(tid)+j*T;
            const float hv=i<H?h[hb+i]:0.0f;
            float mv=0.0f; mv=fma(w0,v0[j],mv); mv=fma(w1,v1[j],mv);
            xh[j]=hv; xm[j]=mv;
            sh=fma(hv,hv,sh); sm=fma(mv,mv,sm);
        }
        sh=simd_sum(sh); sm=simd_sum(sm);
        const int sb=(q&1)*2*SIMDS;
        if (lane==0) { stat[sb+simd]=sh; stat[sb+SIMDS+simd]=sm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float th=0.0f, tm=0.0f; for (int g=0; g<SIMDS; ++g) { th+=stat[sb+g]; tm+=stat[sb+SIMDS+g]; }
        const float ih=rsqrt(th/float(H)+1e-6f), im=rsqrt(tm/float(H)+1e-6f);
        device bfloat* op=outs[q]+ob;
        for (int j=0; j<PER; ++j) { const int i=int(tid)+j*T; if (i<H) { op[i]=bfloat(xh[j]*ih); op[H+i]=bfloat(xm[j]*im); } }
    }
}
"""#,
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
        // b251148e's single-barrier SHARED_H body only for prompt-sized calls (PF); decode-sized
        // calls (l < 32) keep the record's body.
        let pf = l >= 32
        let launch = launches.launch(LaunchKey(kind: sharedH ? 21 : 22, rows: l, hidden: hidden, dtype: dtype)) {
            kernelFactored3.prepare(
                template: [("H", hidden), ("SHARED_H", sharedH), ("PF", pf)],
                grid: (256, l, 1), threadGroup: (256, 1, 1),
                outputShapes: [[l, 2 * hidden], [l, 2 * hidden], [l, 2 * hidden]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        let o = launch([hView, f.s0, f.s1, f.inv0, f.inv1, f.weights])
        return (o[0].reshaped(1, l, 2 * hidden), o[1].reshaped(1, l, 2 * hidden), o[2].reshaped(1, l, 2 * hidden))
    }
}
