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
        var byStates: [Int: MLXFast.MLXFastKernel] = [:]
        var normByKey: [Int: MLXFast.MLXFastKernel] = [:]
        var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let launchCapacity = 1024

        func kernel(states: Int) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = byStates[states] { return k }
                let k = Inkling2ResidualMix.make(states: states)
                byStates[states] = k
                return k
            }
        }

        func normKernel(states: Int, outputs: Int) -> MLXFast.MLXFastKernel {
            let tag = states * 8 + outputs
            return lock.withLock {
                if let k = normByKey[tag] { return k }
                let k = Inkling2ResidualMix.makeNormCast(states: states, outputs: outputs)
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

    /// Tiled factored loop messages (`BM = 16/32`, `T = 288` = 9 simdgroups, 128-bit `uint4`/`float4`
    /// loads, `QB = 4` query blocking): 16x-32x less `queries` DRAM traffic vs `BM = 1`.
    private static let prepareLoopMsgsKernel = MLXFast.metalKernel(
        name: "inkling2_prepare_loop_msgs",
        inputNames: ["s0", "s1", "queries"], outputNames: ["inv0", "inv1", "out_w"],
        source: #"""
constexpr int T = 288, SIMDS = 9, H8 = H / 8, H4 = H / 4;
constexpr float EPS = 1e-6f;
const float SCALE = 1.0f / sqrt(float(H));
threadgroup float tgStat[BM * 2 * SIMDS], tgInv0[BM], tgInv1[BM];
threadgroup float tgRed[BM * 8 * SIMDS];
const int r0 = int(threadgroup_position_in_grid.y) * BM, M = int(s0_shape[0]);
const int count = min(BM, M - r0);
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
const device uint4* s0_4 = (const device uint4*)s0;
const device uint4* s1_4 = (const device uint4*)s1;
const device float4* q4 = (const device float4*)queries;
for (int m = 0; m < count; ++m) {
    const size_t row8 = size_t(r0 + m) * H8 + tid;
    const uint4 u0 = s0_4[row8], u1 = s1_4[row8];
    const bfloat2 a0 = as_type<bfloat2>(u0.x), a1 = as_type<bfloat2>(u0.y);
    const bfloat2 a2 = as_type<bfloat2>(u0.z), a3 = as_type<bfloat2>(u0.w);
    const bfloat2 b0 = as_type<bfloat2>(u1.x), b1 = as_type<bfloat2>(u1.y);
    const bfloat2 b2 = as_type<bfloat2>(u1.z), b3 = as_type<bfloat2>(u1.w);
    const float4 v0a = float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y));
    const float4 v0b = float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y));
    const float4 v1a = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
    const float4 v1b = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
    const float ss0 = simd_sum(dot(v0a, v0a) + dot(v0b, v0b));
    const float ss1 = simd_sum(dot(v1a, v1a) + dot(v1b, v1b));
    if (lane == 0u) {
        tgStat[(m * 2 + 0) * SIMDS + simd] = ss0;
        tgStat[(m * 2 + 1) * SIMDS + simd] = ss1;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (int(tid) < count) {
    const int m = int(tid);
    float t0 = 0.0f, t1 = 0.0f;
    #pragma unroll
    for (int g = 0; g < SIMDS; ++g) {
        t0 += tgStat[(m * 2 + 0) * SIMDS + g];
        t1 += tgStat[(m * 2 + 1) * SIMDS + g];
    }
    const float is0 = rsqrt(t0 / float(H) + EPS), is1 = rsqrt(t1 / float(H) + EPS);
    tgInv0[m] = is0; tgInv1[m] = is1;
    inv0[r0 + m] = is0; inv1[r0 + m] = is1;
}
for (int q0 = 0; q0 < NQ; q0 += 4) {
    float4 qA[4], qB[4];
    #pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
        const size_t qoff = size_t(q0 + qq) * H4 + tid * 2u;
        qA[qq] = q4[qoff];
        qB[qq] = q4[qoff + 1u];
    }
    for (int m = 0; m < count; ++m) {
        const size_t row8 = size_t(r0 + m) * H8 + tid;
        const uint4 u0 = s0_4[row8], u1 = s1_4[row8];
        const bfloat2 a0 = as_type<bfloat2>(u0.x), a1 = as_type<bfloat2>(u0.y);
        const bfloat2 a2 = as_type<bfloat2>(u0.z), a3 = as_type<bfloat2>(u0.w);
        const bfloat2 b0 = as_type<bfloat2>(u1.x), b1 = as_type<bfloat2>(u1.y);
        const bfloat2 b2 = as_type<bfloat2>(u1.z), b3 = as_type<bfloat2>(u1.w);
        const float4 v0a = float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y));
        const float4 v0b = float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y));
        const float4 v1a = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y));
        const float4 v1b = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y));
        #pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const float d0 = simd_sum(dot(v0a, qA[qq]) + dot(v0b, qB[qq]));
            const float d1 = simd_sum(dot(v1a, qA[qq]) + dot(v1b, qB[qq]));
            if (lane == 0u) {
                tgRed[(m * 8 + qq * 2 + 0) * SIMDS + simd] = d0;
                tgRed[(m * 8 + qq * 2 + 1) * SIMDS + simd] = d1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int lay = q0 >> 2;
    if (int(tid) < count * 4) {
        const int m = int(tid) >> 2, qq = int(tid) & 3;
        float sc0 = 0.0f, sc1 = 0.0f;
        #pragma unroll
        for (int g = 0; g < SIMDS; ++g) {
            sc0 += tgRed[(m * 8 + qq * 2 + 0) * SIMDS + g];
            sc1 += tgRed[(m * 8 + qq * 2 + 1) * SIMDS + g];
        }
        sc0 *= tgInv0[m] * SCALE;
        sc1 *= tgInv1[m] * SCALE;
        const float top = max(sc0, sc1);
        sc0 = exp(sc0 - top); sc1 = exp(sc1 - top);
        const float sm = sc0 + sc1;
        const size_t o = ((size_t(lay) * M + (r0 + m)) * 4 + qq) * 2;
        out_w[o + 0] = sc0 / sm;
        out_w[o + 1] = sc1 / sm;
    }
    if (q0 + 4 < NQ) threadgroup_barrier(mem_flags::mem_threadgroup);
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
        guard hidden == 2304, rows >= 32, nq <= maximumQueries, nq % 4 == 0, queries.dim(2) == hidden else { return nil }
        let bm = rows >= 512 ? 32 : 16
        let s0Flat = s0.squeezed(axis: 0), s1Flat = s1.squeezed(axis: 0)
        let key = LaunchKey(kind: 20, states: bm, rows: rows, hidden: hidden, count: nq, outType: .float32, weightType: .bfloat16, epsBits: 0)
        let launch = kernels.launch(key) {
            prepareLoopMsgsKernel.prepare(
                template: [("H", hidden), ("NQ", nq), ("BM", bm)],
                grid: (288, (rows + bm - 1) / bm, 1), threadGroup: (288, 1, 1),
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

    /// Vectorized (`T = 288`, `9` simdgroups, 128-bit `uint4`/`float4` loads & stores) gate input
    /// reading factored `(s0, s1, inv0, inv1, mw)` directly.
    private static let kernelFactored1 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact1",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["out"],
        source: #"""
constexpr int SIMDS = 9, H8 = H / 8, H4 = H / 4;
threadgroup float stat[2 * SIMDS];
const uint row = threadgroup_position_in_grid.y, tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
const float i0 = inv0[row], i1 = inv1[row], w0 = mw[(row * 4 + QIDX) * 2 + 0], w1 = mw[(row * 4 + QIDX) * 2 + 1];
const device float4* h4 = (const device float4*)h + size_t(row) * H4 + tid * 2u;
const uint4 u0 = ((const device uint4*)s0)[size_t(row) * H8 + tid];
const uint4 u1 = ((const device uint4*)s1)[size_t(row) * H8 + tid];
const bfloat2 a0 = as_type<bfloat2>(u0.x), a1 = as_type<bfloat2>(u0.y);
const bfloat2 a2 = as_type<bfloat2>(u0.z), a3 = as_type<bfloat2>(u0.w);
const bfloat2 b0 = as_type<bfloat2>(u1.x), b1 = as_type<bfloat2>(u1.y);
const bfloat2 b2 = as_type<bfloat2>(u1.z), b3 = as_type<bfloat2>(u1.w);
const float4 v0a = float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y)) * i0;
const float4 v0b = float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y)) * i0;
const float4 v1a = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)) * i1;
const float4 v1b = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)) * i1;
const float4 xha = h4[0], xhb = h4[1];
const float4 xma = fma(w1, v1a, w0 * v0a), xmb = fma(w1, v1b, w0 * v0b);
const float sh = simd_sum(dot(xha, xha) + dot(xhb, xhb));
const float sm = simd_sum(dot(xma, xma) + dot(xmb, xmb));
if (lane == 0u) { stat[simd] = sh; stat[SIMDS + simd] = sm; }
threadgroup_barrier(mem_flags::mem_threadgroup);
float th = 0.0f, tm = 0.0f;
#pragma unroll
for (int g = 0; g < SIMDS; ++g) { th += stat[g]; tm += stat[SIMDS + g]; }
const float ih = rsqrt(th / float(H) + 1e-6f), im = rsqrt(tm / float(H) + 1e-6f);
const bfloat4 rha = bfloat4(xha * ih), rhb = bfloat4(xhb * ih);
const bfloat4 rma = bfloat4(xma * im), rmb = bfloat4(xmb * im);
device uint4* out4 = (device uint4*)out + size_t(row) * (2 * H8);
out4[tid] = uint4(as_type<uint>(bfloat2(rha.x, rha.y)), as_type<uint>(bfloat2(rha.z, rha.w)),
                  as_type<uint>(bfloat2(rhb.x, rhb.y)), as_type<uint>(bfloat2(rhb.z, rhb.w)));
out4[H8 + tid] = uint4(as_type<uint>(bfloat2(rma.x, rma.y)), as_type<uint>(bfloat2(rma.z, rma.w)),
                       as_type<uint>(bfloat2(rmb.x, rmb.y)), as_type<uint>(bfloat2(rmb.z, rmb.w)));
"""#,
        ensureRowContiguous: true
    )

    private static let kernelFactored3 = MLXFast.metalKernel(
        name: "inkling2_gate_input_fact3",
        inputNames: ["h", "s0", "s1", "inv0", "inv1", "mw"], outputNames: ["o0", "o1", "o2"],
        source: #"""
constexpr int SIMDS = 9, H8 = H / 8, H4 = H / 4;
threadgroup float stat[4 * SIMDS];
const uint row = threadgroup_position_in_grid.y, tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
const float i0 = inv0[row], i1 = inv1[row];
const uint4 u0 = ((const device uint4*)s0)[size_t(row) * H8 + tid];
const uint4 u1 = ((const device uint4*)s1)[size_t(row) * H8 + tid];
const bfloat2 a0 = as_type<bfloat2>(u0.x), a1 = as_type<bfloat2>(u0.y);
const bfloat2 a2 = as_type<bfloat2>(u0.z), a3 = as_type<bfloat2>(u0.w);
const bfloat2 b0 = as_type<bfloat2>(u1.x), b1 = as_type<bfloat2>(u1.y);
const bfloat2 b2 = as_type<bfloat2>(u1.z), b3 = as_type<bfloat2>(u1.w);
const float4 v0a = float4(float(a0.x), float(a0.y), float(a1.x), float(a1.y)) * i0;
const float4 v0b = float4(float(a2.x), float(a2.y), float(a3.x), float(a3.y)) * i0;
const float4 v1a = float4(float(b0.x), float(b0.y), float(b1.x), float(b1.y)) * i1;
const float4 v1b = float4(float(b2.x), float(b2.y), float(b3.x), float(b3.y)) * i1;
device uint4* outs[3] = {(device uint4*)o0, (device uint4*)o1, (device uint4*)o2};
const size_t ob8 = size_t(row) * (2 * H8);
if constexpr (SHARED_H) {
    const device float4* h4 = (const device float4*)h + size_t(row) * H4 + tid * 2u;
    const float4 xha = h4[0], xhb = h4[1];
    const float sh = simd_sum(dot(xha, xha) + dot(xhb, xhb));
    if (lane == 0u) stat[simd] = sh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float th = 0.0f;
    #pragma unroll
    for (int g = 0; g < SIMDS; ++g) th += stat[g];
    const float ih = rsqrt(th / float(H) + 1e-6f);
    const bfloat4 rha = bfloat4(xha * ih), rhb = bfloat4(xhb * ih);
    const uint4 rhU(as_type<uint>(bfloat2(rha.x, rha.y)), as_type<uint>(bfloat2(rha.z, rha.w)),
                    as_type<uint>(bfloat2(rhb.x, rhb.y)), as_type<uint>(bfloat2(rhb.z, rhb.w)));
    for (int q = 0; q < 3; ++q) {
        const float w0 = mw[(row * 4 + q) * 2 + 0], w1 = mw[(row * 4 + q) * 2 + 1];
        const float4 xma = fma(w1, v1a, w0 * v0a), xmb = fma(w1, v1b, w0 * v0b);
        const float sm = simd_sum(dot(xma, xma) + dot(xmb, xmb));
        if (lane == 0u) stat[(q + 1) * SIMDS + simd] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tm = 0.0f;
        #pragma unroll
        for (int g = 0; g < SIMDS; ++g) tm += stat[(q + 1) * SIMDS + g];
        const float im = rsqrt(tm / float(H) + 1e-6f);
        const bfloat4 rma = bfloat4(xma * im), rmb = bfloat4(xmb * im);
        device uint4* op = outs[q] + ob8;
        op[tid] = rhU;
        op[H8 + tid] = uint4(as_type<uint>(bfloat2(rma.x, rma.y)), as_type<uint>(bfloat2(rma.z, rma.w)),
                             as_type<uint>(bfloat2(rmb.x, rmb.y)), as_type<uint>(bfloat2(rmb.z, rmb.w)));
    }
} else {
    for (int q = 0; q < 3; ++q) {
        const device float4* h4 = (const device float4*)h + (size_t(row) * 3 + q) * H4 + tid * 2u;
        const float w0 = mw[(row * 4 + q) * 2 + 0], w1 = mw[(row * 4 + q) * 2 + 1];
        const float4 xha = h4[0], xhb = h4[1];
        const float4 xma = fma(w1, v1a, w0 * v0a), xmb = fma(w1, v1b, w0 * v0b);
        const float sh = simd_sum(dot(xha, xha) + dot(xhb, xhb));
        const float sm = simd_sum(dot(xma, xma) + dot(xmb, xmb));
        const int sb = (q & 1) * 2 * SIMDS;
        if (lane == 0u) { stat[sb + simd] = sh; stat[sb + SIMDS + simd] = sm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float th = 0.0f, tm = 0.0f;
        #pragma unroll
        for (int g = 0; g < SIMDS; ++g) { th += stat[sb + g]; tm += stat[sb + SIMDS + g]; }
        const float ih = rsqrt(th / float(H) + 1e-6f), im = rsqrt(tm / float(H) + 1e-6f);
        const bfloat4 rha = bfloat4(xha * ih), rhb = bfloat4(xhb * ih);
        const bfloat4 rma = bfloat4(xma * im), rmb = bfloat4(xmb * im);
        device uint4* op = outs[q] + ob8;
        op[tid] = uint4(as_type<uint>(bfloat2(rha.x, rha.y)), as_type<uint>(bfloat2(rha.z, rha.w)),
                        as_type<uint>(bfloat2(rhb.x, rhb.y)), as_type<uint>(bfloat2(rhb.z, rhb.w)));
        op[H8 + tid] = uint4(as_type<uint>(bfloat2(rma.x, rma.y)), as_type<uint>(bfloat2(rma.z, rma.w)),
                             as_type<uint>(bfloat2(rmb.x, rmb.y)), as_type<uint>(bfloat2(rmb.z, rmb.w)));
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
                grid: (288, l, 1), threadGroup: (288, 1, 1),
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
                grid: (288, l, 1), threadGroup: (288, 1, 1),
                outputShapes: [[l, 2 * hidden], [l, 2 * hidden], [l, 2 * hidden]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        }
        let o = launch([hView, f.s0, f.s1, f.inv0, f.inv1, f.weights])
        return (o[0].reshaped(1, l, 2 * hidden), o[1].reshaped(1, l, 2 * hidden), o[2].reshaped(1, l, 2 * hidden))
    }
}
