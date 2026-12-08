// Inkling 2 block-attention residual mix for prefill as one kernel per row.
import Foundation
import MLX
import MLXNN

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

    /// `DARKBLOOM_INKLING2_RESIDUAL_MIX_MODE`: `auto` (default), `oneread`, or `stream`.
    private static let modeOverride: Int? = {
        switch ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_RESIDUAL_MIX_MODE"]?.lowercased() {
        case "oneread", "1": return 1
        case "stream", "0": return 0
        default: return nil
        }
    }()

    private final class TuneState: @unchecked Sendable {
        private let lock = NSLock()
        private var tuned = false
        private var useOneReadMix = true
        private var useOneReadNorm = true

        var oneReadMix: Bool {
            if let o = Inkling2ResidualMix.modeOverride { return o == 1 }
            return lock.withLock { useOneReadMix }
        }
        var oneReadNorm: Bool {
            if let o = Inkling2ResidualMix.modeOverride { return o == 1 }
            return lock.withLock { useOneReadNorm }
        }
        func claimTune() -> Bool {
            lock.withLock {
                if tuned { return false }
                tuned = true
                return true
            }
        }
        func set(mix: Bool, norm: Bool) {
            lock.withLock {
                useOneReadMix = mix
                useOneReadNorm = norm
            }
        }
    }
    private static let tuneState = TuneState()

    private final class Kernels: @unchecked Sendable {
        let lock = NSLock()
        let launchLock = NSLock()
        var byStates: [Int: MLXFast.MLXFastKernel] = [:]
        var oneReadByKey: [Int: MLXFast.MLXFastKernel] = [:]
        var normByKey: [Int: MLXFast.MLXFastKernel] = [:]
        var normOneReadByKey: [Int: MLXFast.MLXFastKernel] = [:]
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

        func oneReadKernel(states: Int, nTG: Int) -> MLXFast.MLXFastKernel {
            let tag = states * 16 + nTG
            return lock.withLock {
                if let k = oneReadByKey[tag] { return k }
                let k = Inkling2ResidualMix.makeOneRead(states: states, nTG: nTG)
                oneReadByKey[tag] = k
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

        func normOneReadKernel(states: Int, outputs: Int, nTG: Int) -> MLXFast.MLXFastKernel {
            let tag = (states * 8 + outputs) * 16 + nTG
            return lock.withLock {
                if let k = normOneReadByKey[tag] { return k }
                let k = Inkling2ResidualMix.makeNormCastOneRead(
                    states: states, outputs: outputs, nTG: nTG)
                normOneReadByKey[tag] = k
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

    /// Chooses how many BF16 block states to cache in threadgroup SRAM (0..6)
    /// while holding the remaining <= 3 BF16 states in packed `uint` (`bfloat2`)
    /// registers and the final partial state in `float rf[PER]` (`0 B` spill on
    /// `applegpu_g17s` and `0` pass-2 DRAM reads for all `S = 1..8`).
    private static func oneReadTGCount(
        states: [MLXArray], nq: Int, hidden: Int, hasTmp: Bool
    ) -> Int? {
        let s = states.count
        guard s >= 1, s <= maximumStates, hidden > 0, hidden <= 4096 else { return nil }
        guard states.dropLast().allSatisfy({ $0.dtype == .bfloat16 }) else { return nil }
        if s <= 4 { return 0 }
        let fixedTG = (hasTmp ? hidden * 4 + 128 : 0) + (nq * s * 8 + s * 8 + nq * s) * 4
        let avail = 31_744 - fixedTG
        guard avail >= 0 else { return nil }
        let maxTG = min(s - 1, avail / (hidden * 2))
        guard maxTG >= s - 4 else { return nil }
        return min(maxTG, hasTmp ? 4 : min(s - 1, 6))
    }

    /// Single-read, single-barrier, single-query-pass header caching BF16 block
    /// states in TG SRAM (`0 ..< nTG`) + packed `bfloat2` registers (`nTG ..< S-1`)
    /// and the final partial state in `rf[PER]`. 0-ULP bit-identical to `pass1AndSoftmax`.
    private static func pass1OneReadAndSoftmax(states: Int, nTG: Int) -> String {
        let nPk = max(0, (states - 1) - nTG)
        var decls: [String] = []
        if nTG > 0 { decls.append("threadgroup bfloat sb[\(nTG)][H];") }
        for i in 0 ..< nPk { decls.append("uint pk\(i)[PK];") }
        decls.append("float rf[PER];")

        var loads: [String] = []
        for i in 0 ..< nTG {
            loads.append("""
            {
                float ss=0.0f;
                for (int j=0; j<PER; ++j) {
                    const int h=int(tid)+j*T;
                    const bfloat bv=h<H?s\(i)[base+h]:bfloat(0);
                    if (h<H) sb[\(i)][h]=bv;
                    const float fv=float(bv); ss=fma(fv,fv,ss);
                }
                ss=simd_sum(ss); if (lane==0) stat[\(i)*SIMDS+simd]=ss;
            }
            """)
        }
        for pi in 0 ..< nPk {
            let si = nTG + pi
            loads.append("""
            {
                float ss=0.0f;
                for (int p=0; p<PK; ++p) {
                    const int j0=p*2, j1=j0+1, h0=int(tid)+j0*T, h1=int(tid)+j1*T;
                    const bfloat b0=h0<H?s\(si)[base+h0]:bfloat(0);
                    const bfloat b1=(j1<PER&&h1<H)?s\(si)[base+h1]:bfloat(0);
                    pk\(pi)[p]=as_type<uint>(bfloat2(b0,b1));
                    const float f0=float(b0); ss=fma(f0,f0,ss);
                    if (j1<PER) { const float f1=float(b1); ss=fma(f1,f1,ss); }
                }
                ss=simd_sum(ss); if (lane==0) stat[\(si)*SIMDS+simd]=ss;
            }
            """)
        }
        loads.append("""
        {
            float ss=0.0f;
            for (int j=0; j<PER; ++j) {
                const int h=int(tid)+j*T;
                const float fv=h<H?float(s\(states - 1)[base+h]):0.0f;
                rf[j]=fv; ss=fma(fv,fv,ss);
            }
            ss=simd_sum(ss); if (lane==0) stat[\(states - 1)*SIMDS+simd]=ss;
        }
        """)

        var scores: [String] = []
        for i in 0 ..< nTG {
            scores.append("""
            {
                float a=0.0f; const float is=inv[\(i)];
                for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; a=fma((h<H?float(sb[\(i)][h]):0.0f)*is,qv[j],a); }
                a=simd_sum(a); if (lane==0) partial[(q*S+\(i))*SIMDS+simd]=a;
            }
            """)
        }
        for pi in 0 ..< nPk {
            let si = nTG + pi
            scores.append("""
            {
                float a=0.0f; const float is=inv[\(si)];
                for (int p=0; p<PK; ++p) {
                    const bfloat2 bp=as_type<bfloat2>(pk\(pi)[p]);
                    const int j0=p*2, j1=j0+1;
                    a=fma(float(bp.x)*is,qv[j0],a);
                    if (j1<PER) a=fma(float(bp.y)*is,qv[j1],a);
                }
                a=simd_sum(a); if (lane==0) partial[(q*S+\(si))*SIMDS+simd]=a;
            }
            """)
        }
        scores.append("""
        {
            float a=0.0f; const float is=inv[\(states - 1)];
            for (int j=0; j<PER; ++j) a=fma(rf[j]*is,qv[j],a);
            a=simd_sum(a); if (lane==0) partial[(q*S+\(states - 1))*SIMDS+simd]=a;
        }
        """)

        return """
        constexpr int S=\(states), T=\(threads), PER=(H+T-1)/T, PK=(PER+1)/2, SIMDS=T/32;
        constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
        threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S];
        \(decls.joined(separator: "\n"))
        const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
        const uint lane=thread_index_in_simdgroup, simd=simdgroup_index_in_threadgroup;
        const size_t base=size_t(row)*H;
        \(loads.joined(separator: "\n"))
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv[S];
        for (int s=0; s<S; ++s) {
            float tot=0.0f;
            for (int g=0; g<SIMDS; ++g) tot+=stat[s*SIMDS+g];
            inv[s]=rsqrt(tot/float(H)+EPS);
        }
        _Pragma("clang loop unroll(disable)")
        for (int q=0; q<NQ; ++q) {
            float qv[PER];
            for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; qv[j]=h<H?queries[q*H+h]:0.0f; }
            \(scores.joined(separator: "\n"))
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

    private static func makeOneRead(states: Int, nTG: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        let nPk = max(0, (states - 1) - nTG)
        var p2Loads: [String] = []
        for i in 0 ..< nTG {
            p2Loads.append("xv[\(i)] = float(sb[\(i)][h]) * inv[\(i)];")
        }
        for pi in 0 ..< nPk {
            let si = nTG + pi
            p2Loads.append(
                "xv[\(si)] = float((j&1)?as_type<bfloat2>(pk\(pi)[j>>1]).y:as_type<bfloat2>(pk\(pi)[j>>1]).x) * inv[\(si)];"
            )
        }
        p2Loads.append("xv[\(states - 1)] = rf[j] * inv[\(states - 1)];")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_1r_s\(states)_tg\(nTG)",
            inputNames: names + ["queries"],
            outputNames: ["out"],
            source: """
                \(pass1OneReadAndSoftmax(states: states, nTG: nTG))
                const size_t outBase = size_t(row) * NQ * H;
                _Pragma("clang loop unroll(disable)")
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                        float xv[S];
                        \(p2Loads.joined(separator: "\n"))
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

    private static func makeNormCastOneRead(states: Int, outputs: Int, nTG: Int)
        -> MLXFast.MLXFastKernel
    {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        let nPk = max(0, (states - 1) - nTG)
        var mixAccum: [String] = []
        for i in 0 ..< nTG {
            mixAccum.append("acc=fma(wq[\(i)],float(sb[\(i)][h])*inv[\(i)],acc);")
        }
        for pi in 0 ..< nPk {
            let si = nTG + pi
            mixAccum.append(
                "acc=fma(wq[\(si)],float((j&1)?as_type<bfloat2>(pk\(pi)[j>>1]).y:as_type<bfloat2>(pk\(pi)[j>>1]).x)*inv[\(si)],acc);"
            )
        }
        mixAccum.append("acc=fma(wq[\(states - 1)],rf[j]*inv[\(states - 1)],acc);")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_norm_1r_s\(states)_q\(outputs)_tg\(nTG)",
            inputNames: sNames + ["queries"] + wNames,
            outputNames: oNames,
            source: """
constexpr int NQ=\(outputs), NG=H/128;
\(pass1OneReadAndSoftmax(states: states, nTG: nTG))
threadgroup float tmp[H], sh[32];
const device W* nws[NQ]={\(wNames.joined(separator: ","))};
device Y* outs[NQ]={\(oNames.joined(separator: ","))};
_Pragma("clang loop unroll(disable)")
for (int q=0; q<NQ; ++q) {
float wq[S]; for (int s=0; s<S; ++s) wq[s]=weights[q*S+s];
_Pragma("clang loop unroll(disable)")
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(mixAccum.joined(separator: "\n")) tmp[h]=acc; } }
threadgroup_barrier(mem_flags::mem_threadgroup);
{
#pragma clang fp contract(off)
for (int g=int(simd); g<NG; g+=SIMDS) {
const int c0=g*128+int(lane)*4;
const float v0=tmp[c0], v1=tmp[c0+1], v2=tmp[c0+2], v3=tmp[c0+3];
float total=0.0f; total=(v0*v0)+total; total=(v1*v1)+total; total=(v2*v2)+total; total=(v3*v3)+total;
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

    /// Streaming zero-spill residual mix (0 B stack spills even at S=8, 0-ULP bit-identical).
    private static func make(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        if states == 2 {
            return MLXFast.metalKernel(
                name: "inkling2_residual_mix_s2",
                inputNames: names + ["queries"], outputNames: ["out"],
                source: #"""
constexpr int S=2, T=256, PER=(H+T-1)/T, SIMDS=T/32;
constexpr float EPS=1e-6f; const float SCALE=1.0f/sqrt(float(H));
threadgroup float partial[NQ*S*SIMDS], stat[S*SIMDS], weights[NQ*S];
const uint row=threadgroup_position_in_grid.y, tid=thread_position_in_threadgroup.x;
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
for (int j=0; j<PER; ++j) { v0[j]*=is0; v1[j]*=is1; }
for (int q=0; q<NQ; ++q) {
float a0=0.0f, a1=0.0f;
for (int j=0; j<PER; ++j) {
const int h=int(tid)+j*T; const float qv=h<H?queries[q*H+h]:0.0f;
a0=fma(v0[j],qv,a0); a1=fma(v1[j],qv,a1);
}
a0=simd_sum(a0); a1=simd_sum(a1);
if (lane==0) { partial[(q*S+0)*SIMDS+simd]=a0; partial[(q*S+1)*SIMDS+simd]=a1; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int q=int(tid); q<NQ; q+=T) {
float sc0=0.0f, sc1=0.0f;
for (int g=0; g<SIMDS; ++g) { sc0+=partial[(q*S+0)*SIMDS+g]; sc1+=partial[(q*S+1)*SIMDS+g]; }
sc0*=SCALE; sc1*=SCALE; const float top=max(sc0,sc1);
sc0=exp(sc0-top); sc1=exp(sc1-top); const float sum=sc0+sc1;
weights[q*S+0]=sc0/sum; weights[q*S+1]=sc1/sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const size_t outBase=size_t(row)*NQ*H;
for (int q=0; q<NQ; ++q) {
const float w0=weights[q*S+0], w1=weights[q*S+1];
for (int j=0; j<PER; ++j) {
const int h=int(tid)+j*T;
if (h<H) { float acc=0.0f; acc=fma(w0,v0[j],acc); acc=fma(w1,v1[j],acc); out[outBase+size_t(q)*H+h]=acc; }
}
}
"""#,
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
    /// for `outputs` in `{1, 3}` (0-ULP bit-identical to `mix` + `rmsNormCast`).
    private static func makeNormCast(states: Int, outputs: Int) -> MLXFast.MLXFastKernel {
        let sNames = (0 ..< states).map { "s\($0)" }
        let wNames = (0 ..< outputs).map { "w\($0)" }
        let oNames = (0 ..< outputs).map { "o\($0)" }
        let mixAccum = sNames.enumerated().map { "acc=fma(wq[\($0)],float(\($1)[base+h])*inv[\($0)],acc);" }.joined(separator: "\n")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_norm_s\(states)_q\(outputs)",
            inputNames: sNames + ["queries"] + wNames,
            outputNames: oNames,
            source: """
constexpr int NQ=\(outputs), NG=H/128;
\(pass1AndSoftmax(states: states))
threadgroup float tmp[H], sh[32];
const device W* nws[NQ]={\(wNames.joined(separator: ","))};
device Y* outs[NQ]={\(oNames.joined(separator: ","))};
for (int q=0; q<NQ; ++q) {
float wq[S]; for (int s=0; s<S; ++s) wq[s]=weights[q*S+s];
for (int j=0; j<PER; ++j) { const int h=int(tid)+j*T; if (h<H) { float acc=0.0f; \(mixAccum) tmp[h]=acc; } }
threadgroup_barrier(mem_flags::mem_threadgroup);
{
#pragma clang fp contract(off)
for (int g=int(simd); g<NG; g+=SIMDS) {
const int c0=g*128+int(lane)*4;
const float v0=tmp[c0], v1=tmp[c0+1], v2=tmp[c0+2], v3=tmp[c0+3];
float total=0.0f; total=(v0*v0)+total; total=(v1*v1)+total; total=(v2*v2)+total; total=(v3*v3)+total;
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
        mixImpl(queries: queries, states: states, useOneRead: tuneState.oneReadMix)
    }

    private static func mixImpl(
        queries: MLXArray, states: [MLXArray], useOneRead: Bool
    ) -> MLXArray {
        let hidden = queries.dim(-1), count = queries.size / hidden
        var outer = states[0].shape; outer.removeLast()
        let rows = outer.reduce(1, *)
        let nTG: Int? =
            (useOneRead && states.count >= 3)
            ? oneReadTGCount(states: states, nq: count, hidden: hidden, hasTmp: false) : nil
        let kind = nTG.map { 100 + $0 } ?? 0
        let key = LaunchKey(
            kind: kind, states: states.count, rows: rows, hidden: hidden, count: count,
            outType: .float32, weightType: .float32, epsBits: 0)
        let launch = kernels.launch(key) {
            let k = nTG.map { kernels.oneReadKernel(states: states.count, nTG: $0) }
                ?? kernels.kernel(states: states.count)
            return k.prepare(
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
        mixNormCastImpl(
            queries: queries, states: states, norms: norms, dtype: dtype,
            useOneRead: tuneState.oneReadNorm)
    }

    private static func mixNormCastImpl(
        queries: MLXArray, states: [MLXArray], norms: [Inkling2RMSNorm], dtype: DType,
        useOneRead: Bool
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
        let nTG: Int? =
            useOneRead
            ? oneReadTGCount(states: states, nq: nq, hidden: hidden, hasTmp: true) : nil
        let kind = nTG.map { 200 + nq * 16 + $0 } ?? nq
        let key = LaunchKey(kind: kind, states: states.count, rows: rows, hidden: hidden, count: nq, outType: dtype, weightType: w0.dtype, epsBits: epsB)
        let launch = kernels.launch(key) {
            let k = nTG.map { kernels.normOneReadKernel(states: states.count, outputs: nq, nTG: $0) }
                ?? kernels.normKernel(states: states.count, outputs: nq)
            return k.prepare(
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

    /// One-time load-time 0-ULP hardware autotuner racing 1-read hybrid cache vs
    /// streaming directly on the host GPU (strictly RNG-pure; < 8 ms).
    static func tunePrefillOnce() {
        guard active, modeOverride == nil, tuneState.claimTune() else { return }
        let rows = 512, hidden = 2304, s = 6, nq = 3
        var states: [MLXArray] = (0 ..< s - 1).map { i in
            MLXRandom.normal([1, rows, hidden], dtype: .bfloat16, key: MLXRandom.key(UInt64(9001 + i)))
        }
        states.append(MLXRandom.normal([1, rows, hidden], dtype: .float32, key: MLXRandom.key(9009)))
        let q = MLXRandom.normal([nq, hidden], dtype: .float32, key: MLXRandom.key(9010))
        let w = MLXRandom.normal([hidden], dtype: .bfloat16, key: MLXRandom.key(9011))
        let norms = (0 ..< nq).map { _ -> Inkling2RMSNorm in
            let n = Inkling2RMSNorm(dimensions: hidden, eps: 1e-6)
            n.update(parameters: ModuleParameters.unflattened([("weight", w)]))
            return n
        }
        eval(states + [q, w])

        func medianUs(_ run: () -> [MLXArray]) -> Double {
            eval(run())
            eval(run())
            var samples: [Double] = []
            samples.reserveCapacity(5)
            for _ in 0 ..< 5 {
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(run())
                let t1 = DispatchTime.now().uptimeNanoseconds
                samples.append(Double(t1 - t0) / 1000.0)
            }
            samples.sort()
            return samples[samples.count / 2]
        }

        let mRef = mixImpl(queries: q, states: states, useOneRead: false)
        let mOne = mixImpl(queries: q, states: states, useOneRead: true)
        eval(mRef, mOne)
        var winMix = false
        if arrayEqual(mRef, mOne).item(Bool.self) {
            let tStream = medianUs {
                (0 ..< 4).map { _ in mixImpl(queries: q, states: states, useOneRead: false) }
            }
            let tOne = medianUs {
                (0 ..< 4).map { _ in mixImpl(queries: q, states: states, useOneRead: true) }
            }
            winMix = tOne < tStream
        }

        var winNorm = false
        if let nRef = mixNormCastImpl(queries: q, states: states, norms: norms, dtype: .bfloat16, useOneRead: false),
            let nOne = mixNormCastImpl(queries: q, states: states, norms: norms, dtype: .bfloat16, useOneRead: true)
        {
            eval(nRef + nOne)
            let eq = zip(nRef, nOne).allSatisfy { arrayEqual($0, $1).item(Bool.self) }
            if eq {
                let tStream = medianUs {
                    (0 ..< 4).flatMap { _ in
                        mixNormCastImpl(queries: q, states: states, norms: norms, dtype: .bfloat16, useOneRead: false) ?? []
                    }
                }
                let tOne = medianUs {
                    (0 ..< 4).flatMap { _ in
                        mixNormCastImpl(queries: q, states: states, norms: norms, dtype: .bfloat16, useOneRead: true) ?? []
                    }
                }
                winNorm = tOne < tStream
            }
        }
        tuneState.set(mix: winMix, norm: winNorm)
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
}
