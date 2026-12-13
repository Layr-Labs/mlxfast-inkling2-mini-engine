import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Stepper last row: exact logits where a certified upper bound reaches the 8th-largest seed
/// logit, `-inf` elsewhere, so the top-8 is unchanged. `DARKBLOOM_INKLING2_STEPPER_TOPK=0`: off.
enum Inkling2StepperTopK {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STEPPER_TOPK"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_STEPPER_TOPK_NAX=0`: force 4-bit `codes4`/`scales4` Stage 1 fallback.
    static let naxEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STEPPER_TOPK_NAX"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `CBv2SingleRowStepper.topLogitsK`.
    static let depth = 8
    static let seeds = 64
    static let exactThreadgroups = 128

    /// `[..., N]` float32 softcapped logits for one bf16 row `hidden` (`[..., K]`), or nil.
    static func logits(head: Inkling2CertifiedHead, hidden: MLXArray) -> MLXArray? {
        let n = head.rows
        let k = head.columns
        guard hidden.dtype == .bfloat16, hidden.size == k, hidden.dim(-1) == k, k % 256 == 0,
            n >= depth
        else { return nil }
        let x = hidden.reshaped([1, k])
        let l = launches(n: n, k: k)
        let hi: MLXArray
        let tauBits: MLXArray
        if naxEnabled, k <= 4096,
            let pack4d = head.nax4dPack,
            let rowScale = head.naxRowScale,
            let rnorm4 = head.naxRnorm4,
            let wBar = head.naxWBar
        {
            let nl = naxLaunches(n: n, k: k, signed: head.naxPackedSigned)
            let prep = nl.prep([x, wBar])
            tauBits = prep[2]
            hi = nl.stage1([pack4d, rowScale, rnorm4, prep[0], prep[1], tauBits])[0]
        } else {
            let (norm, tb) = Inkling2CertifiedHead.upperNormWithTau(x)
            tauBits = tb
            hi = l.stage1([head.codes4, head.scales4, head.rowMeta4, x, norm, tauBits])[0]
        }
        let state = l.seed([x, head.weight, head.softcapTable, head.upperEnvelope, tauBits, hi])[0]
        let list = l.compact([hi, state])[0]
        let out = l.exact([x, head.weight, head.softcapTable, list, state])[0]
        return out.reshaped(Array(hidden.shape.dropLast()) + [n])
    }

    struct Launches {
        let stage1, seed, compact, exact: MLXFast.MLXFastKernel.Launch
    }

    struct NaxLaunches {
        let prep, stage1: MLXFast.MLXFastKernel.Launch
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache: [Int: Launches] = [:]
    nonisolated(unsafe) private static var naxCache: [Int: NaxLaunches] = [:]

    static func naxLaunches(n: Int, k: Int, signed: Bool) -> NaxLaunches {
        lock.withLock {
            let sg = Inkling2CertifiedHead.naxS1SimtSG
            let key = ((n &* 65536 &+ k) &* 16) &+ (sg &* 2) &+ (signed ? 1 : 0)
            if let hit = naxCache[key] { return hit }
            let vPad32 = (n + 31) & ~31
            let numBlks = (vPad32 + sg * 32 - 1) / (sg * 32)
            let s1Kernel = signed ? stage1NaxSignedKernel : stage1NaxRegKernel
            let built = NaxLaunches(
                prep: prepNaxKernel.prepare(
                    template: [("K", k)],
                    grid: (256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[1, k], [8], [192]],
                    outputDTypes: [.float16, .float32, .uint32]),
                stage1: s1Kernel.prepare(
                    template: [("K", k), ("N", n), ("SG", sg)],
                    grid: (numBlks * sg * 32, 1, 1), threadGroup: (sg * 32, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.uint16]))
            naxCache[key] = built
            return built
        }
    }

    static func launches(n: Int, k: Int) -> Launches {
        lock.withLock {
            if let hit = cache[n &* 65536 &+ k] { return hit }
            let bm = 8
            let tm = 4
            let groups = (n + tm * bm - 1) / (tm * bm)
            let built = Launches(
                stage1: stage1Kernel.prepare(
                    template: [("K", k), ("N", n), ("BM", bm)],
                    grid: (groups * 32 * bm, 1, 1), threadGroup: (32 * bm, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.uint16]),
                seed: seedKernel.prepare(
                    template: [("K", k), ("N", n), ("SEEDS", seeds), ("DEPTH", depth)],
                    grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                    outputShapes: [[2]], outputDTypes: [.uint32]),
                compact: compactKernel.prepare(
                    template: [("N", n)],
                    grid: (((n + 3) / 4 + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.uint32]),
                exact: exactKernel.prepare(
                    template: [("K", k), ("N", n)],
                    grid: (exactThreadgroups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n]], outputDTypes: [.float32], initValue: -Float.infinity))
            cache[n &* 65536 &+ k] = built
            return built
        }
    }

    /// One row of MLX `gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4`: lane `l` chains `K / 128` blocks
    /// of 4 columns at `128 i + 4 l` in FP32, then the shuffle-down tree; lane 0 holds the sum.
    static let header =
        Inkling2CertifiedHead.certifiedHeader + """
            template <int K>
            static inline float ink2_topk_gemv_row(const device bfloat* w, const device bfloat* x, uint lane) {
                float a = 0.0f;
                for (int i = 0; i < K / 128; i++) {
                    const uint col0 = uint(i) * 128u + lane * 4u;
                    const uint2 x2 = *((const device uint2*)(x + col0));
                    const uint2 w2 = *((const device uint2*)(w + col0));
                    const float2 xv0 = float2(as_type<bfloat2>(x2.x));
                    const float2 xv1 = float2(as_type<bfloat2>(x2.y));
                    const bfloat2 w01 = as_type<bfloat2>(w2.x), w23 = as_type<bfloat2>(w2.y);
                    a = fma(float(w01.x), xv0.x, a); a = fma(float(w01.y), xv0.y, a);
                    a = fma(float(w23.x), xv1.x, a); a = fma(float(w23.y), xv1.y, a);
                }
                for (ushort sn = 16; sn >= 1; sn >>= 1) a += simd_shuffle_down(a, sn);
                return a;
            }
            """ + "\n"

    /// LM16 int4 bounds of every row (`hi`: ordered bf16 upper bound of the product) and, per
    /// bucket `row % 64`, the row with the largest proxy (`tauBits[64...]` as ulong pairs).
    static let stage1Kernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_stage1",
        inputNames: ["codes", "scales", "meta", "x", "norm", "tauBits"],
        outputNames: ["hi"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint base = (threadgroup_position_in_grid.x * uint(BM) + sg) * 4u;
            if (base >= uint(N)) return;
            float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
            ink2_lm16_kloop<1, 4, K, N, 1, true, false>(codes, scales, x, base, lane, acc);
            #pragma unroll
            for (int t = 0; t < 4; t++) acc[t][0] = simd_sum(acc[t][0]);
            if (lane != 0u) return;
            const float hn = norm[0];
            const device float2* meta2 = (const device float2*)meta;
            device atomic_ulong* best = reinterpret_cast<device atomic_ulong*>(tauBits + 64);
            ushort hOut[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                const uint ri = base + uint(t);
                hOut[t] = 0u;
                if (ri < uint(N)) {
                    const float2 mb = meta2[ri];
                    const float ai = acc[t][0] * mb.x;
                    uint lb, hb; ink2_bound_bits(ai, mb.y, hn, lb, hb);
                    hOut[t] = ushort(ink2_bf16_to_ord(hb));
                    const uint oa = ink2_float_to_ord(ai);
                    const ulong pair = (ulong(oa) << 32) | ulong(ri);
                    const uint b = ri & 63u;
                    if (oa != 0u && pair > reinterpret_cast<const device ulong*>(tauBits + 64)[b]) {
                        atomic_max_explicit(best + b, pair, memory_order_relaxed);
                    }
                }
            }
            if (base + 4u <= uint(N)) {
                *((device ushort4*)(hi + base)) = ushort4(hOut[0], hOut[1], hOut[2], hOut[3]);
            } else {
                for (int t = 0; t < 4; t++) if (base + uint(t) < uint(N)) hi[base + uint(t)] = hOut[t];
            }
            """,
        header: header, mutableInputs: ["tauBits"])

    /// `state[1]`: least `hi` order whose upper envelope reaches the DEPTH-th largest exact seed
    /// logit (`-inf` if a seed is NaN); `state[0]`: list count.
    static let seedKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_seed",
        inputNames: ["x", "w", "table", "upper", "tauBits", "hi"],
        outputNames: ["state"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tid = thread_index_in_threadgroup, sgs = threads_per_threadgroup.x / 32u;
            (void)hi;  // orders this after stage 1
            threadgroup float vals[SEEDS];
            const device ulong* pairs = reinterpret_cast<const device ulong*>(tauBits + 64);
            for (uint s = sg; s < uint(SEEDS); s += sgs) {
                const ulong p = pairs[s];
                const uint j = uint(p & 0xFFFFFFFFul);
                float v = -INFINITY;
                if (p != 0ul && j < uint(N)) {
                    const float a = ink2_topk_gemv_row<K>(w + size_t(j) * K, x, lane);
                    v = table[as_type<ushort>(static_cast<bfloat>(a))];
                }
                if (lane == 0u) vals[s] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float top[DEPTH];
                for (int i = 0; i < DEPTH; i++) top[i] = -INFINITY;
                bool nanSeed = false;
                for (uint s = 0u; s < uint(SEEDS); s++) {
                    float v = vals[s];
                    if (isnan(v)) { nanSeed = true; continue; }
                    for (int i = 0; i < DEPTH; i++) { if (v > top[i]) { const float t = top[i]; top[i] = v; v = t; } }
                }
                const float tau = nanSeed ? -INFINITY : top[DEPTH - 1];
                uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                while (lo_o < hi_o) {
                    const uint mid = (lo_o + hi_o) >> 1;
                    if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u;
                }
                state[0] = 0u; state[1] = lo_o;
            }
            """,
        header: header)

    /// `list`: rows with `hi >= state[1]`, in any order; `state[0]` counts them.
    static let compactKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_compact",
        inputNames: ["hi", "state"],
        outputNames: ["list"],
        source: """
            const uint gid = thread_position_in_grid.x, lane = thread_index_in_simdgroup;
            const uint minHb = state[1], r0 = gid * 4u;
            uint mask = 0u;
            if (r0 + 4u <= uint(N)) {
                const ushort4 h4 = ((const device ushort4*)hi)[gid];
                mask = (uint(h4.x) >= minHb ? 1u : 0u) | (uint(h4.y) >= minHb ? 2u : 0u)
                    | (uint(h4.z) >= minHb ? 4u : 0u) | (uint(h4.w) >= minHb ? 8u : 0u);
            } else {
                for (uint t = 0u; t < 4u; t++) if (r0 + t < uint(N) && uint(hi[r0 + t]) >= minHb) mask |= 1u << t;
            }
            const uint cnt = popcount(mask);
            const uint pre = simd_prefix_exclusive_sum(cnt), tot = simd_sum(cnt);
            uint base = 0u;
            if (lane == 0u && tot > 0u) {
                base = atomic_fetch_add_explicit((device atomic_uint*)state, tot, memory_order_relaxed);
            }
            uint pos = simd_broadcast(base, 0) + pre;
            for (uint t = 0u; t < 4u; t++) if ((mask >> t) & 1u) list[pos++] = r0 + t;
            """,
        header: header, mutableInputs: ["state"])

    /// Exact softcapped logits of the listed rows; `out` is pre-filled with `-inf`.
    static let exactKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_exact",
        inputNames: ["x", "w", "table", "list", "state"],
        outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup, sgs = threads_per_threadgroup.x / 32u;
            const uint first = threadgroup_position_in_grid.x * sgs + simdgroup_index_in_threadgroup;
            const uint stride = threadgroups_per_grid.x * sgs, count = state[0];
            for (uint e = first; e < count; e += stride) {
                const uint j = list[e];
                const float a = ink2_topk_gemv_row<K>(w + size_t(j) * K, x, lane);
                if (lane == 0u) out[j] = table[as_type<ushort>(static_cast<bfloat>(a))];
            }
            """,
        header: header)

    // MARK: - 3.00-bit Hadamard-256 + 4D-SignSym Stage 1 (pure SIMT, reuses head.nax4dPack)

    private static let prepNaxHeader: String =
        Inkling2CertifiedHead.certifiedHeader + "\n" + """
        using namespace metal;
        #define IA static inline __attribute__((always_inline))
        #define SXX simd_shuffle_xor
        IA float ink2_rsgn(uint k) { return (((k*2654435761u)^(k>>3u))&1u)?-1.0f:1.0f; }
        IA float4 ink2_rsgn4(uint k) { return float4(ink2_rsgn(k),ink2_rsgn(k+1u),ink2_rsgn(k+2u),ink2_rsgn(k+3u)); }
        IA void ink2_fwht256(thread float (&v)[8], uint lane) {
        #define IBF(a,b) { float t=(a); (a)=t+(b); (b)=t-(b); }
        IBF(v[0],v[1]); IBF(v[2],v[3]); IBF(v[4],v[5]); IBF(v[6],v[7]);
        IBF(v[0],v[2]); IBF(v[1],v[3]); IBF(v[4],v[6]); IBF(v[5],v[7]);
        IBF(v[0],v[4]); IBF(v[1],v[5]); IBF(v[2],v[6]); IBF(v[3],v[7]);
        #undef IBF
        #pragma unroll
        for (ushort d=1u;d<=16u;d<<=1u) { bool hi=(lane&d)!=0u; for (int j=0;j<8;++j) { float o=SXX(v[j],d); v[j]=hi?(o-v[j]):(v[j]+o); } }
        for (int j=0;j<8;++j) v[j]*=0.0625f;
        }
        """ + "\n"

    private static func makeNaxStage1Header(signed: Bool) -> String {
        let lutDecl: String
        if signed {
            lutDecl = ""
        } else {
            let raw = Data(base64Encoded: Inkling2CertifiedHead.lut4DSS256Base64)!
            let lutEntries = raw.withUnsafeBytes { buf -> String in
                let p = buf.bindMemory(to: UInt64.self)
                return (0 ..< 256).map { String(format: "0x%016llxull", p[$0]) }.joined(separator: ",")
            }
            lutDecl = "static constant ulong INK2_4D_LUT[256] = { \(lutEntries) };\n"
        }
        let decoder = signed ? Inkling2CertifiedHead.naxSignedDecoder : Inkling2CertifiedHead.naxRegularDecoder
        return Inkling2CertifiedHead.certifiedHeader + "\n" + """
            using namespace metal;
            #define IA static inline __attribute__((always_inline))
            #define SXX simd_shuffle_xor
            \(lutDecl)\(decoder)
            """ + "\n"
    }

    /// Single-row FWHT-256 input transform + exact quarter norms + GPU-zeroed `tauBits[192]`.
    private static let prepNaxKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_prep_nax",
        inputNames: ["x", "wBar"],
        outputNames: ["xHalf", "xMeta", "tauBits"],
        source: """
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (tid < 192u) tauBits[tid] = 0u;
            threadgroup float tgX[K], smP[8], smW[8], smQ[8][5];
            threadgroup uint smB[8];
            const device uint4* row4 = (const device uint4*)x;
            const device float4* wb4 = (const device float4*)wBar;
            device half4* xhOut = (device half4*)xHalf;
            constexpr uint nb256 = uint(K) >> 8u;
            float pk = 0.0f, wbD = 0.0f;
            uint bad = 0u;
            for (uint b = sg; b < nb256; b += 8u) {
                const uint k8 = b * 32u + lane, k0 = k8 * 8u;
                float4 a0, a1;
                ink2_u4_bf16(row4[k8], a0, a1);
                if (any(isnan(a0)) || any(isinf(a0)) || any(fabs(a0) > 1e30f)
                    || any(isnan(a1)) || any(isinf(a1)) || any(fabs(a1) > 1e30f)) bad = 1u;
                wbD += dot(a0, wb4[k8 * 2u]) + dot(a1, wb4[k8 * 2u + 1u]);
                const float4 c0 = a0 * ink2_rsgn4(k0), c1 = a1 * ink2_rsgn4(k0 + 4u);
                float v[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                ink2_fwht256(v, lane);
                for (int j = 0; j < 8; ++j) { tgX[k0 + uint(j)] = v[j]; pk = max(pk, fabs(v[j])); }
            }
            pk = simd_max(pk); wbD = simd_sum(wbD); bad = simd_or(bad);
            if (lane == 0u) { smP[sg] = pk; smW[sg] = wbD; smB[sg] = bad; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float p = simd_max(lane < 8u ? smP[lane] : 0.0f);
                const float wS = simd_sum(lane < 8u ? smW[lane] : 0.0f);
                const uint b = simd_or(lane < 8u ? smB[lane] : 0u);
                if (lane == 0u) {
                    smP[0] = p; smW[0] = wS;
                    smB[0] = (b || !isfinite(wS) || !isfinite(p)) ? 1u : 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (smB[0] != 0u) {
                for (uint i = tid; i < uint(K / 4); i += 256u) xhOut[i] = half4(0.0h);
                if (tid < 8u) xMeta[tid] = (tid == 5u) ? 1.0f : ((tid == 6u) ? 0.0f : INFINITY);
                return;
            }
            const float peak = smP[0];
            float xSc = 1.0f, invSc = 1.0f;
            if (peak > 0.0f) { int ep = 0; frexp(peak, ep); xSc = ldexp(1.0f, ep - 6); invSc = ldexp(1.0f, 6 - ep); }
            float qss[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qe = 0.0f;
            constexpr uint q4 = uint(K) >> 4u;
            for (uint i = tid; i < uint(K / 4); i += 256u) {
                const float4 sf = float4(tgX[i * 4u], tgX[i * 4u + 1u], tgX[i * 4u + 2u], tgX[i * 4u + 3u]) * invSc;
                const half4 hf = half4(sf);
                xhOut[i] = hf;
                qss[min(3u, i / q4)] += dot(sf, sf);
                const float4 df = sf - float4(hf);
                qe += dot(df, df);
            }
            for (int q = 0; q < 4; ++q) { const float s = simd_sum(qss[q]); if (lane == 0u) smQ[sg][q] = s; }
            qe = simd_sum(qe);
            if (lane == 0u) smQ[sg][4] = qe;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < 5u) {
                float t = 0.0f;
                for (int s = 0; s < 8; ++s) t += smQ[s][lane];
                smQ[0][lane] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tss = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    tss += smQ[0][q];
                    const float nq = sqrt(smQ[0][q]) * xSc * 1.001f;
                    xMeta[uint(q)] = isfinite(nq) ? nq : INFINITY;
                }
                const float nt = sqrt(tss) * xSc * 1.002f;
                const float fe = sqrt(smQ[0][4]) * xSc * (4.0f * sqrt(float(K) * 0.25f) * 1.005f);
                xMeta[4u] = isfinite(nt) ? nt : INFINITY;
                xMeta[5u] = xSc;
                xMeta[6u] = smW[0];
                xMeta[7u] = isfinite(fe) ? fe : INFINITY;
            }
            """,
        header: prepNaxHeader)

    /// 3.00-bit `nax4dPack` SIMT Stage 1 (`-70 MB` DRAM read vs 4-bit `codes4`/`scales4`):
    /// emits certified ordered bf16 upper bounds `hi[N]` and 64-bucket proxy argmax seeds in `tauBits[64...]`.
    private static let stage1NaxBody = """
        const uint blk = threadgroup_position_in_grid.x, sgid = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        constexpr uint nblk = uint(K) >> 6u, vPad32 = (uint(N) + 31u) & ~31u, totalN32 = vPad32 >> 5u;
        const uint n32 = blk * uint(SG) + sgid, row0 = n32 * 32u;
        if (n32 >= totalN32) return;
        const uint k0 = (lane & 1u) | ((lane >> 2u) & 2u);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const device half4* x4 = (const device half4*)xHalf;
        const device uint4* rw = (const device uint4*)pack4d + ulong(n32) * (ulong(nblk) * 48ul);
        uint4 idx4 = rw[lane];
        uint2 sgn2 = ((const device uint2*)(rw + 32u))[lane];
        #pragma clang loop unroll(disable)
        for (uint g = 0u; g < nblk; ++g) {
            uint4 ni; uint2 ns;
            if (g + 1u < nblk) {
                const device uint4* nrg = rw + (g + 1u) * 48u;
                ni = nrg[lane];
                ns = ((const device uint2*)(nrg + 32u))[lane];
            }
            const uint gb = g * 16u + k0;
            #define S1T(W, S, OFF) { half4 h0, h1, h2, h3; ink2_u4d((W), (S), h0, h1, h2, h3); \
                const float4 xv = float4(x4[gb + (OFF)]); \
                const float4 f0 = float4(h0), f1 = float4(h1), f2 = float4(h2), f3 = float4(h3); \
                acc[0] = fma(f0.x, xv.x, fma(f0.y, xv.y, fma(f0.z, xv.z, fma(f0.w, xv.w, acc[0])))); \
                acc[1] = fma(f1.x, xv.x, fma(f1.y, xv.y, fma(f1.z, xv.z, fma(f1.w, xv.w, acc[1])))); \
                acc[2] = fma(f2.x, xv.x, fma(f2.y, xv.y, fma(f2.z, xv.z, fma(f2.w, xv.w, acc[2])))); \
                acc[3] = fma(f3.x, xv.x, fma(f3.y, xv.y, fma(f3.z, xv.z, fma(f3.w, xv.w, acc[3])))); }
            S1T(idx4.x, sgn2.x, 0u);
            S1T(idx4.y, sgn2.x >> 16u, 4u);
            S1T(idx4.z, sgn2.y, 8u);
            S1T(idx4.w, sgn2.y >> 16u, 12u);
            #undef S1T
            if (g + 1u < nblk) { idx4 = ni; sgn2 = ns; }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[t] += SXX(acc[t], 1u);
            acc[t] += SXX(acc[t], 8u);
        }
        const uint myT = lane >> 3u, myW = lane & 7u, ri = row0 + lane;
        const ushort srcLane = ushort(((myW & 3u) << 1u) | ((myW & 4u) << 2u));
        const float d0 = simd_shuffle(acc[0], srcLane);
        const float d1 = simd_shuffle(acc[1], srcLane);
        const float d2 = simd_shuffle(acc[2], srcLane);
        const float d3 = simd_shuffle(acc[3], srcLane);
        if (ri >= uint(N)) return;
        const float dotVal = (myT == 0u) ? d0 : ((myT == 1u) ? d1 : ((myT == 2u) ? d2 : d3));
        const float rsc = float(rowScale[ri]);
        const half4 rn = ((const device half4*)rnorm4)[ri];
        const bool rnOk = !any(isnan(rn)) && !any(isinf(rn));
        const float4 xq(xMeta[0], xMeta[1], xMeta[2], xMeta[3]);
        const float xN = xMeta[4], xS = xMeta[5], wb = xMeta[6], xf = xMeta[7];
        const float ai = fma(dotVal * xS, rsc, wb);
        const float err = (isfinite(xN) && rnOk) ? fma(xf, rsc, dot(float4(rn), xq)) : INFINITY;
        uint lb, hb;
        ink2_bound_bits(ai, err, isfinite(err) ? 1.0f : INFINITY, lb, hb);
        hi[ri] = ushort(ink2_bf16_to_ord(hb));
        const uint oa = ink2_float_to_ord(ai);
        if (oa != 0u) {
            const ulong pair = (ulong(oa) << 32) | ulong(ri);
            const uint b = ri & 63u;
            if (pair > reinterpret_cast<const device ulong*>(tauBits + 64)[b]) {
                atomic_max_explicit(
                    reinterpret_cast<device atomic_ulong*>(tauBits + 64) + b,
                    pair, memory_order_relaxed);
            }
        }
        """

    private static let stage1NaxRegKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_stage1_nax",
        inputNames: ["pack4d", "rowScale", "rnorm4", "xHalf", "xMeta", "tauBits"],
        outputNames: ["hi"],
        source: stage1NaxBody,
        header: makeNaxStage1Header(signed: false),
        mutableInputs: ["tauBits"])

    private static let stage1NaxSignedKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_stage1_nax_s12",
        inputNames: ["pack4d", "rowScale", "rnorm4", "xHalf", "xMeta", "tauBits"],
        outputNames: ["hi"],
        source: stage1NaxBody,
        header: makeNaxStage1Header(signed: true),
        mutableInputs: ["tauBits"])
}
