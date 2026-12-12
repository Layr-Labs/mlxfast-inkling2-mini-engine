// Certified-exact top-8 unembedding for single-row stepper prefill forwards.
// Preserves exact FP32 softcapped logits for every row at or above the true
// 8th-largest logit (and sets strictly pruned rows to -infinity), matching
// `Inkling2BytesProjection.prefillGemv` + `Inkling2Math.softcap` bit-for-bit
// on `CBv2SingleRowStepper.stepOutput`.
import Foundation
import MLX

enum Inkling2StepperTopK {
    /// `DARKBLOOM_INKLING2_STEPPER_TOPK=0` restores the full `prefillGemv` path.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STEPPER_TOPK"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_STEPPER_TOPK_NAX=1` enables the experimental NAX4D Stage-1 when `nax4dPack` is available.
    static let naxStage1Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STEPPER_TOPK_NAX"]?.lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }()

    private struct LaunchKey: Hashable {
        let kind: Int
        let n: Int
        let k: Int
        let flags: Int
    }

    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var table: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

        func launch(_ key: LaunchKey, make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = table[key] { return hit }
                let made = make()
                table[key] = made
                return made
            }
        }
    }

    private static let cache = LaunchCache()

    private static let simdMaxU64Header = """
        static inline __attribute__((always_inline)) ulong ink2_topk_simd_max_u64(ulong v) {
            #pragma unroll
            for (ushort d = 16u; d > 0u; d >>= 1u) {
                v = max(v, as_type<ulong>(simd_shuffle_xor(as_type<uint2>(v), d)));
            }
            return v;
        }
        """

    private static let sharedHeader = Inkling2CertifiedHead.certifiedHeader + """
        // Bit-identical 1-row FP32 dot product matching `Inkling2BytesRows.prefillGemvKernel`
        // (`N_ITER = K / 128`, 4-wide BF16 FMA per lane, `simd_shuffle_down` 16..1).
        template <int K>
        static inline __attribute__((always_inline)) float ink2_topk_gemv_row(
            const device bfloat* x, const device bfloat* wrow, uint lane
        ) {
            constexpr int N_ITER = K / 128;
            float a = 0.0f;
            #pragma clang loop unroll(disable)
            for (int i = 0; i < N_ITER; i++) {
                const uint col0 = uint(i) * 128u + lane * 4u;
                const uint2 x2 = *((const device uint2*)(x + col0));
                const float2 xv0 = float2(as_type<bfloat2>(x2.x));
                const float2 xv1 = float2(as_type<bfloat2>(x2.y));
                const uint2 w2 = *((const device uint2*)(wrow + col0));
                const bfloat2 w01 = as_type<bfloat2>(w2.x);
                const bfloat2 w23 = as_type<bfloat2>(w2.y);
                a = fma(float(w01.x), xv0.x, a);
                a = fma(float(w01.y), xv0.y, a);
                a = fma(float(w23.x), xv1.x, a);
                a = fma(float(w23.y), xv1.y, a);
            }
            #pragma unroll
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
                a += simd_shuffle_down(a, sn);
            }
            return a;
        }
        """ + "\n" + simdMaxU64Header

    private static func makeStage1NaxKernel(signed: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: signed ? "inkling2_stepper_topk_stage1_nax_s" : "inkling2_stepper_topk_stage1_nax",
            inputNames: ["pack4d", "rowScale", "rnorm4", "xHalf", "xMeta"],
            outputNames: ["hi", "tgTop8"],
            source: """
                constexpr int SG = 8;
                const uint blk = threadgroup_position_in_grid.x;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                constexpr uint nblk = uint(K) >> 6u;
                constexpr uint vPad32 = (uint(N) + 31u) & ~31u;
                constexpr uint totalN32 = vPad32 >> 5u;
                const uint n32 = blk * uint(SG) + sg;
                const uint row0 = n32 * 32u;
                const uint k0 = (lane & 1u) | ((lane >> 2u) & 2u);
                float acc[4][1];
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc[t][0] = 0.0f;
                if (n32 < totalN32) {
                    const device half4* x4 = (const device half4*)xHalf;
                    const device uint4* rw = (const device uint4*)pack4d + ulong(n32) * (ulong(nblk) * 48ul);
                    ink2_nax_s1_simt_kloop<1, 1, K>(rw, x4, k0, lane, acc);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        acc[t][0] += simd_shuffle_xor(acc[t][0], ushort(1u));
                        acc[t][0] += simd_shuffle_xor(acc[t][0], ushort(8u));
                    }
                }
                const uint myT = lane >> 3u, myW = lane & 7u, ri = row0 + lane;
                const ushort srcLane = ushort(((myW & 3u) << 1u) | ((myW & 4u) << 2u));
                const bool validRow = (n32 < totalN32) && (ri < uint(N));
                const float d0 = simd_shuffle(acc[0][0], srcLane);
                const float d1 = simd_shuffle(acc[1][0], srcLane);
                const float d2 = simd_shuffle(acc[2][0], srcLane);
                const float d3 = simd_shuffle(acc[3][0], srcLane);
                ulong myKey = 0ull;
                if (validRow) {
                    const float dotVal = (myT == 0u) ? d0 : ((myT == 1u) ? d1 : ((myT == 2u) ? d2 : d3));
                    const float4 xq(xMeta[0], xMeta[1], xMeta[2], xMeta[3]);
                    const float xN = xMeta[4], xS = xMeta[5], wb = xMeta[6], xf = xMeta[7];
                    const float rsc = float(rowScale[ri]);
                    const half4 rn = ((const device half4*)rnorm4)[ri];
                    const bool rnOk = !any(isnan(rn)) && !any(isinf(rn));
                    const float ai = fma(dotVal * xS, rsc, wb);
                    const float err = (isfinite(xN) && rnOk) ? fma(xf, rsc, dot(float4(rn), xq)) : INFINITY;
                    uint lb, hb;
                    ink2_bound_bits(ai, err, isfinite(err) ? 1.0f : INFINITY, lb, hb);
                    hi[ri] = ushort(ink2_bf16_to_ord(hb));
                    const uint oa = ink2_float_to_ord(ai);
                    if (oa != 0u) myKey = (ulong(oa) << 32) | ulong(0xFFFFFFFFu - ri);
                }
                threadgroup ulong sgTop[64];
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 8; k++) {
                    const ulong best = ink2_topk_simd_max_u64(myKey);
                    if (lane == 0u) sgTop[sg * 8u + uint(k)] = best;
                    if (myKey == best && best != 0ull) myKey = 0ull;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    ulong c0 = sgTop[lane];
                    ulong c1 = sgTop[lane + 32u];
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 8; k++) {
                        const ulong best = ink2_topk_simd_max_u64(max(c0, c1));
                        if (lane == 0u) tgTop8[blk * 8u + uint(k)] = best;
                        if (best != 0ull) {
                            if (c0 == best) c0 = 0ull;
                            else if (c1 == best) c1 = 0ull;
                        }
                    }
                }
                """,
            header: (signed ? Inkling2CertifiedHead.naxSignedStageHeader : Inkling2CertifiedHead.naxH256Header)
                + "\n" + simdMaxU64Header)
    }

    private static let stage1NaxKernel = makeStage1NaxKernel(signed: false)
    private static let stage1NaxSignedKernel = makeStage1NaxKernel(signed: true)

    /// Stage 1: 4-bit LM16 proxy GEMV (`BM = 8, TM = 4`), dense ordered-bf16 upper bounds `hi[N]`,
    /// and per-TG top-8 proxy candidate keys `tgTop8[numTGs * 8]`.
    private static let stage1Kernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_stage1",
        inputNames: ["codes", "scales", "meta", "x", "norm"],
        outputNames: ["hi", "tgTop8"],
        source: """
            constexpr int BM = 8, TM = 4;
            const uint tg = threadgroup_position_in_grid.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint base = (tg * uint(BM) + sg) * uint(TM);
            float acc[TM][1];
            #pragma unroll
            for (int t = 0; t < TM; t++) acc[t][0] = 0.0f;
            if (base < uint(N)) {
                ink2_lm16_kloop<1, TM, K, N, 1, true, WARPBLK>(codes, scales, x, base, lane, acc);
                #pragma unroll
                for (int t = 0; t < TM; t++) acc[t][0] = simd_sum(acc[t][0]);
            }
            threadgroup ulong tgKeys[32];
            if (lane == 0u) {
                const float hn = norm[0];
                const device float2* meta2 = (const device float2*)meta;
                ushort hOut[TM];
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    const uint ri = base + uint(t);
                    if (ri < uint(N)) {
                        const float2 mb = meta2[ri];
                        const float ai = acc[t][0] * mb.x;
                        uint lb, hb;
                        ink2_bound_bits(ai, mb.y, hn, lb, hb);
                        hOut[t] = ushort(ink2_bf16_to_ord(hb));
                        const uint oa = ink2_float_to_ord(ai);
                        tgKeys[sg * 4u + uint(t)] = (oa != 0u)
                            ? ((ulong(oa) << 32) | ulong(0xFFFFFFFFu - ri)) : 0ull;
                    } else {
                        hOut[t] = 0u;
                        tgKeys[sg * 4u + uint(t)] = 0ull;
                    }
                }
                if (base + 4u <= uint(N)) {
                    *((device ushort4*)(hi + base)) = ushort4(hOut[0], hOut[1], hOut[2], hOut[3]);
                } else {
                    #pragma unroll
                    for (int t = 0; t < TM; t++) {
                        if (base + uint(t) < uint(N)) hi[base + uint(t)] = hOut[t];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                ulong myKey = tgKeys[lane];
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ulong best = ink2_topk_simd_max_u64(myKey);
                    if (lane == 0u) tgTop8[tg * 8u + uint(k)] = best;
                    if (myKey == best && best != 0ull) myKey = 0ull;
                }
            }
            """,
        header: sharedHeader)

    /// Stage 1.5 (1 TG, 256 threads): global top-8 proxy seeds -> 8 parallel exact rows ->
    /// certified `tau0 = min_k exact(seed_k)` -> minimum surviving upper-bound key `minHb`.
    private static let seedKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_seed",
        inputNames: ["x", "w", "norm", "table", "upper", "tgTop8"],
        outputNames: ["state"],
        source: """
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const float hn = norm[0];
            if (!isfinite(hn)) {
                if (tid == 0u) {
                    state[0] = 0u; state[1] = 0x007Fu; state[2] = 1u; state[3] = 0u;
                }
                return;
            }
            ulong loc[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) loc[k] = 0ull;
            for (uint i = tid; i < uint(NTG8); i += 256u) {
                const ulong v = tgTop8[i];
                if (v > loc[7]) {
                    int pos = 7;
                    while (pos > 0 && v > loc[pos - 1]) {
                        loc[pos] = loc[pos - 1];
                        pos--;
                    }
                    loc[pos] = v;
                }
            }
            threadgroup ulong sgTop[64];
            {
                int ptr = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ulong cand = (ptr < 8) ? loc[ptr] : 0ull;
                    const ulong best = ink2_topk_simd_max_u64(cand);
                    if (lane == 0u) sgTop[sg * 8u + uint(k)] = best;
                    if (cand == best && best != 0ull) ptr++;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uint tgSeeds[8];
            threadgroup uint tgValid;
            if (sg == 0u) {
                ulong c0 = sgTop[lane];
                ulong c1 = sgTop[lane + 32u];
                uint validCount = 0u;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ulong m = max(c0, c1);
                    const ulong best = ink2_topk_simd_max_u64(m);
                    if (lane == 0u && best != 0ull) {
                        const uint ri = 0xFFFFFFFFu - uint(best & 0xFFFFFFFFull);
                        if (ri < uint(N)) {
                            tgSeeds[validCount] = ri;
                            validCount++;
                        }
                    }
                    if (best != 0ull) {
                        if (c0 == best) c0 = 0ull;
                        else if (c1 == best) c1 = 0ull;
                    }
                }
                if (lane == 0u) tgValid = validCount;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tgValid < 8u) {
                if (tid == 0u) {
                    state[0] = 0u; state[1] = 0x007Fu; state[2] = 1u; state[3] = 0u;
                }
                return;
            }
            // All 8 simdgroups evaluate the 8 seed rows in parallel with bit-exact prefillGemv math.
            threadgroup float tgExact[8];
            {
                const uint row = tgSeeds[sg];
                const float a = ink2_topk_gemv_row<K>(x, w + size_t(row) * K, lane);
                if (lane == 0u) {
                    tgExact[sg] = table[as_type<ushort>(static_cast<bfloat>(a))];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float tgTau;
            threadgroup uint tgFail;
            if (tid == 0u) {
                float tau = INFINITY;
                uint bad = 0u;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float fv = tgExact[k];
                    if (isnan(fv)) { bad = 1u; }
                    else { tau = min(tau, fv); }
                }
                tgTau = tau;
                tgFail = bad;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tgFail != 0u) {
                if (tid == 0u) {
                    state[0] = 0u; state[1] = 0x007Fu; state[2] = 1u; state[3] = 0u;
                }
                return;
            }
            const float tau0 = tgTau;
            threadgroup uint tgMin[8];
            const uint o0 = 0x007Fu + tid * 256u;
            const uint b = simd_min((o0 < 0xFF81u && upper[ink2_ord_to_bf16(o0)] >= tau0) ? tid : 256u);
            if (lane == 0u) tgMin[sg] = b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint mb = simd_min(lane < 8u ? tgMin[lane] : 256u);
                if (lane == 0u) tgMin[0] = mb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint b0 = tgMin[0];
            uint minHb = 0x007Fu;
            if (b0 != 0u) {
                const uint o1 = 0x007Fu + (b0 - 1u) * 256u + 1u + tid;
                const uint c = simd_min((o1 < 0xFF81u && upper[ink2_ord_to_bf16(o1)] >= tau0) ? o1 : 0xFF81u);
                if (lane == 0u) tgMin[sg] = c;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint mc = simd_min(lane < 8u ? tgMin[lane] : 0xFF81u);
                    if (lane == 0u) tgMin[0] = mc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                minHb = tgMin[0];
            }
            if (tid == 0u) {
                state[0] = 0u; state[1] = minHb; state[2] = 0u; state[3] = 0u;
            }
            """,
        header: sharedHeader)

    /// Stage 2 (64 TGs x 256t): fills `out[0..<N]` with `-INFINITY` and compacts every row with
    /// `hi[j] >= minHb` (or all rows on fallback) into `list[0..<state[0]]`.
    private static let compactKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_compact",
        inputNames: ["hi", "state"],
        outputNames: ["out", "list"],
        source: """
            const uint tg = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint minHb = state[1];
            const bool fallAll = (state[2] != 0u);
            device atomic_uint* cntA = reinterpret_cast<device atomic_uint*>(state);
            const uint n4 = (uint(N) + 3u) >> 2u;
            const uint stride = uint(TILEGROUPS) * 256u;
            for (uint i4 = tg * 256u + tid; i4 < n4; i4 += stride) {
                const uint base = i4 * 4u;
                uint m = 0u;
                if (base + 4u <= uint(N)) {
                    *((device float4*)(out + base)) = float4(-INFINITY);
                    const ushort4 h = *((const device ushort4*)(hi + base));
                    if (fallAll) {
                        m = 0xFu;
                    } else {
                        if (uint(h.x) >= minHb) m |= 1u;
                        if (uint(h.y) >= minHb) m |= 2u;
                        if (uint(h.z) >= minHb) m |= 4u;
                        if (uint(h.w) >= minHb) m |= 8u;
                    }
                } else {
                    for (uint k = 0u; k < 4u && base + k < uint(N); k++) {
                        out[base + k] = -INFINITY;
                        if (fallAll || uint(hi[base + k]) >= minHb) m |= (1u << k);
                    }
                }
                const uint myCnt = popcount(m);
                const uint ex = simd_prefix_exclusive_sum(myCnt);
                const uint sgTot = simd_sum(myCnt);
                uint sgBase = 0u;
                if (sgTot != 0u) {
                    if (lane == 0u) {
                        sgBase = atomic_fetch_add_explicit(cntA, sgTot, memory_order_relaxed);
                    }
                    sgBase = simd_broadcast_first(sgBase);
                    uint dst = sgBase + ex;
                    while (m != 0u) {
                        const uint bit = ctz(m);
                        list[dst++] = base + bit;
                        m &= m - 1u;
                    }
                }
            }
            """,
        header: sharedHeader,
        mutableInputs: ["state"])

    /// Stage 3 (256 TGs x 256t): exact `prefillGemv` + `softcapTable` for every listed survivor,
    /// overwriting `out[row]` in place.
    private static let exactKernel = MLXFast.metalKernel(
        name: "inkling2_stepper_topk_exact",
        inputNames: ["x", "w", "table", "list", "state", "out"],
        outputNames: ["done"],
        source: """
            const uint tg = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint count = state[0];
            const uint stride = uint(TILEGROUPS) * 8u;
            for (uint idx = tg * 8u + sg; idx < count; idx += stride) {
                const uint row = list[idx];
                const float a = ink2_topk_gemv_row<K>(x, w + size_t(row) * K, lane);
                if (lane == 0u) {
                    out[row] = table[as_type<ushort>(static_cast<bfloat>(a))];
                }
            }
            if (tg == 0u && tid == 0u) done[0] = count;
            """,
        header: sharedHeader,
        mutableInputs: ["out"])

    /// Computes certified top-8 softcapped FP32 logits for one BF16 hidden row `[1, K]` or `[1, 1, K]`.
    static func logits(_ hidden: MLXArray, head: Inkling2CertifiedHead) -> MLXArray? {
        guard enabled, hidden.dtype == .bfloat16, hidden.dim(-1) == head.columns else { return nil }
        let n = head.rows, k = head.columns
        guard n >= 32768, k >= 256, k % 256 == 0, hidden.size == k else { return nil }
        let x2d = hidden.ndim == 2 ? hidden : hidden.reshaped([1, k])
        let x1d = x2d.reshaped([k])
        let hi: MLXArray
        let tgTop8: MLXArray
        let norm: MLXArray
        let ntg8: Int
        let seedFlags: Int
        if naxStage1Enabled,
            let pack4d = head.nax4dPack, let rowSc = head.naxRowScale, let rn4 = head.naxRnorm4,
            let (xHalf, xMeta) = head.prepNaxSingleRow(x2d)
        {
            let vPad32 = (n + 31) & ~31
            let numBlks = (vPad32 + 255) / 256
            ntg8 = numBlks * 8
            seedFlags = 1
            let signed = head.naxPackedSigned
            let s1 = cache.launch(LaunchKey(kind: 5, n: n, k: k, flags: signed ? 1 : 0)) {
                (signed ? stage1NaxSignedKernel : stage1NaxKernel).prepare(
                    template: [("K", k), ("N", n)],
                    grid: (numBlks * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n], [ntg8]], outputDTypes: [.uint16, .uint64])
            }([pack4d, rowSc, rn4, xHalf, xMeta])
            hi = s1[0]; tgTop8 = s1[1]; norm = xMeta[0, 4 ..< 5]
        } else {
            norm = Inkling2CertifiedHead.upperNorm(x2d)
            let useWarpBlk = head.codes4WarpBlk != nil && head.scales4WarpBlk != nil
            let codes = head.codes4WarpBlk ?? head.codes4
            let scales = head.scales4WarpBlk ?? head.scales4
            let numTGs = (n + 31) / 32
            ntg8 = numTGs * 8
            seedFlags = 0
            let s1 = cache.launch(LaunchKey(kind: 1, n: n, k: k, flags: useWarpBlk ? 1 : 0)) {
                stage1Kernel.prepare(
                    template: [("K", k), ("N", n), ("WARPBLK", useWarpBlk)],
                    grid: (numTGs * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n], [ntg8]], outputDTypes: [.uint16, .uint64])
            }([codes, scales, head.rowMeta4, x2d, norm])
            hi = s1[0]; tgTop8 = s1[1]
        }

        let state = cache.launch(LaunchKey(kind: 2, n: n, k: k, flags: seedFlags)) {
            seedKernel.prepare(
                template: [("K", k), ("N", n), ("NTG8", ntg8)],
                grid: (256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[4]], outputDTypes: [.uint32])
        }([x1d, head.weight, norm, head.softcapTable, head.upperEnvelope, tgTop8])[0]

        let compTGs = 64
        let comp = cache.launch(LaunchKey(kind: 3, n: n, k: k, flags: compTGs)) {
            compactKernel.prepare(
                template: [("N", n), ("TILEGROUPS", compTGs)],
                grid: (compTGs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[n], [n]], outputDTypes: [.float32, .uint32])
        }([hi, state])
        let out = comp[0], list = comp[1]

        let exTGs = 256
        let done = cache.launch(LaunchKey(kind: 4, n: n, k: k, flags: exTGs)) {
            exactKernel.prepare(
                template: [("K", k), ("TILEGROUPS", exTGs)],
                grid: (exTGs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32])
        }([x1d, head.weight, head.softcapTable, list, state, out])[0]

        let synced = depends(input: out, dependencies: [done])
        return synced.reshaped(Array(hidden.shape.dropLast()) + [n])
    }

    /// Pre-compiles all four stepper top-k PSOs during `cbv2WarmCertifiedTokens`.
    static func warm(_ head: Inkling2CertifiedHead) {
        guard enabled, head.rows >= 32768, head.columns >= 256, head.columns % 256 == 0 else { return }
        let x = MLXRandom.normal([1, head.columns], key: MLXRandom.key(777)).asType(.bfloat16)
        if let out = logits(x, head: head) {
            eval(out)
        }
    }
}
