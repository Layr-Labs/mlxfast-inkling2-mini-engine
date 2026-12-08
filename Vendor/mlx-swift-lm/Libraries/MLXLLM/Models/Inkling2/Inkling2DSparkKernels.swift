// Fused Metal kernels for the Inkling 2 DSpark drafter:
// 1. Zero-copy multi-query MMA paged attention (`dspark_paged_attn`), reading
//    `PagedLayerCache` pages in place with optional device-side post-verify
//    speculated K/V + `accepted` mask (eliminates `row.snapshot()` and all KV
//    concatenations in both `draftBlock` and `speculateNextRound`).
// 2. Fused elementwise/norm/RoPE/SwiGLU/Markov-step kernels cutting ~416 MLX
//    ops per round down to ~60 ops.
import Foundation
import MLX
import MLXLMCommon

enum Inkling2DSparkKernels {
    /// `DARKBLOOM_INKLING2_DSPARK_KERNELS=0` disables all fused DSpark kernels.
    nonisolated(unsafe) static var enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_KERNELS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    /// Per-request attention workspace for multi-partition `dspark_paged_attn`
    /// (`numParts > 1`). Owned by `Inkling2DSparkDrafter.PagedState` so separate
    /// requests/engines never share counters or scratch.
    final class AttentionWorkspace {
        var counters: MLXArray?
        var states: MLXArray?
        private var smallCounters: MLXArray?
        private var smallStates: MLXArray?

        func dummyBuffers() -> (MLXArray, MLXArray) {
            if let c = smallCounters, let s = smallStates { return (c, s) }
            let c = MLXArray([UInt32](repeating: 0, count: 8))
            let s = MLXArray([Float](repeating: 0, count: 8))
            eval(c, s)
            smallCounters = c
            smallStates = s
            return (c, s)
        }

        func buffers(kvHeads: Int, maxParts: Int, maxPairs: Int, headDim: Int) -> (MLXArray, MLXArray) {
            let needCounters = max(8, kvHeads)
            let needStates = max(8, kvHeads * maxParts * maxPairs * (headDim + 2))
            if let c = counters, c.size >= needCounters, let s = states, s.size >= needStates {
                return (c, s)
            }
            let c = MLXArray([UInt32](repeating: 0, count: needCounters))
            let s = MLXArray.zeros([needStates], dtype: .float32)
            eval(c)
            counters = c
            states = s
            return (c, s)
        }

        func release() {
            counters = nil
            states = nil
            smallCounters = nil
            smallStates = nil
        }
    }

    private struct LaunchKey: Hashable {
        var kernel: Int
        var dtype: DType
        var weightType: DType = .float32
        var a: Int = 0
        var b: Int = 0
        var c: Int = 0
        var d: Int = 0
        var e: Int = 0
    }

    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count > 2048 { cache.removeAll() }
                let built = make()
                cache[key] = built
                return built
            }
        }
    }

    private final class Constants: @unchecked Sendable {
        private let lock = NSLock()
        private var dummyBF16 = MLXArray.zeros([8], dtype: .bfloat16)
        private var dummyFP16 = MLXArray.zeros([8], dtype: .float16)
        private var dummyI32 = MLXArray([Int32](repeating: 0, count: 8))
        private var dummyU32 = MLXArray([UInt32](repeating: 0, count: 8))
        private var dummyF32 = MLXArray([Float](repeating: 0, count: 8))
        private var voffs: [[Int64]: MLXArray] = [:]
        private var i32Params: [[Int32]: MLXArray] = [:]
        private var initialized = false

        private func ensureInitialized() {
            if !initialized {
                eval(dummyBF16, dummyFP16, dummyI32, dummyU32, dummyF32)
                initialized = true
            }
        }

        func dummy(_ dtype: DType) -> MLXArray {
            lock.withLock {
                ensureInitialized()
                switch dtype {
                case .bfloat16: return dummyBF16
                case .float16: return dummyFP16
                case .int32: return dummyI32
                case .uint32: return dummyU32
                default: return dummyF32
                }
            }
        }

        func voff(_ values: [Int64]) -> MLXArray {
            let padded = values + Array(repeating: Int64(0), count: max(0, 8 - values.count))
            return lock.withLock {
                if let hit = voffs[padded] { return hit }
                if voffs.count > 256 { voffs.removeAll() }
                let a = MLXArray(padded)
                eval(a)
                voffs[padded] = a
                return a
            }
        }

        func params(_ values: [Int32]) -> MLXArray {
            let padded = values + Array(repeating: Int32(0), count: max(0, 8 - values.count))
            return lock.withLock {
                if let hit = i32Params[padded] { return hit }
                if i32Params.count > 1024 { i32Params.removeAll() }
                let a = MLXArray(padded)
                eval(a)
                i32Params[padded] = a
                return a
            }
        }
    }

    private static let launches = LaunchCache()
    private static let constants = Constants()

    // MARK: - 1. Zero-Copy Multi-Query MMA Paged Attention

    private static let pagedAttnHeader = #"""
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        namespace dspark {

        typedef simdgroup_matrix<float, 8, 8> frag;

        inline short2 frag_coord(uint lane) {
            const short qid = lane / 4;
            const short row = (qid & 4) + ((lane / 2) % 4);
            const short col = (qid & 2) * 2 + (lane % 2) * 2;
            return short2(col, row);
        }

        inline void set_frag(thread frag& f, float a, float b) {
            f.thread_elements()[0] = a;
            f.thread_elements()[1] = b;
        }

        template <typename T>
        struct SlabPages {
            const device T* k;
            const device T* v;
            size_t page_elements;
            const device T* key_page(int entry) const { return k + (size_t)entry * page_elements; }
            const device T* value_page(int entry) const { return v + (size_t)entry * page_elements; }
        };

        template <typename T, int NS>
        struct SegmentPages {
            const device T* segs[NS];
            const device int64_t* voff;
            size_t page_elements;
            const device T* segment(int k) const {
                const device T* p = segs[0];
                _Pragma("clang loop unroll(full)")
                for (int i = 1; i < NS; i++) p = (k == i) ? segs[i] : p;
                return p;
            }
            const device T* key_page(int entry) const {
                const int b = min(entry >> 24, NS - 1);
                return segment(b) + (size_t)(entry & 0xFFFFFF) * page_elements;
            }
            const device T* value_page(int entry) const {
                const int b = min(entry >> 24, NS - 1);
                return segment(b) + (size_t)(entry & 0xFFFFFF) * page_elements + voff[b];
            }
        };

        template <typename T, int S, int D, int RS, int THREADS>
        inline void stage_context_page(
            int kp0, int ctxStart, int ctxEnd,
            const device T* kpage, const device T* vpage,
            threadgroup T* ks, threadgroup T* vs, int tid)
        {
            constexpr int N = S * D / 4;
            constexpr int ITERS = (N + THREADS - 1) / THREADS;
            vec<T, 4> kv[ITERS];
            vec<T, 4> vv[ITERS];
            _Pragma("clang loop unroll(full)")
            for (int it = 0; it < ITERS; it++) {
                const int idx = tid + it * THREADS;
                const int t = idx / (D / 4);
                const int col = (idx % (D / 4)) * 4;
                const int pos = kp0 + t;
                if (idx < N && pos >= ctxStart && pos < ctxEnd) {
                    kv[it] = *reinterpret_cast<const device vec<T, 4>*>(kpage + t * D + col);
                    vv[it] = *reinterpret_cast<const device vec<T, 4>*>(vpage + t * D + col);
                } else {
                    kv[it] = vec<T, 4>(0);
                    vv[it] = vec<T, 4>(0);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int it = 0; it < ITERS; it++) {
                const int idx = tid + it * THREADS;
                if (idx >= N) continue;
                const int t = idx / (D / 4);
                const int col = (idx % (D / 4)) * 4;
                *reinterpret_cast<threadgroup vec<T, 4>*>(ks + t * RS + col) = kv[it];
                *reinterpret_cast<threadgroup vec<T, 4>*>(vs + t * RS + col) = vv[it];
            }
        }

        // Cooperatively stage `specN` (head-major [KVH, specN, D], valid for t <= acceptedVal)
        // followed by `block` (token-major [block, KVH, D]) into a single 16-key tile.
        template <typename T, int S, int D, int RS, int THREADS>
        inline void stage_ephemeral_tile(
            int specN, int acceptedVal, int block, int kvh, int KVH,
            const device T* specK, const device T* specV,
            const device T* bk, const device T* bv,
            threadgroup T* ks, threadgroup T* vs, int tid)
        {
            constexpr int N = S * D / 4;
            constexpr int ITERS = (N + THREADS - 1) / THREADS;
            vec<T, 4> kv[ITERS];
            vec<T, 4> vv[ITERS];
            _Pragma("clang loop unroll(full)")
            for (int it = 0; it < ITERS; it++) {
                const int idx = tid + it * THREADS;
                const int t = idx / (D / 4);
                const int col = (idx % (D / 4)) * 4;
                if (idx < N && t < specN && t <= acceptedVal) {
                    const size_t src = ((size_t)kvh * specN + t) * D + col;
                    kv[it] = *reinterpret_cast<const device vec<T, 4>*>(specK + src);
                    vv[it] = *reinterpret_cast<const device vec<T, 4>*>(specV + src);
                } else if (idx < N && t >= specN && t < specN + block) {
                    const size_t src = ((size_t)(t - specN) * KVH + kvh) * D + col;
                    kv[it] = *reinterpret_cast<const device vec<T, 4>*>(bk + src);
                    vv[it] = *reinterpret_cast<const device vec<T, 4>*>(bv + src);
                } else {
                    kv[it] = vec<T, 4>(0);
                    vv[it] = vec<T, 4>(0);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int it = 0; it < ITERS; it++) {
                const int idx = tid + it * THREADS;
                if (idx >= N) continue;
                const int t = idx / (D / 4);
                const int col = (idx % (D / 4)) * 4;
                *reinterpret_cast<threadgroup vec<T, 4>*>(ks + t * RS + col) = kv[it];
                *reinterpret_cast<threadgroup vec<T, 4>*>(vs + t * RS + col) = vv[it];
            }
        }

        // Update one 8-row (query, head) simdgroup block against staged 16-key tile.
        // Key `k` is valid iff bit `k` of `validMask` is 1 (uniform across all rows).
        template <int NF, int RS, typename T>
        inline void tile_update_16(
            thread const frag* q, thread frag* o, thread float& m, thread float& l,
            threadgroup const T* ks, threadgroup const T* vs,
            uint validMask, uint lane)
        {
            if (validMask == 0u) return;
            const short2 fc = frag_coord(lane);
            frag s[2];
            s[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            s[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const int dim = c * 8 + fc.y;
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    const int j = t * 8 + fc.x;
                    frag kt;
                    set_frag(kt, float(ks[j * RS + dim]), float(ks[(j + 1) * RS + dim]));
                    simdgroup_multiply_accumulate(s[t], q[c], kt, s[t]);
                }
            }
            float sv[2][2];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 2; t++) {
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 2; e++) {
                    const int k = t * 8 + fc.x + e;
                    const bool ok = ((validMask >> uint(k)) & 1u) != 0u;
                    sv[t][e] = ok ? s[t].thread_elements()[e] : -INFINITY;
                }
            }
            float tmax = max(max(sv[0][0], sv[0][1]), max(sv[1][0], sv[1][1]));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            if (tmax == -INFINITY) return;
            const float mn = max(m, tmax);
            const float corr = (l > 0.0f) ? exp2(m - mn) : 0.0f;
            frag pf[2];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 2; t++) {
                set_frag(pf[t], exp2(sv[t][0] - mn), exp2(sv[t][1] - mn));
            }
            float ps = (pf[0].thread_elements()[0] + pf[0].thread_elements()[1])
                     + (pf[1].thread_elements()[0] + pf[1].thread_elements()[1]);
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(8));
            l = fma(l, corr, ps);
            m = mn;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                o[c].thread_elements()[0] *= corr;
                o[c].thread_elements()[1] *= corr;
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 2; t++) {
                    frag vf;
                    const auto vv = *reinterpret_cast<threadgroup const vec<T, 2>*>(
                        vs + (t * 8 + fc.y) * RS + c * 8 + fc.x);
                    set_frag(vf, float(vv.x), float(vv.y));
                    simdgroup_multiply_accumulate(o[c], pf[t], vf, o[c]);
                }
            }
        }

        }
        
        """#

    private static func makePagedAttnKernel(ns: Int) -> MLXFast.MLXFastKernel {
        let storageInputs: [String]
        let pagesDecl: String
        if ns == 0 {
            storageInputs = ["slabK", "slabV"]
            pagesDecl = "const dspark::SlabPages<T> pages{slabK, slabV, (size_t)KVH * 16 * D};"
        } else {
            let segNames = (0 ..< ns).map { "s\($0)" }
            storageInputs = ["voff"] + segNames
            let list = segNames.joined(separator: ", ")
            pagesDecl = "const dspark::SegmentPages<T, \(ns)> pages{{\(list)}, voff, (size_t)KVH * 16 * D};"
        }
        let source = """
            constexpr int NF = D / 8;
            constexpr int RS = D + 4;
            constexpr int THREADS = 32 * NB;
            \(pagesDecl)
            const int kvh = int(threadgroup_position_in_grid.x);
            const int z = int(threadgroup_position_in_grid.y);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint tid = thread_index_in_threadgroup;
            const int ctxStart = params[0] + (wfence[0] & 0);
            const int ctxEnd = params[1];
            const int tlen = params[2];
            const int totalPages = params[3];
            const int numParts = params[4];
            const float scaleLog2e = as_type<float>(params[5]);
            const int specN = params[6];
            const int acceptedVal = specN > 0 ? int(accepted[0]) : -1;

            const short2 fc = dspark::frag_coord(lane);
            const int pair = int(sg) * 8 + int(fc.y);
            const bool present = pair < NQ * GQA;
            const int qi = present ? (pair / GQA) : 0;
            const int qh = present ? (kvh * GQA + pair % GQA) : 0;
            dspark::frag q_reg[NF];
            dspark::frag o_reg[NF];
            const device T* qrow = q + (size_t)(qi * QH + qh) * D;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < NF; c++) {
                const int d = c * 8 + int(fc.x);
                dspark::set_frag(
                    q_reg[c],
                    present ? float(qrow[d]) * scaleLog2e : 0.0f,
                    present ? float(qrow[d + 1]) * scaleLog2e : 0.0f);
                o_reg[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            float m = -FLT_MAX;
            float l = 0.0f;

            threadgroup T ks[16 * RS];
            threadgroup T vs[16 * RS];
            const int firstPageIdx = ctxStart / 16;
            const int pStart = (z * totalPages) / numParts;
            const int pEnd = ((z + 1) * totalPages) / numParts;
            const size_t headOff = (size_t)kvh * 16 * D;
            for (int pg = pStart; pg < pEnd; pg++) {
                const int lp = firstPageIdx + pg;
                const int kp0 = lp * 16;
                const int entry = tables[lp % tlen];
                if (pg > pStart) threadgroup_barrier(mem_flags::mem_threadgroup);
                dspark::stage_context_page<T, 16, D, RS, THREADS>(
                    kp0, ctxStart, ctxEnd,
                    pages.key_page(entry) + headOff,
                    pages.value_page(entry) + headOff,
                    ks, vs, int(tid));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int vLo = max(0, ctxStart - kp0);
                const int vHi = min(16, ctxEnd - kp0);
                uint vmask = 0u;
                if (vHi > vLo) {
                    vmask = ((1u << uint(vHi - vLo)) - 1u) << uint(vLo);
                }
                dspark::tile_update_16<NF, RS, T>(q_reg, o_reg, m, l, ks, vs, vmask, lane);
            }
            if (z == numParts - 1) {
                if (pEnd > pStart) threadgroup_barrier(mem_flags::mem_threadgroup);
                dspark::stage_ephemeral_tile<T, 16, D, RS, THREADS>(
                    specN, acceptedVal, BLOCK, kvh, KVH,
                    specK, specV, bk, bv, ks, vs, int(tid));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint emask = 0u;
                const int specValid = specN > 0 ? min(specN, acceptedVal + 1) : 0;
                if (specValid > 0) {
                    emask |= (1u << uint(specValid)) - 1u;
                }
                emask |= ((1u << uint(BLOCK)) - 1u) << uint(specN);
                dspark::tile_update_16<NF, RS, T>(q_reg, o_reg, m, l, ks, vs, emask, lane);
            }
            if constexpr (FUSED_PARTS == 1) {
                if (present) {
                    const float invL = 1.0f / l;
                    device T* orow = out + (size_t)(qi * QH + qh) * D;
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        const int d = c * 8 + int(fc.x);
                        orow[d] = static_cast<T>(o_reg[c].thread_elements()[0] * invL);
                        orow[d + 1] = static_cast<T>(o_reg[c].thread_elements()[1] * invL);
                    }
                }
            } else {
                constexpr int PAIRS = NQ * GQA;
                device atomic_float* slots =
                    reinterpret_cast<device atomic_float*>(work)
                    + (size_t)kvh * PAIRS * numParts * (D + 2);
                if (present) {
                    device atomic_float* slot = slots + ((size_t)pair * numParts + z) * (D + 2);
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < NF; c++) {
                        const int d = c * 8 + int(fc.x);
                        atomic_store_explicit(slot + d, o_reg[c].thread_elements()[0], memory_order_relaxed);
                        atomic_store_explicit(slot + d + 1, o_reg[c].thread_elements()[1], memory_order_relaxed);
                    }
                    if (fc.x == 0) {
                        atomic_store_explicit(slot + D, m, memory_order_relaxed);
                        atomic_store_explicit(slot + D + 1, l, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                threadgroup uint arrival;
                device atomic_uint* ctr = reinterpret_cast<device atomic_uint*>(counters);
                if (tid == 0) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    arrival = atomic_fetch_add_explicit(ctr + kvh, 1u, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (arrival != uint(numParts - 1)) return;
                if (tid == 0) {
                    atomic_store_explicit(ctr + kvh, 0u, memory_order_relaxed);
                }
                constexpr int EPT = D / 32;
                for (int p = int(sg); p < PAIRS; p += NB) {
                    float m_acc = -FLT_MAX;
                    float l_acc = 0.0f;
                    float o_acc[EPT];
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < EPT; e++) o_acc[e] = 0.0f;
                    for (int pz = 0; pz < numParts; pz++) {
                        device atomic_float* slot = slots + ((size_t)p * numParts + pz) * (D + 2);
                        const float lz = atomic_load_explicit(slot + D + 1, memory_order_relaxed);
                        if (lz == 0.0f) continue;
                        const float mz = atomic_load_explicit(slot + D, memory_order_relaxed);
                        const float mn = max(m_acc, mz);
                        const float c_old = (l_acc > 0.0f) ? exp2(m_acc - mn) : 0.0f;
                        const float c_new = exp2(mz - mn);
                        l_acc = fma(l_acc, c_old, lz * c_new);
                        m_acc = mn;
                        _Pragma("clang loop unroll(full)")
                        for (int e = 0; e < EPT; e++) {
                            const float oz = atomic_load_explicit(slot + int(lane) * EPT + e, memory_order_relaxed);
                            o_acc[e] = fma(o_acc[e], c_old, oz * c_new);
                        }
                    }
                    const int oi = p / GQA;
                    const int oh = kvh * GQA + p % GQA;
                    const float invL = 1.0f / l_acc;
                    device T* orow = out + (size_t)(oi * QH + oh) * D;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < EPT; e++) {
                        orow[int(lane) * EPT + e] = static_cast<T>(o_acc[e] * invL);
                    }
                }
            }
            """
        return MLXFast.metalKernel(
            name: "inkling2_dspark_paged_attn_ns\(ns)",
            inputNames: [
                "q", "bk", "bv", "specK", "specV", "accepted", "tables", "params", "wfence",
            ] + storageInputs + ["counters", "work"],
            outputNames: ["out"],
            source: source,
            header: pagedAttnHeader,
            mutableInputs: ["counters", "work"])
    }

    private static let pagedAttnSlab = makePagedAttnKernel(ns: 0)
    private static let pagedAttnSeg2 = makePagedAttnKernel(ns: 2)
    private static let pagedAttnSeg4 = makePagedAttnKernel(ns: 4)
    private static let pagedAttnSeg8 = makePagedAttnKernel(ns: 8)
    private static let pagedAttnSeg16 = makePagedAttnKernel(ns: 16)

    /// Zero-copy multi-query MMA paged attention for DSpark (`B = 1`).
    /// Inputs: `q [nq, qh, d]`, `bk [block, kvh, d]`, `bv [block, kvh, d]` (token-major).
    /// Optional `spec`: `(keys: [1, kvh, specN, d], values: [1, kvh, specN, d], accepted: [1] int32)`
    /// for post-verify speculation.
    /// Output: `[1, nq, qh * d]` ready for `oProj`.
    static func pagedAttention(
        q: MLXArray, blockK: MLXArray, blockV: MLXArray,
        pages: CBv2ModelAttentionPages,
        spec: (keys: MLXArray, values: MLXArray, accepted: MLXArray)?,
        workspace: AttentionWorkspace,
        scale: Float
    ) -> MLXArray? {
        guard active, pages.rows.count == 1 else { return nil }
        let dtype = q.dtype
        guard dtype == .bfloat16 || dtype == .float16,
            q.ndim == 3, blockK.ndim == 3, blockV.ndim == 3
        else { return nil }
        let (nq, qh, d) = (q.dim(0), q.dim(1), q.dim(2))
        let (block, kvh) = (blockK.dim(0), blockK.dim(1))
        let specN = spec?.keys.dim(2) ?? 0
        guard d % 32 == 0, d >= 32, qh % kvh == 0, block > 0, specN + block <= 16 else {
            return nil
        }
        let gqa = qh / kvh
        let pairs = nq * gqa
        let nb = (pairs + 7) / 8
        let threads = 32 * nb
        guard threads <= 256 else { return nil }

        let row = pages.rows[0]
        let ctxEnd = row.queryStart
        let ctxStart = pages.window.map { max(row.base, ctxEnd - $0) } ?? row.base
        let totalCtxPages = ctxEnd > ctxStart ? ((ctxEnd - 1) / 16 - ctxStart / 16 + 1) : 0
        let numParts = min(16, max(1, (totalCtxPages + 7) / 8))
        let fusedParts = numParts > 1 ? 2 : 1
        let scaleLog2e = scale * 1.4426950408889634
        let params = constants.params([
            Int32(ctxStart), Int32(ctxEnd), Int32(row.tableLength),
            Int32(totalCtxPages), Int32(numParts),
            Int32(bitPattern: scaleLog2e.bitPattern), Int32(specN), 0,
        ])

        let kernel: MLXFast.MLXFastKernel
        let nsClass: Int
        let storageArrays: [MLXArray]
        switch pages.storage {
        case .slab(let k, let v):
            kernel = pagedAttnSlab
            nsClass = 0
            storageArrays = [k, v]
        case .segments(let segs):
            guard !segs.isEmpty, segs.count <= 16 else { return nil }
            nsClass = segs.count <= 2 ? 2 : segs.count <= 4 ? 4 : segs.count <= 8 ? 8 : 16
            switch nsClass {
            case 2: kernel = pagedAttnSeg2
            case 4: kernel = pagedAttnSeg4
            case 8: kernel = pagedAttnSeg8
            default: kernel = pagedAttnSeg16
            }
            let paddedSegs = (0 ..< nsClass).map { $0 < segs.count ? segs[$0] : segs[0] }
            let voff = constants.voff(paddedSegs.map { Int64($0.size / 2) })
            storageArrays = [voff] + paddedSegs
        case .segmentBuckets:
            return nil
        }

        let (counters, work): (MLXArray, MLXArray)
        if numParts > 1 {
            (counters, work) = workspace.buffers(
                kvHeads: kvh, maxParts: 16, maxPairs: max(pairs, 8 * gqa), headDim: d)
        } else {
            (counters, work) = workspace.dummyBuffers()
        }

        let dummyT = constants.dummy(dtype)
        let specK = spec?.keys ?? dummyT
        let specV = spec?.values ?? dummyT
        let accepted = spec?.accepted.reshaped([1]).asType(.int32) ?? constants.dummy(.int32)[0 ..< 1]

        let key = LaunchKey(
            kernel: 100 + nsClass, dtype: dtype,
            a: d * 100 + qh, b: kvh * 100 + nq, c: block * 100 + nb,
            d: fusedParts * 100 + numParts)
        let launch = launches.launch(key) {
            kernel.prepare(
                template: [
                    ("T", dtype), ("D", d), ("QH", qh), ("KVH", kvh), ("GQA", gqa),
                    ("NQ", nq), ("BLOCK", block), ("NB", nb), ("FUSED_PARTS", fusedParts),
                ],
                grid: (kvh * threads, numParts, 1),
                threadGroup: (threads, 1, 1),
                outputShapes: [[1, nq, qh * d]],
                outputDTypes: [dtype])
        }
        return launch(
            [q, blockK, blockV, specK, specV, accepted, pages.tables, params, pages.writeFence]
                + storageArrays + [counters, work])[0]
    }

    // MARK: - 2. Fused Elementwise / Norm / RoPE / SwiGLU / Markov Kernels

    private static let mixFeaturesRMSKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_features_rms",
        inputNames: ["features", "fuseAlpha", "weight"],
        outputNames: ["out"],
        source: """
            const int r = int(threadgroup_position_in_grid.x);
            const int tid = int(thread_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);
            float alpha[F];
            for (int t = 0; t < F; t++) alpha[t] = fuseAlpha[ROW * F + t];
            constexpr int EPT = (H + 255) / 256;
            float vals[EPT];
            float ss = 0.0f;
            const device T* rowBase = features + (size_t)r * F * H;
            for (int k = 0; k < EPT; k++) {
                const int col = tid + k * 256;
                if (col < H) {
                    float acc = float(rowBase[col]) * alpha[0];
                    for (int t = 1; t < F; t++) {
                        acc = acc + float(rowBase[(size_t)t * H + col]) * alpha[t];
                    }
                    vals[k] = acc;
                    ss = fma(acc, acc, ss);
                }
            }
            ss = simd_sum(ss);
            threadgroup float red[8];
            if (lane == 0) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int s = 0; s < 8; s++) total += red[s];
            const float inv = metal::precise::rsqrt(total / float(H) + as_type<float>(uint(EPS_BITS)));
            device T* dst = out + (size_t)r * H;
            for (int k = 0; k < EPT; k++) {
                const int col = tid + k * 256;
                if (col < H) {
                    dst[col] = static_cast<T>(vals[k] * inv * float(weight[col]));
                }
            }
            """)

    static func mixFeaturesRMS(
        _ features: MLXArray, fuseAlpha: MLXArray, row: Int, weight: MLXArray,
        featureCount: Int, hiddenSize: Int, eps: Float, dtype: DType
    ) -> MLXArray? {
        guard active, features.ndim == 2, features.dtype == dtype,
            dtype == .bfloat16 || dtype == .float16,
            featureCount <= 8, hiddenSize > 0
        else { return nil }
        let n = features.dim(0)
        guard n > 0 else { return nil }
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let key = LaunchKey(
            kernel: 201, dtype: dtype, weightType: weight.dtype,
            a: hiddenSize, b: featureCount * 100 + row, c: n, d: epsBits)
        let launch = launches.launch(key) {
            mixFeaturesRMSKernel.prepare(
                template: [
                    ("T", dtype), ("WT", weight.dtype), ("F", featureCount),
                    ("H", hiddenSize), ("ROW", row), ("EPS_BITS", epsBits),
                ],
                grid: (n * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[n, hiddenSize]], outputDTypes: [dtype])
        }
        return launch([features, fuseAlpha, weight])[0]
    }

    private static let initBlockNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_init_block_norm",
        inputNames: ["anchor", "maskEmbed", "weight"],
        outputNames: ["normed", "residual"],
        source: """
            const int r = int(threadgroup_position_in_grid.x);
            const int tid = int(thread_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);
            const int b = r / BLOCK;
            const int pos = r % BLOCK;
            const device T* src = (pos == 0) ? (anchor + (size_t)b * H) : maskEmbed;
            constexpr int EPT = (H + 255) / 256;
            float vals[EPT];
            float ss = 0.0f;
            device T* rdst = residual + (size_t)r * H;
            for (int k = 0; k < EPT; k++) {
                const int col = tid + k * 256;
                if (col < H) {
                    const T x = src[col];
                    rdst[col] = x;
                    const float xf = float(x);
                    vals[k] = xf;
                    ss = fma(xf, xf, ss);
                }
            }
            ss = simd_sum(ss);
            threadgroup float red[8];
            if (lane == 0) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int s = 0; s < 8; s++) total += red[s];
            const float inv = metal::precise::rsqrt(total / float(H) + as_type<float>(uint(EPS_BITS)));
            device T* ndst = normed + (size_t)r * H;
            for (int k = 0; k < EPT; k++) {
                const int col = tid + k * 256;
                if (col < H) {
                    ndst[col] = static_cast<T>(vals[k] * inv * float(weight[col]));
                }
            }
            """)

    static func initBlockNorm(
        anchors: MLXArray, maskEmbedding: MLXArray, weight: MLXArray,
        block: Int, eps: Float, dtype: DType
    ) -> (h: MLXArray, residual: MLXArray)? {
        guard active, anchors.ndim == 2, dtype == .bfloat16 || dtype == .float16 else {
            return nil
        }
        let batch = anchors.dim(0)
        let h = anchors.dim(1)
        let aT = anchors.dtype == dtype ? anchors : anchors.asType(dtype)
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let key = LaunchKey(
            kernel: 202, dtype: dtype, weightType: weight.dtype,
            a: h, b: block, c: batch, d: epsBits)
        let launch = launches.launch(key) {
            initBlockNormKernel.prepare(
                template: [
                    ("T", dtype), ("WT", weight.dtype), ("H", h), ("BLOCK", block),
                    ("EPS_BITS", epsBits),
                ],
                grid: (batch * block * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[batch, block, h], [batch, block, h]], outputDTypes: [dtype, dtype])
        }
        let out = launch([aT, maskEmbedding, weight])
        return (out[0], out[1])
    }

    private static let addNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_norm",
        inputNames: ["x", "residual", "weight"],
        outputNames: ["normed", "sumOut"],
        source: """
            const int r = int(threadgroup_position_in_grid.x);
            const int tid = int(thread_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);
            constexpr int EPT = (H + 255) / 256;
            float vals[EPT];
            float ss = 0.0f;
            const device T* xp = x + (size_t)r * H;
            const device T* rp = residual + (size_t)r * H;
            device T* sp = sumOut + (size_t)r * H;
            for (int k = 0; k < EPT; k++) {
                const int col = tid + k * 256;
                if (col < H) {
                    const float s = float(rp[col]) + float(xp[col]);
                    if constexpr (WRITE_SUM) {
                        sp[col] = static_cast<T>(s);
                    }
                    vals[k] = s;
                    ss = fma(s, s, ss);
                }
            }
            ss = simd_sum(ss);
            threadgroup float red[8];
            if (lane == 0) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (int s = 0; s < 8; s++) total += red[s];
            const float inv = metal::precise::rsqrt(total / float(H) + as_type<float>(uint(EPS_BITS)));
            device T* np = normed + (size_t)r * H;
            for (int k = 0; k < EPT; k++) {
                const int col = tid + k * 256;
                if (col < H) {
                    np[col] = static_cast<T>(vals[k] * inv * float(weight[col]));
                }
            }
            """)

    static func addNorm(
        _ x: MLXArray, _ residual: MLXArray, weight: MLXArray, eps: Float, dtype: DType,
        writeSum: Bool = true
    ) -> (MLXArray, MLXArray)? {
        guard active, x.shape == residual.shape, x.ndim == 3,
            x.dtype == dtype, residual.dtype == dtype,
            dtype == .bfloat16 || dtype == .float16
        else { return nil }
        let (b, l, h) = (x.dim(0), x.dim(1), x.dim(2))
        let rows = b * l
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let key = LaunchKey(
            kernel: 203, dtype: dtype, weightType: weight.dtype,
            a: h, b: rows, c: writeSum ? 1 : 0, d: epsBits, e: b)
        let launch = launches.launch(key) {
            addNormKernel.prepare(
                template: [
                    ("T", dtype), ("WT", weight.dtype), ("H", h), ("EPS_BITS", epsBits),
                    ("WRITE_SUM", writeSum),
                ],
                grid: (rows * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[b, l, h], writeSum ? [b, l, h] : [1, 1, 1]],
                outputDTypes: [dtype, dtype])
        }
        let out = launch([x, residual, weight])
        return (out[0], out[1])
    }

    private static let qkNormRopeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_qk_norm_rope",
        inputNames: ["qIn", "kIn", "qW", "kW", "ropeFreqs", "posParams", "devPos"],
        outputNames: ["qOut", "kOut"],
        source: """
            const int tg = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_index_in_simdgroup);
            const bool isQ = tg < (NQ * QH);
            const int idx = isQ ? tg : (tg - NQ * QH);
            const int tok = idx / (isQ ? QH : KVH);
            const int basePos = USE_DEV_POS ? int(devPos[0]) : posParams[1];
            const int pos = basePos + (isQ ? posParams[0] : 0) + tok;
            const device T* src = (isQ ? qIn : kIn) + (size_t)idx * D;
            const device WT* w = isQ ? qW : kW;
            device T* dst = (isQ ? qOut : kOut) + (size_t)idx * D;
            constexpr int HALF = D / 2;
            constexpr int PAIRS = HALF / 32;
            float lo[PAIRS];
            float hi[PAIRS];
            float ss = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                lo[p] = float(src[j]);
                hi[p] = float(src[j + HALF]);
                ss = fma(lo[p], lo[p], fma(hi[p], hi[p], ss));
            }
            const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + as_type<float>(uint(EPS_BITS)));
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                const float x0 = float(static_cast<T>(lo[p] * inv * float(w[j])));
                const float x1 = float(static_cast<T>(hi[p] * inv * float(w[j + HALF])));
                const float theta = float(pos) / ropeFreqs[j];
                const float c = cos(theta);
                const float s = sin(theta);
                dst[j] = static_cast<T>(x0 * c - x1 * s);
                dst[j + HALF] = static_cast<T>(x0 * s + x1 * c);
            }
            """)

    /// Fuses Q RMSNorm + RoPE and K RMSNorm + RoPE into ONE launch outputting
    /// token-major `[nq, qh, d]` and `[block, kvh, d]` directly for `pagedAttention`.
    static func qkNormRope(
        qIn: MLXArray, kIn: MLXArray, qW: MLXArray, kW: MLXArray,
        ropeFreqs: MLXArray, qShift: Int, hostBasePos: Int, devicePos: MLXArray?,
        nq: Int, block: Int, qh: Int, kvh: Int, headDim: Int, eps: Float, dtype: DType
    ) -> (q: MLXArray, k: MLXArray)? {
        guard active, dtype == .bfloat16 || dtype == .float16,
            headDim % 64 == 0, qW.dtype == kW.dtype
        else { return nil }
        let useDev = devicePos != nil
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let posParams = constants.params([Int32(qShift), Int32(hostBasePos), 0, 0, 0, 0, 0, 0])
        let devPos = devicePos?.reshaped(-1).asType(.int32) ?? constants.dummy(.int32)
        let totalHeads = nq * qh + block * kvh
        let key = LaunchKey(
            kernel: 204, dtype: dtype, weightType: qW.dtype,
            a: headDim * 100 + qh, b: kvh * 100 + nq, c: block * 10 + (useDev ? 1 : 0),
            d: epsBits)
        let launch = launches.launch(key) {
            qkNormRopeKernel.prepare(
                template: [
                    ("T", dtype), ("WT", qW.dtype), ("D", headDim), ("QH", qh), ("KVH", kvh),
                    ("NQ", nq), ("EPS_BITS", epsBits), ("USE_DEV_POS", useDev),
                ],
                grid: (totalHeads * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[nq, qh, headDim], [block, kvh, headDim]],
                outputDTypes: [dtype, dtype])
        }
        let out = launch([qIn, kIn, qW, kW, ropeFreqs, posParams, devPos])
        return (out[0], out[1])
    }

    private static let kNormRopeTransposeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_k_norm_rope_transpose",
        inputNames: ["kIn", "kW", "ropeFreqs", "posParams"],
        outputNames: ["kOut"],
        source: """
            const int tg = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_index_in_simdgroup);
            const int tok = tg / KVH;
            const int h = tg % KVH;
            const int pos = posParams[0] + tok;
            const device T* src = kIn + (size_t)tg * D;
            device T* dst = kOut + ((size_t)h * N + tok) * D;
            constexpr int HALF = D / 2;
            constexpr int PAIRS = HALF / 32;
            float lo[PAIRS];
            float hi[PAIRS];
            float ss = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                lo[p] = float(src[j]);
                hi[p] = float(src[j + HALF]);
                ss = fma(lo[p], lo[p], fma(hi[p], hi[p], ss));
            }
            const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + as_type<float>(uint(EPS_BITS)));
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                const float x0 = float(static_cast<T>(lo[p] * inv * float(kW[j])));
                const float x1 = float(static_cast<T>(hi[p] * inv * float(kW[j + HALF])));
                const float theta = float(pos) / ropeFreqs[j];
                const float c = cos(theta);
                const float s = sin(theta);
                dst[j] = static_cast<T>(x0 * c - x1 * s);
                dst[j + HALF] = static_cast<T>(x0 * s + x1 * c);
            }
            """)

    /// Fuses `kNormContext + RoPE + transpose` for `contextKV` -> `[1, kvh, n, d]`.
    static func kNormRopeTranspose(
        kIn: MLXArray, kW: MLXArray, ropeFreqs: MLXArray,
        start: Int, n: Int, kvh: Int, headDim: Int, eps: Float, dtype: DType
    ) -> MLXArray? {
        guard active, dtype == .bfloat16 || dtype == .float16, headDim % 64 == 0, n > 0 else {
            return nil
        }
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let posParams = constants.params([Int32(start), 0, 0, 0, 0, 0, 0, 0])
        let key = LaunchKey(
            kernel: 205, dtype: dtype, weightType: kW.dtype,
            a: headDim * 100 + kvh, b: n, c: epsBits)
        let launch = launches.launch(key) {
            kNormRopeTransposeKernel.prepare(
                template: [
                    ("T", dtype), ("WT", kW.dtype), ("D", headDim), ("KVH", kvh),
                    ("N", n), ("EPS_BITS", epsBits),
                ],
                grid: (n * kvh * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, kvh, n, headDim]], outputDTypes: [dtype])
        }
        return launch([kIn, kW, ropeFreqs, posParams])[0]
    }

    private static let qkvPackedNormRopeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_qkv_packed_norm_rope",
        inputNames: ["qkv", "qW", "kW", "ropeFreqs", "posParams", "devPos"],
        outputNames: ["qOut", "kOut", "vOut"],
        source: """
            const int tg = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_index_in_simdgroup);
            constexpr int Q_TGS = BLOCK * QH;
            constexpr int K_TGS = BLOCK * KVH;
            constexpr int ROW_STRIDE = (QH + 2 * KVH) * D;
            constexpr int HALF = D / 2;
            constexpr int PAIRS = HALF / 32;
            if (tg >= Q_TGS + K_TGS) {
                const int idx = tg - Q_TGS - K_TGS;
                const int tok = idx / KVH;
                const int h = idx - tok * KVH;
                const device T* src = qkv + (size_t)tok * ROW_STRIDE + (QH + KVH + h) * D;
                device T* dst = vOut + (size_t)idx * D;
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < PAIRS; p++) {
                    const int j = lane + p * 32;
                    dst[j] = src[j];
                    dst[j + HALF] = src[j + HALF];
                }
                return;
            }
            const bool isQ = tg < Q_TGS;
            const int idx = isQ ? tg : (tg - Q_TGS);
            const int nh = isQ ? QH : KVH;
            const int tok = idx / nh;
            const int h = idx - tok * nh;
            const int basePos = USE_DEV_POS ? int(devPos[0]) : posParams[1];
            const int pos = basePos + tok;
            const device T* src = qkv + (size_t)tok * ROW_STRIDE + (isQ ? h : (QH + h)) * D;
            const device WT* w = isQ ? qW : kW;
            device T* dst = (isQ ? qOut : kOut) + (size_t)idx * D;
            float lo[PAIRS];
            float hi[PAIRS];
            float ss = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                lo[p] = float(src[j]);
                hi[p] = float(src[j + HALF]);
                ss = fma(lo[p], lo[p], fma(hi[p], hi[p], ss));
            }
            const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + as_type<float>(uint(EPS_BITS)));
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                const float x0 = float(static_cast<T>(lo[p] * inv * float(w[j])));
                const float x1 = float(static_cast<T>(hi[p] * inv * float(w[j + HALF])));
                const float theta = float(pos) / ropeFreqs[j];
                const float c = cos(theta);
                const float s = sin(theta);
                dst[j] = static_cast<T>(x0 * c - x1 * s);
                dst[j + HALF] = static_cast<T>(x0 * s + x1 * c);
            }
            """)

    /// Fused split + Q/K RMSNorm + RoPE + V copy from packed `[1, block, (qh + 2*kvh)*d]`.
    static func qkvPackedNormRope(
        qkv: MLXArray, qW: MLXArray, kW: MLXArray,
        ropeFreqs: MLXArray, hostBasePos: Int, devicePos: MLXArray?,
        block: Int, qh: Int, kvh: Int, headDim: Int, eps: Float, dtype: DType
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
        guard active, dtype == .bfloat16 || dtype == .float16,
            headDim % 64 == 0, qW.dtype == kW.dtype
        else { return nil }
        let useDev = devicePos != nil
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let posParams = constants.params([Int32(0), Int32(hostBasePos), 0, 0, 0, 0, 0, 0])
        let devPos = devicePos?.reshaped(-1).asType(.int32) ?? constants.dummy(.int32)
        let totalHeads = block * (qh + 2 * kvh)
        let key = LaunchKey(
            kernel: 208, dtype: dtype, weightType: qW.dtype,
            a: headDim * 100 + qh, b: kvh * 100 + block, c: useDev ? 1 : 0, d: epsBits)
        let launch = launches.launch(key) {
            qkvPackedNormRopeKernel.prepare(
                template: [
                    ("T", dtype), ("WT", qW.dtype), ("D", headDim), ("QH", qh), ("KVH", kvh),
                    ("BLOCK", block), ("EPS_BITS", epsBits), ("USE_DEV_POS", useDev),
                ],
                grid: (totalHeads * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[block, qh, headDim], [block, kvh, headDim], [block, kvh, headDim]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let out = launch([qkv, qW, kW, ropeFreqs, posParams, devPos])
        return (out[0], out[1], out[2])
    }

    private static let qAndKvPackedNormRopeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q_kv_packed_norm_rope",
        inputNames: ["qIn", "kvIn", "qW", "kW", "ropeFreqs", "posParams", "devPos"],
        outputNames: ["qOut", "kOut", "vOut"],
        source: """
            const int tg = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_index_in_simdgroup);
            constexpr int Q_TGS = NQ * QH;
            constexpr int K_TGS = BLOCK * KVH;
            constexpr int KV_STRIDE = 2 * KVH * D;
            constexpr int HALF = D / 2;
            constexpr int PAIRS = HALF / 32;
            if (tg >= Q_TGS + K_TGS) {
                const int idx = tg - Q_TGS - K_TGS;
                const int tok = idx / KVH;
                const int h = idx - tok * KVH;
                const device T* src = kvIn + (size_t)tok * KV_STRIDE + (KVH + h) * D;
                device T* dst = vOut + (size_t)idx * D;
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < PAIRS; p++) {
                    const int j = lane + p * 32;
                    dst[j] = src[j];
                    dst[j + HALF] = src[j + HALF];
                }
                return;
            }
            const bool isQ = tg < Q_TGS;
            const int idx = isQ ? tg : (tg - Q_TGS);
            const int nh = isQ ? QH : KVH;
            const int tok = idx / nh;
            const int h = idx - tok * nh;
            const int basePos = USE_DEV_POS ? int(devPos[0]) : posParams[1];
            const int pos = basePos + (isQ ? posParams[0] : 0) + tok;
            const device T* src = isQ
                ? (qIn + (size_t)idx * D)
                : (kvIn + (size_t)tok * KV_STRIDE + h * D);
            const device WT* w = isQ ? qW : kW;
            device T* dst = (isQ ? qOut : kOut) + (size_t)idx * D;
            float lo[PAIRS];
            float hi[PAIRS];
            float ss = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                lo[p] = float(src[j]);
                hi[p] = float(src[j + HALF]);
                ss = fma(lo[p], lo[p], fma(hi[p], hi[p], ss));
            }
            const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + as_type<float>(uint(EPS_BITS)));
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                const float x0 = float(static_cast<T>(lo[p] * inv * float(w[j])));
                const float x1 = float(static_cast<T>(hi[p] * inv * float(w[j + HALF])));
                const float theta = float(pos) / ropeFreqs[j];
                const float c = cos(theta);
                const float s = sin(theta);
                dst[j] = static_cast<T>(x0 * c - x1 * s);
                dst[j + HALF] = static_cast<T>(x0 * s + x1 * c);
            }
            """)

    /// Fused partial-layer Q norm+RoPE and packed `[1, block, 2*kvh*d]` K norm+RoPE + V split.
    static func qAndKvPackedNormRope(
        qIn: MLXArray, kvIn: MLXArray, qW: MLXArray, kW: MLXArray,
        ropeFreqs: MLXArray, qShift: Int, hostBasePos: Int, devicePos: MLXArray?,
        nq: Int, block: Int, qh: Int, kvh: Int, headDim: Int, eps: Float, dtype: DType
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
        guard active, dtype == .bfloat16 || dtype == .float16,
            headDim % 64 == 0, qW.dtype == kW.dtype
        else { return nil }
        let useDev = devicePos != nil
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let posParams = constants.params([Int32(qShift), Int32(hostBasePos), 0, 0, 0, 0, 0, 0])
        let devPos = devicePos?.reshaped(-1).asType(.int32) ?? constants.dummy(.int32)
        let totalHeads = nq * qh + 2 * block * kvh
        let key = LaunchKey(
            kernel: 209, dtype: dtype, weightType: qW.dtype,
            a: headDim * 100 + qh, b: kvh * 100 + nq, c: block * 10 + (useDev ? 1 : 0),
            d: epsBits)
        let launch = launches.launch(key) {
            qAndKvPackedNormRopeKernel.prepare(
                template: [
                    ("T", dtype), ("WT", qW.dtype), ("D", headDim), ("QH", qh), ("KVH", kvh),
                    ("NQ", nq), ("BLOCK", block), ("EPS_BITS", epsBits), ("USE_DEV_POS", useDev),
                ],
                grid: (totalHeads * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[nq, qh, headDim], [block, kvh, headDim], [block, kvh, headDim]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let out = launch([qIn, kvIn, qW, kW, ropeFreqs, posParams, devPos])
        return (out[0], out[1], out[2])
    }

    private static let kvContextPackedNormRopeTransposeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_kv_ctx_packed_norm_rope_t",
        inputNames: ["kvIn", "kW", "ropeFreqs", "posParams"],
        outputNames: ["kOut", "vOut"],
        source: """
            const int tg = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_index_in_simdgroup);
            const int tok = tg / KVH;
            const int h = tg - tok * KVH;
            const int pos = posParams[0] + tok;
            constexpr int KV_STRIDE = 2 * KVH * D;
            constexpr int HALF = D / 2;
            constexpr int PAIRS = HALF / 32;
            const device T* kSrc = kvIn + (size_t)tok * KV_STRIDE + h * D;
            const device T* vSrc = kSrc + KVH * D;
            const size_t dstOff = ((size_t)h * N + tok) * D;
            device T* kDst = kOut + dstOff;
            device T* vDst = vOut + dstOff;
            float lo[PAIRS];
            float hi[PAIRS];
            float ss = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                lo[p] = float(kSrc[j]);
                hi[p] = float(kSrc[j + HALF]);
                ss = fma(lo[p], lo[p], fma(hi[p], hi[p], ss));
                vDst[j] = vSrc[j];
                vDst[j + HALF] = vSrc[j + HALF];
            }
            const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + as_type<float>(uint(EPS_BITS)));
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PAIRS; p++) {
                const int j = lane + p * 32;
                const float x0 = float(static_cast<T>(lo[p] * inv * float(kW[j])));
                const float x1 = float(static_cast<T>(hi[p] * inv * float(kW[j + HALF])));
                const float theta = float(pos) / ropeFreqs[j];
                const float c = cos(theta);
                const float s = sin(theta);
                kDst[j] = static_cast<T>(x0 * c - x1 * s);
                kDst[j + HALF] = static_cast<T>(x0 * s + x1 * c);
            }
            """)

    /// Fuses context K RMSNorm+RoPE+transpose AND context V transpose from packed `[n, 2*kvh*d]`.
    static func kvContextPackedNormRopeTranspose(
        kvIn: MLXArray, kW: MLXArray, ropeFreqs: MLXArray,
        start: Int, n: Int, kvh: Int, headDim: Int, eps: Float, dtype: DType
    ) -> (keys: MLXArray, values: MLXArray)? {
        guard active, dtype == .bfloat16 || dtype == .float16, headDim % 64 == 0, n > 0 else {
            return nil
        }
        let epsBits = Int(Int32(bitPattern: eps.bitPattern))
        let posParams = constants.params([Int32(start), 0, 0, 0, 0, 0, 0, 0])
        let key = LaunchKey(
            kernel: 210, dtype: dtype, weightType: kW.dtype,
            a: headDim * 100 + kvh, b: n, c: epsBits)
        let launch = launches.launch(key) {
            kvContextPackedNormRopeTransposeKernel.prepare(
                template: [
                    ("T", dtype), ("WT", kW.dtype), ("D", headDim), ("KVH", kvh),
                    ("N", n), ("EPS_BITS", epsBits),
                ],
                grid: (n * kvh * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, kvh, n, headDim], [1, kvh, n, headDim]],
                outputDTypes: [dtype, dtype])
        }
        let out = launch([kvIn, kW, ropeFreqs, posParams])
        return (out[0], out[1])
    }

    private static let swigluPackedKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_swiglu_packed",
        inputNames: ["gateUp"],
        outputNames: ["out"],
        source: """
            const size_t gid = size_t(thread_position_in_grid.x) * 4;
            if (gid >= size_t(TOTAL)) return;
            const size_t row = gid / size_t(I);
            const size_t col = gid - row * size_t(I);
            const size_t base = row * size_t(2 * I) + col;
            const vec<T, 4> g = *reinterpret_cast<const device vec<T, 4>*>(gateUp + base);
            const vec<T, 4> u = *reinterpret_cast<const device vec<T, 4>*>(gateUp + base + size_t(I));
            vec<T, 4> o;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; i++) {
                const float gf = float(g[i]);
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
                const float sig = gf < 0.0f ? y : 1.0f - y;
                o[i] = static_cast<T>(gf * sig * float(u[i]));
            }
            *reinterpret_cast<device vec<T, 4>*>(out + gid) = o;
            """)

    static func swigluPacked(_ gateUp: MLXArray) -> MLXArray? {
        let last = gateUp.dim(-1)
        let inter = last / 2
        guard active, gateUp.dtype == .bfloat16 || gateUp.dtype == .float16,
            last == 2 * inter, inter % 4 == 0, inter > 0, gateUp.size > 0
        else { return nil }
        let rows = gateUp.size / last
        let total = rows * inter
        let vecs = total / 4
        var outShape = gateUp.shape
        outShape[outShape.count - 1] = inter
        let key = LaunchKey(kernel: 211, dtype: gateUp.dtype, a: rows, b: inter)
        let launch = launches.launch(key) {
            swigluPackedKernel.prepare(
                template: [("T", gateUp.dtype), ("TOTAL", total), ("I", inter)],
                grid: ((vecs + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[total]], outputDTypes: [gateUp.dtype])
        }
        return launch([gateUp.reshaped(rows, last)])[0].reshaped(outShape)
    }

    private static let swigluKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_swiglu",
        inputNames: ["gate", "up"],
        outputNames: ["out"],
        source: """
            const size_t gid = size_t(thread_position_in_grid.x) * 4;
            if (gid >= size_t(TOTAL)) return;
            const vec<T, 4> g = *reinterpret_cast<const device vec<T, 4>*>(gate + gid);
            const vec<T, 4> u = *reinterpret_cast<const device vec<T, 4>*>(up + gid);
            vec<T, 4> o;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; i++) {
                const float gf = float(g[i]);
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
                const float sig = gf < 0.0f ? y : 1.0f - y;
                o[i] = static_cast<T>(gf * sig * float(u[i]));
            }
            *reinterpret_cast<device vec<T, 4>*>(out + gid) = o;
            """)

    static func swiglu(_ gate: MLXArray, _ up: MLXArray) -> MLXArray? {
        guard active, gate.shape == up.shape, gate.dtype == up.dtype,
            gate.dtype == .bfloat16 || gate.dtype == .float16,
            gate.size % 4 == 0, gate.size > 0
        else { return nil }
        let total = gate.size
        let vecs = total / 4
        let key = LaunchKey(kernel: 206, dtype: gate.dtype, a: total)
        let launch = launches.launch(key) {
            swigluKernel.prepare(
                template: [("T", gate.dtype), ("TOTAL", total)],
                grid: ((vecs + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[total]], outputDTypes: [gate.dtype])
        }
        return launch([gate.reshaped(total), up.reshaped(total)])[0].reshaped(gate.shape)
    }

    private static let markovStepKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_step",
        inputNames: ["state", "previous", "context", "w1", "rnnW"],
        outputNames: ["nextState", "latent"],
        source: """
            const int b = int(threadgroup_position_in_grid.y);
            const int tid = int(thread_index_in_threadgroup);
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int c = int(threadgroup_position_in_grid.x) * 4 + sg;
            threadgroup float inp[2 * R];
            const int tok = previous[b];
            for (int i = tid; i < R; i += 128) {
                inp[i] = float(state[(size_t)b * R + i]);
                inp[R + i] = float(w1[(size_t)tok * R + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c >= R) return;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            const device WT* r0 = rnnW + (size_t)c * (2 * R);
            const device WT* r1 = rnnW + (size_t)(R + c) * (2 * R);
            const device WT* r2 = rnnW + (size_t)(2 * R + c) * (2 * R);
            for (int k = lane; k < 2 * R; k += 32) {
                const float x = inp[k];
                acc0 = fma(x, float(r0[k]), acc0);
                acc1 = fma(x, float(r1[k]), acc1);
                acc2 = fma(x, float(r2[k]), acc2);
            }
            const device float* ctx = context + (size_t)b * (3 * R);
            const float rg = simd_sum(acc0) + ctx[c];
            const float rc = simd_sum(acc1) + ctx[R + c];
            const float ro = simd_sum(acc2) + ctx[2 * R + c];
            if (lane == 0) {
                const float g_in = float(static_cast<T>(rg));
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g_in)));
                const T gate = static_cast<T>(g_in < 0.0f ? y : 1.0f - y);
                const T cand = static_cast<T>(metal::precise::tanh(float(static_cast<T>(rc))));
                const T outv = static_cast<T>(metal::precise::tanh(float(static_cast<T>(ro))));
                const T sold = state[(size_t)b * R + c];
                nextState[(size_t)b * R + c] = static_cast<T>(
                    float(gate) * float(sold) + (1.0f - float(gate)) * float(cand));
                latent[(size_t)b * R + c] = outv;
            }
            """)

    static func markovStep(
        state: MLXArray, previous: MLXArray, context: MLXArray,
        w1: MLXArray, rnnW: MLXArray, rank: Int, dtype: DType
    ) -> (state: MLXArray, latent: MLXArray)? {
        guard active, state.ndim == 2, state.dim(1) == rank, state.dtype == dtype,
            w1.dtype == dtype, context.dtype == .float32,
            dtype == .bfloat16 || dtype == .float16,
            rank % 32 == 0, rank <= 1024
        else { return nil }
        let batch = state.dim(0)
        let prevI32 = previous.reshaped(batch).asType(.int32)
        let groups = (rank + 3) / 4
        let key = LaunchKey(
            kernel: 207, dtype: dtype, weightType: rnnW.dtype, a: rank, b: batch)
        let launch = launches.launch(key) {
            markovStepKernel.prepare(
                template: [("T", dtype), ("WT", rnnW.dtype), ("R", rank)],
                grid: (groups * 128, batch, 1), threadGroup: (128, 1, 1),
                outputShapes: [[batch, rank], [batch, rank]], outputDTypes: [dtype, dtype])
        }
        let out = launch([state, prevI32, context, w1, rnnW])
        return (out[0], out[1])
    }
}
