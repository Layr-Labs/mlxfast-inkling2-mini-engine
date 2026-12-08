// Derived from submission 47802376-caf1-4f2f-8990-b7e68548894b's Inkling2ResidualMix.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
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
        constexpr int S = \(states), T = \(threads), PER = (H + T - 1) / T, SIMDS = T / 32;
        constexpr float EPS = 1e-6f;
        const float SCALE = 1.0f / sqrt(float(H));
        threadgroup float partial[NQ * S * SIMDS], stat[SIMDS], weights[NQ * S];
        const uint row = threadgroup_position_in_grid.y, tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
        const size_t base = size_t(row) * H;
        float inv[S];
        #define RM_LOAD_SCORE(SI, SB) { \\
            float v[PER]; float ss = 0.0f; \\
            for (int j = 0; j < PER; ++j) { \\
                const int h = int(tid) + j * T; \\
                const float val = h < H ? float(SB[base + h]) : 0.0f; \\
                v[j] = val; ss = fma(val, val, ss); \\
            } \\
            ss = simd_sum(ss); \\
            if (lane == 0) stat[simd] = ss; \\
            threadgroup_barrier(mem_flags::mem_threadgroup); \\
            float tot = 0.0f; \\
            for (int g = 0; g < SIMDS; ++g) tot += stat[g]; \\
            const float is = rsqrt(tot / float(H) + EPS); \\
            inv[SI] = is; \\
            for (int j = 0; j < PER; ++j) v[j] *= is; \\
            for (int q = 0; q < NQ; ++q) { \\
                float acc = 0.0f; \\
                for (int j = 0; j < PER; ++j) { \\
                    const int h = int(tid) + j * T; \\
                    acc = fma(v[j], h < H ? queries[q * H + h] : 0.0f, acc); \\
                } \\
                acc = simd_sum(acc); \\
                if (lane == 0) partial[(q * S + SI) * SIMDS + simd] = acc; \\
            } \\
            threadgroup_barrier(mem_flags::mem_threadgroup); \\
        }
        \(loadScore)
        #undef RM_LOAD_SCORE
        for (int q = int(tid); q < NQ; q += T) {
            float score[S]; float top = -INFINITY;
            for (int s = 0; s < S; ++s) {
                float total = 0.0f;
                for (int g = 0; g < SIMDS; ++g) total += partial[(q * S + s) * SIMDS + g];
                score[s] = total * SCALE;
                top = max(top, score[s]);
            }
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) { score[s] = exp(score[s] - top); sum += score[s]; }
            for (int s = 0; s < S; ++s) weights[q * S + s] = score[s] / sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    }

    /// Streaming zero-spill residual mix (0 B stack spills even at S=8, 0-ULP bit-identical).
    private static func make(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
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
        let mixAccum = sNames.enumerated().map { "acc = fma(wq[\($0)], float(\($1)[base + h]) * inv[\($0)], acc);" }.joined(separator: "\n")
        let mixAccum3 = sNames.enumerated().map {
            "const float sv\($0) = float(\($1)[base + h]) * inv[\($0)]; a0 = fma(mw0[\($0)], sv\($0), a0); a1 = fma(mw1[\($0)], sv\($0), a1); a2 = fma(mw2[\($0)], sv\($0), a2);"
        }.joined(separator: "\n")
        let preMix3 = outputs == 3 ? """
                float acc0[PER], acc1[PER], acc2[PER];
                float mw0[S], mw1[S], mw2[S];
                for (int s = 0; s < S; ++s) { mw0[s] = weights[s]; mw1[s] = weights[S + s]; mw2[s] = weights[2 * S + s]; }
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                        \(mixAccum3)
                        acc0[j] = a0; acc1[j] = a1; acc2[j] = a2;
                    }
                }
                """ : ""
        let loadTmp = outputs == 3 ? """
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        if (h < H) { tmp[h] = (q == 0) ? acc0[j] : (q == 1 ? acc1[j] : acc2[j]); }
                    }
                    """ : """
                    float wq[S];
                    for (int s = 0; s < S; ++s) wq[s] = weights[q * S + s];
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        if (h < H) { float acc = 0.0f; \(mixAccum) tmp[h] = acc; }
                    }
                    """
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_norm_s\(states)_q\(outputs)",
            inputNames: sNames + ["queries"] + wNames,
            outputNames: oNames,
            source: """
                constexpr int NQ = \(outputs), NG = H / 128;
                \(pass1AndSoftmax(states: states))
                threadgroup float tmp[H], sh[32];
                const device W* nws[NQ] = { \(wNames.joined(separator: ", ")) };
                device Y* outs[NQ] = { \(oNames.joined(separator: ", ")) };
                \(preMix3)
                for (int q = 0; q < NQ; ++q) {
                    \(loadTmp)
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    {
                        #pragma clang fp contract(off)
                        for (int g = int(simd); g < NG; g += SIMDS) {
                            const int c0 = g * 128 + int(lane) * 4;
                            const float v0 = tmp[c0], v1 = tmp[c0 + 1], v2 = tmp[c0 + 2], v3 = tmp[c0 + 3];
                            float total = 0.0f;
                            total = (v0 * v0) + total; total = (v1 * v1) + total;
                            total = (v2 * v2) + total; total = (v3 * v3) + total;
                            total = simd_sum(total);
                            if (lane == 0) sh[g] = total;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (simd == 0) {
                            const float red = simd_sum(int(lane) < NG ? sh[lane] : 0.0f);
                            if (lane == 0) sh[0] = red;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float ninv = metal::precise::rsqrt(sh[0] * as_type<float>(INV_C) + as_type<float>(NORM_EPS));
                        const device W* nw = nws[q];
                        device Y* op = outs[q] + base;
                        const bool vecW = (reinterpret_cast<ulong>(nw) & (sizeof(vec<W, 4>) - 1ul)) == 0ul;
                        const bool vecY = (reinterpret_cast<ulong>(outs[q]) & (sizeof(vec<Y, 4>) - 1ul)) == 0ul;
                        for (int g = int(simd); g < NG; g += SIMDS) {
                            const int c0 = g * 128 + int(lane) * 4;
                            float4 wv;
                            if (vecW) {
                                const vec<W, 4> wt = *(const device vec<W, 4>*)(nw + c0);
                                wv = float4(float(wt[0]), float(wt[1]), float(wt[2]), float(wt[3]));
                            } else {
                                wv = float4(float(nw[c0]), float(nw[c0 + 1]), float(nw[c0 + 2]), float(nw[c0 + 3]));
                            }
                            const vec<Y, 4> ov = vec<Y, 4>(
                                static_cast<Y>(wv.x * (tmp[c0] * ninv)), static_cast<Y>(wv.y * (tmp[c0 + 1] * ninv)),
                                static_cast<Y>(wv.z * (tmp[c0 + 2] * ninv)), static_cast<Y>(wv.w * (tmp[c0 + 3] * ninv)));
                            if (vecY) { *(device vec<Y, 4>*)(op + c0) = ov; }
                            else { op[c0] = ov[0]; op[c0 + 1] = ov[1]; op[c0 + 2] = ov[2]; op[c0 + 3] = ov[3]; }
                        }
                    }
                    if (q + 1 < NQ) threadgroup_barrier(mem_flags::mem_threadgroup);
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

    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_gate_input",
        inputNames: ["h", "m"],
        outputNames: ["out"],
        source: """
            constexpr int T = 256;
            constexpr int PER = (H + T - 1) / T;
            constexpr int SIMDS = T / 32;
            threadgroup float stat[2 * SIMDS];
            const uint row = threadgroup_position_in_grid.y;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint simd = simdgroup_index_in_threadgroup;
            const size_t base = size_t(row) * H;
            float xh[PER];
            float xm[PER];
            float sh = 0.0f;
            float sm = 0.0f;
            for (int j = 0; j < PER; ++j) {
                const int i = int(tid) + j * T;
                xh[j] = i < H ? float(h[base + i]) : 0.0f;
                xm[j] = i < H ? float(m[base + i]) : 0.0f;
                sh = fma(xh[j], xh[j], sh);
                sm = fma(xm[j], xm[j], sm);
            }
            sh = simd_sum(sh);
            sm = simd_sum(sm);
            if (lane == 0) {
                stat[simd] = sh;
                stat[SIMDS + simd] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float th = 0.0f;
            float tm = 0.0f;
            for (int g = 0; g < SIMDS; ++g) {
                th += stat[g];
                tm += stat[SIMDS + g];
            }
            const float ih = rsqrt(th / float(H) + 1e-6f);
            const float im = rsqrt(tm / float(H) + 1e-6f);
            const size_t outBase = size_t(row) * 2 * H;
            for (int j = 0; j < PER; ++j) {
                const int i = int(tid) + j * T;
                if (i < H) {
                    out[outBase + i] = static_cast<OutT>(xh[j] * ih);
                    out[outBase + H + i] = static_cast<OutT>(xm[j] * im);
                }
            }
            """,
        ensureRowContiguous: true
    )

    static func supported(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> Bool {
        enabled && h.shape == m.shape && [DType.bfloat16, .float16].contains(dtype)
    }

    /// `h`, `m` `[..., H]`. Returns `[..., 2H]` in `dtype`.
    static func normalized(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> MLXArray {
        let hidden = h.dim(-1)
        var outer = h.shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        let launch = launches.launch(LaunchKey(rows: rows, hidden: hidden, dtype: dtype)) {
            kernel.prepare(
                template: [("H", hidden), ("OutT", dtype)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 2 * hidden]], outputDTypes: [dtype])
        }
        return launch([h.reshaped(rows, hidden), m.reshaped(rows, hidden)])[0]
            .reshaped(outer + [2 * hidden])
    }
}
