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

    /// Test hook: overrides `mixNormed` fusion for the current task.
    @TaskLocal static var mixNormedOverride: Bool? = nil
    static var mixNormedActive: Bool { mixNormedOverride ?? true }

    private final class Kernels: @unchecked Sendable {
        let lock = NSLock()
        var byStates: [Int: MLXFast.MLXFastKernel] = [:]
        var normedByStates: [Int: MLXFast.MLXFastKernel] = [:]
        var gateInByStates: [Int: MLXFast.MLXFastKernel] = [:]
        func kernel(states: Int) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = byStates[states] { return k }
                let k = Inkling2ResidualMix.make(states: states)
                byStates[states] = k
                return k
            }
        }
        func normedKernel(states: Int) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = normedByStates[states] { return k }
                let k = Inkling2ResidualMix.makeNormed(states: states)
                normedByStates[states] = k
                return k
            }
        }
        func gateInKernel(states: Int) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = gateInByStates[states] { return k }
                let k = Inkling2ResidualMix.makeGateInput(states: states)
                gateInByStates[states] = k
                return k
            }
        }
    }
    private static let kernels = Kernels()

    private static func make(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        let load = names.enumerated().map { i, name in
            "x[\(i)][j] = float(\(name)[base + h]);"
        }.joined(separator: "\n                    ")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_s\(states)",
            inputNames: names + ["queries"],
            outputNames: ["out"],
            source: """
                constexpr int S = \(states);
                constexpr int T = \(threads);
                constexpr int PER = (H + T - 1) / T;
                constexpr int SIMDS = T / 32;
                constexpr float EPS = 1e-6f;
                const float SCALE = 1.0f / sqrt(float(H));
                threadgroup float partial[NQ * S * SIMDS];
                threadgroup float stat[S * SIMDS];
                threadgroup float weights[NQ * S];
                const uint row = threadgroup_position_in_grid.y;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint simd = simdgroup_index_in_threadgroup;
                const size_t base = size_t(row) * H;
                float x[S][PER];
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                    \(load)
                    } else {
                        for (int s = 0; s < S; ++s) { x[s][j] = 0.0f; }
                    }
                }
                // RMS statistics per state: lane sums, simd_sum, simdgroups in order.
                for (int s = 0; s < S; ++s) {
                    float acc = 0.0f;
                    for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], x[s][j], acc); }
                    acc = simd_sum(acc);
                    if (lane == 0) { stat[s * SIMDS + simd] = acc; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv[S];
                for (int s = 0; s < S; ++s) {
                    float total = 0.0f;
                    for (int g = 0; g < SIMDS; ++g) { total += stat[s * SIMDS + g]; }
                    inv[s] = rsqrt(total / float(H) + EPS);
                    for (int j = 0; j < PER; ++j) { x[s][j] *= inv[s]; }
                }
                // Scores: every (query, state) dot product.
                for (int q = 0; q < NQ; ++q) {
                    float qv[PER];
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        qv[j] = h < H ? queries[q * H + h] : 0.0f;
                    }
                    for (int s = 0; s < S; ++s) {
                        float acc = 0.0f;
                        for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], qv[j], acc); }
                        acc = simd_sum(acc);
                        if (lane == 0) { partial[(q * S + s) * SIMDS + simd] = acc; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Softmax over the states, one query per thread.
                for (int q = int(tid); q < NQ; q += T) {
                    float score[S];
                    float top = -INFINITY;
                    for (int s = 0; s < S; ++s) {
                        float total = 0.0f;
                        for (int g = 0; g < SIMDS; ++g) { total += partial[(q * S + s) * SIMDS + g]; }
                        score[s] = total * SCALE;
                        top = max(top, score[s]);
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        score[s] = exp(score[s] - top);
                        sum += score[s];
                    }
                    for (int s = 0; s < S; ++s) { weights[q * S + s] = score[s] / sum; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Mix: states in order for every query.
                const size_t outBase = size_t(row) * NQ * H;
                for (int q = 0; q < NQ; ++q) {
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        if (h < H) {
                            float acc = 0.0f;
                            for (int s = 0; s < S; ++s) { acc = fma(weights[q * S + s], x[s][j], acc); }
                            out[outBase + size_t(q) * H + h] = acc;
                        }
                    }
                }
                """,
            ensureRowContiguous: true
        )
    }

    /// Fused `Inkling2ResidualMix` + weighted `Inkling2RMSNorm` + cast to `OT` for `H = 2304`,
    /// `NQ in {1, 3}` (56 ungated prefill sites). Stages each mixed query row in 9 KB `mix_tg`
    /// and reduces `y^2` in exact 576-logical-thread MLX `row_reduce_simple` order (0-ULP exact).
    private static func makeNormed(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        let load = names.enumerated().map { i, name in
            "x[\(i)][j] = float(\(name)[base + h]);"
        }.joined(separator: "\n                    ")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_normed_s\(states)",
            inputNames: names + ["queries", "nw0", "nw1", "nw2"],
            outputNames: ["out"],
            source: """
                #pragma clang fp contract(off)
                constexpr int S = \(states);
                constexpr int T = \(threads);
                constexpr int PER = (H + T - 1) / T;
                constexpr int SIMDS = T / 32;
                constexpr float EPS = 1e-6f;
                const float SCALE = 1.0f / sqrt(float(H));
                threadgroup float partial[NQ * S * SIMDS];
                threadgroup float stat[S * SIMDS];
                threadgroup float weights[NQ * S];
                threadgroup float mix_tg[H];
                threadgroup float laneSq[576];
                threadgroup float sgVals[32];
                threadgroup float rowScale;
                const uint row = threadgroup_position_in_grid.y;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint simd = simdgroup_index_in_threadgroup;
                const size_t base = size_t(row) * H;
                float x[S][PER];
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                    \(load)
                    } else {
                        for (int s = 0; s < S; ++s) { x[s][j] = 0.0f; }
                    }
                }
                for (int s = 0; s < S; ++s) {
                    float acc = 0.0f;
                    for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], x[s][j], acc); }
                    acc = simd_sum(acc);
                    if (lane == 0) { stat[s * SIMDS + simd] = acc; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv[S];
                for (int s = 0; s < S; ++s) {
                    float total = 0.0f;
                    for (int g = 0; g < SIMDS; ++g) { total += stat[s * SIMDS + g]; }
                    inv[s] = rsqrt(total / float(H) + EPS);
                    for (int j = 0; j < PER; ++j) { x[s][j] *= inv[s]; }
                }
                for (int q = 0; q < NQ; ++q) {
                    float qv[PER];
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        qv[j] = h < H ? queries[q * H + h] : 0.0f;
                    }
                    for (int s = 0; s < S; ++s) {
                        float acc = 0.0f;
                        for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], qv[j], acc); }
                        acc = simd_sum(acc);
                        if (lane == 0) { partial[(q * S + s) * SIMDS + simd] = acc; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = int(tid); q < NQ; q += T) {
                    float score[S];
                    float top = -INFINITY;
                    for (int s = 0; s < S; ++s) {
                        float total = 0.0f;
                        for (int g = 0; g < SIMDS; ++g) { total += partial[(q * S + s) * SIMDS + g]; }
                        score[s] = total * SCALE;
                        top = max(top, score[s]);
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        score[s] = exp(score[s] - top);
                        sum += score[s];
                    }
                    for (int s = 0; s < S; ++s) { weights[q * S + s] = score[s] / sum; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float invH = 1.0f / float(H);
                const float normEps = as_type<float>(NEPS);
                const size_t outBase = size_t(row) * NQ * H;
                for (int q = 0; q < NQ; ++q) {
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        if (h < H) {
                            float acc = 0.0f;
                            for (int s = 0; s < S; ++s) { acc = fma(weights[q * S + s], x[s][j], acc); }
                            mix_tg[h] = acc;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    // Exact MLX row_reduce_simple order for H = 2304: 576 logical threads x 4 elems.
                    for (int l = int(tid); l < 576; l += T) {
                        const int c0 = l * 4;
                        float tot = 0.0f;
                        const float v0 = mix_tg[c0 + 0]; tot = (v0 * v0) + tot;
                        const float v1 = mix_tg[c0 + 1]; tot = (v1 * v1) + tot;
                        const float v2 = mix_tg[c0 + 2]; tot = (v2 * v2) + tot;
                        const float v3 = mix_tg[c0 + 3]; tot = (v3 * v3) + tot;
                        laneSq[l] = tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int g = int(simd); g < 18; g += SIMDS) {
                        const float sSum = simd_sum(laneSq[g * 32 + int(lane)]);
                        if (lane == 0) { sgVals[g] = sSum; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (simd == 0) {
                        float v = lane < 18u ? sgVals[lane] : 0.0f;
                        v = simd_sum(v);
                        if (lane == 0) {
                            rowScale = metal::precise::rsqrt(v * invH + normEps);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float sc = rowScale;
                    const device NW* nw = q == 0 ? nw0 : (q == 1 ? nw1 : nw2);
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        if (h < H) {
                            out[outBase + size_t(q) * H + h] =
                                static_cast<OT>(static_cast<float>(nw[h]) * (mix_tg[h] * sc));
                        }
                    }
                    if (q + 1 < NQ) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                """,
            ensureRowContiguous: true
        )
    }

    /// Fused `mix(queries:states:)` + per-query `Inkling2RMSNorm` + `.asType(outDType)`.
    /// Returns `[..., nq, hidden]` in `outDType` (0-ULP bit-identical to `mix` -> `norm` -> cast),
    /// or nil when not covered.
    static func mixNormed(
        queries: MLXArray, states: [MLXArray], norms: [Inkling2RMSNorm], outDType: DType
    ) -> MLXArray? {
        guard mixNormedActive, supported(queries: queries, states: states),
            !norms.isEmpty, norms.count <= 3
        else { return nil }
        let hidden = queries.dim(-1)
        let nq = queries.size / hidden
        guard hidden == 2304, (nq == 1 || nq == 3), norms.count == nq else { return nil }
        let eps = norms[0].eps
        let nwType = norms[0].weight.dtype
        guard norms.allSatisfy({ $0.eps == eps && $0.weight.dtype == nwType && $0.weight.dim(0) == hidden })
        else { return nil }
        var outer = states[0].shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        guard rows >= 32 else { return nil }
        let flat = states.map { $0.reshaped(rows, hidden) }
        let q = queries.reshaped(nq, hidden)
        let nws = (0 ..< 3).map { norms[min($0, nq - 1)].weight }
        var template: [(String, any KernelTemplateArg)] = [
            ("H", hidden), ("NQ", nq), ("NW", nwType), ("OT", outDType),
            ("NEPS", Inkling2StageFusion.bits(eps)),
        ]
        for (i, state) in flat.enumerated() { template.append(("T\(i)", state.dtype)) }
        let y = kernels.normedKernel(states: flat.count)(
            flat + [q] + nws, template: template,
            grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, nq, hidden]], outputDTypes: [outDType])[0]
        return y.reshaped(outer + [nq, hidden])
    }

    /// Fused `Inkling2ResidualMix` + `Inkling2GateInput` for gated prefill sites:
    /// computes `hOut [rows, NQ, H]` FP32 and `gateIn [rows, NG, 2 * H]` `OutT` in ONE pass,
    /// normalizing `h` once per query (eliminating 96 `Inkling2GateInput` launches and 3x redundant
    /// `h` reads on all 20 gated sliding visits; 0-ULP bit-identical to `mix` + `GateInput`).
    private static func makeGateInput(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        let load = names.enumerated().map { i, name in
            "x[\(i)][j] = float(\(name)[base + h]);"
        }.joined(separator: "\n                    ")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_gate_in_s\(states)",
            inputNames: names + ["queries", "messages"],
            outputNames: ["hOut", "gIn"],
            source: """
                constexpr int S = \(states);
                constexpr int T = \(threads);
                constexpr int PER = (H + T - 1) / T;
                constexpr int SIMDS = T / 32;
                constexpr float EPS = 1e-6f;
                const float SCALE = 1.0f / sqrt(float(H));
                threadgroup float partial[NQ * S * SIMDS];
                threadgroup float stat[S * SIMDS];
                threadgroup float gstat[2 * SIMDS];
                threadgroup float weights[NQ * S];
                const uint row = threadgroup_position_in_grid.y;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint simd = simdgroup_index_in_threadgroup;
                const size_t base = size_t(row) * H;
                float x[S][PER];
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                    \(load)
                    } else {
                        for (int s = 0; s < S; ++s) { x[s][j] = 0.0f; }
                    }
                }
                for (int s = 0; s < S; ++s) {
                    float acc = 0.0f;
                    for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], x[s][j], acc); }
                    acc = simd_sum(acc);
                    if (lane == 0) { stat[s * SIMDS + simd] = acc; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv[S];
                for (int s = 0; s < S; ++s) {
                    float total = 0.0f;
                    for (int g = 0; g < SIMDS; ++g) { total += stat[s * SIMDS + g]; }
                    inv[s] = rsqrt(total / float(H) + EPS);
                    for (int j = 0; j < PER; ++j) { x[s][j] *= inv[s]; }
                }
                for (int q = 0; q < NQ; ++q) {
                    float qv[PER];
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        qv[j] = h < H ? queries[q * H + h] : 0.0f;
                    }
                    for (int s = 0; s < S; ++s) {
                        float acc = 0.0f;
                        for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], qv[j], acc); }
                        acc = simd_sum(acc);
                        if (lane == 0) { partial[(q * S + s) * SIMDS + simd] = acc; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = int(tid); q < NQ; q += T) {
                    float score[S];
                    float top = -INFINITY;
                    for (int s = 0; s < S; ++s) {
                        float total = 0.0f;
                        for (int g = 0; g < SIMDS; ++g) { total += partial[(q * S + s) * SIMDS + g]; }
                        score[s] = total * SCALE;
                        top = max(top, score[s]);
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        score[s] = exp(score[s] - top);
                        sum += score[s];
                    }
                    for (int s = 0; s < S; ++s) { weights[q * S + s] = score[s] / sum; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const size_t hOutBase = size_t(row) * NQ * H;
                const size_t gInBase = size_t(row) * NG * 2 * H;
                const size_t msgRowBase = size_t(row) * 4 * H;

                if (NQ == 1) {
                    // Sliding attention (NG=3) or MLP (NG=1): mix & normalize h ONCE!
                    float xh[PER];
                    float sh = 0.0f;
                    for (int j = 0; j < PER; ++j) {
                        const int i = int(tid) + j * T;
                        float acc = 0.0f;
                        if (i < H) {
                            for (int s = 0; s < S; ++s) { acc = fma(weights[s], x[s][j], acc); }
                            hOut[hOutBase + i] = acc;
                        }
                        xh[j] = acc;
                        sh = fma(acc, acc, sh);
                    }
                    sh = simd_sum(sh);
                    if (lane == 0) { gstat[simd] = sh; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float th = 0.0f;
                    for (int k = 0; k < SIMDS; ++k) { th += gstat[k]; }
                    const float ih = rsqrt(th / float(H) + EPS);
                    OutT nh[PER];
                    for (int j = 0; j < PER; ++j) {
                        nh[j] = static_cast<OutT>(xh[j] * ih);
                    }
                    for (int g = 0; g < NG; ++g) {
                        const size_t mOff = msgRowBase + size_t(MSG0 + g) * H;
                        float xm[PER];
                        float sm = 0.0f;
                        for (int j = 0; j < PER; ++j) {
                            const int i = int(tid) + j * T;
                            xm[j] = i < H ? float(messages[mOff + i]) : 0.0f;
                            sm = fma(xm[j], xm[j], sm);
                        }
                        sm = simd_sum(sm);
                        if (lane == 0) { gstat[SIMDS + simd] = sm; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float tm = 0.0f;
                        for (int k = 0; k < SIMDS; ++k) { tm += gstat[SIMDS + k]; }
                        const float im = rsqrt(tm / float(H) + EPS);
                        const size_t dst = gInBase + size_t(g) * 2 * H;
                        for (int j = 0; j < PER; ++j) {
                            const int i = int(tid) + j * T;
                            if (i < H) {
                                gIn[dst + i] = nh[j];
                                gIn[dst + H + i] = static_cast<OutT>(xm[j] * im);
                            }
                        }
                        if (g + 1 < NG) {
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                } else {
                    // Full attention (NQ == NG == 3): each query mixes its own h_g and pairs with m_g.
                    for (int g = 0; g < NG; ++g) {
                        const size_t mOff = msgRowBase + size_t(MSG0 + g) * H;
                        float xh[PER];
                        float xm[PER];
                        float sh = 0.0f;
                        float sm = 0.0f;
                        for (int j = 0; j < PER; ++j) {
                            const int i = int(tid) + j * T;
                            float acc = 0.0f;
                            if (i < H) {
                                for (int s = 0; s < S; ++s) {
                                    acc = fma(weights[g * S + s], x[s][j], acc);
                                }
                                hOut[hOutBase + size_t(g) * H + i] = acc;
                            }
                            xh[j] = acc;
                            xm[j] = i < H ? float(messages[mOff + i]) : 0.0f;
                            sh = fma(acc, acc, sh);
                            sm = fma(xm[j], xm[j], sm);
                        }
                        sh = simd_sum(sh);
                        sm = simd_sum(sm);
                        if (lane == 0) {
                            gstat[simd] = sh;
                            gstat[SIMDS + simd] = sm;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float th = 0.0f;
                        float tm = 0.0f;
                        for (int k = 0; k < SIMDS; ++k) {
                            th += gstat[k];
                            tm += gstat[SIMDS + k];
                        }
                        const float ih = rsqrt(th / float(H) + EPS);
                        const float im = rsqrt(tm / float(H) + EPS);
                        const size_t dst = gInBase + size_t(g) * 2 * H;
                        for (int j = 0; j < PER; ++j) {
                            const int i = int(tid) + j * T;
                            if (i < H) {
                                gIn[dst + i] = static_cast<OutT>(xh[j] * ih);
                                gIn[dst + H + i] = static_cast<OutT>(xm[j] * im);
                            }
                        }
                        if (g + 1 < NG) {
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
                """,
            ensureRowContiguous: true
        )
    }

    @TaskLocal static var mixGateInOverride: Bool? = nil
    static var mixGateInActive: Bool { mixGateInOverride ?? true }

    /// Fused `mix(queries:states:)` + `Inkling2GateInput.normalized` across `gateCount` gates
    /// reading `messages[..., msg0 ..< msg0 + gateCount, :]`. Returns `(h: [..., nq, H] FP32,
    /// gateInputs: [..., gateCount, 2 * H] outDType)` or nil when not covered.
    static func mixGateInput(
        queries: MLXArray, states: [MLXArray], messages: MLXArray,
        msg0: Int, gateCount: Int, outDType: DType
    ) -> (h: MLXArray, gateInputs: MLXArray)? {
        guard mixGateInActive, Inkling2GateInput.enabled,
            supported(queries: queries, states: states),
            [DType.bfloat16, .float16].contains(outDType),
            messages.dtype == .float32
        else { return nil }
        let hidden = queries.dim(-1)
        let nq = queries.size / hidden
        guard (nq == 1 && (gateCount == 1 || gateCount == 3)) || (nq == 3 && gateCount == 3),
            msg0 >= 0, msg0 + gateCount <= 4
        else { return nil }
        var outer = states[0].shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        guard rows >= 32, messages.shape == outer + [4, hidden] else { return nil }
        let flat = states.map { $0.reshaped(rows, hidden) }
        let q = queries.reshaped(nq, hidden)
        let m = messages.reshaped(rows, 4, hidden)
        let out = kernels.gateInKernel(states: flat.count)(
            flat + [q, m],
            template: [
                ("H", hidden), ("NQ", nq), ("NG", gateCount), ("MSG0", msg0),
                ("OutT", outDType),
            ],
            grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, nq, hidden], [rows, gateCount, 2 * hidden]],
            outputDTypes: [.float32, outDType])
        return (
            out[0].reshaped(outer + [nq, hidden]),
            out[1].reshaped(outer + [gateCount, 2 * hidden])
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
        let hidden = queries.dim(-1)
        let count = queries.size / hidden
        var outer = states[0].shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        let kernel = kernels.kernel(states: states.count)
        return kernel(
            states.map { $0.reshaped(rows, hidden) } + [queries.reshaped(count, hidden)],
            template: [("H", hidden), ("NQ", count)],
            grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, count, hidden]], outputDTypes: [.float32]
        )[0].reshaped(outer + [count, hidden])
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
        return kernel(
            [h.reshaped(rows, hidden), m.reshaped(rows, hidden)],
            template: [("H", hidden), ("OutT", dtype)],
            grid: (256, rows, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 2 * hidden]], outputDTypes: [dtype]
        )[0].reshaped(outer + [2 * hidden])
    }
}
