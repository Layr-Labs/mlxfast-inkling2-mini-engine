import Foundation
import MLX

enum Inkling2PromptV2FP32 {
    typealias Tile = Inkling2ExactFP32.Tile
    static var active: Bool { Inkling2PromptV2.active && Inkling2ExactFP32.active }
    static let v2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FP32_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static let fusedRouterEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FUSED_ROUTER"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static let tiledKernelV2 = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_exact_fp32_matmul_v2",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
    constexpr int TX = BN / RN;
    constexpr int TY = BM / RM;
    constexpr int NT = TX * TY;
    threadgroup XT xs[BK][BM + 2];
    threadgroup WT ws[BK][BN + 2];
    const int M = x_shape[0];
    const int K = x_shape[1];
    const int N = w_shape[0];
    const int tx = int(thread_position_in_threadgroup.x);
    const int ty = int(thread_position_in_threadgroup.y);
    const int tid = ty * TX + tx;
    const int m0 = int(threadgroup_position_in_grid.y) * BM;
    const int n0 = int(threadgroup_position_in_grid.x) * BN;
    float acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    const bool kVec = (K & 3) == 0 && (BK & 3) == 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (kVec && k0 + BK <= K) {
            constexpr int BK4 = BK / 4;
            for (int e = tid; e < BM * BK4; e += NT) {
                const int r = e / BK4;
                const int c = (e % BK4) << 2;
                const int gm = m0 + r;
                const vec<XT, 4> vx = gm < M
                    ? *(const device vec<XT, 4>*)(x + size_t(gm) * K + k0 + c)
                    : vec<XT, 4>(0);
                xs[c + 0][r] = vx[0];
                xs[c + 1][r] = vx[1];
                xs[c + 2][r] = vx[2];
                xs[c + 3][r] = vx[3];
            }
            for (int e = tid; e < BN * BK4; e += NT) {
                const int r = e / BK4;
                const int c = (e % BK4) << 2;
                const int gn = n0 + r;
                const vec<WT, 4> vw = gn < N
                    ? *(const device vec<WT, 4>*)(w + size_t(gn) * K + k0 + c)
                    : vec<WT, 4>(0);
                ws[c + 0][r] = vw[0];
                ws[c + 1][r] = vw[1];
                ws[c + 2][r] = vw[2];
                ws[c + 3][r] = vw[3];
            }
        } else {
            for (int e = tid; e < BM * BK; e += NT) {
                const int r = e / BK;
                const int c = e % BK;
                const int gm = m0 + r;
                const int gk = k0 + c;
                xs[c][r] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : XT(0);
            }
            for (int e = tid; e < BN * BK; e += NT) {
                const int r = e / BK;
                const int c = e % BK;
                const int gn = n0 + r;
                const int gk = k0 + c;
                ws[c][r] = (gn < N && gk < K) ? w[size_t(gn) * K + gk] : WT(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int kmax = min(BK, K - k0);
        for (int kk = 0; kk < kmax; ++kk) {
            float a[RM];
            float b[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                a[i] = float(xs[kk][ty * RM + i]);
            }
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                b[j] = float(ws[kk][tx * RN + j]);
            }
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fma(a[i], b[j], acc[i][j]);
                }
            }
        }
        if (k0 + BK < K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const bool nVec = (RN == 4) && (N & 3) == 0 && (n0 + tx * RN + 3 < N);
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int gm = m0 + ty * RM + i;
        if (gm >= M) continue;
        if (nVec) {
            *(device float4*)(y + size_t(gm) * N + n0 + tx * 4) =
                float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        } else {
            for (int j = 0; j < RN; ++j) {
                const int gn = n0 + tx * RN + j;
                if (gn < N) {
                    y[size_t(gm) * N + gn] = acc[i][j];
                }
            }
        }
    }
    """,
        ensureRowContiguous: true
    )

    private static let routerPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_exact_fp32_router_prefill",
        inputNames: ["x", "w", "bias"],
        outputNames: ["indices", "weights", "selection"],
        source: """
    constexpr int NT = 32 * BM;
    constexpr int EPL = (E + 31) / 32;
    threadgroup XT xs[BM][BK + 2];
    threadgroup WT ws[BK][E + 2];
    const int M = x_shape[0];
    const int K = x_shape[1];
    const int lane = int(thread_index_in_simdgroup);
    const int ty = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int m0 = int(threadgroup_position_in_grid.x) * BM;
    const int row = m0 + ty;
    float acc[EPL];
    #pragma unroll
    for (int j = 0; j < EPL; ++j) {
        acc[j] = 0.0f;
    }
    const bool kVec = (K & 3) == 0 && (BK & 3) == 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (kVec && k0 + BK <= K) {
            constexpr int BK4 = BK / 4;
            for (int e = tid; e < BM * BK4; e += NT) {
                const int r = e / BK4;
                const int c = (e % BK4) << 2;
                const int gm = m0 + r;
                const vec<XT, 4> vx = gm < M
                    ? *(const device vec<XT, 4>*)(x + size_t(gm) * K + k0 + c)
                    : vec<XT, 4>(0);
                xs[r][c + 0] = vx[0];
                xs[r][c + 1] = vx[1];
                xs[r][c + 2] = vx[2];
                xs[r][c + 3] = vx[3];
            }
            for (int e = tid; e < E * BK4; e += NT) {
                const int gn = e / BK4;
                const int c = (e % BK4) << 2;
                const vec<WT, 4> vw =
                    *(const device vec<WT, 4>*)(w + size_t(gn) * K + k0 + c);
                ws[c + 0][gn] = vw[0];
                ws[c + 1][gn] = vw[1];
                ws[c + 2][gn] = vw[2];
                ws[c + 3][gn] = vw[3];
            }
        } else {
            for (int e = tid; e < BM * BK; e += NT) {
                const int r = e / BK;
                const int c = e % BK;
                const int gm = m0 + r;
                const int gk = k0 + c;
                xs[r][c] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : XT(0);
            }
            for (int e = tid; e < E * BK; e += NT) {
                const int gn = e / BK;
                const int c = e % BK;
                const int gk = k0 + c;
                ws[c][gn] = gk < K ? w[size_t(gn) * K + gk] : WT(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int kmax = min(BK, K - k0);
        for (int kk = 0; kk < kmax; ++kk) {
            const float xv = float(xs[ty][kk]);
            #pragma unroll
            for (int j = 0; j < EPL; ++j) {
                const int e = lane + 32 * j;
                if (e < E) {
                    acc[j] = fma(xv, float(ws[kk][e]), acc[j]);
                }
            }
        }
        if (k0 + BK < K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (row >= M) {
        return;
    }
    float score[EPL];
    float sel[EPL];
    for (int j = 0; j < EPL; j++) {
        const int e = lane + 32 * j;
        if (e < E) {
            const float xv = acc[j];
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(xv)));
            score[j] = xv < 0.0f ? y : 1.0f - y;
            sel[j] = score[j] + bias[e];
            if constexpr (WRITE_SEL) {
                selection[size_t(row) * E + e] = sel[j];
            }
        } else {
            score[j] = 0.0f;
            sel[j] = -INFINITY;
        }
    }
    float picked[TOPK];
    for (int k = 0; k < TOPK; k++) {
        float best = -INFINITY;
        int bestE = E;
        for (int j = 0; j < EPL; j++) {
            const int e = lane + 32 * j;
            if (e < E && (sel[j] > best || (sel[j] == best && e < bestE))) {
                best = sel[j];
                bestE = e;
            }
        }
        const float top = simd_max(best);
        const int winner = simd_min(best == top ? bestE : E);
        float s = 0.0f;
        for (int j = 0; j < EPL; j++) {
            if (lane + 32 * j == winner) {
                s = score[j];
                sel[j] = -INFINITY;
            }
        }
        picked[k] = simd_sum(s);
        if (lane == 0) {
            indices[row * TOPK + k] = uint(winner);
        }
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int k = 0; k < TOPK; k++) {
            total += picked[k];
        }
        total += 1e-20f;
        const float routeScale = as_type<float>(uint(SCALE_BITS));
        for (int k = 0; k < TOPK; k++) {
            weights[row * TOPK + k] = picked[k] / total * routeScale;
        }
    }
    """,
        ensureRowContiguous: true
    )

    private static let supportedNativeTypes: Set<DType> = [.bfloat16, .float16, .float32]

    private static func dtypeCode(_ dt: DType) -> UInt64 {
        switch dt {
        case .bfloat16: return 1
        case .float16: return 2
        case .float32: return 3
        default: return 0
        }
    }

    static func matmulNative(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray {
        let m = x.dim(0)
        let n = w.dim(0)
        if v2Enabled, Inkling2ExactFP32.tilesActive,
            supportedNativeTypes.contains(x.dtype), supportedNativeTypes.contains(w.dtype)
        {
            let chosen =
                Inkling2ExactFP32.tileOverride ?? Inkling2ExactFP32.environmentTile ?? (n <= 256 ? Tile(rows: 16, columns: 32, depth: 32, threadRows: 2, threadColumns: 2) : Tile(rows: 32, columns: 64, depth: 32, threadRows: 4, threadColumns: 4))
            let tgBytes =
                chosen.depth * (chosen.rows + 2) * x.dtype.size
                + chosen.depth * (chosen.columns + 2) * w.dtype.size
            if chosen.valid && tgBytes <= 32_768 {
                let (tx, ty) = chosen.threads
                let key = LaunchKey(
                    kind: 1, tile: chosen, rows: m, outputs: n,
                    flags: (dtypeCode(x.dtype) << 4) | dtypeCode(w.dtype))
                let launch = launches.launch(key) {
                    tiledKernelV2.prepare(
                        template: [
                            ("XT", x.dtype), ("WT", w.dtype), ("BM", chosen.rows),
                            ("BN", chosen.columns), ("BK", chosen.depth),
                            ("RM", chosen.threadRows), ("RN", chosen.threadColumns),
                        ],
                        grid: (
                            ((n + chosen.columns - 1) / chosen.columns) * tx,
                            ((m + chosen.rows - 1) / chosen.rows) * ty, 1
                        ),
                        threadGroup: (tx, ty, 1), outputShapes: [[m, n]],
                        outputDTypes: [.float32])
                }
                return launch([x, w])[0]
            }
        }
        return Inkling2ExactFP32.matmul(x.asType(.float32), transposedWeight: w.asType(.float32))
    }

    static func routerPrefill(
        _ router: Inkling2Router, _ x: MLXArray, needSelection: Bool
    ) -> (MLXArray, MLXArray, MLXArray?)? {
        guard active, fusedRouterEnabled, x.ndim == 2 else { return nil }
        let (rows, k) = (x.dim(0), x.dim(1))
        let w = router.weight
        let (experts, topK) = (w.dim(0), router.topK)
        guard rows >= 16, experts >= 16, experts <= 256, topK > 0, topK <= experts,
            w.ndim == 2, w.dim(1) == k,
            supportedNativeTypes.contains(x.dtype), supportedNativeTypes.contains(w.dtype)
        else { return nil }
        let bm = 8
        let bk32Bytes = bm * (32 + 2) * x.dtype.size + 32 * (experts + 2) * w.dtype.size
        let bk16Bytes = bm * (16 + 2) * x.dtype.size + 16 * (experts + 2) * w.dtype.size
        let bk: Int
        if bk32Bytes <= 24_576 {
            bk = 32
        } else if bk16Bytes <= 24_576 {
            bk = 16
        } else {
            return nil
        }
        let scaleBits = Int(Int32(bitPattern: router.routeScale.bitPattern))
        let flags =
            (UInt64(router.routeScale.bitPattern) << 16)
            | (dtypeCode(x.dtype) << 8)
            | (dtypeCode(w.dtype) << 4)
            | (UInt64(topK & 0xF) << 12)
            | (needSelection ? 1 : 0)
        let key = LaunchKey(
            kind: 2,
            tile: Tile(rows: bm, columns: experts, depth: bk, threadRows: 1, threadColumns: 1),
            rows: rows, outputs: experts, flags: flags)
        let groups = (rows + bm - 1) / bm
        let threads = 32 * bm
        let launch = launches.launch(key) {
            routerPrefillKernel.prepare(
                template: [
                    ("XT", x.dtype), ("WT", w.dtype), ("E", experts), ("TOPK", topK),
                    ("BM", bm), ("BK", bk), ("WRITE_SEL", needSelection),
                    ("SCALE_BITS", scaleBits),
                ],
                grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [
                    [rows, topK], [rows, topK], needSelection ? [rows, experts] : [1],
                ],
                outputDTypes: [.uint32, .float32, .float32])
        }
        let bias = router.bias.dtype == .float32 ? router.bias : router.bias.asType(.float32)
        let out = launch([x, w, bias])
        return (out[0], out[1], needSelection ? out[2] : nil)
    }

    private struct LaunchKey: Hashable {
        let kind: Int
        let tile: Tile
        let rows: Int
        let outputs: Int
        let flags: UInt64
    }
    private final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = values[key] { return hit }
                if values.count >= 1024 { values.removeAll() }
                let value = make()
                values[key] = value
                return value
            }
        }
    }
    private static let launches = Launches()
}
