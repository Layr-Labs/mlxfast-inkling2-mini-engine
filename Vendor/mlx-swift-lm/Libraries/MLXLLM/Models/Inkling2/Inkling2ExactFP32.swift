// Full-FP32 products for Inkling 2 prefill (router logits, message gates,
// residual-mix scores): a tiled kernel with no TF32, whose per-row result does
// not depend on how many rows run together or how a prompt is chunked.
import Foundation
import MLX

enum Inkling2ExactFP32 {
    /// `DARKBLOOM_INKLING2_PREFILL_FP32_KERNEL=0` keeps the per-row gemv in prefill.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FP32_KERNEL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PREFILL_FP32_V2=0` keeps stock FP32-cast `tiledKernel` (`BK=16`).
    static let v2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FP32_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PREFILL_FUSED_ROUTER=0` splits prefill router into matmul + select.
    static let fusedRouterEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FUSED_ROUTER"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    /// `y[m, n] = sum_k x[m, k] * w[n, k]`, FP32 in and out. Each thread owns a
    /// 4 x 4 block of outputs and folds k = 0, 1, ..., K - 1 in order with one
    /// `fma` per term, so an output depends only on its own row of `x` and of
    /// `w`: tile placement, the row count and zero padding never enter it.
    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_matmul_t",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int BK = 16;
            threadgroup float xs[BK][BM + 1];
            threadgroup float ws[BK][BN + 1];
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int N = w_shape[0];
            const int tx = thread_position_in_threadgroup.x;
            const int ty = thread_position_in_threadgroup.y;
            const int tid = ty * 16 + tx;
            const int m0 = threadgroup_position_in_grid.y * BM;
            const int n0 = threadgroup_position_in_grid.x * BN;
            float acc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = 0.0f;
                }
            }
            const bool kVec = (K & 3) == 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                if (kVec && k0 + BK <= K) {
                    const int r = tid >> 2;
                    const int c = (tid & 3) << 2;
                    const int gm = m0 + r;
                    const float4 vx = gm < M ? *(const device float4*)(x + size_t(gm) * K + k0 + c) : float4(0.0f);
                    xs[c + 0][r] = vx.x;
                    xs[c + 1][r] = vx.y;
                    xs[c + 2][r] = vx.z;
                    xs[c + 3][r] = vx.w;
                    const int gn = n0 + r;
                    const float4 vw = gn < N ? *(const device float4*)(w + size_t(gn) * K + k0 + c) : float4(0.0f);
                    ws[c + 0][r] = vw.x;
                    ws[c + 1][r] = vw.y;
                    ws[c + 2][r] = vw.z;
                    ws[c + 3][r] = vw.w;
                } else {
                    for (int e = tid; e < BM * BK; e += 256) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gm = m0 + r;
                        const int gk = k0 + c;
                        xs[c][r] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : 0.0f;
                    }
                    for (int e = tid; e < BN * BK; e += 256) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gn = n0 + r;
                        const int gk = k0 + c;
                        ws[c][r] = (gn < N && gk < K) ? w[size_t(gn) * K + gk] : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int kmax = min(BK, K - k0);
                for (int kk = 0; kk < kmax; ++kk) {
                    float a[4];
                    float b[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        a[i] = xs[kk][ty * 4 + i];
                        b[i] = ws[kk][tx * 4 + i];
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            acc[i][j] = fma(a[i], b[j], acc[i][j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int i = 0; i < 4; ++i) {
                const int gm = m0 + ty * 4 + i;
                for (int j = 0; j < 4; ++j) {
                    const int gn = n0 + tx * 4 + j;
                    if (gm < M && gn < N) {
                        y[size_t(gm) * N + gn] = acc[i][j];
                    }
                }
            }
            """,
        ensureRowContiguous: true
    )

    /// `DARKBLOOM_INKLING2_PREFILL_FP32_TILES=0` keeps the 64 x 64 tile with
    /// 4 x 4 outputs a thread for every product.
    static let tilesEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FP32_TILES"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `tilesEnabled` for the current task.
    @TaskLocal static var tilesOverride: Bool? = nil
    static var tilesActive: Bool { tilesOverride ?? tilesEnabled }

    /// A threadgroup's share of the product: `rows` x `columns` outputs, with
    /// `depth` columns of K staged per step and `threadRows` x `threadColumns`
    /// outputs folded by each thread. The fold of an output is the same for
    /// every tile, so the tile only sets how full the GPU runs.
    struct Tile: Hashable, Sendable {
        var rows: Int
        var columns: Int
        var depth: Int
        var threadRows: Int
        var threadColumns: Int

        /// Few outputs and a long K (router logits, loop-message scores): the
        /// product is a few thousand long folds, so eight outputs a thread keep
        /// each thread's chain short and put more threads on the GPU.
        static let wide = Tile(rows: 32, columns: 64, depth: 16, threadRows: 2, threadColumns: 4)
        /// Many outputs and a short K (message gates).
        static let tall = Tile(rows: 64, columns: 64, depth: 16, threadRows: 8, threadColumns: 4)

        /// High-occupancy V2 wide tile (128 TGs on 512x128, 64 TGs on 512x64, BK=32).
        static let wideV2 = Tile(rows: 16, columns: 32, depth: 32, threadRows: 2, threadColumns: 2)
        /// High-occupancy V2 tall tile (BK=32, 128 threads/TG).
        static let tallV2 = Tile(rows: 32, columns: 64, depth: 32, threadRows: 4, threadColumns: 4)

        var threads: (Int, Int) { (columns / threadColumns, rows / threadRows) }

        /// At most 1,024 threads and 32 KB of staged operands per threadgroup,
        /// at most 32 accumulators per thread.
        var valid: Bool {
            guard rows > 0, columns > 0, depth > 0, threadRows > 0, threadColumns > 0,
                rows % threadRows == 0, columns % threadColumns == 0
            else { return false }
            return threads.0 * threads.1 <= 1024 && (rows + columns) * depth * 4 <= 32768
                && threadRows * threadColumns <= 32
        }

        /// `ROWSxCOLUMNS:DEPTH:THREADROWSxTHREADCOLUMNS`, e.g. `128x128:16:4x8`.
        init?(_ text: String) {
            let parts = text.split(separator: ":").map {
                $0.split(separator: "x").compactMap { Int($0) }
            }
            guard parts.count == 3, parts[0].count == 2, parts[1].count == 1, parts[2].count == 2
            else { return nil }
            self.init(
                rows: parts[0][0], columns: parts[0][1], depth: parts[1][0],
                threadRows: parts[2][0], threadColumns: parts[2][1])
            guard valid else { return nil }
        }

        init(rows: Int, columns: Int, depth: Int, threadRows: Int, threadColumns: Int) {
            (self.rows, self.columns, self.depth) = (rows, columns, depth)
            (self.threadRows, self.threadColumns) = (threadRows, threadColumns)
        }
    }

    /// Bench hook: `DARKBLOOM_INKLING2_PREFILL_FP32_TILE` forces one tile.
    static let environmentTile: Tile? =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FP32_TILE"].flatMap {
            Tile($0)
        }

    /// Test hook: one tile for every product of the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    /// The tile for a product with `outputs` columns: wide for the router's
    /// 128 outputs, tall for a gate's 4,608 (measured inside a chunk, where
    /// each product waits for the one before it).
    static func tile(outputs: Int) -> Tile {
        tileOverride ?? environmentTile ?? (outputs <= 256 ? .wide : .tall)
    }

    /// The fold of `kernel` on a tile given as template values: a threadgroup
    /// of (BN / RN) x (BM / RM) threads stages BK columns of its BM rows of
    /// `x` and BN rows of `w`; each thread folds RM x RN outputs, k ascending,
    /// one `fma` per term from zero.
    private static let tiledKernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_matmul_tiled",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
            constexpr int TX = BN / RN;
            constexpr int TY = BM / RM;
            constexpr int NT = TX * TY;
            threadgroup float xs[BK][BM + 1];
            threadgroup float ws[BK][BN + 1];
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int N = w_shape[0];
            const int tx = thread_position_in_threadgroup.x;
            const int ty = thread_position_in_threadgroup.y;
            const int tid = ty * TX + tx;
            const int m0 = threadgroup_position_in_grid.y * BM;
            const int n0 = threadgroup_position_in_grid.x * BN;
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
                        const float4 vx = gm < M ? *(const device float4*)(x + size_t(gm) * K + k0 + c) : float4(0.0f);
                        xs[c + 0][r] = vx.x;
                        xs[c + 1][r] = vx.y;
                        xs[c + 2][r] = vx.z;
                        xs[c + 3][r] = vx.w;
                    }
                    for (int e = tid; e < BN * BK4; e += NT) {
                        const int r = e / BK4;
                        const int c = (e % BK4) << 2;
                        const int gn = n0 + r;
                        const float4 vw = gn < N ? *(const device float4*)(w + size_t(gn) * K + k0 + c) : float4(0.0f);
                        ws[c + 0][r] = vw.x;
                        ws[c + 1][r] = vw.y;
                        ws[c + 2][r] = vw.z;
                        ws[c + 3][r] = vw.w;
                    }
                } else {
                    for (int e = tid; e < BM * BK; e += NT) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gm = m0 + r;
                        const int gk = k0 + c;
                        xs[c][r] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : 0.0f;
                    }
                    for (int e = tid; e < BN * BK; e += NT) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gn = n0 + r;
                        const int gk = k0 + c;
                        ws[c][r] = (gn < N && gk < K) ? w[size_t(gn) * K + gk] : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int kmax = min(BK, K - k0);
                for (int kk = 0; kk < kmax; ++kk) {
                    float a[RM];
                    float b[RN];
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        a[i] = xs[kk][ty * RM + i];
                    }
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        b[j] = ws[kk][tx * RN + j];
                    }
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < RN; ++j) {
                            acc[i][j] = fma(a[i], b[j], acc[i][j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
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

    private struct LaunchKey: Hashable {
        let kind: Int
        let tile: Tile
        let rows: Int
        let outputs: Int
        let flags: UInt64

        init(kind: Int = 0, tile: Tile, rows: Int, outputs: Int, flags: UInt64 = 0) {
            self.kind = kind
            self.tile = tile
            self.rows = rows
            self.outputs = outputs
            self.flags = flags
        }
    }

    private final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        /// Chunk lengths vary; start over rather than keep every one.
        static let capacity = 1024

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.capacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
    }

    private static let launches = Launches()

    /// `matmul` on `tile`: the same bits as the 64 x 64 kernel.
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray, tile: Tile) -> MLXArray {
        let m = x.dim(0)
        let n = w.dim(0)
        let (tx, ty) = tile.threads
        let launch = launches.launch(LaunchKey(tile: tile, rows: m, outputs: n)) {
            tiledKernel.prepare(
                template: [
                    ("BM", tile.rows), ("BN", tile.columns), ("BK", tile.depth),
                    ("RM", tile.threadRows), ("RN", tile.threadColumns),
                ],
                grid: (
                    ((n + tile.columns - 1) / tile.columns) * tx,
                    ((m + tile.rows - 1) / tile.rows) * ty, 1
                ),
                threadGroup: (tx, ty, 1), outputShapes: [[m, n]], outputDTypes: [.float32])
        }
        return launch([x, w])[0]
    }

    /// Native-dtype (BF16/FP16/FP32) exact FP32 tiled matmul: skips `asType(.float32)` DRAM
    /// copies by staging `XT` and `WT` directly and promoting via exact `float(...)` before each
    /// ascending-`k` `fma`. Bit-identical to `tiledKernel` for every tile.
    private static let tiledKernelV2 = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_matmul_v2",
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

    /// Fused 0-ULP prefill router: exact ascending-`k` FP32 dot product over native `XT`/`WT`
    /// followed directly by `Inkling2Kernels.selectKernel` in registers (no `asType(.float32)`,
    /// no `[M, E]` logits DRAM round-trip, no unused `selection` write when diagnostics are off).
    /// One threadgroup of `32 x BM` threads computes `BM` token rows across all `E` experts,
    /// sharing `ws[BK][E + 2]` across all `BM` simdgroups.
    private static let routerPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_router_prefill",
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

    /// Native-dtype `matmul` avoiding `asType(.float32)` copies (0-ULP bit-identical to `matmul`).
    static func matmulNative(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray {
        let m = x.dim(0)
        let n = w.dim(0)
        if v2Enabled, tilesActive,
            supportedNativeTypes.contains(x.dtype), supportedNativeTypes.contains(w.dtype)
        {
            let chosen =
                tileOverride ?? environmentTile ?? (n <= 256 ? Tile.wideV2 : Tile.tallV2)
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
        return matmul(x.asType(.float32), transposedWeight: w.asType(.float32))
    }

    /// Fused prefill router (exact FP32 logits + sigmoid + bias + top-K + renorm in one kernel).
    /// Returns nil when off or shapes do not fit TG memory so the caller uses matmul + select.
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

    /// `x` `[M, K]`, `w` `[N, K]`, both FP32. Returns `[M, N]` FP32.
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray {
        let m = x.dim(0)
        let n = w.dim(0)
        if tilesActive {
            let chosen = Self.tile(outputs: n)
            if chosen.valid { return matmul(x, transposedWeight: w, tile: chosen) }
        }
        return kernel(
            [x, w],
            grid: (((n + 63) / 64) * 16, ((m + 63) / 64) * 16, 1), threadGroup: (16, 16, 1),
            outputShapes: [[m, n]], outputDTypes: [.float32]
        )[0]
    }
}
