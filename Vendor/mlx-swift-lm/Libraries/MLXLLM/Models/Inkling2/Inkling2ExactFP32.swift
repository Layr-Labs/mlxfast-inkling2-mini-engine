// Derived from submission 47802376-caf1-4f2f-8990-b7e68548894b's Inkling2ExactFP32.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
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
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; }
            }
            const bool kVec = (K & 3) == 0
                && ((reinterpret_cast<ulong>(x) & (sizeof(vec<XT, 4>) - 1ul)) == 0ul)
                && ((reinterpret_cast<ulong>(w) & (sizeof(vec<WT, 4>) - 1ul)) == 0ul);
            for (int k0 = 0; k0 < K; k0 += BK) {
                if (kVec && k0 + BK <= K) {
                    const int r = tid >> 2, c = (tid & 3) << 2;
                    const int gm = m0 + r, gn = n0 + r;
                    const vec<XT, 4> vx = gm < M ? *(const device vec<XT, 4>*)(x + size_t(gm) * K + k0 + c) : vec<XT, 4>(XT(0));
                    xs[c + 0][r] = static_cast<float>(vx[0]); xs[c + 1][r] = static_cast<float>(vx[1]);
                    xs[c + 2][r] = static_cast<float>(vx[2]); xs[c + 3][r] = static_cast<float>(vx[3]);
                    const vec<WT, 4> vw = gn < N ? *(const device vec<WT, 4>*)(w + size_t(gn) * K + k0 + c) : vec<WT, 4>(WT(0));
                    ws[c + 0][r] = static_cast<float>(vw[0]); ws[c + 1][r] = static_cast<float>(vw[1]);
                    ws[c + 2][r] = static_cast<float>(vw[2]); ws[c + 3][r] = static_cast<float>(vw[3]);
                } else {
                    for (int e = tid; e < BM * BK; e += 256) {
                        const int r = e / BK, c = e % BK, gm = m0 + r, gk = k0 + c;
                        xs[c][r] = (gm < M && gk < K) ? static_cast<float>(x[size_t(gm) * K + gk]) : 0.0f;
                    }
                    for (int e = tid; e < BN * BK; e += 256) {
                        const int r = e / BK, c = e % BK, gn = n0 + r, gk = k0 + c;
                        ws[c][r] = (gn < N && gk < K) ? static_cast<float>(w[size_t(gn) * K + gk]) : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int kmax = min(BK, K - k0);
                for (int kk = 0; kk < kmax; ++kk) {
                    float a[4], b[4];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i) { a[i] = xs[kk][ty * 4 + i]; b[i] = ws[kk][tx * 4 + i]; }
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i)
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
                }
                if (k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int i = 0; i < 4; ++i) {
                const int gm = m0 + ty * 4 + i;
                for (int j = 0; j < 4; ++j) {
                    const int gn = n0 + tx * 4 + j;
                    if (gm < M && gn < N) y[size_t(gm) * N + gn] = acc[i][j];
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
        /// High-occupancy low-GPR router tile (128 TGs x 256 threads at M=512, N=128;
        /// TX=32 gives unit-stride coalesced ws reads, broadcast xs, and coalesced y stores).
        static let routerWide = Tile(rows: 16, columns: 32, depth: 64, threadRows: 2, threadColumns: 1)
        /// Many outputs and a short K (message gates).
        static let tall = Tile(rows: 64, columns: 64, depth: 16, threadRows: 8, threadColumns: 4)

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
        tileOverride ?? environmentTile ?? (outputs <= 256 ? .routerWide : .tall)
    }

    /// Tiled exact FP32 matmul: vectorized `float4`/`vec<WT,4>` loads and stores,
    /// bank-conflict-free TG padding, and zero-register-overhead double buffering
    /// when TG memory permits (1 barrier per K-tile, <= 30 GPR on `routerWide`).
    private static let tiledKernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_matmul_tiled",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: """
        constexpr int TX = BN / RN, TY = BM / RM, NT = TX * TY;
        constexpr int XP_RAW = (RM == 2) ? (BM + 2) : (BM + 1);
        constexpr int WP_RAW = (RN == 4 && (BN % 4 == 0)) ? (BN + 4) : (BN + 1);
        constexpr bool CAN_PAD = (XP_RAW + WP_RAW) * BK * 4 <= 32768;
        constexpr int XP = CAN_PAD ? XP_RAW : BM;
        constexpr int WP = CAN_PAD ? WP_RAW : BN;
        constexpr int DBUF = ((XP + WP) * BK * 4 * 2 <= 32768) ? 2 : 1;
        threadgroup float xs[DBUF][BK][XP], ws[DBUF][BK][WP];
        const int M = x_shape[0], K = x_shape[1], N = w_shape[0];
        const int tx = int(thread_position_in_threadgroup.x), ty = int(thread_position_in_threadgroup.y);
        const int tid = ty * TX + tx, m0 = int(threadgroup_position_in_grid.y) * BM, n0 = int(threadgroup_position_in_grid.x) * BN;
        float acc[RM][RN];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < RM; ++i) _Pragma("clang loop unroll(full)") for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;
        const bool kVec = ((K & 3) == 0) && ((BK & 3) == 0)
            && ((reinterpret_cast<ulong>(x) & (sizeof(vec<XT, 4>) - 1ul)) == 0ul)
            && ((reinterpret_cast<ulong>(w) & (sizeof(vec<WT, 4>) - 1ul)) == 0ul);
        for (int kb = 0, k0 = 0; k0 < K; ++kb, k0 += BK) {
            const int buf = (DBUF == 2) ? (kb & 1) : 0;
            bool loadedVec = false;
            if constexpr (BK >= 4 && (BK % 4 == 0)) {
                if (kVec && k0 + BK <= K) {
                    constexpr int BK4 = BK / 4;
                    for (int e = tid; e < BM * BK4; e += NT) {
                        const int r = e / BK4, c = (e % BK4) << 2, gm = m0 + r;
                        const vec<XT, 4> vx = gm < M ? *(const device vec<XT, 4>*)(x + size_t(gm) * K + k0 + c) : vec<XT, 4>(XT(0));
                        xs[buf][c + 0][r] = static_cast<float>(vx[0]); xs[buf][c + 1][r] = static_cast<float>(vx[1]);
                        xs[buf][c + 2][r] = static_cast<float>(vx[2]); xs[buf][c + 3][r] = static_cast<float>(vx[3]);
                    }
                    for (int e = tid; e < BN * BK4; e += NT) {
                        const int r = e / BK4, c = (e % BK4) << 2, gn = n0 + r;
                        const vec<WT, 4> vw = gn < N ? *(const device vec<WT, 4>*)(w + size_t(gn) * K + k0 + c) : vec<WT, 4>(WT(0));
                        ws[buf][c + 0][r] = static_cast<float>(vw[0]); ws[buf][c + 1][r] = static_cast<float>(vw[1]);
                        ws[buf][c + 2][r] = static_cast<float>(vw[2]); ws[buf][c + 3][r] = static_cast<float>(vw[3]);
                    }
                    loadedVec = true;
                }
            }
            if (!loadedVec) {
                for (int e = tid; e < BM * BK; e += NT) {
                    const int r = e / BK, c = e % BK, gm = m0 + r, gk = k0 + c;
                    xs[buf][c][r] = (gm < M && gk < K) ? static_cast<float>(x[size_t(gm) * K + gk]) : 0.0f;
                }
                for (int e = tid; e < BN * BK; e += NT) {
                    const int r = e / BK, c = e % BK, gn = n0 + r, gk = k0 + c;
                    ws[buf][c][r] = (gn < N && gk < K) ? static_cast<float>(w[size_t(gn) * K + gk]) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int kmax = min(BK, K - k0);
            _Pragma("clang loop unroll_count(4)")
            for (int kk = 0; kk < kmax; ++kk) {
                float a[RM];
                _Pragma("clang loop unroll(full)") for (int i = 0; i < RM; ++i) a[i] = xs[buf][kk][ty * RM + i];
                if constexpr (RN == 4 && (WP % 4 == 0)) {
                    const float4 bv = *(const threadgroup float4*)(&ws[buf][kk][tx * 4]);
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < RM; ++i) {
                        acc[i][0] = fma(a[i], bv.x, acc[i][0]); acc[i][1] = fma(a[i], bv.y, acc[i][1]);
                        acc[i][2] = fma(a[i], bv.z, acc[i][2]); acc[i][3] = fma(a[i], bv.w, acc[i][3]);
                    }
                } else {
                    float b[RN];
                    _Pragma("clang loop unroll(full)") for (int j = 0; j < RN; ++j) b[j] = ws[buf][kk][tx * RN + j];
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < RM; ++i)
                        _Pragma("clang loop unroll(full)") for (int j = 0; j < RN; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
                }
            }
            if (DBUF == 1 && k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < RM; ++i) {
            const int gm = m0 + ty * RM + i;
            if (gm >= M) continue;
            if constexpr (RN == 4) {
                if (((N & 3) == 0) && (n0 + tx * 4 + 3 < N) && ((reinterpret_cast<ulong>(y) & 15ul) == 0ul)) {
                    *(device float4*)(y + size_t(gm) * N + n0 + tx * 4) = float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    continue;
                }
            }
            _Pragma("clang loop unroll(full)") for (int j = 0; j < RN; ++j) {
                const int gn = n0 + tx * RN + j;
                if (gn < N) y[size_t(gm) * N + gn] = acc[i][j];
            }
        }
        """,
        ensureRowContiguous: true
    )

    private struct LaunchKey: Hashable {
        let tile: Tile
        let rows: Int
        let outputs: Int
        let inputType: DType
        let weightType: DType
    }

    /// BF16 copies of already-evaluated FP32 weights whose values round-trip
    /// through BF16 bit-identically (checkpoint router and message-gate weights
    /// are stored in BF16 and widened at load). Reading BF16 halves weight DRAM
    /// traffic while widening back to the exact same FP32 bits on load.
    private final class ExactWeightCache: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [ObjectIdentifier: (source: MLXArray, copy: MLXArray)] = [:]
        static let capacity = 512

        func copy(_ w: MLXArray) -> MLXArray {
            guard w.dtype == .float32 else { return w }
            let id = ObjectIdentifier(w)
            if let hit = lock.withLock({ entries[id] }) { return hit.copy }
            guard (try? w.evaluatedBufferInfo()) != nil else { return w }
            let half = w.asType(.bfloat16)
            eval(half)
            let exact = arrayEqual(half.asType(.float32), w).item(Bool.self)
            let chosen = exact ? half : w
            lock.withLock {
                if entries.count >= Self.capacity { entries.removeAll() }
                entries[id] = (w, chosen)
            }
            return chosen
        }
    }

    private static let exactWeights = ExactWeightCache()

    /// Returns a BF16 copy of `w` when `w` is an evaluated FP32 array whose
    /// values are exact in BF16; returns `w` unchanged otherwise (including
    /// when `w` is already `.bfloat16`).
    static func exactWeight(_ w: MLXArray) -> MLXArray {
        exactWeights.copy(w)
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

    /// `matmul` on `tile`: the same bits as the 64 x 64 kernel. Accepts `.float32`
    /// or `.bfloat16` inputs and weights (widened to FP32 on load).
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray, tile: Tile) -> MLXArray {
        let input = (x.dtype == .float32 || x.dtype == .bfloat16) ? x : x.asType(.float32)
        let weight = exactWeight((w.dtype == .float32 || w.dtype == .bfloat16) ? w : w.asType(.float32))
        let m = input.dim(0)
        let n = weight.dim(0)
        let (tx, ty) = tile.threads
        let launch = launches.launch(
            LaunchKey(tile: tile, rows: m, outputs: n, inputType: input.dtype, weightType: weight.dtype)
        ) {
            tiledKernel.prepare(
                template: [
                    ("BM", tile.rows), ("BN", tile.columns), ("BK", tile.depth),
                    ("RM", tile.threadRows), ("RN", tile.threadColumns),
                    ("XT", input.dtype), ("WT", weight.dtype),
                ],
                grid: (
                    ((n + tile.columns - 1) / tile.columns) * tx,
                    ((m + tile.rows - 1) / tile.rows) * ty, 1
                ),
                threadGroup: (tx, ty, 1), outputShapes: [[m, n]], outputDTypes: [.float32])
        }
        return launch([input, weight])[0]
    }

    /// `x` `[M, K]` FP32 or BF16, `w` `[N, K]` FP32 or exact BF16. Returns `[M, N]` FP32.
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray {
        let m = x.dim(0)
        let n = w.dim(0)
        if tilesActive {
            let chosen = Self.tile(outputs: n)
            if chosen.valid { return matmul(x, transposedWeight: w, tile: chosen) }
        }
        let input = (x.dtype == .float32 || x.dtype == .bfloat16) ? x : x.asType(.float32)
        let weight = exactWeight((w.dtype == .float32 || w.dtype == .bfloat16) ? w : w.asType(.float32))
        return kernel(
            [input, weight],
            template: [("XT", input.dtype), ("WT", weight.dtype)],
            grid: (((n + 63) / 64) * 16, ((m + 63) / 64) * 16, 1), threadGroup: (16, 16, 1),
            outputShapes: [[m, n]], outputDTypes: [.float32]
        )[0]
    }
}
