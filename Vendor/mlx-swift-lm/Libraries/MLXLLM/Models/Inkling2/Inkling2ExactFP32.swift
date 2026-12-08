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

        /// Few outputs and a long K (router logits, loop-message scores): 16x32
        /// spawns 128 threadgroups at M=512, N=128 (3.2 TGs/core across all 40 M5 Max
        /// cores instead of 32 TGs leaving 8 cores idle), keeping exact FP32 FMA order.
        static let wide = Tile(rows: 16, columns: 32, depth: 32, threadRows: 2, threadColumns: 4)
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
                        if (gm < M) {
                            if (XBF16) {
                                const ushort4 raw = *(const device ushort4*)(x + size_t(gm) * K + k0 + c);
                                xs[c + 0][r] = as_type<float>(uint(raw.x) << 16);
                                xs[c + 1][r] = as_type<float>(uint(raw.y) << 16);
                                xs[c + 2][r] = as_type<float>(uint(raw.z) << 16);
                                xs[c + 3][r] = as_type<float>(uint(raw.w) << 16);
                            } else {
                                const float4 vx = *(const device float4*)(x + size_t(gm) * K + k0 + c);
                                xs[c + 0][r] = vx.x;
                                xs[c + 1][r] = vx.y;
                                xs[c + 2][r] = vx.z;
                                xs[c + 3][r] = vx.w;
                            }
                        } else {
                            xs[c + 0][r] = 0.0f;
                            xs[c + 1][r] = 0.0f;
                            xs[c + 2][r] = 0.0f;
                            xs[c + 3][r] = 0.0f;
                        }
                    }
                    for (int e = tid; e < BN * BK4; e += NT) {
                        const int r = e / BK4;
                        const int c = (e % BK4) << 2;
                        const int gn = n0 + r;
                        if (gn < N) {
                            if (WBF16) {
                                const ushort4 raw = *(const device ushort4*)(w + size_t(gn) * K + k0 + c);
                                ws[c + 0][r] = as_type<float>(uint(raw.x) << 16);
                                ws[c + 1][r] = as_type<float>(uint(raw.y) << 16);
                                ws[c + 2][r] = as_type<float>(uint(raw.z) << 16);
                                ws[c + 3][r] = as_type<float>(uint(raw.w) << 16);
                            } else {
                                const float4 vw = *(const device float4*)(w + size_t(gn) * K + k0 + c);
                                ws[c + 0][r] = vw.x;
                                ws[c + 1][r] = vw.y;
                                ws[c + 2][r] = vw.z;
                                ws[c + 3][r] = vw.w;
                            }
                        } else {
                            ws[c + 0][r] = 0.0f;
                            ws[c + 1][r] = 0.0f;
                            ws[c + 2][r] = 0.0f;
                            ws[c + 3][r] = 0.0f;
                        }
                    }
                } else {
                    for (int e = tid; e < BM * BK; e += NT) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gm = m0 + r;
                        const int gk = k0 + c;
                        if (gm < M && gk < K) {
                            if (XBF16) {
                                xs[c][r] = as_type<float>(uint(*((const device ushort*)(x + size_t(gm) * K + gk))) << 16);
                            } else {
                                xs[c][r] = x[size_t(gm) * K + gk];
                            }
                        } else {
                            xs[c][r] = 0.0f;
                        }
                    }
                    for (int e = tid; e < BN * BK; e += NT) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gn = n0 + r;
                        const int gk = k0 + c;
                        if (gn < N && gk < K) {
                            if (WBF16) {
                                const ushort raw = *((const device ushort*)(w + size_t(gn) * K + gk));
                                ws[c][r] = as_type<float>(uint(raw) << 16);
                            } else {
                                ws[c][r] = w[size_t(gn) * K + gk];
                            }
                        } else {
                            ws[c][r] = 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int kmax = min(BK, K - k0);
                if (kmax == BK) {
                    _Pragma("clang loop unroll(full)")
                    for (int kk = 0; kk < BK; ++kk) {
                        float a[RM];
                        float b[RN];
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < RM; ++i) {
                            a[i] = xs[kk][ty * RM + i];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < RN; ++j) {
                            b[j] = ws[kk][tx * RN + j];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < RM; ++i) {
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < RN; ++j) {
                                acc[i][j] = fma(a[i], b[j], acc[i][j]);
                            }
                        }
                    }
                } else {
                    for (int kk = 0; kk < kmax; ++kk) {
                        float a[RM];
                        float b[RN];
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < RM; ++i) {
                            a[i] = xs[kk][ty * RM + i];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < RN; ++j) {
                            b[j] = ws[kk][tx * RN + j];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < RM; ++i) {
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < RN; ++j) {
                                acc[i][j] = fma(a[i], b[j], acc[i][j]);
                            }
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

    /// Lazy per-weight BF16 cache: converts an FP32 weight to BF16 ONCE when every
    /// element has zero low-16 mantissa bits (lossless bit-exact conversion, halving
    /// weight DRAM bandwidth). Keyed by ObjectIdentifier with weak source guard.
    final class BF16WeightCache: @unchecked Sendable {
        private struct Entry {
            weak var source: MLXArray?
            let bf16: MLXArray?
        }

        private let lock = NSLock()
        private var entries: [ObjectIdentifier: Entry] = [:]

        func bf16Weight(for w: MLXArray) -> MLXArray? {
            guard w.dtype == .float32, w.ndim == 2 else { return nil }
            let id = ObjectIdentifier(w)
            if let hit: (found: Bool, value: MLXArray?) = lock.withLock({
                if let entry = entries[id], entry.source === w {
                    return (true, entry.bf16)
                }
                return nil
            }), hit.found {
                return hit.value
            }
            let wc = contiguous(w)
            let exact = all((wc.view(dtype: .uint32) & UInt32(0xFFFF)) .== UInt32(0)).item(Bool.self)
            let converted: MLXArray?
            if exact {
                let b = wc.asType(.bfloat16)
                eval(b)
                converted = b
            } else {
                converted = nil
            }
            lock.withLock {
                if entries.count >= 512 {
                    entries = entries.filter { $0.value.source != nil }
                    if entries.count >= 512 { entries.removeAll() }
                }
                entries[id] = Entry(source: w, bf16: converted)
            }
            return converted
        }
    }

    static let bf16Cache = BF16WeightCache()

    private struct LaunchKey: Hashable {
        let tile: Tile
        let rows: Int
        let outputs: Int
        let xBF16: Bool
        let wBF16: Bool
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
        let useXBF16 = x.dtype == .bfloat16
        let xIn = useXBF16 ? x : (x.dtype == .float32 ? x : x.asType(.float32))
        let bf16 = bf16Cache.bf16Weight(for: w)
        let weight = bf16 ?? w
        let useBF16 = bf16 != nil
        let launch = launches.launch(
            LaunchKey(tile: tile, rows: m, outputs: n, xBF16: useXBF16, wBF16: useBF16)
        ) {
            tiledKernel.prepare(
                template: [
                    ("XT", xIn.dtype), ("XBF16", useXBF16),
                    ("WT", weight.dtype), ("WBF16", useBF16),
                    ("BM", tile.rows), ("BN", tile.columns), ("BK", tile.depth),
                    ("RM", tile.threadRows), ("RN", tile.threadColumns),
                ],
                grid: (
                    ((n + tile.columns - 1) / tile.columns) * tx,
                    ((m + tile.rows - 1) / tile.rows) * ty, 1
                ),
                threadGroup: (tx, ty, 1), outputShapes: [[m, n]], outputDTypes: [.float32])
        }
        return launch([xIn, weight])[0]
    }

    /// `x` `[M, K]` (BF16 or FP32), `w` `[N, K]` (FP32). Returns `[M, N]` FP32.
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray {
        let m = x.dim(0)
        let n = w.dim(0)
        if tilesActive {
            let chosen = Self.tile(outputs: n)
            if chosen.valid { return matmul(x, transposedWeight: w, tile: chosen) }
        }
        let xf = x.dtype == .float32 ? x : x.asType(.float32)
        return kernel(
            [xf, w],
            grid: (((n + 63) / 64) * 16, ((m + 63) / 64) * 16, 1), threadGroup: (16, 16, 1),
            outputShapes: [[m, n]], outputDTypes: [.float32]
        )[0]
    }
}
