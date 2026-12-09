// Inkling 2 prefill products on the M5 neural accelerators: barrier-free ping-pong NAX GEMM.
import Foundation
import MLX

/// Prefill `x @ w.T` (BF16/F16, FP32 acc) on M5 NAX: chunk-invariant `matmul` and
/// deterministic 0-ULP `fastMatmul` (`pp_32x128_1x4` default: 4 SGs, 0 B spill, 0 TG barriers).
enum Inkling2PrefillGEMM {
    private static func envFlag(_ name: String, default fallback: Bool = true) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        if fallback { return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true }
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }

    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM")
    static let fastEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_FAST_GEMM")
    static let tensorEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_TENSOR_GEMM")
    static let batchDown3Enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_BATCH_DOWN3")
    static let alignNPadEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_ALIGN_N")
    private static let logEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_LOG", default: false)
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable }
    static var fastActive: Bool { fastEnabled && active }

    static let rowFragments = 2, columnPairs = 1, rowGroups = 2, columnGroups = 4
    static var tileRows: Int { 16 * rowFragments * rowGroups }
    static var tileColumns: Int { 32 * columnPairs * columnGroups }
    static var threads: Int { 32 * rowGroups * columnGroups }

    static func covers(_ x: MLXArray, transposedWeight w: MLXArray) -> Bool {
        guard active, x.ndim >= 1, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return false }
        let k = x.dim(-1), rows = x.size / max(k, 1), n = w.dim(0)
        return k == w.dim(1) && k >= 32 && k % 32 == 0 && k <= (1 << 24) && rows > 0 && n > 0
            && rows <= Int(Int32.max) / max(tileRows, max(k, n)) && n <= Int(Int32.max) / max(k, 1)
    }

    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard covers(x, transposedWeight: w) else { return nil }
        let shape = x.shape, k = shape.last!, rows = x.size / k, n = w.dim(0)
        return runFast(x.reshaped(rows, k), weight: w, config: pp64x128)
            .reshaped(Array(shape.dropLast()) + [n])
    }

    struct FastConfig: Hashable, Sendable {
        let name: String
        let bm: Int; let bn: Int; let bk: Int; let wm: Int; let wn: Int; let swizMax: Int
        let sm: Int; let sn: Int; let useTensor: Bool; let syncK: Int
        var threads: Int { 32 * wm * wn }
    }

    private static let pp64x128 = FastConfig(
        name: "pp_64x128_2x4", bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, swizMax: 2, sm: 32, sn: 32, useTensor: false, syncK: 0)
    private static let pp64x64 = FastConfig(
        name: "pp_64x64_2x2", bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 3, sm: 32, sn: 32, useTensor: false, syncK: 0)
    private static let pp32x128 = FastConfig(
        name: "pp_32x128_1x4", bm: 32, bn: 128, bk: 32, wm: 1, wn: 4, swizMax: 3, sm: 32, sn: 32, useTensor: false, syncK: 0)
    private static let t64x128_2x4 = FastConfig(
        name: "t_64x128_2x4_k64", bm: 64, bn: 128, bk: 64, wm: 2, wn: 4, swizMax: 2, sm: 32, sn: 32, useTensor: true, syncK: 4)
    private static let t64x128_2x2 = FastConfig(
        name: "t_64x128_2x2_k64", bm: 64, bn: 128, bk: 64, wm: 2, wn: 2, swizMax: 3, sm: 32, sn: 64, useTensor: true, syncK: 4)
    private static let t32x128_1x4 = FastConfig(
        name: "t_32x128_1x4_k64", bm: 32, bn: 128, bk: 64, wm: 1, wn: 4, swizMax: 3, sm: 32, sn: 32, useTensor: true, syncK: 4)
    private static let t64x64_2x2 = FastConfig(
        name: "t_64x64_2x2_k64", bm: 64, bn: 64, bk: 64, wm: 2, wn: 2, swizMax: 3, sm: 32, sn: 32, useTensor: true, syncK: 4)

    /// Proven zero-spill NAX configs (both ping-pong `pp_*` and hardware `tensor_inline` `t_*`).
    static let fastCandidates: [FastConfig] = [
        t64x128_2x4, t64x128_2x2, t32x128_1x4, t64x64_2x2, pp32x128, pp64x64, pp64x128,
    ]

    private static let envFastConfig: (forced: Bool, config: FastConfig?) = {
        let env = ProcessInfo.processInfo.environment
        guard let raw = (env["DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_CFG"] ?? env["DARKBLOOM_INKLING2_PREFILL_GEMM_MODE"])?
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty
        else { return (false, nil) }
        if raw.lowercased() == "mlx" { return (true, nil) }
        if let hit = fastCandidates.first(where: { $0.name == raw }) { return (true, hit) }
        return (false, nil)
    }()

    private struct FastLaunchKey: Hashable {
        let config: FastConfig; let m: Int; let n: Int; let k: Int; let swiz: Int; let dtype: DType
    }

    private final class FastLaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [FastLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: FastLaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count >= 4096 { cache.removeAll() }
                let built = make(); cache[key] = built; return built
            }
        }
    }

    private static let fastLaunches = FastLaunchCache()

    private static func runFast(_ xFlat: MLXArray, weight w: MLXArray, config: FastConfig) -> MLXArray {
        let m = xFlat.dim(0), k = xFlat.dim(1), n = w.dim(0)
        let tilesM = (m + config.bm - 1) / config.bm, tilesN = (n + config.bn - 1) / config.bn
        let swiz: Int
        if config.swizMax >= 3 && tilesM >= 8 && tilesN >= 2 {
            swiz = 3
        } else if tilesM >= 4 && tilesN >= 4 {
            swiz = 2
        } else {
            swiz = 0
        }
        let launch = fastLaunches.launch(
            FastLaunchKey(config: config, m: m, n: n, k: k, swiz: swiz, dtype: xFlat.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * config.threads, gy = (tilesM + span - 1) / span
            if config.useTensor {
                return tensorFastKernel.prepare(
                    template: [
                        ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz),
                        ("WM", config.wm), ("WN", config.wn), ("SM", config.sm), ("SN", config.sn),
                        ("BK", config.bk), ("SYNC_K", config.syncK),
                        ("ALIGN_M", m % config.bm == 0), ("ALIGN_N", n % config.bn == 0),
                    ],
                    grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            return ppFastKernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz),
                    ("WM", config.wm), ("WN", config.wn),
                    ("ALIGN_M", m % config.bm == 0), ("ALIGN_N", n % config.bn == 0),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    /// Deterministic pinned selection with one-shot 0-ULP parity guard + pipeline warm per shape.
    private final class FastResolver: @unchecked Sendable {
        struct ShapeKey: Hashable { let n: Int; let k: Int; let dtype: DType }
        private let lock = NSLock()
        private var cache: [ShapeKey: FastConfig?] = [:]

        func resolve(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let chosen = verifyAndWarm(m: m, weight: w, dtype: dtype)
            return lock.withLock {
                if let existing = cache[key] { return existing }
                cache[key] = chosen; return chosen
            }
        }

        private func verifyAndWarm(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            let n = w.dim(0), k = w.dim(1), max512 = max(512, n)
            let benchM = (k < 3 * max512) ? 512 : m
            if Inkling2PrefillGEMM.envFastConfig.forced {
                guard let cfg = Inkling2PrefillGEMM.envFastConfig.config, k % cfg.bk == 0 else { return nil }
                let xSynth = sin((MLXArray(0 ..< (benchM * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                    .asType(dtype).reshaped(benchM, k)
                eval(xSynth, w)
                eval(Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg))
                Memory.clearCache()
                return cfg
            }
            let candidates: [FastConfig] = (Inkling2PrefillGEMM.tensorEnabled && k % 64 == 0)
                ? [Inkling2PrefillGEMM.t64x128_2x4, Inkling2PrefillGEMM.t64x128_2x2,
                   Inkling2PrefillGEMM.t32x128_1x4, Inkling2PrefillGEMM.pp32x128]
                : [Inkling2PrefillGEMM.pp32x128]
            let xSynth = sin((MLXArray(0 ..< (benchM * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                .asType(dtype).reshaped(benchM, k)
            eval(xSynth, w)
            let maxBM = max(benchM, n)
            // Batch=2 bypasses MLX's batch_size==1 split-K heuristic so parity verifies exact linear-K NAX.
            let ref = (maxBM <= 1024 && k > 2 * maxBM)
                ? MLX.matmul(stacked([xSynth, xSynth], axis: 0), w.T)[0]
                : MLX.matmul(xSynth, w.T)
            eval(ref)
            let refU16 = ref.view(dtype: .uint16)
            var bestCfg: FastConfig? = nil
            var bestTime = Double.infinity
            for cfg in candidates where k % cfg.bk == 0 {
                let out = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg)
                eval(out)
                let ok = (out.view(dtype: .uint16) .== refU16).all().item(Bool.self)
                guard ok else { continue }
                if candidates.count == 1 {
                    bestCfg = cfg
                    break
                }
                var times = [Double]()
                for _ in 0 ..< 3 {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let y = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg)
                    eval(y)
                    times.append(CFAbsoluteTimeGetCurrent() - t0)
                }
                times.sort()
                if times[1] < bestTime {
                    bestTime = times[1]
                    bestCfg = cfg
                }
            }
            if Inkling2PrefillGEMM.logEnabled {
                fputs("[prefill-gemm] \(benchM)x\(n)x\(k) chosen=\(bestCfg?.name ?? "mlx")\n", stderr)
            }
            Memory.clearCache()
            return bestCfg
        }
    }

    private static let fastResolver = FastResolver()

    private static func matchesRegularNAX(rows: Int, n: Int, k: Int) -> Bool {
        let maxMN = max(rows, n)
        return k >= 32 && k % 32 == 0 && k <= (1 << 24) && rows > 64 && n > 64 && n <= 16384
            && k < 3 * maxMN
            && rows <= Int(Int32.max) / max(k, n) && n <= Int(Int32.max) / max(k, 1)
    }

    static func warmFast(weight w: MLXArray) {
        guard fastActive, w.ndim == 2, w.dtype == .bfloat16 || w.dtype == .float16 else { return }
        guard matchesRegularNAX(rows: 512, n: w.dim(0), k: w.dim(1)) else { return }
        _ = fastResolver.resolve(m: 512, weight: w, dtype: w.dtype)
    }

    static func fastMatmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard fastActive, x.ndim >= 2, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let shape = x.shape, k = shape.last!, rows = x.size / max(k, 1), n = w.dim(0)
        guard k == w.dim(1), matchesRegularNAX(rows: rows, n: n, k: k),
            let config = fastResolver.resolve(m: rows, weight: w, dtype: x.dtype)
        else { return nil }
        return runFast(x.reshaped(rows, k), weight: w, config: config)
            .reshaped(Array(shape.dropLast()) + [n])
    }

    // MARK: - Batched 3-Down-Proj (`steel_gemm_thin_nax` KS=4, 96 TGs vs 3x32 TGs)

    private struct Down3Key: Hashable {
        let m: Int; let n: Int; let k: Int; let dtype: DType
    }

    private final class Down3Cache: @unchecked Sendable {
        struct ShapeKey: Hashable { let n: Int; let k: Int; let dtype: DType }
        private let lock = NSLock()
        private var resolved: [ShapeKey: Bool] = [:]
        private var launches: [Down3Key: MLXFast.MLXFastKernel.Launch] = [:]
        func allowed(_ key: ShapeKey, _ verify: () -> Bool) -> Bool {
            if let hit = lock.withLock({ resolved[key] }) { return hit }
            let ok = verify()
            return lock.withLock {
                if let existing = resolved[key] { return existing }
                resolved[key] = ok
                return ok
            }
        }
        func launch(_ key: Down3Key, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = launches[key] { return hit }
                if launches.count >= 1024 { launches.removeAll() }
                let built = make(); launches[key] = built; return built
            }
        }
    }

    private static let down3Cache = Down3Cache()

    private static func runBatchedDown3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray) {
        let m = x0.dim(0), k = x0.dim(1), n = w0.dim(0)
        let launch = down3Cache.launch(Down3Key(m: m, n: n, k: k, dtype: x0.dtype)) {
            let tm = (m + 31) / 32, tn = (n + 31) / 32
            return batchedDown3Kernel.prepare(
                template: [
                    ("T", x0.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (3 * tm * tn * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, n], [m, n], [m, n]],
                outputDTypes: [x0.dtype, x0.dtype, x0.dtype])
        }
        let ys = launch([x0, x1, x2, w0, w1, w2])
        return (ys[0], ys[1], ys[2])
    }

    private static func down3Allowed(w0: MLXArray, w1: MLXArray, w2: MLXArray) -> Bool {
        guard batchDown3Enabled, fastActive, w0.ndim == 2, w1.shape == w0.shape, w2.shape == w0.shape,
            w0.dtype == .bfloat16 || w0.dtype == .float16, w1.dtype == w0.dtype, w2.dtype == w0.dtype
        else { return false }
        let n = w0.dim(0), k = w0.dim(1)
        guard n >= 32, n <= 128, k >= 256, k % 64 == 0 else { return false }
        return down3Cache.allowed(Down3Cache.ShapeKey(n: n, k: k, dtype: w0.dtype)) {
            let m = 512
            let x0 = sin((MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0013)) - Float(0.3))
                .asType(w0.dtype).reshaped(m, k)
            let x1 = cos((MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0017)) + Float(0.2))
                .asType(w0.dtype).reshaped(m, k)
            let x2 = sin((MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0019)) + Float(0.5))
                .asType(w0.dtype).reshaped(m, k)
            eval(x0, x1, x2, w0, w1, w2)
            let (r0, r1, r2) = (MLX.matmul(x0, w0.T), MLX.matmul(x1, w1.T), MLX.matmul(x2, w2.T))
            let (o0, o1, o2) = runBatchedDown3(x0, x1, x2, w0: w0, w1: w1, w2: w2)
            eval(r0, r1, r2, o0, o1, o2)
            let exact = (o0.view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                && (o1.view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(Bool.self)
                && (o2.view(dtype: .uint16) .== r2.view(dtype: .uint16)).all().item(Bool.self)
            var faster = false
            if exact {
                var tRef = [Double](), tNew = [Double]()
                for _ in 0 ..< 3 {
                    let s0 = CFAbsoluteTimeGetCurrent()
                    let a0 = MLX.matmul(x0, w0.T), a1 = MLX.matmul(x1, w1.T), a2 = MLX.matmul(x2, w2.T)
                    eval(a0, a1, a2)
                    tRef.append(CFAbsoluteTimeGetCurrent() - s0)
                    let s1 = CFAbsoluteTimeGetCurrent()
                    let (b0, b1, b2) = runBatchedDown3(x0, x1, x2, w0: w0, w1: w1, w2: w2)
                    eval(b0, b1, b2)
                    tNew.append(CFAbsoluteTimeGetCurrent() - s1)
                }
                tRef.sort(); tNew.sort()
                faster = tNew[1] < tRef[1]
            }
            Memory.clearCache()
            return exact && faster
        }
    }

    static func warmBatchedDown3(w0: MLXArray, w1: MLXArray, w2: MLXArray) {
        _ = down3Allowed(w0: w0, w1: w1, w2: w2)
    }

    static func batchedDown3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard x0.ndim >= 2, x1.shape == x0.shape, x2.shape == x0.shape,
            x0.dtype == w0.dtype, x1.dtype == w0.dtype, x2.dtype == w0.dtype
        else { return nil }
        let shape = x0.shape, k = shape.last!, rows = x0.size / max(k, 1), n = w0.dim(0)
        guard rows >= 32, k == w0.dim(1), down3Allowed(w0: w0, w1: w1, w2: w2) else { return nil }
        let (y0, y1, y2) = runBatchedDown3(
            x0.reshaped(rows, k), x1.reshaped(rows, k), x2.reshaped(rows, k),
            w0: w0, w1: w1, w2: w2)
        let outShape = Array(shape.dropLast()) + [n]
        return (y0.reshaped(outShape), y1.reshaped(outShape), y2.reshaped(outShape))
    }

    // MARK: - Kernel

    private static let ppFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_pp64x128",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * (WN * 32) + (int(sg) % WN) * 32;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
const device T* ap = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
const bool fullN = ALIGN_N || (c0 + 31 < N);
const device T* bp = fullN ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
const int bo0 = fullN ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
const int bo1 = fullN ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
const int bo2 = fullN ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
const int bo3 = fullN ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 32; k0 += 32) {
    dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
    dg::mma<T>(c00, c01, a0, b0_0, b0_1);
    dg::load_frag(a0, ap + 16, ao0, ao1);
    dg::mma<T>(c10, c11, a1, b0_0, b0_1);
    dg::load_frag(a1, ap + 16, ao2, ao3);
    ap += 32; bp += 32;
    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
    dg::mma<T>(c00, c01, a0, b1_0, b1_1);
    dg::load_frag(a0, ap, ao0, ao1);
    dg::mma<T>(c10, c11, a1, b1_0, b1_1);
    dg::load_frag(a1, ap, ao2, ao3);
}
dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
dg::mma<T>(c00, c01, a0, b0_0, b0_1);
dg::load_frag(a0, ap + 16, ao0, ao1);
dg::mma<T>(c10, c11, a1, b0_0, b0_1);
dg::load_frag(a1, ap + 16, ao2, ao3);
dg::mma<T>(c00, c01, a0, b1_0, b1_1);
dg::mma<T>(c10, c11, a1, b1_0, b1_1);
dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
"""#,
        header: header, ensureRowContiguous: true)

    private static let tensorHeader = #"""
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

"""#

    private static let tensorFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_tensor_nax",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
using extents_t = metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>;
using strides_t = metal::array<int, 2>;
using tensor_t  = metal::tensor<device T, extents_t, metal::tensor_inline>;

const uint sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ)
    + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ)
    : int(threadgroup_position_in_grid.x);
const int bm0 = ty * (WM * SM), bn0 = tx * (WN * SN);
if (bm0 >= M || bn0 >= N) return;
const int r0 = bm0 + (int(sg) / WN) * SM;
const int c0 = bn0 + (int(sg) % WN) * SN;
if constexpr (!ALIGN_M || !ALIGN_N) {
    if (r0 >= M || c0 >= N) return;
}
const bool inside = (ALIGN_M || r0 + SM <= M) && (ALIGN_N || c0 + SN <= N);
const int rows = inside ? SM : min(SM, M - r0);
const int cols = inside ? SN : min(SN, N - c0);

const device T* xp = x + size_t(r0) * K;
const device T* wp = w + size_t(c0) * K;
device T* yp = y + size_t(r0) * N + c0;

tensor_t tA(const_cast<device T*>(xp), extents_t(K, rows), strides_t{1, K});
tensor_t tB(const_cast<device T*>(wp), extents_t(K, cols), strides_t{1, K});
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    SM, SN, BK, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

auto sA0 = tA.template slice<BK, SM>(0, 0);
auto sB0 = tB.template slice<BK, SN>(0, 0);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(sA0)>,
    metal::remove_addrspace_t<decltype(sB0)>, float>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

if (inside) {
    #pragma clang loop unroll(disable)
    for (int k0 = 0; k0 < K; k0 += BK) {
        if constexpr (SYNC_K > 0 && ALIGN_M && ALIGN_N && (WM * WN > 1)) {
            if (((k0 / BK) & (SYNC_K - 1)) == 0) threadgroup_barrier(mem_flags::mem_none);
        }
        auto sA = tA.template slice<BK, SM>(k0, 0);
        auto sB = tB.template slice<BK, SN>(k0, 0);
        op.run(sA, sB, cT);
    }
} else {
    #pragma clang loop unroll(disable)
    for (int k0 = 0; k0 < K; k0 += BK) {
        tensor_t vA(const_cast<device T*>(xp + k0), extents_t(BK, rows), strides_t{1, K});
        tensor_t vB(const_cast<device T*>(wp + k0), extents_t(BK, cols), strides_t{1, K});
        op.run(vA, vB, cT);
    }
}

auto cOut = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(sA0)>,
    metal::remove_addrspace_t<decltype(sB0)>, T>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cOut[i] = static_cast<T>(cT[i]);
tensor_t tD(yp, extents_t(cols, rows), strides_t{1, N});
if (inside) {
    auto dSlice = tD.template slice<SN, SM>(0, 0);
    cOut.store(dSlice);
} else {
    cOut.store(tD);
}
"""#,
        header: tensorHeader, ensureRowContiguous: true)

    private static let batchedDown3Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_batched_down3_nax",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
using extents_t = metal::dextents<int, 2>;
using strides_t = metal::array<int, 2>;
using tensor_t  = metal::tensor<device T, extents_t, metal::tensor_inline>;
using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

constexpr int TSM = 32, TSN = 32, BK = 64, KS = 4;
const int M = int(x0_shape[0]);
const int tiles_m = (M + TSM - 1) / TSM;
const int raw_tg = int(threadgroup_position_in_grid.x);
const int q = raw_tg % 3;
const int tgp = raw_tg / 3;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;
const int k_group = int(simdgroup_index_in_threadgroup);

int m_off = tile_m * TSM;
int n_off = tile_n * TSN;
const bool active = (ALIGN_M || m_off < M) && (ALIGN_N || n_off < N);
if (!ALIGN_M && m_off + TSM > M && M >= TSM) m_off = M - TSM;
if (!ALIGN_N && n_off + TSN > N && N >= TSN) n_off = N - TSN;
const bool inside = (ALIGN_M || m_off + TSM <= M) && (ALIGN_N || n_off + TSN <= N);
const int rows = active ? (M - m_off) : 0;
const int cols = active ? (N - n_off) : 0;

const device T* A = ((q == 0) ? x0 : ((q == 1) ? x1 : x2)) + size_t(m_off) * K;
const device T* B = ((q == 0) ? w0 : ((q == 1) ? w1 : w2)) + size_t(n_off) * K;
device T* D = ((q == 0) ? y0 : ((q == 1) ? y1 : y2)) + size_t(m_off) * N + n_off;

tensor_t tA(const_cast<device T*>(A), extents_t(K, rows), strides_t{1, K});
tensor_t tB(const_cast<device T*>(B), extents_t(K, cols), strides_t{1, K});

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, BK, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

auto a0 = tA.template slice<BK, TSM>(0, 0);
auto b0 = tB.template slice<BK, TSN>(0, 0);
auto Dacc = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(a0)>,
    metal::remove_addrspace_t<decltype(b0)>, float>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < Dacc.get_capacity(); ++i) if (Dacc.is_valid_element(i)) Dacc[i] = 0.0f;
auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();

const int k_iters = (K / BK + KS - 1) / KS;
#pragma clang loop unroll(disable)
for (int it = 0; it < k_iters; ++it) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (!active || k >= K) continue;
    if (inside) {
        auto a = tA.template slice<BK, TSM>(k, 0);
        Areg.load(a);
        auto b = tB.template slice<BK, TSN>(k, 0);
        op.run(Areg, b, Dacc);
    } else {
        tensor_t vA(const_cast<device T*>(A + k), extents_t(BK, min(TSM, rows)), strides_t{1, K});
        tensor_t vB(const_cast<device T*>(B + k), extents_t(BK, min(TSN, cols)), strides_t{1, K});
        op.run(vA, vB, Dacc);
    }
}

threadgroup float partials[(KS - 1) * TSM * TSN];
if (active && k_group > 0) {
    tg_tensor_t tP(partials + (k_group - 1) * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
    Dacc.store(tP);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (active && k_group == 0) {
    for (int g = 0; g < KS - 1; ++g) {
        tg_tensor_t tP(partials + g * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>,
            metal::remove_addrspace_t<decltype(b0)>, float>();
        part.load(tP);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < Dacc.get_capacity(); ++i) if (Dacc.is_valid_element(i)) Dacc[i] += part[i];
    }
    auto Dout = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>,
        metal::remove_addrspace_t<decltype(b0)>, T>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < Dacc.get_capacity(); ++i) if (Dacc.is_valid_element(i)) Dout[i] = static_cast<T>(Dacc[i]);
    tensor_t tD(D, extents_t(min(TSN, cols), min(TSM, rows)), strides_t{1, N});
    if (inside) {
        auto dSlice = tD.template slice<TSN, TSM>(0, 0);
        Dout.store(dSlice);
    } else {
        Dout.store(tD);
    }
}
"""#,
        header: tensorHeader, ensureRowContiguous: true)

    /// Ends with a newline: MLX appends the kernel signature right after it.
    static let header = #"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
namespace dg {
using namespace metal;
inline short2 coord(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) | short((lane >> 1) & 3);
    const short fn = short(((qid & 2) | short(lane & 1)) * 4);
    return short2(fn, fm);
}
template <typename T>
inline void load_frag(thread vec<T, 8>& out, const device T* base, int o0, int o1) {
    const vec<T, 4> v0 = *(const device vec<T, 4>*)(base + o0);
    const vec<T, 4> v1 = *(const device vec<T, 4>*)(base + o1);
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; j++) { out[j] = v0[j]; out[4 + j] = v1[j]; }
}
template <typename T>
inline void load_pair(
    thread vec<T, 8>& out0, thread vec<T, 8>& out1,
    const device T* base, int o0, int o1, int o2, int o3) {
    load_frag(out0, base, o0, o1);
    load_frag(out1, base, o2, o3);
}
template <typename AT>
inline void mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1, thread const vec<AT, 8>& a,
                thread const vec<AT, 8>& b0, thread const vec<AT, 8>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<AT, AT, float>();
    auto tb = op.template get_right_input_cooperative_tensor<AT, AT, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { ta[i] = a[i]; tb[i] = b0[i]; tb[8 + i] = b1[i]; tc[i] = c0[i]; tc[8 + i] = c1[i]; }
    op.run(ta, tb, tc);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}
template <typename T, int N, bool ALIGN_M, bool ALIGN_N>
inline void store_frag16x32(
    device T* y, int M, int r0, int c0, short2 fc,
    thread const vec<float, 8>& c0f, thread const vec<float, 8>& c1f) {
    if (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
        device T* d0 = y + size_t(r0 + int(fc.y)) * N + (c0 + int(fc.x));
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
            device T* dr = d0 + size_t(i * 8) * N;
            vec<T, 4> o0, o1;
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) {
                o0[j] = static_cast<T>(c0f[i * 4 + j]);
                o1[j] = static_cast<T>(c1f[i * 4 + j]);
            }
            *(device vec<T, 4>*)(dr) = o0;
            *(device vec<T, 4>*)(dr + 16) = o1;
        }
    } else {
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
            const int r = r0 + int(fc.y) + i * 8;
            if (!ALIGN_M && r >= M) continue;
            device T* dr = y + size_t(r) * N;
            const int n0 = c0 + int(fc.x), n1 = n0 + 16;
            if ((N % 4 == 0) && (ALIGN_N || n0 + 3 < N)) {
                vec<T, 4> o0;
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) o0[j] = static_cast<T>(c0f[i * 4 + j]);
                *(device vec<T, 4>*)(dr + n0) = o0;
            } else {
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) if (n0 + j < N) dr[n0 + j] = static_cast<T>(c0f[i * 4 + j]);
            }
            if ((N % 4 == 0) && (ALIGN_N || n1 + 3 < N)) {
                vec<T, 4> o1;
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) o1[j] = static_cast<T>(c1f[i * 4 + j]);
                *(device vec<T, 4>*)(dr + n1) = o1;
            } else {
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) if (n1 + j < N) dr[n1 + j] = static_cast<T>(c1f[i * 4 + j]);
            }
        }
    }
}
}  // namespace dg

"""#
}

extension Inkling2Diagnostics {
    /// Bench hook: runs `body` with the fixed-tile prefill GEMM on or off
    /// (when off, prefill products take the padded fixed-row MLX calls).
    public static func withPrefillGEMM<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        try Inkling2PrefillGEMM.$override.withValue(enabled, operation: body)
    }
}
