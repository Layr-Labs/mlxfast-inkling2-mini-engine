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
    static let alignNPadEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_ALIGN_N")
    static let kvSplitEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_KVSPLIT")
    private static let qkvGateDownEnabled = envFlag("DARKBLOOM_INKLING2_PREFILL_QKV_GATEDOWN_1L")
    private static var kvSplitActive: Bool { kvSplitEnabled }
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
        var threads: Int { 32 * wm * wn }
    }

    private static let pp64x128 = FastConfig(
        name: "pp_64x128_2x4", bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, swizMax: 2)
    private static let pp64x64 = FastConfig(
        name: "pp_64x64_2x2", bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 3)
    private static let pp32x128 = FastConfig(
        name: "pp_32x128_1x4", bm: 32, bn: 128, bk: 32, wm: 1, wn: 4, swizMax: 3)

    /// Proven zero-spill barrier-free ping-pong NAX configs (`pp_32x128_1x4` 4-SG default).
    static let fastCandidates: [FastConfig] = [pp32x128, pp64x64, pp64x128]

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
            let candidate: FastConfig? = Inkling2PrefillGEMM.envFastConfig.forced
                ? Inkling2PrefillGEMM.envFastConfig.config
                : Inkling2PrefillGEMM.pp32x128
            guard let cfg = candidate, k % cfg.bk == 0 else { return nil }
            let xSynth = sin((MLXArray(0 ..< (benchM * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                .asType(dtype).reshaped(benchM, k)
            eval(xSynth, w)
            let out = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg)
            let ok: Bool
            if Inkling2PrefillGEMM.envFastConfig.forced {
                eval(out); ok = true
            } else {
                let maxBM = max(benchM, n)
                // Batch=2 bypasses MLX's batch_size==1 split-K heuristic so parity verifies exact linear-K NAX.
                let ref = (maxBM <= 1024 && k > 2 * maxBM)
                    ? MLX.matmul(stacked([xSynth, xSynth], axis: 0), w.T)[0]
                    : MLX.matmul(xSynth, w.T)
                eval(out, ref)
                ok = (out.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(Bool.self)
            }
            if Inkling2PrefillGEMM.logEnabled {
                fputs("[prefill-gemm] \(benchM)x\(n)x\(k) pinned=\(ok ? cfg.name : "mlx") parity=\(ok ? "ok" : "fallback")\n", stderr)
            }
            Memory.clearCache()
            return ok ? cfg : nil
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
        guard k == w.dim(1) else { return nil }
        if matchesRegularNAX(rows: rows, n: n, k: k),
            let config = fastResolver.resolve(m: rows, weight: w, dtype: x.dtype)
        {
            return runFast(x.reshaped(rows, k), weight: w, config: config)
                .reshaped(Array(shape.dropLast()) + [n])
        }
        // pp parity rejected (MLX uses NAX split-K for this shape): reproduce MLX's split-K bits in one launch.
        if kvSplitActive, let np = splitPartitions(rows: rows, n: n, k: k),
            splitResolver.ok(m: rows, weight: w, dtype: x.dtype, partitions: np)
        {
            return runSplit(x.reshaped(rows, k), weight: w, partitions: np)
                .reshaped(Array(shape.dropLast()) + [n])
        }
        return nil
    }

    // MARK: - Exact split-K (mirrors MLX steel_gemm_splitk_nax: bm64 bn64 bk256, 2x2 SGs)

    /// Number of K partitions MLX's NAX split-K uses for batch-1 `x @ w.T`, or nil if not covered here.
    static func splitPartitions(rows: Int, n: Int, k: Int) -> Int? {
        let maxMN = max(rows, n)
        guard rows > 64, n > 64, k % 32 == 0, k <= 4096,
            k >= 3 * maxMN || (maxMN <= 1024 && k > 2 * maxMN)
        else { return nil }
        let psz = splitPartitionSize(k: k)
        let np = (k + psz - 1) / psz
        return (psz % 32 == 0 && np == 2) ? np : nil
    }

    static func splitPartitionSize(k: Int) -> Int { k <= 1024 ? k / 2 : (k <= 2048 ? 1024 : 2048) }

    private struct SplitKey: Hashable { let m: Int; let n: Int; let k: Int; let np: Int; let dtype: DType }
    private final class SplitLaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [SplitKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: SplitKey, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                let built = make(); cache[key] = built; return built
            }
        }
    }
    private static let splitLaunches = SplitLaunchCache()

    private static func runSplit(_ xFlat: MLXArray, weight w: MLXArray, partitions np: Int) -> MLXArray {
        let m = xFlat.dim(0), k = xFlat.dim(1), n = w.dim(0)
        let psz = splitPartitionSize(k: k)
        let tilesM = (m + 63) / 64, tilesN = (n + 63) / 64
        let swiz = (tilesM >= 4 && tilesN >= 4) ? 2 : 0
        let launch = splitLaunches.launch(SplitKey(m: m, n: n, k: k, np: np, dtype: xFlat.dtype)) {
            let span = 1 << swiz
            let threads = 128 * np
            return ppSplitKernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz), ("NP", np), ("PSZ", psz), ("WM", 2), ("WN", 2),
                    ("ALIGN_M", m % 64 == 0), ("ALIGN_N", n % 64 == 0),
                ],
                grid: ((tilesN * span) * threads, (tilesM + span - 1) / span, 1),
                threadGroup: (threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    private final class SplitResolver: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [SplitKey: Bool] = [:]
        func ok(m: Int, weight w: MLXArray, dtype: DType, partitions np: Int) -> Bool {
            let key = SplitKey(m: m, n: w.dim(0), k: w.dim(1), np: np, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let n = key.n, k = key.k
            let xSynth = sin((MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                .asType(dtype).reshaped(m, k)
            eval(xSynth, w)
            let out = Inkling2PrefillGEMM.runSplit(xSynth, weight: w, partitions: np)
            let ref = MLX.matmul(xSynth, w.T)
            eval(out, ref)
            let good = (out.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(Bool.self)
            if Inkling2PrefillGEMM.logEnabled || !good {
                fputs("[prefill-gemm] splitk \(m)x\(n)x\(k) np=\(np) parity=\(good ? "ok" : "fallback")\n", stderr)
            }
            Memory.clearCache()
            return lock.withLock { cache[key] = good; return good }
        }
    }
    private static let splitResolver = SplitResolver()

    // MARK: - Gate-down triple (mirrors MLX steel_gemm_thin_nax sn1 ks4: 32x32 blocks, 4 interleaved K groups)

    /// `DARKBLOOM_INKLING2_PF_GATE3DOWN=0` keeps the three separate `MLX.matmul` gate-down products.
    static let gate3DownEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_GATE3DOWN")

    private struct Gate3Key: Hashable { let m: Int; let n: Int; let k: Int; let dtype: DType }
    private struct Gate3Shape: Hashable { let n: Int; let k: Int; let dtype: DType }
    private final class Gate3State: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Gate3Key: MLXFast.MLXFastKernel.Launch] = [:]
        private var verdicts: [Gate3Shape: Bool] = [:]
        func launch(_ key: Gate3Key, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = launches[key] { return hit }
                if launches.count >= 256 { launches.removeAll() }
                let built = make(); launches[key] = built; return built
            }
        }
        func verdict(_ key: Gate3Shape) -> Bool? { lock.withLock { verdicts[key] } }
        func setVerdict(_ key: Gate3Shape, _ good: Bool) -> Bool {
            lock.withLock {
                if let existing = verdicts[key] { return existing }
                verdicts[key] = good; return good
            }
        }
    }
    private static let gate3State = Gate3State()

    private static func runGate3(_ xs: [MLXArray], _ ws: [MLXArray]) -> [MLXArray] {
        let m = xs[0].dim(0), k = xs[0].dim(1), n = ws[0].dim(0), dtype = xs[0].dtype
        let launch = gate3State.launch(Gate3Key(m: m, n: n, k: k, dtype: dtype)) {
            gate3Kernel.prepare(
                template: [("T", dtype), ("N", n), ("K", k)],
                grid: ((n / 32) * 128, m / 32, 3), threadGroup: (128, 1, 1),
                outputShapes: [[m, n], [m, n], [m, n]],
                outputDTypes: [dtype, dtype, dtype])
        }
        return launch(xs + ws)
    }

    /// One-shot 0-ULP parity guard against the three `MLX.matmul` calls it replaces, keyed by
    /// (N, K, dtype) only: the K order of an output never depends on the row count below 2048.
    private static func gate3Verified(ws: [MLXArray], k: Int, dtype: DType) -> Bool {
        let n = ws[0].dim(0)
        let shape = Gate3Shape(n: n, k: k, dtype: dtype)
        if let hit = gate3State.verdict(shape) { return hit }
        let m = 512
        let xs: [MLXArray] = (0 ..< 3).map { j in
            sin((MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0017)) - Float(0.4) - Float(j) * Float(0.37))
                .asType(dtype).reshaped(m, k)
        }
        eval(xs + ws)
        let out = runGate3(xs, ws)
        let refs: [MLXArray] = (0 ..< 3).map { j in
            MLX.matmul(xs[j].reshaped(1, m, k), ws[j].T).reshaped(m, n)
        }
        eval(out + refs)
        var good = true
        for j in 0 ..< 3 {
            good = good
                && (out[j].view(dtype: .uint16) .== refs[j].view(dtype: .uint16)).all().item(Bool.self)
        }
        if logEnabled || !good {
            fputs("[prefill-gemm] gate3down 512x\(n)x\(k) parity=\(good ? "ok" : "fallback")\n", stderr)
        }
        Memory.clearCache()
        return gate3State.setVerdict(shape, good)
    }

    /// The three message-gate down products `x_j @ w_j.T` (N = 32 or 64) of one prompt visit in one
    /// launch, with MLX's thin-NAX bits per output; nil when not covered (callers keep `MLX.matmul`).
    static func gateDown3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        weights w0: MLXArray, _ w1: MLXArray, _ w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard gate3DownEnabled, fastActive, !Inkling2RowExact.active, !Inkling2RowExact.invariantPrefill
        else { return nil }
        let dtype = x0.dtype, shape = x0.shape
        guard dtype == .bfloat16 || dtype == .float16,
            shape.count == 2 || (shape.count == 3 && shape[0] == 1),
            x1.shape == shape, x2.shape == shape, x1.dtype == dtype, x2.dtype == dtype
        else { return nil }
        let k = shape[shape.count - 1], rows = shape[shape.count - 2]
        let ws = [w0, w1, w2], n = w0.ndim == 2 ? w0.dim(0) : 0
        guard n == 32 || n == 64, rows >= 64, rows < 2048, rows % 32 == 0, k >= 256, k % 64 == 0, k <= (1 << 20),
            ws.allSatisfy({ $0.ndim == 2 && $0.dim(0) == n && $0.dim(1) == k && $0.dtype == dtype }),
            gate3Verified(ws: ws, k: k, dtype: dtype)
        else { return nil }
        let out = runGate3([x0, x1, x2].map { $0.reshaped(rows, k) }, ws)
        let outShape = Array(shape.dropLast()) + [n]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape), out[2].reshaped(outShape))
    }

    private static let gate3Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate3_down",
        inputNames: ["gx0", "gx1", "gx2", "gw0", "gw1", "gw2"], outputNames: ["gy0", "gy1", "gy2"],
        source: #"""
const uint lane = thread_index_in_simdgroup;
const int part = int(simdgroup_index_in_threadgroup);
const int M = int(gx0_shape[0]);
const int gate = int(threadgroup_position_in_grid.z);
const int r0 = int(threadgroup_position_in_grid.y) * 32, c0 = int(threadgroup_position_in_grid.x) * 32;
if (r0 >= M || c0 >= N) return;
const device T* xa = (gate == 0) ? gx0 : ((gate == 1) ? gx1 : gx2);
const device T* wb = (gate == 0) ? gw0 : ((gate == 1) ? gw1 : gw2);
device T* yo = (gate == 0) ? gy0 : ((gate == 1) ? gy1 : gy2);
threadgroup float tgbuf[3 * 1024];
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
const short2 fc = dg::coord(lane);
const device T* ap = xa + size_t(r0 + int(fc.y)) * K + int(fc.x);
const device T* bp = wb + size_t(c0 + int(fc.y)) * K + int(fc.x);
vec<T, 8> a0, a1, b0, b1;
_Pragma("clang loop unroll(disable)")
for (int k0 = part * 64; k0 < K; k0 += 256) {
    _Pragma("clang loop unroll(full)")
    for (int kk = 0; kk < 64; kk += 16) {
        dg::load_pair(a0, a1, ap + (k0 + kk), 0, 8 * K, 16 * K, 24 * K);
        dg::load_pair(b0, b1, bp + (k0 + kk), 0, 8 * K, 16 * K, 24 * K);
        dg::mma<T>(c00, c01, a0, b0, b1);
        dg::mma<T>(c10, c11, a1, b0, b1);
    }
}
if (part > 0) {
    threadgroup float* dst = tgbuf + (part - 1) * 1024 + lane;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; i++) {
        dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
        dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part == 0) {
    _Pragma("clang loop unroll(disable)")
    for (int p = 1; p < 4; p++) {
        threadgroup float* src = tgbuf + (p - 1) * 1024 + lane;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 8; i++) {
            c00[i] += src[(0 * 8 + i) * 32]; c01[i] += src[(1 * 8 + i) * 32];
            c10[i] += src[(2 * 8 + i) * 32]; c11[i] += src[(3 * 8 + i) * 32];
        }
    }
    dg::store_frag16x32<T, N, true, true>(yo, M, r0, c0, fc, c00, c01);
    dg::store_frag16x32<T, N, true, true>(yo, M, r0 + 16, c0, fc, c10, c11);
}
"""#,
        header: header, ensureRowContiguous: true)
    private static let gateRank = 64

    private enum GateDownWidth: Int {
        case hidden = 2304
        case hiddenAndMessage = 4608

        var splitParts: Int { self == .hidden ? 4 : 16 }

        var exact: Bool {
            switch self {
            case .hidden: gateDownHiddenExact
            case .hiddenAndMessage: gateDownHiddenAndMessageExact
            }
        }
    }

    private enum GateDownBackend {
        case nax, simd

        static let current: Self? = {
            if Inkling2PagedAttention.neuralAcceleratorsAvailable { return .nax }
            if GPU.deviceInfo().architecture == "applegpu_g16s" { return .simd }
            return nil
        }()
    }

    private struct GateDownShape: Hashable {
        let rows: Int
        let width: GateDownWidth
    }

    private final class GateDownLaunches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [GateDownShape: MLXFast.MLXFastKernel.Launch] = [:]

        func launch(
            _ shape: GateDownShape, backend: GateDownBackend
        ) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = launches[shape] { return hit }
                let kernel: MLXFast.MLXFastKernel
                let tile: Int, threads: Int
                var template: [(String, any KernelTemplateArg)] = [("K", shape.width.rawValue), ("N", gateRank)]
                switch backend {
                case .nax:
                    (kernel, tile, threads) = (gateDownNAXKernel, 32, 128)
                case .simd:
                    (kernel, tile, threads) = (gateDownSIMDKernel, 16, shape.width.splitParts * 32)
                    template.append(("PARTS", shape.width.splitParts))
                }
                let built = kernel.prepare(
                    template: template,
                    grid: (shape.rows / tile * threads, gateRank / tile, 3),
                    threadGroup: (threads, 1, 1),
                    outputShapes: Array(repeating: [shape.rows, gateRank], count: 3),
                    outputDTypes: Array(repeating: .bfloat16, count: 3))
                launches[shape] = built
                return built
            }
        }
    }

    private static let gateDownLaunches = GateDownLaunches()

    private static let gateDownHiddenExact = verifyGateDown(.hidden)
    private static let gateDownHiddenAndMessageExact = verifyGateDown(.hiddenAndMessage)

    // Thin NAX keeps its K schedule across aligned row counts. SIMD is pinned to 512 rows.
    private static func verifyGateDown(_ width: GateDownWidth) -> Bool {
        guard let backend = GateDownBackend.current else { return false }
        let rows = 512
        let k = width.rawValue
        let inputs = (0 ..< 3).map {
            MLXRandom.normal([1, rows, k], key: MLXRandom.key(UInt64($0))).asType(.bfloat16)
        }
        let weights = (3 ..< 6).map {
            MLXRandom.normal([gateRank, k], scale: 0.02, key: MLXRandom.key(UInt64($0))).asType(.bfloat16)
        }
        eval(inputs + weights)
        let fused = gateDownLaunches.launch(GateDownShape(rows: rows, width: width), backend: backend)(inputs + weights)
        let reference = zip(inputs, weights).map { MLX.matmul($0, $1.T).reshaped(rows, gateRank) }
        eval(fused + reference)
        let exact = zip(fused, reference).allSatisfy {
            ($0.view(dtype: .uint16) .== $1.view(dtype: .uint16)).all().item(Bool.self)
        }
        if logEnabled || !exact {
            fputs("[prefill-gemm] qkv gate-down K=\(k) parity=\(exact ? "ok" : "fallback")\n", stderr)
        }
        return exact
    }

    /// The three normalized controller inputs from one prompt visit, in Q/K/V order.
    static func qkvGateDown(
        _ inputs: (MLXArray, MLXArray, MLXArray),
        weights: (MLXArray, MLXArray, MLXArray)
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard Inkling2PrefillStep.active, !Inkling2RowExact.active, !Inkling2RowExact.invariantPrefill,
            qkvGateDownEnabled, fastEnabled, (override ?? enabled),
            let backend = GateDownBackend.current
        else { return nil }
        let (q, k, v) = inputs
        let shape = q.shape
        guard shape.count == 2 || (shape.count == 3 && shape[0] == 1),
            let width = GateDownWidth(rawValue: q.dim(-1))
        else { return nil }
        let rows = shape[shape.count - 2]
        let xs = [q, k, v]
        let ws = [weights.0, weights.1, weights.2]
        guard rows >= 64, rows < 2048, rows % 32 == 0, backend == .nax || rows == 512,
            xs.allSatisfy({ $0.dtype == .bfloat16 && $0.shape == shape }),
            ws.allSatisfy({ $0.dtype == .bfloat16 && $0.shape == [gateRank, width.rawValue] }),
            width.exact
        else { return nil }
        let output = gateDownLaunches.launch(GateDownShape(rows: rows, width: width), backend: backend)(xs + ws)
        let outputShape = Array(shape.dropLast()) + [gateRank]
        return (
            output[0].reshaped(outputShape), output[1].reshaped(outputShape),
            output[2].reshaped(outputShape)
        )
    }

    private static let gateDownNAXKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_qkv_gate_down",
        inputNames: ["xq", "xk", "xv", "wq", "wk", "wv"], outputNames: ["yq", "yk", "yv"],
        source: #"""
const uint3 tile = threadgroup_position_in_grid;
const int part = int(simdgroup_index_in_threadgroup);
const int row = int(tile.x) * 32, col = int(tile.y) * 32;
const device bfloat* x = tile.z == 0 ? xq : (tile.z == 1 ? xk : xv);
const device bfloat* w = tile.z == 0 ? wq : (tile.z == 1 ? wk : wv);
device bfloat* y = tile.z == 0 ? yq : (tile.z == 1 ? yk : yv);
using Extents = metal::dextents<int, 2>;
using Strides = metal::array<int, 2>;
using Tensor = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
Tensor a(const_cast<device bfloat*>(x) + row * K, Extents(K, 32), Strides{1, K});
Tensor b(const_cast<device bfloat*>(w) + col * K, Extents(K, 32), Strides{1, K});

// Match MLX steel_gemm_thin_nax's four interleaved K64 groups and sum order.
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 64, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
using Chunk = decltype(a.slice<64, 32>(0, 0));
auto acc = op.get_destination_cooperative_tensor<Chunk, Chunk, float>();
auto aReg = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
_Pragma("clang loop unroll(full)")
for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
_Pragma("clang loop unroll(disable)")
for (int offset = part * 64; offset < K; offset += 256) {
    aReg.load(a.slice<64, 32>(offset, 0));
    auto bChunk = b.slice<64, 32>(offset, 0);
    op.run(aReg, bChunk, acc);
}

using Partial = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
threadgroup float sums[3 * 32 * 32];
if (part > 0) {
    Partial dst(sums + (part - 1) * 32 * 32, Extents(32, 32), Strides{1, 32});
    acc.store(dst);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part == 0) {
    for (int p = 0; p < 3; ++p) {
        Partial src(sums + p * 32 * 32, Extents(32, 32), Strides{1, 32});
        auto partial = op.get_destination_cooperative_tensor<Chunk, Chunk, float>();
        partial.load(src);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < acc.get_capacity(); ++i) acc[i] += partial[i];
    }
    auto out = op.get_destination_cooperative_tensor<Chunk, Chunk, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < acc.get_capacity(); ++i) out[i] = static_cast<bfloat>(acc[i]);
    Tensor dst(y + row * N + col, Extents(32, 32), Strides{1, N});
    out.store(dst.slice<32, 32>(0, 0));
}
"""#,
        header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
        ensureRowContiguous: true)

    private static let gateDownSIMDKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_qkv_gate_down_simd",
        inputNames: ["xq", "xk", "xv", "wq", "wk", "wv"], outputNames: ["yq", "yk", "yv"],
        source: #"""
const uint3 tile = threadgroup_position_in_grid;
const int part = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int row = int(tile.x) * 16, col = int(tile.y) * 16;
const device bfloat* x = tile.z == 0 ? xq : (tile.z == 1 ? xk : xv);
const device bfloat* w = tile.z == 0 ? wq : (tile.z == 1 ? wk : wv);
device bfloat* y = tile.z == 0 ? yq : (tile.z == 1 ? yk : yv);

const int qid = lane / 4;
const int m = (qid & 4) + ((lane / 2) % 4);
const int n = (qid & 2) * 2 + (lane % 2) * 2;
const device bfloat* xa = x + (row + m) * K + n;
const device bfloat* wb = w + (col + n) * K + m;
// Match the 512-row MLX steel_gemm_splitk K slices and FP32 reduction.
constexpr int partitionK = (K / 16 / PARTS) * 16;
const int end = part == PARTS - 1 ? K : (part + 1) * partitionK;
simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
_Pragma("clang loop unroll(disable)")
for (int k = part * partitionK; k < end; k += 8) {
    simdgroup_float8x8 a0, a1, b0, b1;
    reinterpret_cast<thread float2&>(a0.thread_elements()) = float2(xa[k], xa[k + 1]);
    reinterpret_cast<thread float2&>(a1.thread_elements()) = float2(xa[k + 8*K], xa[k + 8*K + 1]);
    reinterpret_cast<thread float2&>(b0.thread_elements()) = float2(wb[k], wb[k + K]);
    reinterpret_cast<thread float2&>(b1.thread_elements()) = float2(wb[k + 8*K], wb[k + 9*K]);
    simdgroup_multiply_accumulate(c00, a0, b0, c00);
    simdgroup_multiply_accumulate(c01, a0, b1, c01);
    simdgroup_multiply_accumulate(c10, a1, b0, c10);
    simdgroup_multiply_accumulate(c11, a1, b1, c11);
}
threadgroup float2 sums[PARTS * 4 * 32];
threadgroup float2* dst = sums + part * 4 * 32 + lane;
dst[0] = reinterpret_cast<thread float2&>(c00.thread_elements());
dst[32] = reinterpret_cast<thread float2&>(c01.thread_elements());
dst[64] = reinterpret_cast<thread float2&>(c10.thread_elements());
dst[96] = reinterpret_cast<thread float2&>(c11.thread_elements());
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part == 0) {
    float2 r00(0), r01(0), r10(0), r11(0);
    _Pragma("clang loop unroll(disable)")
    for (int p = 0; p < PARTS; ++p) {
        threadgroup float2* src = sums + p * 4 * 32 + lane;
        r00 += src[0];
        r01 += src[32];
        r10 += src[64];
        r11 += src[96];
    }
    device bfloat* out = y + (row + m) * N + col + n;
    *((device bfloat2*)out) = bfloat2(r00);
    *((device bfloat2*)(out + 8)) = bfloat2(r01);
    *((device bfloat2*)(out + 8*N)) = bfloat2(r10);
    *((device bfloat2*)(out + 8*N + 8)) = bfloat2(r11);
}
"""#,
        header: "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    private static let ppSplitKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_splitk",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sgAll = simdgroup_index_in_threadgroup;
const int part = int(sgAll) / (WM * WN), sg = int(sgAll) % (WM * WN);
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
if (ty * (WM * 32) >= M || tx * (WN * 32) >= N) return;
const int r0 = ty * (WM * 32) + (sg / WN) * 32, c0 = tx * (WN * 32) + (sg % WN) * 32;
const bool valid = (r0 < M && c0 < N);
threadgroup float tgbuf[(NP - 1) * 4096];
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
const short2 fc = dg::coord(lane);
if (valid) {
const device T* ap = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
const device T* bp = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
ap += part * PSZ; bp += part * PSZ;
const int plen = min(PSZ, K - part * PSZ);
vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < plen - 32; k0 += 32) {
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
}
if (part > 0) {
    threadgroup float* dst = tgbuf + (part - 1) * 4096 + sg * 1024 + lane;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; i++) {
        dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
        dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part == 0 && valid) {
    _Pragma("clang loop unroll(disable)")
    for (int p = 1; p < NP; p++) {
        threadgroup float* src = tgbuf + (p - 1) * 4096 + sg * 1024 + lane;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 8; i++) {
            c00[i] += src[(0 * 8 + i) * 32]; c01[i] += src[(1 * 8 + i) * 32];
            c10[i] += src[(2 * 8 + i) * 32]; c11[i] += src[(3 * 8 + i) * 32];
        }
    }
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
}
"""#,
        header: header, ensureRowContiguous: true)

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
const device T* bp = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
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
