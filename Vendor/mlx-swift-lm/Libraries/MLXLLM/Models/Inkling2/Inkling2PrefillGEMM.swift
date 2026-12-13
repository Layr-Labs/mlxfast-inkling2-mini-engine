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
    static let gate3DownEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_GATE3DOWN")
    /// `DARKBLOOM_INKLING2_PRE_CTRL3_SHARED=0|1`: split shared `rh` plane + `qFast` 3-gate down GEMM
    /// on sliding controlled visits (`-94.4 MB` BF16 stores + L2-shared `rh` reads, `0-ULP` exact, default `1`).
    static let gate3SharedEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PRE_CTRL3_SHARED", default: true)
    /// `DARKBLOOM_INKLING2_PF_GEMM_ALL64=0|1`: use `pp_64x64_2x2` across all dense prefill GEMMs
    /// (`oProj` + QKV, 0-ULP verified on warmup, default `1`).
    static let all64Enabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_GEMM_ALL64", default: true)
    /// `DARKBLOOM_INKLING2_PF_DENSE_TILE=0|1`: `pp_32x64_1x2` for the O-proj (`N 2304, K 3072`); same kernel, same K order.
    static let denseTileEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_DENSE_TILE", default: true)
    /// `DARKBLOOM_INKLING2_PF_MLP_GATE1=0|1`: use 4-SG interleaved thin-NAX `ppGate1DownKernel`
    /// for single-gate MLP controller down (`[M, 4608] @ [4608, 64]`, boot-checked 0-ULP, default `1`).
    static let gate1DownEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_MLP_GATE1", default: true)
    /// `DARKBLOOM_INKLING2_PF_SPLIT2_REG=0|1`: zero-TG-SRAM, zero-barrier `32x64` `64t` in-register split-K (`PSZ+REM`, 0-ULP, default `1`).
    static let split2RegEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_SPLIT2_REG", default: true)
    /// `DARKBLOOM_INKLING2_PF_GEMM_GROUPED=0|1`: fuse 2-way/3-way equal-M/K prefill projections
    /// (`Q/K/V` on sliding controlled and full layers, `K/V` on final tail layer) into one launch (`0-ULP`, default `1`).
    static let groupedFastEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_GEMM_GROUPED", default: true)
    /// N-padding alignment step for `Inkling2Attention.concatPadded`: each simdgroup in `ppFastKernel`
    /// owns an independent 32-column tile and exits early when `c0 >= N`, so `32` suffices for exact
    /// `ALIGN_N` (`DARKBLOOM_INKLING2_PF_ALIGN32=0` keeps `64`; `DARKBLOOM_INKLING2_PF_ALIGN64=0` keeps `128`).
    static let alignNPadStep: Int = {
        guard all64Enabled && !envFastConfig.forced && envFlag("DARKBLOOM_INKLING2_PF_ALIGN64", default: true)
        else { return 128 }
        return envFlag("DARKBLOOM_INKLING2_PF_ALIGN32", default: true) ? 32 : 64
    }()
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
    private static let pp32x64 = FastConfig(
        name: "pp_32x64_1x2", bm: 32, bn: 64, bk: 32, wm: 1, wn: 2, swizMax: 3)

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

    private static func fastSwiz(config: FastConfig, tilesM: Int, tilesN: Int) -> Int {
        if config.swizMax >= 3 && tilesM >= 8 && tilesN >= 2 { return 3 }
        if tilesM >= 4 && tilesN >= 4 { return 2 }
        return 0
    }

    private static func runFast(_ xFlat: MLXArray, weight w: MLXArray, config: FastConfig) -> MLXArray {
        let m = xFlat.dim(0), k = xFlat.dim(1), n = w.dim(0)
        let tilesM = (m + config.bm - 1) / config.bm, tilesN = (n + config.bn - 1) / config.bn
        let swiz = fastSwiz(config: config, tilesM: tilesM, tilesN: tilesN)
        let launch = fastLaunches.launch(
            FastLaunchKey(config: config, m: m, n: n, k: k, swiz: swiz, dtype: xFlat.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * config.threads, gy = (tilesM + span - 1) / span
            return ppFastKernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz),
                    ("WM", config.wm), ("WN", config.wn),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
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
                : (Inkling2PrefillGEMM.denseTileEnabled && Inkling2PrefillGEMM.all64Enabled && n == 2304 && k == 3072
                    ? Inkling2PrefillGEMM.pp32x64
                    : (Inkling2PrefillGEMM.all64Enabled
                        ? Inkling2PrefillGEMM.pp64x64
                        : Inkling2PrefillGEMM.pp32x128))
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

    // MARK: - Grouped multi-projection prefill GEMMs (2-way and 3-way, 0-ULP identical to ppFastKernel)

    private struct GroupedFastLaunchKey: Hashable {
        let count: Int; let config: FastConfig; let m: Int
        let n0: Int; let n1: Int; let n2: Int; let k: Int; let swiz: Int; let dtype: DType
    }

    private final class GroupedFastLaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [GroupedFastLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(
            _ key: GroupedFastLaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch
        ) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count >= 4096 { cache.removeAll() }
                let built = make(); cache[key] = built; return built
            }
        }
    }

    private static let groupedFastLaunches = GroupedFastLaunchCache()

    private static func runFastGrouped2(
        _ x0: MLXArray, _ x1: MLXArray, w0: MLXArray, w1: MLXArray, config: FastConfig
    ) -> [MLXArray] {
        let m = x0.dim(0), k = x0.dim(1), n0 = w0.dim(0), n1 = w1.dim(0)
        let tilesM = (m + config.bm - 1) / config.bm
        let t0 = (n0 + config.bn - 1) / config.bn
        let t1 = (n1 + config.bn - 1) / config.bn
        let totalTilesN = t0 + t1
        let swiz = fastSwiz(config: config, tilesM: tilesM, tilesN: totalTilesN)
        let launch = groupedFastLaunches.launch(
            GroupedFastLaunchKey(
                count: 2, config: config, m: m, n0: n0, n1: n1, n2: 0, k: k, swiz: swiz,
                dtype: x0.dtype)
        ) {
            let span = 1 << swiz
            let gx = (totalTilesN * span) * config.threads, gy = (tilesM + span - 1) / span
            return ppFastGrouped2Kernel.prepare(
                template: [
                    ("T", x0.dtype), ("K", k), ("SWIZ", swiz),
                    ("WM", config.wm), ("WN", config.wn),
                    ("N0", n0), ("N1", n1), ("T0", t0),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n0 % 32 == 0 && n1 % 32 == 0),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n0], [m, n1]], outputDTypes: [x0.dtype, x0.dtype])
        }
        return launch([x0, x1, w0, w1])
    }

    private static func runFastGrouped3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray, config: FastConfig
    ) -> [MLXArray] {
        let m = x0.dim(0), k = x0.dim(1), n0 = w0.dim(0), n1 = w1.dim(0), n2 = w2.dim(0)
        let tilesM = (m + config.bm - 1) / config.bm
        let t0 = (n0 + config.bn - 1) / config.bn
        let t1 = (n1 + config.bn - 1) / config.bn
        let t2 = (n2 + config.bn - 1) / config.bn
        let totalTilesN = t0 + t1 + t2
        let swiz = fastSwiz(config: config, tilesM: tilesM, tilesN: totalTilesN)
        let launch = groupedFastLaunches.launch(
            GroupedFastLaunchKey(
                count: 3, config: config, m: m, n0: n0, n1: n1, n2: n2, k: k, swiz: swiz,
                dtype: x0.dtype)
        ) {
            let span = 1 << swiz
            let gx = (totalTilesN * span) * config.threads, gy = (tilesM + span - 1) / span
            return ppFastGrouped3Kernel.prepare(
                template: [
                    ("T", x0.dtype), ("K", k), ("SWIZ", swiz),
                    ("WM", config.wm), ("WN", config.wn),
                    ("N0", n0), ("N1", n1), ("N2", n2), ("T0", t0), ("T1", t1),
                    ("ALIGN_M", m % 32 == 0),
                    ("ALIGN_N", n0 % 32 == 0 && n1 % 32 == 0 && n2 % 32 == 0),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n0], [m, n1], [m, n2]],
                outputDTypes: [x0.dtype, x0.dtype, x0.dtype])
        }
        return launch([x0, x1, x2, w0, w1, w2])
    }

    private struct GroupedFastVerifyKey: Hashable {
        let count: Int; let config: FastConfig
        let n0: Int; let n1: Int; let n2: Int; let k: Int
        let swiz: Int; let alignM: Bool; let dtype: DType
    }

    private final class GroupedFastResolver: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [GroupedFastVerifyKey: Bool] = [:]

        func ok2(m: Int, w0: MLXArray, w1: MLXArray, config: FastConfig, dtype: DType) -> Bool {
            let k = w0.dim(1), n0 = w0.dim(0), n1 = w1.dim(0)
            let tilesM = (m + config.bm - 1) / config.bm
            let totalTilesN = (n0 + config.bn - 1) / config.bn + (n1 + config.bn - 1) / config.bn
            let swiz = Inkling2PrefillGEMM.fastSwiz(config: config, tilesM: tilesM, tilesN: totalTilesN)
            let alignM = (m % 32 == 0)
            let key = GroupedFastVerifyKey(
                count: 2, config: config, n0: n0, n1: n1, n2: 0, k: k, swiz: swiz,
                alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let baseM = swiz == 3 ? max(512, config.bm * 8) : (swiz == 2 ? max(256, config.bm * 4) : max(64, config.bm))
            let vm = alignM ? baseM : (baseM + 1)
            let x0 = sin((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                .asType(dtype).reshaped(vm, k)
            let x1 = cos((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0013)) + Float(0.2))
                .asType(dtype).reshaped(vm, k)
            eval(x0, x1, w0, w1)
            let out = Inkling2PrefillGEMM.runFastGrouped2(x0, x1, w0: w0, w1: w1, config: config)
            let r0 = Inkling2PrefillGEMM.runFast(x0, weight: w0, config: config)
            let r1 = Inkling2PrefillGEMM.runFast(x1, weight: w1, config: config)
            eval(out[0], out[1], r0, r1)
            let good =
                (out[0].view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                && (out[1].view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(Bool.self)
            Memory.clearCache()
            return lock.withLock { cache[key] = good; return good }
        }

        func ok3(
            m: Int, w0: MLXArray, w1: MLXArray, w2: MLXArray, config: FastConfig, dtype: DType
        ) -> Bool {
            let k = w0.dim(1), n0 = w0.dim(0), n1 = w1.dim(0), n2 = w2.dim(0)
            let tilesM = (m + config.bm - 1) / config.bm
            let totalTilesN = (n0 + config.bn - 1) / config.bn
                + (n1 + config.bn - 1) / config.bn
                + (n2 + config.bn - 1) / config.bn
            let swiz = Inkling2PrefillGEMM.fastSwiz(config: config, tilesM: tilesM, tilesN: totalTilesN)
            let alignM = (m % 32 == 0)
            let key = GroupedFastVerifyKey(
                count: 3, config: config, n0: n0, n1: n1, n2: n2, k: k, swiz: swiz,
                alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let baseM = swiz == 3 ? max(512, config.bm * 8) : (swiz == 2 ? max(256, config.bm * 4) : max(64, config.bm))
            let vm = alignM ? baseM : (baseM + 1)
            let x0 = sin((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                .asType(dtype).reshaped(vm, k)
            let x1 = cos((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0013)) + Float(0.2))
                .asType(dtype).reshaped(vm, k)
            let x2 = sin((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0011)) + Float(0.5))
                .asType(dtype).reshaped(vm, k)
            eval(x0, x1, x2, w0, w1, w2)
            let out = Inkling2PrefillGEMM.runFastGrouped3(
                x0, x1, x2, w0: w0, w1: w1, w2: w2, config: config)
            let r0 = Inkling2PrefillGEMM.runFast(x0, weight: w0, config: config)
            let r1 = Inkling2PrefillGEMM.runFast(x1, weight: w1, config: config)
            let r2 = Inkling2PrefillGEMM.runFast(x2, weight: w2, config: config)
            eval(out[0], out[1], out[2], r0, r1, r2)
            let good =
                (out[0].view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                && (out[1].view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(Bool.self)
                && (out[2].view(dtype: .uint16) .== r2.view(dtype: .uint16)).all().item(Bool.self)
            Memory.clearCache()
            return lock.withLock { cache[key] = good; return good }
        }
    }

    private static let groupedFastResolver = GroupedFastResolver()

    static func warmFastGrouped(w0: MLXArray, w1: MLXArray) {
        guard groupedFastEnabled, fastActive, w0.ndim == 2, w1.ndim == 2,
            w0.dtype == .bfloat16 || w0.dtype == .float16, w0.dtype == w1.dtype
        else { return }
        let k = w0.dim(1), n0 = w0.dim(0), n1 = w1.dim(0)
        guard k == w1.dim(1),
            matchesRegularNAX(rows: 512, n: n0, k: k),
            matchesRegularNAX(rows: 512, n: n1, k: k),
            let c0 = fastResolver.resolve(m: 512, weight: w0, dtype: w0.dtype),
            let c1 = fastResolver.resolve(m: 512, weight: w1, dtype: w0.dtype),
            c0 == c1
        else { return }
        _ = groupedFastResolver.ok2(m: 512, w0: w0, w1: w1, config: c0, dtype: w0.dtype)
    }

    static func warmFastGrouped(w0: MLXArray, w1: MLXArray, w2: MLXArray) {
        guard groupedFastEnabled, fastActive, w0.ndim == 2, w1.ndim == 2, w2.ndim == 2,
            w0.dtype == .bfloat16 || w0.dtype == .float16,
            w0.dtype == w1.dtype, w0.dtype == w2.dtype
        else { return }
        let k = w0.dim(1), n0 = w0.dim(0), n1 = w1.dim(0), n2 = w2.dim(0)
        guard k == w1.dim(1), k == w2.dim(1),
            matchesRegularNAX(rows: 512, n: n0, k: k),
            matchesRegularNAX(rows: 512, n: n1, k: k),
            matchesRegularNAX(rows: 512, n: n2, k: k),
            let c0 = fastResolver.resolve(m: 512, weight: w0, dtype: w0.dtype),
            let c1 = fastResolver.resolve(m: 512, weight: w1, dtype: w0.dtype),
            let c2 = fastResolver.resolve(m: 512, weight: w2, dtype: w0.dtype),
            c0 == c1, c0 == c2
        else { return }
        _ = groupedFastResolver.ok3(m: 512, w0: w0, w1: w1, w2: w2, config: c0, dtype: w0.dtype)
    }

    static func fastMatmul2(
        _ x0: MLXArray, _ x1: MLXArray, w0: MLXArray, w1: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard groupedFastEnabled, fastActive, x0.ndim >= 2, x0.shape == x1.shape,
            w0.ndim == 2, w1.ndim == 2,
            x0.dtype == .bfloat16 || x0.dtype == .float16,
            x0.dtype == x1.dtype, w0.dtype == x0.dtype, w1.dtype == x0.dtype
        else { return nil }
        let shape = x0.shape, k = shape.last!, rows = x0.size / max(k, 1)
        let n0 = w0.dim(0), n1 = w1.dim(0)
        guard k == w0.dim(1), k == w1.dim(1),
            matchesRegularNAX(rows: rows, n: n0, k: k),
            matchesRegularNAX(rows: rows, n: n1, k: k),
            let c0 = fastResolver.resolve(m: rows, weight: w0, dtype: x0.dtype),
            let c1 = fastResolver.resolve(m: rows, weight: w1, dtype: x0.dtype),
            c0 == c1,
            groupedFastResolver.ok2(m: rows, w0: w0, w1: w1, config: c0, dtype: x0.dtype)
        else { return nil }
        let out = runFastGrouped2(
            x0.reshaped(rows, k), x1.reshaped(rows, k), w0: w0, w1: w1, config: c0)
        let prefix = Array(shape.dropLast())
        return (out[0].reshaped(prefix + [n0]), out[1].reshaped(prefix + [n1]))
    }

    static func fastMatmul3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard groupedFastEnabled, fastActive, x0.ndim >= 2,
            x0.shape == x1.shape, x0.shape == x2.shape,
            w0.ndim == 2, w1.ndim == 2, w2.ndim == 2,
            x0.dtype == .bfloat16 || x0.dtype == .float16,
            x0.dtype == x1.dtype, x0.dtype == x2.dtype,
            w0.dtype == x0.dtype, w1.dtype == x0.dtype, w2.dtype == x0.dtype
        else { return nil }
        let shape = x0.shape, k = shape.last!, rows = x0.size / max(k, 1)
        let n0 = w0.dim(0), n1 = w1.dim(0), n2 = w2.dim(0)
        guard k == w0.dim(1), k == w1.dim(1), k == w2.dim(1),
            matchesRegularNAX(rows: rows, n: n0, k: k),
            matchesRegularNAX(rows: rows, n: n1, k: k),
            matchesRegularNAX(rows: rows, n: n2, k: k),
            let c0 = fastResolver.resolve(m: rows, weight: w0, dtype: x0.dtype),
            let c1 = fastResolver.resolve(m: rows, weight: w1, dtype: x0.dtype),
            let c2 = fastResolver.resolve(m: rows, weight: w2, dtype: x0.dtype),
            c0 == c1, c0 == c2,
            groupedFastResolver.ok3(m: rows, w0: w0, w1: w1, w2: w2, config: c0, dtype: x0.dtype)
        else { return nil }
        let out = runFastGrouped3(
            x0.reshaped(rows, k), x1.reshaped(rows, k), x2.reshaped(rows, k),
            w0: w0, w1: w1, w2: w2, config: c0)
        let prefix = Array(shape.dropLast())
        return (
            out[0].reshaped(prefix + [n0]),
            out[1].reshaped(prefix + [n1]),
            out[2].reshaped(prefix + [n2])
        )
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
        if split2RegEnabled && np == 2 && k - psz >= 32 && (k - psz) % 32 == 0 {
            let tilesM = (m + 31) / 32, tilesN = (n + 63) / 64
            let swiz = (tilesM >= 8 && tilesN >= 2) ? 3 : ((tilesM >= 4 && tilesN >= 4) ? 2 : 0)
            let launch = splitLaunches.launch(SplitKey(m: m, n: n, k: k, np: np, dtype: xFlat.dtype)) {
                let span = 1 << swiz
                return ppSplit2RegKernel.prepare(
                    template: [
                        ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz), ("PSZ", psz),
                        ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 64 == 0),
                    ],
                    grid: ((tilesN * span) * 64, (tilesM + span - 1) / span, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            return launch([xFlat, w])[0]
        }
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

    /// 1-launch 3-gate prefill controller gate-down (`[M, K] x [N, K]^T` x 3 gates in `grid.z = 3`,
    /// preserving MLX thin-NAX 4-group interleaved 64-wide K summation order; boot-checked bit-exact).
    private struct Gate3Key: Hashable { let m: Int; let n: Int; let k: Int; let dtype: DType }
    private final class Gate3LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Gate3Key: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: Gate3Key, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                let built = make(); cache[key] = built; return built
            }
        }
    }
    private static let gate3Launches = Gate3LaunchCache()
    private struct Gate3VerifyKey: Hashable { let n: Int; let k: Int; let alignM: Bool; let dtype: DType }
    private final class Gate3Resolver: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Gate3VerifyKey: Bool] = [:]
        func ok(m: Int, n: Int, k: Int, dtype: DType, w0: MLXArray, w1: MLXArray, w2: MLXArray) -> Bool {
            let alignM = (m % 32 == 0)
            let key = Gate3VerifyKey(n: n, k: k, alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let vm = alignM ? 64 : 65
            let x0 = sin((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0017)) - Float(0.4)).asType(dtype).reshaped(vm, k)
            let x1 = cos((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0013)) + Float(0.2)).asType(dtype).reshaped(vm, k)
            let x2 = sin((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0011)) + Float(0.5)).asType(dtype).reshaped(vm, k)
            eval(x0, x1, x2, w0, w1, w2)
            let out = Inkling2PrefillGEMM.runGate3(x0, x1, x2, w0, w1, w2)
            let r0 = MLX.matmul(x0, w0.T), r1 = MLX.matmul(x1, w1.T), r2 = MLX.matmul(x2, w2.T)
            eval(out[0], out[1], out[2], r0, r1, r2)
            let good =
                (out[0].view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                && (out[1].view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(Bool.self)
                && (out[2].view(dtype: .uint16) .== r2.view(dtype: .uint16)).all().item(Bool.self)
            Memory.clearCache()
            return lock.withLock { cache[key] = good; return good }
        }
    }
    private static let gate3Resolver = Gate3Resolver()

    static func warmGate3(_ model: Inkling2Model) {
        guard gate3DownEnabled, fastActive else { return }
        for layer in model.model.layers {
            guard let ctrl = layer.controllers else { continue }
            let (w0, w1, w2) = (ctrl.query.down, ctrl.key.down, ctrl.value.down)
            guard w0.ndim == 2, w0.shape == w1.shape, w0.shape == w2.shape,
                w0.dtype == .bfloat16 || w0.dtype == .float16
            else { continue }
            let n = w0.dim(0), k = w0.dim(1)
            guard k >= 256, k % 64 == 0, n >= 32, n <= 128, n % 32 == 0 else { continue }
            _ = gate3Resolver.ok(m: 64, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
            _ = gate3Resolver.ok(m: 65, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
            if gate3SharedEnabled, k >= 512, k % 512 == 0 {
                _ = gate3SharedResolver.ok(m: 64, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
                _ = gate3SharedResolver.ok(m: 65, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
            }
            if gate1DownEnabled {
                let wm = ctrl.mlp.down
                if wm.ndim == 2, wm.dtype == .bfloat16 || wm.dtype == .float16 {
                    let mn = wm.dim(0), mk = wm.dim(1)
                    if mk >= 256, mk % 64 == 0, mn >= 32, mn <= 128, mn % 32 == 0 {
                        _ = gate1Resolver.ok(m: 64, n: mn, k: mk, dtype: wm.dtype, w: wm)
                        _ = gate1Resolver.ok(m: 65, n: mn, k: mk, dtype: wm.dtype, w: wm)
                    }
                }
            }
            break
        }
    }

    private static func runGate3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        _ w0: MLXArray, _ w1: MLXArray, _ w2: MLXArray
    ) -> [MLXArray] {
        let m = x0.dim(0), k = x0.dim(1), n = w0.dim(0)
        let tilesM = (m + 31) / 32, tilesN = (n + 31) / 32
        let launch = gate3Launches.launch(Gate3Key(m: m, n: n, k: k, dtype: x0.dtype)) {
            ppGate3DownKernel.prepare(
                template: [
                    ("T", x0.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (tilesN * 128, tilesM, 3), threadGroup: (128, 1, 1),
                outputShapes: [[m, n], [m, n], [m, n]],
                outputDTypes: [x0.dtype, x0.dtype, x0.dtype])
        }
        return launch([x0, x1, x2, w0, w1, w2])
    }

    static func matmulGate3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard gate3DownEnabled, fastActive, !Inkling2RowExact.active,
            x0.ndim >= 2, x0.shape == x1.shape, x0.shape == x2.shape,
            w0.ndim == 2, w0.shape == w1.shape, w0.shape == w2.shape,
            x0.dtype == .bfloat16 || x0.dtype == .float16,
            x0.dtype == x1.dtype, x0.dtype == x2.dtype,
            w0.dtype == x0.dtype, w1.dtype == x0.dtype, w2.dtype == x0.dtype
        else { return nil }
        let shape = x0.shape, k = shape.last!, m = x0.size / max(k, 1), n = w0.dim(0)
        guard k == w0.dim(1), k >= 256, k % 64 == 0, n >= 32, n <= 128, n % 32 == 0, m >= 32 else {
            return nil
        }
        guard gate3Resolver.ok(m: m, n: n, k: k, dtype: x0.dtype, w0: w0, w1: w1, w2: w2) else {
            return nil
        }
        let out = runGate3(x0.reshaped(m, k), x1.reshaped(m, k), x2.reshaped(m, k), w0, w1, w2)
        let outShape = Array(shape.dropLast()) + [n]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape), out[2].reshaped(outShape))
    }

    private static let gate3SharedLaunches = Gate3LaunchCache()
    private final class Gate3SharedResolver: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Gate3VerifyKey: Bool] = [:]
        func ok(m: Int, n: Int, k: Int, dtype: DType, w0: MLXArray, w1: MLXArray, w2: MLXArray) -> Bool {
            let alignM = (m % 32 == 0)
            let key = Gate3VerifyKey(n: n, k: k, alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let vm = alignM ? 64 : 65, h = k / 2
            let rh = sin((MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0017)) - Float(0.4)).asType(dtype).reshaped(vm, h)
            let m0 = cos((MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0013)) + Float(0.2)).asType(dtype).reshaped(vm, h)
            let m1 = sin((MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0011)) + Float(0.5)).asType(dtype).reshaped(vm, h)
            let m2 = cos((MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0019)) - Float(0.1)).asType(dtype).reshaped(vm, h)
            eval(rh, m0, m1, m2, w0, w1, w2)
            let out = Inkling2PrefillGEMM.runGate3Shared(rh, m0, m1, m2, w0, w1, w2)
            let r0 = MLX.matmul(concatenated([rh, m0], axis: 1), w0.T)
            let r1 = MLX.matmul(concatenated([rh, m1], axis: 1), w1.T)
            let r2 = MLX.matmul(concatenated([rh, m2], axis: 1), w2.T)
            eval(out[0], out[1], out[2], r0, r1, r2)
            let good =
                (out[0].view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                && (out[1].view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(Bool.self)
                && (out[2].view(dtype: .uint16) .== r2.view(dtype: .uint16)).all().item(Bool.self)
            Memory.clearCache()
            return lock.withLock { cache[key] = good; return good }
        }
    }
    private static let gate3SharedResolver = Gate3SharedResolver()

    private static func runGate3Shared(
        _ rh: MLXArray, _ m0: MLXArray, _ m1: MLXArray, _ m2: MLXArray,
        _ w0: MLXArray, _ w1: MLXArray, _ w2: MLXArray
    ) -> [MLXArray] {
        let m = rh.dim(0), h = rh.dim(1), k = 2 * h, n = w0.dim(0)
        let tilesM = (m + 31) / 32, tilesN = (n + 31) / 32
        let launch = gate3SharedLaunches.launch(Gate3Key(m: m, n: n, k: k, dtype: rh.dtype)) {
            ppGate3DownSharedKernel.prepare(
                template: [
                    ("T", rh.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (tilesN * 3 * 128, tilesM, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, n], [m, n], [m, n]],
                outputDTypes: [rh.dtype, rh.dtype, rh.dtype])
        }
        return launch([rh, m0, m1, m2, w0, w1, w2])
    }

    static func matmulGate3Shared(
        rh: MLXArray, m0: MLXArray, m1: MLXArray, m2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard gate3SharedEnabled, gate3DownEnabled, fastActive, !Inkling2RowExact.active,
            rh.ndim >= 2, rh.shape == m0.shape, rh.shape == m1.shape, rh.shape == m2.shape,
            w0.ndim == 2, w0.shape == w1.shape, w0.shape == w2.shape,
            rh.dtype == .bfloat16 || rh.dtype == .float16,
            rh.dtype == m0.dtype, rh.dtype == m1.dtype, rh.dtype == m2.dtype,
            w0.dtype == rh.dtype, w1.dtype == rh.dtype, w2.dtype == rh.dtype
        else { return nil }
        let shape = rh.shape, h = shape.last!, m = rh.size / max(h, 1), k = 2 * h, n = w0.dim(0)
        guard k == w0.dim(1), k >= 512, k % 512 == 0, n >= 32, n <= 128, n % 32 == 0, m >= 32 else {
            return nil
        }
        guard gate3SharedResolver.ok(m: m, n: n, k: k, dtype: rh.dtype, w0: w0, w1: w1, w2: w2) else {
            return nil
        }
        let out = runGate3Shared(
            rh.reshaped(m, h), m0.reshaped(m, h), m1.reshaped(m, h), m2.reshaped(m, h), w0, w1, w2)
        let outShape = Array(shape.dropLast()) + [n]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape), out[2].reshaped(outShape))
    }

    private static let gate1Launches = Gate3LaunchCache()
    private final class Gate1Resolver: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Gate3VerifyKey: Bool] = [:]
        func ok(m: Int, n: Int, k: Int, dtype: DType, w: MLXArray) -> Bool {
            let alignM = (m % 32 == 0)
            let key = Gate3VerifyKey(n: n, k: k, alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let vm = alignM ? 64 : 65
            let x0 = sin((MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0017)) - Float(0.4)).asType(dtype).reshaped(vm, k)
            eval(x0, w)
            let out = Inkling2PrefillGEMM.runGate1(x0, w)
            let ref = MLX.matmul(x0, w.T)
            eval(out, ref)
            let good = (out.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(Bool.self)
            Memory.clearCache()
            return lock.withLock { cache[key] = good; return good }
        }
    }
    private static let gate1Resolver = Gate1Resolver()

    private static func runGate1(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        let m = x.dim(0), k = x.dim(1), n = w.dim(0)
        let tilesM = (m + 31) / 32, tilesN = (n + 31) / 32
        let launch = gate1Launches.launch(Gate3Key(m: m, n: n, k: k, dtype: x.dtype)) {
            ppGate1DownKernel.prepare(
                template: [
                    ("T", x.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (tilesN * 128, tilesM, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [x.dtype])
        }
        return launch([x, w])[0]
    }

    static func matmulGate1(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard gate1DownEnabled, fastActive, !Inkling2RowExact.active,
            x.ndim >= 2, w.ndim == 2,
            x.dtype == .bfloat16 || x.dtype == .float16, w.dtype == x.dtype
        else { return nil }
        let shape = x.shape, k = shape.last!, m = x.size / max(k, 1), n = w.dim(0)
        guard k == w.dim(1), k >= 256, k % 64 == 0, n >= 32, n <= 128, n % 32 == 0, m >= 32 else {
            return nil
        }
        guard gate1Resolver.ok(m: m, n: n, k: k, dtype: x.dtype, w: w) else { return nil }
        return runGate1(x.reshaped(m, k), w).reshaped(Array(shape.dropLast()) + [n])
    }

    private static let ppGate1DownKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate1_down",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int r0 = int(threadgroup_position_in_grid.y) * 32;
const int c0 = int(threadgroup_position_in_grid.x) * 32;
const bool valid = (r0 < M && c0 < N);
threadgroup float tgbuf[3 * 1024];
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
const short2 fc = dg::coord(lane);
if (valid) {
    const device T* ap0 = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
    const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
    const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
    const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
    const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
    const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
    const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
    const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
    const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
    const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
    _Pragma("clang loop unroll(disable)")
    for (int k0 = int(sg) * 64; k0 < K; k0 += 256) {
        const device T* ap = ap0 + k0;
        const device T* bp = bp0 + k0;
        vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
        dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
        dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 64; s += 32) {
            dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
            dg::mma<T>(c00, c01, a0, b0_0, b0_1);
            dg::load_frag(a0, ap + 16, ao0, ao1);
            dg::mma<T>(c10, c11, a1, b0_0, b0_1);
            dg::load_frag(a1, ap + 16, ao2, ao3);
            ap += 32; bp += 32;
            if (s == 0) {
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::load_frag(a0, ap, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                dg::load_frag(a1, ap, ao2, ao3);
            } else {
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
            }
        }
    }
}
if (sg > 0u) {
    threadgroup float* dst = tgbuf + (sg - 1u) * 1024u + lane;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; i++) {
        dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
        dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && valid) {
    _Pragma("clang loop unroll(full)")
    for (uint p = 1u; p < 4u; p++) {
        threadgroup float* src = tgbuf + (p - 1u) * 1024u + lane;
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

    private static let ppGate3DownSharedKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate3_down_shared",
        inputNames: ["rh", "m0", "m1", "m2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
constexpr int H = K / 2;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int gx = int(threadgroup_position_in_grid.x);
const int g = gx % 3, c0 = (gx / 3) * 32;
const device T* mg = (g == 0) ? m0 : ((g == 1) ? m1 : m2);
const device T* w = (g == 0) ? w0 : ((g == 1) ? w1 : w2);
device T* y = (g == 0) ? y0 : ((g == 1) ? y1 : y2);
const int M = int(rh_shape[0]);
const int r0 = int(threadgroup_position_in_grid.y) * 32;
const bool valid = (r0 < M && c0 < N);
threadgroup float tgbuf[3 * 1024];
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
const short2 fc = dg::coord(lane);
if (valid) {
    const device T* rh0 = ALIGN_M ? (rh + size_t(r0 + int(fc.y)) * H + int(fc.x)) : (rh + size_t(r0) * H + int(fc.x));
    const device T* mg0 = ALIGN_M ? (mg + size_t(r0 + int(fc.y)) * H + int(fc.x)) : (mg + size_t(r0) * H + int(fc.x));
    const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * H;
    const int ao1 = ALIGN_M ? 8 * H : (min(r0 + int(fc.y) + 8, M - 1) - r0) * H;
    const int ao2 = ALIGN_M ? 16 * H : (min(r0 + int(fc.y) + 16, M - 1) - r0) * H;
    const int ao3 = ALIGN_M ? 24 * H : (min(r0 + int(fc.y) + 24, M - 1) - r0) * H;
    const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
    const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
    const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
    const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
    const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
    _Pragma("clang loop unroll(disable)")
    for (int k0 = int(sg) * 64; k0 < K; k0 += 256) {
        const device T* ap = (k0 < H) ? (rh0 + k0) : (mg0 + (k0 - H));
        const device T* bp = bp0 + k0;
        vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
        dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
        dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 64; s += 32) {
            dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
            dg::mma<T>(c00, c01, a0, b0_0, b0_1);
            dg::load_frag(a0, ap + 16, ao0, ao1);
            dg::mma<T>(c10, c11, a1, b0_0, b0_1);
            dg::load_frag(a1, ap + 16, ao2, ao3);
            ap += 32; bp += 32;
            if (s == 0) {
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::load_frag(a0, ap, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                dg::load_frag(a1, ap, ao2, ao3);
            } else {
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
            }
        }
    }
}
if (sg > 0u) {
    threadgroup float* dst = tgbuf + (sg - 1u) * 1024u + lane;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; i++) {
        dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
        dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && valid) {
    _Pragma("clang loop unroll(full)")
    for (uint p = 1u; p < 4u; p++) {
        threadgroup float* src = tgbuf + (p - 1u) * 1024u + lane;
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

    private static let ppGate3DownKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate3_down",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int g = int(threadgroup_position_in_grid.z);
const device T* x = (g == 0) ? x0 : ((g == 1) ? x1 : x2);
const device T* w = (g == 0) ? w0 : ((g == 1) ? w1 : w2);
device T* y = (g == 0) ? y0 : ((g == 1) ? y1 : y2);
const int M = int(x0_shape[0]);
const int r0 = int(threadgroup_position_in_grid.y) * 32;
const int c0 = int(threadgroup_position_in_grid.x) * 32;
const bool valid = (r0 < M && c0 < N);
threadgroup float tgbuf[3 * 1024];
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
const short2 fc = dg::coord(lane);
if (valid) {
    const device T* ap0 = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
    const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
    const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
    const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
    const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
    const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
    const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
    const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
    const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
    const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
    _Pragma("clang loop unroll(disable)")
    for (int k0 = int(sg) * 64; k0 < K; k0 += 256) {
        const device T* ap = ap0 + k0;
        const device T* bp = bp0 + k0;
        vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
        dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
        dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 64; s += 32) {
            dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
            dg::mma<T>(c00, c01, a0, b0_0, b0_1);
            dg::load_frag(a0, ap + 16, ao0, ao1);
            dg::mma<T>(c10, c11, a1, b0_0, b0_1);
            dg::load_frag(a1, ap + 16, ao2, ao3);
            ap += 32; bp += 32;
            if (s == 0) {
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::load_frag(a0, ap, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                dg::load_frag(a1, ap, ao2, ao3);
            } else {
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
            }
        }
    }
}
if (sg > 0u) {
    threadgroup float* dst = tgbuf + (sg - 1u) * 1024u + lane;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; i++) {
        dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
        dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && valid) {
    _Pragma("clang loop unroll(full)")
    for (uint p = 1u; p < 4u; p++) {
        threadgroup float* src = tgbuf + (p - 1u) * 1024u + lane;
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

    private static let ppSplit2RegKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_split2_reg",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * 32, c0 = tx * 64 + int(sg) * 32;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
const device T* ap0 = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
vec<float, 8> p0_00 = 0.0f, p0_01 = 0.0f, p0_10 = 0.0f, p0_11 = 0.0f;
{
    const device T* ap = ap0;
    const device T* bp = bp0;
    vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
    dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
    _Pragma("clang loop unroll(disable)")
    for (int k0 = 0; k0 < PSZ - 32; k0 += 32) {
        dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
        dg::mma<T>(p0_00, p0_01, a0, b0_0, b0_1);
        dg::load_frag(a0, ap + 16, ao0, ao1);
        dg::mma<T>(p0_10, p0_11, a1, b0_0, b0_1);
        dg::load_frag(a1, ap + 16, ao2, ao3);
        ap += 32; bp += 32;
        dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
        dg::mma<T>(p0_00, p0_01, a0, b1_0, b1_1);
        dg::load_frag(a0, ap, ao0, ao1);
        dg::mma<T>(p0_10, p0_11, a1, b1_0, b1_1);
        dg::load_frag(a1, ap, ao2, ao3);
    }
    dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
    dg::mma<T>(p0_00, p0_01, a0, b0_0, b0_1);
    dg::load_frag(a0, ap + 16, ao0, ao1);
    dg::mma<T>(p0_10, p0_11, a1, b0_0, b0_1);
    dg::load_frag(a1, ap + 16, ao2, ao3);
    dg::mma<T>(p0_00, p0_01, a0, b1_0, b1_1);
    dg::mma<T>(p0_10, p0_11, a1, b1_0, b1_1);
}
vec<float, 8> p1_00 = 0.0f, p1_01 = 0.0f, p1_10 = 0.0f, p1_11 = 0.0f;
{
    constexpr int REM = K - PSZ;
    const device T* ap = ap0 + PSZ;
    const device T* bp = bp0 + PSZ;
    vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
    dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
    _Pragma("clang loop unroll(disable)")
    for (int k0 = 0; k0 < REM - 32; k0 += 32) {
        dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
        dg::mma<T>(p1_00, p1_01, a0, b0_0, b0_1);
        dg::load_frag(a0, ap + 16, ao0, ao1);
        dg::mma<T>(p1_10, p1_11, a1, b0_0, b0_1);
        dg::load_frag(a1, ap + 16, ao2, ao3);
        ap += 32; bp += 32;
        dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
        dg::mma<T>(p1_00, p1_01, a0, b1_0, b1_1);
        dg::load_frag(a0, ap, ao0, ao1);
        dg::mma<T>(p1_10, p1_11, a1, b1_0, b1_1);
        dg::load_frag(a1, ap, ao2, ao3);
    }
    dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
    dg::mma<T>(p1_00, p1_01, a0, b0_0, b0_1);
    dg::load_frag(a0, ap + 16, ao0, ao1);
    dg::mma<T>(p1_10, p1_11, a1, b0_0, b0_1);
    dg::load_frag(a1, ap + 16, ao2, ao3);
    dg::mma<T>(p1_00, p1_01, a0, b1_0, b1_1);
    dg::mma<T>(p1_10, p1_11, a1, b1_0, b1_1);
}
p0_00 += p1_00; p0_01 += p1_01; p0_10 += p1_10; p0_11 += p1_11;
dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, p0_00, p0_01);
dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, p0_10, p0_11);
"""#,
        header: header, ensureRowContiguous: true)

    // MARK: - Kernel

    private static let ppFastGrouped2Kernel = makeFastGroupedKernel(count: 2)
    private static let ppFastGrouped3Kernel = makeFastGroupedKernel(count: 3)

    private static func makeFastGroupedKernel(count: Int) -> MLXFast.MLXFastKernel {
        let select = count == 3 ? """
if (gtx < T0) {
    x = x0; w = w0; y = y0; N = N0; tx = gtx;
} else if (gtx < T0 + T1) {
    x = x1; w = w1; y = y1; N = N1; tx = gtx - T0;
} else {
    x = x2; w = w2; y = y2; N = N2; tx = gtx - (T0 + T1);
}
""" : """
if (gtx < T0) {
    x = x0; w = w0; y = y0; N = N0; tx = gtx;
} else {
    x = x1; w = w1; y = y1; N = N1; tx = gtx - T0;
}
"""
        return MLXFast.metalKernel(
            name: count == 3 ? "inkling2_prefill_gemm_pp_group3" : "inkling2_prefill_gemm_pp_group2",
            inputNames: count == 3 ? ["x0", "x1", "x2", "w0", "w1", "w2"] : ["x0", "x1", "w0", "w1"],
            outputNames: count == 3 ? ["y0", "y1", "y2"] : ["y0", "y1"],
            source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x0_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int gtx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const device T* x;
const device T* w;
device T* y;
int N;
int tx;
\#(select)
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
dg::store_frag16x32_dyn<T, ALIGN_M, ALIGN_N>(y, M, N, r0, c0, fc, c00, c01);
dg::store_frag16x32_dyn<T, ALIGN_M, ALIGN_N>(y, M, N, r0 + 16, c0, fc, c10, c11);
"""#,
            header: header, ensureRowContiguous: true)
    }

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
template <typename T, bool ALIGN_M, bool ALIGN_N>
inline void store_frag16x32_dyn(
    device T* y, int M, int N, int r0, int c0, short2 fc,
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
