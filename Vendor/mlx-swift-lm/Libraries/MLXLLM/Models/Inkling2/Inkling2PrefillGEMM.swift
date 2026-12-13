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
    /// `DARKBLOOM_INKLING2_PREFILL_GEMM_SG2X=0|1`: boot-race register-blocked `64x32` & `32x64` per-SG NAX
    /// challengers (`pp_128x64_64x32`, `pp_64x64_64x32`, `pp_64x128_32x64`) at `M=512` (0-ULP + >=2.5% gate, default `1`).
    static let sg2xEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_SG2X", default: true)
    /// `DARKBLOOM_INKLING2_PREFILL_GEMM_REFILL=0|1`: boot-race single-buffer B (`BK=16`, `-8` GPRs)
    /// refill NAX challengers (`pp_64x64_refill`, `pp_32x64_refill`) at `M=512` (0-ULP + <=0.980 gate, default `1`).
    static let refillEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_REFILL", default: true)
    /// `DARKBLOOM_INKLING2_PREFILL_GROUPED3=0|1`: single-grid 3-matrix grouped NAX QKV launch
    /// (`fastMatmul3`), boot-raced at `M=512` against the 3 live `fastMatmul` calls (0-ULP + <=0.990 gate, default `1`).
    static let grouped3Enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GROUPED3", default: true)
    /// N-padding alignment step for `Inkling2Attention.concatPadded`: `64` when `pp_64x64_2x2` is active
    /// (`DARKBLOOM_INKLING2_PF_ALIGN64=0` keeps `128`), saving 64 wasted zero-padded rows on QKV projections.
    static let alignNPadStep: Int =
        (all64Enabled && !envFastConfig.forced && envFlag("DARKBLOOM_INKLING2_PF_ALIGN64", default: true)) ? 64 : 128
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

    enum SGKernel: Hashable, Sendable { case sg32x32, sg32x32Refill, sg64x32, sg32x64 }

    struct FastConfig: Hashable, Sendable {
        let name: String
        let bm: Int; let bn: Int; let bk: Int; let wm: Int; let wn: Int; let swizMax: Int
        let sgKernel: SGKernel
        init(
            name: String, bm: Int, bn: Int, bk: Int, wm: Int, wn: Int, swizMax: Int,
            sgKernel: SGKernel = .sg32x32
        ) {
            self.name = name; self.bm = bm; self.bn = bn; self.bk = bk
            self.wm = wm; self.wn = wn; self.swizMax = swizMax; self.sgKernel = sgKernel
        }
        var threads: Int { 32 * wm * wn }
        var sgM: Int { sgKernel == .sg64x32 ? 64 : 32 }
        var sgN: Int { sgKernel == .sg32x64 ? 64 : 32 }
    }

    private static let pp64x128 = FastConfig(
        name: "pp_64x128_2x4", bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, swizMax: 2)
    private static let pp64x64 = FastConfig(
        name: "pp_64x64_2x2", bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 3)
    private static let pp32x128 = FastConfig(
        name: "pp_32x128_1x4", bm: 32, bn: 128, bk: 32, wm: 1, wn: 4, swizMax: 3)
    private static let pp32x64 = FastConfig(
        name: "pp_32x64_1x2", bm: 32, bn: 64, bk: 32, wm: 1, wn: 2, swizMax: 3)
    private static let pp64x64Refill = FastConfig(
        name: "pp_64x64_refill", bm: 64, bn: 64, bk: 16, wm: 2, wn: 2, swizMax: 3, sgKernel: .sg32x32Refill)
    private static let pp32x64Refill = FastConfig(
        name: "pp_32x64_refill", bm: 32, bn: 64, bk: 16, wm: 1, wn: 2, swizMax: 3, sgKernel: .sg32x32Refill)
    private static let pp128x64_64x32 = FastConfig(
        name: "pp_128x64_64x32", bm: 128, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 2, sgKernel: .sg64x32)
    private static let pp64x64_64x32 = FastConfig(
        name: "pp_64x64_64x32", bm: 64, bn: 64, bk: 32, wm: 1, wn: 2, swizMax: 3, sgKernel: .sg64x32)
    private static let pp64x128_32x64 = FastConfig(
        name: "pp_64x128_32x64", bm: 64, bn: 128, bk: 32, wm: 2, wn: 2, swizMax: 3, sgKernel: .sg32x64)

    private static let sg2xChallengers: [FastConfig] = [pp128x64_64x32, pp64x64_64x32, pp64x128_32x64]
    private static let refillChallengers: [FastConfig] = [pp64x64Refill, pp32x64Refill]

    /// Proven zero-spill barrier-free ping-pong NAX configs (`pp_32x128_1x4` 4-SG default).
    static let fastCandidates: [FastConfig] = [
        pp32x128, pp64x64, pp64x128, pp32x64,
        pp64x64Refill, pp32x64Refill,
        pp128x64_64x32, pp64x64_64x32, pp64x128_32x64,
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
            let kernel: MLXFast.MLXFastKernel
            let alignM: Bool
            let alignN: Bool
            switch config.sgKernel {
            case .sg32x32:
                kernel = ppFastKernel
                alignM = (m % config.bm == 0)
                alignN = (n % config.bn == 0)
            case .sg32x32Refill:
                kernel = ppFastRefillKernel
                alignM = (m % config.sgM == 0)
                alignN = (n % config.sgN == 0)
            case .sg64x32:
                kernel = ppFast64x32SGKernel
                alignM = (m % config.sgM == 0)
                alignN = (n % config.sgN == 0)
            case .sg32x64:
                kernel = ppFast32x64SGKernel
                alignM = (m % config.sgM == 0)
                alignN = (n % config.sgN == 0)
            }
            return kernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz),
                    ("WM", config.wm), ("WN", config.wn),
                    ("ALIGN_M", alignM), ("ALIGN_N", alignN),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    /// Deterministic pinned selection with one-shot 0-ULP parity guard + boot-only SG2x self-race per shape.
    private final class FastResolver: @unchecked Sendable {
        struct ShapeKey: Hashable { let n: Int; let k: Int; let dtype: DType }
        private let lock = NSLock()
        private var cache: [ShapeKey: FastConfig?] = [:]

        func resolve(m: Int, weight w: MLXArray, dtype: DType, allowRace: Bool = false) -> FastConfig? {
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let chosen = verifyAndWarm(m: m, weight: w, dtype: dtype, allowRace: allowRace)
            return lock.withLock {
                if let existing = cache[key] { return existing }
                cache[key] = chosen; return chosen
            }
        }

        private func raceSG2x(
            incumbent: FastConfig, outU16: MLXArray, xSynth: MLXArray, weight w: MLXArray
        ) -> FastConfig {
            let n = w.dim(0), k = w.dim(1)
            let reps = (n >= 4096) ? 4 : 8
            func elapsed(_ c: FastConfig) -> Double {
                let outs = (0 ..< reps).map { _ in Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: c) }
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(outs)
                return Double(DispatchTime.now().uptimeNanoseconds - t0)
            }
            var challengers = [FastConfig]()
            if Inkling2PrefillGEMM.sg2xEnabled {
                challengers.append(contentsOf: Inkling2PrefillGEMM.sg2xChallengers)
            }
            if Inkling2PrefillGEMM.refillEnabled {
                challengers.append(contentsOf: Inkling2PrefillGEMM.refillChallengers)
            }
            var best = incumbent
            var bestRatio = 1.0
            for cand in challengers {
                guard k % cand.bk == 0 else { continue }
                let trial = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cand)
                eval(trial)
                let exact = trial.shape == [512, n]
                    && (trial.view(dtype: .uint16) .== outU16).all().item(Bool.self)
                guard exact else {
                    if Inkling2PrefillGEMM.logEnabled {
                        fputs("[prefill-gemm] race 512x\(n)x\(k) \(cand.name) parity=FAIL\n", stderr)
                    }
                    continue
                }
                _ = elapsed(incumbent)
                _ = elapsed(cand)
                var ratios = [Double]()
                ratios.reserveCapacity(6)
                var valid = true
                for i in 0 ..< 6 {
                    let baseFirst = i.isMultiple(of: 2)
                    let tFirst = elapsed(baseFirst ? incumbent : cand)
                    let tSecond = elapsed(baseFirst ? cand : incumbent)
                    guard tFirst > 0, tSecond > 0 else { valid = false; break }
                    ratios.append(baseFirst ? (tSecond / tFirst) : (tFirst / tSecond))
                }
                guard valid, ratios.count == 6 else { continue }
                let wins = ratios.filter { $0 < 1.0 }.count
                ratios.sort()
                let med = (ratios[2] + ratios[3]) * 0.5
                if Inkling2PrefillGEMM.logEnabled {
                    fputs("[prefill-gemm] race 512x\(n)x\(k) \(cand.name) vs \(incumbent.name) wins=\(wins)/6 med=\(String(format: "%.4f", med))\n", stderr)
                }
                let medGate = (cand.sgKernel == .sg32x32Refill) ? 0.980 : 0.975
                if wins >= 5 && med <= medGate && med < bestRatio {
                    bestRatio = med
                    best = cand
                }
            }
            return best
        }

        private func verifyAndWarm(m: Int, weight w: MLXArray, dtype: DType, allowRace: Bool) -> FastConfig? {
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
            var chosen: FastConfig? = ok ? cfg : nil
            if ok, allowRace, benchM == 512, !Inkling2PrefillGEMM.envFastConfig.forced,
                (Inkling2PrefillGEMM.sg2xEnabled || Inkling2PrefillGEMM.refillEnabled),
                Device.defaultDevice().deviceType == .gpu
            {
                let outU16 = out.view(dtype: .uint16)
                eval(outU16)
                chosen = raceSG2x(incumbent: cfg, outU16: outU16, xSynth: xSynth, weight: w)
            }
            if Inkling2PrefillGEMM.logEnabled {
                fputs("[prefill-gemm] \(benchM)x\(n)x\(k) pinned=\(chosen?.name ?? "mlx") base=\(cfg.name) parity=\(ok ? "ok" : "fallback")\n", stderr)
            }
            Memory.clearCache()
            return chosen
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
        _ = fastResolver.resolve(m: 512, weight: w, dtype: w.dtype, allowRace: true)
    }

    static func fastMatmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard fastActive, x.ndim >= 2, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let shape = x.shape, k = shape.last!, rows = x.size / max(k, 1), n = w.dim(0)
        guard k == w.dim(1) else { return nil }
        if matchesRegularNAX(rows: rows, n: n, k: k),
            let config = fastResolver.resolve(m: rows, weight: w, dtype: x.dtype, allowRace: false)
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

    // MARK: - Single-grid 3-matrix grouped NAX QKV (`fastMatmul3`)

    private struct Grouped3LaunchKey: Hashable {
        let config: FastConfig
        let m: Int; let n0: Int; let n1: Int; let n2: Int; let k: Int; let swiz: Int; let dtype: DType
    }

    private final class Grouped3LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Grouped3LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: Grouped3LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count >= 4096 { cache.removeAll() }
                let built = make(); cache[key] = built; return built
            }
        }
    }

    private static let grouped3Launches = Grouped3LaunchCache()

    private static func runGrouped3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        _ w0: MLXArray, _ w1: MLXArray, _ w2: MLXArray,
        config: FastConfig
    ) -> [MLXArray] {
        let m = x0.dim(0), k = x0.dim(1)
        let n0 = w0.dim(0), n1 = w1.dim(0), n2 = w2.dim(0)
        let tilesM = (m + config.bm - 1) / config.bm
        let t0 = (n0 + config.bn - 1) / config.bn
        let t1 = (n1 + config.bn - 1) / config.bn
        let t2 = (n2 + config.bn - 1) / config.bn
        let tilesN = t0 + t1 + t2
        let swiz: Int
        if config.swizMax >= 3 && tilesM >= 8 && tilesN >= 2 {
            swiz = 3
        } else if tilesM >= 4 && tilesN >= 4 {
            swiz = 2
        } else {
            swiz = 0
        }
        let launch = grouped3Launches.launch(
            Grouped3LaunchKey(
                config: config, m: m, n0: n0, n1: n1, n2: n2, k: k, swiz: swiz, dtype: x0.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * config.threads, gy = (tilesM + span - 1) / span
            let kernel: MLXFast.MLXFastKernel
            switch config.sgKernel {
            case .sg32x32: kernel = ppGrouped3SG32x32Kernel
            case .sg32x32Refill: kernel = ppGrouped3SG32x32RefillKernel
            case .sg64x32: kernel = ppGrouped3SG64x32Kernel
            case .sg32x64: kernel = ppGrouped3SG32x64Kernel
            }
            let alignM = (m % config.sgM == 0)
            let alignN = (n0 % config.sgN == 0) && (n1 % config.sgN == 0) && (n2 % config.sgN == 0)
            return kernel.prepare(
                template: [
                    ("T", x0.dtype), ("N0", n0), ("N1", n1), ("N2", n2), ("K", k),
                    ("SWIZ", swiz), ("WM", config.wm), ("WN", config.wn),
                    ("ALIGN_M", alignM), ("ALIGN_N", alignN),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n0], [m, n1], [m, n2]],
                outputDTypes: [x0.dtype, x0.dtype, x0.dtype])
        }
        return launch([x0, x1, x2, w0, w1, w2])
    }

    /// Boot-only `M=512` 0-ULP + 6x ABBA race of grouped-3 NAX configs against the 3 live `fastMatmul` calls.
    private final class Grouped3Resolver: @unchecked Sendable {
        struct ShapeKey: Hashable {
            let n0: Int; let n1: Int; let n2: Int; let k: Int; let dtype: DType
        }
        private let lock = NSLock()
        private var cache: [ShapeKey: FastConfig?] = [:]

        func resolve(
            w0: MLXArray, w1: MLXArray, w2: MLXArray, dtype: DType, allowRace: Bool = false
        ) -> FastConfig? {
            let key = ShapeKey(
                n0: w0.dim(0), n1: w1.dim(0), n2: w2.dim(0), k: w0.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            guard allowRace else { return nil }
            let chosen = verifyAndRace(w0: w0, w1: w1, w2: w2, dtype: dtype)
            return lock.withLock {
                if let existing = cache[key] { return existing }
                cache[key] = chosen
                return chosen
            }
        }

        private func verifyAndRace(
            w0: MLXArray, w1: MLXArray, w2: MLXArray, dtype: DType
        ) -> FastConfig? {
            guard !Inkling2PrefillGEMM.envFastConfig.forced,
                Device.defaultDevice().deviceType == .gpu
            else { return nil }
            let n0 = w0.dim(0), n1 = w1.dim(0), n2 = w2.dim(0), k = w0.dim(1)
            guard let c0 = Inkling2PrefillGEMM.fastResolver.resolve(m: 512, weight: w0, dtype: dtype, allowRace: true),
                let c1 = Inkling2PrefillGEMM.fastResolver.resolve(m: 512, weight: w1, dtype: dtype, allowRace: true),
                let c2 = Inkling2PrefillGEMM.fastResolver.resolve(m: 512, weight: w2, dtype: dtype, allowRace: true)
            else { return nil }
            let idx = MLXArray(0 ..< (512 * k)).asType(.float32)
            let x0 = sin((idx * Float(0.0017)) - Float(0.4)).asType(dtype).reshaped(512, k)
            let x1 = cos((idx * Float(0.0013)) + Float(0.2)).asType(dtype).reshaped(512, k)
            let x2 = sin((idx * Float(0.0011)) + Float(0.5)).asType(dtype).reshaped(512, k)
            eval(x0, x1, x2, w0, w1, w2)
            let r0U16 = Inkling2PrefillGEMM.runFast(x0, weight: w0, config: c0).view(dtype: .uint16)
            let r1U16 = Inkling2PrefillGEMM.runFast(x1, weight: w1, config: c1).view(dtype: .uint16)
            let r2U16 = Inkling2PrefillGEMM.runFast(x2, weight: w2, config: c2).view(dtype: .uint16)
            eval(r0U16, r1U16, r2U16)

            let reps = 4
            func elapsedBase() -> Double {
                var outs = [MLXArray]()
                outs.reserveCapacity(reps * 3)
                for _ in 0 ..< reps {
                    outs.append(Inkling2PrefillGEMM.runFast(x0, weight: w0, config: c0))
                    outs.append(Inkling2PrefillGEMM.runFast(x1, weight: w1, config: c1))
                    outs.append(Inkling2PrefillGEMM.runFast(x2, weight: w2, config: c2))
                }
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(outs)
                return Double(DispatchTime.now().uptimeNanoseconds - t0)
            }
            func elapsedCand(_ c: FastConfig) -> Double {
                var outs = [MLXArray]()
                outs.reserveCapacity(reps * 3)
                for _ in 0 ..< reps {
                    outs.append(contentsOf: Inkling2PrefillGEMM.runGrouped3(x0, x1, x2, w0, w1, w2, config: c))
                }
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(outs)
                return Double(DispatchTime.now().uptimeNanoseconds - t0)
            }

            var candidates: [FastConfig] = [
                Inkling2PrefillGEMM.pp64x64, Inkling2PrefillGEMM.pp32x64,
                Inkling2PrefillGEMM.pp32x128, Inkling2PrefillGEMM.pp64x128,
            ]
            if Inkling2PrefillGEMM.refillEnabled {
                candidates.append(contentsOf: Inkling2PrefillGEMM.refillChallengers)
            }
            if Inkling2PrefillGEMM.sg2xEnabled {
                candidates.append(contentsOf: Inkling2PrefillGEMM.sg2xChallengers)
            }

            var best: FastConfig? = nil
            var bestRatio = 1.0
            for cand in candidates {
                guard k % cand.bk == 0 else { continue }
                let trial = Inkling2PrefillGEMM.runGrouped3(x0, x1, x2, w0, w1, w2, config: cand)
                eval(trial[0], trial[1], trial[2])
                let exact =
                    trial[0].shape == [512, n0] && trial[1].shape == [512, n1] && trial[2].shape == [512, n2]
                    && (trial[0].view(dtype: .uint16) .== r0U16).all().item(Bool.self)
                    && (trial[1].view(dtype: .uint16) .== r1U16).all().item(Bool.self)
                    && (trial[2].view(dtype: .uint16) .== r2U16).all().item(Bool.self)
                guard exact else {
                    if Inkling2PrefillGEMM.logEnabled {
                        fputs("[prefill-gemm] grouped3 512x(\(n0),\(n1),\(n2))x\(k) \(cand.name) parity=FAIL\n", stderr)
                    }
                    continue
                }
                _ = elapsedBase()
                _ = elapsedCand(cand)
                var ratios = [Double]()
                ratios.reserveCapacity(6)
                var valid = true
                for i in 0 ..< 6 {
                    let baseFirst = i.isMultiple(of: 2)
                    let tFirst = baseFirst ? elapsedBase() : elapsedCand(cand)
                    let tSecond = baseFirst ? elapsedCand(cand) : elapsedBase()
                    guard tFirst > 0, tSecond > 0 else { valid = false; break }
                    ratios.append(baseFirst ? (tSecond / tFirst) : (tFirst / tSecond))
                }
                guard valid, ratios.count == 6 else { continue }
                let wins = ratios.filter { $0 < 1.0 }.count
                ratios.sort()
                let med = (ratios[2] + ratios[3]) * 0.5
                if Inkling2PrefillGEMM.logEnabled {
                    fputs("[prefill-gemm] grouped3 512x(\(n0),\(n1),\(n2))x\(k) \(cand.name) vs (\(c0.name),\(c1.name),\(c2.name)) wins=\(wins)/6 med=\(String(format: "%.4f", med))\n", stderr)
                }
                if wins >= 5 && med <= 0.990 && med < bestRatio {
                    bestRatio = med
                    best = cand
                }
            }
            if Inkling2PrefillGEMM.logEnabled {
                fputs("[prefill-gemm] grouped3 512x(\(n0),\(n1),\(n2))x\(k) chosen=\(best?.name ?? "split3")\n", stderr)
            }
            Memory.clearCache()
            return best
        }
    }

    private static let grouped3Resolver = Grouped3Resolver()

    static func warmGrouped3(w0: MLXArray, w1: MLXArray, w2: MLXArray) {
        guard grouped3Enabled, fastActive, !envFastConfig.forced,
            w0.ndim == 2, w1.ndim == 2, w2.ndim == 2,
            w0.dtype == .bfloat16 || w0.dtype == .float16,
            w1.dtype == w0.dtype, w2.dtype == w0.dtype
        else { return }
        let k = w0.dim(1)
        guard k == w1.dim(1), k == w2.dim(1),
            matchesRegularNAX(rows: 512, n: w0.dim(0), k: k),
            matchesRegularNAX(rows: 512, n: w1.dim(0), k: k),
            matchesRegularNAX(rows: 512, n: w2.dim(0), k: k)
        else { return }
        _ = grouped3Resolver.resolve(w0: w0, w1: w1, w2: w2, dtype: w0.dtype, allowRace: true)
    }

    static func fastMatmul3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard grouped3Enabled, fastActive, !envFastConfig.forced,
            x0.ndim >= 2, x0.shape == x1.shape, x0.shape == x2.shape,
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
            let config = grouped3Resolver.resolve(w0: w0, w1: w1, w2: w2, dtype: x0.dtype, allowRace: false),
            k % config.bk == 0
        else { return nil }
        let out = runGrouped3(
            x0.reshaped(rows, k), x1.reshaped(rows, k), x2.reshaped(rows, k),
            w0, w1, w2, config: config)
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

    /// Register-blocked `64x32` per-SG barrier-free ping-pong NAX GEMM (4x `16x32` MMAs per `b` load,
    /// 2x weight reuse in registers, 0 B TG mem, 0 barriers, bit-exact K=16 accumulation order).
    private static let ppFast64x32SGKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_pp64x32sg",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 64) + (int(sg) / WN) * 64, c0 = tx * (WN * 32) + (int(sg) % WN) * 32;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
const device T* ap = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
const int ao4 = ALIGN_M ? 32 * K : (min(r0 + int(fc.y) + 32, M - 1) - r0) * K;
const int ao5 = ALIGN_M ? 40 * K : (min(r0 + int(fc.y) + 40, M - 1) - r0) * K;
const int ao6 = ALIGN_M ? 48 * K : (min(r0 + int(fc.y) + 48, M - 1) - r0) * K;
const int ao7 = ALIGN_M ? 56 * K : (min(r0 + int(fc.y) + 56, M - 1) - r0) * K;
const device T* bp = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
device T* const d0 = (ALIGN_M && ALIGN_N && (N % 4 == 0)) ? (y + size_t(r0 + int(fc.y)) * N + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb0 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tb1 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc0 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc2 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc3 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc0[i] = 0.0f; tc1[i] = 0.0f; tc2[i] = 0.0f; tc3[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 32; k0 += 32) {
    op.run(ta0, tb0, tc0);
    dg::load_ta(ta0, ap, ao4, ao5);
    op.run(ta1, tb0, tc1);
    dg::load_ta(ta1, ap, ao6, ao7);
    dg::load_tb(tb1, bp + 16, bo0, bo1, bo2, bo3);
    op.run(ta0, tb0, tc2);
    dg::load_ta(ta0, ap + 16, ao0, ao1);
    op.run(ta1, tb0, tc3);
    dg::load_ta(ta1, ap + 16, ao2, ao3);
    ap += 16; bp += 32;
    op.run(ta0, tb1, tc0);
    dg::load_ta(ta0, ap, ao4, ao5);
    op.run(ta1, tb1, tc1);
    dg::load_ta(ta1, ap, ao6, ao7);
    dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
    ap += 16;
    op.run(ta0, tb1, tc2);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb1, tc3);
    dg::load_ta(ta1, ap, ao2, ao3);
}
op.run(ta0, tb0, tc0);
dg::load_ta(ta0, ap, ao4, ao5);
op.run(ta1, tb0, tc1);
dg::load_ta(ta1, ap, ao6, ao7);
dg::load_tb(tb1, bp + 16, bo0, bo1, bo2, bo3);
op.run(ta0, tb0, tc2);
dg::load_ta(ta0, ap + 16, ao0, ao1);
op.run(ta1, tb0, tc3);
dg::load_ta(ta1, ap + 16, ao2, ao3);
ap += 16;
op.run(ta0, tb1, tc0);
dg::load_ta(ta0, ap, ao4, ao5);
op.run(ta1, tb1, tc1);
dg::load_ta(ta1, ap, ao6, ao7);
op.run(ta0, tb1, tc2);
op.run(ta1, tb1, tc3);
if constexpr (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
    dg::store_tc16x32_aligned<T, N>(d0, tc0);
    dg::store_tc16x32_aligned<T, N>(d0 + size_t(16) * N, tc1);
    dg::store_tc16x32_aligned<T, N>(d0 + size_t(32) * N, tc2);
    dg::store_tc16x32_aligned<T, N>(d0 + size_t(48) * N, tc3);
} else {
    dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0, c0, fc, tc0);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0 + 16, c0, fc, tc1);
    if (ALIGN_M || r0 + 32 < M) dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0 + 32, c0, fc, tc2);
    if (ALIGN_M || r0 + 48 < M) dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0 + 48, c0, fc, tc3);
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Register-blocked `32x64` per-SG barrier-free ping-pong NAX GEMM (4x `16x32` MMAs per `a` load,
    /// 2x activation reuse in registers, 0 B TG mem, 0 barriers, bit-exact K=16 accumulation order).
    private static let ppFast32x64SGKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_pp32x64sg",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * (WN * 64) + (int(sg) % WN) * 64;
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
const int bo4 = ALIGN_N ? 32 * K : (min(c0 + int(fc.y) + 32, N - 1) - c0) * K;
const int bo5 = ALIGN_N ? 40 * K : (min(c0 + int(fc.y) + 40, N - 1) - c0) * K;
const int bo6 = ALIGN_N ? 48 * K : (min(c0 + int(fc.y) + 48, N - 1) - c0) * K;
const int bo7 = ALIGN_N ? 56 * K : (min(c0 + int(fc.y) + 56, N - 1) - c0) * K;
device T* const d0 = (ALIGN_M && ALIGN_N && (N % 4 == 0)) ? (y + size_t(r0 + int(fc.y)) * N + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb0 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tb1 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc00 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc10 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc01 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc11 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc00[i] = 0.0f; tc10[i] = 0.0f; tc01[i] = 0.0f; tc11[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 16; k0 += 16) {
    dg::load_tb(tb1, bp, bo4, bo5, bo6, bo7);
    op.run(ta0, tb0, tc00);
    op.run(ta1, tb0, tc10);
    ap += 16; bp += 16;
    dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
    op.run(ta0, tb1, tc01);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb1, tc11);
    dg::load_ta(ta1, ap, ao2, ao3);
}
dg::load_tb(tb1, bp, bo4, bo5, bo6, bo7);
op.run(ta0, tb0, tc00);
op.run(ta1, tb0, tc10);
op.run(ta0, tb1, tc01);
op.run(ta1, tb1, tc11);
if constexpr (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
    dg::store_tc16x32_aligned<T, N>(d0, tc00);
    dg::store_tc16x32_aligned<T, N>(d0 + size_t(16) * N, tc10);
    dg::store_tc16x32_aligned<T, N>(d0 + 32, tc01);
    dg::store_tc16x32_aligned<T, N>(d0 + size_t(16) * N + 32, tc11);
} else {
    dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0, c0, fc, tc00);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0 + 16, c0, fc, tc10);
    if (ALIGN_N || c0 + 32 < N) {
        dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0, c0 + 32, fc, tc01);
        if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32<T, N, ALIGN_M, ALIGN_N>(d0, M, r0 + 16, c0 + 32, fc, tc11);
    }
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-buffer B (`BK=16`, `-8` GPRs) barrier-free refill NAX GEMM (`32x32` per SG,
    /// refilling `ta0` after MMA 0 and `tb + ta1` after MMA 1, bit-exact linear-K `16x32x16` order).
    private static let ppFastRefillKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_pp_refill",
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
device T* const d0 = (ALIGN_M && ALIGN_N && (N % 4 == 0)) ? (y + size_t(r0 + int(fc.y)) * N + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc0 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb)>, float>();
auto tc1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc0[i] = 0.0f; tc1[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 16; k0 += 16) {
    ap += 16; bp += 16;
    op.run(ta0, tb, tc0);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb, tc1);
    dg::load_tb(tb, bp, bo0, bo1, bo2, bo3);
    dg::load_ta(ta1, ap, ao2, ao3);
}
op.run(ta0, tb, tc0);
op.run(ta1, tb, tc1);
if constexpr (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
    dg::store_tc16x32_aligned<T, N>(d0, tc0);
    dg::store_tc16x32_aligned<T, N>(d0 + size_t(16) * N, tc1);
} else {
    dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0, c0, fc, tc0);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 16, c0, fc, tc1);
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-grid 3-matrix grouped NAX GEMM (`32x32` per SG, double-buffered `tb0/tb1`, uniform TG routing).
    private static let ppGrouped3SG32x32Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3_32x32",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x0_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int txAll = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
constexpr int BN = WN * 32;
constexpr int T0 = (N0 + BN - 1) / BN;
constexpr int T1 = (N1 + BN - 1) / BN;
const bool is0 = (txAll < T0);
const bool is1 = (!is0 && txAll < T0 + T1);
const int tx = is0 ? txAll : (is1 ? (txAll - T0) : (txAll - T0 - T1));
const int N = is0 ? N0 : (is1 ? N1 : N2);
const device T* x = is0 ? x0 : (is1 ? x1 : x2);
const device T* w = is0 ? w0 : (is1 ? w1 : w2);
device T* y = is0 ? y0 : (is1 ? y1 : y2);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * BN + (int(sg) % WN) * 32;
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
constexpr bool MOD4_ALL = (N0 % 4 == 0) && (N1 % 4 == 0) && (N2 % 4 == 0);
device T* const d0 = (ALIGN_M && ALIGN_N && MOD4_ALL) ? (y + size_t(r0 + int(fc.y)) * size_t(N) + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb0 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tb1 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc0 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc0[i] = 0.0f; tc1[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 32; k0 += 32) {
    dg::load_tb(tb1, bp + 16, bo0, bo1, bo2, bo3);
    op.run(ta0, tb0, tc0);
    dg::load_ta(ta0, ap + 16, ao0, ao1);
    op.run(ta1, tb0, tc1);
    dg::load_ta(ta1, ap + 16, ao2, ao3);
    ap += 32; bp += 32;
    dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
    op.run(ta0, tb1, tc0);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb1, tc1);
    dg::load_ta(ta1, ap, ao2, ao3);
}
dg::load_tb(tb1, bp + 16, bo0, bo1, bo2, bo3);
op.run(ta0, tb0, tc0);
dg::load_ta(ta0, ap + 16, ao0, ao1);
op.run(ta1, tb0, tc1);
dg::load_ta(ta1, ap + 16, ao2, ao3);
op.run(ta0, tb1, tc0);
op.run(ta1, tb1, tc1);
if constexpr (ALIGN_M && ALIGN_N && MOD4_ALL) {
    dg::store_tc16x32_aligned_rt<T>(d0, N, tc0);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(16) * size_t(N), N, tc1);
} else {
    dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0, c0, fc, tc0);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 16, c0, fc, tc1);
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-grid 3-matrix grouped NAX GEMM (`32x32` per SG, single-buffer `tb` refill, `-8` GPRs, uniform TG routing).
    private static let ppGrouped3SG32x32RefillKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3_refill",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x0_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int txAll = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
constexpr int BN = WN * 32;
constexpr int T0 = (N0 + BN - 1) / BN;
constexpr int T1 = (N1 + BN - 1) / BN;
const bool is0 = (txAll < T0);
const bool is1 = (!is0 && txAll < T0 + T1);
const int tx = is0 ? txAll : (is1 ? (txAll - T0) : (txAll - T0 - T1));
const int N = is0 ? N0 : (is1 ? N1 : N2);
const device T* x = is0 ? x0 : (is1 ? x1 : x2);
const device T* w = is0 ? w0 : (is1 ? w1 : w2);
device T* y = is0 ? y0 : (is1 ? y1 : y2);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * BN + (int(sg) % WN) * 32;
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
constexpr bool MOD4_ALL = (N0 % 4 == 0) && (N1 % 4 == 0) && (N2 % 4 == 0);
device T* const d0 = (ALIGN_M && ALIGN_N && MOD4_ALL) ? (y + size_t(r0 + int(fc.y)) * size_t(N) + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc0 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb)>, float>();
auto tc1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc0[i] = 0.0f; tc1[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 16; k0 += 16) {
    ap += 16; bp += 16;
    op.run(ta0, tb, tc0);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb, tc1);
    dg::load_tb(tb, bp, bo0, bo1, bo2, bo3);
    dg::load_ta(ta1, ap, ao2, ao3);
}
op.run(ta0, tb, tc0);
op.run(ta1, tb, tc1);
if constexpr (ALIGN_M && ALIGN_N && MOD4_ALL) {
    dg::store_tc16x32_aligned_rt<T>(d0, N, tc0);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(16) * size_t(N), N, tc1);
} else {
    dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0, c0, fc, tc0);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 16, c0, fc, tc1);
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-grid 3-matrix grouped NAX GEMM (`64x32` per SG, 4x MMA per `tb`, uniform TG routing).
    private static let ppGrouped3SG64x32Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3_64x32",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x0_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int txAll = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
constexpr int BN = WN * 32;
constexpr int T0 = (N0 + BN - 1) / BN;
constexpr int T1 = (N1 + BN - 1) / BN;
const bool is0 = (txAll < T0);
const bool is1 = (!is0 && txAll < T0 + T1);
const int tx = is0 ? txAll : (is1 ? (txAll - T0) : (txAll - T0 - T1));
const int N = is0 ? N0 : (is1 ? N1 : N2);
const device T* x = is0 ? x0 : (is1 ? x1 : x2);
const device T* w = is0 ? w0 : (is1 ? w1 : w2);
device T* y = is0 ? y0 : (is1 ? y1 : y2);
const int r0 = ty * (WM * 64) + (int(sg) / WN) * 64, c0 = tx * BN + (int(sg) % WN) * 32;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
const device T* ap = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
const int ao4 = ALIGN_M ? 32 * K : (min(r0 + int(fc.y) + 32, M - 1) - r0) * K;
const int ao5 = ALIGN_M ? 40 * K : (min(r0 + int(fc.y) + 40, M - 1) - r0) * K;
const int ao6 = ALIGN_M ? 48 * K : (min(r0 + int(fc.y) + 48, M - 1) - r0) * K;
const int ao7 = ALIGN_M ? 56 * K : (min(r0 + int(fc.y) + 56, M - 1) - r0) * K;
const device T* bp = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
constexpr bool MOD4_ALL = (N0 % 4 == 0) && (N1 % 4 == 0) && (N2 % 4 == 0);
device T* const d0 = (ALIGN_M && ALIGN_N && MOD4_ALL) ? (y + size_t(r0 + int(fc.y)) * size_t(N) + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb0 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tb1 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc0 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc2 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc3 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc0[i] = 0.0f; tc1[i] = 0.0f; tc2[i] = 0.0f; tc3[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 32; k0 += 32) {
    op.run(ta0, tb0, tc0);
    dg::load_ta(ta0, ap, ao4, ao5);
    op.run(ta1, tb0, tc1);
    dg::load_ta(ta1, ap, ao6, ao7);
    dg::load_tb(tb1, bp + 16, bo0, bo1, bo2, bo3);
    op.run(ta0, tb0, tc2);
    dg::load_ta(ta0, ap + 16, ao0, ao1);
    op.run(ta1, tb0, tc3);
    dg::load_ta(ta1, ap + 16, ao2, ao3);
    ap += 16; bp += 32;
    op.run(ta0, tb1, tc0);
    dg::load_ta(ta0, ap, ao4, ao5);
    op.run(ta1, tb1, tc1);
    dg::load_ta(ta1, ap, ao6, ao7);
    dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
    ap += 16;
    op.run(ta0, tb1, tc2);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb1, tc3);
    dg::load_ta(ta1, ap, ao2, ao3);
}
op.run(ta0, tb0, tc0);
dg::load_ta(ta0, ap, ao4, ao5);
op.run(ta1, tb0, tc1);
dg::load_ta(ta1, ap, ao6, ao7);
dg::load_tb(tb1, bp + 16, bo0, bo1, bo2, bo3);
op.run(ta0, tb0, tc2);
dg::load_ta(ta0, ap + 16, ao0, ao1);
op.run(ta1, tb0, tc3);
dg::load_ta(ta1, ap + 16, ao2, ao3);
ap += 16;
op.run(ta0, tb1, tc0);
dg::load_ta(ta0, ap, ao4, ao5);
op.run(ta1, tb1, tc1);
dg::load_ta(ta1, ap, ao6, ao7);
op.run(ta0, tb1, tc2);
op.run(ta1, tb1, tc3);
if constexpr (ALIGN_M && ALIGN_N && MOD4_ALL) {
    dg::store_tc16x32_aligned_rt<T>(d0, N, tc0);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(16) * size_t(N), N, tc1);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(32) * size_t(N), N, tc2);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(48) * size_t(N), N, tc3);
} else {
    dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0, c0, fc, tc0);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 16, c0, fc, tc1);
    if (ALIGN_M || r0 + 32 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 32, c0, fc, tc2);
    if (ALIGN_M || r0 + 48 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 48, c0, fc, tc3);
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-grid 3-matrix grouped NAX GEMM (`32x64` per SG, 4x MMA per `ta`, uniform TG routing).
    private static let ppGrouped3SG32x64Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3_32x64",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x0_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int txAll = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
constexpr int BN = WN * 64;
constexpr int T0 = (N0 + BN - 1) / BN;
constexpr int T1 = (N1 + BN - 1) / BN;
const bool is0 = (txAll < T0);
const bool is1 = (!is0 && txAll < T0 + T1);
const int tx = is0 ? txAll : (is1 ? (txAll - T0) : (txAll - T0 - T1));
const int N = is0 ? N0 : (is1 ? N1 : N2);
const device T* x = is0 ? x0 : (is1 ? x1 : x2);
const device T* w = is0 ? w0 : (is1 ? w1 : w2);
device T* y = is0 ? y0 : (is1 ? y1 : y2);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * BN + (int(sg) % WN) * 64;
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
const int bo4 = ALIGN_N ? 32 * K : (min(c0 + int(fc.y) + 32, N - 1) - c0) * K;
const int bo5 = ALIGN_N ? 40 * K : (min(c0 + int(fc.y) + 40, N - 1) - c0) * K;
const int bo6 = ALIGN_N ? 48 * K : (min(c0 + int(fc.y) + 48, N - 1) - c0) * K;
const int bo7 = ALIGN_N ? 56 * K : (min(c0 + int(fc.y) + 56, N - 1) - c0) * K;
constexpr bool MOD4_ALL = (N0 % 4 == 0) && (N1 % 4 == 0) && (N2 % 4 == 0);
device T* const d0 = (ALIGN_M && ALIGN_N && MOD4_ALL) ? (y + size_t(r0 + int(fc.y)) * size_t(N) + (c0 + int(fc.x))) : y;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ta0 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ta1 = op.template get_left_input_cooperative_tensor<T, T, float>();
auto tb0 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tb1 = op.template get_right_input_cooperative_tensor<T, T, float>();
auto tc00 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc10 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc01 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
auto tc11 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<decltype(tb0)>, float>();
_Pragma("clang loop unroll(full)")
for (short i = 0; i < 16; i++) { tc00[i] = 0.0f; tc10[i] = 0.0f; tc01[i] = 0.0f; tc11[i] = 0.0f; }
dg::load_ta(ta0, ap, ao0, ao1);
dg::load_ta(ta1, ap, ao2, ao3);
dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K - 16; k0 += 16) {
    dg::load_tb(tb1, bp, bo4, bo5, bo6, bo7);
    op.run(ta0, tb0, tc00);
    op.run(ta1, tb0, tc10);
    ap += 16; bp += 16;
    dg::load_tb(tb0, bp, bo0, bo1, bo2, bo3);
    op.run(ta0, tb1, tc01);
    dg::load_ta(ta0, ap, ao0, ao1);
    op.run(ta1, tb1, tc11);
    dg::load_ta(ta1, ap, ao2, ao3);
}
dg::load_tb(tb1, bp, bo4, bo5, bo6, bo7);
op.run(ta0, tb0, tc00);
op.run(ta1, tb0, tc10);
op.run(ta0, tb1, tc01);
op.run(ta1, tb1, tc11);
if constexpr (ALIGN_M && ALIGN_N && MOD4_ALL) {
    dg::store_tc16x32_aligned_rt<T>(d0, N, tc00);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(16) * size_t(N), N, tc10);
    dg::store_tc16x32_aligned_rt<T>(d0 + 32, N, tc01);
    dg::store_tc16x32_aligned_rt<T>(d0 + size_t(16) * size_t(N) + 32, N, tc11);
} else {
    dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0, c0, fc, tc00);
    if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 16, c0, fc, tc10);
    if (ALIGN_N || c0 + 32 < N) {
        dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0, c0 + 32, fc, tc01);
        if (ALIGN_M || r0 + 16 < M) dg::store_tc16x32_rt<T, ALIGN_M, ALIGN_N>(d0, M, N, r0 + 16, c0 + 32, fc, tc11);
    }
}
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
template <typename T, typename CT>
__attribute__((always_inline)) inline void load_ta(thread CT& ta, const device T* base, int o0, int o1) {
    const vec<T, 4> v0 = *(const device vec<T, 4>*)(base + o0);
    const vec<T, 4> v1 = *(const device vec<T, 4>*)(base + o1);
    ta[0] = v0[0]; ta[1] = v0[1]; ta[2] = v0[2]; ta[3] = v0[3];
    ta[4] = v1[0]; ta[5] = v1[1]; ta[6] = v1[2]; ta[7] = v1[3];
}
template <typename T, typename CT>
__attribute__((always_inline)) inline void load_tb(thread CT& tb, const device T* base, int o0, int o1, int o2, int o3) {
    const vec<T, 4> v0 = *(const device vec<T, 4>*)(base + o0);
    const vec<T, 4> v1 = *(const device vec<T, 4>*)(base + o1);
    const vec<T, 4> v2 = *(const device vec<T, 4>*)(base + o2);
    const vec<T, 4> v3 = *(const device vec<T, 4>*)(base + o3);
    tb[0] = v0[0]; tb[1] = v0[1]; tb[2] = v0[2]; tb[3] = v0[3];
    tb[4] = v1[0]; tb[5] = v1[1]; tb[6] = v1[2]; tb[7] = v1[3];
    tb[8] = v2[0]; tb[9] = v2[1]; tb[10] = v2[2]; tb[11] = v2[3];
    tb[12] = v3[0]; tb[13] = v3[1]; tb[14] = v3[2]; tb[15] = v3[3];
}
template <typename T, int N, typename CT>
__attribute__((always_inline)) inline void store_tc16x32_aligned(device T* d0, thread const CT& tc) {
    vec<T, 4> o0, o1, o2, o3;
    o0[0] = static_cast<T>(tc[0]);  o0[1] = static_cast<T>(tc[1]);  o0[2] = static_cast<T>(tc[2]);  o0[3] = static_cast<T>(tc[3]);
    o1[0] = static_cast<T>(tc[8]);  o1[1] = static_cast<T>(tc[9]);  o1[2] = static_cast<T>(tc[10]); o1[3] = static_cast<T>(tc[11]);
    *(device vec<T, 4>*)(d0) = o0;
    *(device vec<T, 4>*)(d0 + 16) = o1;
    device T* d1 = d0 + size_t(8) * N;
    o2[0] = static_cast<T>(tc[4]);  o2[1] = static_cast<T>(tc[5]);  o2[2] = static_cast<T>(tc[6]);  o2[3] = static_cast<T>(tc[7]);
    o3[0] = static_cast<T>(tc[12]); o3[1] = static_cast<T>(tc[13]); o3[2] = static_cast<T>(tc[14]); o3[3] = static_cast<T>(tc[15]);
    *(device vec<T, 4>*)(d1) = o2;
    *(device vec<T, 4>*)(d1 + 16) = o3;
}
template <typename T, int N, bool ALIGN_M, bool ALIGN_N, typename CT>
__attribute__((always_inline)) inline void store_tc16x32(device T* y, int M, int r0, int c0, short2 fc, thread const CT& tc) {
    vec<float, 8> c0f, c1f;
    c0f[0] = tc[0]; c0f[1] = tc[1]; c0f[2] = tc[2]; c0f[3] = tc[3];
    c0f[4] = tc[4]; c0f[5] = tc[5]; c0f[6] = tc[6]; c0f[7] = tc[7];
    c1f[0] = tc[8]; c1f[1] = tc[9]; c1f[2] = tc[10]; c1f[3] = tc[11];
    c1f[4] = tc[12]; c1f[5] = tc[13]; c1f[6] = tc[14]; c1f[7] = tc[15];
    store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c0f, c1f);
}
template <typename T, typename CT>
__attribute__((always_inline)) inline void store_tc16x32_aligned_rt(device T* d0, int N, thread const CT& tc) {
    vec<T, 4> o0, o1, o2, o3;
    o0[0] = static_cast<T>(tc[0]);  o0[1] = static_cast<T>(tc[1]);  o0[2] = static_cast<T>(tc[2]);  o0[3] = static_cast<T>(tc[3]);
    o1[0] = static_cast<T>(tc[8]);  o1[1] = static_cast<T>(tc[9]);  o1[2] = static_cast<T>(tc[10]); o1[3] = static_cast<T>(tc[11]);
    *(device vec<T, 4>*)(d0) = o0;
    *(device vec<T, 4>*)(d0 + 16) = o1;
    device T* d1 = d0 + size_t(8) * size_t(N);
    o2[0] = static_cast<T>(tc[4]);  o2[1] = static_cast<T>(tc[5]);  o2[2] = static_cast<T>(tc[6]);  o2[3] = static_cast<T>(tc[7]);
    o3[0] = static_cast<T>(tc[12]); o3[1] = static_cast<T>(tc[13]); o3[2] = static_cast<T>(tc[14]); o3[3] = static_cast<T>(tc[15]);
    *(device vec<T, 4>*)(d1) = o2;
    *(device vec<T, 4>*)(d1 + 16) = o3;
}
template <typename T, bool ALIGN_M, bool ALIGN_N, typename CT>
__attribute__((always_inline)) inline void store_tc16x32_rt(
    device T* y, int M, int N, int r0, int c0, short2 fc, thread const CT& tc) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
        const int r = r0 + int(fc.y) + i * 8;
        if (!ALIGN_M && r >= M) continue;
        device T* dr = y + size_t(r) * size_t(N);
        const int n0 = c0 + int(fc.x), n1 = n0 + 16;
        if ((N % 4 == 0) && (ALIGN_N || n0 + 3 < N)) {
            vec<T, 4> o0;
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) o0[j] = static_cast<T>(tc[i * 4 + j]);
            *(device vec<T, 4>*)(dr + n0) = o0;
        } else {
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) if (n0 + j < N) dr[n0 + j] = static_cast<T>(tc[i * 4 + j]);
        }
        if ((N % 4 == 0) && (ALIGN_N || n1 + 3 < N)) {
            vec<T, 4> o1;
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) o1[j] = static_cast<T>(tc[8 + i * 4 + j]);
            *(device vec<T, 4>*)(dr + n1) = o1;
        } else {
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) if (n1 + j < N) dr[n1 + j] = static_cast<T>(tc[8 + i * 4 + j]);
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
