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
    /// `DARKBLOOM_INKLING2_PF_TALL_GEMM=0|1`: compete double-buffered `SM=64, SN=32` (`4x1`/SG)
    /// weight-reusing `ppTall128x64` / `ppTall64x64` kernels in `FastResolver` (0-ULP boot-checked, default `1`).
    static let tallGemmEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_TALL_GEMM", default: true)
    /// `DARKBLOOM_INKLING2_PF_REFILL=0|1`: compete double-buffered K16-refill 32-bit-indexed `refill_64x64_2x2`
    /// inside `FastResolver` for `N=1088, K=2304` (full-attention K/V, 0-ULP boot-checked, default `1`).
    private static let refillEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_REFILL", default: true)
    private enum Grouped3Mode { case auto, disabled, forced, forceTall, forcePP64 }
    /// `DARKBLOOM_INKLING2_PF_GROUPED3=auto|0|1` (default `auto`): boot-verified & boot-autotuned
    /// single-launch grouped Q/K/V GEMM (`ppTallGrouped3Kernel` 128x64 vs `ppGrouped3Kernel` 64x64 vs `3x fastMatmul`)
    /// on sliding controller-bearing attention visits (`6592/1024/1024 x 2304`, 0-ULP).
    private static let grouped3Mode: Grouped3Mode = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PF_GROUPED3"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty
        else { return .auto }
        if ["0", "false", "off", "no"].contains(raw) { return .disabled }
        if ["1", "true", "on", "yes"].contains(raw) { return .forced }
        if raw == "tall" { return .forceTall }
        if raw == "64" || raw == "pp64" { return .forcePP64 }
        return .auto
    }()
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

    // Double-buffered weight-reusing SM=64, SN=32 (4x1 per SG) tall tiles:
    // 4 vertical 16x32 accumulators share 1 double-buffered B panel with a0/a1 ping-pong.
    private static let ppTall128x64 = FastConfig(
        name: "pp_tall_128x64_2x2", bm: 128, bn: 64, bk: 16, wm: 2, wn: 2, swizMax: 2)
    private static let ppTall64x64 = FastConfig(
        name: "pp_tall_64x64_1x2", bm: 64, bn: 64, bk: 16, wm: 1, wn: 2, swizMax: 2)
    private static let refillConfig = FastConfig(
        name: "refill_64x64_2x2", bm: 64, bn: 64, bk: 16, wm: 2, wn: 2, swizMax: 3)

    // Same external tile and swizzle. The alternate SIMD loop consumes K in 16-element steps.
    // Three 32-column panels share the two activation fragments.
    private static let wide96 = FastConfig(
        name: "wide_64x96", bm: 64, bn: 96, bk: 32, wm: 2, wn: 1, swizMax: 3)

    private static let paired64 = FastConfig(
        name: "paired_64x64", bm: 64, bn: 64, bk: 16, wm: 2, wn: 1, swizMax: 3)
    private static let paired32 = FastConfig(
        name: "paired_32x64", bm: 32, bn: 64, bk: 16, wm: 1, wn: 1, swizMax: 3)

    /// Proven zero-spill barrier-free ping-pong NAX configs (`pp_32x128_1x4` 4-SG default).
    static let fastCandidates: [FastConfig] = [
        pp32x128, pp64x64, pp64x128, ppTall128x64, ppTall64x64, refillConfig,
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
        let effConfig: FastConfig =
            (config == refillConfig
                && (swiz == 0 || m < 256 || m % 64 != 0 || n % 64 != 0 || k > 4096 || m * k > Int(UInt32.max)))
            ? pp64x64 : config
        let launch = fastLaunches.launch(
            FastLaunchKey(config: effConfig, m: m, n: n, k: k, swiz: swiz, dtype: xFlat.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * effConfig.threads, gy = (tilesM + span - 1) / span
            if effConfig == refillConfig {
                return refillKernel.prepare(
                    template: [("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz)],
                    grid: (gx, gy, 1), threadGroup: (effConfig.threads, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            let kernel = (effConfig == ppTall128x64 || effConfig == ppTall64x64) ? ppTallKernel
                : (effConfig == wide96 ? wideKernel
                    : ((effConfig == paired64 || effConfig == paired32) ? pairedKernel : ppFastKernel))
            return kernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz),
                    ("WM", effConfig.wm), ("WN", effConfig.wn),
                    ("ALIGN_M", m % effConfig.bm == 0), ("ALIGN_N", n % effConfig.bn == 0),
                ],
                grid: (gx, gy, 1), threadGroup: (effConfig.threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    /// Select once per shape, using synthetic input and bitwise parity before timing.
    private final class FastResolver: @unchecked Sendable {
        struct ShapeKey: Hashable {
            let n: Int
            let k: Int
            let dtype: DType
            let aligned: Bool
        }
        struct Resolved: Sendable {
            let primary: FastConfig
            let fallback64: FastConfig
        }
        private let lock = NSLock()
        private var cache: [ShapeKey: Resolved?] = [:]

        private static func pick(_ resolved: Resolved?, m: Int) -> FastConfig? {
            guard let resolved else { return nil }
            if resolved.primary.bm == 128 && (m < 128 || m % 128 != 0) {
                return resolved.fallback64
            }
            return resolved.primary
        }

        func resolve(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            // The alternate kernel is only for complete BF16 tiles. A partial shape must
            // use its own verified fallback, even if an aligned call was warmed first.
            let aligned = m % 64 == 0 && w.dim(0) % 64 == 0 && dtype == .bfloat16
                && Inkling2PrefillGEMM.all64Enabled && !Inkling2PrefillGEMM.envFastConfig.forced
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype, aligned: aligned)
            if let hit = lock.withLock({ cache[key] }) { return Self.pick(hit, m: m) }
            let chosen = verifyAndWarm(m: m, weight: w, dtype: dtype, aligned: aligned)
            let stored = lock.withLock { () -> Resolved? in
                if let existing = cache[key] { return existing }
                cache[key] = chosen; return chosen
            }
            return Self.pick(stored, m: m)
        }

        private func verifyAndWarm(
            m: Int, weight w: MLXArray, dtype: DType, aligned: Bool
        ) -> Resolved? {
            let n = w.dim(0), k = w.dim(1), max512 = max(512, n)
            let benchM = (k < 3 * max512) ? 512 : m
            let candidate: FastConfig? = Inkling2PrefillGEMM.envFastConfig.forced
                ? Inkling2PrefillGEMM.envFastConfig.config
                : (Inkling2PrefillGEMM.denseTileEnabled && Inkling2PrefillGEMM.all64Enabled && n == 2304 && k == 3072
                    ? Inkling2PrefillGEMM.pp32x64
                    : (Inkling2PrefillGEMM.all64Enabled
                        ? Inkling2PrefillGEMM.pp64x64
                        : Inkling2PrefillGEMM.pp32x128))
            guard let original = candidate, k % original.bk == 0 else { return nil }
            let cfg = original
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
            defer { Memory.clearCache() }
            guard ok else { return nil }
            let baseResolved = Resolved(primary: original, fallback64: original)
            guard aligned, n >= 96, benchM % 64 == 0, GPU.deviceInfo().architecture.hasSuffix("17s"),
                original == Inkling2PrefillGEMM.pp64x64 || original == Inkling2PrefillGEMM.pp32x64
            else { return baseResolved }

            // Reuse the same K order and the same weights. Only full double-buffered
            // B-panel kernels (plus zero-spill wide96) compete with the original ping-pong kernel.
            var alternatives: [FastConfig] = []
            if Inkling2PrefillGEMM.tallGemmEnabled {
                if benchM >= 128 && benchM % 128 == 0 {
                    alternatives.append(Inkling2PrefillGEMM.ppTall128x64)
                }
                alternatives.append(Inkling2PrefillGEMM.ppTall64x64)
            }
            if Inkling2PrefillGEMM.refillEnabled && n == 1088 && k == 2304 && benchM >= 256 {
                alternatives.append(Inkling2PrefillGEMM.refillConfig)
            }
            alternatives.append(original.bm == 64 ? Inkling2PrefillGEMM.paired64 : Inkling2PrefillGEMM.paired32)
            alternatives.append(Inkling2PrefillGEMM.wide96)
            var winner = original
            var best = 0.975
            var winner64 = original
            var best64 = 0.975
            func trial(_ c: FastConfig) -> MLXArray {
                Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: c)
            }
            func elapsed(_ c: FastConfig) -> Double {
                let v0 = trial(c), v1 = trial(c), v2 = trial(c)
                let start = DispatchTime.now().uptimeNanoseconds
                eval(v0, v1, v2)
                return Double(DispatchTime.now().uptimeNanoseconds - start)
            }
            for alt in alternatives {
                let y = trial(alt)
                let same = (out.view(dtype: .uint16) .== y.view(dtype: .uint16)).all()
                let finite = all(isFinite(y))
                eval(y, same, finite)
                guard finite.item(Bool.self), same.item(Bool.self) else { continue }
                var ratios = [Double]()
                for i in 0 ..< 6 {
                    let forward = (i & 1) == 0
                    let a = elapsed(forward ? original : alt)
                    let b = elapsed(forward ? alt : original)
                    guard a > 0, b > 0 else { return baseResolved }
                    ratios.append(forward ? b / a : a / b)
                }
                ratios.sort()
                let mid = 0.5 * (ratios[2] + ratios[3])
                if mid < best && ratios[4] < 1.0 {
                    best = mid
                    winner = alt
                }
                if alt.bm <= 64 && mid < best64 && ratios[4] < 1.0 {
                    best64 = mid
                    winner64 = alt
                }
            }
            if Inkling2PrefillGEMM.logEnabled {
                fputs("[prefill-gemm] \(benchM)x\(n)x\(k) -> \(winner.name) (bm<=64: \(winner64.name), ratio=\(String(format: "%.3f", best)))\n", stderr)
            }
            return Resolved(primary: winner, fallback64: winner64)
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

    // MARK: - Boot-verified & boot-autotuned 3-arm grouped Q/K/V GEMM

    private enum Grouped3Variant: Int, Hashable, Sendable {
        case none = 0
        case pp64 = 1
        case tall = 2
        var name: String {
            switch self {
            case .none: return "3x_separate"
            case .pp64: return "pp_grouped3_64x64"
            case .tall: return "pp_tall_grouped3_128x64"
            }
        }
    }

    private struct Grouped3Key: Hashable {
        let variant: Grouped3Variant
        let m: Int; let nq: Int; let nk: Int; let nv: Int; let k: Int; let swiz: Int; let dtype: DType
    }
    private final class Grouped3LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Grouped3Key: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: Grouped3Key, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count >= 256 { cache.removeAll() }
                let built = make(); cache[key] = built; return built
            }
        }
    }
    private static let grouped3Launches = Grouped3LaunchCache()

    private static func runGrouped3(
        _ xQ: MLXArray, _ xK: MLXArray, _ xV: MLXArray,
        wQ: MLXArray, wK: MLXArray, wV: MLXArray,
        variant: Grouped3Variant
    ) -> [MLXArray] {
        let m = xQ.dim(0), k = xQ.dim(1), nq = wQ.dim(0), nk = wK.dim(0), nv = wV.dim(0)
        let bm = variant == .tall ? 128 : 64
        let tilesM = m / bm, tilesTot = (nq + nk + nv) / 64
        let swiz: Int
        if variant == .tall {
            swiz = (tilesM >= 4 && tilesTot >= 4) ? 2 : 0
        } else {
            swiz = (tilesM >= 8 && tilesTot >= 2) ? 3 : ((tilesM >= 4 && tilesTot >= 4) ? 2 : 0)
        }
        let launch = grouped3Launches.launch(
            Grouped3Key(variant: variant, m: m, nq: nq, nk: nk, nv: nv, k: k, swiz: swiz, dtype: xQ.dtype)
        ) {
            let span = 1 << swiz
            let kernel = variant == .tall ? ppTallGrouped3Kernel : ppGrouped3Kernel
            return kernel.prepare(
                template: [("T", xQ.dtype), ("NQ", nq), ("NK", nk), ("NV", nv), ("K", k), ("SWIZ", swiz)],
                grid: ((tilesTot * span) * 128, (tilesM + span - 1) / span, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, nq], [m, nk], [m, nv]],
                outputDTypes: [xQ.dtype, xQ.dtype, xQ.dtype])
        }
        return launch([xQ, xK, xV, wQ, wK, wV])
    }

    private final class Grouped3Resolver: @unchecked Sendable {
        struct ShapeKey: Hashable {
            let nq: Int; let nk: Int; let nv: Int; let k: Int; let dtype: DType
        }
        struct Resolved: Sendable {
            let primary: Grouped3Variant
            let fallback64: Grouped3Variant
        }
        private let lock = NSLock()
        private var cache: [ShapeKey: Resolved] = [:]

        private static func pick(_ resolved: Resolved, m: Int) -> Grouped3Variant {
            if resolved.primary == .tall && (m < 128 || m % 128 != 0) {
                return resolved.fallback64
            }
            return resolved.primary
        }

        func resolve(m: Int, wQ: MLXArray, wK: MLXArray, wV: MLXArray, dtype: DType) -> Grouped3Variant {
            let key = ShapeKey(nq: wQ.dim(0), nk: wK.dim(0), nv: wV.dim(0), k: wQ.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return Self.pick(hit, m: m) }
            let resolved = verifyAndTune(wQ: wQ, wK: wK, wV: wV, dtype: dtype)
            let stored = lock.withLock { () -> Resolved in
                if let existing = cache[key] { return existing }
                cache[key] = resolved; return resolved
            }
            return Self.pick(stored, m: m)
        }

        private func verifyAndTune(
            wQ: MLXArray, wK: MLXArray, wV: MLXArray, dtype: DType
        ) -> Resolved {
            let none = Resolved(primary: .none, fallback64: .none)
            let mode = Inkling2PrefillGEMM.grouped3Mode
            guard mode != .disabled else { return none }
            let benchM = 512, nq = wQ.dim(0), nk = wK.dim(0), nv = wV.dim(0), k = wQ.dim(1)
            guard let cfgQ = Inkling2PrefillGEMM.fastResolver.resolve(m: benchM, weight: wQ, dtype: dtype),
                let cfgK = Inkling2PrefillGEMM.fastResolver.resolve(m: benchM, weight: wK, dtype: dtype),
                let cfgV = Inkling2PrefillGEMM.fastResolver.resolve(m: benchM, weight: wV, dtype: dtype)
            else { return none }
            let base = MLXArray(0 ..< (benchM * k)).asType(.float32)
            let xQ = sin(base * Float(0.0017) - Float(0.4)).asType(dtype).reshaped(benchM, k)
            let xK = cos(base * Float(0.0013) + Float(0.2)).asType(dtype).reshaped(benchM, k)
            let xV = sin(base * Float(0.0011) + Float(0.5)).asType(dtype).reshaped(benchM, k)
            eval(xQ, xK, xV, wQ, wK, wV)
            let refQ = Inkling2PrefillGEMM.runFast(xQ, weight: wQ, config: cfgQ)
            let refK = Inkling2PrefillGEMM.runFast(xK, weight: wK, config: cfgK)
            let refV = Inkling2PrefillGEMM.runFast(xV, weight: wV, config: cfgV)
            eval(refQ, refK, refV)
            defer { Memory.clearCache() }

            let candidates: [Grouped3Variant]
            switch mode {
            case .disabled: return none
            case .forceTall: candidates = [.tall]
            case .forcePP64: candidates = [.pp64]
            case .auto, .forced:
                candidates = Inkling2PrefillGEMM.tallGemmEnabled ? [.tall, .pp64] : [.pp64]
            }

            var verified: [Grouped3Variant] = []
            for cand in candidates {
                let out = Inkling2PrefillGEMM.runGrouped3(
                    xQ, xK, xV, wQ: wQ, wK: wK, wV: wV, variant: cand)
                let eqQ = (out[0].view(dtype: .uint16) .== refQ.view(dtype: .uint16)).all()
                let eqK = (out[1].view(dtype: .uint16) .== refK.view(dtype: .uint16)).all()
                let eqV = (out[2].view(dtype: .uint16) .== refV.view(dtype: .uint16)).all()
                let finQ = all(isFinite(out[0]))
                let finK = all(isFinite(out[1]))
                let finV = all(isFinite(out[2]))
                eval(out[0], out[1], out[2], eqQ, eqK, eqV, finQ, finK, finV)
                if finQ.item(Bool.self), finK.item(Bool.self), finV.item(Bool.self),
                    eqQ.item(Bool.self), eqK.item(Bool.self), eqV.item(Bool.self)
                {
                    verified.append(cand)
                }
            }
            guard !verified.isEmpty else { return none }
            if mode == .forceTall {
                return Resolved(primary: .tall, fallback64: .none)
            }
            if mode == .forcePP64 {
                return Resolved(primary: .pp64, fallback64: .pp64)
            }

            func elapsed(_ v: Grouped3Variant) -> Double {
                var outs: [MLXArray] = []
                outs.reserveCapacity(9)
                for _ in 0 ..< 3 {
                    if v == .none {
                        outs.append(Inkling2PrefillGEMM.runFast(xQ, weight: wQ, config: cfgQ))
                        outs.append(Inkling2PrefillGEMM.runFast(xK, weight: wK, config: cfgK))
                        outs.append(Inkling2PrefillGEMM.runFast(xV, weight: wV, config: cfgV))
                    } else {
                        outs.append(contentsOf: Inkling2PrefillGEMM.runGrouped3(
                            xQ, xK, xV, wQ: wQ, wK: wK, wV: wV, variant: v))
                    }
                }
                let start = DispatchTime.now().uptimeNanoseconds
                eval(outs)
                return Double(DispatchTime.now().uptimeNanoseconds - start)
            }

            let requireGain = (mode == .auto)
            var winner: Grouped3Variant = .none
            var best = requireGain ? 0.985 : Double.infinity
            var winner64: Grouped3Variant = .none
            var best64 = requireGain ? 0.985 : Double.infinity
            for cand in verified {
                var ratios = [Double]()
                for i in 0 ..< 6 {
                    let forward = (i & 1) == 0
                    let a = elapsed(forward ? .none : cand)
                    let b = elapsed(forward ? cand : .none)
                    guard a > 0, b > 0 else { return none }
                    ratios.append(forward ? b / a : a / b)
                }
                ratios.sort()
                let mid = 0.5 * (ratios[2] + ratios[3])
                let passes = !requireGain || ratios[4] < 1.0
                if mid < best && passes {
                    best = mid
                    winner = cand
                }
                if cand == .pp64 && mid < best64 && passes {
                    best64 = mid
                    winner64 = cand
                }
            }
            if Inkling2PrefillGEMM.logEnabled {
                fputs("[prefill-gemm] grouped3 \(benchM)x(\(nq)+\(nk)+\(nv))x\(k) -> \(winner.name) (bm<=64: \(winner64.name), ratio=\(String(format: "%.3f", best)))\n", stderr)
            }
            return Resolved(primary: winner, fallback64: winner64)
        }
    }

    private static let grouped3Resolver = Grouped3Resolver()

    static func warmGrouped3(wQ: MLXArray, wK: MLXArray, wV: MLXArray) {
        guard grouped3Mode != .disabled, fastActive, all64Enabled, !envFastConfig.forced,
            wQ.ndim == 2, wK.ndim == 2, wV.ndim == 2,
            wQ.dtype == .bfloat16, wK.dtype == .bfloat16, wV.dtype == .bfloat16
        else { return }
        let nq = wQ.dim(0), nk = wK.dim(0), nv = wV.dim(0), k = wQ.dim(1)
        guard k == 2304, wK.dim(1) == k, wV.dim(1) == k,
            nq >= 64, nk >= 64, nv >= 64, nq % 64 == 0, nk % 64 == 0, nv % 64 == 0,
            matchesRegularNAX(rows: 512, n: nq, k: k),
            matchesRegularNAX(rows: 512, n: nk, k: k),
            matchesRegularNAX(rows: 512, n: nv, k: k)
        else { return }
        _ = grouped3Resolver.resolve(m: 512, wQ: wQ, wK: wK, wV: wV, dtype: .bfloat16)
    }

    static func fastMatmul3(
        _ xQ: MLXArray, _ xK: MLXArray, _ xV: MLXArray,
        wQ: MLXArray, pwQ: MLXArray?, wK: MLXArray, wV: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard grouped3Mode != .disabled, fastActive, !Inkling2RowExact.active, !Inkling2RowExact.invariantPrefill,
            all64Enabled, !envFastConfig.forced,
            xQ.ndim >= 2, xQ.shape == xK.shape, xQ.shape == xV.shape,
            xQ.dtype == .bfloat16, xK.dtype == .bfloat16, xV.dtype == .bfloat16
        else { return nil }
        let shape = xQ.shape, k = shape.last!, m = xQ.size / max(k, 1)
        let qw = pwQ ?? wQ
        let nq = qw.dim(0), nk = wK.dim(0), nv = wV.dim(0)
        guard k == 2304, m >= 128, m % 64 == 0, m <= Int(Int32.max) / max(k, nq),
            nq >= 64, nk >= 64, nv >= 64, nq % 64 == 0, nk % 64 == 0, nv % 64 == 0,
            qw.dim(1) == k, wK.dim(1) == k, wV.dim(1) == k,
            qw.dtype == .bfloat16, wK.dtype == .bfloat16, wV.dtype == .bfloat16,
            matchesRegularNAX(rows: m, n: nq, k: k),
            matchesRegularNAX(rows: m, n: nk, k: k),
            matchesRegularNAX(rows: m, n: nv, k: k)
        else { return nil }
        let variant = grouped3Resolver.resolve(m: m, wQ: qw, wK: wK, wV: wV, dtype: .bfloat16)
        guard variant != .none else { return nil }
        let out = runGrouped3(
            xQ.reshaped(m, k), xK.reshaped(m, k), xV.reshaped(m, k),
            wQ: qw, wK: wK, wV: wV, variant: variant)
        let baseShape = Array(shape.dropLast())
        return (out[0].reshaped(baseShape + [nq]), out[1].reshaped(baseShape + [nk]), out[2].reshaped(baseShape + [nv]))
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

    /// Every active SIMD group owns two complete 16-row fragments.
    /// For a short final column panel, slide the reads left but skip all duplicate stores.
    private static let wideKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_three_panels_k16",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, start = tx * (WN * 96) + (int(sg) % WN) * 96;
if (r0 >= M || start >= N) return;
const int c0 = ALIGN_N ? start : min(start, N - 96);
const short2 fc = dg::coord(lane);
const device T* ap = x + (r0 + int(fc.y)) * K + int(fc.x);
const device T* bp = w + (c0 + int(fc.y)) * K + int(fc.x);
vec<float, 8> c00a = 0.0f, c00b = 0.0f;
vec<float, 8> c01a = 0.0f, c01b = 0.0f;
vec<float, 8> c02a = 0.0f, c02b = 0.0f;
vec<float, 8> c10a = 0.0f, c10b = 0.0f;
vec<float, 8> c11a = 0.0f, c11b = 0.0f;
vec<float, 8> c12a = 0.0f, c12b = 0.0f;
vec<T, 8> a0;
vec<T, 8> a1;
vec<T, 8> b0a, b0b;
vec<T, 8> b1a, b1b;
vec<T, 8> b2a, b2b;
_Pragma("clang loop unroll(disable)")
for (int k = 0; k < K; k += 16) {
    dg::load_pair(b0a, b0b, bp + 0, 0 * K, 8 * K, 16 * K, 24 * K);
    dg::load_frag(a0, ap + 0, 0 * K, 8 * K);
    dg::mma<T>(c00a, c00b, a0, b0a, b0b);
    dg::load_frag(a1, ap + 0, 16 * K, 24 * K);
    dg::mma<T>(c10a, c10b, a1, b0a, b0b);
    dg::load_pair(b1a, b1b, bp + 0, 32 * K, 40 * K, 48 * K, 56 * K);
    dg::mma<T>(c01a, c01b, a0, b1a, b1b);
    dg::mma<T>(c11a, c11b, a1, b1a, b1b);
    dg::load_pair(b2a, b2b, bp + 0, 64 * K, 72 * K, 80 * K, 88 * K);
    dg::mma<T>(c02a, c02b, a0, b2a, b2b);
    dg::mma<T>(c12a, c12b, a1, b2a, b2b);
    ap += 16; bp += 16;
}
if (ALIGN_N || c0 + 0 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 0, c0 + 0, fc, c00a, c00b);
if (ALIGN_N || c0 + 32 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 0, c0 + 32, fc, c01a, c01b);
dg::store_frag16x32<T, N, true, true>(y, M, r0 + 0, c0 + 64, fc, c02a, c02b);
if (ALIGN_N || c0 + 0 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0 + 0, fc, c10a, c10b);
if (ALIGN_N || c0 + 32 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0 + 32, fc, c11a, c11b);
dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0 + 64, fc, c12a, c12b);
"""#,
        header: header, ensureRowContiguous: true)

    /// Double-buffered weight-reusing SM=64, SN=32 (4x1 per SG) kernel:
    /// 4 vertical 16x32 accumulators share 1 cross-K double-buffered B panel (`b0`/`b1`)
    /// with `a0`/`a1` ping-pong across rows 0..3 (96 GPR, 0 B stack spill on g17s, exact ascending K).
    private static let ppTallKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_tall_k16",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 64) + (int(sg) / WN) * 64, c0 = tx * (WN * 32) + (int(sg) % WN) * 32;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
constexpr uint K4 = uint(K / 4);
const device vec<T, 4>* xv = (const device vec<T, 4>*)x;
const device vec<T, 4>* wv = (const device vec<T, 4>*)w;
uint ai = uint(ALIGN_M ? (r0 + int(fc.y)) : r0) * K4 + uint(fc.x >> 2);
const uint ao0 = ALIGN_M ? 0u * K4 : uint(min(r0 + int(fc.y) + 0, M - 1) - r0) * K4;
const uint ao1 = ALIGN_M ? 8u * K4 : uint(min(r0 + int(fc.y) + 8, M - 1) - r0) * K4;
const uint ao2 = ALIGN_M ? 16u * K4 : uint(min(r0 + int(fc.y) + 16, M - 1) - r0) * K4;
const uint ao3 = ALIGN_M ? 24u * K4 : uint(min(r0 + int(fc.y) + 24, M - 1) - r0) * K4;
const uint ao4 = ALIGN_M ? 32u * K4 : uint(min(r0 + int(fc.y) + 32, M - 1) - r0) * K4;
const uint ao5 = ALIGN_M ? 40u * K4 : uint(min(r0 + int(fc.y) + 40, M - 1) - r0) * K4;
const uint ao6 = ALIGN_M ? 48u * K4 : uint(min(r0 + int(fc.y) + 48, M - 1) - r0) * K4;
const uint ao7 = ALIGN_M ? 56u * K4 : uint(min(r0 + int(fc.y) + 56, M - 1) - r0) * K4;
uint bi = uint(ALIGN_N ? (c0 + int(fc.y)) : c0) * K4 + uint(fc.x >> 2);
const uint bo0 = ALIGN_N ? 0u * K4 : uint(min(c0 + int(fc.y) + 0, N - 1) - c0) * K4;
const uint bo1 = ALIGN_N ? 8u * K4 : uint(min(c0 + int(fc.y) + 8, N - 1) - c0) * K4;
const uint bo2 = ALIGN_N ? 16u * K4 : uint(min(c0 + int(fc.y) + 16, N - 1) - c0) * K4;
const uint bo3 = ALIGN_N ? 24u * K4 : uint(min(c0 + int(fc.y) + 24, N - 1) - c0) * K4;
const uint yi4 = (ALIGN_M && ALIGN_N && (N % 4 == 0)) ? (uint(r0 + int(fc.y)) * uint(N / 4) + uint((c0 + int(fc.x)) >> 2)) : 0u;
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
vec<float, 8> c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;
vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
dg::load_pair_v4(b0_0, b0_1, wv, bi + bo0, bi + bo1, bi + bo2, bi + bo3);
dg::load_frag_v4(a0, xv, ai + ao0, ai + ao1);
_Pragma("clang loop unroll(disable)")
for (int rem = K / 16 - 1; rem > 0; --rem) {
    bi += 4u;
    dg::load_pair_v4(b1_0, b1_1, wv, bi + bo0, bi + bo1, bi + bo2, bi + bo3);
    dg::load_frag_v4(a1, xv, ai + ao2, ai + ao3);
    dg::mma<T>(c00, c01, a0, b0_0, b0_1);
    dg::load_frag_v4(a0, xv, ai + ao4, ai + ao5);
    dg::mma<T>(c10, c11, a1, b0_0, b0_1);
    dg::load_frag_v4(a1, xv, ai + ao6, ai + ao7);
    ai += 4u;
    dg::mma<T>(c20, c21, a0, b0_0, b0_1);
    dg::load_frag_v4(a0, xv, ai + ao0, ai + ao1);
    dg::mma<T>(c30, c31, a1, b0_0, b0_1);
    b0_0 = b1_0; b0_1 = b1_1;
}
dg::load_frag_v4(a1, xv, ai + ao2, ai + ao3);
dg::mma<T>(c00, c01, a0, b0_0, b0_1);
dg::load_frag_v4(a0, xv, ai + ao4, ai + ao5);
dg::mma<T>(c10, c11, a1, b0_0, b0_1);
dg::load_frag_v4(a1, xv, ai + ao6, ai + ao7);
dg::mma<T>(c20, c21, a0, b0_0, b0_1);
dg::mma<T>(c30, c31, a1, b0_0, b0_1);
if (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
    constexpr uint N4 = uint(N / 4);
    device vec<T, 4>* yv = (device vec<T, 4>*)y;
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 0u * N4, c00, c01);
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 16u * N4, c10, c11);
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 32u * N4, c20, c21);
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 48u * N4, c30, c31);
} else {
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 0, c0, fc, c00, c01);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 32, c0, fc, c20, c21);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 48, c0, fc, c30, c31);
}
"""#,
        header: header, ensureRowContiguous: true)

    /// Each SIMD group loads one activation tile and reuses it across two adjacent column tiles,
    /// with full cross-K `b0`/`b1` and `a0`/`a1` double-buffering (96 GPR, 0 B stack spill on g17s).
    private static let pairedKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_paired_k16",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * (WN * 64) + (int(sg) % WN) * 64;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
constexpr uint K4 = uint(K / 4);
const device vec<T, 4>* xv = (const device vec<T, 4>*)x;
const device vec<T, 4>* wv = (const device vec<T, 4>*)w;
uint ai = uint(r0 + int(fc.y)) * K4 + uint(fc.x >> 2);
uint bi = uint(c0 + int(fc.y)) * K4 + uint(fc.x >> 2);
const uint yi4 = (ALIGN_M && ALIGN_N && (N % 4 == 0)) ? (uint(r0 + int(fc.y)) * uint(N / 4) + uint((c0 + int(fc.x)) >> 2)) : 0u;
vec<float, 8> c00a = 0.0f, c00b = 0.0f;
vec<float, 8> c01a = 0.0f, c01b = 0.0f;
vec<float, 8> c10a = 0.0f, c10b = 0.0f;
vec<float, 8> c11a = 0.0f, c11b = 0.0f;
vec<T, 8> a0, a1;
vec<T, 8> b0a, b0b;
vec<T, 8> b1a, b1b;
dg::load_pair_v4(b0a, b0b, wv, bi + 0u * K4, bi + 8u * K4, bi + 16u * K4, bi + 24u * K4);
dg::load_frag_v4(a0, xv, ai + 0u * K4, ai + 8u * K4);
dg::load_frag_v4(a1, xv, ai + 16u * K4, ai + 24u * K4);
_Pragma("clang loop unroll(disable)")
for (int rem = K / 16 - 1; rem > 0; --rem) {
    dg::load_pair_v4(b1a, b1b, wv, bi + 32u * K4, bi + 40u * K4, bi + 48u * K4, bi + 56u * K4);
    dg::mma<T>(c00a, c00b, a0, b0a, b0b);
    dg::mma<T>(c10a, c10b, a1, b0a, b0b);
    ai += 4u; bi += 4u;
    dg::load_pair_v4(b0a, b0b, wv, bi + 0u * K4, bi + 8u * K4, bi + 16u * K4, bi + 24u * K4);
    dg::mma<T>(c01a, c01b, a0, b1a, b1b);
    dg::load_frag_v4(a0, xv, ai + 0u * K4, ai + 8u * K4);
    dg::mma<T>(c11a, c11b, a1, b1a, b1b);
    dg::load_frag_v4(a1, xv, ai + 16u * K4, ai + 24u * K4);
}
dg::load_pair_v4(b1a, b1b, wv, bi + 32u * K4, bi + 40u * K4, bi + 48u * K4, bi + 56u * K4);
dg::mma<T>(c00a, c00b, a0, b0a, b0b);
dg::mma<T>(c10a, c10b, a1, b0a, b0b);
dg::mma<T>(c01a, c01b, a0, b1a, b1b);
dg::mma<T>(c11a, c11b, a1, b1a, b1b);
if (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
    constexpr uint N4 = uint(N / 4);
    device vec<T, 4>* yv = (device vec<T, 4>*)y;
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 0u, c00a, c00b);
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 8u, c01a, c01b);
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 16u * N4, c10a, c10b);
    dg::store_frag16x32_v4<T, N>(yv, yi4 + 16u * N4 + 8u, c11a, c11b);
} else {
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 0, c0 + 0, fc, c00a, c00b);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 0, c0 + 32, fc, c01a, c01b);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0 + 0, fc, c10a, c10b);
    dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0 + 32, fc, c11a, c11b);
}
"""#,
        header: header, ensureRowContiguous: true)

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

    /// Double-buffered K16-refill 32-bit-indexed 64x64 GEMM candidate (`N=1088, K=2304`, 0-ULP).
    private static let refillKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_refill",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1));
const int tx = int(threadgroup_position_in_grid.x) >> SWIZ;
const int r0 = ty * 64 + int(sg / 2) * 32, c0 = tx * 64 + int(sg % 2) * 32;
if (r0 >= M || c0 >= N) return;
const short2 fc = dg::coord(lane);
const uint x0 = uint(r0 + int(fc.y)) * K + uint(fc.x);
const uint w0 = uint(c0 + int(fc.y)) * K + uint(fc.x);
vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
vec<T, 8> a0, a1, b0, b1;
dg::load_pair(b0, b1, w + w0, 0, 8 * K, 16 * K, 24 * K);
dg::load_pair(a0, a1, x + x0, 0, 8 * K, 16 * K, 24 * K);
_Pragma("clang loop unroll(disable)")
for (ushort k0 = 16; k0 < K; k0 += 16) {
    vec<T, 8> next0, next1;
    dg::load_pair(next0, next1, w + (w0 + k0), 0, 8 * K, 16 * K, 24 * K);
    dg::mma<T>(c00, c01, a0, b0, b1);
    dg::load_frag(a0, x + (x0 + k0), 0, 8 * K);
    dg::mma<T>(c10, c11, a1, b0, b1);
    dg::load_frag(a1, x + (x0 + k0), 16 * K, 24 * K);
    b0 = next0;
    b1 = next1;
}
dg::mma<T>(c00, c01, a0, b0, b1);
dg::mma<T>(c10, c11, a1, b0, b1);
dg::store_frag16x32<T, N, true, true>(y, M, r0, c0, fc, c00, c01);
dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-dispatch 3-arm grouped tall-tile `128x64` (`SM=64, SN=32`, 4x1/SG) GEMM for sliding
    /// controller Q/K/V (`6592 + 1024 + 1024`), full cross-K `b0`/`b1` double-buffering, 96 GPR, 0 B stack, 0-ULP.
    private static let ppTallGrouped3Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_tall_grouped3_k16",
        inputNames: ["xq", "xk", "xv", "wq", "wk", "wv"], outputNames: ["yq", "yk", "yv"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(xq_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
constexpr int TQ = NQ / 64, TK = NK / 64, TV = NV / 64, TTOT = TQ + TK + TV;
if (ty * 128 >= M || tx >= TTOT) return;
const short2 fc = dg::coord(lane);
const int r0 = ty * 128 + int(sg / 2) * 64, sgC = int(sg % 2) * 32;
if (tx < TQ) {
    dg::run_tall_arm<T, NQ, K>(xq, wq, yq, r0, tx * 64 + sgC, fc);
    return;
}
if (tx < TQ + TK) {
    dg::run_tall_arm<T, NK, K>(xk, wk, yk, r0, (tx - TQ) * 64 + sgC, fc);
    return;
}
dg::run_tall_arm<T, NV, K>(xv, wv, yv, r0, (tx - TQ - TK) * 64 + sgC, fc);
"""#,
        header: header, ensureRowContiguous: true)

    /// Single-dispatch grouped pp64x64 GEMM for sliding controller Q/K/V (`6592 + 1024 + 1024`), 0-ULP.
    private static let ppGrouped3Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3",
        inputNames: ["xq", "xk", "xv", "wq", "wk", "wv"], outputNames: ["yq", "yk", "yv"],
        source: #"""
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int M = int(xq_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
constexpr int TQ = NQ / 64, TK = NK / 64, TV = NV / 64, TTOT = TQ + TK + TV;
if (ty * 64 >= M || tx >= TTOT) return;
const int arm = (tx < TQ) ? 0 : ((tx < TQ + TK) ? 1 : 2);
const int local_tx = (arm == 0) ? tx : ((arm == 1) ? (tx - TQ) : (tx - TQ - TK));
const int N_use = (arm == 0) ? NQ : ((arm == 1) ? NK : NV);
const device T* x = (arm == 0) ? xq : ((arm == 1) ? xk : xv);
const device T* w = (arm == 0) ? wq : ((arm == 1) ? wk : wv);
device T* y = (arm == 0) ? yq : ((arm == 1) ? yk : yv);
const int r0 = ty * 64 + int(sg / 2) * 32, c0 = local_tx * 64 + int(sg % 2) * 32;
if (r0 >= M || c0 >= N_use) return;
const short2 fc = dg::coord(lane);
const device T* ap = x + size_t(r0 + int(fc.y)) * K + int(fc.x);
const device T* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x);
const int ao0 = 0, ao1 = 8 * K, ao2 = 16 * K, ao3 = 24 * K;
const int bo0 = 0, bo1 = 8 * K, bo2 = 16 * K, bo3 = 24 * K;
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
if (arm == 0) {
    dg::store_frag16x32<T, NQ, true, true>(y, M, r0, c0, fc, c00, c01);
    dg::store_frag16x32<T, NQ, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
} else if (arm == 1) {
    dg::store_frag16x32<T, NK, true, true>(y, M, r0, c0, fc, c00, c01);
    dg::store_frag16x32<T, NK, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
} else {
    dg::store_frag16x32<T, NV, true, true>(y, M, r0, c0, fc, c00, c01);
    dg::store_frag16x32<T, NV, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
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
template <typename T>
inline void load_frag_v4(thread vec<T, 8>& out, const device vec<T, 4>* base, uint o0, uint o1) {
    const vec<T, 4> v0 = base[o0];
    const vec<T, 4> v1 = base[o1];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; j++) { out[j] = v0[j]; out[4 + j] = v1[j]; }
}
template <typename T>
inline void load_pair_v4(
    thread vec<T, 8>& out0, thread vec<T, 8>& out1,
    const device vec<T, 4>* base, uint o0, uint o1, uint o2, uint o3) {
    load_frag_v4(out0, base, o0, o1);
    load_frag_v4(out1, base, o2, o3);
}
template <typename T, int N>
inline void store_frag16x32_v4(
    device vec<T, 4>* yv, uint yi4,
    thread const vec<float, 8>& c0f, thread const vec<float, 8>& c1f) {
    constexpr uint N4 = uint(N / 4);
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
        const uint row = yi4 + uint(i * 8) * N4;
        vec<T, 4> o0, o1;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) {
            o0[j] = static_cast<T>(c0f[i * 4 + j]);
            o1[j] = static_cast<T>(c1f[i * 4 + j]);
        }
        yv[row] = o0;
        yv[row + 4u] = o1;
    }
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
template <typename T, int N, int K>
inline __attribute__((always_inline)) void run_tall_arm(
    const device T* x, const device T* w, device T* y,
    int r0, int c0, short2 fc) {
    constexpr uint K4 = uint(K / 4), N4 = uint(N / 4);
    const device vec<T, 4>* xv = (const device vec<T, 4>*)x;
    const device vec<T, 4>* wv = (const device vec<T, 4>*)w;
    uint ai = uint(r0 + int(fc.y)) * K4 + uint(fc.x >> 2);
    uint bi = uint(c0 + int(fc.y)) * K4 + uint(fc.x >> 2);
    const uint yi4 = uint(r0 + int(fc.y)) * N4 + uint((c0 + int(fc.x)) >> 2);
    vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    vec<float, 8> c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;
    vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
    load_pair_v4(b0_0, b0_1, wv, bi + 0u * K4, bi + 8u * K4, bi + 16u * K4, bi + 24u * K4);
    load_frag_v4(a0, xv, ai + 0u * K4, ai + 8u * K4);
    _Pragma("clang loop unroll(disable)")
    for (int rem = K / 16 - 1; rem > 0; --rem) {
        bi += 4u;
        load_pair_v4(b1_0, b1_1, wv, bi + 0u * K4, bi + 8u * K4, bi + 16u * K4, bi + 24u * K4);
        load_frag_v4(a1, xv, ai + 16u * K4, ai + 24u * K4);
        mma<T>(c00, c01, a0, b0_0, b0_1);
        load_frag_v4(a0, xv, ai + 32u * K4, ai + 40u * K4);
        mma<T>(c10, c11, a1, b0_0, b0_1);
        load_frag_v4(a1, xv, ai + 48u * K4, ai + 56u * K4);
        ai += 4u;
        mma<T>(c20, c21, a0, b0_0, b0_1);
        load_frag_v4(a0, xv, ai + 0u * K4, ai + 8u * K4);
        mma<T>(c30, c31, a1, b0_0, b0_1);
        b0_0 = b1_0; b0_1 = b1_1;
    }
    load_frag_v4(a1, xv, ai + 16u * K4, ai + 24u * K4);
    mma<T>(c00, c01, a0, b0_0, b0_1);
    load_frag_v4(a0, xv, ai + 32u * K4, ai + 40u * K4);
    mma<T>(c10, c11, a1, b0_0, b0_1);
    load_frag_v4(a1, xv, ai + 48u * K4, ai + 56u * K4);
    mma<T>(c20, c21, a0, b0_0, b0_1);
    mma<T>(c30, c31, a1, b0_0, b0_1);
    device vec<T, 4>* yv = (device vec<T, 4>*)y;
    store_frag16x32_v4<T, N>(yv, yi4 + 0u * N4, c00, c01);
    store_frag16x32_v4<T, N>(yv, yi4 + 16u * N4, c10, c11);
    store_frag16x32_v4<T, N>(yv, yi4 + 32u * N4, c20, c21);
    store_frag16x32_v4<T, N>(yv, yi4 + 48u * N4, c30, c31);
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
