// Inkling 2 prefill products on the M5 neural accelerators: zero-spill 2D-swizzled NAX GEMMs.
import Foundation
import MLX

/// Prefill `x @ w.T` (BF16/F16, FP32 acc) on M5 NAX: chunk-invariant `matmul` and
/// autotuned 0-bit-diff `fastMatmul` (0 B spill, 24–32w, 2D L2 swizzle).
enum Inkling2PrefillGEMM {
    private static func envFlag(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }

    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM")
    static let fastEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_FAST_GEMM")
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
        return k == w.dim(1) && k > 0 && k % 32 == 0 && rows > 0 && n > 0
            && rows <= Int(Int32.max) / max(tileRows, max(k, n)) && n <= Int(Int32.max) / max(k, 1)
    }

    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard covers(x, transposedWeight: w) else { return nil }
        let shape = x.shape, k = shape.last!, rows = x.size / k, n = w.dim(0)
        return runFast(x.reshaped(rows, k), weight: w, config: invariantConfig)
            .reshaped(Array(shape.dropLast()) + [n])
    }

    struct FastConfig: Hashable, Sendable {
        let name: String; let tgStaged: Bool; let bm: Int; let bn: Int; let bk: Int; let wm: Int; let wn: Int; let pad: Int
        var sm: Int { bm / wm }; var sn: Int { bn / wn }
        var tm: Int { sm / 16 }; var tp: Int { sn / 32 }; var threads: Int { 32 * wm * wn }
    }

    private static let invariantConfig = FastConfig(
        name: "dir_64x128_2x4", tgStaged: false, bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, pad: 8)

    /// Zero-spill `applegpu_g17s` NAX configs (24–32w, SWIZ=2), including PAD=0 XOR-swizzled
    /// `128x128` (16 KiB = 2 TGs/core, half DRAM traffic) and `BK=64` (half barriers).
    static let fastCandidates: [FastConfig] = [
        FastConfig(name: "dir_64x128_4x4", tgStaged: false, bm: 64, bn: 128, bk: 32, wm: 4, wn: 4, pad: 8),
        FastConfig(name: "dir_64x64_4x2", tgStaged: false, bm: 64, bn: 64, bk: 32, wm: 4, wn: 2, pad: 8),
        FastConfig(name: "dir_64x128_2x4", tgStaged: false, bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, pad: 8),
        FastConfig(name: "dir_128x64_4x2", tgStaged: false, bm: 128, bn: 64, bk: 32, wm: 4, wn: 2, pad: 8),
        FastConfig(name: "dir_128x128_4x4", tgStaged: false, bm: 128, bn: 128, bk: 32, wm: 4, wn: 4, pad: 8),
        FastConfig(name: "tg_64x128_4x4", tgStaged: true, bm: 64, bn: 128, bk: 32, wm: 4, wn: 4, pad: 8),
        FastConfig(name: "tg_64x64_4x2", tgStaged: true, bm: 64, bn: 64, bk: 32, wm: 4, wn: 2, pad: 8),
        FastConfig(name: "tg_128x128_4x4", tgStaged: true, bm: 128, bn: 128, bk: 32, wm: 4, wn: 4, pad: 0),
        FastConfig(name: "tg_64x128_4x4_k64", tgStaged: true, bm: 64, bn: 128, bk: 64, wm: 4, wn: 4, pad: 0),
    ]

    private static let envFastConfig: (forced: Bool, config: FastConfig?) = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_CFG"]?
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
        let swiz = (tilesM >= 4 && tilesN >= 4) ? 2 : 0
        let launch = fastLaunches.launch(
            FastLaunchKey(config: config, m: m, n: n, k: k, swiz: swiz, dtype: xFlat.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * config.threads, gy = (tilesM + span - 1) / span
            if config.tgStaged {
                return tgFastKernel.prepare(
                    template: [
                        ("T", xFlat.dtype), ("N", n), ("K", k),
                        ("BM", config.bm), ("BN", config.bn), ("BK", config.bk),
                        ("WM", config.wm), ("WN", config.wn), ("PAD", config.pad), ("SWIZ", swiz),
                    ],
                    grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            return directFastKernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k),
                    ("TM", config.tm), ("TP", config.tp), ("WM", config.wm), ("WN", config.wn),
                    ("BK", config.bk), ("SWIZ", swiz),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    private final class FastAutotuner: @unchecked Sendable {
        struct ShapeKey: Hashable { let n: Int; let k: Int; let dtype: DType }
        private let lock = NSLock()
        private var cache: [ShapeKey: FastConfig?] = [:]

        func resolve(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            if Inkling2PrefillGEMM.envFastConfig.forced {
                guard let f = Inkling2PrefillGEMM.envFastConfig.config, w.dim(1) % f.bk == 0 else { return nil }
                return f
            }
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let chosen = benchmark(m: m, weight: w, dtype: dtype)
            return lock.withLock {
                if let existing = cache[key] { return existing }
                cache[key] = chosen; return chosen
            }
        }

        private func benchmark(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            let n = w.dim(0), k = w.dim(1), max512 = max(512, n)
            let benchM = (k < 3 * max512 && !(max512 <= 1024 && k > 2 * max512)) ? 512 : m
            let candidates = Inkling2PrefillGEMM.fastCandidates.filter { k % $0.bk == 0 }
            guard !candidates.isEmpty else { return nil }
            let xSynth = sin((MLXArray(0 ..< (benchM * k)).asType(.float32) * Float(0.0017)) - Float(0.4))
                .asType(dtype).reshaped(benchM, k)
            eval(xSynth, w)
            let ref = MLX.matmul(xSynth, w.T); eval(ref)
            let refBits = ref.view(dtype: .uint16)
            var passed: [FastConfig] = []
            for cfg in candidates {
                let out = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg); eval(out)
                if (out.view(dtype: .uint16) .== refBits).all().item(Bool.self) { passed.append(cfg) }
            }
            guard !passed.isEmpty else { return nil }
            let rounds = 5, reps = (benchM * n * k < 1_500_000_000) ? 4 : 2, count = passed.count + 1
            var times = [[UInt64]](repeating: [], count: count)
            for round in 0 ..< rounds {
                for step in 0 ..< count {
                    let idx = (step + round) % count
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    var outs: [MLXArray] = []; outs.reserveCapacity(reps)
                    if idx == 0 {
                        for _ in 0 ..< reps { outs.append(MLX.matmul(xSynth, w.T)) }
                    } else {
                        let cfg = passed[idx - 1]
                        for _ in 0 ..< reps { outs.append(Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg)) }
                    }
                    eval(outs)
                    times[idx].append(DispatchTime.now().uptimeNanoseconds - t0)
                }
            }
            func med(_ xs: [UInt64]) -> UInt64 { let s = xs.sorted(); return s[s.count / 2] }
            let baseNs = med(times[0])
            var bestIdx = 0, bestNs = baseNs
            for i in 1 ..< count {
                let ns = med(times[i])
                if ns < bestNs { bestNs = ns; bestIdx = i }
            }
            let winner: FastConfig? = (bestIdx > 0 && bestNs * 1000 <= baseNs * 985) ? passed[bestIdx - 1] : nil
            Memory.clearCache()
            return winner
        }
    }

    private static let fastAutotuner = FastAutotuner()

    private static func matchesRegularNAX(rows: Int, n: Int, k: Int) -> Bool {
        let maxMN = max(rows, n)
        return k >= 32 && k % 32 == 0 && rows > 64 && n > 64 && n <= 16384
            && k < 3 * maxMN && !(maxMN <= 1024 && k > 2 * maxMN)
            && rows <= Int(Int32.max) / max(k, n) && n <= Int(Int32.max) / max(k, 1)
    }

    static func warmFast(weight w: MLXArray) {
        guard fastActive, w.ndim == 2, w.dtype == .bfloat16 || w.dtype == .float16 else { return }
        guard matchesRegularNAX(rows: 512, n: w.dim(0), k: w.dim(1)) else { return }
        _ = fastAutotuner.resolve(m: 512, weight: w, dtype: w.dtype)
    }

    static func fastMatmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard fastActive, x.ndim >= 2, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let shape = x.shape, k = shape.last!, rows = x.size / max(k, 1), n = w.dim(0)
        guard k == w.dim(1), matchesRegularNAX(rows: rows, n: n, k: k),
            let config = fastAutotuner.resolve(m: rows, weight: w, dtype: x.dtype)
        else { return nil }
        return runFast(x.reshaped(rows, k), weight: w, config: config)
            .reshaped(Array(shape.dropLast()) + [n])
    }

    // MARK: - Kernels

    private static let epilogueSource = #"""
const bool alignedN = ((N & 3) == 0);
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; ++f) {
    if (f >= vf) continue;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const int r = r0 + f * 16 + int(fc.y) + i * 8;
        if (r >= M) continue;
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TP * 2; ++t) {
            const int n = c0 + t * 16 + int(fc.x);
            if (alignedN && n + 3 < N) {
                vec<T, 4> o;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) o[j] = static_cast<T>(acc[f][t][i * 4 + j]);
                *(device vec<T, 4>*)(y + size_t(r) * N + n) = o;
            } else {
                for (int j = 0; j < 4; ++j) if (n + j < N) y[size_t(r) * N + n + j] = static_cast<T>(acc[f][t][i * 4 + j]);
            }
        }
    }
}
"""#

    private static let directFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_direct_v2",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
constexpr int SM = 16 * TM, SN = 32 * TP, BM = WM * SM, BN = WN * SN;
const int M = int(x_shape[0]), tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
const int raw_x = int(threadgroup_position_in_grid.x), raw_y = int(threadgroup_position_in_grid.y);
const int ty = (SWIZ > 0) ? ((raw_y << SWIZ) + (raw_x & ((1 << SWIZ) - 1))) : raw_y;
const int tx = (SWIZ > 0) ? (raw_x >> SWIZ) : raw_x;
if (ty >= tiles_m || tx >= tiles_n) return;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int r0 = ty * BM + (int(sg) / WN) * SM, c0 = tx * BN + (int(sg) % WN) * SN;
if (r0 >= M || c0 >= N) return;
const int vf = min(TM, (M - r0 + 15) / 16);
const short2 fc = dg::coord(lane);
const device T* xb = x + fc.x;
const device T* wb = w + fc.x;
uint aoff[TM * 2];
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; ++f) {
    aoff[f * 2 + 0] = uint(min(r0 + f * 16 + int(fc.y), M - 1)) * uint(K);
    aoff[f * 2 + 1] = uint(min(r0 + f * 16 + int(fc.y) + 8, M - 1)) * uint(K);
}
uint woff[TP * 4];
_Pragma("clang loop unroll(full)")
for (int t = 0; t < TP * 2; ++t) {
    woff[t * 2 + 0] = uint(min(c0 + t * 16 + int(fc.y), N - 1)) * uint(K);
    woff[t * 2 + 1] = uint(min(c0 + t * 16 + int(fc.y) + 8, N - 1)) * uint(K);
}
vec<float, 8> acc[TM][TP * 2];
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; ++f) _Pragma("clang loop unroll(full)") for (int t = 0; t < TP * 2; ++t) acc[f][t] = 0.0f;
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K; k0 += BK) {
    _Pragma("clang loop unroll(full)")
    for (int kk = 0; kk < BK; kk += 16) {
        const uint gk = uint(k0 + kk);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TP * 2; t += 2) {
            vec<T, 8> b0, b1;
            const vec<T, 4> u0 = *(const device vec<T, 4>*)(wb + woff[(t + 0) * 2 + 0] + gk);
            const vec<T, 4> u1 = *(const device vec<T, 4>*)(wb + woff[(t + 0) * 2 + 1] + gk);
            const vec<T, 4> u2 = *(const device vec<T, 4>*)(wb + woff[(t + 1) * 2 + 0] + gk);
            const vec<T, 4> u3 = *(const device vec<T, 4>*)(wb + woff[(t + 1) * 2 + 1] + gk);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) { b0[j] = u0[j]; b0[4 + j] = u1[j]; b1[j] = u2[j]; b1[4 + j] = u3[j]; }
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; ++f) if (f < vf) {
                vec<T, 8> a;
                const vec<T, 4> v0 = *(const device vec<T, 4>*)(xb + aoff[f * 2 + 0] + gk);
                const vec<T, 4> v1 = *(const device vec<T, 4>*)(xb + aoff[f * 2 + 1] + gk);
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) { a[j] = v0[j]; a[4 + j] = v1[j]; }
                dg::mma<T>(acc[f][t], acc[f][t + 1], a, b0, b1);
            }
        }
    }
}
"""# + epilogueSource,
        header: header, ensureRowContiguous: true)

    private static let tgFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_tg_v2",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
constexpr int SM = BM / WM, SN = BN / WN, TM = SM / 16, TP = SN / 32;
constexpr int NT = 32 * WM * WN, LD = BK + PAD, BK8 = BK / 8;
constexpr bool TG_SWIZ = (PAD == 0 && (BK == 32 || BK == 64));
threadgroup uint4 xs_u4[BM * (LD / 8)];
threadgroup uint4 ws_u4[BN * (LD / 8)];
threadgroup T* xs = (threadgroup T*)xs_u4;
threadgroup T* ws = (threadgroup T*)ws_u4;
const int M = int(x_shape[0]), tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
const int raw_x = int(threadgroup_position_in_grid.x), raw_y = int(threadgroup_position_in_grid.y);
const int ty = (SWIZ > 0) ? ((raw_y << SWIZ) + (raw_x & ((1 << SWIZ) - 1))) : raw_y;
const int tx = (SWIZ > 0) ? (raw_x >> SWIZ) : raw_x;
if (ty >= tiles_m || tx >= tiles_n) return;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int tg_r0 = ty * BM, tg_c0 = tx * BN;
const int sg_r0 = (int(sg) / WN) * SM, sg_c0 = (int(sg) % WN) * SN;
const int r0 = tg_r0 + sg_r0, c0 = tg_c0 + sg_c0;
const bool activeSG = (r0 < M && c0 < N);
const int vf = activeSG ? min(TM, (M - r0 + 15) / 16) : 0;
const short2 fc = dg::coord(lane);
const int sw_bf_a = TG_SWIZ
    ? (BK == 32 ? ((int(fc.y) & 3) << 3) : (((int(fc.y) & 3) << 4) | (((int(fc.y) >> 2) & 1) << 3)))
    : 0;
const int sw_bf_b = sw_bf_a;
vec<float, 8> acc[TM][TP * 2];
_Pragma("clang loop unroll(full)")
for (int f = 0; f < TM; ++f) _Pragma("clang loop unroll(full)") for (int t = 0; t < TP * 2; ++t) acc[f][t] = 0.0f;
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K; k0 += BK) {
    _Pragma("clang loop unroll(full)")
    for (int e = int(tid); e < BM * BK8; e += NT) {
        const int r = e / BK8, c8 = e % BK8, gm = tg_r0 + r;
        const int sw = TG_SWIZ ? (BK == 32 ? (r & 3) : (((r & 3) << 1) | ((r >> 2) & 1))) : 0;
        xs_u4[r * (LD / 8) + (c8 ^ sw)] = (gm < M) ? *(const device uint4*)(x + size_t(gm) * K + k0 + c8 * 8) : uint4(0);
    }
    _Pragma("clang loop unroll(full)")
    for (int e = int(tid); e < BN * BK8; e += NT) {
        const int r = e / BK8, c8 = e % BK8, gn = tg_c0 + r;
        const int sw = TG_SWIZ ? (BK == 32 ? (r & 3) : (((r & 3) << 1) | ((r >> 2) & 1))) : 0;
        ws_u4[r * (LD / 8) + (c8 ^ sw)] = (gn < N) ? *(const device uint4*)(w + size_t(gn) * K + k0 + c8 * 8) : uint4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (activeSG) {
        _Pragma("clang loop unroll(full)")
        for (int kk = 0; kk < BK; kk += 16) {
            const int col_b = TG_SWIZ ? ((kk + int(fc.x)) ^ sw_bf_b) : (kk + int(fc.x));
            const int col_a = TG_SWIZ ? ((kk + int(fc.x)) ^ sw_bf_a) : (kk + int(fc.x));
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TP * 2; t += 2) {
                vec<T, 8> b0, b1;
                const threadgroup T* wp0 = ws + (sg_c0 + t * 16 + int(fc.y)) * LD + col_b;
                const threadgroup T* wp1 = wp0 + 16 * LD;
                const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(wp0);
                const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(wp0 + 8 * LD);
                const vec<T, 4> u2 = *(const threadgroup vec<T, 4>*)(wp1);
                const vec<T, 4> u3 = *(const threadgroup vec<T, 4>*)(wp1 + 8 * LD);
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) { b0[j] = u0[j]; b0[4 + j] = u1[j]; b1[j] = u2[j]; b1[4 + j] = u3[j]; }
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; ++f) if (f < vf) {
                    vec<T, 8> a;
                    const threadgroup T* ap = xs + (sg_r0 + f * 16 + int(fc.y)) * LD + col_a;
                    const vec<T, 4> v0 = *(const threadgroup vec<T, 4>*)(ap);
                    const vec<T, 4> v1 = *(const threadgroup vec<T, 4>*)(ap + 8 * LD);
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; ++j) { a[j] = v0[j]; a[4 + j] = v1[j]; }
                    dg::mma<T>(acc[f][t], acc[f][t + 1], a, b0, b1);
                }
            }
        }
    }
    if (k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (!activeSG) return;
"""# + epilogueSource,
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
