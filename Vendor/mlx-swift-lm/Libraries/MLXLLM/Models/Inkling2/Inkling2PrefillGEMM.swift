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
    /// `DARKBLOOM_INKLING2_PREFILL_TIN=0` keeps `pp_32x128_1x4` manual ping-pong NAX GEMM.
    /// Default ON: shape-aware native `tensor_inline` `matmul2d(32, 32, 32)` with vectorized store.
    static let tinEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_TIN")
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
    private static let tin64x64 = FastConfig(
        name: "tin_64x64_2x2", bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 3)
    private static let tin32x128 = FastConfig(
        name: "tin_32x128_1x4", bm: 32, bn: 128, bk: 32, wm: 1, wn: 4, swizMax: 3)
    private static let tin128x32 = FastConfig(
        name: "tin_128x32_4x1", bm: 128, bn: 32, bk: 32, wm: 4, wn: 1, swizMax: 2)

    /// Proven zero-spill barrier-free ping-pong & native `tensor_inline` NAX configs.
    static let fastCandidates: [FastConfig] = [pp32x128, pp64x64, pp64x128, tin64x64, tin32x128, tin128x32]

    private static func isTinConfig(_ c: FastConfig) -> Bool {
        c.name.hasPrefix("tin_")
    }

    /// Shape-aware 0-ULP `tensor_inline` tile selector verified on M5 Max across Inkling2 prefill shapes.
    private static func tinConfigFor(m: Int, n: Int) -> FastConfig {
        if m >= 128, m % 128 == 0, (m / 64) % 4 != 0 {
            return tin128x32
        }
        if n > 4608 && n < 8192 {
            return tin32x128
        }
        return tin64x64
    }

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
        let useTin = isTinConfig(config) && m >= 32 && n >= 32
        let effConfig = useTin ? config : (isTinConfig(config) ? pp32x128 : config)
        let tilesM = (m + effConfig.bm - 1) / effConfig.bm, tilesN = (n + effConfig.bn - 1) / effConfig.bn
        let swiz: Int
        if useTin {
            if effConfig.swizMax >= 3 && tilesM >= 8 && tilesN >= 2 && (tilesM % 8 == 0 || tilesM >= 24) {
                swiz = 3
            } else if effConfig.swizMax >= 2 && tilesM >= 4 && tilesN >= 4 && (tilesM % 4 == 0 || tilesM >= 12) {
                swiz = 2
            } else {
                swiz = 0
            }
        } else if effConfig.swizMax >= 3 && tilesM >= 8 && tilesN >= 2 {
            swiz = 3
        } else if tilesM >= 4 && tilesN >= 4 {
            swiz = 2
        } else {
            swiz = 0
        }
        let launch = fastLaunches.launch(
            FastLaunchKey(config: effConfig, m: m, n: n, k: k, swiz: swiz, dtype: xFlat.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * effConfig.threads, gy = (tilesM + span - 1) / span
            let kern = useTin ? tinFastKernel : ppFastKernel
            return kern.prepare(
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

    /// Deterministic pinned selection with one-shot 0-ULP parity guard + pipeline warm per shape.
    private final class FastResolver: @unchecked Sendable {
        struct ShapeKey: Hashable { let n: Int; let k: Int; let dtype: DType }
        private let lock = NSLock()
        private var cache: [ShapeKey: FastConfig?] = [:]

        func resolve(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) {
                if let cfg = hit, !Inkling2PrefillGEMM.envFastConfig.forced,
                    Inkling2PrefillGEMM.isTinConfig(cfg)
                {
                    return Inkling2PrefillGEMM.tinConfigFor(m: m, n: w.dim(0))
                }
                return hit
            }
            let chosen = verifyAndWarm(m: m, weight: w, dtype: dtype)
            let stored = lock.withLock { () -> FastConfig? in
                if let existing = cache[key] { return existing }
                cache[key] = chosen; return chosen
            }
            if let cfg = stored, !Inkling2PrefillGEMM.envFastConfig.forced,
                Inkling2PrefillGEMM.isTinConfig(cfg)
            {
                return Inkling2PrefillGEMM.tinConfigFor(m: m, n: w.dim(0))
            }
            return stored
        }

        private func verifyAndWarm(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            let n = w.dim(0), k = w.dim(1), max512 = max(512, n)
            let benchM = (k < 3 * max512) ? 512 : m
            let candidate: FastConfig? = Inkling2PrefillGEMM.envFastConfig.forced
                ? Inkling2PrefillGEMM.envFastConfig.config
                : (Inkling2PrefillGEMM.tinEnabled
                    ? Inkling2PrefillGEMM.tinConfigFor(m: benchM, n: n)
                    : Inkling2PrefillGEMM.pp32x128)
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
                if !ok && Inkling2PrefillGEMM.isTinConfig(cfg) {
                    let fb = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: Inkling2PrefillGEMM.pp32x128)
                    eval(fb)
                    let fbOk = (fb.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(Bool.self)
                    Memory.clearCache()
                    return fbOk ? Inkling2PrefillGEMM.pp32x128 : nil
                }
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
        guard k == w.dim(1), matchesRegularNAX(rows: rows, n: n, k: k),
            let config = fastResolver.resolve(m: rows, weight: w, dtype: x.dtype)
        else { return nil }
        return runFast(x.reshaped(rows, k), weight: w, config: config)
            .reshaped(Array(shape.dropLast()) + [n])
    }

    // MARK: - Kernel

    /// Native `metal::tensor_inline` `matmul2d(32, 32, 32)` NAX GEMM with vectorized 64-bit store.
    private static let tinFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_tin",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
const uint sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32;
const int c0 = tx * (WN * 32) + (int(sg) % WN) * 32;
if (r0 >= M || c0 >= N) return;
const int rBase = ALIGN_M ? r0 : ((r0 + 32 <= M) ? r0 : max(0, M - 32));
const int cBase = ALIGN_N ? c0 : ((c0 + 32 <= N) ? c0 : max(0, N - 32));
metal::tensor<device T, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tA(
    const_cast<device T*>(x + size_t(rBase) * K),
    metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, 32));
metal::tensor<device T, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tB(
    const_cast<device T*>(w + size_t(cBase) * K),
    metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, 32));
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto sA0 = tA.template slice<32, 32>(0, 0);
auto sB0 = tB.template slice<32, 32>(0, 0);
auto cT = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(sA0)>, metal::remove_addrspace_t<decltype(sB0)>, float>();
_Pragma("clang loop unroll(full)")
for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
_Pragma("clang loop unroll(disable)")
for (int k0 = 0; k0 < K; k0 += 32) {
    auto sA = tA.template slice<32, 32>(k0, 0);
    auto sB = tB.template slice<32, 32>(k0, 0);
    op.run(sA, sB, cT);
}
const int col0 = cBase + int(cT.get_multidimensional_index(ushort(0))[0]);
if constexpr (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
    _Pragma("clang loop unroll(full)")
    for (int mb = 0; mb < 2; ++mb) {
        _Pragma("clang loop unroll(full)")
        for (int hi = 0; hi < 2; ++hi) {
            const ushort off = ushort(mb * 16 + hi * 4);
            const int gr = rBase + int(cT.get_multidimensional_index(off)[1]);
            device T* dst = y + size_t(gr) * N + col0;
            vec<T, 4> o0, o1;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                o0[j] = static_cast<T>(cT[off + j]);
                o1[j] = static_cast<T>(cT[off + 8 + j]);
            }
            *(device vec<T, 4>*)(dst) = o0;
            *(device vec<T, 4>*)(dst + 16) = o1;
        }
    }
} else {
    const int rEnd = min(r0 + 32, M);
    const int cEnd = min(c0 + 32, N);
    _Pragma("clang loop unroll(full)")
    for (int mb = 0; mb < 2; ++mb) {
        _Pragma("clang loop unroll(full)")
        for (int hi = 0; hi < 2; ++hi) {
            const ushort off = ushort(mb * 16 + hi * 4);
            const int gr = rBase + int(cT.get_multidimensional_index(off)[1]);
            if (gr < r0 || gr >= rEnd) continue;
            device T* dr = y + size_t(gr) * N;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const int gc0 = col0 + j;
                if (gc0 >= c0 && gc0 < cEnd) dr[gc0] = static_cast<T>(cT[off + j]);
                const int gc1 = col0 + 16 + j;
                if (gc1 >= c0 && gc1 < cEnd) dr[gc1] = static_cast<T>(cT[off + 8 + j]);
            }
        }
    }
}
"""#,
        header: tinHeader, ensureRowContiguous: true)

    private static let tinHeader = #"""
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

"""#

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
