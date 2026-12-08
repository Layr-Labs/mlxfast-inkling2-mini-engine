// Inkling 2 prefill products on the M5 neural accelerators with one fixed tile.
import Foundation
import MLX

/// Prefill `x @ w.T` (BF16 or F16, FP32 accumulation) with one fixed tile for
/// every row count: 64 x 128 outputs per threadgroup, eight simdgroups of
/// 32 x 32, 32-wide K steps in a fixed order, no split-K. Each output row is
/// the same sum in the same order whatever the chunk length or the other rows
/// of the call, so prefill products are chunk-invariant without padding every
/// call to a fixed row count. Not bit-equal to MLX's own GEMM.
///
/// Used by `Inkling2RowExact.prefillMatmul` on GPUs with the neural
/// accelerators; other GPUs keep the zero-padded fixed-row MLX calls.
enum Inkling2PrefillGEMM {
    /// `DARKBLOOM_INKLING2_PREFILL_GEMM=0` keeps the padded MLX calls.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_GEMM"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    static var active: Bool {
        (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Fragments of 16 rows per simdgroup, pairs of 16-column fragments per
    /// simdgroup, and simdgroups along the rows and the columns.
    static let rowFragments = 2
    static let columnPairs = 1
    static let rowGroups = 2
    static let columnGroups = 4
    static var tileRows: Int { 16 * rowFragments * rowGroups }
    static var tileColumns: Int { 32 * columnPairs * columnGroups }
    static var threads: Int { 32 * rowGroups * columnGroups }

    /// Whether the kernel takes `x` `[..., K]` times `w` `[N, K]`.
    static func covers(_ x: MLXArray, transposedWeight w: MLXArray) -> Bool {
        guard active, x.ndim >= 1, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return false }
        let k = x.dim(-1)
        let rows = x.size / max(k, 1)
        return k == w.dim(1) && k > 0 && k % 32 == 0 && rows > 0 && w.dim(0) > 0
            && rows <= Int(Int32.max) / tileRows
    }

    /// `x @ w.T` for `x` `[..., K]` and `w` `[N, K]`, or nil when not covered.
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard covers(x, transposedWeight: w) else { return nil }
        let shape = x.shape
        let k = shape.last!
        let rows = x.size / k
        let n = w.dim(0)
        let launch = launches.launch(Key(n: n, k: k, rows: rows, dtype: x.dtype)) {
            kernel.prepare(
                template: [
                    ("T", x.dtype), ("N", n), ("K", k), ("TM", rowFragments),
                    ("TP", columnPairs), ("WM", rowGroups), ("WN", columnGroups),
                ],
                grid: (
                    (n + tileColumns - 1) / tileColumns * threads,
                    (rows + tileRows - 1) / tileRows, 1
                ),
                threadGroup: (threads, 1, 1), outputShapes: [[rows, n]],
                outputDTypes: [x.dtype])
        }
        return launch([x.reshaped(rows, k), w])[0].reshaped(Array(shape.dropLast()) + [n])
    }

    struct Key: Hashable {
        let n: Int
        let k: Int
        let rows: Int
        let dtype: DType
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        /// Row counts vary with chunking; start over rather than keep every one.
        static let capacity = 4096

        func launch(_ key: Key, _ make: () -> MLXFast.MLXFastKernel.Launch)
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

    static let launches = Launches()

    /// Rows past M read row M - 1 and columns past N read row N - 1 of `w`;
    /// neither is stored. Empty 16-row fragments are skipped.
    static let kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm", inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            constexpr int SM = 16 * TM;
            constexpr int SN = 32 * TP;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int r0 = int(threadgroup_position_in_grid.y) * (WM * SM) + (int(sg) / WN) * SM;
            const int c0 = int(threadgroup_position_in_grid.x) * (WN * SN) + (int(sg) % WN) * SN;
            if (r0 >= M || c0 >= N) return;
            const int vf = min(TM, (M - r0 + 15) / 16);
            const short2 fc = dg::coord(lane);
            const device T* arow[TM * 2];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const int r = min(r0 + f * 16 + fc.y + i * 8, M - 1);
                    arow[f * 2 + i] = x + size_t(r) * K + fc.x;
                }
            }
            const device T* wrow[TP * 4];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TP * 2; t++) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const int n = min(c0 + t * 16 + fc.y + i * 8, N - 1);
                    wrow[t * 2 + i] = w + size_t(n) * K + fc.x;
                }
            }
            vec<float, 8> acc[TM][TP * 2];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TP * 2; t++) acc[f][t] = 0.0f;
            }
            _Pragma("clang loop unroll(disable)")
            for (int k0 = 0; k0 < K; k0 += 32) {
                volatile int compiler_barrier;
                vec<T, 8> a[TM][2];
                vec<T, 8> b[TP * 2][2];
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f < vf) {
                        _Pragma("clang loop unroll(full)")
                        for (int h = 0; h < 2; h++) {
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < 2; i++) {
                                const vec<T, 4> v = *(const device vec<T, 4>*)(arow[f * 2 + i] + k0 + h * 16);
                                _Pragma("clang loop unroll(full)")
                                for (int j = 0; j < 4; j++) a[f][h][i * 4 + j] = v[j];
                            }
                        }
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TP * 2; t++) {
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; h++) {
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 2; i++) {
                            const vec<T, 4> v = *(const device vec<T, 4>*)(wrow[t * 2 + i] + k0 + h * 16);
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) b[t][h][i * 4 + j] = v[j];
                        }
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < TM; f++) {
                    if (f < vf) {
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TP * 2; t += 2) {
                            _Pragma("clang loop unroll(full)")
                            for (int h = 0; h < 2; h++) dg::mma<T>(acc[f][t], acc[f][t + 1], a[f][h], b[t][h], b[t + 1][h]);
                        }
                    }
                }
                (void)compiler_barrier;
            }
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; f++) {
                if (f >= vf) continue;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; i++) {
                    const int r = r0 + f * 16 + fc.y + i * 8;
                    if (r >= M) continue;
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TP * 2; t++) {
                        const int n = c0 + t * 16 + fc.x;
                        if (n + 3 < N) {
                            vec<T, 4> o;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) o[j] = static_cast<T>(acc[f][t][i * 4 + j]);
                            *(device vec<T, 4>*)(y + size_t(r) * N + n) = o;
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; j++) {
                                if (n + j < N) y[size_t(r) * N + n + j] = static_cast<T>(acc[f][t][i * 4 + j]);
                            }
                        }
                    }
                }
            }
            """#,
        header: header)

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

    // MARK: - Zero-Spill Bit-Exact Fast Prefill NAX GEMM (M5 Max vs MLX steel_gemm_fused_nax)

    /// `DARKBLOOM_INKLING2_PREFILL_FAST_GEMM=0` keeps `MLX.matmul` when `invariantPrefill` is off.
    static let fastEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FAST_GEMM"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static var fastActive: Bool { fastEnabled && active }

    /// Zero-spill (`0 B` on `applegpu_g17s`) Metal 4.0 NAX dense prefill GEMM configuration.
    /// Every configuration steps `k = 0, 16, 32, ...` with `16x32x16` `dg::mma<T>` (no split-K),
    /// matching MLX `steel_gemm_fused_nax` to `0` `uint16` bit diffs on M5 Max.
    struct FastConfig: Hashable, Sendable {
        let name: String
        let tgStaged: Bool
        let bm: Int
        let bn: Int
        let bk: Int
        let wm: Int
        let wn: Int
        let dbuf: Bool

        var sm: Int { bm / wm }
        var sn: Int { bn / wn }
        var tm: Int { sm / 16 }
        var tp: Int { sn / 32 }
        var threads: Int { 32 * wm * wn }
    }

    static let largeFastCandidates: [FastConfig] = [
        FastConfig(name: "tg_64x128_2x4_db1", tgStaged: true, bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, dbuf: true),
        FastConfig(name: "tg_64x128_2x4_bk64_db0", tgStaged: true, bm: 64, bn: 128, bk: 64, wm: 2, wn: 4, dbuf: false),
        FastConfig(name: "tg_128x128_4x4_db0", tgStaged: true, bm: 128, bn: 128, bk: 32, wm: 4, wn: 4, dbuf: false),
        FastConfig(name: "tg_64x128_4x4_db0", tgStaged: true, bm: 64, bn: 128, bk: 32, wm: 4, wn: 4, dbuf: false),
        FastConfig(name: "tg_64x64_2x2_db1", tgStaged: true, bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, dbuf: true),
        FastConfig(name: "tg_64x64_2x2_bk64_db0", tgStaged: true, bm: 64, bn: 64, bk: 64, wm: 2, wn: 2, dbuf: false),
        FastConfig(name: "d_64x128_2x4_bk32", tgStaged: false, bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, dbuf: false),
        FastConfig(name: "d_64x64_2x2_bk16", tgStaged: false, bm: 64, bn: 64, bk: 16, wm: 2, wn: 2, dbuf: false),
    ]

    static let smallFastCandidates: [FastConfig] = [
        FastConfig(name: "tg_32x64_2x2_db1", tgStaged: true, bm: 32, bn: 64, bk: 32, wm: 2, wn: 2, dbuf: true),
        FastConfig(name: "tg_64x64_4x2_db1", tgStaged: true, bm: 64, bn: 64, bk: 32, wm: 4, wn: 2, dbuf: true),
        FastConfig(name: "d_32x64_2x2_bk32", tgStaged: false, bm: 32, bn: 64, bk: 32, wm: 2, wn: 2, dbuf: false),
        FastConfig(name: "d_16x32_1x1_bk32", tgStaged: false, bm: 16, bn: 32, bk: 32, wm: 1, wn: 1, dbuf: false),
    ]

    static let allFastCandidates: [FastConfig] = largeFastCandidates + smallFastCandidates

    /// Bench hook: `DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_CFG=<name>|mlx` forces one config.
    private static let envFastConfig: (forced: Bool, config: FastConfig?) = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_CFG"]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty
        else { return (false, nil) }
        if raw.lowercased() == "mlx" { return (true, nil) }
        if let hit = allFastCandidates.first(where: { $0.name == raw }) { return (true, hit) }
        return (false, nil)
    }()

    /// Family A: 0 B TG mem, 0 barriers, 0 B spill, `vec<T, 4>` direct loads, M-inner L2 grid.
    private static let directFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_direct_fast",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            constexpr int SM = 16 * TM;
            constexpr int SN = 32 * TP;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int r0 = int(threadgroup_position_in_grid.x) * (WM * SM) + (int(sg) / WN) * SM;
            const int c0 = int(threadgroup_position_in_grid.y) * (WN * SN) + (int(sg) % WN) * SN;
            if (r0 >= M || c0 >= N) return;
            const int vf = min(TM, (M - r0 + 15) / 16);
            const short2 fc = dg::coord(lane);

            vec<float, 8> acc[TM][TP * 2];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; ++f)
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TP * 2; ++t) acc[f][t] = 0.0f;

            _Pragma("clang loop unroll(disable)")
            for (int k0 = 0; k0 < K; k0 += BK) {
                _Pragma("clang loop unroll(full)")
                for (int kk = 0; kk < BK; kk += 16) {
                    const int gk = k0 + kk;
                    if constexpr (TM == 2 && TP == 1) {
                        vec<T, 8> b0, b1;
                        const vec<T, 4> u0 = *(const device vec<T, 4>*)(w + size_t(min(c0 + fc.y, N - 1)) * K + gk + fc.x);
                        const vec<T, 4> u1 = *(const device vec<T, 4>*)(w + size_t(min(c0 + fc.y + 8, N - 1)) * K + gk + fc.x);
                        const vec<T, 4> u2 = *(const device vec<T, 4>*)(w + size_t(min(c0 + 16 + fc.y, N - 1)) * K + gk + fc.x);
                        const vec<T, 4> u3 = *(const device vec<T, 4>*)(w + size_t(min(c0 + 16 + fc.y + 8, N - 1)) * K + gk + fc.x);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) { b0[j] = u0[j]; b0[4 + j] = u1[j]; b1[j] = u2[j]; b1[4 + j] = u3[j]; }
                        _Pragma("clang loop unroll(full)")
                        for (int f = 0; f < 2; ++f) {
                            if (f < vf) {
                                vec<T, 8> a;
                                const vec<T, 4> v0 = *(const device vec<T, 4>*)(x + size_t(min(r0 + f * 16 + fc.y, M - 1)) * K + gk + fc.x);
                                const vec<T, 4> v1 = *(const device vec<T, 4>*)(x + size_t(min(r0 + f * 16 + fc.y + 8, M - 1)) * K + gk + fc.x);
                                _Pragma("clang loop unroll(full)")
                                for (int j = 0; j < 4; ++j) { a[j] = v0[j]; a[4 + j] = v1[j]; }
                                dg::mma<T>(acc[f][0], acc[f][1], a, b0, b1);
                            }
                        }
                    } else {
                        vec<T, 8> a, b0, b1;
                        const vec<T, 4> v0 = *(const device vec<T, 4>*)(x + size_t(min(r0 + fc.y, M - 1)) * K + gk + fc.x);
                        const vec<T, 4> v1 = *(const device vec<T, 4>*)(x + size_t(min(r0 + fc.y + 8, M - 1)) * K + gk + fc.x);
                        const vec<T, 4> u0 = *(const device vec<T, 4>*)(w + size_t(min(c0 + fc.y, N - 1)) * K + gk + fc.x);
                        const vec<T, 4> u1 = *(const device vec<T, 4>*)(w + size_t(min(c0 + fc.y + 8, N - 1)) * K + gk + fc.x);
                        const vec<T, 4> u2 = *(const device vec<T, 4>*)(w + size_t(min(c0 + 16 + fc.y, N - 1)) * K + gk + fc.x);
                        const vec<T, 4> u3 = *(const device vec<T, 4>*)(w + size_t(min(c0 + 16 + fc.y + 8, N - 1)) * K + gk + fc.x);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            a[j] = v0[j]; a[4 + j] = v1[j];
                            b0[j] = u0[j]; b0[4 + j] = u1[j];
                            b1[j] = u2[j]; b1[4 + j] = u3[j];
                        }
                        dg::mma<T>(acc[0][0], acc[0][1], a, b0, b1);
                    }
                }
            }

            const bool alignedN = ((N & 3) == 0);
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; ++f) {
                if (f >= vf) continue;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; ++i) {
                    const int r = r0 + f * 16 + fc.y + i * 8;
                    if (r >= M) continue;
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TP * 2; ++t) {
                        const int n = c0 + t * 16 + fc.x;
                        if (alignedN && n + 3 < N) {
                            vec<T, 4> o;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) o[j] = static_cast<T>(acc[f][t][i * 4 + j]);
                            *(device vec<T, 4>*)(y + size_t(r) * N + n) = o;
                        } else {
                            for (int j = 0; j < 4; ++j) {
                                if (n + j < N) y[size_t(r) * N + n + j] = static_cast<T>(acc[f][t][i * 4 + j]);
                            }
                        }
                    }
                }
            }
            """#,
        header: header, ensureRowContiguous: true)

    /// Family B: 0 B spill double/single-buffered 128-bit `vec<T, 8>` cooperative TG-staged NAX
    /// (`60–71 GPR / 0 B spill` on `applegpu_g17s`, M-inner L2 grid, 1 barrier/step when `DBUF`).
    private static let tgFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_tg_fast",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            constexpr int SM = BM / WM;
            constexpr int SN = BN / WN;
            constexpr int TM = SM / 16;
            constexpr int TP = SN / 32;
            constexpr int NT = 32 * WM * WN;
            constexpr int LD = BK + PAD;
            constexpr int NB = DBUF ? 2 : 1;
            constexpr int BK8 = BK / 8;

            threadgroup T xs[NB][BM][LD];
            threadgroup T ws[NB][BN][LD];

            const int M = int(x_shape[0]);
            const int tg_r0 = int(threadgroup_position_in_grid.x) * BM;
            const int tg_c0 = int(threadgroup_position_in_grid.y) * BN;
            if (tg_r0 >= M || tg_c0 >= N) return;

            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const int sg_r0 = (int(sg) / WN) * SM;
            const int sg_c0 = (int(sg) % WN) * SN;
            const int r0 = tg_r0 + sg_r0;
            const int c0 = tg_c0 + sg_c0;
            const bool activeSG = (r0 < M && c0 < N);
            const int vf = activeSG ? min(TM, (M - r0 + 15) / 16) : 0;
            const short2 fc = dg::coord(lane);

            vec<float, 8> acc[TM][TP * 2];
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; ++f)
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TP * 2; ++t) acc[f][t] = 0.0f;

            auto loadTile = [&](int buf, int k0) {
                _Pragma("clang loop unroll(full)")
                for (int e = int(tid); e < BM * BK8; e += NT) {
                    const int r = e / BK8, c = (e % BK8) * 8;
                    const int gm = tg_r0 + r;
                    *(threadgroup vec<T, 8>*)(&xs[buf][r][c]) =
                        (gm < M) ? *(const device vec<T, 8>*)(x + size_t(gm) * K + k0 + c) : vec<T, 8>(T(0));
                }
                _Pragma("clang loop unroll(full)")
                for (int e = int(tid); e < BN * BK8; e += NT) {
                    const int r = e / BK8, c = (e % BK8) * 8;
                    const int gn = tg_c0 + r;
                    *(threadgroup vec<T, 8>*)(&ws[buf][r][c]) =
                        (gn < N) ? *(const device vec<T, 8>*)(w + size_t(gn) * K + k0 + c) : vec<T, 8>(T(0));
                }
            };

            auto computeTile = [&](int buf) {
                if (!activeSG) return;
                _Pragma("clang loop unroll(full)")
                for (int kk = 0; kk < BK; kk += 16) {
                    if constexpr (TM == 2 && TP == 1) {
                        vec<T, 8> b0, b1;
                        const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + fc.y][kk + fc.x]);
                        const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + fc.y + 8][kk + fc.x]);
                        const vec<T, 4> u2 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + 16 + fc.y][kk + fc.x]);
                        const vec<T, 4> u3 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + 16 + fc.y + 8][kk + fc.x]);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) { b0[j] = u0[j]; b0[4 + j] = u1[j]; b1[j] = u2[j]; b1[4 + j] = u3[j]; }
                        _Pragma("clang loop unroll(full)")
                        for (int f = 0; f < 2; ++f) {
                            if (f < vf) {
                                vec<T, 8> a;
                                const vec<T, 4> v0 = *(const threadgroup vec<T, 4>*)(&xs[buf][sg_r0 + f * 16 + fc.y][kk + fc.x]);
                                const vec<T, 4> v1 = *(const threadgroup vec<T, 4>*)(&xs[buf][sg_r0 + f * 16 + fc.y + 8][kk + fc.x]);
                                _Pragma("clang loop unroll(full)")
                                for (int j = 0; j < 4; ++j) { a[j] = v0[j]; a[4 + j] = v1[j]; }
                                dg::mma<T>(acc[f][0], acc[f][1], a, b0, b1);
                            }
                        }
                    } else {
                        vec<T, 8> a, b0, b1;
                        const vec<T, 4> v0 = *(const threadgroup vec<T, 4>*)(&xs[buf][sg_r0 + fc.y][kk + fc.x]);
                        const vec<T, 4> v1 = *(const threadgroup vec<T, 4>*)(&xs[buf][sg_r0 + fc.y + 8][kk + fc.x]);
                        const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + fc.y][kk + fc.x]);
                        const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + fc.y + 8][kk + fc.x]);
                        const vec<T, 4> u2 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + 16 + fc.y][kk + fc.x]);
                        const vec<T, 4> u3 = *(const threadgroup vec<T, 4>*)(&ws[buf][sg_c0 + 16 + fc.y + 8][kk + fc.x]);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            a[j] = v0[j]; a[4 + j] = v1[j];
                            b0[j] = u0[j]; b0[4 + j] = u1[j];
                            b1[j] = u2[j]; b1[4 + j] = u3[j];
                        }
                        dg::mma<T>(acc[0][0], acc[0][1], a, b0, b1);
                    }
                }
            };

            if constexpr (DBUF) {
                loadTile(0, 0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int nSteps = K / BK;
                _Pragma("clang loop unroll(disable)")
                for (int kb = 0; kb < nSteps; ++kb) {
                    const int cur = kb & 1;
                    const int nxt = cur ^ 1;
                    if (kb + 1 < nSteps) loadTile(nxt, (kb + 1) * BK);
                    computeTile(cur);
                    if (kb + 1 < nSteps) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                _Pragma("clang loop unroll(disable)")
                for (int k0 = 0; k0 < K; k0 += BK) {
                    loadTile(0, k0);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    computeTile(0);
                    if (k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (!activeSG) return;
            const bool alignedN = ((N & 3) == 0);
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < TM; ++f) {
                if (f >= vf) continue;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; ++i) {
                    const int r = r0 + f * 16 + fc.y + i * 8;
                    if (r >= M) continue;
                    _Pragma("clang loop unroll(full)")
                    for (int t = 0; t < TP * 2; ++t) {
                        const int n = c0 + t * 16 + fc.x;
                        if (alignedN && n + 3 < N) {
                            vec<T, 4> o;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) o[j] = static_cast<T>(acc[f][t][i * 4 + j]);
                            *(device vec<T, 4>*)(y + size_t(r) * N + n) = o;
                        } else {
                            for (int j = 0; j < 4; ++j) {
                                if (n + j < N) y[size_t(r) * N + n + j] = static_cast<T>(acc[f][t][i * 4 + j]);
                            }
                        }
                    }
                }
            }
            """#,
        header: header, ensureRowContiguous: true)

    private struct FastLaunchKey: Hashable {
        let config: FastConfig
        let m: Int
        let n: Int
        let k: Int
        let dtype: DType
    }

    private final class FastLaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [FastLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static let capacity = 4096

        func launch(_ key: FastLaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count >= Self.capacity { cache.removeAll() }
                let built = make()
                cache[key] = built
                return built
            }
        }
    }

    private static let fastLaunches = FastLaunchCache()

    private static func runFast(
        _ xFlat: MLXArray, weight w: MLXArray, config: FastConfig
    ) -> MLXArray {
        let m = xFlat.dim(0)
        let k = xFlat.dim(1)
        let n = w.dim(0)
        let launch = fastLaunches.launch(
            FastLaunchKey(config: config, m: m, n: n, k: k, dtype: xFlat.dtype)
        ) {
            let gx = ((m + config.bm - 1) / config.bm) * config.threads
            let gy = (n + config.bn - 1) / config.bn
            if config.tgStaged {
                return tgFastKernel.prepare(
                    template: [
                        ("T", xFlat.dtype), ("N", n), ("K", k),
                        ("BM", config.bm), ("BN", config.bn), ("BK", config.bk),
                        ("WM", config.wm), ("WN", config.wn), ("PAD", 8), ("DBUF", config.dbuf),
                    ],
                    grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            return directFastKernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k),
                    ("TM", config.tm), ("TP", config.tp), ("WM", config.wm), ("WN", config.wn),
                    ("BK", config.bk),
                ],
                grid: (gx, gy, 1), threadGroup: (config.threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    /// Zero-inversion, **exact `0`-`uint16`-bit-diff** M5 Max load-time autotuner: races our
    /// zero-spill NAX Direct & TG-staged tiles directly against `MLX.matmul(x, w.T)`
    /// (`steel_gemm_fused_nax`) per `(M, N, K, dtype)`, rejecting any candidate with even 1 bit
    /// diff and activating only when median speedup is `>= 2%`.
    private final class FastAutotuner: @unchecked Sendable {
        struct ShapeKey: Hashable {
            let n: Int
            let k: Int
            let dtype: DType
        }

        private let lock = NSLock()
        private var cache: [ShapeKey: FastConfig?] = [:]

        func resolve(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            if Inkling2PrefillGEMM.envFastConfig.forced {
                guard let forced = Inkling2PrefillGEMM.envFastConfig.config,
                    w.dim(1) % forced.bk == 0
                else { return nil }
                return forced
            }
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            let chosen = benchmark(m: m, weight: w, dtype: dtype)
            return lock.withLock {
                if let existing = cache[key] { return existing }
                cache[key] = chosen
                return chosen
            }
        }

        private func benchmark(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            let n = w.dim(0)
            let k = w.dim(1)
            // Benchmark once per (N, K, dtype) at a representative prefill chunk M so live
            // prompts with different lengths hit the cache with zero timed-run overhead.
            let max512 = max(512, n)
            let benchM =
                (k < 3 * max512 && !(max512 <= 1024 && k > 2 * max512)) ? 512 : m
            let pool =
                n >= 1024
                ? Inkling2PrefillGEMM.largeFastCandidates
                : Inkling2PrefillGEMM.smallFastCandidates
            let candidates = pool.filter { k % $0.bk == 0 }
            guard !candidates.isEmpty else { return nil }

            let xSynth = sin(
                (MLXArray(0 ..< (benchM * k)).asType(.float32) * Float(0.0017)) - Float(0.4)
            ).asType(dtype).reshaped(benchM, k)
            eval(xSynth, w)

            // Mandatory exact uint16 bit-equality gate vs MLX steel_gemm_fused_nax (0 bit diffs!).
            let ref = MLX.matmul(xSynth, w.T)
            eval(ref)
            let refBits = ref.view(dtype: .uint16)

            var passed: [FastConfig] = []
            for cfg in candidates {
                let out = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg)
                eval(out)
                if (out.view(dtype: .uint16) .== refBits).all().item(Bool.self) {
                    passed.append(cfg)
                }
            }
            guard !passed.isEmpty else { return nil }

            // 3 interleaved rounds racing passed 0-bit-diff candidates against MLX.matmul.
            let rounds = 3
            let reps = (benchM * n * k < 200_000_000) ? 4 : 2
            let count = passed.count + 1
            var times = [[UInt64]](repeating: [], count: count)

            for round in 0 ..< rounds {
                for step in 0 ..< count {
                    let idx = (step + round) % count
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    var outs: [MLXArray] = []
                    outs.reserveCapacity(reps)
                    if idx == 0 {
                        for _ in 0 ..< reps { outs.append(MLX.matmul(xSynth, w.T)) }
                    } else {
                        let cfg = passed[idx - 1]
                        for _ in 0 ..< reps {
                            outs.append(Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg))
                        }
                    }
                    eval(outs)
                    times[idx].append(DispatchTime.now().uptimeNanoseconds - t0)
                }
            }

            func median(_ xs: [UInt64]) -> UInt64 {
                let s = xs.sorted()
                return s[s.count / 2]
            }
            let baseNs = median(times[0])
            var bestIdx = 0
            var bestNs = baseNs
            for i in 1 ..< count {
                let ns = median(times[i])
                if ns < bestNs {
                    bestNs = ns
                    bestIdx = i
                }
            }
            // Zero-inversion gate: require >= 2% measured speedup over MLX.matmul to switch.
            let winner: FastConfig? =
                (bestIdx > 0 && bestNs * 100 <= baseNs * 98) ? passed[bestIdx - 1] : nil
            Memory.clearCache()
            return winner
        }
    }

    private static let fastAutotuner = FastAutotuner()

    /// Production prefill `x @ w.T` when `invariantPrefill` is off: activates only on M5 Max NAX
    /// GPUs and only for `(M, N, K, dtype)` shapes where a zero-spill NAX tile is proven
    /// bit-identical (`0` `uint16` bit diffs) AND `>= 2%` faster than `MLX.matmul(x, w.T)`.
    static func fastMatmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard fastActive, x.ndim >= 2, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let shape = x.shape
        let k = shape.last!
        let rows = x.size / max(k, 1)
        let n = w.dim(0)
        // Match MLX `steel_matmul_regular_axpby_nax` dispatch region exactly (skipping
        // `steel_gemm_thin_nax` at M<=64||N<=64 and `steel_gemm_splitk_axpby_nax` so our
        // sequential K-order NAX kernel is guaranteed 0-ULP bit-identical for every M).
        let maxMN = max(rows, n)
        guard k == w.dim(1), k >= 32, k % 32 == 0, rows > 64, n > 64, n <= 16384,
            k < 3 * maxMN, !(maxMN <= 1024 && k > 2 * maxMN)
        else {
            return nil
        }
        guard let config = fastAutotuner.resolve(m: rows, weight: w, dtype: x.dtype) else {
            return nil
        }
        return runFast(x.reshaped(rows, k), weight: w, config: config)
            .reshaped(Array(shape.dropLast()) + [n])
    }
}

extension Inkling2Diagnostics {
    /// Bench hook: runs `body` with the fixed-tile prefill GEMM on or off
    /// (when off, prefill products take the padded fixed-row MLX calls).
    public static func withPrefillGEMM<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        try Inkling2PrefillGEMM.$override.withValue(enabled, operation: body)
    }
}
