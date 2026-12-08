// Derived from submission 4d3a5694-52f3-405d-b91b-61e83a4ccdb6's Inkling2PrefillGEMM.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
// Inkling 2 prefill products on the M5 neural accelerators with fixed-K-order NAX tiles.
import Foundation
import MLX

/// Prefill `x @ w.T` (BF16 or F16, FP32 accumulation) on Apple M5 neural
/// accelerators. Every tile assigns each simdgroup a `32 x 32` block accumulated
/// in fixed `16`-wide K order (`16x32x16` `matmul2d`, no split-K), so every row
/// is chunk-invariant and 0-ULP bit-identical to MLX's `steel_gemm_fused_nax`.
enum Inkling2PrefillGEMM {
    private static func envFlag(_ name: String, default fallback: Bool = true) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? fallback
    }

    /// `DARKBLOOM_INKLING2_PREFILL_GEMM=0` disables this kernel completely.
    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM")
    /// `DARKBLOOM_INKLING2_PREFILL_GEMM_DIRECT=0` disables direct non-invariant routing.
    static let directPrefillEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_DIRECT")
    /// `DARKBLOOM_INKLING2_PREFILL_GEMM_V2=0` forces the legacy `64x128` clamp tile.
    static let v2Enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_V2")
    /// `DARKBLOOM_INKLING2_PREFILL_GEMM_SK=16` selects `SK=16` (`60 GPR`) vs default `SK=32` (`76 GPR`).
    static let kStep: Int =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_GEMM_SK"] == "16" ? 16 : 32

    @TaskLocal static var override: Bool? = nil
    static var active: Bool { (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable }

    static let sgRows = 32
    static let sgColumns = 32

    static func covers(_ x: MLXArray, transposedWeight w: MLXArray) -> Bool {
        guard active, x.ndim >= 1, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return false }
        let k = x.dim(-1)
        let rows = x.size / max(k, 1)
        return k == w.dim(1) && k > 0 && k % 32 == 0 && rows > 0 && w.dim(0) > 0
            && rows <= Int(Int32.max) / 128
    }

    /// Direct non-invariant prefill entry for M5 Max matching MLX's `steel_gemm_fused_nax`
    /// domain (excluding `steel_gemm_thin_nax` at `N <= 64` and `steel_gemm_splitk_axpby_nax`).
    static func matmulDirect(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard directPrefillEnabled, covers(x, transposedWeight: w) else { return nil }
        let k = x.dim(-1)
        let rows = x.size / k
        let n = w.dim(0)
        let maxMN = max(rows, n)
        let mlxUsesSplitK = (k >= 3 * maxMN) || (maxMN <= 1024 && k > 2 * maxMN)
        guard rows >= 128, n > 64, k % 256 == 0, !mlxUsesSplitK else { return nil }
        return matmulCovered(x, transposedWeight: w, rows: rows, n: n, k: k)
    }

    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard covers(x, transposedWeight: w) else { return nil }
        let k = x.dim(-1)
        return matmulCovered(x, transposedWeight: w, rows: x.size / k, n: w.dim(0), k: k)
    }

    fileprivate struct DispatchConfig: Hashable {
        let wm, wn, swiz, skStep: Int
        let exactSwiz, alignM, alignN, clamp: Bool
    }

    private static func selectConfig(rows: Int, n: Int) -> DispatchConfig {
        guard v2Enabled else {
            return DispatchConfig(
                wm: 2, wn: 4, swiz: 0, skStep: 32, exactSwiz: true, alignM: false, alignN: false,
                clamp: true)
        }
        let wm, wn: Int
        if n <= 32 {
            (wm, wn) = (rows <= 32 ? 1 : 2, 1)
        } else if n <= 64 {
            (wm, wn) = (rows <= 32 ? 1 : 2, 2)
        } else if rows <= 32 {
            (wm, wn) = (1, n <= 96 ? 2 : 4)
        } else if rows >= 128 && n >= 128 && ((rows + 127) / 128) * ((n + 127) / 128) >= 32 {
            (wm, wn) = (4, 4)
        } else if rows >= 128 && n >= 128 && n < 1024 {
            (wm, wn) = (4, 2)
        } else {
            (wm, wn) = (2, 4)
        }
        let bm = wm * sgRows, bn = wn * sgColumns
        let tilesM = (rows + bm - 1) / bm, tilesN = (n + bn - 1) / bn
        let (swiz, exactSwiz): (Int, Bool) =
            if tilesM <= 1 || tilesN <= 1 { (0, true) }
            else if tilesM % 4 == 0 { (2, true) }
            else if tilesM % 2 == 0 { (1, true) }
            else if tilesM >= 5 { (2, false) }
            else { (0, true) }
        let clamp = rows < sgRows || n < sgColumns
        return DispatchConfig(
            wm: wm, wn: wn, swiz: swiz, skStep: kStep, exactSwiz: exactSwiz,
            alignM: !clamp && rows % bm == 0, alignN: !clamp && n % bn == 0, clamp: clamp)
    }

    private static func matmulCovered(
        _ x: MLXArray, transposedWeight w: MLXArray, rows: Int, n: Int, k: Int
    ) -> MLXArray {
        let shape = x.shape
        let cfg = selectConfig(rows: rows, n: n)
        let launch = launches.launch(Key(n: n, k: k, rows: rows, dtype: x.dtype, config: cfg)) {
            let bm = cfg.wm * sgRows, bn = cfg.wn * sgColumns
            let threads = 32 * cfg.wm * cfg.wn
            let tilesM = (rows + bm - 1) / bm, tilesN = (n + bn - 1) / bn
            let swizFactor = 1 << cfg.swiz
            return kernel.prepare(
                template: [
                    ("T", x.dtype), ("N", n), ("K", k),
                    ("WM", cfg.wm), ("WN", cfg.wn),
                    ("SWIZ", cfg.swiz), ("EXACT_SWIZ", cfg.exactSwiz),
                    ("ALIGN_M", cfg.alignM), ("ALIGN_N", cfg.alignN),
                    ("SK_STEP", cfg.skStep), ("CLAMP", cfg.clamp),
                ],
                grid: (tilesN * swizFactor * threads, (tilesM + swizFactor - 1) / swizFactor, 1),
                threadGroup: (threads, 1, 1), outputShapes: [[rows, n]], outputDTypes: [x.dtype])
        }
        return launch([x.reshaped(rows, k), w])[0].reshaped(Array(shape.dropLast()) + [n])
    }

    fileprivate struct Key: Hashable {
        let n, k, rows: Int
        let dtype: DType
        let config: DispatchConfig
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        static let capacity = 4096

        fileprivate func launch(_ key: Key, _ make: () -> MLXFast.MLXFastKernel.Launch)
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

    static let kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm", inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
constexpr int SM = 32, SN = 32, BM = WM * SM, BN = WN * SN;
constexpr int BK = (K % 256 == 0) ? 256 : ((K % 128 == 0) ? 128 : ((K % 64 == 0) ? 64 : 32));
constexpr int KB_ITERS = K / BK;
constexpr size_t K8 = size_t(8) * size_t(K), K16 = size_t(16) * size_t(K);
constexpr size_t N8 = size_t(8) * size_t(N), N16 = size_t(16) * size_t(N), N24 = size_t(24) * size_t(N);
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
int ty = int(threadgroup_position_in_grid.y), tx = int(threadgroup_position_in_grid.x);
if constexpr (SWIZ > 0) {
  ty = (ty << SWIZ) + (tx & ((1 << SWIZ) - 1));
  tx = tx >> SWIZ;
  if constexpr (!EXACT_SWIZ) {
    constexpr int tiles_n = (N + BN - 1) / BN;
    const int tiles_m = int((uint(x_shape[0]) + uint(BM - 1)) / uint(BM));
    if (tx >= tiles_n || ty >= tiles_m) return;
  }
}
const int r0 = ty * BM + (int(sg) / WN) * SM;
const int c0 = tx * BN + (int(sg) % WN) * SN;
vec<float, 8> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
if constexpr (!CLAMP) {
  const int M = ALIGN_M ? 0 : int(x_shape[0]);
  const bool active_sg = (ALIGN_M || r0 < M) && (ALIGN_N || c0 < N);
  const int r_eff = ALIGN_M ? r0 : min(r0, M - SM);
  const int c_eff = ALIGN_N ? c0 : min(c0, N - SN);
  const short2 fc0 = dg::coord(lane);
  const device T* a_ptr = x + size_t(r_eff + fc0.y) * size_t(K) + fc0.x;
  const device T* w_ptr = w + size_t(c_eff + fc0.y) * size_t(K) + fc0.x;
  _Pragma("clang loop unroll(disable)")
  for (int kb = 0; kb < KB_ITERS; kb++) {
    if constexpr (KB_ITERS > 1) threadgroup_barrier(mem_flags::mem_none);
    if constexpr (!ALIGN_M || !ALIGN_N) { if (!active_sg) continue; }
    if constexpr (SK_STEP == 16) {
      _Pragma("clang loop unroll(disable)")
      for (int kk = 0; kk < BK; kk += 16) {
        const vec<T, 8> a0 = dg::load16<T, K8>(a_ptr + kk);
        const vec<T, 8> a1 = dg::load16<T, K8>(a_ptr + kk + K16);
        const vec<T, 8> b0 = dg::load16<T, K8>(w_ptr + kk);
        const vec<T, 8> b1 = dg::load16<T, K8>(w_ptr + kk + K16);
        dg::mma<T>(acc00, acc01, a0, b0, b1);
        dg::mma<T>(acc10, acc11, a1, b0, b1);
      }
    } else {
      _Pragma("clang loop unroll(disable)")
      for (int kk = 0; kk < BK; kk += 32) {
        const vec<T, 8> a00 = dg::load16<T, K8>(a_ptr + kk);
        const vec<T, 8> a01 = dg::load16<T, K8>(a_ptr + kk + 16);
        const vec<T, 8> a10 = dg::load16<T, K8>(a_ptr + kk + K16);
        const vec<T, 8> a11 = dg::load16<T, K8>(a_ptr + kk + K16 + 16);
        const vec<T, 8> b00 = dg::load16<T, K8>(w_ptr + kk);
        const vec<T, 8> b01 = dg::load16<T, K8>(w_ptr + kk + 16);
        const vec<T, 8> b10 = dg::load16<T, K8>(w_ptr + kk + K16);
        const vec<T, 8> b11 = dg::load16<T, K8>(w_ptr + kk + K16 + 16);
        dg::mma<T>(acc00, acc01, a00, b00, b10);
        dg::mma<T>(acc00, acc01, a01, b01, b11);
        dg::mma<T>(acc10, acc11, a10, b00, b10);
        dg::mma<T>(acc10, acc11, a11, b01, b11);
      }
    }
    a_ptr += BK;
    w_ptr += BK;
  }
  if constexpr (!ALIGN_M || !ALIGN_N) { if (!active_sg) return; }
  const short2 fc = dg::coord(lane);
  if constexpr (ALIGN_M && ALIGN_N) {
    dg::store_tile<T, N8, N16, N24>(y + size_t(r0 + fc.y) * size_t(N) + c0 + fc.x, acc00, acc01, acc10, acc11);
  } else if constexpr (ALIGN_M && !ALIGN_N && (N % 4 == 0)) {
    device T* yp = y + size_t(r0 + fc.y) * size_t(N) + c_eff + fc.x;
    if (c_eff + fc.x >= c0) dg::store_col<T, N8, N16, N24>(yp, acc00, acc10);
    if (c_eff + 16 + fc.x >= c0) dg::store_col<T, N8, N16, N24>(yp + 16, acc01, acc11);
  } else if ((ALIGN_M || r_eff == r0) && (ALIGN_N || c_eff == c0) && (N % 4 == 0)) {
    dg::store_tile<T, N8, N16, N24>(y + size_t(r0 + fc.y) * size_t(N) + c0 + fc.x, acc00, acc01, acc10, acc11);
  } else {
    const int rb0 = r_eff + fc.y, cb0 = c_eff + fc.x;
    dg::store_checked<T, N>(y, rb0, r0, M, cb0, c0, acc00);
    dg::store_checked<T, N>(y, rb0, r0, M, cb0 + 16, c0, acc01);
    dg::store_checked<T, N>(y, rb0 + 16, r0, M, cb0, c0, acc10);
    dg::store_checked<T, N>(y, rb0 + 16, r0, M, cb0 + 16, c0, acc11);
  }
} else {
  const int M = int(x_shape[0]);
  const bool active_sg = (r0 < M && c0 < N);
  const short2 fc = dg::coord(lane);
  const int r_base = min(r0, M - 1), c_base = min(c0, N - 1);
  const device T* a_ptr = x + size_t(r_base) * size_t(K) + fc.x;
  const device T* w_ptr = w + size_t(c_base) * size_t(K) + fc.x;
  const uint ao0 = uint(min(r0 + fc.y, M - 1) - r_base) * uint(K);
  const uint ao1 = uint(min(r0 + fc.y + 8, M - 1) - r_base) * uint(K);
  const uint ao2 = uint(min(r0 + fc.y + 16, M - 1) - r_base) * uint(K);
  const uint ao3 = uint(min(r0 + fc.y + 24, M - 1) - r_base) * uint(K);
  const uint wo0 = uint(min(c0 + fc.y, N - 1) - c_base) * uint(K);
  const uint wo1 = uint(min(c0 + fc.y + 8, N - 1) - c_base) * uint(K);
  const uint wo2 = uint(min(c0 + fc.y + 16, N - 1) - c_base) * uint(K);
  const uint wo3 = uint(min(c0 + fc.y + 24, N - 1) - c_base) * uint(K);
  _Pragma("clang loop unroll(disable)")
  for (int kb = 0; kb < KB_ITERS; kb++) {
    if constexpr (KB_ITERS > 1) threadgroup_barrier(mem_flags::mem_none);
    if (!active_sg) continue;
    _Pragma("clang loop unroll(disable)")
    for (int kk = 0; kk < BK; kk += 32) {
      const vec<T, 8> a00 = dg::load16_off<T>(a_ptr + kk, ao0, ao1);
      const vec<T, 8> a01 = dg::load16_off<T>(a_ptr + kk + 16, ao0, ao1);
      const vec<T, 8> a10 = dg::load16_off<T>(a_ptr + kk, ao2, ao3);
      const vec<T, 8> a11 = dg::load16_off<T>(a_ptr + kk + 16, ao2, ao3);
      const vec<T, 8> b00 = dg::load16_off<T>(w_ptr + kk, wo0, wo1);
      const vec<T, 8> b01 = dg::load16_off<T>(w_ptr + kk + 16, wo0, wo1);
      const vec<T, 8> b10 = dg::load16_off<T>(w_ptr + kk, wo2, wo3);
      const vec<T, 8> b11 = dg::load16_off<T>(w_ptr + kk + 16, wo2, wo3);
      dg::mma<T>(acc00, acc01, a00, b00, b10);
      dg::mma<T>(acc00, acc01, a01, b01, b11);
      dg::mma<T>(acc10, acc11, a10, b00, b10);
      dg::mma<T>(acc10, acc11, a11, b01, b11);
    }
    a_ptr += BK;
    w_ptr += BK;
  }
  if (!active_sg) return;
  const int rb0 = r0 + fc.y, cb0 = c0 + fc.x;
  dg::store_checked<T, N>(y, rb0, r0, M, cb0, c0, acc00);
  dg::store_checked<T, N>(y, rb0, r0, M, cb0 + 16, c0, acc01);
  dg::store_checked<T, N>(y, rb0 + 16, r0, M, cb0, c0, acc10);
  dg::store_checked<T, N>(y, rb0 + 16, r0, M, cb0 + 16, c0, acc11);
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
  return short2(short(((qid & 2) | short(lane & 1)) * 4), (qid & 4) | short((lane >> 1) & 3));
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
template <typename T, size_t ROW8>
inline vec<T, 8> load16(const device T* p) {
  const vec<T, 4> v0 = *(const device vec<T, 4>*)(p);
  const vec<T, 4> v1 = *(const device vec<T, 4>*)(p + ROW8);
  return vec<T, 8>(v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]);
}
template <typename T>
inline vec<T, 8> load16_off(const device T* base, uint o0, uint o1) {
  const vec<T, 4> v0 = *(const device vec<T, 4>*)(base + o0);
  const vec<T, 4> v1 = *(const device vec<T, 4>*)(base + o1);
  return vec<T, 8>(v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]);
}
template <typename T>
inline void store4(device T* p, float a, float b, float c, float d) {
  *(device vec<T, 4>*)p = vec<T, 4>(T(a), T(b), T(c), T(d));
}
template <typename T, size_t N8, size_t N16, size_t N24>
inline void store_col(device T* yp, vec<float, 8> a0, vec<float, 8> a1) {
  store4(yp,       a0[0], a0[1], a0[2], a0[3]);
  store4(yp + N8,  a0[4], a0[5], a0[6], a0[7]);
  store4(yp + N16, a1[0], a1[1], a1[2], a1[3]);
  store4(yp + N24, a1[4], a1[5], a1[6], a1[7]);
}
template <typename T, size_t N8, size_t N16, size_t N24>
inline void store_tile(device T* yp, vec<float, 8> a00, vec<float, 8> a01, vec<float, 8> a10, vec<float, 8> a11) {
  store_col<T, N8, N16, N24>(yp, a00, a10);
  store_col<T, N8, N16, N24>(yp + 16, a01, a11);
}
template <typename T, int N>
inline void store_half(device T* yrow, int col, int cmin, float a, float b, float c, float d) {
  if constexpr (N % 4 == 0) {
    if (col >= cmin && col + 3 < N) { store4(yrow + col, a, b, c, d); return; }
  }
  if (col + 0 >= cmin && col + 0 < N) yrow[col + 0] = T(a);
  if (col + 1 >= cmin && col + 1 < N) yrow[col + 1] = T(b);
  if (col + 2 >= cmin && col + 2 < N) yrow[col + 2] = T(c);
  if (col + 3 >= cmin && col + 3 < N) yrow[col + 3] = T(d);
}
template <typename T, int N>
inline void store_checked(device T* y, int r_base, int rmin, int M, int c_base, int cmin, vec<float, 8> v) {
  if (r_base >= rmin && r_base < M) store_half<T, N>(y + size_t(r_base) * size_t(N), c_base, cmin, v[0], v[1], v[2], v[3]);
  const int r2 = r_base + 8;
  if (r2 >= rmin && r2 < M) store_half<T, N>(y + size_t(r2) * size_t(N), c_base, cmin, v[4], v[5], v[6], v[7]);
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
