// Inkling 2 layer stages between the matmuls as single kernels.
// Reference: transformers PR 51050 `modeling_inkling2_loop.py` (Apache-2.0).
import Foundation
import MLX
import MLXNN

/// Chains of a layer application that are not matmuls, one kernel each: the
/// post-attention and post-MLP short convolutions with the residual add (and
/// cast) that follows them, and a message gate's FP32 products with their
/// tail. Each replaces casts, concatenates and compiled elementwise kernels
/// that pass over `[tokens, hidden]` arrays several times.
///
/// Bit-identical to those chains: the kernels perform the same FP32
/// operations on the same operands in the same order and round to the model
/// dtype where the chains do. The gate products keep the fold of
/// `Inkling2ExactFP32` (from zero, one `fma` per term, k ascending).
enum Inkling2StageFusion {
    static func envFlag(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }

    /// `DARKBLOOM_INKLING2_STAGE_FUSION=0` keeps the chains.
    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_STAGE_FUSION")
    /// `DARKBLOOM_INKLING2_CONV_PREFILL_STREAM=0` keeps `convolutionKernel`.
    static let convPrefillStreamEnabled: Bool = envFlag("DARKBLOOM_INKLING2_CONV_PREFILL_STREAM")
    /// `DARKBLOOM_INKLING2_RMSNORM_CAST_FUSE=0` keeps `norm(x).asType(dtype)`.
    static let rmsNormCastFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_RMSNORM_CAST_FUSE")

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// Off with the plain op-by-op graphs (`DARKBLOOM_INKLING2_FUSED=0`).
    static var active: Bool { (override ?? enabled) && Inkling2Fused.active }

    static let floatTypes: Set<DType> = [.bfloat16, .float16, .float32]

    /// What follows the convolution output `y` (in the input's dtype).
    enum Tail {
        /// `y.asType(.float32)`.
        case widened
        /// `other.asType(.float32) + y.asType(.float32)`, FP32.
        case added(MLXArray)
        /// `(residual + y.asType(.float32)).asType(dtype)`; `residual` FP32.
        case residual(MLXArray, DType)
    }

    /// `module(x, state:)` then `tail`, for `x` `[B, L, C]`: the tail's output
    /// `[B, L, C]` and the next state `[B, kernel - 1, C]`, which is stored as
    /// the layer stores it. Nil, with nothing stored, when not covered.
    static func convolution(
        _ module: Inkling2ShortConvolution, _ x: MLXArray, tail: Tail, slot: Int,
        kind: Inkling2ConvKind, state: Inkling2StepState
    ) -> (output: MLXArray, next: MLXArray)? {
        guard active, x.ndim == 3, floatTypes.contains(x.dtype) else { return nil }
        let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
        let kernel = module.kernel
        guard kernel >= 2, b * l > 0, module.weight.size == c * kernel else { return nil }

        let other: MLXArray
        let outputType: DType
        let tailCode: Int
        switch tail {
        case .widened:
            (other, outputType, tailCode) = (constants.floats, .float32, 0)
        case .added(let value):
            guard value.shape == x.shape, floatTypes.contains(value.dtype) else { return nil }
            (other, outputType, tailCode) = (value, .float32, 1)
        case .residual(let value, let dtype):
            guard value.shape == x.shape, value.dtype == .float32, floatTypes.contains(dtype)
            else { return nil }
            (other, outputType, tailCode) = (value, dtype, 2)
        }

        let stored = state.convState(slot: slot, kind)
        let previous = stored ?? MLXArray.zeros([b, kernel - 1, c], dtype: x.dtype)
        guard previous.shape == [b, kernel - 1, c], previous.dtype == x.dtype else { return nil }

        let taps = module.weight.reshaped(c, kernel).asType(.float32)
        let baseTpl: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
            ("TAIL", tailCode), ("DIV", bits(sqrt(Float(kernel + 1)))),
        ]
        if convPrefillStreamEnabled, l >= 16, c >= 8, c % 4 == 0, kernel <= 8 {
            let bt = 32
            let chunks = (l + bt - 1) / bt
            let key = Key(kind: 3, types: [x.dtype, other.dtype, outputType], values: [kernel, b, l, c, tailCode])
            let launch = launches.launch(key) {
                convolutionPrefillKernel.prepare(
                    template: baseTpl + [("BT", bt)],
                    grid: (((c / 4) + 63) / 64 * 64, chunks * b, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]], outputDTypes: [outputType, x.dtype])
            }
            let out = launch([x, previous, taps, other])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }
        let tpt = l >= 16 ? 16 : 1
        let strips = (l + tpt - 1) / tpt
        let key = Key(kind: 0, types: [x.dtype, other.dtype, outputType], values: [kernel, b, l, c, tailCode])
        let launch = launches.launch(key) {
            convolutionKernel.prepare(
                template: baseTpl + [("TPT", tpt)],
                grid: (((c + 3) / 4 + 63) / 64 * 64, (b * strips + 3) / 4 * 4, 1),
                threadGroup: (64, 4, 1), outputShapes: [[b, l, c], [b, kernel - 1, c]],
                outputDTypes: [outputType, x.dtype])
        }
        let out = launch([x, previous, taps, other])
        state.setConvState(slot: slot, kind, out[1], input: x)
        return (out[0], out[1])
    }

    /// Single-pass `norm(x).asType(dtype)` matching MLX's `row_reduce` tree, or compiled cast.
    static func rmsNormCast(_ norm: Inkling2RMSNorm, _ x: MLXArray, dtype: DType) -> MLXArray {
        guard active, rmsNormCastFuseEnabled else { return norm(x).asType(dtype) }
        let w = norm.weight
        if x.ndim == 3, x.strides[2] == 1, w.ndim == 1, w.strides[0] == 1,
            floatTypes.contains(x.dtype), floatTypes.contains(w.dtype), floatTypes.contains(dtype)
        {
            let (b, l, c) = (x.dim(0), x.dim(1), x.dim(2))
            if b * l > 0, c > 1024, c <= 4096, c % 128 == 0, w.dim(0) == c {
                let (tg, epsB, invB) = (c / 4, bits(norm.eps), bits(Float(1.0 / Double(c))))
                let key = Key(kind: 4, types: [x.dtype, w.dtype, dtype], values: [b, l, c, epsB])
                let launch = launches.launch(key) {
                    rmsNormCastKernel.prepare(
                        template: [("T", x.dtype), ("W", w.dtype), ("Y", dtype), ("C", c), ("INV_C", invB), ("EPS", epsB)],
                        grid: (tg, b * l, 1), threadGroup: (tg, 1, 1),
                        outputShapes: [[b, l, c]], outputDTypes: [dtype])
                }
                return launch([x, w])[0]
            }
        }
        guard dtype != .float32 else { return norm(x) }
        let eps = norm.eps
        return Inkling2Fused.call("wnorm-cast:\(eps):\(dtype)", shapeless: true, [x, w]) { a in
            [(a[1].asType(.float32) * Inkling2Math.plainUnweightedRMSNorm(a[0], eps: eps)).asType(dtype)]
        }[0]
    }

    /// `(attended.f32 * sigmoid(gate.f32)).asType(attended.dtype)` for 3D
    /// inputs with unit inner stride (e.g. strided concatenated `gate` slices).
    static func outputGate(_ attended: MLXArray, gate: MLXArray) -> MLXArray? {
        guard active, attended.ndim == 3, gate.ndim == 3, attended.shape == gate.shape,
            attended.dtype == gate.dtype, floatTypes.contains(attended.dtype),
            attended.strides[2] == 1, gate.strides[2] == 1, attended.size > 0
        else { return nil }
        let (b, l, c) = (attended.dim(0), attended.dim(1), attended.dim(2))
        let key = Key(kind: 2, types: [attended.dtype], values: [b, l, c])
        let launch = launches.launch(key) {
            outputGateKernel.prepare(
                template: [("T", attended.dtype)],
                grid: (((c + 255) / 256) * 64, ((b * l + 3) / 4) * 4, 1),
                threadGroup: (64, 4, 1),
                outputShapes: [[b, l, c]], outputDTypes: [attended.dtype])
        }
        return launch([attended, gate])[0]
    }

    /// A message gate after its rank-`r` input `g`: the FP32 products with
    /// `fused` = `[forget; gain]` (`[2 * hidden, r]`, FP32 or exact BF16), then
    /// `(1 - tanh(f)) * h + tanh(g) * m`. `g` `[..., r]`, `h` and `m`
    /// `[..., hidden]`, all FP32. Returns `h`'s shape in FP32, or nil when the
    /// chain would not take `Inkling2ExactFP32`'s kernel and the compiled tail.
    static func messageGate(_ g: MLXArray, fused: MLXArray, h: MLXArray, m: MLXArray)
        -> MLXArray?
    {
        guard active, !Inkling2RowExact.active, Inkling2ExactFP32.active, fused.ndim == 2,
            g.dtype == .float32, (fused.dtype == .float32 || fused.dtype == .bfloat16),
            h.dtype == .float32, m.dtype == .float32, h.shape == m.shape
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        guard fused.dim(0) == 2 * hidden, fused.dim(0) >= 16, h.dim(-1) == hidden,
            g.dim(-1) == rank, rank > 0, rows > 0, g.size == rows * rank
        else { return nil }
        let weight = Inkling2ExactFP32.exactWeight(fused)
        let key = Key(kind: 1, types: [weight.dtype], values: [rows, hidden, rank])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                template: [("WT", weight.dtype)],
                grid: (((hidden + 63) / 64) * 16, ((rows + 63) / 64) * 16, 1),
                threadGroup: (16, 16, 1), outputShapes: [[rows, hidden]],
                outputDTypes: [.float32])
        }
        func view2D(_ a: MLXArray, cols: Int) -> MLXArray {
            if a.ndim == 2 { return a }
            if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
            return a.reshaped(rows, cols)
        }
        let y = launch([
            view2D(g, cols: rank), weight, view2D(h, cols: hidden), view2D(m, cols: hidden),
        ])[0]
        return y.reshaped(h.shape)
    }

    static func bits(_ value: Float) -> Int { Int(Int32(bitPattern: value.bitPattern)) }

    // MARK: - Launches

    struct Key: Hashable {
        let kind: Int
        let types: [DType]
        let values: [Int]
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
        /// Chunk lengths vary; start over rather than keep every one.
        static let capacity = 1024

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

    final class Constants: @unchecked Sendable {
        // Eight elements: smaller inputs bind in the constant address space.
        let floats: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8))
            eval(a)
            return a
        }()
    }

    static let constants = Constants()

    // MARK: - Kernels

    /// Static short convolution of `prev ++ x` (taps `[C, K]`) rounded to `T`,
    /// then tail (0: FP32, 1: `float(other)+v`, 2: `(other+v) as Y`). Slides a
    /// K-token register window over `TPT` tokens x 4 channels.
    static let convolutionKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
#pragma clang fp contract(off)
const int L = x_shape[1], C = x_shape[2], strips = (L + TPT - 1) / TPT;
const int sy = int(thread_position_in_grid.y), c0 = int(thread_position_in_grid.x) * 4;
if (sy >= x_shape[0] * strips || c0 >= C) return;
const int b = sy / strips, t0 = (sy - b * strips) * TPT, t1 = min(L, t0 + TPT);
const int64_t xb = int64_t(b) * x_strides[0], xs1 = x_strides[1], xs2 = x_strides[2];
const int64_t pb = int64_t(b) * prev_strides[0], ps1 = prev_strides[1], ps2 = prev_strides[2];
const int64_t ob = TAIL ? int64_t(b) * other_strides[0] : 0;
const int64_t os1 = TAIL ? other_strides[1] : 0, os2 = TAIL ? other_strides[2] : 0;
const float div = as_type<float>(DIV);
float tap[4][K];
T win[4][K];
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
    const int c = c0 + i;
    if (c < C) {
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < K; ++j) tap[i][j] = taps[c * taps_strides[0] + j * taps_strides[1]];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < K - 1; ++j) {
            const int r = t0 + j;
            win[i][j] = r < K - 1 ? prev[pb + r * ps1 + c * ps2]
                : x[xb + int64_t(r - (K - 1)) * xs1 + c * xs2];
        }
    }
}
for (int t = t0; t < t1; ++t) {
    const int64_t xt = xb + int64_t(t) * xs1, ot = ob + int64_t(t) * os1, yt = (int64_t(b) * L + t) * C;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const int c = c0 + i;
        if (c < C) {
            const T cur = x[xt + c * xs2];
            win[i][K - 1] = cur;
            float acc = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < K; ++j) {
                const float term = static_cast<float>(win[i][j]) * tap[i][j];
                acc = j == 0 ? term : acc + term;
            }
            float value = static_cast<float>(static_cast<T>((acc + static_cast<float>(cur)) / div));
            if (TAIL != 0) value = static_cast<float>(other[ot + c * os2]) + value;
            y[yt + c] = static_cast<Y>(value);
            if (t == L - 1) {
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < K - 1; ++r) next[(int64_t(b) * (K - 1) + r) * C + c] = win[i][r + 1];
            }
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < K - 1; ++j) win[i][j] = win[i][j + 1];
        }
    }
}
"""#,
        ensureRowContiguous: false)

    /// Streaming prefill short conv (`L >= 16, C >= 8, C % 4 == 0, K <= 8`, bit-identical).
    static let convolutionPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution_prefill",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
#pragma clang fp contract(off)
const int B = x_shape[0], L = x_shape[1], C = x_shape[2], c0 = int(thread_position_in_grid.x) * 4;
if (c0 >= C) return;
const int chunks = (L + BT - 1) / BT, cy = int(threadgroup_position_in_grid.y);
const int b = cy / chunks, chunk = cy - b * chunks;
if (b >= B) return;
const int t0 = chunk * BT, tEnd = min(L, t0 + BT);
constexpr int HM = K - 1;
const float div = as_type<float>(DIV);
float4 tap[K];
if constexpr (K == 4) {
    const float4 t0v = *(const device float4*)(taps + (c0 + 0) * 4), t1v = *(const device float4*)(taps + (c0 + 1) * 4);
    const float4 t2v = *(const device float4*)(taps + (c0 + 2) * 4), t3v = *(const device float4*)(taps + (c0 + 3) * 4);
    tap[0] = float4(t0v.x, t1v.x, t2v.x, t3v.x); tap[1] = float4(t0v.y, t1v.y, t2v.y, t3v.y);
    tap[2] = float4(t0v.z, t1v.z, t2v.z, t3v.z); tap[3] = float4(t0v.w, t1v.w, t2v.w, t3v.w);
} else {
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < K; ++j) tap[j] = float4(taps[(c0+0)*K+j], taps[(c0+1)*K+j], taps[(c0+2)*K+j], taps[(c0+3)*K+j]);
}
float4 win[HM];
_Pragma("clang loop unroll(full)")
for (int h = 0; h < HM; ++h) {
    const int r = t0 + h;
    const vec<T, 4> pv = r < HM ? *(const device vec<T, 4>*)(prev + size_t(b * HM + r) * C + c0)
        : *(const device vec<T, 4>*)(x + size_t(b * L + (r - HM)) * C + c0);
    win[h] = float4(float(pv[0]), float(pv[1]), float(pv[2]), float(pv[3]));
}
for (int t = t0; t < tEnd; ++t) {
    const size_t off = size_t(b * L + t) * C + c0;
    const vec<T, 4> xv = *(const device vec<T, 4>*)(x + off);
    const float4 cur = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
    float4 acc = win[0] * tap[0];
    _Pragma("clang loop unroll(full)")
    for (int j = 1; j < HM; ++j) acc = acc + (win[j] * tap[j]);
    acc = acc + (cur * tap[HM]);
    const float4 cv = (acc + cur) / div;
    float4 val = float4(float(static_cast<T>(cv.x)), float(static_cast<T>(cv.y)), float(static_cast<T>(cv.z)), float(static_cast<T>(cv.w)));
    if constexpr (TAIL != 0) {
        const vec<O, 4> ov = *(const device vec<O, 4>*)(other + off);
        val = float4(float(ov[0]), float(ov[1]), float(ov[2]), float(ov[3])) + val;
    }
    *(device vec<Y, 4>*)(y + off) = vec<Y, 4>(static_cast<Y>(val.x), static_cast<Y>(val.y), static_cast<Y>(val.z), static_cast<Y>(val.w));
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < HM - 1; ++j) win[j] = win[j + 1];
    win[HM - 1] = cur;
}
if (tEnd == L) {
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < HM; ++r) *(device vec<T, 4>*)(next + size_t(b * HM + r) * C + c0) =
        vec<T, 4>(static_cast<T>(win[r].x), static_cast<T>(win[r].y), static_cast<T>(win[r].z), static_cast<T>(win[r].w));
}
"""#,
        ensureRowContiguous: true)

    /// Single-pass weighted RMSNorm + cast matching MLX's `row_reduce` tree bit-for-bit.
    static let rmsNormCastKernel = MLXFast.metalKernel(
        name: "inkling2_stage_rmsnorm_cast",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
const int L = x_shape[1], row = int(threadgroup_position_in_grid.y);
if (row >= x_shape[0] * L) return;
const int b = row / L, t = row - b * L, c0 = int(thread_index_in_threadgroup) * 4;
const device T* xp = x + int64_t(b) * x_strides[0] + int64_t(t) * x_strides[1] + c0;
const float v0 = float(xp[0]), v1 = float(xp[1]), v2 = float(xp[2]), v3 = float(xp[3]);
float total = 0.0f;
total = (v0 * v0) + total; total = (v1 * v1) + total; total = (v2 * v2) + total; total = (v3 * v3) + total;
total = simd_sum(total);
threadgroup float sh[32];
if (thread_index_in_simdgroup == 0) sh[simdgroup_index_in_threadgroup] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    const float red = simd_sum(thread_index_in_simdgroup < simdgroups_per_threadgroup ? sh[thread_index_in_simdgroup] : 0.0f);
    if (thread_index_in_simdgroup == 0) sh[0] = red;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = metal::precise::rsqrt(sh[0] * as_type<float>(INV_C) + as_type<float>(EPS));
const device W* wp = w + c0;
*(device vec<Y, 4>*)(y + size_t(row) * C + c0) = vec<Y, 4>(
    static_cast<Y>(float(wp[0]) * (v0 * inv)), static_cast<Y>(float(wp[1]) * (v1 * inv)),
    static_cast<Y>(float(wp[2]) * (v2 * inv)), static_cast<Y>(float(wp[3]) * (v3 * inv)));
"""#,
        ensureRowContiguous: false)

    /// `Inkling2ExactFP32`'s tile with padded TG arrays and coalesced 16-stride
    /// output mapping, then MLX's `tanh` tail.
    static let messageGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate", inputNames: ["x", "w", "h", "m"],
        outputNames: ["y"],
        source: #"""
constexpr int BM = 64, BN = 64, BK = 16;
threadgroup float xs[BK][BM + 1], wf[BK][BN + 1], wg[BK][BN + 1];
const int M = x_shape[0], K = x_shape[1], N = w_shape[0] / 2;
const int tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
const int tid = ty * 16 + tx, m0 = threadgroup_position_in_grid.y * BM, n0 = threadgroup_position_in_grid.x * BN;
float af[4][4], ag[4][4];
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) af[i][j] = ag[i][j] = 0.0f;
const int64_t xs0 = x_strides[0], xs1 = x_strides[1], ws0 = w_strides[0], ws1 = w_strides[1];
for (int k0 = 0; k0 < K; k0 += BK) {
    _Pragma("clang loop unroll(full)")
    for (int e = tid; e < BM * BK; e += 256) {
        const int r = e / BK, c = e % BK, gm = m0 + r, gk = k0 + c;
        xs[c][r] = (gm < M && gk < K) ? x[int64_t(gm) * xs0 + int64_t(gk) * xs1] : 0.0f;
    }
    _Pragma("clang loop unroll(full)")
    for (int e = tid; e < BN * BK; e += 256) {
        const int r = e / BK, c = e % BK, gn = n0 + r, gk = k0 + c;
        const bool ok = gn < N && gk < K;
        wf[c][r] = ok ? static_cast<float>(w[int64_t(gn) * ws0 + int64_t(gk) * ws1]) : 0.0f;
        wg[c][r] = ok ? static_cast<float>(w[int64_t(N + gn) * ws0 + int64_t(gk) * ws1]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kmax = min(BK, K - k0);
    _Pragma("clang loop unroll_count(4)")
    for (int kk = 0; kk < kmax; ++kk) {
        float a[4], bf[4], bg[4];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) { a[i] = xs[kk][ty + i * 16]; bf[i] = wf[kk][tx + i * 16]; bg[i] = wg[kk][tx + i * 16]; }
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            af[i][j] = fma(a[i], bf[j], af[i][j]); ag[i][j] = fma(a[i], bg[j], ag[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const int64_t hs0 = h_strides[0], hs1 = h_strides[1], ms0 = m_strides[0], ms1 = m_strides[1];
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
    const int gm = m0 + ty + i * 16;
    if (gm < M) {
        const int64_t hb = int64_t(gm) * hs0, mb = int64_t(gm) * ms0;
        const size_t yb = size_t(gm) * N;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx + j * 16;
            if (gn < N) {
                const float left = (1.0f - metal::precise::tanh(af[i][j])) * h[hb + int64_t(gn) * hs1];
                const float right = metal::precise::tanh(ag[i][j]) * m[mb + int64_t(gn) * ms1];
                y[yb + gn] = left + right;
            }
        }
    }
}
"""#,
        ensureRowContiguous: false)

    /// Coalesced output gate with exact MLX `Sigmoid` bits for strided `g`.
    static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_output_gate", inputNames: ["a", "g"], outputNames: ["y"],
        source: #"""
const int L = a_shape[1], C = a_shape[2], token = int(thread_position_in_grid.y);
if (token >= a_shape[0] * L) return;
const int b = token / L, t = token - b * L;
const int64_t ab = int64_t(b) * a_strides[0] + int64_t(t) * a_strides[1];
const int64_t gb = int64_t(b) * g_strides[0] + int64_t(t) * g_strides[1];
const int64_t yb = int64_t(token) * C;
const int c0 = int(threadgroup_position_in_grid.x) * 256 + int(thread_position_in_threadgroup.x);
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
    const int c = c0 + i * 64;
    if (c < C) {
        const float gv = static_cast<float>(g[gb + c]);
        const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
        y[yb + c] = static_cast<T>(static_cast<float>(a[ab + c]) * (gv < 0.0f ? s : 1.0f - s));
    }
}
"""#,
        ensureRowContiguous: false)
}
