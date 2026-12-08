// Derived from submission 47802376-caf1-4f2f-8990-b7e68548894b's Inkling2StageFusion.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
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
                let (epsB, invB) = (bits(norm.eps), bits(Float(1.0 / Double(c))))
                let key = Key(kind: 4, types: [x.dtype, w.dtype, dtype], values: [b, l, c, epsB])
                let launch = launches.launch(key) {
                    rmsNormCastKernel.prepare(
                        template: [("T", x.dtype), ("W", w.dtype), ("Y", dtype), ("C", c), ("INV_C", invB), ("EPS", epsB)],
                        grid: (256, b * l, 1), threadGroup: (256, 1, 1),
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
                grid: (((c + 511) / 512) * 64, ((b * l + 3) / 4) * 4, 1),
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
                grid: (((hidden + 63) / 64) * 16, ((rows + 31) / 32) * 16, 1),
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

    /// `DARKBLOOM_INKLING2_MGATE_NORM_FUSE=0` keeps separate messageGate + rmsNormCast.
    static let mgateNormFuseEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MGATE_NORM_FUSE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    static let mgateNormBM: Int = {
        let v = Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MGATE_NORM_BM"] ?? "") ?? 4
        return [2, 4, 6, 8].contains(v) ? v : 4
    }()

    /// Fused `messageGate + rmsNormCast` for loop-pass prefill gates: eliminates the
    /// `[rows, hidden]` FP32 intermediate write+read and merges 2 dispatches into 1 (`0-ULP` exact).
    static func messageGateNormCast(
        _ g: MLXArray, fused: MLXArray, h: MLXArray, m: MLXArray,
        norm: Inkling2RMSNorm, dtype: DType
    ) -> MLXArray? {
        guard active, rmsNormCastFuseEnabled, mgateNormFuseEnabled,
            !Inkling2RowExact.active, Inkling2ExactFP32.active, fused.ndim == 2,
            g.dtype == .float32, (fused.dtype == .float32 || fused.dtype == .bfloat16),
            h.dtype == .float32, m.dtype == .float32, h.shape == m.shape
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        let nw = norm.weight
        guard fused.dim(0) == 2 * hidden, h.dim(-1) == hidden, g.dim(-1) == rank,
            rank > 0, rank <= 128, rows > 0, g.size == rows * rank,
            hidden > 1024, hidden <= 4096, hidden % 128 == 0,
            nw.ndim == 1, nw.strides[0] == 1, nw.dim(0) == hidden,
            floatTypes.contains(nw.dtype), floatTypes.contains(dtype)
        else { return nil }
        let weight = Inkling2ExactFP32.exactWeight(fused)
        let ng = hidden / 128
        let simds = ng <= 16 ? ng : (ng % 2 == 0 ? ng / 2 : 8)
        let bm = min(mgateNormBM, simds)
        let epsB = bits(norm.eps)
        let invB = bits(Float(1.0 / Double(hidden)))
        let key = Key(
            kind: 5, types: [weight.dtype, nw.dtype, dtype],
            values: [rows, hidden, rank, epsB, bm, simds])
        let launch = launches.launch(key) {
            messageGateNormCastKernel.prepare(
                template: [
                    ("WT", weight.dtype), ("W", nw.dtype), ("Y", dtype),
                    ("C", hidden), ("K", rank), ("BM", bm), ("SIMDS", simds),
                    ("INV_C", invB), ("EPS", epsB),
                ],
                grid: (simds * 32, (rows + bm - 1) / bm, 1),
                threadGroup: (simds * 32, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [dtype])
        }
        func view2D(_ a: MLXArray, cols: Int) -> MLXArray {
            if a.ndim == 2 { return a }
            if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
            return a.reshaped(rows, cols)
        }
        let y = launch([
            view2D(g, cols: rank), weight, view2D(h, cols: hidden), view2D(m, cols: hidden), nw,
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

    /// Single-pass power-of-2 (`tg = 256`) vectorized weighted RMSNorm + cast
    /// matching MLX's 128-element `row_reduce` tree bit-for-bit.
    static let rmsNormCastKernel = MLXFast.metalKernel(
        name: "inkling2_stage_rmsnorm_cast",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
const int L = x_shape[1], row = int(threadgroup_position_in_grid.y);
if (row >= x_shape[0] * L) return;
constexpr int NG = C / 128, SIMDS = 8, ITERS = (NG + SIMDS - 1) / SIMDS;
const int b = row / L, t = row - b * L;
const int lane = int(thread_index_in_simdgroup), simd = int(simdgroup_index_in_threadgroup);
const int64_t xOff = int64_t(b) * x_strides[0] + int64_t(t) * x_strides[1];
const bool vecX = ((xOff & 3) == 0) && ((reinterpret_cast<ulong>(x) & (sizeof(vec<T, 4>) - 1ul)) == 0ul);
const bool vecW = (reinterpret_cast<ulong>(w) & (sizeof(vec<W, 4>) - 1ul)) == 0ul;
const bool vecY = (reinterpret_cast<ulong>(y) & (sizeof(vec<Y, 4>) - 1ul)) == 0ul;
threadgroup float sh[32];
float4 xv[ITERS];
_Pragma("clang loop unroll(full)")
for (int it = 0; it < ITERS; ++it) {
    const int g = simd + it * SIMDS;
    if (g < NG) {
        const int c0 = g * 128 + lane * 4;
        float4 v;
        if (vecX) {
            const vec<T, 4> tv = *(const device vec<T, 4>*)(x + xOff + c0);
            v = float4(float(tv[0]), float(tv[1]), float(tv[2]), float(tv[3]));
        } else {
            const device T* xp = x + xOff + c0;
            v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
        }
        xv[it] = v;
        float total = 0.0f;
        total = (v.x * v.x) + total; total = (v.y * v.y) + total;
        total = (v.z * v.z) + total; total = (v.w * v.w) + total;
        total = simd_sum(total);
        if (lane == 0) sh[g] = total;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd == 0) {
    const float red = simd_sum(lane < NG ? sh[lane] : 0.0f);
    if (lane == 0) sh[0] = red;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = metal::precise::rsqrt(sh[0] * as_type<float>(INV_C) + as_type<float>(EPS));
const size_t yBase = size_t(row) * C;
_Pragma("clang loop unroll(full)")
for (int it = 0; it < ITERS; ++it) {
    const int g = simd + it * SIMDS;
    if (g < NG) {
        const int c0 = g * 128 + lane * 4;
        const float4 v = xv[it];
        float4 wv;
        if (vecW) {
            const vec<W, 4> wt = *(const device vec<W, 4>*)(w + c0);
            wv = float4(float(wt[0]), float(wt[1]), float(wt[2]), float(wt[3]));
        } else {
            const device W* wp = w + c0;
            wv = float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3]));
        }
        const vec<Y, 4> ov = vec<Y, 4>(
            static_cast<Y>(wv.x * (v.x * inv)), static_cast<Y>(wv.y * (v.y * inv)),
            static_cast<Y>(wv.z * (v.z * inv)), static_cast<Y>(wv.w * (v.w * inv)));
        if (vecY) {
            *(device vec<Y, 4>*)(y + yBase + c0) = ov;
        } else {
            device Y* yp = y + yBase + c0;
            yp[0] = ov[0]; yp[1] = ov[1]; yp[2] = ov[2]; yp[3] = ov[3];
        }
    }
}
"""#,
        ensureRowContiguous: false)

    /// Low-GPR (<= 61 GPR) BM=32xBN=64 message-gate matmul + exact MLX `tanh` tail.
    /// Keeps `wf`/`wg` in `WT` (BK=32 for BF16 = 2 barriers for K=64) with vectorized loads/stores.
    static let messageGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate", inputNames: ["x", "w", "h", "m"],
        outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
constexpr int BM = 32, BN = 64, BK = sizeof(WT) == 2 ? 32 : 16;
constexpr int WPAD = sizeof(WT) == 2 ? 4 : 1;
threadgroup float xs[BK][BM + 1];
threadgroup WT wf[BK][BN + WPAD], wg[BK][BN + WPAD];
const int M = x_shape[0], K = x_shape[1], N = w_shape[0] / 2;
const int tx = int(thread_position_in_threadgroup.x), ty = int(thread_position_in_threadgroup.y);
const int tid = ty * 16 + tx, m0 = int(threadgroup_position_in_grid.y) * BM, n0 = int(threadgroup_position_in_grid.x) * BN;
float af[2][4], ag[2][4];
_Pragma("clang loop unroll(full)") for (int i = 0; i < 2; ++i)
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) af[i][j] = ag[i][j] = 0.0f;
const int64_t xs0 = x_strides[0], xs1 = x_strides[1], ws0 = w_strides[0], ws1 = w_strides[1];
const bool xFast = (xs1 == 1) && ((xs0 & 3) == 0) && ((reinterpret_cast<ulong>(x) & 15ul) == 0ul);
const bool wFast = (ws1 == 1) && ((ws0 & 3) == 0) && ((reinterpret_cast<ulong>(w) & (sizeof(vec<WT, 4>) - 1ul)) == 0ul);
for (int k0 = 0; k0 < K; k0 += BK) {
    if (xFast) {
        constexpr int NX4 = BM * (BK / 4);
        if (NX4 == 256 || tid < NX4) {
            const int r = tid / (BK / 4), c4 = (tid % (BK / 4)) * 4, gm = m0 + r, gk = k0 + c4;
            const float4 v = (gm < M && gk + 3 < K) ? *(const device float4*)(x + int64_t(gm) * xs0 + gk)
                : float4((gm < M && gk + 0 < K) ? x[int64_t(gm) * xs0 + gk + 0] : 0.0f,
                         (gm < M && gk + 1 < K) ? x[int64_t(gm) * xs0 + gk + 1] : 0.0f,
                         (gm < M && gk + 2 < K) ? x[int64_t(gm) * xs0 + gk + 2] : 0.0f,
                         (gm < M && gk + 3 < K) ? x[int64_t(gm) * xs0 + gk + 3] : 0.0f);
            xs[c4 + 0][r] = v.x; xs[c4 + 1][r] = v.y; xs[c4 + 2][r] = v.z; xs[c4 + 3][r] = v.w;
        }
    } else {
        for (int e = tid; e < BM * BK; e += 256) {
            const int r = e / BK, c = e % BK, gm = m0 + r, gk = k0 + c;
            xs[c][r] = (gm < M && gk < K) ? x[int64_t(gm) * xs0 + int64_t(gk) * xs1] : 0.0f;
        }
    }
    if (wFast) {
        constexpr int NW4 = BN * (BK / 4);
        _Pragma("clang loop unroll(full)")
        for (int q = tid; q < NW4; q += 256) {
            const int r = q / (BK / 4), c4 = (q % (BK / 4)) * 4, gn = n0 + r, gk = k0 + c4;
            if (gn < N && gk + 3 < K) {
                const vec<WT, 4> vf = *(const device vec<WT, 4>*)(w + int64_t(gn) * ws0 + gk);
                const vec<WT, 4> vg = *(const device vec<WT, 4>*)(w + int64_t(N + gn) * ws0 + gk);
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) { wf[c4 + j][r] = vf[j]; wg[c4 + j][r] = vg[j]; }
            } else {
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                    const bool ok = gn < N && gk + j < K;
                    wf[c4 + j][r] = ok ? w[int64_t(gn) * ws0 + gk + j] : WT(0);
                    wg[c4 + j][r] = ok ? w[int64_t(N + gn) * ws0 + gk + j] : WT(0);
                }
            }
        }
    } else {
        for (int e = tid; e < BN * BK; e += 256) {
            const int r = e / BK, c = e % BK, gn = n0 + r, gk = k0 + c;
            const bool ok = gn < N && gk < K;
            wf[c][r] = ok ? w[int64_t(gn) * ws0 + int64_t(gk) * ws1] : WT(0);
            wg[c][r] = ok ? w[int64_t(N + gn) * ws0 + int64_t(gk) * ws1] : WT(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kmax = min(BK, K - k0);
    for (int kk = 0; kk < kmax; ++kk) {
        const float a0 = xs[kk][ty], a1 = xs[kk][ty + 16];
        const vec<WT, 4> bfv = *(const threadgroup vec<WT, 4>*)(&wf[kk][tx * 4]);
        const vec<WT, 4> bgv = *(const threadgroup vec<WT, 4>*)(&wg[kk][tx * 4]);
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            const float fv = static_cast<float>(bfv[j]), gv = static_cast<float>(bgv[j]);
            af[0][j] = fma(a0, fv, af[0][j]); ag[0][j] = fma(a0, gv, ag[0][j]);
            af[1][j] = fma(a1, fv, af[1][j]); ag[1][j] = fma(a1, gv, ag[1][j]);
        }
    }
    if (k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
}
const int64_t hs0 = h_strides[0], hs1 = h_strides[1], ms0 = m_strides[0], ms1 = m_strides[1];
const int gn0 = n0 + tx * 4;
const bool outFast = (hs1 == 1 && ms1 == 1 && (hs0 & 3) == 0 && (ms0 & 3) == 0 && (N & 3) == 0
    && gn0 + 3 < N && ((reinterpret_cast<ulong>(h) & 15ul) == 0ul)
    && ((reinterpret_cast<ulong>(m) & 15ul) == 0ul) && ((reinterpret_cast<ulong>(y) & 15ul) == 0ul));
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 2; ++i) {
    const int gm = m0 + ty + i * 16;
    if (gm >= M) continue;
    float4 hv, mv;
    if (outFast) {
        hv = *(const device float4*)(h + int64_t(gm) * hs0 + gn0);
        mv = *(const device float4*)(m + int64_t(gm) * ms0 + gn0);
    } else {
        const int64_t hb = int64_t(gm) * hs0, mb = int64_t(gm) * ms0;
        hv = float4(gn0+0<N ? h[hb+int64_t(gn0+0)*hs1] : 0.0f, gn0+1<N ? h[hb+int64_t(gn0+1)*hs1] : 0.0f,
                    gn0+2<N ? h[hb+int64_t(gn0+2)*hs1] : 0.0f, gn0+3<N ? h[hb+int64_t(gn0+3)*hs1] : 0.0f);
        mv = float4(gn0+0<N ? m[mb+int64_t(gn0+0)*ms1] : 0.0f, gn0+1<N ? m[mb+int64_t(gn0+1)*ms1] : 0.0f,
                    gn0+2<N ? m[mb+int64_t(gn0+2)*ms1] : 0.0f, gn0+3<N ? m[mb+int64_t(gn0+3)*ms1] : 0.0f);
    }
    const float4 outv(
        (1.0f - metal::precise::tanh(af[i][0])) * hv.x + metal::precise::tanh(ag[i][0]) * mv.x,
        (1.0f - metal::precise::tanh(af[i][1])) * hv.y + metal::precise::tanh(ag[i][1]) * mv.y,
        (1.0f - metal::precise::tanh(af[i][2])) * hv.z + metal::precise::tanh(ag[i][2]) * mv.z,
        (1.0f - metal::precise::tanh(af[i][3])) * hv.w + metal::precise::tanh(ag[i][3]) * mv.w);
    if (outFast) {
        *(device float4*)(y + size_t(gm) * N + gn0) = outv;
    } else {
        const size_t yb = size_t(gm) * N;
        if (gn0 + 0 < N) y[yb + gn0 + 0] = outv.x;
        if (gn0 + 1 < N) y[yb + gn0 + 1] = outv.y;
        if (gn0 + 2 < N) y[yb + gn0 + 2] = outv.z;
        if (gn0 + 3 < N) y[yb + gn0 + 3] = outv.w;
    }
}
"""#,
        ensureRowContiguous: false)

    /// Vectorized coalesced output gate with exact MLX `Sigmoid` bits for strided `g`.
    static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_output_gate", inputNames: ["a", "g"], outputNames: ["y"],
        source: #"""
const int L = a_shape[1], C = a_shape[2], token = int(thread_position_in_grid.y);
if (token >= a_shape[0] * L) return;
const int b = token / L, t = token - b * L;
const int64_t ab = int64_t(b) * a_strides[0] + int64_t(t) * a_strides[1];
const int64_t gb = int64_t(b) * g_strides[0] + int64_t(t) * g_strides[1];
const int64_t yb = int64_t(token) * C;
const int c0 = int(thread_position_in_grid.x) * 8;
if (c0 >= C) return;
constexpr ulong AM = sizeof(vec<T, 4>) - 1ul;
if (c0 + 7 < C && ((ab & 3) == 0) && ((gb & 3) == 0) && ((yb & 3) == 0)
    && ((reinterpret_cast<ulong>(a) & AM) == 0ul)
    && ((reinterpret_cast<ulong>(g) & AM) == 0ul)
    && ((reinterpret_cast<ulong>(y) & AM) == 0ul)) {
    const vec<T, 4> a0 = *(const device vec<T, 4>*)(a + ab + c0);
    const vec<T, 4> a1 = *(const device vec<T, 4>*)(a + ab + c0 + 4);
    const vec<T, 4> g0 = *(const device vec<T, 4>*)(g + gb + c0);
    const vec<T, 4> g1 = *(const device vec<T, 4>*)(g + gb + c0 + 4);
    vec<T, 4> o0, o1;
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
        const float gv0 = static_cast<float>(g0[i]), s0 = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv0)));
        o0[i] = static_cast<T>(static_cast<float>(a0[i]) * (gv0 < 0.0f ? s0 : 1.0f - s0));
        const float gv1 = static_cast<float>(g1[i]), s1 = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv1)));
        o1[i] = static_cast<T>(static_cast<float>(a1[i]) * (gv1 < 0.0f ? s1 : 1.0f - s1));
    }
    *(device vec<T, 4>*)(y + yb + c0) = o0;
    *(device vec<T, 4>*)(y + yb + c0 + 4) = o1;
} else {
    for (int i = 0; i < 8; ++i) {
        const int c = c0 + i;
        if (c < C) {
            const float gv = static_cast<float>(g[gb + c]);
            const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            y[yb + c] = static_cast<T>(static_cast<float>(a[ab + c]) * (gv < 0.0f ? s : 1.0f - s));
        }
    }
}
"""#,
        ensureRowContiguous: false)

    /// Fused `messageGate + rmsNormCast` (BM rows/TG, SIMDS=9 for H=2304, 0 idle SGs, 0-ULP exact).
    static let messageGateNormCastKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_norm_cast",
        inputNames: ["x", "w", "h", "m", "nw"], outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
constexpr int NG = C / 128;
constexpr int ITERS = (NG + SIMDS - 1) / SIMDS;
constexpr int NT = SIMDS * 32;
threadgroup float xs[BM][K];
threadgroup float sh[BM][32];
const int M = x_shape[0];
const int lane = int(thread_index_in_simdgroup);
const int simd = int(simdgroup_index_in_threadgroup);
const int tid = simd * 32 + lane;
const int m0 = int(threadgroup_position_in_grid.y) * BM;
const int64_t xs0 = x_strides[0], xs1 = x_strides[1];
const int64_t ws0 = w_strides[0], ws1 = w_strides[1];
const int64_t hs0 = h_strides[0], hs1 = h_strides[1];
const int64_t ms0 = m_strides[0], ms1 = m_strides[1];
for (int e = tid; e < BM * K; e += NT) {
    const int r = e / K, k = e - r * K, gm = m0 + r;
    xs[r][k] = (gm < M) ? x[int64_t(gm) * xs0 + int64_t(k) * xs1] : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool wFast8 = (sizeof(WT) == 2) && (ws1 == 1) && ((ws0 & 7) == 0)
    && ((reinterpret_cast<ulong>(w) & 15ul) == 0ul);
const bool wFast4 = (ws1 == 1) && ((ws0 & 3) == 0)
    && ((reinterpret_cast<ulong>(w) & (sizeof(vec<WT, 4>) - 1ul)) == 0ul);
const bool hmFast = (hs1 == 1 && ms1 == 1 && (hs0 & 3) == 0 && (ms0 & 3) == 0
    && ((reinterpret_cast<ulong>(h) & 15ul) == 0ul)
    && ((reinterpret_cast<ulong>(m) & 15ul) == 0ul));
const bool vecW = (reinterpret_cast<ulong>(nw) & (sizeof(vec<W, 4>) - 1ul)) == 0ul;
const bool vecY = (reinterpret_cast<ulong>(y) & (sizeof(vec<Y, 4>) - 1ul)) == 0ul;
float4 yv[ITERS][BM];
_Pragma("clang loop unroll(full)")
for (int it = 0; it < ITERS; ++it) {
    const int g = simd + it * SIMDS;
    if (g < NG) {
        const int c0 = g * 128 + lane * 4;
        float af[BM][4], ag[BM][4];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < BM; ++r) {
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) af[r][j] = ag[r][j] = 0.0f;
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const int64_t wfOff = int64_t(c0 + j) * ws0;
            const int64_t wgOff = int64_t(C + c0 + j) * ws0;
            if constexpr (sizeof(WT) == 2) {
                if (wFast8) {
                    int k0 = 0;
                    for (; k0 + 8 <= K; k0 += 8) {
                        const uint4 rf = *(const device uint4*)(w + wfOff + k0);
                        const uint4 rg = *(const device uint4*)(w + wgOff + k0);
                        const vec<WT, 4> f0 = as_type<vec<WT, 4>>(rf.xy), f1 = as_type<vec<WT, 4>>(rf.zw);
                        const vec<WT, 4> g0 = as_type<vec<WT, 4>>(rg.xy), g1 = as_type<vec<WT, 4>>(rg.zw);
                        _Pragma("clang loop unroll(full)")
                        for (int kk = 0; kk < 4; ++kk) {
                            const float fv = static_cast<float>(f0[kk]), gv = static_cast<float>(g0[kk]);
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < BM; ++r) {
                                const float a = xs[r][k0 + kk];
                                af[r][j] = fma(a, fv, af[r][j]);
                                ag[r][j] = fma(a, gv, ag[r][j]);
                            }
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int kk = 0; kk < 4; ++kk) {
                            const float fv = static_cast<float>(f1[kk]), gv = static_cast<float>(g1[kk]);
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < BM; ++r) {
                                const float a = xs[r][k0 + 4 + kk];
                                af[r][j] = fma(a, fv, af[r][j]);
                                ag[r][j] = fma(a, gv, ag[r][j]);
                            }
                        }
                    }
                    for (int k = k0; k < K; ++k) {
                        const float fv = static_cast<float>(w[wfOff + k]), gv = static_cast<float>(w[wgOff + k]);
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < BM; ++r) {
                            const float a = xs[r][k];
                            af[r][j] = fma(a, fv, af[r][j]);
                            ag[r][j] = fma(a, gv, ag[r][j]);
                        }
                    }
                } else {
                    for (int k = 0; k < K; ++k) {
                        const float fv = static_cast<float>(w[wfOff + int64_t(k) * ws1]);
                        const float gv = static_cast<float>(w[wgOff + int64_t(k) * ws1]);
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < BM; ++r) {
                            const float a = xs[r][k];
                            af[r][j] = fma(a, fv, af[r][j]);
                            ag[r][j] = fma(a, gv, ag[r][j]);
                        }
                    }
                }
            } else {
                if (wFast4) {
                    int k0 = 0;
                    for (; k0 + 4 <= K; k0 += 4) {
                        const vec<WT, 4> f0 = *(const device vec<WT, 4>*)(w + wfOff + k0);
                        const vec<WT, 4> g0 = *(const device vec<WT, 4>*)(w + wgOff + k0);
                        _Pragma("clang loop unroll(full)")
                        for (int kk = 0; kk < 4; ++kk) {
                            const float fv = static_cast<float>(f0[kk]), gv = static_cast<float>(g0[kk]);
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < BM; ++r) {
                                const float a = xs[r][k0 + kk];
                                af[r][j] = fma(a, fv, af[r][j]);
                                ag[r][j] = fma(a, gv, ag[r][j]);
                            }
                        }
                    }
                    for (int k = k0; k < K; ++k) {
                        const float fv = static_cast<float>(w[wfOff + k]), gv = static_cast<float>(w[wgOff + k]);
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < BM; ++r) {
                            const float a = xs[r][k];
                            af[r][j] = fma(a, fv, af[r][j]);
                            ag[r][j] = fma(a, gv, ag[r][j]);
                        }
                    }
                } else {
                    for (int k = 0; k < K; ++k) {
                        const float fv = static_cast<float>(w[wfOff + int64_t(k) * ws1]);
                        const float gv = static_cast<float>(w[wgOff + int64_t(k) * ws1]);
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < BM; ++r) {
                            const float a = xs[r][k];
                            af[r][j] = fma(a, fv, af[r][j]);
                            ag[r][j] = fma(a, gv, ag[r][j]);
                        }
                    }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < BM; ++r) {
            const int gm = m0 + r;
            if (gm >= M) continue;
            float4 hv, mv;
            if (hmFast) {
                hv = *(const device float4*)(h + int64_t(gm) * hs0 + c0);
                mv = *(const device float4*)(m + int64_t(gm) * ms0 + c0);
            } else {
                const int64_t hb = int64_t(gm) * hs0, mb = int64_t(gm) * ms0;
                hv = float4(h[hb + int64_t(c0 + 0) * hs1], h[hb + int64_t(c0 + 1) * hs1],
                            h[hb + int64_t(c0 + 2) * hs1], h[hb + int64_t(c0 + 3) * hs1]);
                mv = float4(m[mb + int64_t(c0 + 0) * ms1], m[mb + int64_t(c0 + 1) * ms1],
                            m[mb + int64_t(c0 + 2) * ms1], m[mb + int64_t(c0 + 3) * ms1]);
            }
            const float4 v(
                (1.0f - metal::precise::tanh(af[r][0])) * hv.x + metal::precise::tanh(ag[r][0]) * mv.x,
                (1.0f - metal::precise::tanh(af[r][1])) * hv.y + metal::precise::tanh(ag[r][1]) * mv.y,
                (1.0f - metal::precise::tanh(af[r][2])) * hv.z + metal::precise::tanh(ag[r][2]) * mv.z,
                (1.0f - metal::precise::tanh(af[r][3])) * hv.w + metal::precise::tanh(ag[r][3]) * mv.w);
            yv[it][r] = v;
            float total = 0.0f;
            total = (v.x * v.x) + total; total = (v.y * v.y) + total;
            total = (v.z * v.z) + total; total = (v.w * v.w) + total;
            total = simd_sum(total);
            if (lane == 0) sh[r][g] = total;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd < BM && m0 + simd < M) {
    const float red = simd_sum(lane < NG ? sh[simd][lane] : 0.0f);
    if (lane == 0) sh[simd][0] = red;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv[BM];
_Pragma("clang loop unroll(full)")
for (int r = 0; r < BM; ++r) {
    inv[r] = (m0 + r < M) ? metal::precise::rsqrt(sh[r][0] * as_type<float>(INV_C) + as_type<float>(EPS)) : 0.0f;
}
_Pragma("clang loop unroll(full)")
for (int it = 0; it < ITERS; ++it) {
    const int g = simd + it * SIMDS;
    if (g < NG) {
        const int c0 = g * 128 + lane * 4;
        float4 wv;
        if (vecW) {
            const vec<W, 4> wt = *(const device vec<W, 4>*)(nw + c0);
            wv = float4(float(wt[0]), float(wt[1]), float(wt[2]), float(wt[3]));
        } else {
            wv = float4(float(nw[c0]), float(nw[c0 + 1]), float(nw[c0 + 2]), float(nw[c0 + 3]));
        }
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < BM; ++r) {
            const int gm = m0 + r;
            if (gm >= M) continue;
            const float4 v = yv[it][r];
            const float ir = inv[r];
            const vec<Y, 4> ov(
                static_cast<Y>(wv.x * (v.x * ir)), static_cast<Y>(wv.y * (v.y * ir)),
                static_cast<Y>(wv.z * (v.z * ir)), static_cast<Y>(wv.w * (v.w * ir)));
            device Y* yp = y + size_t(gm) * C + c0;
            if (vecY) { *(device vec<Y, 4>*)yp = ov; }
            else { yp[0] = ov[0]; yp[1] = ov[1]; yp[2] = ov[2]; yp[3] = ov[3]; }
        }
    }
}
"""#,
        ensureRowContiguous: false)
}
