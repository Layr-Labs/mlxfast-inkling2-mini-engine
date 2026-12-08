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
    /// `DARKBLOOM_INKLING2_MSGGATE_NORM_FUSE=0` keeps separate `messageGate` + `rmsNormCast`.
    static let messageGateNormFuseEnabled: Bool = envFlag("DARKBLOOM_INKLING2_MSGGATE_NORM_FUSE")
    /// `DARKBLOOM_INKLING2_NAX_MSG_GATE=0` keeps scalar FP32 `messageGateNormKernel`.
    static let naxMessageGateEnabled: Bool = envFlag("DARKBLOOM_INKLING2_NAX_MSG_GATE")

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
        let hasPrev = stored != nil
        if let stored {
            guard stored.shape == [b, kernel - 1, c], stored.dtype == x.dtype else { return nil }
        }
        let previous = stored ?? constants.dummy(x.dtype)
        guard floatTypes.contains(module.weight.dtype) else { return nil }

        let baseTpl: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("TW", module.weight.dtype), ("O", other.dtype), ("Y", outputType),
            ("K", kernel), ("TAIL", tailCode), ("HAS_PREV", hasPrev),
            ("DIV", bits(sqrt(Float(kernel + 1)))),
        ]
        if convPrefillStreamEnabled, l >= 16, c >= 8, c % 4 == 0, kernel <= 8 {
            let bt = 8
            let chunks = (l + bt - 1) / bt
            let key = Key(
                kind: 3, types: [x.dtype, module.weight.dtype, other.dtype, outputType],
                values: [kernel, b, l, c, tailCode, hasPrev ? 1 : 0])
            let launch = launches.launch(key) {
                convolutionPrefillKernel.prepare(
                    template: baseTpl + [("BT", bt)],
                    grid: (((c / 4) + 63) / 64 * 64, chunks * b, 1), threadGroup: (64, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]], outputDTypes: [outputType, x.dtype])
            }
            let out = launch([x, previous, module.weight, other])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }
        let taps =
            (module.weight.ndim == 3 && module.weight.dim(0) == c && module.weight.dim(1) == 1
                && module.weight.dim(2) == kernel)
            ? module.weight : module.weight.reshaped(c, 1, kernel)
        let tpt = l >= 16 ? 16 : 1
        let strips = (l + tpt - 1) / tpt
        let key = Key(
            kind: 0, types: [x.dtype, taps.dtype, other.dtype, outputType],
            values: [kernel, b, l, c, tailCode, hasPrev ? 1 : 0])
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
                let ng = c / 128
                let simds = (ng % 9 == 0 && ng <= 36) ? 9 : (ng <= 8 ? ng : 8)
                let tg = simds * 32
                let (epsB, invB) = (bits(norm.eps), bits(Float(1.0 / Double(c))))
                let key = Key(kind: 4, types: [x.dtype, w.dtype, dtype], values: [b, l, c, epsB, simds])
                let launch = launches.launch(key) {
                    rmsNormCastKernel.prepare(
                        template: [
                            ("T", x.dtype), ("W", w.dtype), ("Y", dtype), ("C", c),
                            ("SIMDS", simds), ("INV_C", invB), ("EPS", epsB),
                        ],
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
        func view2D(_ a: MLXArray, cols: Int) -> MLXArray {
            if a.ndim == 2 { return a }
            if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
            return a.reshaped(rows, cols)
        }
        let g2 = view2D(g, cols: rank)
        let h2 = view2D(h, cols: hidden)
        let m2 = view2D(m, cols: hidden)
        let key = Key(kind: 1, types: [weight.dtype], values: [rows, hidden, rank])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                template: [("WT", weight.dtype)],
                grid: (((hidden + 31) / 32) * 32, ((rows + 31) / 32) * 8, 1),
                threadGroup: (32, 8, 1), outputShapes: [[rows, hidden]],
                outputDTypes: [.float32])
        }
        let y = launch([g2, weight, h2, m2])[0]
        return y.reshaped(h.shape)
    }

    /// Fused `messageGate` + `rmsNormCast` taking BF16/FP32 `g` directly (eliminating
    /// `g.asType(.float32)`, FP32 intermediate `[rows, hidden]`, and `rmsNormCast` dispatch).
    /// 0-ULP bit-identical to `messageGate` + `rmsNormCast`.
    static func messageGateNormCast(
        _ g: MLXArray, wf: MLXArray, wg: MLXArray, h: MLXArray, m: MLXArray,
        norm: Inkling2RMSNorm, dtype: DType
    ) -> MLXArray? {
        guard active, messageGateNormFuseEnabled, rmsNormCastFuseEnabled,
            !Inkling2RowExact.active, Inkling2ExactFP32.active,
            wf.ndim == 2, wg.ndim == 2, wf.shape == wg.shape,
            floatTypes.contains(g.dtype), h.dtype == .float32, m.dtype == .float32,
            h.shape == m.shape, floatTypes.contains(dtype),
            norm.weight.ndim == 1, floatTypes.contains(norm.weight.dtype)
        else { return nil }
        let hidden = wf.dim(0), rank = wf.dim(1)
        let rows = h.size / max(h.dim(-1), 1)
        guard hidden > 1024, hidden <= 4096, hidden % 128 == 0,
            norm.weight.dim(0) == hidden, h.dim(-1) == hidden, g.dim(-1) == rank,
            rank > 0, rank <= 128, rank % 4 == 0, rows > 0, g.size == rows * rank,
            norm.weight.strides == [1]
        else { return nil }
        let ng = hidden / 128
        let simds = (ng % 9 == 0 && ng <= 36) ? 9 : (ng <= 8 ? ng : 8)
        guard ng % simds == 0 else { return nil }
        let wfe = Inkling2ExactFP32.exactWeight(wf), wge = Inkling2ExactFP32.exactWeight(wg)
        guard wfe.dtype == wge.dtype, (wfe.dtype == .bfloat16 || wfe.dtype == .float32),
            wfe.strides == [rank, 1], wge.strides == [rank, 1]
        else { return nil }
        func view2D(_ a: MLXArray, cols: Int) -> MLXArray {
            if a.ndim == 2 { return a }
            if a.ndim == 3 && a.dim(0) == 1 { return a.squeezed(axis: 0) }
            return a.reshaped(rows, cols)
        }
        let g2 = view2D(g, cols: rank), h2 = view2D(h, cols: hidden), m2 = view2D(m, cols: hidden)
        guard g2.strides[1] == 1, h2.strides[1] == 1, m2.strides[1] == 1 else { return nil }
        // M5 Max NAX path: replace 29 GFLOPs of scalar FP32 FMAs (86 GPR) with zero-barrier
        // hardware 16x32x16 BF16 NAX MMA (62 GPR / 0 B spill / 8 KB TG) + 9-simd rmsNormCast.
        if naxMessageGateEnabled, Inkling2PagedAttention.neuralAcceleratorsAvailable,
            g2.dtype == .bfloat16, wfe.dtype == .bfloat16,
            rows >= 32, rank % 16 == 0, hidden % 4 == 0
        {
            let key = Key(kind: 6, types: [.bfloat16, .bfloat16], values: [rows, hidden, rank])
            let launch = launches.launch(key) {
                messageGateNaxSplitKernel.prepare(
                    template: [("GT", DType.bfloat16), ("WT", DType.bfloat16)],
                    grid: (((hidden + 63) / 64) * 128, (rows + 31) / 32, 1),
                    threadGroup: (128, 1, 1), outputShapes: [[rows, hidden]],
                    outputDTypes: [.float32])
            }
            let gated = launch([g2, wfe, wge, h2, m2])[0].reshaped(h.shape)
            return rmsNormCast(norm, gated, dtype: dtype)
        }
        let bm = 4, tg = simds * 32
        let (epsB, invB) = (bits(norm.eps), bits(Float(1.0 / Double(hidden))))
        let key = Key(
            kind: 5, types: [g2.dtype, wfe.dtype, norm.weight.dtype, dtype],
            values: [rows, hidden, rank, epsB, simds])
        let launch = launches.launch(key) {
            messageGateNormKernel.prepare(
                template: [
                    ("GT", g2.dtype), ("WT", wfe.dtype), ("NW", norm.weight.dtype), ("Y", dtype),
                    ("C", hidden), ("K", rank), ("BM", bm), ("SIMDS", simds),
                    ("INV_C", invB), ("EPS", epsB),
                ],
                grid: (tg, (rows + bm - 1) / bm, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [dtype])
        }
        return launch([g2, wfe, wge, h2, m2, norm.weight])[0].reshaped(h.shape)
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
            let a = MLXArray([Float](repeating: 0, count: 8)).reshaped(1, 1, 8)
            eval(a)
            return a
        }()
        let bf16s: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8)).asType(.bfloat16).reshaped(1, 1, 8)
            eval(a)
            return a
        }()
        let fp16s: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8)).asType(.float16).reshaped(1, 1, 8)
            eval(a)
            return a
        }()
        func dummy(_ dtype: DType) -> MLXArray {
            switch dtype {
            case .bfloat16: bf16s
            case .float16: fp16s
            default: floats
            }
        }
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
const int L=x_shape[1], C=x_shape[2], strips=(L+TPT-1)/TPT;
const int sy=int(thread_position_in_grid.y), c0=int(thread_position_in_grid.x)*4;
if (sy>=x_shape[0]*strips || c0>=C) return;
const int b=sy/strips, t0=(sy-b*strips)*TPT, t1=min(L,t0+TPT);
const int64_t xb=int64_t(b)*x_strides[0], xs1=x_strides[1], xs2=x_strides[2];
const int64_t pb=HAS_PREV?int64_t(b)*prev_strides[0]:0, ps1=HAS_PREV?prev_strides[1]:0, ps2=HAS_PREV?prev_strides[2]:0;
const int64_t ob=TAIL?int64_t(b)*other_strides[0]:0, os1=TAIL?other_strides[1]:0, os2=TAIL?other_strides[2]:0;
const float div=as_type<float>(DIV);
float tap[4][K]; T win[4][K];
_Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
const int c=c0+i; if (c<C) {
_Pragma("clang loop unroll(full)") for (int j=0; j<K; ++j) tap[i][j]=static_cast<float>(taps[c*taps_strides[0]+j*taps_strides[2]]);
_Pragma("clang loop unroll(full)") for (int j=0; j<K-1; ++j) {
const int r=t0+j;
win[i][j]=r<K-1?(HAS_PREV?prev[pb+r*ps1+c*ps2]:T(0)):x[xb+int64_t(r-(K-1))*xs1+c*xs2];
}
}
}
for (int t=t0; t<t1; ++t) {
const int64_t xt=xb+int64_t(t)*xs1, ot=ob+int64_t(t)*os1, yt=(int64_t(b)*L+t)*C;
_Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
const int c=c0+i; if (c<C) {
const T cur=x[xt+c*xs2]; win[i][K-1]=cur; float acc=0.0f;
_Pragma("clang loop unroll(full)") for (int j=0; j<K; ++j) { const float term=static_cast<float>(win[i][j])*tap[i][j]; acc=j==0?term:acc+term; }
float value=static_cast<float>(static_cast<T>((acc+static_cast<float>(cur))/div));
if (TAIL!=0) value=static_cast<float>(other[ot+c*os2])+value;
y[yt+c]=static_cast<Y>(value);
if (t==L-1) { _Pragma("clang loop unroll(full)") for (int r=0; r<K-1; ++r) next[(int64_t(b)*(K-1)+r)*C+c]=win[i][r+1]; }
_Pragma("clang loop unroll(full)") for (int j=0; j<K-1; ++j) win[i][j]=win[i][j+1];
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
const int B=x_shape[0], L=x_shape[1], C=x_shape[2], c0=int(thread_position_in_grid.x)*4;
if (c0>=C) return;
const int chunks=(L+BT-1)/BT, cy=int(threadgroup_position_in_grid.y), b=cy/chunks, chunk=cy-b*chunks;
if (b>=B) return;
const int t0=chunk*BT, tEnd=min(L,t0+BT); constexpr int HM=K-1; const float div=as_type<float>(DIV);
float4 tap[K];
if (K==4 && ((reinterpret_cast<ulong>(taps)&(sizeof(vec<TW,4>)-1ul))==0ul)) {
const vec<TW,4> t0v=*(const device vec<TW,4>*)(taps+(c0+0)*4), t1v=*(const device vec<TW,4>*)(taps+(c0+1)*4);
const vec<TW,4> t2v=*(const device vec<TW,4>*)(taps+(c0+2)*4), t3v=*(const device vec<TW,4>*)(taps+(c0+3)*4);
tap[0]=float4(float(t0v[0]),float(t1v[0]),float(t2v[0]),float(t3v[0]));
tap[1]=float4(float(t0v[1]),float(t1v[1]),float(t2v[1]),float(t3v[1]));
tap[2]=float4(float(t0v[2]),float(t1v[2]),float(t2v[2]),float(t3v[2]));
tap[3]=float4(float(t0v[3]),float(t1v[3]),float(t2v[3]),float(t3v[3]));
} else {
_Pragma("clang loop unroll(full)") for (int j=0; j<K; ++j) tap[j]=float4(float(taps[(c0+0)*K+j]),float(taps[(c0+1)*K+j]),float(taps[(c0+2)*K+j]),float(taps[(c0+3)*K+j]));
}
vec<T,4> win[HM];
_Pragma("clang loop unroll(full)") for (int h=0; h<HM; ++h) {
const int r=t0+h;
win[h]=r<HM?(HAS_PREV?*(const device vec<T,4>*)(prev+size_t(b*HM+r)*C+c0):vec<T,4>(T(0))):*(const device vec<T,4>*)(x+size_t(b*L+(r-HM))*C+c0);
}
for (int t=t0; t<tEnd; ++t) {
const size_t off=size_t(b*L+t)*C+c0;
const vec<T,4> xv=*(const device vec<T,4>*)(x+off);
const float4 cur=float4(float(xv[0]),float(xv[1]),float(xv[2]),float(xv[3]));
const vec<T,4> w0v=win[0];
float4 acc=float4(float(w0v[0]),float(w0v[1]),float(w0v[2]),float(w0v[3]))*tap[0];
_Pragma("clang loop unroll(full)") for (int j=1; j<HM; ++j) {
const vec<T,4> wv=win[j];
acc=acc+(float4(float(wv[0]),float(wv[1]),float(wv[2]),float(wv[3]))*tap[j]);
}
acc=acc+(cur*tap[HM]);
const float4 cv=(acc+cur)/div;
float4 val=float4(float(static_cast<T>(cv.x)),float(static_cast<T>(cv.y)),float(static_cast<T>(cv.z)),float(static_cast<T>(cv.w)));
if constexpr (TAIL!=0) {
const vec<O,4> ov=*(const device vec<O,4>*)(other+off);
val=float4(float(ov[0]),float(ov[1]),float(ov[2]),float(ov[3]))+val;
}
*(device vec<Y,4>*)(y+off)=vec<Y,4>(static_cast<Y>(val.x),static_cast<Y>(val.y),static_cast<Y>(val.z),static_cast<Y>(val.w));
_Pragma("clang loop unroll(full)") for (int j=0; j<HM-1; ++j) win[j]=win[j+1];
win[HM-1]=xv;
}
if (tEnd==L) { _Pragma("clang loop unroll(full)") for (int r=0; r<HM; ++r) *(device vec<T,4>*)(next+size_t(b*HM+r)*C+c0)=win[r]; }
"""#,
        ensureRowContiguous: true)

    /// Single-pass `tg = 256/288` vectorized weighted RMSNorm + cast (0-ULP exact).
    static let rmsNormCastKernel = MLXFast.metalKernel(
        name: "inkling2_stage_rmsnorm_cast", inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
const int L=x_shape[1], row=int(threadgroup_position_in_grid.y);
if (row>=x_shape[0]*L) return;
constexpr int NG=C/128, ITERS=(NG+SIMDS-1)/SIMDS;
const int b=row/L, t=row-b*L, lane=int(thread_index_in_simdgroup), simd=int(simdgroup_index_in_threadgroup);
const int64_t xOff=int64_t(b)*x_strides[0]+int64_t(t)*x_strides[1];
const bool vecX=((xOff&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<T,4>)-1ul))==0ul);
const bool vecW=(reinterpret_cast<ulong>(w)&(sizeof(vec<W,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(y)&(sizeof(vec<Y,4>)-1ul))==0ul;
threadgroup float sh[32]; float4 xv[ITERS];
_Pragma("clang loop unroll(full)") for (int it=0; it<ITERS; ++it) {
const int g=simd+it*SIMDS; if (g<NG) {
const int c0=g*128+lane*4; float4 v;
if (vecX) { const vec<T,4> tv=*(const device vec<T,4>*)(x+xOff+c0); v=float4(float(tv[0]),float(tv[1]),float(tv[2]),float(tv[3])); }
else { const device T* xp=x+xOff+c0; v=float4(float(xp[0]),float(xp[1]),float(xp[2]),float(xp[3])); }
xv[it]=v; float total=0.0f; total=(v.x*v.x)+total; total=(v.y*v.y)+total; total=(v.z*v.z)+total; total=(v.w*v.w)+total;
total=simd_sum(total); if (lane==0) sh[g]=total;
}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd==0) { const float red=simd_sum(lane<NG?sh[lane]:0.0f); if (lane==0) sh[0]=red; }
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv=metal::precise::rsqrt(sh[0]*as_type<float>(INV_C)+as_type<float>(EPS));
const size_t yBase=size_t(row)*C;
_Pragma("clang loop unroll(full)") for (int it=0; it<ITERS; ++it) {
const int g=simd+it*SIMDS; if (g<NG) {
const int c0=g*128+lane*4; const float4 v=xv[it]; float4 wv;
if (vecW) { const vec<W,4> wt=*(const device vec<W,4>*)(w+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
else { const device W* wp=w+c0; wv=float4(float(wp[0]),float(wp[1]),float(wp[2]),float(wp[3])); }
const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(v.x*inv)),static_cast<Y>(wv.y*(v.y*inv)),static_cast<Y>(wv.z*(v.z*inv)),static_cast<Y>(wv.w*(v.w*inv)));
if (vecY) { *(device vec<Y,4>*)(y+yBase+c0)=ov; }
else { device Y* yp=y+yBase+c0; yp[0]=ov[0]; yp[1]=ov[1]; yp[2]=ov[2]; yp[3]=ov[3]; }
}
}
"""#,
        ensureRowContiguous: false)

    /// Zero-TG BM=32xBN=32 message-gate matmul + exact MLX `tanh` tail.
    static let messageGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate", inputNames: ["x", "w", "h", "m"], outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
const int M=x_shape[0], K=x_shape[1], N=w_shape[0]/2;
const int tx=int(thread_position_in_threadgroup.x), ty=int(thread_position_in_threadgroup.y);
const int m0=int(threadgroup_position_in_grid.y)*32, gn=int(threadgroup_position_in_grid.x)*32+tx;
if (gn>=N) return;
const int64_t xs0=x_strides[0], xs1=x_strides[1], ws0=w_strides[0], ws1=w_strides[1];
const int64_t wfb=int64_t(gn)*ws0, wgb=int64_t(N+gn)*ws0;
const int64_t xb0=int64_t(min(m0+ty+0,M-1))*xs0, xb1=int64_t(min(m0+ty+8,M-1))*xs0, xb2=int64_t(min(m0+ty+16,M-1))*xs0, xb3=int64_t(min(m0+ty+24,M-1))*xs0;
float af[4]={0,0,0,0}, ag[4]={0,0,0,0};
const bool vecOk=(xs1==1&&ws1==1&&(K&3)==0&&(xs0&3)==0&&(ws0&3)==0&&((reinterpret_cast<ulong>(x)&15ul)==0ul)&&((reinterpret_cast<ulong>(w)&(sizeof(vec<WT,4>)-1ul))==0ul));
if (vecOk) {
const device WT *wfp=w+wfb, *wgp=w+wgb;
const device float *xp0=x+xb0, *xp1=x+xb1, *xp2=x+xb2, *xp3=x+xb3;
for (int k=0; k<K; k+=4) {
const vec<WT,4> vf=*(const device vec<WT,4>*)(wfp+k), vg=*(const device vec<WT,4>*)(wgp+k);
const float f0=float(vf[0]),f1=float(vf[1]),f2=float(vf[2]),f3=float(vf[3]), g0=float(vg[0]),g1=float(vg[1]),g2=float(vg[2]),g3=float(vg[3]);
const float4 x0=*(const device float4*)(xp0+k); af[0]=fma(x0.x,f0,af[0]); ag[0]=fma(x0.x,g0,ag[0]); af[0]=fma(x0.y,f1,af[0]); ag[0]=fma(x0.y,g1,ag[0]); af[0]=fma(x0.z,f2,af[0]); ag[0]=fma(x0.z,g2,ag[0]); af[0]=fma(x0.w,f3,af[0]); ag[0]=fma(x0.w,g3,ag[0]);
const float4 x1=*(const device float4*)(xp1+k); af[1]=fma(x1.x,f0,af[1]); ag[1]=fma(x1.x,g0,ag[1]); af[1]=fma(x1.y,f1,af[1]); ag[1]=fma(x1.y,g1,ag[1]); af[1]=fma(x1.z,f2,af[1]); ag[1]=fma(x1.z,g2,ag[1]); af[1]=fma(x1.w,f3,af[1]); ag[1]=fma(x1.w,g3,ag[1]);
const float4 x2=*(const device float4*)(xp2+k); af[2]=fma(x2.x,f0,af[2]); ag[2]=fma(x2.x,g0,ag[2]); af[2]=fma(x2.y,f1,af[2]); ag[2]=fma(x2.y,g1,ag[2]); af[2]=fma(x2.z,f2,af[2]); ag[2]=fma(x2.z,g2,ag[2]); af[2]=fma(x2.w,f3,af[2]); ag[2]=fma(x2.w,g3,ag[2]);
const float4 x3=*(const device float4*)(xp3+k); af[3]=fma(x3.x,f0,af[3]); ag[3]=fma(x3.x,g0,ag[3]); af[3]=fma(x3.y,f1,af[3]); ag[3]=fma(x3.y,g1,ag[3]); af[3]=fma(x3.z,f2,af[3]); ag[3]=fma(x3.z,g2,ag[3]); af[3]=fma(x3.w,f3,af[3]); ag[3]=fma(x3.w,g3,ag[3]);
}
} else {
for (int k=0; k<K; ++k) {
const float fv=float(w[wfb+int64_t(k)*ws1]), gv=float(w[wgb+int64_t(k)*ws1]); const int64_t kx=int64_t(k)*xs1;
af[0]=fma(x[xb0+kx],fv,af[0]); ag[0]=fma(x[xb0+kx],gv,ag[0]); af[1]=fma(x[xb1+kx],fv,af[1]); ag[1]=fma(x[xb1+kx],gv,ag[1]);
af[2]=fma(x[xb2+kx],fv,af[2]); ag[2]=fma(x[xb2+kx],gv,ag[2]); af[3]=fma(x[xb3+kx],fv,af[3]); ag[3]=fma(x[xb3+kx],gv,ag[3]);
}
}
const int64_t hs0=h_strides[0], hs1=h_strides[1], ms0=m_strides[0], ms1=m_strides[1];
for (int i=0; i<4; ++i) {
const int gm=m0+ty+i*8;
if (gm<M) y[size_t(gm)*N+gn]=(1.0f-metal::precise::tanh(af[i]))*h[int64_t(gm)*hs0+int64_t(gn)*hs1]+metal::precise::tanh(ag[i])*m[int64_t(gm)*ms0+int64_t(gn)*ms1];
}
"""#,
        ensureRowContiguous: false)

    /// Vectorized coalesced output gate with exact MLX `Sigmoid` bits for strided `g`.
    static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_output_gate", inputNames: ["a", "g"], outputNames: ["y"],
        source: #"""
const int L=a_shape[1], C=a_shape[2], token=int(thread_position_in_grid.y);
if (token>=a_shape[0]*L) return;
const int b=token/L, t=token-b*L, c0=int(thread_position_in_grid.x)*8;
if (c0>=C) return;
const int64_t ab=int64_t(b)*a_strides[0]+int64_t(t)*a_strides[1], gb=int64_t(b)*g_strides[0]+int64_t(t)*g_strides[1], yb=int64_t(token)*C;
constexpr ulong AM=sizeof(vec<T,4>)-1ul;
if (c0+7<C&&((ab&3)==0)&&((gb&3)==0)&&((yb&3)==0)&&((reinterpret_cast<ulong>(a)&AM)==0ul)&&((reinterpret_cast<ulong>(g)&AM)==0ul)&&((reinterpret_cast<ulong>(y)&AM)==0ul)) {
const vec<T,4> a0=*(const device vec<T,4>*)(a+ab+c0), a1=*(const device vec<T,4>*)(a+ab+c0+4);
const vec<T,4> g0=*(const device vec<T,4>*)(g+gb+c0), g1=*(const device vec<T,4>*)(g+gb+c0+4);
vec<T,4> o0, o1;
_Pragma("clang loop unroll(full)") for (int i=0; i<4; ++i) {
const float gv0=static_cast<float>(g0[i]), s0=1.0f/(1.0f+metal::precise::exp(metal::abs(gv0)));
o0[i]=static_cast<T>(static_cast<float>(a0[i])*(gv0<0.0f?s0:1.0f-s0));
const float gv1=static_cast<float>(g1[i]), s1=1.0f/(1.0f+metal::precise::exp(metal::abs(gv1)));
o1[i]=static_cast<T>(static_cast<float>(a1[i])*(gv1<0.0f?s1:1.0f-s1));
}
*(device vec<T,4>*)(y+yb+c0)=o0; *(device vec<T,4>*)(y+yb+c0+4)=o1;
} else {
for (int i=0; i<8; ++i) {
const int c=c0+i; if (c<C) {
const float gv=static_cast<float>(g[gb+c]), s=1.0f/(1.0f+metal::precise::exp(metal::abs(gv)));
y[yb+c]=static_cast<T>(static_cast<float>(a[ab+c])*(gv<0.0f?s:1.0f-s));
}
}
}
"""#,
        ensureRowContiguous: false)

    /// Fused BF16-g messageGate + 128-element-tree weighted RMSNorm + cast (`BM=4, SIMDS=9`, 0-ULP exact).
    static let messageGateNormKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_norm",
        inputNames: ["g", "wf", "wg", "h", "m", "nw"], outputNames: ["y"],
        source: #"""
#pragma clang fp contract(off)
constexpr int NG=C/128, ITERS=NG/SIMDS, NT=SIMDS*32, K4=K/4;
const int M=g_shape[0], m0=int(threadgroup_position_in_grid.y)*BM;
if (m0>=M) return;
const int nRows=min(BM,M-m0), lane=int(thread_index_in_simdgroup), simd=int(simdgroup_index_in_threadgroup), tid=simd*32+lane;
const int64_t gs0=g_strides[0], hs0=h_strides[0], ms0=m_strides[0];
const bool vecG=((gs0&3)==0)&&((reinterpret_cast<ulong>(g)&(sizeof(vec<GT,4>)-1ul))==0ul);
threadgroup float sg[BM][K];
for (int e=tid; e<nRows*K4; e+=NT) {
const int r=e/K4, k=(e%K4)<<2; const device GT* gp=g+int64_t(m0+r)*gs0+k;
if (vecG) { const vec<GT,4> gv=*(const device vec<GT,4>*)gp; sg[r][k]=float(gv[0]); sg[r][k+1]=float(gv[1]); sg[r][k+2]=float(gv[2]); sg[r][k+3]=float(gv[3]); }
else { sg[r][k]=float(gp[0]); sg[r][k+1]=float(gp[1]); sg[r][k+2]=float(gp[2]); sg[r][k+3]=float(gp[3]); }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool vecW=((reinterpret_cast<ulong>(wf)&(sizeof(vec<WT,4>)-1ul))==0ul)&&((reinterpret_cast<ulong>(wg)&(sizeof(vec<WT,4>)-1ul))==0ul);
const bool vecNW=(reinterpret_cast<ulong>(nw)&(sizeof(vec<NW,4>)-1ul))==0ul, vecY=(reinterpret_cast<ulong>(y)&(sizeof(vec<Y,4>)-1ul))==0ul;
threadgroup float sh[BM][32]; float4 yv[BM][ITERS];
for (int it=0; it<ITERS; ++it) {
const int grp=simd+it*SIMDS, c0=grp*128+lane*4;
float tot[BM]; for (int r=0; r<BM; ++r) tot[r]=0.0f;
for (int j=0; j<4; ++j) {
const int col=c0+j; const device WT *wfp=wf+size_t(col)*K, *wgp=wg+size_t(col)*K;
float af[BM], ag[BM]; for (int r=0; r<BM; ++r) { af[r]=0.0f; ag[r]=0.0f; }
_Pragma("clang loop unroll(disable)")
for (int k=0; k<K; k+=4) {
float f0,f1,f2,f3,g0,g1,g2,g3;
if (vecW) {
const vec<WT,4> vf=*(const device vec<WT,4>*)(wfp+k), vg=*(const device vec<WT,4>*)(wgp+k);
f0=float(vf[0]); f1=float(vf[1]); f2=float(vf[2]); f3=float(vf[3]);
g0=float(vg[0]); g1=float(vg[1]); g2=float(vg[2]); g3=float(vg[3]);
} else {
f0=float(wfp[k]); f1=float(wfp[k+1]); f2=float(wfp[k+2]); f3=float(wfp[k+3]);
g0=float(wgp[k]); g1=float(wgp[k+1]); g2=float(wgp[k+2]); g3=float(wgp[k+3]);
}
for (int r=0; r<BM; ++r) {
const float4 x=*(const threadgroup float4*)(&sg[r][k]);
af[r]=fma(x.x,f0,af[r]); ag[r]=fma(x.x,g0,ag[r]); af[r]=fma(x.y,f1,af[r]); ag[r]=fma(x.y,g1,ag[r]);
af[r]=fma(x.z,f2,af[r]); ag[r]=fma(x.z,g2,ag[r]); af[r]=fma(x.w,f3,af[r]); ag[r]=fma(x.w,g3,ag[r]);
}
}
for (int r=0; r<BM; ++r) if (r<nRows) {
const int gm=m0+r;
const float val=(1.0f-metal::precise::tanh(af[r]))*h[int64_t(gm)*hs0+col]+metal::precise::tanh(ag[r])*m[int64_t(gm)*ms0+col];
yv[r][it][j]=val; tot[r]=(val*val)+tot[r];
}
}
for (int r=0; r<BM; ++r) if (r<nRows) { const float s=simd_sum(tot[r]); if (lane==0) sh[r][grp]=s; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd<nRows) { const float red=simd_sum(lane<NG?sh[simd][lane]:0.0f); if (lane==0) sh[simd][0]=metal::precise::rsqrt(red*as_type<float>(INV_C)+as_type<float>(EPS)); }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int it=0; it<ITERS; ++it) {
const int grp=simd+it*SIMDS, c0=grp*128+lane*4;
float4 wv;
if (vecNW) { const vec<NW,4> wt=*(const device vec<NW,4>*)(nw+c0); wv=float4(float(wt[0]),float(wt[1]),float(wt[2]),float(wt[3])); }
else { wv=float4(float(nw[c0]),float(nw[c0+1]),float(nw[c0+2]),float(nw[c0+3])); }
for (int r=0; r<BM; ++r) if (r<nRows) {
const float inv=sh[r][0]; const float4 v=yv[r][it];
const vec<Y,4> ov=vec<Y,4>(static_cast<Y>(wv.x*(v.x*inv)),static_cast<Y>(wv.y*(v.y*inv)),static_cast<Y>(wv.z*(v.z*inv)),static_cast<Y>(wv.w*(v.w*inv)));
if (vecY) { *(device vec<Y,4>*)(y+size_t(m0+r)*C+c0)=ov; }
else { device Y* yp=y+size_t(m0+r)*C+c0; yp[0]=ov[0]; yp[1]=ov[1]; yp[2]=ov[2]; yp[3]=ov[3]; }
}
}
"""#,
        ensureRowContiguous: false)

    /// Metal 4.0 NAX `16x32x16` split-weight message gate (`BM=32, BN=64, WM=2, WN=2`, 128 threads,
    /// `62 GPR / 0 B spill / 8 KB TG mem = 3 TGs/core` on applegpu_g17s, zero barriers).
    /// Computes forget from `wf` into `ft_tg` (16 float acc regs), reuses the same 16 acc regs
    /// for gain from `wg`, and fuses `(1 - tanh(f)) * h + tanh(g) * m` in FP32.
    static let messageGateNaxSplitKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_nax_split",
        inputNames: ["g", "wf", "wg", "h", "m"], outputNames: ["y"],
        source: #"""
            constexpr uint WM = 2u;
            constexpr uint WN = 2u;
            threadgroup float ft_tg[WM * WN * 16 * 32];
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            threadgroup float* my_ft = ft_tg + sg * (16u * 32u);
            const uint M = uint(g_shape[0]);
            const uint K = uint(g_shape[1]);
            const uint H = uint(wf_shape[0]);
            const uint r0 = threadgroup_position_in_grid.y * (WM * 16u) + (sg / WN) * 16u;
            const uint c0 = threadgroup_position_in_grid.x * (WN * 32u) + (sg % WN) * 32u;
            if (r0 >= M || c0 >= H) return;
            const short2 fc = dg::coord(lane);
            const uint fcy = uint(fc.y);
            const uint fcx = uint(fc.x);
            {
                vec<float, 8> a0 = 0.0f, a1 = 0.0f;
                _Pragma("clang loop unroll(disable)")
                for (uint k0 = 0u; k0 < K; k0 += 16u) {
                    vec<bfloat, 8> a, b0, b1;
                    const vec<GT, 4> x0 = *(const device vec<GT, 4>*)(g + min(r0 + fcy, M - 1u) * K + k0 + fcx);
                    const vec<GT, 4> x1 = *(const device vec<GT, 4>*)(g + min(r0 + fcy + 8u, M - 1u) * K + k0 + fcx);
                    const vec<WT, 4> v0 = *(const device vec<WT, 4>*)(wf + min(c0 + fcy, H - 1u) * K + k0 + fcx);
                    const vec<WT, 4> v1 = *(const device vec<WT, 4>*)(wf + min(c0 + fcy + 8u, H - 1u) * K + k0 + fcx);
                    const vec<WT, 4> v2 = *(const device vec<WT, 4>*)(wf + min(c0 + 16u + fcy, H - 1u) * K + k0 + fcx);
                    const vec<WT, 4> v3 = *(const device vec<WT, 4>*)(wf + min(c0 + 16u + fcy + 8u, H - 1u) * K + k0 + fcx);
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; j++) {
                        a[j] = bfloat(x0[j]); a[4 + j] = bfloat(x1[j]);
                        b0[j] = bfloat(v0[j]); b0[4 + j] = bfloat(v1[j]);
                        b1[j] = bfloat(v2[j]); b1[4 + j] = bfloat(v3[j]);
                    }
                    dg::mma<bfloat>(a0, a1, a, b0, b1);
                }
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 2u; i++) {
                    *(threadgroup float4*)(my_ft + (fcy + i * 8u) * 32u + fcx) =
                        float4(a0[i * 4u], a0[i * 4u + 1u], a0[i * 4u + 2u], a0[i * 4u + 3u]);
                    *(threadgroup float4*)(my_ft + (fcy + i * 8u) * 32u + 16u + fcx) =
                        float4(a1[i * 4u], a1[i * 4u + 1u], a1[i * 4u + 2u], a1[i * 4u + 3u]);
                }
            }
            vec<float, 8> a0 = 0.0f, a1 = 0.0f;
            _Pragma("clang loop unroll(disable)")
            for (uint k0 = 0u; k0 < K; k0 += 16u) {
                vec<bfloat, 8> a, b0, b1;
                const vec<GT, 4> x0 = *(const device vec<GT, 4>*)(g + min(r0 + fcy, M - 1u) * K + k0 + fcx);
                const vec<GT, 4> x1 = *(const device vec<GT, 4>*)(g + min(r0 + fcy + 8u, M - 1u) * K + k0 + fcx);
                const vec<WT, 4> v0 = *(const device vec<WT, 4>*)(wg + min(c0 + fcy, H - 1u) * K + k0 + fcx);
                const vec<WT, 4> v1 = *(const device vec<WT, 4>*)(wg + min(c0 + fcy + 8u, H - 1u) * K + k0 + fcx);
                const vec<WT, 4> v2 = *(const device vec<WT, 4>*)(wg + min(c0 + 16u + fcy, H - 1u) * K + k0 + fcx);
                const vec<WT, 4> v3 = *(const device vec<WT, 4>*)(wg + min(c0 + 16u + fcy + 8u, H - 1u) * K + k0 + fcx);
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; j++) {
                    a[j] = bfloat(x0[j]); a[4 + j] = bfloat(x1[j]);
                    b0[j] = bfloat(v0[j]); b0[4 + j] = bfloat(v1[j]);
                    b1[j] = bfloat(v2[j]); b1[4 + j] = bfloat(v3[j]);
                }
                dg::mma<bfloat>(a0, a1, a, b0, b1);
            }
            _Pragma("clang loop unroll(disable)")
            for (uint q = 0u; q < 2u; q++) {
                const uint n = c0 + q * 16u + fcx;
                const vec<float, 8> gv = (q == 0u) ? a0 : a1;
                _Pragma("clang loop unroll(disable)")
                for (uint i = 0u; i < 2u; i++) {
                    const uint r = r0 + fcy + i * 8u;
                    if (r >= M || n >= H) continue;
                    const size_t rb = size_t(r) * H + n;
                    const float4 f4 = *(const threadgroup float4*)(my_ft + (fcy + i * 8u) * 32u + q * 16u + fcx);
                    const float4 g4 = (i == 0u)
                        ? float4(gv[0], gv[1], gv[2], gv[3])
                        : float4(gv[4], gv[5], gv[6], gv[7]);
                    if (n + 3u < H) {
                        const float4 hv = *(const device float4*)(h + rb);
                        const float4 mv = *(const device float4*)(m + rb);
                        float4 ov;
                        for (int j = 0; j < 4; j++) {
                            ov[j] = (1.0f - metal::precise::tanh(f4[j])) * hv[j]
                                + metal::precise::tanh(g4[j]) * mv[j];
                        }
                        *(device float4*)(y + rb) = ov;
                    } else {
                        for (uint j = 0u; j < 4u && n + j < H; j++) {
                            y[rb + j] = (1.0f - metal::precise::tanh(f4[j])) * h[rb + j]
                                + metal::precise::tanh(g4[j]) * m[rb + j];
                        }
                    }
                }
            }
            """#,
        header: Inkling2PrefillGEMM.header, ensureRowContiguous: true)
}
