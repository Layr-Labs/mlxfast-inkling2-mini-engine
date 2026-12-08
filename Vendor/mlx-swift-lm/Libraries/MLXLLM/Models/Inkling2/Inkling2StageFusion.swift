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
    /// `DARKBLOOM_INKLING2_STAGE_FUSION=0` keeps the chains.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STAGE_FUSION"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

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

        // `[C, kernel]`: index `kernel - 1` weights the current token.
        let taps = module.weight.reshaped(c, kernel).asType(.float32)
        // The constant the chain traces: `sqrt(Float(kernel + 1))`.
        let divisor = sqrt(Float(kernel + 1))
        let template: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
            ("TAIL", tailCode), ("DIV", bits(divisor)),
        ]
        if l >= 16, c % 4 == 0, kernel <= 8 {
            let bt = 32
            let chunks = (l + bt - 1) / bt
            let key = Key(
                kind: 2, types: [x.dtype, other.dtype, outputType],
                values: [kernel, b, l, c, tailCode])
            let launch = launches.launch(key) {
                convolutionPrefillKernel.prepare(
                    template: template + [("BT", bt)],
                    grid: (((c / 4) + 63) / 64 * 64, chunks * b, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]],
                    outputDTypes: [outputType, x.dtype])
            }
            let out = launch([x, previous, taps, other])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }
        let key = Key(
            kind: 0, types: [x.dtype, other.dtype, outputType],
            values: [kernel, b, l, c, tailCode])
        let launch = launches.launch(key) {
            convolutionKernel.prepare(
                template: template,
                grid: (((c + 3) / 4 + 63) / 64 * 64, (b * l + 3) / 4 * 4, 1),
                threadGroup: (64, 4, 1),
                outputShapes: [[b, l, c], [b, kernel - 1, c]],
                outputDTypes: [outputType, x.dtype])
        }
        let out = launch([x, previous, taps, other])
        state.setConvState(slot: slot, kind, out[1], input: x)
        return (out[0], out[1])
    }

    /// A message gate after its rank-`r` input `g`: the FP32 products with
    /// `fused` = `[forget; gain]` (`[2 * hidden, r]`), then
    /// `(1 - tanh(f)) * h + tanh(g) * m`. `g` `[..., r]`, `h` and `m`
    /// `[..., hidden]`, all FP32. Returns `h`'s shape in FP32, or nil when the
    /// chain would not take `Inkling2ExactFP32`'s kernel and the compiled tail.
    static func messageGate(_ g: MLXArray, fused: MLXArray, h: MLXArray, m: MLXArray)
        -> MLXArray?
    {
        guard active, !Inkling2RowExact.active, Inkling2ExactFP32.active, fused.ndim == 2,
            (g.dtype == .float32 || g.dtype == .bfloat16), fused.dtype == .float32,
            h.dtype == .float32, m.dtype == .float32, h.shape == m.shape
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        guard fused.dim(0) == 2 * hidden, fused.dim(0) >= 16, h.dim(-1) == hidden,
            g.dim(-1) == rank, rank > 0, rows > 0, g.size == rows * rank
        else { return nil }
        let useXBF16 = g.dtype == .bfloat16
        let bf16 = Inkling2ExactFP32.bf16Cache.bf16Weight(for: fused)
        let weight = bf16 ?? fused
        let useBF16 = bf16 != nil
        let key = Key(
            kind: 1, types: [g.dtype, weight.dtype],
            values: [rows, hidden, rank, useXBF16 ? 1 : 0, useBF16 ? 1 : 0])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                template: [
                    ("XT", g.dtype), ("XBF16", useXBF16), ("WT", weight.dtype), ("WBF16", useBF16),
                ],
                grid: (((hidden + 63) / 64) * 16, ((rows + 63) / 64) * 16, 1),
                threadGroup: (16, 16, 1), outputShapes: [[rows, hidden]],
                outputDTypes: [.float32])
        }
        let y = launch([
            g.reshaped(rows, rank), weight, h.reshaped(rows, hidden), m.reshaped(rows, hidden),
        ])[0]
        return y.reshaped(h.shape)
    }

    /// Fused prefill attention preparation: replaces 4 separate `Inkling2ProjectionFusion`
    /// launches (`clip(Q)`, `clip(R)`, `conv+clip(K)`, `conv+norm(V)`) with 1 single dispatch
    /// (bit-identical to `Inkling2ProjectionFusion`, cutting 144 launches across 48 visits).
    static func attentionPrep(
        qProducts: MLXArray, rProducts: MLXArray, kProducts: MLXArray, vProducts: MLXArray,
        queryClip: Inkling2ScaledL2Clip, relativeClip: Inkling2ScaledL2Clip, tau: MLXArray?,
        keyConvolution: Module, valueConvolution: Module,
        keyInput: MLXArray, valueInput: MLXArray,
        keyDynamic: MLXArray?, valueDynamic: MLXArray?,
        kvHeads: Int, qkThreshold: Float, eps: Float,
        slot: Int, state: Inkling2StepState
    ) -> (queries: MLXArray, relativeStates: MLXArray, keys: MLXArray, values: MLXArray)? {
        guard active, Inkling2ProjectionFusion.active,
            qProducts.ndim == 3, rProducts.ndim == 3, kProducts.ndim == 3, vProducts.ndim == 3
        else { return nil }
        let dtype = qProducts.dtype
        guard floatTypes.contains(dtype), rProducts.dtype == dtype,
            kProducts.dtype == dtype, vProducts.dtype == dtype
        else { return nil }
        let (b, l) = (qProducts.dim(0), qProducts.dim(1))
        let qScale = contiguous(queryClip.scale)
        let rScale = contiguous(relativeClip.scale)
        guard qScale.ndim == 2, rScale.ndim == 2,
            qScale.dtype == dtype, rScale.dtype == dtype
        else { return nil }
        let heads = qScale.dim(0)
        let dRel = rScale.dim(1)
        let cKV = kvHeads * 128
        guard qScale.dim(1) == 128, dRel <= Inkling2ProjectionFusion.smallRow,
            rScale.dim(0) == heads,
            qProducts.shape == [b, l, heads * 128],
            rProducts.shape == [b, l, heads * dRel],
            kProducts.shape == [b, l, cKV],
            vProducts.shape == [b, l, cKV],
            b * l * kvHeads >= Inkling2ProjectionFusion.simpleReductionRows
        else { return nil }

        let kernel: Int
        let isDyn: Bool
        let kTaps: MLXArray
        let vTaps: MLXArray
        let kDynArr: MLXArray
        let vDynArr: MLXArray
        if let kd = keyConvolution as? Inkling2DynamicShortConvolution,
            let vd = valueConvolution as? Inkling2DynamicShortConvolution
        {
            guard kd.kernel == vd.kernel, kd.kernel >= 2, kd.kernel <= 8,
                kd.heads == kvHeads, vd.heads == kvHeads,
                kd.staticWeight.shape == [kd.kernel, cKV],
                vd.staticWeight.shape == [vd.kernel, cKV]
            else { return nil }
            let kp =
                keyDynamic ?? Inkling2RowExact.matmul(keyInput, transposedWeight: kd.weightProjection)
            let vp =
                valueDynamic
                ?? Inkling2RowExact.matmul(valueInput, transposedWeight: vd.weightProjection)
            guard kp.ndim == 3, vp.ndim == 3, kp.shape == [b, l, kvHeads * kd.kernel],
                vp.shape == [b, l, kvHeads * vd.kernel], kp.dtype == dtype, vp.dtype == dtype
            else { return nil }
            kernel = kd.kernel
            isDyn = true
            kTaps = contiguous(kd.staticWeight.asType(.float32))
            vTaps = contiguous(vd.staticWeight.asType(.float32))
            kDynArr = kp
            vDynArr = vp
        } else if let ks = keyConvolution as? Inkling2ShortConvolution,
            let vs = valueConvolution as? Inkling2ShortConvolution
        {
            guard ks.kernel == vs.kernel, ks.kernel >= 2, ks.kernel <= 8,
                ks.weight.size == cKV * ks.kernel, vs.weight.size == cKV * vs.kernel
            else { return nil }
            kernel = ks.kernel
            isDyn = false
            kTaps = contiguous(ks.weight.reshaped(cKV, kernel).asType(.float32))
            vTaps = contiguous(vs.weight.reshaped(cKV, kernel).asType(.float32))
            kDynArr = constants.dummy(dtype)
            vDynArr = constants.dummy(dtype)
        } else {
            return nil
        }

        let kStored = state.convState(slot: slot, .key)
        let vStored = state.convState(slot: slot, .value)
        let hasPrev = kStored != nil && vStored != nil
        if (kStored != nil) != (vStored != nil) { return nil }
        let kPrev: MLXArray
        let vPrev: MLXArray
        if let ks = kStored, let vs = vStored {
            guard ks.shape == [b, kernel - 1, cKV], vs.shape == [b, kernel - 1, cKV],
                ks.dtype == dtype, vs.dtype == dtype
            else { return nil }
            kPrev = contiguous(ks)
            vPrev = contiguous(vs)
        } else {
            kPrev = constants.dummy(dtype)
            vPrev = constants.dummy(dtype)
        }

        var tauMode = 0
        var tauValues = constants.floats
        if let tau {
            guard tau.dtype == .float32, tau.size == l || tau.size == b * l else { return nil }
            tauMode = tau.size == l ? 1 : 2
            tauValues = contiguous(tau.reshaped(-1))
        }

        let divisor = sqrt(Float(isDyn ? 2 * kernel + 1 : kernel + 1))
        let nQ = b * l * heads
        let nK = b * l * kvHeads
        let nRSG = (nQ + 31) / 32
        let totalSG = nQ + 2 * nK + nRSG
        let gridThreads = ((totalSG + 7) / 8) * 256
        let template: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("B", b), ("L", l), ("H", heads), ("KVH", kvHeads),
            ("DREL", dRel), ("K", kernel), ("DYN", isDyn), ("HAS_PREV", hasPrev),
            ("TAU", tauMode), ("QTHR", bits(queryClip.threshold)),
            ("RTHR", bits(relativeClip.threshold)), ("KTHR", bits(qkThreshold)),
            ("VEPS", bits(eps)), ("CEPS", bits(Inkling2ProjectionFusion.clipEpsilon)),
            ("DIV", bits(divisor)), ("INV", bits(1.0 / 128.0)),
        ]
        let key = Key(
            kind: 4, types: [dtype],
            values: [
                b, l, heads, kvHeads, dRel, kernel, isDyn ? 1 : 0, hasPrev ? 1 : 0, tauMode,
                bits(queryClip.threshold), bits(relativeClip.threshold), bits(qkThreshold),
                bits(eps),
            ])
        let launch = launches.launch(key) {
            attentionPrepKernel.prepare(
                template: template, grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [
                    [b, l, heads, 128], [b, l, heads, dRel],
                    [b, l, kvHeads, 128], [b, l, kvHeads, 128],
                    [b, kernel - 1, cKV], [b, kernel - 1, cKV],
                ],
                outputDTypes: [dtype, dtype, dtype, dtype, dtype, dtype])
        }
        let out = launch([
            qProducts, rProducts, kProducts, vProducts, qScale, rScale,
            kPrev, vPrev, kTaps, vTaps, kDynArr, vDynArr, tauValues, constants.zeros,
        ])
        state.setConvState(slot: slot, .key, out[4], input: kProducts)
        state.setConvState(slot: slot, .value, out[5], input: vProducts)
        return (out[0], out[1], out[2], out[3])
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
        private let lock = NSLock()
        private var dummies: [DType: MLXArray] = [:]
        // Eight elements: smaller inputs bind in the constant address space.
        let floats: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8))
            eval(a)
            return a
        }()
        let zeros: MLXArray = {
            let a = MLXArray([UInt32](repeating: 0, count: 8))
            eval(a)
            return a
        }()

        func dummy(_ dtype: DType) -> MLXArray {
            lock.withLock {
                if let a = dummies[dtype] { return a }
                let a = MLXArray.zeros([8], dtype: dtype)
                eval(a)
                dummies[dtype] = a
                return a
            }
        }
    }

    static let constants = Constants()

    // MARK: - Kernels

    /// Static short convolution of `prev ++ x` (taps `[C, K]`) rounded to `T`,
    /// then the tail: TAIL 0 the value in FP32, TAIL 1 `float(other) + value`,
    /// TAIL 2 `other + value` rounded to `Y`. One thread per token and four
    /// channels. The threads of each row's last token also write the next
    /// state: rows `L ..< L + K - 1` of `prev ++ x`.
    static let convolutionKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
            const int L = x_shape[1];
            const int C = x_shape[2];
            const int token = int(thread_position_in_grid.y);
            const int c0 = int(thread_position_in_grid.x) * 4;
            if (token >= x_shape[0] * L || c0 >= C) {
                return;
            }
            const int b = token / L;
            const int t = token - b * L;
            const int64_t xb = int64_t(b) * x_strides[0];
            const int64_t pb = int64_t(b) * prev_strides[0];
            for (int i = 0; i < 4 && c0 + i < C; ++i) {
                const int c = c0 + i;
                float acc = 0.0f;
                for (int j = 0; j < K; ++j) {
                    // Tap j reads row t + j of the context.
                    const int r = t + j;
                    const float window = r < K - 1
                        ? static_cast<float>(prev[pb + r * prev_strides[1] + c * prev_strides[2]])
                        : static_cast<float>(
                            x[xb + int64_t(r - (K - 1)) * x_strides[1] + c * x_strides[2]]);
                    const float tap = taps[c * taps_strides[0] + j * taps_strides[1]];
                    const float term = window * tap;
                    if (j == 0) {
                        acc = term;
                    } else {
                        acc = acc + term;
                    }
                }
                const float xv = static_cast<float>(
                    x[xb + int64_t(t) * x_strides[1] + c * x_strides[2]]);
                const float sum = acc + xv;
                const float conv = sum / as_type<float>(DIV);
                float value = static_cast<float>(static_cast<T>(conv));
                if (TAIL != 0) {
                    const float ov = static_cast<float>(other[int64_t(b) * other_strides[0]
                        + int64_t(t) * other_strides[1] + c * other_strides[2]]);
                    value = ov + value;
                }
                y[int64_t(token) * C + c] = static_cast<Y>(value);
                if (t == L - 1) {
                    for (int r = 0; r < K - 1; ++r) {
                        const int q = L + r;
                        const T carried = q < K - 1
                            ? prev[pb + q * prev_strides[1] + c * prev_strides[2]]
                            : x[xb + int64_t(q - (K - 1)) * x_strides[1] + c * x_strides[2]];
                        next[(int64_t(b) * (K - 1) + r) * C + c] = carried;
                    }
                }
            }
            """#,
        ensureRowContiguous: false)

    /// Streaming prefill short convolution (L >= 16, C % 4 == 0): caches K taps and
    /// the K-1 rolling token window in registers across BT tokens per threadgroup,
    /// reading each x[t] and other[t] once via 4-element vector loads (bit-identical
    /// to `convolutionKernel`).
    static let convolutionPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution_prefill",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
            #pragma clang fp contract(off)
            const int B = x_shape[0];
            const int L = x_shape[1];
            const int C = x_shape[2];
            const int c0 = int(thread_position_in_grid.x) * 4;
            if (c0 >= C) return;
            const int chunksPerRow = (L + BT - 1) / BT;
            const int chunkY = int(threadgroup_position_in_grid.y);
            const int b = chunkY / chunksPerRow;
            const int chunk = chunkY - b * chunksPerRow;
            if (b >= B) return;
            const int t0 = chunk * BT;
            const int tEnd = min(L, t0 + BT);
            constexpr int HM = K - 1;
            const float divVal = as_type<float>(DIV);

            float4 tapW[K];
            for (int j = 0; j < K; ++j) {
                tapW[j] = float4(
                    taps[(c0 + 0) * K + j],
                    taps[(c0 + 1) * K + j],
                    taps[(c0 + 2) * K + j],
                    taps[(c0 + 3) * K + j]);
            }

            float4 win[HM];
            for (int h = 0; h < HM; ++h) {
                const int r = t0 + h;
                if (r < HM) {
                    const vec<T, 4> pv = *(const device vec<T, 4>*)(
                        prev + size_t(b * HM + r) * C + c0);
                    win[h] = float4(float(pv[0]), float(pv[1]), float(pv[2]), float(pv[3]));
                } else {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(
                        x + size_t(b * L + (r - HM)) * C + c0);
                    win[h] = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                }
            }

            for (int t = t0; t < tEnd; ++t) {
                const size_t tokOff = size_t(b * L + t) * C + c0;
                const vec<T, 4> xv = *(const device vec<T, 4>*)(x + tokOff);
                const float4 cur = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
                float4 acc = win[0] * tapW[0];
                for (int j = 1; j < HM; ++j) {
                    acc = acc + (win[j] * tapW[j]);
                }
                acc = acc + (cur * tapW[HM]);
                const float4 conv = (acc + cur) / divVal;
                float4 val = float4(
                    float(static_cast<T>(conv.x)),
                    float(static_cast<T>(conv.y)),
                    float(static_cast<T>(conv.z)),
                    float(static_cast<T>(conv.w)));
                if (TAIL != 0) {
                    const vec<O, 4> ov = *(const device vec<O, 4>*)(other + tokOff);
                    val = float4(float(ov[0]), float(ov[1]), float(ov[2]), float(ov[3])) + val;
                }
                vec<Y, 4> outv;
                outv[0] = static_cast<Y>(val.x);
                outv[1] = static_cast<Y>(val.y);
                outv[2] = static_cast<Y>(val.z);
                outv[3] = static_cast<Y>(val.w);
                *(device vec<Y, 4>*)(y + tokOff) = outv;
                for (int j = 0; j < HM - 1; ++j) {
                    win[j] = win[j + 1];
                }
                win[HM - 1] = cur;
            }

            if (tEnd == L) {
                for (int r = 0; r < HM; ++r) {
                    vec<T, 4> st;
                    st[0] = static_cast<T>(win[r].x);
                    st[1] = static_cast<T>(win[r].y);
                    st[2] = static_cast<T>(win[r].z);
                    st[3] = static_cast<T>(win[r].w);
                    *(device vec<T, 4>*)(next + size_t(b * HM + r) * C + c0) = st;
                }
            }
            """#,
        ensureRowContiguous: true)

    /// `Inkling2ExactFP32`'s tile with two folds per output (forget row `n`
    /// and gain row `N + n` of `w`), then the tail on the thread's 4 x 4
    /// outputs with MLX's `tanh`.
    static let messageGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate", inputNames: ["x", "w", "h", "m"],
        outputNames: ["y"],
        source: #"""
            #pragma clang fp contract(off)
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int BK = 16;
            threadgroup float xs[BK][BM + 1];
            threadgroup float wf[BK][BN + 1];
            threadgroup float wg[BK][BN + 1];
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int N = w_shape[0] / 2;
            const int tx = thread_position_in_threadgroup.x;
            const int ty = thread_position_in_threadgroup.y;
            const int tid = ty * 16 + tx;
            const int m0 = threadgroup_position_in_grid.y * BM;
            const int n0 = threadgroup_position_in_grid.x * BN;
            float af[4][4];
            float ag[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    af[i][j] = 0.0f;
                    ag[i][j] = 0.0f;
                }
            }
            const bool kVec = (K & 3) == 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                if (kVec && k0 + BK <= K) {
                    const int r = tid >> 2;
                    const int c = (tid & 3) << 2;
                    const int gm = m0 + r;
                    if (gm < M) {
                        if (XBF16) {
                            const ushort4 rx = *(const device ushort4*)(x + size_t(gm) * K + k0 + c);
                            xs[c + 0][r] = as_type<float>(uint(rx.x) << 16);
                            xs[c + 1][r] = as_type<float>(uint(rx.y) << 16);
                            xs[c + 2][r] = as_type<float>(uint(rx.z) << 16);
                            xs[c + 3][r] = as_type<float>(uint(rx.w) << 16);
                        } else {
                            const float4 vx = *(const device float4*)(x + size_t(gm) * K + k0 + c);
                            xs[c + 0][r] = vx.x;
                            xs[c + 1][r] = vx.y;
                            xs[c + 2][r] = vx.z;
                            xs[c + 3][r] = vx.w;
                        }
                    } else {
                        xs[c + 0][r] = 0.0f;
                        xs[c + 1][r] = 0.0f;
                        xs[c + 2][r] = 0.0f;
                        xs[c + 3][r] = 0.0f;
                    }
                    const int gn = n0 + r;
                    if (gn < N) {
                        if (WBF16) {
                            const ushort4 rf = *(const device ushort4*)(w + size_t(gn) * K + k0 + c);
                            const ushort4 rg = *(const device ushort4*)(w + size_t(N + gn) * K + k0 + c);
                            wf[c + 0][r] = as_type<float>(uint(rf.x) << 16);
                            wf[c + 1][r] = as_type<float>(uint(rf.y) << 16);
                            wf[c + 2][r] = as_type<float>(uint(rf.z) << 16);
                            wf[c + 3][r] = as_type<float>(uint(rf.w) << 16);
                            wg[c + 0][r] = as_type<float>(uint(rg.x) << 16);
                            wg[c + 1][r] = as_type<float>(uint(rg.y) << 16);
                            wg[c + 2][r] = as_type<float>(uint(rg.z) << 16);
                            wg[c + 3][r] = as_type<float>(uint(rg.w) << 16);
                        } else {
                            const float4 vwf = *(const device float4*)(w + size_t(gn) * K + k0 + c);
                            const float4 vwg = *(const device float4*)(w + size_t(N + gn) * K + k0 + c);
                            wf[c + 0][r] = vwf.x;
                            wf[c + 1][r] = vwf.y;
                            wf[c + 2][r] = vwf.z;
                            wf[c + 3][r] = vwf.w;
                            wg[c + 0][r] = vwg.x;
                            wg[c + 1][r] = vwg.y;
                            wg[c + 2][r] = vwg.z;
                            wg[c + 3][r] = vwg.w;
                        }
                    } else {
                        wf[c + 0][r] = 0.0f;
                        wf[c + 1][r] = 0.0f;
                        wf[c + 2][r] = 0.0f;
                        wf[c + 3][r] = 0.0f;
                        wg[c + 0][r] = 0.0f;
                        wg[c + 1][r] = 0.0f;
                        wg[c + 2][r] = 0.0f;
                        wg[c + 3][r] = 0.0f;
                    }
                } else {
                    for (int e = tid; e < BM * BK; e += 256) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gm = m0 + r;
                        const int gk = k0 + c;
                        if (gm < M && gk < K) {
                            if (XBF16) {
                                xs[c][r] = as_type<float>(uint(*((const device ushort*)(x + size_t(gm) * K + gk))) << 16);
                            } else {
                                xs[c][r] = x[size_t(gm) * K + gk];
                            }
                        } else {
                            xs[c][r] = 0.0f;
                        }
                    }
                    for (int e = tid; e < BN * BK; e += 256) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gn = n0 + r;
                        const int gk = k0 + c;
                        if (gn < N && gk < K) {
                            if (WBF16) {
                                wf[c][r] = as_type<float>(uint(*((const device ushort*)(w + size_t(gn) * K + gk))) << 16);
                                wg[c][r] = as_type<float>(uint(*((const device ushort*)(w + size_t(N + gn) * K + gk))) << 16);
                            } else {
                                wf[c][r] = w[size_t(gn) * K + gk];
                                wg[c][r] = w[size_t(N + gn) * K + gk];
                            }
                        } else {
                            wf[c][r] = 0.0f;
                            wg[c][r] = 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int kmax = min(BK, K - k0);
                if (kmax == BK) {
                    _Pragma("clang loop unroll(full)")
                    for (int kk = 0; kk < BK; ++kk) {
                        float a[4];
                        float bf[4];
                        float bg[4];
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 4; ++i) {
                            a[i] = xs[kk][ty * 4 + i];
                            bf[i] = wf[kk][tx * 4 + i];
                            bg[i] = wg[kk][tx * 4 + i];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 4; ++i) {
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) {
                                af[i][j] = fma(a[i], bf[j], af[i][j]);
                                ag[i][j] = fma(a[i], bg[j], ag[i][j]);
                            }
                        }
                    }
                } else {
                    for (int kk = 0; kk < kmax; ++kk) {
                        float a[4];
                        float bf[4];
                        float bg[4];
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 4; ++i) {
                            a[i] = xs[kk][ty * 4 + i];
                            bf[i] = wf[kk][tx * 4 + i];
                            bg[i] = wg[kk][tx * 4 + i];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 4; ++i) {
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) {
                                af[i][j] = fma(a[i], bf[j], af[i][j]);
                                ag[i][j] = fma(a[i], bg[j], ag[i][j]);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const bool nVec = (N & 3) == 0 && (n0 + tx * 4 + 3 < N);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int gm = m0 + ty * 4 + i;
                if (gm >= M) continue;
                if (nVec) {
                    const size_t off = size_t(gm) * N + (n0 + tx * 4);
                    const float4 hv = *(const device float4*)(h + off);
                    const float4 mv = *(const device float4*)(m + off);
                    float4 outv;
                    outv.x = (1.0f - metal::precise::tanh(af[i][0])) * hv.x + metal::precise::tanh(ag[i][0]) * mv.x;
                    outv.y = (1.0f - metal::precise::tanh(af[i][1])) * hv.y + metal::precise::tanh(ag[i][1]) * mv.y;
                    outv.z = (1.0f - metal::precise::tanh(af[i][2])) * hv.z + metal::precise::tanh(ag[i][2]) * mv.z;
                    outv.w = (1.0f - metal::precise::tanh(af[i][3])) * hv.w + metal::precise::tanh(ag[i][3]) * mv.w;
                    *(device float4*)(y + off) = outv;
                } else {
                    for (int j = 0; j < 4; ++j) {
                        const int gn = n0 + tx * 4 + j;
                        if (gn < N) {
                            const float hv = h[size_t(gm) * N + gn];
                            const float mv = m[size_t(gm) * N + gn];
                            const float keep = 1.0f - metal::precise::tanh(af[i][j]);
                            const float gain = metal::precise::tanh(ag[i][j]);
                            const float left = keep * hv;
                            const float right = gain * mv;
                            y[size_t(gm) * N + gn] = left + right;
                        }
                    }
                }
            }
            """#,
        ensureRowContiguous: true)

    /// Fused prefill attention preparation kernel (26 buffer slots <= 31):
    /// Q scaled-L2 clip, K conv + L2 clip + next state, V conv + RMS norm + next state,
    /// and R scaled-L2 clip in one dispatch. Bit-identical to `Inkling2ProjectionFusion`.
    static let attentionPrepKernel = MLXFast.metalKernel(
        name: "inkling2_stage_attention_prep",
        inputNames: [
            "qp", "rp", "kp", "vp", "qs", "rs",
            "kprev", "vprev", "ktaps", "vtaps", "kdyn", "vdyn", "tau", "zeros",
        ],
        outputNames: ["qy", "ry", "ky", "vy", "knext", "vnext"],
        source: #"""
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(threadgroup_position_in_grid.x) * 8
                + int(simdgroup_index_in_threadgroup);
            constexpr int nQ = B * L * H;
            constexpr int nK = B * L * KVH;
            const uint zero = zeros[0];
            if (sg < nQ) {
                const int token = sg / H;
                const int head = sg - token * H;
                const int b = token / L;
                const int t = token - b * L;
                const int first = lane * 4;
                const int64_t base = b * qp_strides[0] + t * qp_strides[1] + (head * 128 + first) * qp_strides[2];
                const vec<T, 4> sv4 = *(const device vec<T, 4>*)(qs + head * 128 + first);
                vec<T, 4> xv4;
                if (qp_strides[2] == 1 && ((uintptr_t)(qp + base) & (sizeof(vec<T, 4>) - 1)) == 0) {
                    xv4 = *(const device vec<T, 4>*)(qp + base);
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i) { xv4[i] = qp[base + i * qp_strides[2]]; }
                }
                float v[4];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    v[i] = static_cast<float>(xv4[i]) * static_cast<float>(sv4[i]);
                }
                float total = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                    total = square + total;
                }
                total = simd_sum(total);
                const float factor =
                    inkling2_pf_clip_factor(total, as_type<float>(QTHR), as_type<float>(CEPS));
                const int64_t out = int64_t(token) * (H * 128) + head * 128 + first;
                const float tv = (TAU != 0) ? tau[TAU == 1 ? t : token] : 1.0f;
                vec<T, 4> ov4;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    T r = static_cast<T>(v[i] * factor);
                    if (TAU != 0) {
                        const float scaled = static_cast<float>(r) * tv;
                        r = static_cast<T>(scaled);
                    }
                    ov4[i] = r;
                }
                *(device vec<T, 4>*)(qy + out) = ov4;
                return;
            }
            if (sg < nQ + 2 * nK) {
                const bool isV = sg >= nQ + nK;
                const int row = isV ? (sg - nQ - nK) : (sg - nQ);
                const int token = row / KVH;
                const int head = row - token * KVH;
                const int b = token / L;
                const int t = token - b * L;
                constexpr int CKV = KVH * 128;
                const int first = head * 128 + lane * 4;
                const device T* x = isV ? vp : kp;
                const int64_t xs0 = isV ? vp_strides[0] : kp_strides[0];
                const int64_t xs1 = isV ? vp_strides[1] : kp_strides[1];
                const int64_t xs2 = isV ? vp_strides[2] : kp_strides[2];
                const device T* prev = isV ? vprev : kprev;
                const device float* taps = isV ? vtaps : ktaps;
                float v[4];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    const int c = first + i;
                    float acc = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < K; ++j) {
                        const int r = DYN ? t + K - 1 - j : t + j;
                        const float window = r < K - 1
                            ? (HAS_PREV ? static_cast<float>(prev[(int64_t(b) * (K - 1) + r) * CKV + c]) : 0.0f)
                            : static_cast<float>(x[int64_t(b) * xs0 + int64_t(r - (K - 1)) * xs1 + int64_t(c) * xs2]);
                        float tap;
                        if (DYN) {
                            const device T* dyn = isV ? vdyn : kdyn;
                            const int64_t ds0 = isV ? vdyn_strides[0] : kdyn_strides[0];
                            const int64_t ds1 = isV ? vdyn_strides[1] : kdyn_strides[1];
                            const int64_t ds2 = isV ? vdyn_strides[2] : kdyn_strides[2];
                            const float s = taps[j * CKV + c];
                            const float d = static_cast<float>(
                                dyn[int64_t(b) * ds0 + int64_t(t) * ds1 + int64_t(head * K + j) * ds2]);
                            tap = s + d;
                        } else {
                            tap = taps[c * K + j];
                        }
                        const float term = window * tap;
                        acc = (j == 0) ? term : (acc + term);
                    }
                    const float xv = static_cast<float>(x[int64_t(b) * xs0 + int64_t(t) * xs1 + int64_t(c) * xs2]);
                    const float conv = (acc + xv) / as_type<float>(DIV);
                    v[i] = static_cast<float>(static_cast<T>(conv));
                }
                float total = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                    total = square + total;
                }
                total = simd_sum(total);
                float factor;
                if (!isV) {
                    factor = inkling2_pf_clip_factor(total, as_type<float>(KTHR), as_type<float>(CEPS));
                } else {
                    const float mean = total * as_type<float>(INV);
                    const float shifted = mean + as_type<float>(VEPS);
                    factor = metal::precise::rsqrt(shifted);
                }
                const int64_t out = int64_t(token) * CKV + first;
                device T* dst = isV ? vy : ky;
                vec<T, 4> ov4;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    ov4[i] = static_cast<T>(v[i] * factor);
                }
                *(device vec<T, 4>*)(dst + out) = ov4;
                if (t == L - 1) {
                    device T* nxt = isV ? vnext : knext;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i) {
                        const int c = first + i;
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < K - 1; ++r) {
                            const int q = L + r;
                            const T carried = q < K - 1
                                ? (HAS_PREV ? prev[(int64_t(b) * (K - 1) + q) * CKV + c] : T(0))
                                : x[int64_t(b) * xs0 + int64_t(q - (K - 1)) * xs1 + int64_t(c) * xs2];
                            nxt[(int64_t(b) * (K - 1) + r) * CKV + c] = carried;
                        }
                    }
                }
                return;
            }
            const int rRow = (sg - (nQ + 2 * nK)) * 32 + lane;
            if (rRow >= nQ) {
                return;
            }
            const int token = rRow / H;
            const int head = rRow - token * H;
            const int b = token / L;
            const int t = token - b * L;
            const int64_t base = b * rp_strides[0] + t * rp_strides[1] + head * DREL * rp_strides[2];
            float rv[DREL];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < DREL; ++i) {
                const float xv = static_cast<float>(rp[base + i * rp_strides[2]]);
                const float sv = static_cast<float>(rs[head * DREL + i]);
                rv[i] = xv * sv;
            }
            float rtotal = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < DREL; ++i) {
                const float square = inkling2_pf_materialized(rv[i] * rv[i], zero);
                rtotal = square + rtotal;
            }
            const float rfactor =
                inkling2_pf_clip_factor(rtotal, as_type<float>(RTHR), as_type<float>(CEPS));
            const int64_t rout = int64_t(token) * (H * DREL) + head * DREL;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < DREL; ++i) {
                T r = static_cast<T>(rv[i] * rfactor);
                if (TAU != 0) {
                    const float scaled = static_cast<float>(r) * tau[TAU == 1 ? t : token];
                    r = static_cast<T>(scaled);
                }
                ry[rout + i] = r;
            }
            """#,
        header: Inkling2ProjectionFusion.header, ensureRowContiguous: false)
}
