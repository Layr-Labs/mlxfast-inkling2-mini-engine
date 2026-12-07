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

        // Fused MoE prefill combine + postMLP short convolution + residual add:
        // eliminates 48 combineKernel launches and ~226 MB intermediate DRAM traffic
        // while keeping exact ascending-expert-id FP32 accumulation.
        if kind == .postMLP, c % 4 == 0, kernel <= 8, x.dtype == .bfloat16,
            let pending = Inkling2MoEPrefill.takePendingCombine(for: x),
            pending.projected.dtype == .bfloat16,
            pending.indices.dtype == .uint32,
            pending.weights.dtype == .float32,
            pending.projected.shape == [b * l * pending.topK, c],
            pending.indices.size == b * l * pending.topK,
            pending.weights.size == b * l * pending.topK
        {
            let lt = l >= 64 ? 32 : 8
            let chunks = (l + lt - 1) / lt
            let tg = l >= 64 ? 32 : 64
            let template: [(String, any KernelTemplateArg)] = [
                ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
                ("TOPK", pending.topK), ("TAIL", tailCode), ("DIV", bits(divisor)), ("LT", lt),
            ]
            let key = Key(
                kind: 3, types: [x.dtype, other.dtype, outputType],
                values: [kernel, pending.topK, b, l, c, tailCode, lt])
            let launch = launches.launch(key) {
                combineConvolutionKernel.prepare(
                    template: template,
                    grid: ((c / 4 + tg - 1) / tg * tg, b * chunks, 1),
                    threadGroup: (tg, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]],
                    outputDTypes: [outputType, x.dtype])
            }
            let out = launch([
                pending.projected, pending.indices, pending.weights, previous, taps, other,
            ])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }

        // Vectorized sliding-window convolution when C % 4 == 0 and K <= 8:
        // loads each x token once (instead of K+1 times), preloads taps once per
        // 32-token chunk, and uses coalesced 4-wide vector loads/stores.
        if c % 4 == 0, kernel <= 8 {
            let lt = l >= 64 ? 32 : 8
            let chunks = (l + lt - 1) / lt
            let tg = l >= 64 ? 32 : 64
            let template: [(String, any KernelTemplateArg)] = [
                ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
                ("TAIL", tailCode), ("DIV", bits(divisor)), ("LT", lt),
            ]
            let key = Key(
                kind: 2, types: [x.dtype, other.dtype, outputType],
                values: [kernel, b, l, c, tailCode, lt])
            let launch = launches.launch(key) {
                convolutionFastKernel.prepare(
                    template: template,
                    grid: ((c / 4 + tg - 1) / tg * tg, b * chunks, 1),
                    threadGroup: (tg, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]],
                    outputDTypes: [outputType, x.dtype])
            }
            let out = launch([x, previous, taps, other])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }

        let template: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
            ("TAIL", tailCode), ("DIV", bits(divisor)),
        ]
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
            g.dtype == .float32, fused.dtype == .float32, h.dtype == .float32,
            m.dtype == .float32, h.shape == m.shape
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        guard fused.dim(0) == 2 * hidden, fused.dim(0) >= 16, h.dim(-1) == hidden,
            g.dim(-1) == rank, rank > 0, rows > 0, g.size == rows * rank
        else { return nil }
        let vec4K = rank % 4 == 0
        let vec4N = hidden % 4 == 0
        let bf16 = Inkling2ExactFP32.bf16Cache.bf16Weight(for: fused)
        let weight = bf16 ?? fused
        let useBF16 = bf16 != nil
        let key = Key(
            kind: 1, types: [weight.dtype],
            values: [rows, hidden, rank, vec4K ? 1 : 0, vec4N ? 1 : 0, useBF16 ? 1 : 0])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                template: [
                    ("WT", weight.dtype), ("WBF16", useBF16), ("VEC4K", vec4K), ("VEC4N", vec4N),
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
            kTaps = kd.staticWeight.asType(.float32)
            vTaps = vd.staticWeight.asType(.float32)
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
            kTaps = ks.weight.reshaped(cKV, kernel).asType(.float32)
            vTaps = vs.weight.reshaped(cKV, kernel).asType(.float32)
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

    /// Helper for `combineConvolutionKernel`: sums one token's `TOPK` expert
    /// outputs times route weights in FP32 in ascending expert order with
    /// contraction disabled (bit-identical to `Inkling2MoEPrefill.combineKernel`).
    static let combineConvolutionHeader = #"""
        namespace ink2_sf {
        using namespace metal;

        template <typename T, int TOPK>
        inline vec<T, 4> combine4(
            const device T* proj, const device uint* idx, const device float* wts,
            int token, int c0, int C)
        {
            #pragma clang fp contract(off)
            uint e[TOPK];
            int ord[TOPK];
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < TOPK; ++s) e[s] = idx[token * TOPK + s];
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < TOPK; ++s) {
                int rank = 0;
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < TOPK; ++q) {
                    rank += (e[q] < e[s] || (e[q] == e[s] && q < s)) ? 1 : 0;
                }
                ord[rank] = s;
            }
            float4 sum = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                const int s = ord[k];
                const vec<T, 4> v = *(const device vec<T, 4>*)(proj + size_t(token * TOPK + s) * C + c0);
                const float wt = wts[token * TOPK + s];
                float4 p;
                p.x = float(v[0]) * wt;
                p.y = float(v[1]) * wt;
                p.z = float(v[2]) * wt;
                p.w = float(v[3]) * wt;
                sum = sum + p;
            }
            vec<T, 4> o;
            o[0] = static_cast<T>(sum.x);
            o[1] = static_cast<T>(sum.y);
            o[2] = static_cast<T>(sum.z);
            o[3] = static_cast<T>(sum.w);
            return o;
        }
        } // namespace ink2_sf

        """#

    /// Fused MoE combine + postMLP short convolution + residual add. Each thread
    /// owns 4 contiguous channels over a chunk of `LT` consecutive tokens, holding
    /// the `K - 1` sliding window in registers so each token's combine runs once.
    static let combineConvolutionKernel = MLXFast.metalKernel(
        name: "inkling2_stage_combine_convolution",
        inputNames: ["proj", "idx", "wts", "prev", "taps", "other"],
        outputNames: ["y", "next"],
        source: #"""
            const int B = prev_shape[0];
            const int C = prev_shape[2];
            const int L = proj_shape[0] / (B * TOPK);
            const int c0 = int(thread_position_in_grid.x) * 4;
            const int chunks = (L + LT - 1) / LT;
            const int gy = int(thread_position_in_grid.y);
            if (c0 >= C || gy >= B * chunks) {
                return;
            }
            const int b = gy / chunks;
            const int t0 = (gy - b * chunks) * LT;
            const int t1 = min(L, t0 + LT);
            const float invDiv = as_type<float>(DIV);
            float4 tap[K];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < K; ++j) {
                tap[j] = float4(
                    taps[size_t(c0 + 0) * K + j],
                    taps[size_t(c0 + 1) * K + j],
                    taps[size_t(c0 + 2) * K + j],
                    taps[size_t(c0 + 3) * K + j]);
            }
            vec<T, 4> win[K - 1];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < K - 1; ++j) {
                const int r = t0 + j;
                if (r < K - 1) {
                    win[j] = *(const device vec<T, 4>*)(prev + (size_t(b) * (K - 1) + r) * C + c0);
                } else {
                    win[j] = ink2_sf::combine4<T, TOPK>(proj, idx, wts, b * L + (r - (K - 1)), c0, C);
                }
            }
            for (int t = t0; t < t1; ++t) {
                const int tok = b * L + t;
                const vec<T, 4> cur = ink2_sf::combine4<T, TOPK>(proj, idx, wts, tok, c0, C);
                float4 acc = float4(float(win[0][0]), float(win[0][1]), float(win[0][2]), float(win[0][3])) * tap[0];
                _Pragma("clang loop unroll(full)")
                for (int j = 1; j < K - 1; ++j) {
                    const float4 wv = float4(float(win[j][0]), float(win[j][1]), float(win[j][2]), float(win[j][3]));
                    const float4 term = wv * tap[j];
                    acc = acc + term;
                }
                const float4 xv = float4(float(cur[0]), float(cur[1]), float(cur[2]), float(cur[3]));
                const float4 lastTerm = xv * tap[K - 1];
                acc = acc + lastTerm;
                const float4 conv = (acc + xv) / invDiv;
                vec<T, 4> rt;
                rt[0] = static_cast<T>(conv.x);
                rt[1] = static_cast<T>(conv.y);
                rt[2] = static_cast<T>(conv.z);
                rt[3] = static_cast<T>(conv.w);
                float4 value = float4(float(rt[0]), float(rt[1]), float(rt[2]), float(rt[3]));
                if (TAIL != 0) {
                    const vec<O, 4> ov = *(const device vec<O, 4>*)(other + size_t(tok) * C + c0);
                    value = float4(float(ov[0]), float(ov[1]), float(ov[2]), float(ov[3])) + value;
                }
                vec<Y, 4> yo;
                yo[0] = static_cast<Y>(value.x);
                yo[1] = static_cast<Y>(value.y);
                yo[2] = static_cast<Y>(value.z);
                yo[3] = static_cast<Y>(value.w);
                *(device vec<Y, 4>*)(y + size_t(tok) * C + c0) = yo;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < K - 2; ++j) win[j] = win[j + 1];
                win[K - 2] = cur;
            }
            if (t1 == L) {
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < K - 1; ++r) {
                    *(device vec<T, 4>*)(next + (size_t(b) * (K - 1) + r) * C + c0) = win[r];
                }
            }
            """#,
        header: combineConvolutionHeader,
        ensureRowContiguous: true)

    /// Vectorized sliding-window short convolution (`C % 4 == 0, K <= 8`):
    /// bit-identical to `convolutionKernel`, loading each input token once per chunk.
    static let convolutionFastKernel = MLXFast.metalKernel(
        name: "inkling2_stage_convolution_fast",
        inputNames: ["x", "prev", "taps", "other"], outputNames: ["y", "next"],
        source: #"""
            const int B = x_shape[0];
            const int L = x_shape[1];
            const int C = x_shape[2];
            const int c0 = int(thread_position_in_grid.x) * 4;
            const int chunks = (L + LT - 1) / LT;
            const int gy = int(thread_position_in_grid.y);
            if (c0 >= C || gy >= B * chunks) {
                return;
            }
            const int b = gy / chunks;
            const int t0 = (gy - b * chunks) * LT;
            const int t1 = min(L, t0 + LT);
            const float invDiv = as_type<float>(DIV);
            float4 tap[K];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < K; ++j) {
                tap[j] = float4(
                    taps[size_t(c0 + 0) * K + j],
                    taps[size_t(c0 + 1) * K + j],
                    taps[size_t(c0 + 2) * K + j],
                    taps[size_t(c0 + 3) * K + j]);
            }
            vec<T, 4> win[K - 1];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < K - 1; ++j) {
                const int r = t0 + j;
                if (r < K - 1) {
                    win[j] = *(const device vec<T, 4>*)(prev + (size_t(b) * (K - 1) + r) * C + c0);
                } else {
                    win[j] = *(const device vec<T, 4>*)(x + (size_t(b) * L + (r - (K - 1))) * C + c0);
                }
            }
            for (int t = t0; t < t1; ++t) {
                const int tok = b * L + t;
                const vec<T, 4> cur = *(const device vec<T, 4>*)(x + size_t(tok) * C + c0);
                float4 acc = float4(float(win[0][0]), float(win[0][1]), float(win[0][2]), float(win[0][3])) * tap[0];
                _Pragma("clang loop unroll(full)")
                for (int j = 1; j < K - 1; ++j) {
                    const float4 wv = float4(float(win[j][0]), float(win[j][1]), float(win[j][2]), float(win[j][3]));
                    const float4 term = wv * tap[j];
                    acc = acc + term;
                }
                const float4 xv = float4(float(cur[0]), float(cur[1]), float(cur[2]), float(cur[3]));
                const float4 lastTerm = xv * tap[K - 1];
                acc = acc + lastTerm;
                const float4 conv = (acc + xv) / invDiv;
                vec<T, 4> rt;
                rt[0] = static_cast<T>(conv.x);
                rt[1] = static_cast<T>(conv.y);
                rt[2] = static_cast<T>(conv.z);
                rt[3] = static_cast<T>(conv.w);
                float4 value = float4(float(rt[0]), float(rt[1]), float(rt[2]), float(rt[3]));
                if (TAIL != 0) {
                    const vec<O, 4> ov = *(const device vec<O, 4>*)(other + size_t(tok) * C + c0);
                    value = float4(float(ov[0]), float(ov[1]), float(ov[2]), float(ov[3])) + value;
                }
                vec<Y, 4> yo;
                yo[0] = static_cast<Y>(value.x);
                yo[1] = static_cast<Y>(value.y);
                yo[2] = static_cast<Y>(value.z);
                yo[3] = static_cast<Y>(value.w);
                *(device vec<Y, 4>*)(y + size_t(tok) * C + c0) = yo;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < K - 2; ++j) win[j] = win[j + 1];
                win[K - 2] = cur;
            }
            if (t1 == L) {
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < K - 1; ++r) {
                    *(device vec<T, 4>*)(next + (size_t(b) * (K - 1) + r) * C + c0) = win[r];
                }
            }
            """#,
        ensureRowContiguous: true)

    /// `Inkling2ExactFP32`'s tile with two folds per output (forget row `n`
    /// and gain row `N + n` of `w`), then the tail on the thread's 4 x 4
    /// outputs with MLX's `tanh`. Supports exact BF16 weight reads (`WBF16`),
    /// padded bank-conflict-free shared tiles, and 4-wide vector loads/stores.
    static let messageGateKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate", inputNames: ["x", "w", "h", "m"],
        outputNames: ["y"],
        source: #"""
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
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                    af[i][j] = 0.0f;
                    ag[i][j] = 0.0f;
                }
            }
            for (int k0 = 0; k0 < K; k0 += BK) {
                if (VEC4K) {
                    constexpr int BKV = BK / 4;
                    const int r = tid / BKV;
                    const int cv = tid % BKV;
                    const int gk = k0 + cv * 4;
                    const int gm = m0 + r;
                    const float4 xv = (gm < M && gk < K)
                        ? *(const device float4*)(x + size_t(gm) * K + gk)
                        : float4(0.0f);
                    xs[cv * 4 + 0][r] = xv.x;
                    xs[cv * 4 + 1][r] = xv.y;
                    xs[cv * 4 + 2][r] = xv.z;
                    xs[cv * 4 + 3][r] = xv.w;
                    const int gn = n0 + r;
                    if (gn < N && gk < K) {
                        if (WBF16) {
                            const ushort4 rf = *(const device ushort4*)(w + size_t(gn) * K + gk);
                            const ushort4 rg = *(const device ushort4*)(w + size_t(N + gn) * K + gk);
                            wf[cv * 4 + 0][r] = as_type<float>(uint(rf.x) << 16);
                            wf[cv * 4 + 1][r] = as_type<float>(uint(rf.y) << 16);
                            wf[cv * 4 + 2][r] = as_type<float>(uint(rf.z) << 16);
                            wf[cv * 4 + 3][r] = as_type<float>(uint(rf.w) << 16);
                            wg[cv * 4 + 0][r] = as_type<float>(uint(rg.x) << 16);
                            wg[cv * 4 + 1][r] = as_type<float>(uint(rg.y) << 16);
                            wg[cv * 4 + 2][r] = as_type<float>(uint(rg.z) << 16);
                            wg[cv * 4 + 3][r] = as_type<float>(uint(rg.w) << 16);
                        } else {
                            const float4 vf = *(const device float4*)(w + size_t(gn) * K + gk);
                            const float4 vg = *(const device float4*)(w + size_t(N + gn) * K + gk);
                            wf[cv * 4 + 0][r] = vf.x;
                            wf[cv * 4 + 1][r] = vf.y;
                            wf[cv * 4 + 2][r] = vf.z;
                            wf[cv * 4 + 3][r] = vf.w;
                            wg[cv * 4 + 0][r] = vg.x;
                            wg[cv * 4 + 1][r] = vg.y;
                            wg[cv * 4 + 2][r] = vg.z;
                            wg[cv * 4 + 3][r] = vg.w;
                        }
                    } else {
                        wf[cv * 4 + 0][r] = 0.0f;
                        wf[cv * 4 + 1][r] = 0.0f;
                        wf[cv * 4 + 2][r] = 0.0f;
                        wf[cv * 4 + 3][r] = 0.0f;
                        wg[cv * 4 + 0][r] = 0.0f;
                        wg[cv * 4 + 1][r] = 0.0f;
                        wg[cv * 4 + 2][r] = 0.0f;
                        wg[cv * 4 + 3][r] = 0.0f;
                    }
                } else {
                    for (int e = tid; e < BM * BK; e += 256) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gm = m0 + r;
                        const int gk = k0 + c;
                        xs[c][r] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : 0.0f;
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
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (VEC4N) {
                const int gn0 = n0 + tx * 4;
                if (gn0 < N) {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i) {
                        const int gm = m0 + ty * 4 + i;
                        if (gm < M) {
                            const size_t off = size_t(gm) * N + gn0;
                            const float4 hv = *(const device float4*)(h + off);
                            const float4 mv = *(const device float4*)(m + off);
                            float4 out;
                            const float keep0 = 1.0f - metal::precise::tanh(af[i][0]);
                            const float gain0 = metal::precise::tanh(ag[i][0]);
                            const float left0 = keep0 * hv.x;
                            const float right0 = gain0 * mv.x;
                            out.x = left0 + right0;
                            const float keep1 = 1.0f - metal::precise::tanh(af[i][1]);
                            const float gain1 = metal::precise::tanh(ag[i][1]);
                            const float left1 = keep1 * hv.y;
                            const float right1 = gain1 * mv.y;
                            out.y = left1 + right1;
                            const float keep2 = 1.0f - metal::precise::tanh(af[i][2]);
                            const float gain2 = metal::precise::tanh(ag[i][2]);
                            const float left2 = keep2 * hv.z;
                            const float right2 = gain2 * mv.z;
                            out.z = left2 + right2;
                            const float keep3 = 1.0f - metal::precise::tanh(af[i][3]);
                            const float gain3 = metal::precise::tanh(ag[i][3]);
                            const float left3 = keep3 * hv.w;
                            const float right3 = gain3 * mv.w;
                            out.w = left3 + right3;
                            *(device float4*)(y + off) = out;
                        }
                    }
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    const int gm = m0 + ty * 4 + i;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; ++j) {
                        const int gn = n0 + tx * 4 + j;
                        if (gm < M && gn < N) {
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
                float v[4];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    const float xv = static_cast<float>(qp[base + i * qp_strides[2]]);
                    const float sv = static_cast<float>(qs[head * 128 + first + i]);
                    v[i] = xv * sv;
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
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    T r = static_cast<T>(v[i] * factor);
                    if (TAU != 0) {
                        const float scaled = static_cast<float>(r) * tau[TAU == 1 ? t : token];
                        r = static_cast<T>(scaled);
                    }
                    qy[out + i] = r;
                }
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
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    dst[out + i] = static_cast<T>(v[i] * factor);
                }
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
