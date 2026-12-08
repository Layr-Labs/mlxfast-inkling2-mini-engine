// Derived from submission 2a0c78e6-4674-4ed9-95f1-117b77a73696's Inkling2ProjectionFusion.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
// Inkling 2 attention projection stage after the products, fused for prefill.
// Reference: transformers PR 51050 `modeling_inkling2_loop.py` (Apache-2.0).
import Foundation
import MLX
import MLXNN

/// The attention projection stage between the products and attention, one
/// kernel per output: the query and relative scaled L2 clips with the log
/// scaling of full layers, the key convolution with its L2 clip, and the value
/// convolution with its RMS norm. Each replaces a chain of compiled elementwise
/// kernels, reductions and casts that passes over the products several times.
///
/// Bit-identical to those chains (`Inkling2Fused`, and the plain graphs they
/// trace): the kernels perform the same FP32 operations on the same operands
/// with the same constants, round to the model dtype where the chains do, and
/// sum a row in MLX's order. A 128-wide row is summed by one simdgroup, four
/// consecutive elements sequentially per lane, then `simd_sum`, as MLX's
/// `row_reduce_simple`, which MLX takes from 32 rows up; a row of at most 64
/// sequentially in one thread, as `row_reduce_small`. The squares are rounded
/// to FP32 before they are summed, as MLX stores them. Calls that MLX would
/// sum another way (a 128-wide reduction over fewer than 32 rows) keep the
/// chains.
enum Inkling2ProjectionFusion {
    /// `DARKBLOOM_INKLING2_PROJECTION_FUSION=0` keeps the compiled chains.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJECTION_FUSION"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PROJ_FUSION_V2=0` keeps the stock 1-token/SG conv and scalar clip kernels.
    static let v2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJ_FUSION_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// `DARKBLOOM_INKLING2_PROJ_OGATE_V2=0` keeps `Inkling2Fused.outputGate`.
    static let outputGateEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJ_OGATE_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    /// Off with the plain op-by-op graphs (`DARKBLOOM_INKLING2_FUSED=0`).
    static var active: Bool { (override ?? enabled) && Inkling2Fused.active }

    /// Width of a row summed by one simdgroup (32 lanes of 4 elements).
    static let wideRow = 128
    /// MLX sums contiguous rows of 65 or more with `row_reduce_simple` from
    /// this many rows (`row_reduce_general_dispatch`).
    static let simpleReductionRows = 32
    /// Rows of at most this width MLX sums sequentially per thread.
    static let smallRow = 64

    static let floatTypes: Set<DType> = [.bfloat16, .float16, .float32]

    /// What follows the convolution.
    enum Tail {
        /// `l2Clip(y, threshold:)`.
        case clip(Float)
        /// `unweightedRMSNorm(y, eps:)`.
        case norm(Float)
    }

    /// `logScaled(module(products))`: `products` `[B, L, heads * D]` (rows may
    /// be strided), `tau` `[1 or B, L, 1, 1]` FP32 or nil. Returns
    /// `[B, L, heads, D]` in the products' dtype, or nil when not covered.
    static func clip(_ products: MLXArray, _ module: Inkling2ScaledL2Clip, tau: MLXArray?)
        -> MLXArray?
    {
        let scale = module.scale
        guard active, products.ndim == 3, scale.ndim == 2, floatTypes.contains(products.dtype),
            floatTypes.contains(scale.dtype), products.strides[2] == 1
        else { return nil }
        let (b, l) = (products.dim(0), products.dim(1))
        let (heads, d) = (scale.dim(0), scale.dim(1))
        let rows = b * l * heads
        let wide = d == wideRow
        guard products.dim(2) == heads * d, rows > 0,
            wide ? rows >= simpleReductionRows : d <= smallRow
        else { return nil }
        var tauMode = 0
        var tauValues = constants.floats
        if let tau {
            guard tau.dtype == .float32, tau.size == l || tau.size == b * l else { return nil }
            tauMode = tau.size == l ? 1 : 2
            tauValues = tau.reshaped(-1)
        }
        let template: [(String, any KernelTemplateArg)] = [
            ("T", products.dtype), ("S", scale.dtype), ("H", heads), ("D", d), ("TAU", tauMode),
            ("THR", bits(module.threshold)), ("CEPS", bits(clipEpsilon)),
        ]
        let useV2 = Self.v2Enabled
        let key = Key(
            kind: wide ? (useV2 ? 4 : 0) : (useV2 ? 5 : 1), types: [products.dtype, scale.dtype],
            values: [heads, d, b, l, tauMode, bits(module.threshold)])
        let launch = launches.launch(key) {
            wide
                ? (useV2 ? clipWideV2Kernel : clipWideKernel).prepare(
                    template: template, grid: ((rows + 7) / 8 * 256, 1, 1),
                    threadGroup: (256, 1, 1), outputShapes: [[b, l, heads, d]],
                    outputDTypes: [products.dtype])
                : (useV2 ? clipSmallV2Kernel : clipSmallKernel).prepare(
                    template: template, grid: ((rows + 255) / 256 * 256, 1, 1),
                    threadGroup: (256, 1, 1), outputShapes: [[b, l, heads, d]],
                    outputDTypes: [products.dtype])
        }
        return launch([products, scale, tauValues, constants.zeros])[0]
    }

    /// The convolution of `products` `[B, L, heads * 128]` (rows may be
    /// strided) with its carried state, then `tail`, in `dtype`: what
    /// `convolve` then `l2Clip(...).asType(dtype)` or
    /// `unweightedRMSNorm(...).asType(dtype)` return, `[B, L, heads, 128]`.
    /// Stores the next state as `convolve` does. Nil, with nothing stored,
    /// when not covered.
    static func convolution(
        _ module: Module, _ products: MLXArray, input: MLXArray, projected: MLXArray?,
        heads: Int, tail: Tail, dtype: DType, slot: Int, kind: Inkling2ConvKind,
        state: Inkling2StepState
    ) -> MLXArray? {
        guard active, products.ndim == 3, products.dtype == dtype, floatTypes.contains(dtype),
            products.strides[2] == 1
        else { return nil }
        let (b, l, c) = (products.dim(0), products.dim(1), products.dim(2))
        let rows = b * l * heads
        guard c == heads * wideRow, rows >= simpleReductionRows else { return nil }

        let kernel: Int
        let taps: MLXArray
        var dynamic: MLXArray? = nil
        if let module = module as? Inkling2DynamicShortConvolution {
            kernel = module.kernel
            guard module.heads == heads, module.staticWeight.shape == [kernel, c] else {
                return nil
            }
            let p =
                projected
                ?? Inkling2RowExact.matmul(input, transposedWeight: module.weightProjection)
            guard p.ndim == 3, p.dim(0) == b, p.dim(1) == l, p.dim(2) == heads * kernel,
                floatTypes.contains(p.dtype)
            else { return nil }
            // `[kernel, C]`: lag-major, as stored.
            taps = module.staticWeight.asType(.float32)
            dynamic = p
        } else if let module = module as? Inkling2ShortConvolution {
            kernel = module.kernel
            guard module.weight.size == c * kernel else { return nil }
            // `[C, kernel]`: index `kernel - 1` weights the current token.
            taps = module.weight.reshaped(c, kernel).asType(.float32)
        } else {
            return nil
        }
        guard kernel >= 2 else { return nil }

        let stored = state.convState(slot: slot, kind)
        let previous = stored ?? MLXArray.zeros([b, kernel - 1, c], dtype: dtype)
        guard previous.shape == [b, kernel - 1, c], floatTypes.contains(previous.dtype) else {
            return nil
        }

        // The constants the chains trace: `sqrt(Float(kernel + 1))` (static)
        // or `sqrt(Float(2 * kernel + 1))` (dynamic), the clip's `1e-6`, the
        // mean's `1 / 128`.
        let divisor = sqrt(Float(dynamic == nil ? kernel + 1 : 2 * kernel + 1))
        let (tailCode, tailValue): (Int, Float) =
            switch tail {
            case .clip(let threshold): (0, threshold)
            case .norm(let eps): (1, eps)
            }
        let dynamicValues = dynamic ?? constants.floats
        let template: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("P", previous.dtype), ("Q", dynamicValues.dtype), ("H", heads),
            ("K", kernel), ("DYN", dynamic != nil), ("TAIL", tailCode),
            ("DIV", bits(divisor)), ("TV", bits(tailValue)), ("CEPS", bits(clipEpsilon)),
            ("INV", bits(1 / Float(wideRow))),
        ]
        // With the stage kernels on, the kernel also writes the carried state
        // (the same rows of `previous ++ products`, copied).
        let writesState = Inkling2StageFusion.active && previous.dtype == dtype
        let useStream = Self.v2Enabled && l >= 16 && kernel <= 8
        let streamBT = 16
        let key = Key(
            kind: useStream ? (writesState ? 7 : 6) : (writesState ? 3 : 2),
            types: [dtype, previous.dtype, dynamicValues.dtype],
            values: [heads, kernel, b, l, dynamic != nil ? 1 : 0, tailCode, bits(tailValue)])
        let launch = launches.launch(key) {
            if useStream {
                let chunks = (l + streamBT - 1) / streamBT
                let totalSGs = b * chunks * heads
                let grid = ((totalSGs + 3) / 4 * 128, 1, 1)
                let streamTemplate = template + [("BT", streamBT)]
                return writesState
                    ? convolutionStreamStateKernel.prepare(
                        template: streamTemplate, grid: grid, threadGroup: (128, 1, 1),
                        outputShapes: [[b, l, heads, wideRow], [b, kernel - 1, c]],
                        outputDTypes: [dtype, dtype])
                    : convolutionStreamKernel.prepare(
                        template: streamTemplate, grid: grid, threadGroup: (128, 1, 1),
                        outputShapes: [[b, l, heads, wideRow]], outputDTypes: [dtype])
            }
            let grid = ((rows + 7) / 8 * 256, 1, 1)
            return writesState
                ? convolutionStateKernel.prepare(
                    template: template, grid: grid, threadGroup: (256, 1, 1),
                    outputShapes: [[b, l, heads, wideRow], [b, kernel - 1, c]],
                    outputDTypes: [dtype, dtype])
                : convolutionKernel.prepare(
                    template: template, grid: grid, threadGroup: (256, 1, 1),
                    outputShapes: [[b, l, heads, wideRow]], outputDTypes: [dtype])
        }
        let out = launch([products, previous, taps, dynamicValues, constants.zeros])

        // The carried state exactly as `convolve` builds it.
        let next =
            writesState
            ? out[1]
            : concatenated([previous, products], axis: 1)[0..., l ..< (l + kernel - 1), 0...]
        state.setConvState(slot: slot, kind, next, input: products)
        return out[0]
    }

    /// Strided vectorized `attended * sigmoid(gate)` in FP32, rounded to `attended.dtype`.
    /// Bit-identical to `Inkling2Fused.outputGate` while reading strided `gate` slices directly
    /// with `vec<T, 4>` loads (no general strided index division or intermediate copy).
    static func outputGate(_ attended: MLXArray, gate: MLXArray) -> MLXArray? {
        guard Self.outputGateEnabled, Inkling2Fused.active,
            attended.ndim == 3, gate.ndim == 3,
            attended.shape == gate.shape, attended.dtype == gate.dtype,
            floatTypes.contains(attended.dtype),
            attended.strides[2] == 1, gate.strides[2] == 1
        else { return nil }
        let (b, l, c) = (attended.dim(0), attended.dim(1), attended.dim(2))
        guard b > 0, l > 0, c > 0, (c & 3) == 0 else { return nil }
        let c4 = c >> 2
        let total = b * l * c4
        let template: [(String, any KernelTemplateArg)] = [
            ("T", attended.dtype), ("C4", c4),
        ]
        let key = Key(kind: 8, types: [attended.dtype], values: [b, l, c])
        let launch = launches.launch(key) {
            outputGateKernel.prepare(
                template: template, grid: ((total + 255) / 256 * 256, 1, 1),
                threadGroup: (256, 1, 1), outputShapes: [[b, l, c]],
                outputDTypes: [attended.dtype])
        }
        return launch([attended, gate])[0]
    }

    /// `DARKBLOOM_INKLING2_ATTN_PREP_FUSE=0` keeps separate Q/Rel clip and K/V conv dispatches.
    static let attnPrepFuseEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ATTN_PREP_FUSE"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Fused prefill attention preparation: replaces 4 separate kernels (`clipWide` Q, `clipSmall`
    /// Rel, `convolutionState` K, `convolutionState` V) with a single streaming kernel
    /// (`TILE_L = 16`, 0 B TG mem), eliminating 144 launches per prefill. 0-ULP bit-identical.
    static func attentionPrepPrefill(
        queryProducts qp: MLXArray, queryClip: Inkling2ScaledL2Clip,
        relativeProducts rp: MLXArray, relativeClip: Inkling2ScaledL2Clip,
        keyProducts kp: MLXArray, keyConv: Module, keyDynamic: MLXArray?,
        valueProducts vp: MLXArray, valueConv: Module, valueDynamic: MLXArray?,
        tau: MLXArray?, qkThreshold: Float, eps: Float,
        heads: Int, kvHeads: Int, dtype: DType, slot: Int, state: Inkling2StepState
    ) -> (queries: MLXArray, relativeStates: MLXArray, keys: MLXArray, values: MLXArray)? {
        guard active, attnPrepFuseEnabled, Inkling2StageFusion.active,
            qp.ndim == 3, rp.ndim == 3, kp.ndim == 3, vp.ndim == 3,
            qp.dtype == dtype, rp.dtype == dtype, kp.dtype == dtype, vp.dtype == dtype,
            floatTypes.contains(dtype),
            qp.strides[2] == 1, rp.strides[2] == 1, kp.strides[2] == 1, vp.strides[2] == 1
        else { return nil }
        let (b, l) = (qp.dim(0), qp.dim(1))
        let dr = relativeClip.scale.dim(1)
        let qScale = queryClip.scale
        let rScale = relativeClip.scale
        guard l >= 2, b * l * kvHeads >= simpleReductionRows,
            rp.dim(0) == b, rp.dim(1) == l, kp.dim(0) == b, kp.dim(1) == l,
            vp.dim(0) == b, vp.dim(1) == l,
            qScale.shape == [heads, wideRow], rScale.shape == [heads, dr],
            dr > 0, dr <= smallRow,
            qp.dim(2) == heads * wideRow, rp.dim(2) == heads * dr,
            kp.dim(2) == kvHeads * wideRow, vp.dim(2) == kvHeads * wideRow,
            qScale.dtype == rScale.dtype, floatTypes.contains(qScale.dtype)
        else { return nil }

        let cKv = kvHeads * wideRow
        let kernel: Int
        let isDyn: Bool
        let kTapsRaw: MLXArray
        let vTapsRaw: MLXArray
        let kDynArr: MLXArray
        let vDynArr: MLXArray
        if let kc = keyConv as? Inkling2DynamicShortConvolution,
            let vc = valueConv as? Inkling2DynamicShortConvolution
        {
            guard kc.kernel == vc.kernel, kc.kernel >= 2, kc.kernel <= 4,
                kc.heads == kvHeads, vc.heads == kvHeads,
                kc.staticWeight.shape == [kc.kernel, cKv],
                vc.staticWeight.shape == [vc.kernel, cKv],
                let kd = keyDynamic, let vd = valueDynamic,
                kd.shape == [b, l, kvHeads * kc.kernel], vd.shape == [b, l, kvHeads * vc.kernel],
                kd.dtype == vd.dtype, floatTypes.contains(kd.dtype)
            else { return nil }
            kernel = kc.kernel
            isDyn = true
            kTapsRaw = kc.staticWeight.asType(.float32)
            vTapsRaw = vc.staticWeight.asType(.float32)
            kDynArr = kd
            vDynArr = vd
        } else if let kc = keyConv as? Inkling2ShortConvolution,
            let vc = valueConv as? Inkling2ShortConvolution
        {
            guard kc.kernel == vc.kernel, kc.kernel >= 2, kc.kernel <= 4,
                kc.weight.size == cKv * kc.kernel, vc.weight.size == cKv * vc.kernel
            else { return nil }
            kernel = kc.kernel
            isDyn = false
            kTapsRaw = kc.weight.reshaped(cKv, kc.kernel).asType(.float32)
            vTapsRaw = vc.weight.reshaped(cKv, vc.kernel).asType(.float32)
            kDynArr = constants.floats
            vDynArr = constants.floats
        } else {
            return nil
        }

        let kPrev = state.convState(slot: slot, .key) ?? MLXArray.zeros([b, kernel - 1, cKv], dtype: dtype)
        let vPrev = state.convState(slot: slot, .value) ?? MLXArray.zeros([b, kernel - 1, cKv], dtype: dtype)
        guard kPrev.shape == [b, kernel - 1, cKv], vPrev.shape == [b, kernel - 1, cKv],
            kPrev.dtype == dtype, vPrev.dtype == dtype
        else { return nil }

        var tauMode = 0
        var tauValues = constants.floats
        if let tau {
            guard tau.dtype == .float32, tau.size == l || tau.size == b * l else { return nil }
            tauMode = tau.size == l ? 1 : 2
            tauValues = contiguous(tau.reshaped(-1))
        }

        let qScaleC = contiguous(qScale)
        let rScaleC = contiguous(rScale)
        let kPrevC = contiguous(kPrev)
        let vPrevC = contiguous(vPrev)
        let kTapsC = contiguous(kTapsRaw)
        let vTapsC = contiguous(vTapsRaw)
        let divisor = sqrt(Float(isDyn ? 2 * kernel + 1 : kernel + 1))

        let tileL = 16
        let tilesL = (l + tileL - 1) / tileL
        let rSgs = (heads + 1) / 2
        let unitsPerTile = heads + 2 * kvHeads + rSgs
        let totalSgs = b * tilesL * unitsPerTile
        let gridTgs = (totalSgs + 7) / 8

        let key = Key(
            kind: 10, types: [dtype, qScaleC.dtype, kDynArr.dtype],
            values: [
                b, l, heads, kvHeads, dr, kernel, isDyn ? 1 : 0, tauMode,
                bits(queryClip.threshold), bits(relativeClip.threshold), bits(qkThreshold),
                bits(eps),
            ])
        let launch = launches.launch(key) {
            attentionPrepPrefillKernel.prepare(
                template: [
                    ("T", dtype), ("S", qScaleC.dtype), ("Q", kDynArr.dtype),
                    ("B", b), ("L", l), ("HEADS", heads), ("KVH", kvHeads), ("DR", dr),
                    ("K", kernel), ("DYN", isDyn), ("TAU", tauMode), ("TILE_L", tileL),
                    ("QTHR", bits(queryClip.threshold)), ("RTHR", bits(relativeClip.threshold)),
                    ("KTHR", bits(qkThreshold)), ("VEPS", bits(eps)), ("CEPS", bits(clipEpsilon)),
                    ("DIV", bits(divisor)), ("INV", bits(1 / Float(wideRow))),
                ],
                grid: (gridTgs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [
                    [b, l, heads, wideRow], [b, l, heads, dr],
                    [b, l, kvHeads, wideRow], [b, l, kvHeads, wideRow],
                    [b, kernel - 1, cKv], [b, kernel - 1, cKv],
                ],
                outputDTypes: [dtype, dtype, dtype, dtype, dtype, dtype])
        }
        let out = launch([
            qp, rp, kp, vp, qScaleC, rScaleC, kPrevC, vPrevC, kTapsC, vTapsC,
            kDynArr, vDynArr, tauValues,
        ])
        state.setConvState(slot: slot, .key, out[4], input: kp)
        state.setConvState(slot: slot, .value, out[5], input: vp)
        return (out[0], out[1], out[2], out[3])
    }

    /// `plainL2Clip`'s `1e-6`: a `Float` literal.
    static let clipEpsilon: Float = 1e-6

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
        let zeros: MLXArray = {
            let a = MLXArray([UInt32](repeating: 0, count: 8))
            eval(a)
            return a
        }()
        let floats: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8))
            eval(a)
            return a
        }()
    }

    static let constants = Constants()

    // MARK: - Kernels

    /// Helpers shared by the kernels. `materialized` rounds a product to FP32
    /// where MLX stores it (the squares before the row sum), so the compiler
    /// cannot fuse it into the following add; `zero` is 0 at run time.
    /// `clipFactor` is `minimum(threshold / (sqrt(sum) + eps), 1)` with MLX's
    /// `Minimum` (a NaN first operand wins).
    static let header = #"""
        inline float inkling2_pf_materialized(float v, uint zero) {
            return as_type<float>(as_type<uint>(v) | zero);
        }

        inline float inkling2_pf_clip_factor(float total, float threshold, float eps) {
            const float norm = metal::precise::sqrt(total);
            const float shifted = norm + eps;
            const float ratio = threshold / shifted;
            if (metal::isnan(ratio)) {
                return ratio;
            }
            return ratio < 1.0f ? ratio : 1.0f;
        }

        inline float inkling2_pf_sigmoid(float x) {
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            return (x < 0.0f) ? y : (1.0f - y);
        }

        template <typename Elem>
        inline vec<Elem, 4> inkling2_pf_load4_raw(const device Elem* ptr) {
            if ((reinterpret_cast<uintptr_t>(ptr) & (alignof(vec<Elem, 4>) - 1)) == 0) {
                return *reinterpret_cast<const device vec<Elem, 4>*>(ptr);
            }
            return vec<Elem, 4>(ptr[0], ptr[1], ptr[2], ptr[3]);
        }

        template <typename Elem>
        inline vec<Elem, 4> inkling2_pf_load4_raw(const constant Elem* ptr) {
            return vec<Elem, 4>(ptr[0], ptr[1], ptr[2], ptr[3]);
        }

        template <typename Elem>
        inline float4 inkling2_pf_load4(const device Elem* ptr) {
            const vec<Elem, 4> u = inkling2_pf_load4_raw(ptr);
            return float4(
                static_cast<float>(u[0]), static_cast<float>(u[1]),
                static_cast<float>(u[2]), static_cast<float>(u[3]));
        }

        template <typename Elem>
        inline float4 inkling2_pf_load4(const constant Elem* ptr) {
            return float4(
                static_cast<float>(ptr[0]), static_cast<float>(ptr[1]),
                static_cast<float>(ptr[2]), static_cast<float>(ptr[3]));
        }

        """#

    /// Scaled L2 clip of 128-wide rows, then the log scaling: one simdgroup
    /// per (token, head) row, lane `i` holds elements `4i ..< 4i + 4`.
    static let clipWideKernel = MLXFast.metalKernel(
        name: "inkling2_projection_clip_wide", inputNames: ["x", "scale", "tau", "zeros"],
        outputNames: ["y"],
        source: #"""
            const int lane = int(thread_index_in_simdgroup);
            const int row = int(threadgroup_position_in_grid.x) * 8
                + int(simdgroup_index_in_threadgroup);
            const int L = x_shape[1];
            if (row >= x_shape[0] * L * H) {
                return;
            }
            const int token = row / H;
            const int head = row - token * H;
            const int b = token / L;
            const int t = token - b * L;
            const int first = lane * 4;
            const int64_t base = b * x_strides[0] + t * x_strides[1] + head * 128 + first;
            const uint zero = zeros[0];
            float v[4];
            for (int i = 0; i < 4; ++i) {
                const float xv = static_cast<float>(x[base + i]);
                const float sv = static_cast<float>(
                    scale[head * scale_strides[0] + (first + i) * scale_strides[1]]);
                v[i] = xv * sv;
            }
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                total = square + total;
            }
            total = simd_sum(total);
            const float factor =
                inkling2_pf_clip_factor(total, as_type<float>(THR), as_type<float>(CEPS));
            const int64_t out = int64_t(token) * (H * 128) + head * 128 + first;
            for (int i = 0; i < 4; ++i) {
                T r = static_cast<T>(v[i] * factor);
                if (TAU != 0) {
                    const float scaled = static_cast<float>(r)
                        * tau[(TAU == 1 ? t : token) * tau_strides[0]];
                    r = static_cast<T>(scaled);
                }
                y[out + i] = r;
            }
            """#,
        header: header, ensureRowContiguous: false)

    /// Scaled L2 clip of rows of at most 64, then the log scaling: one thread
    /// per (token, head) row.
    static let clipSmallKernel = MLXFast.metalKernel(
        name: "inkling2_projection_clip_small", inputNames: ["x", "scale", "tau", "zeros"],
        outputNames: ["y"],
        source: #"""
            const int row = int(thread_position_in_grid.x);
            const int L = x_shape[1];
            if (row >= x_shape[0] * L * H) {
                return;
            }
            const int token = row / H;
            const int head = row - token * H;
            const int b = token / L;
            const int t = token - b * L;
            const int64_t base = b * x_strides[0] + t * x_strides[1] + head * D;
            const uint zero = zeros[0];
            float v[D];
            for (int i = 0; i < D; ++i) {
                const float xv = static_cast<float>(x[base + i]);
                const float sv =
                    static_cast<float>(scale[head * scale_strides[0] + i * scale_strides[1]]);
                v[i] = xv * sv;
            }
            float total = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                total = square + total;
            }
            const float factor =
                inkling2_pf_clip_factor(total, as_type<float>(THR), as_type<float>(CEPS));
            const int64_t out = int64_t(token) * (H * D) + head * D;
            for (int i = 0; i < D; ++i) {
                T r = static_cast<T>(v[i] * factor);
                if (TAU != 0) {
                    const float scaled = static_cast<float>(r)
                        * tau[(TAU == 1 ? t : token) * tau_strides[0]];
                    r = static_cast<T>(scaled);
                }
                y[out + i] = r;
            }
            """#,
        header: header, ensureRowContiguous: false)

    /// Short convolution (static taps `[C, K]`, or dynamic: static `[K, C]`
    /// plus per-token head weights `[B, L, H * K]`) rounded to `T`, then the
    /// L2 clip (TAIL 0) or the unweighted RMS norm (TAIL 1) of each 128-wide
    /// head row: one simdgroup per (token, head), lane `i` holds channels
    /// `4i ..< 4i + 4`. The context is `previous ++ x` along the tokens.
    static let convolutionKernel = MLXFast.metalKernel(
        name: "inkling2_projection_convolution",
        inputNames: ["x", "prev", "taps", "dyn", "zeros"], outputNames: ["y"],
        source: convolutionSource, header: header, ensureRowContiguous: false)

    /// The same kernel with the next state as a second output: the last
    /// token's simdgroups copy rows `L ..< L + K - 1` of `prev ++ x`.
    static let convolutionStateKernel = MLXFast.metalKernel(
        name: "inkling2_projection_convolution_state",
        inputNames: ["x", "prev", "taps", "dyn", "zeros"], outputNames: ["y", "next"],
        source: convolutionSource + #"""

            if (t == L - 1) {
                for (int i = 0; i < 4; ++i) {
                    const int c = first + i;
                    for (int r = 0; r < K - 1; ++r) {
                        const int q = L + r;
                        const T carried = q < K - 1
                            ? prev[b * prev_strides[0] + q * prev_strides[1] + c * prev_strides[2]]
                            : x[b * x_strides[0] + (q - (K - 1)) * x_strides[1] + c];
                        next[(int64_t(b) * (K - 1) + r) * (H * 128) + c] = carried;
                    }
                }
            }
            """#, header: header, ensureRowContiguous: false)

    static let convolutionSource = #"""
        const int lane = int(thread_index_in_simdgroup);
        const int row = int(threadgroup_position_in_grid.x) * 8
            + int(simdgroup_index_in_threadgroup);
        const int L = x_shape[1];
        if (row >= x_shape[0] * L * H) {
            return;
        }
        const int token = row / H;
        const int head = row - token * H;
        const int b = token / L;
        const int t = token - b * L;
        const int first = head * 128 + lane * 4;
        const uint zero = zeros[0];
        float v[4];
        for (int i = 0; i < 4; ++i) {
            const int c = first + i;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) {
                // Static tap j reads context row t + j; dynamic lag j row t + K - 1 - j.
                const int r = DYN ? t + K - 1 - j : t + j;
                const float window = r < K - 1
                    ? static_cast<float>(
                        prev[b * prev_strides[0] + r * prev_strides[1] + c * prev_strides[2]])
                    : static_cast<float>(
                        x[b * x_strides[0] + (r - (K - 1)) * x_strides[1] + c]);
                float tap;
                if (DYN) {
                    const float s = taps[j * taps_strides[0] + c * taps_strides[1]];
                    const float d = static_cast<float>(dyn[b * dyn_strides[0]
                        + t * dyn_strides[1] + (head * K + j) * dyn_strides[2]]);
                    tap = s + d;
                } else {
                    tap = taps[c * taps_strides[0] + j * taps_strides[1]];
                }
                const float term = window * tap;
                if (j == 0) {
                    acc = term;
                } else {
                    acc = acc + term;
                }
            }
            const float xv = static_cast<float>(x[b * x_strides[0] + t * x_strides[1] + c]);
            const float sum = acc + xv;
            const float conv = sum / as_type<float>(DIV);
            v[i] = static_cast<float>(static_cast<T>(conv));
        }
        float total = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float square = inkling2_pf_materialized(v[i] * v[i], zero);
            total = square + total;
        }
        total = simd_sum(total);
        float factor;
        if (TAIL == 0) {
            factor = inkling2_pf_clip_factor(total, as_type<float>(TV), as_type<float>(CEPS));
        } else {
            const float mean = total * as_type<float>(INV);
            const float shifted = mean + as_type<float>(TV);
            factor = metal::precise::rsqrt(shifted);
        }
        const int64_t out = int64_t(token) * (H * 128) + first;
        for (int i = 0; i < 4; ++i) {
            y[out + i] = static_cast<T>(v[i] * factor);
        }
        """#

    /// Vectorized `vec<T, 4>` wide L2 clip + log scaling (0-ULP identical to `clipWideKernel`).
    static let clipWideV2Kernel = MLXFast.metalKernel(
        name: "inkling2_projection_clip_wide_v2", inputNames: ["x", "scale", "tau", "zeros"],
        outputNames: ["y"],
        source: #"""
            const int lane = int(thread_index_in_simdgroup);
            const int row = int(threadgroup_position_in_grid.x) * 8
                + int(simdgroup_index_in_threadgroup);
            const int L = x_shape[1];
            if (row >= x_shape[0] * L * H) {
                return;
            }
            const int token = row / H;
            const int head = row - token * H;
            const int b = token / L;
            const int t = token - b * L;
            const int first = lane * 4;
            const int64_t base = b * x_strides[0] + t * x_strides[1] + head * 128 + first;
            const uint zero = zeros[0];
            const float4 xv = inkling2_pf_load4(x + base);
            float4 sv;
            if (scale_strides[1] == 1) {
                sv = inkling2_pf_load4(scale + head * scale_strides[0] + first);
            } else {
                const int64_t sb = head * scale_strides[0];
                sv = float4(
                    static_cast<float>(scale[sb + (first + 0) * scale_strides[1]]),
                    static_cast<float>(scale[sb + (first + 1) * scale_strides[1]]),
                    static_cast<float>(scale[sb + (first + 2) * scale_strides[1]]),
                    static_cast<float>(scale[sb + (first + 3) * scale_strides[1]]));
            }
            float v[4];
            v[0] = xv.x * sv.x;
            v[1] = xv.y * sv.y;
            v[2] = xv.z * sv.z;
            v[3] = xv.w * sv.w;
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                total = square + total;
            }
            total = simd_sum(total);
            const float factor =
                inkling2_pf_clip_factor(total, as_type<float>(THR), as_type<float>(CEPS));
            const float tv = (TAU != 0) ? tau[(TAU == 1 ? t : token) * tau_strides[0]] : 1.0f;
            T r0 = static_cast<T>(v[0] * factor);
            T r1 = static_cast<T>(v[1] * factor);
            T r2 = static_cast<T>(v[2] * factor);
            T r3 = static_cast<T>(v[3] * factor);
            if (TAU != 0) {
                r0 = static_cast<T>(static_cast<float>(r0) * tv);
                r1 = static_cast<T>(static_cast<float>(r1) * tv);
                r2 = static_cast<T>(static_cast<float>(r2) * tv);
                r3 = static_cast<T>(static_cast<float>(r3) * tv);
            }
            const int64_t out = int64_t(token) * (H * 128) + head * 128 + first;
            *reinterpret_cast<device vec<T, 4>*>(y + out) = vec<T, 4>(r0, r1, r2, r3);
            """#,
        header: header, ensureRowContiguous: false)

    /// Vectorized `vec<T, 4>` small L2 clip + log scaling (0-ULP identical to `clipSmallKernel`).
    static let clipSmallV2Kernel = MLXFast.metalKernel(
        name: "inkling2_projection_clip_small_v2", inputNames: ["x", "scale", "tau", "zeros"],
        outputNames: ["y"],
        source: #"""
            const int row = int(thread_position_in_grid.x);
            const int L = x_shape[1];
            if (row >= x_shape[0] * L * H) {
                return;
            }
            const int token = row / H;
            const int head = row - token * H;
            const int b = token / L;
            const int t = token - b * L;
            const int64_t base = b * x_strides[0] + t * x_strides[1] + head * D;
            const int64_t sb = head * scale_strides[0];
            const uint zero = zeros[0];
            float v[D];
            if ((D & 3) == 0 && scale_strides[1] == 1) {
                for (int i = 0; i < D; i += 4) {
                    const float4 xv = inkling2_pf_load4(x + base + i);
                    const float4 sv = inkling2_pf_load4(scale + sb + i);
                    v[i + 0] = xv.x * sv.x;
                    v[i + 1] = xv.y * sv.y;
                    v[i + 2] = xv.z * sv.z;
                    v[i + 3] = xv.w * sv.w;
                }
            } else {
                for (int i = 0; i < D; ++i) {
                    const float xv = static_cast<float>(x[base + i]);
                    const float sv = static_cast<float>(scale[sb + i * scale_strides[1]]);
                    v[i] = xv * sv;
                }
            }
            float total = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                total = square + total;
            }
            const float factor =
                inkling2_pf_clip_factor(total, as_type<float>(THR), as_type<float>(CEPS));
            const float tv = (TAU != 0) ? tau[(TAU == 1 ? t : token) * tau_strides[0]] : 1.0f;
            const int64_t out = int64_t(token) * (H * D) + head * D;
            if ((D & 3) == 0) {
                for (int i = 0; i < D; i += 4) {
                    T r0 = static_cast<T>(v[i + 0] * factor);
                    T r1 = static_cast<T>(v[i + 1] * factor);
                    T r2 = static_cast<T>(v[i + 2] * factor);
                    T r3 = static_cast<T>(v[i + 3] * factor);
                    if (TAU != 0) {
                        r0 = static_cast<T>(static_cast<float>(r0) * tv);
                        r1 = static_cast<T>(static_cast<float>(r1) * tv);
                        r2 = static_cast<T>(static_cast<float>(r2) * tv);
                        r3 = static_cast<T>(static_cast<float>(r3) * tv);
                    }
                    *reinterpret_cast<device vec<T, 4>*>(y + out + i) = vec<T, 4>(r0, r1, r2, r3);
                }
            } else {
                for (int i = 0; i < D; ++i) {
                    T r = static_cast<T>(v[i] * factor);
                    if (TAU != 0) {
                        r = static_cast<T>(static_cast<float>(r) * tv);
                    }
                    y[out + i] = r;
                }
            }
            """#,
        header: header, ensureRowContiguous: false)

    /// Register-window streaming short convolution for prefill (`BT = 16` tokens/SG, `4` SGs/TG):
    /// loads `taps` once and streams `x` once through a rolling `K - 1` register window, with
    /// `vec<T, 4>` coalesced loads/stores and 0-ULP identical FP32 arithmetic and reductions.
    static let convolutionStreamKernel = MLXFast.metalKernel(
        name: "inkling2_projection_convolution_stream",
        inputNames: ["x", "prev", "taps", "dyn", "zeros"], outputNames: ["y"],
        source: convolutionStreamSource, header: header, ensureRowContiguous: false)

    /// Same streaming convolution kernel with carried `next` state written by the final chunk.
    static let convolutionStreamStateKernel = MLXFast.metalKernel(
        name: "inkling2_projection_convolution_stream_state",
        inputNames: ["x", "prev", "taps", "dyn", "zeros"], outputNames: ["y", "next"],
        source: convolutionStreamSource + #"""

            if (tEnd == L) {
                for (int r = 0; r < K - 1; ++r) {
                    const int q = L + r;
                    vec<T, 4> carried;
                    if (q < K - 1) {
                        for (int i = 0; i < 4; ++i) {
                            carried[i] = prev[b * prev_strides[0] + q * prev_strides[1]
                                + (first + i) * prev_strides[2]];
                        }
                    } else {
                        const device T* xp =
                            x + b * x_strides[0] + (q - (K - 1)) * x_strides[1] + first;
                        carried = inkling2_pf_load4_raw(xp);
                    }
                    *reinterpret_cast<device vec<T, 4>*>(
                        next + (int64_t(b) * (K - 1) + r) * (H * 128) + first) = carried;
                }
            }
            """#, header: header, ensureRowContiguous: false)

    static let convolutionStreamSource = #"""
        const int lane = int(thread_index_in_simdgroup);
        const int sgId = int(threadgroup_position_in_grid.x) * 4
            + int(simdgroup_index_in_threadgroup);
        const int L = x_shape[1];
        const int chunks = (L + BT - 1) / BT;
        if (sgId >= x_shape[0] * chunks * H) {
            return;
        }
        const int bh = sgId / chunks;
        const int chunk = sgId - bh * chunks;
        const int b = bh / H;
        const int head = bh - b * H;
        const int tStart = chunk * BT;
        const int tEnd = min(tStart + BT, L);
        const int first = head * 128 + lane * 4;
        const uint zero = zeros[0];
        float4 tapW[K];
        if (DYN) {
            for (int j = 0; j < K; ++j) {
                if (taps_strides[1] == 1) {
                    tapW[j] = inkling2_pf_load4(taps + j * taps_strides[0] + first);
                } else {
                    const int64_t tb = j * taps_strides[0];
                    tapW[j] = float4(
                        taps[tb + (first + 0) * taps_strides[1]],
                        taps[tb + (first + 1) * taps_strides[1]],
                        taps[tb + (first + 2) * taps_strides[1]],
                        taps[tb + (first + 3) * taps_strides[1]]);
                }
            }
        } else {
            for (int j = 0; j < K; ++j) {
                tapW[j] = float4(
                    taps[(first + 0) * taps_strides[0] + j * taps_strides[1]],
                    taps[(first + 1) * taps_strides[0] + j * taps_strides[1]],
                    taps[(first + 2) * taps_strides[0] + j * taps_strides[1]],
                    taps[(first + 3) * taps_strides[0] + j * taps_strides[1]]);
            }
        }
        float4 win[K - 1];
        for (int w = 0; w < K - 1; ++w) {
            const int r = tStart + w;
            if (r < K - 1) {
                if (prev_strides[2] == 1) {
                    win[w] = inkling2_pf_load4(
                        prev + b * prev_strides[0] + r * prev_strides[1] + first);
                } else {
                    const int64_t pb = b * prev_strides[0] + r * prev_strides[1];
                    win[w] = float4(
                        static_cast<float>(prev[pb + (first + 0) * prev_strides[2]]),
                        static_cast<float>(prev[pb + (first + 1) * prev_strides[2]]),
                        static_cast<float>(prev[pb + (first + 2) * prev_strides[2]]),
                        static_cast<float>(prev[pb + (first + 3) * prev_strides[2]]));
                }
            } else {
                win[w] = inkling2_pf_load4(
                    x + b * x_strides[0] + (r - (K - 1)) * x_strides[1] + first);
            }
        }
        const float divVal = as_type<float>(DIV);
        for (int t = tStart; t < tEnd; ++t) {
            const float4 curr = inkling2_pf_load4(
                x + b * x_strides[0] + t * x_strides[1] + first);
            float4 acc = float4(0.0f);
            if (DYN) {
                const int64_t db = b * dyn_strides[0] + t * dyn_strides[1]
                    + head * K * dyn_strides[2];
                for (int j = 0; j < K; ++j) {
                    const float4 wv = (j == 0) ? curr : win[K - 1 - j];
                    const float d = static_cast<float>(dyn[db + j * dyn_strides[2]]);
                    const float4 tap = tapW[j] + d;
                    const float4 term = wv * tap;
                    if (j == 0) {
                        acc = term;
                    } else {
                        acc = acc + term;
                    }
                }
            } else {
                for (int j = 0; j < K; ++j) {
                    const float4 wv = (j < K - 1) ? win[j] : curr;
                    const float4 term = wv * tapW[j];
                    if (j == 0) {
                        acc = term;
                    } else {
                        acc = acc + term;
                    }
                }
            }
            const float4 sum = acc + curr;
            const float4 conv = sum / divVal;
            float v[4];
            v[0] = static_cast<float>(static_cast<T>(conv.x));
            v[1] = static_cast<float>(static_cast<T>(conv.y));
            v[2] = static_cast<float>(static_cast<T>(conv.z));
            v[3] = static_cast<float>(static_cast<T>(conv.w));
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float square = inkling2_pf_materialized(v[i] * v[i], zero);
                total = square + total;
            }
            total = simd_sum(total);
            float factor;
            if (TAIL == 0) {
                factor = inkling2_pf_clip_factor(total, as_type<float>(TV), as_type<float>(CEPS));
            } else {
                const float mean = total * as_type<float>(INV);
                const float shifted = mean + as_type<float>(TV);
                factor = metal::precise::rsqrt(shifted);
            }
            const int64_t out = (int64_t(b) * L + t) * (H * 128) + first;
            *reinterpret_cast<device vec<T, 4>*>(y + out) = vec<T, 4>(
                static_cast<T>(v[0] * factor),
                static_cast<T>(v[1] * factor),
                static_cast<T>(v[2] * factor),
                static_cast<T>(v[3] * factor));
            for (int w = 0; w < K - 2; ++w) {
                win[w] = win[w + 1];
            }
            win[K - 2] = curr;
        }
        """#

    /// Strided vectorized `attended * sigmoid(gate)` in FP32, rounded to `T`.
    static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_projection_output_gate",
        inputNames: ["a", "g"], outputNames: ["y"],
        source: #"""
            const int idx = int(thread_position_in_grid.x);
            const int L = a_shape[1];
            const int total = a_shape[0] * L * C4;
            if (idx >= total) {
                return;
            }
            const int token = idx / C4;
            const int col4 = idx - token * C4;
            const int b = token / L;
            const int t = token - b * L;
            const int col = col4 * 4;
            const float4 av = inkling2_pf_load4(a + b * a_strides[0] + t * a_strides[1] + col);
            const float4 gv = inkling2_pf_load4(g + b * g_strides[0] + t * g_strides[1] + col);
            const int64_t outOff = int64_t(token) * (C4 * 4) + col;
            *reinterpret_cast<device vec<T, 4>*>(y + outOff) = vec<T, 4>(
                static_cast<T>(av.x * inkling2_pf_sigmoid(gv.x)),
                static_cast<T>(av.y * inkling2_pf_sigmoid(gv.y)),
                static_cast<T>(av.z * inkling2_pf_sigmoid(gv.z)),
                static_cast<T>(av.w * inkling2_pf_sigmoid(gv.w)));
            """#,
        header: header, ensureRowContiguous: false)

    /// Fused prefill attention preparation: Q clip + Rel clip + streaming K/V convs in 1 dispatch.
    static let attentionPrepPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_projection_attn_prep_prefill",
        inputNames: [
            "qp", "rp", "kp", "vp", "qScale", "rScale", "kPrev", "vPrev", "kTaps", "vTaps",
            "kDyn", "vDyn", "tau",
        ],
        outputNames: ["qOut", "rOut", "kOut", "vOut", "kNext", "vNext"],
        source: #"""
            #pragma clang fp contract(off)
            constexpr int RSGS = (HEADS + 1) / 2;
            constexpr int UNITS = HEADS + 2 * KVH + RSGS;
            constexpr int TILES_L = (L + TILE_L - 1) / TILE_L;
            const int sg = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
            if (sg >= B * TILES_L * UNITS) { return; }
            const int lane = int(thread_index_in_simdgroup);
            const int u = sg % UNITS;
            const int bt = sg / UNITS;
            const int tile = bt % TILES_L;
            const int b = bt / TILES_L;
            const int t0 = tile * TILE_L;
            const int tEnd = min(L, t0 + TILE_L);

            if (u < HEADS) {
                const int head = u;
                const int first = lane * 4;
                const int64_t qBaseB = int64_t(b) * qp_strides[0] + int64_t(head) * 128 + first;
                const int64_t qStepT = qp_strides[1];
                const int sOff = head * 128 + first;
                float sv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) { sv[i] = static_cast<float>(qScale[sOff + i]); }
                const float thr = as_type<float>(QTHR), ceps = as_type<float>(CEPS);
                for (int t = t0; t < tEnd; ++t) {
                    const int64_t xOff = qBaseB + int64_t(t) * qStepT;
                    float v[4];
                    float total = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = static_cast<float>(qp[xOff + i]) * sv[i];
                        total = (v[i] * v[i]) + total;
                    }
                    total = simd_sum(total);
                    const float factor = inkling2_pf_clip_factor(total, thr, ceps);
                    const int token = b * L + t;
                    const float tv = TAU == 1 ? tau[t] : (TAU == 2 ? tau[token] : 1.0f);
                    const int64_t oOff = int64_t(token) * (HEADS * 128) + sOff;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        T r = static_cast<T>(v[i] * factor);
                        if constexpr (TAU != 0) { r = static_cast<T>(static_cast<float>(r) * tv); }
                        qOut[oOff + i] = r;
                    }
                }
            } else if (u < HEADS + 2 * KVH) {
                const bool isV = u >= HEADS + KVH;
                const int head = isV ? (u - HEADS - KVH) : (u - HEADS);
                const int first = head * 128 + lane * 4;
                const int C = KVH * 128;
                const device T* x = isV ? vp : kp;
                const int64_t xs0 = isV ? vp_strides[0] : kp_strides[0];
                const int64_t xs1 = isV ? vp_strides[1] : kp_strides[1];
                const device T* prev = isV ? vPrev : kPrev;
                const device float* taps = isV ? vTaps : kTaps;
                const device Q* dyn = isV ? vDyn : kDyn;
                const int64_t ds0 = isV ? vDyn_strides[0] : kDyn_strides[0];
                const int64_t ds1 = isV ? vDyn_strides[1] : kDyn_strides[1];
                const int64_t ds2 = isV ? vDyn_strides[2] : kDyn_strides[2];
                device T* yOut = isV ? vOut : kOut;
                device T* yNext = isV ? vNext : kNext;
                const float invDiv = as_type<float>(DIV);

                float tapS[4][K];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = first + i;
                    #pragma unroll
                    for (int j = 0; j < K; ++j) {
                        tapS[i][j] = DYN ? taps[j * C + c] : taps[c * K + j];
                    }
                }
                float win[K][4];
                #pragma unroll
                for (int d = 0; d < K - 1; ++d) {
                    const int q = t0 + d;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int c = first + i;
                        win[d][i] = (q < K - 1)
                            ? static_cast<float>(prev[(int64_t(b) * (K - 1) + q) * C + c])
                            : static_cast<float>(x[int64_t(b) * xs0 + int64_t(q - (K - 1)) * xs1 + c]);
                    }
                }
                const float kthr = as_type<float>(KTHR), ceps = as_type<float>(CEPS);
                const float veps = as_type<float>(VEPS), inv128 = as_type<float>(INV);
                for (int t = t0; t < tEnd; ++t) {
                    const int64_t xRow = int64_t(b) * xs0 + int64_t(t) * xs1;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        win[K - 1][i] = static_cast<float>(x[xRow + first + i]);
                    }
                    float v[4];
                    float total = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < K; ++j) {
                            const float wv = DYN ? win[K - 1 - j][i] : win[j][i];
                            float tap = tapS[i][j];
                            if constexpr (DYN) {
                                tap = tap + static_cast<float>(
                                    dyn[int64_t(b) * ds0 + int64_t(t) * ds1 + int64_t(head * K + j) * ds2]);
                            }
                            const float term = wv * tap;
                            acc = (j == 0) ? term : (acc + term);
                        }
                        const float sum = acc + win[K - 1][i];
                        v[i] = static_cast<float>(static_cast<T>(sum / invDiv));
                        total = (v[i] * v[i]) + total;
                    }
                    total = simd_sum(total);
                    const float factor = isV
                        ? metal::precise::rsqrt(total * inv128 + veps)
                        : inkling2_pf_clip_factor(total, kthr, ceps);
                    const int64_t oOff = int64_t(b * L + t) * C + first;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { yOut[oOff + i] = static_cast<T>(v[i] * factor); }
                    if (t == L - 1) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int c = first + i;
                            #pragma unroll
                            for (int r = 0; r < K - 1; ++r) {
                                const int q = L + r;
                                const T carried = q < K - 1
                                    ? prev[(int64_t(b) * (K - 1) + q) * C + c]
                                    : x[int64_t(b) * xs0 + int64_t(q - (K - 1)) * xs1 + c];
                                yNext[(int64_t(b) * (K - 1) + r) * C + c] = carried;
                            }
                        }
                    }
                    #pragma unroll
                    for (int d = 0; d < K - 1; ++d) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) { win[d][i] = win[d + 1][i]; }
                    }
                }
            } else {
                const int rPair = u - HEADS - 2 * KVH;
                const int head = rPair * 2 + (lane >> 4);
                const int t = t0 + (lane & 15);
                if (head >= HEADS || t >= tEnd) { return; }
                const int64_t base = int64_t(b) * rp_strides[0] + int64_t(t) * rp_strides[1] + int64_t(head) * DR;
                const int sOff = head * DR;
                float v[DR];
                float total = 0.0f;
                for (int i = 0; i < DR; ++i) {
                    v[i] = static_cast<float>(rp[base + i]) * static_cast<float>(rScale[sOff + i]);
                    total = (v[i] * v[i]) + total;
                }
                const float factor = inkling2_pf_clip_factor(
                    total, as_type<float>(RTHR), as_type<float>(CEPS));
                const int token = b * L + t;
                const float tv = TAU == 1 ? tau[t] : (TAU == 2 ? tau[token] : 1.0f);
                const int64_t oOff = int64_t(token) * (HEADS * DR) + sOff;
                for (int i = 0; i < DR; ++i) {
                    T r = static_cast<T>(v[i] * factor);
                    if constexpr (TAU != 0) { r = static_cast<T>(static_cast<float>(r) * tv); }
                    rOut[oOff + i] = r;
                }
            }
            """#,
        header: header, ensureRowContiguous: false)
}
