import Foundation
import MLX
import MLXNN

enum Inkling2PromptV2Projection {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJECTION_FUSION"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static let v2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJ_FUSION_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static let outputGateEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PROJ_OGATE_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    @TaskLocal static var override: Bool? = nil

    static var active: Bool { Inkling2PromptV2.active && Inkling2ProjectionFusion.active }

    static let wideRow = 128
    static let simpleReductionRows = 32
    static let smallRow = 64

    static let floatTypes: Set<DType> = [.bfloat16, .float16, .float32]

    enum Tail {
        case clip(Float)
        case norm(Float)
    }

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
            taps = module.staticWeight.asType(.float32)
            dynamic = p
        } else if let module = module as? Inkling2ShortConvolution {
            kernel = module.kernel
            guard module.weight.size == c * kernel else { return nil }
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
                var streamTemplate: [(String, any KernelTemplateArg)] = template
                streamTemplate.append(("BT", streamBT))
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

        let next =
            writesState
            ? out[1]
            : concatenated([previous, products], axis: 1)[0..., l ..< (l + kernel - 1), 0...]
        state.setConvState(slot: slot, kind, next, input: products)
        return out[0]
    }

    static func outputGate(_ attended: MLXArray, gate: MLXArray) -> MLXArray? {
        guard Inkling2PromptV2.active, Self.outputGateEnabled, Inkling2Fused.active,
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

    static let clipEpsilon: Float = 1e-6

    static func bits(_ value: Float) -> Int { Int(Int32(bitPattern: value.bitPattern)) }


    struct Key: Hashable {
        let kind: Int
        let types: [DType]
        let values: [Int]
    }

    final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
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

    static let clipWideKernel = Inkling2ProjectionFusion.clipWideKernel
    static let clipSmallKernel = Inkling2ProjectionFusion.clipSmallKernel
    static let convolutionKernel = Inkling2ProjectionFusion.convolutionKernel
    static let convolutionStateKernel = Inkling2ProjectionFusion.convolutionStateKernel

    static let clipWideV2Kernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_projection_clip_wide_v2", inputNames: ["x", "scale", "tau", "zeros"],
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

    static let clipSmallV2Kernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_projection_clip_small_v2", inputNames: ["x", "scale", "tau", "zeros"],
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

    static let convolutionStreamKernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_projection_convolution_stream",
        inputNames: ["x", "prev", "taps", "dyn", "zeros"], outputNames: ["y"],
        source: convolutionStreamSource, header: header, ensureRowContiguous: false)

    static let convolutionStreamStateKernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_projection_convolution_stream_state",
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

    static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_projection_output_gate",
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
}
