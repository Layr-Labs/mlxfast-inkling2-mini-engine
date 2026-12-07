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
            let lt = 8
            let chunks = (l + lt - 1) / lt
            let template: [(String, any KernelTemplateArg)] = [
                ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
                ("TOPK", pending.topK), ("TAIL", tailCode), ("DIV", bits(divisor)), ("LT", lt),
            ]
            let key = Key(
                kind: 3, types: [x.dtype, other.dtype, outputType],
                values: [kernel, pending.topK, b, l, c, tailCode])
            let launch = launches.launch(key) {
                combineConvolutionKernel.prepare(
                    template: template,
                    grid: ((c / 4 + 63) / 64 * 64, b * chunks, 1),
                    threadGroup: (64, 1, 1),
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
            let lt = 8
            let chunks = (l + lt - 1) / lt
            let template: [(String, any KernelTemplateArg)] = [
                ("T", x.dtype), ("O", other.dtype), ("Y", outputType), ("K", kernel),
                ("TAIL", tailCode), ("DIV", bits(divisor)), ("LT", lt),
            ]
            let key = Key(
                kind: 2, types: [x.dtype, other.dtype, outputType],
                values: [kernel, b, l, c, tailCode])
            let launch = launches.launch(key) {
                convolutionFastKernel.prepare(
                    template: template,
                    grid: ((c / 4 + 63) / 64 * 64, b * chunks, 1),
                    threadGroup: (64, 1, 1),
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
        let key = Key(
            kind: 1, types: [.float32],
            values: [rows, hidden, rank, vec4K ? 1 : 0, vec4N ? 1 : 0])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                template: [
                    ("VEC4K", vec4K), ("VEC4N", vec4N),
                ],
                grid: (((hidden + 63) / 64) * 16, ((rows + 63) / 64) * 16, 1),
                threadGroup: (16, 16, 1), outputShapes: [[rows, hidden]],
                outputDTypes: [.float32])
        }
        let y = launch([
            g.reshaped(rows, rank), fused, h.reshaped(rows, hidden), m.reshaped(rows, hidden),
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
                        wf[c][r] = (gn < N && gk < K) ? w[size_t(gn) * K + gk] : 0.0f;
                        wg[c][r] = (gn < N && gk < K) ? w[size_t(N + gn) * K + gk] : 0.0f;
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
}
