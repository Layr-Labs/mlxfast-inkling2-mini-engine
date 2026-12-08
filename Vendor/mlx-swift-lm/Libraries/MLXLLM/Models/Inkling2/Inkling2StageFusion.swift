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

    /// `DARKBLOOM_INKLING2_STAGE_MGATE_V2=0` keeps the stock BK=16 FP32 `messageGateKernel`.
    static let messageGateV2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STAGE_MGATE_V2"]?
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
    /// `(1 - tanh(f)) * h + tanh(g) * m`. `g` `[..., r]` (BF16 or FP32), `h` and `m`
    /// `[..., hidden]`, FP32. Returns `h`'s shape in FP32, or nil when the
    /// chain would not take `Inkling2ExactFP32`'s kernel and the compiled tail.
    static func messageGate(_ g: MLXArray, fused: MLXArray, h: MLXArray, m: MLXArray)
        -> MLXArray?
    {
        guard active, !Inkling2RowExact.active, Inkling2ExactFP32.active, fused.ndim == 2,
            (g.dtype == .float32 || g.dtype == .bfloat16 || g.dtype == .float16),
            fused.dtype == .float32, h.dtype == .float32,
            m.dtype == .float32, h.shape == m.shape
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        guard fused.dim(0) == 2 * hidden, fused.dim(0) >= 16, h.dim(-1) == hidden,
            g.dim(-1) == rank, rank > 0, rows > 0, g.size == rows * rank
        else { return nil }
        if messageGateV2Enabled {
            let key = Key(kind: 3, types: [g.dtype], values: [rows, hidden, rank])
            let launch = launches.launch(key) {
                messageGateKernelV2.prepare(
                    template: [("GT", g.dtype)],
                    grid: (((hidden + 63) / 64) * 16, ((rows + 31) / 32) * 16, 1),
                    threadGroup: (16, 16, 1), outputShapes: [[rows, hidden]],
                    outputDTypes: [.float32])
            }
            let y = launch([
                g.reshaped(rows, rank), fused, h.reshaped(rows, hidden), m.reshaped(rows, hidden),
            ])[0]
            return y.reshaped(h.shape)
        }
        let g32 = g.dtype == .float32 ? g : g.asType(.float32)
        let key = Key(kind: 1, types: [.float32], values: [rows, hidden, rank])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
                grid: (((hidden + 63) / 64) * 16, ((rows + 63) / 64) * 16, 1),
                threadGroup: (16, 16, 1), outputShapes: [[rows, hidden]],
                outputDTypes: [.float32])
        }
        let y = launch([
            g32.reshaped(rows, rank), fused, h.reshaped(rows, hidden), m.reshaped(rows, hidden),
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
                    const float4 vx = gm < M ? *(const device float4*)(x + size_t(gm) * K + k0 + c) : float4(0.0f);
                    xs[c + 0][r] = vx.x;
                    xs[c + 1][r] = vx.y;
                    xs[c + 2][r] = vx.z;
                    xs[c + 3][r] = vx.w;
                    const int gn = n0 + r;
                    const float4 vwf = gn < N ? *(const device float4*)(w + size_t(gn) * K + k0 + c) : float4(0.0f);
                    wf[c + 0][r] = vwf.x;
                    wf[c + 1][r] = vwf.y;
                    wf[c + 2][r] = vwf.z;
                    wf[c + 3][r] = vwf.w;
                    const float4 vwg = gn < N ? *(const device float4*)(w + size_t(N + gn) * K + k0 + c) : float4(0.0f);
                    wg[c + 0][r] = vwg.x;
                    wg[c + 1][r] = vwg.y;
                    wg[c + 2][r] = vwg.z;
                    wg[c + 3][r] = vwg.w;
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
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        a[i] = xs[kk][ty * 4 + i];
                        bf[i] = wf[kk][tx * 4 + i];
                        bg[i] = wg[kk][tx * 4 + i];
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            af[i][j] = fma(a[i], bf[j], af[i][j]);
                            ag[i][j] = fma(a[i], bg[j], ag[i][j]);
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

    /// High-occupancy V2 message gate (`BM=32, BN=64, BK=32`, native `GT` input): half the
    /// register accumulators (16 vs 32), 2x threadgroups, 3 barriers instead of 8 for rank=64,
    /// and skips `g.asType(.float32)`. Bit-identical ascending-`k` FP32 `fma` fold and tail.
    static let messageGateKernelV2 = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_v2", inputNames: ["x", "w", "h", "m"],
        outputNames: ["y"],
        source: #"""
            #pragma clang fp contract(off)
            constexpr int BM = 32;
            constexpr int BN = 64;
            constexpr int BK = 32;
            constexpr int RM = 2;
            constexpr int RN = 4;
            constexpr int NT = 256;
            threadgroup GT xs[BK][BM + 2];
            threadgroup float wf[BK][BN + 1];
            threadgroup float wg[BK][BN + 1];
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int N = w_shape[0] / 2;
            const int tx = int(thread_position_in_threadgroup.x);
            const int ty = int(thread_position_in_threadgroup.y);
            const int tid = ty * 16 + tx;
            const int m0 = int(threadgroup_position_in_grid.y) * BM;
            const int n0 = int(threadgroup_position_in_grid.x) * BN;
            float af[RM][RN];
            float ag[RM][RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j) {
                    af[i][j] = 0.0f;
                    ag[i][j] = 0.0f;
                }
            }
            const bool kVec = (K & 3) == 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                if (kVec && k0 + BK <= K) {
                    constexpr int BK4 = BK / 4;
                    // BM * BK4 = 32 * 8 = 256 vec4s -> 1 per thread.
                    {
                        const int r = tid >> 3;
                        const int c = (tid & 7) << 2;
                        const int gm = m0 + r;
                        const vec<GT, 4> vx = gm < M
                            ? *(const device vec<GT, 4>*)(x + size_t(gm) * K + k0 + c)
                            : vec<GT, 4>(0);
                        xs[c + 0][r] = vx[0];
                        xs[c + 1][r] = vx[1];
                        xs[c + 2][r] = vx[2];
                        xs[c + 3][r] = vx[3];
                    }
                    // BN * BK4 = 64 * 8 = 512 vec4s -> 2 per thread.
                    for (int e = tid; e < BN * BK4; e += NT) {
                        const int r = e >> 3;
                        const int c = (e & 7) << 2;
                        const int gn = n0 + r;
                        const float4 vwf = gn < N
                            ? *(const device float4*)(w + size_t(gn) * K + k0 + c) : float4(0.0f);
                        wf[c + 0][r] = vwf.x;
                        wf[c + 1][r] = vwf.y;
                        wf[c + 2][r] = vwf.z;
                        wf[c + 3][r] = vwf.w;
                        const float4 vwg = gn < N
                            ? *(const device float4*)(w + size_t(N + gn) * K + k0 + c) : float4(0.0f);
                        wg[c + 0][r] = vwg.x;
                        wg[c + 1][r] = vwg.y;
                        wg[c + 2][r] = vwg.z;
                        wg[c + 3][r] = vwg.w;
                    }
                } else {
                    for (int e = tid; e < BM * BK; e += NT) {
                        const int r = e / BK;
                        const int c = e % BK;
                        const int gm = m0 + r;
                        const int gk = k0 + c;
                        xs[c][r] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : GT(0);
                    }
                    for (int e = tid; e < BN * BK; e += NT) {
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
                    float a[RM];
                    float bf[RN];
                    float bg[RN];
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        a[i] = float(xs[kk][ty * RM + i]);
                    }
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        bf[j] = wf[kk][tx * RN + j];
                        bg[j] = wg[kk][tx * RN + j];
                    }
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < RN; ++j) {
                            af[i][j] = fma(a[i], bf[j], af[i][j]);
                            ag[i][j] = fma(a[i], bg[j], ag[i][j]);
                        }
                    }
                }
                if (k0 + BK < K) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            const bool nVec = (N & 3) == 0 && (n0 + tx * 4 + 3 < N);
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int gm = m0 + ty * RM + i;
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
                    for (int j = 0; j < RN; ++j) {
                        const int gn = n0 + tx * RN + j;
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
}
