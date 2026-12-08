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

    /// Test hook: overrides `messageGateNorm` fusion for the current task.
    @TaskLocal static var messageGateNormOverride: Bool? = nil
    @TaskLocal static var messageGateNormBMOverride: Int? = nil
    static var messageGateNormActive: Bool { messageGateNormOverride ?? true }

    /// Caches lossless BF16 (or FP32) transposed gate weights `[K, 2, H]` for 100% coalesced
    /// 32-lane `vec<WT, 4>` loads in `messageGateNormKernel`.
    private final class TransposedGateCache: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [ObjectIdentifier: (source: MLXArray, transposed: MLXArray)] = [:]

        func transposed(_ fused: MLXArray, hidden: Int, rank: Int) -> MLXArray {
            let id = ObjectIdentifier(fused)
            if let hit = lock.withLock({ entries[id] }), hit.source === fused {
                return hit.transposed
            }
            let half = Inkling2Kernels.halfCopiesForRouter(fused)
            let t = half.reshaped(2, hidden, rank).transposed(2, 0, 1)
            eval(t)
            lock.withLock { entries[id] = (fused, t) }
            return t
        }
    }
    private static let transposedGates = TransposedGateCache()

    /// Single-pass fused message gate + weighted RMSNorm + model-dtype cast
    /// (`norm(messageGate(g, fused, h, m)).asType(outDType)`), 0-ULP bit-identical
    /// to `messageGateKernel` -> `Inkling2RMSNorm` (`row_reduce_simple` with 576
    /// threads x 4 consecutive elements) -> `.asType(outDType)`. Eliminates the
    /// `[rows, 2304]` FP32 gate output write/read, the FP32 norm write/read, and
    /// reads lossless transposed BF16 gate weights `[K, 2, H]` 100% coalesced.
    static func messageGateNorm(
        _ g: MLXArray, fused: MLXArray, h: MLXArray, m: MLXArray,
        normWeight: MLXArray, eps: Float, outDType: DType
    ) -> MLXArray? {
        guard active, messageGateNormActive, !Inkling2RowExact.active, Inkling2ExactFP32.active,
            fused.ndim == 2, (g.dtype == .bfloat16 || g.dtype == .float32),
            fused.dtype == .float32, h.dtype == .float32, m.dtype == .float32,
            h.shape == m.shape, floatTypes.contains(outDType),
            floatTypes.contains(normWeight.dtype)
        else { return nil }
        let (rank, hidden) = (fused.dim(1), fused.dim(0) / 2)
        let rows = h.size / max(h.dim(-1), 1)
        // 576 threads x 4 consecutive elements = 2304 exact (matches MLX row_reduce_simple
        // for H = 2304, blocks = 1, extra = 0).
        guard hidden == 2304, rank == 64, fused.dim(0) == 2 * hidden,
            h.dim(-1) == hidden, g.dim(-1) == rank, rows >= 32, g.size == rows * rank,
            normWeight.ndim == 1, normWeight.dim(0) == hidden
        else { return nil }
        let wT = transposedGates.transposed(fused, hidden: hidden, rank: rank)
        let bm = messageGateNormBMOverride ?? 4
        let key = Key(
            kind: 3, types: [g.dtype, wT.dtype, normWeight.dtype, outDType],
            values: [rows, hidden, rank, bits(eps), bm])
        let launch = launches.launch(key) {
            messageGateNormKernel.prepare(
                template: [
                    ("GT", g.dtype), ("WT", wT.dtype), ("NW", normWeight.dtype),
                    ("OT", outDType), ("BM", bm), ("H", hidden), ("K", rank),
                    ("EPS", bits(eps)),
                ],
                grid: (((rows + bm - 1) / bm) * 576, 1, 1),
                threadGroup: (576, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [outDType])
        }
        let y = launch([
            g.reshaped(rows, rank), wT, h.reshaped(rows, hidden), m.reshaped(rows, hidden),
            normWeight,
        ])[0]
        return y.reshaped(h.shape)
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
        let key = Key(kind: 1, types: [.float32], values: [rows, hidden, rank])
        let launch = launches.launch(key) {
            messageGateKernel.prepare(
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

    /// Single-pass fused message gate + weighted RMSNorm + cast (576 threads = 18 SGs x 32 lanes,
    /// 4 consecutive columns/thread = 2304 exact, BM rows/TG sharing w reads).
    /// Preserves exact k = 0..K-1 FP32 FMA order, exact `#pragma clang fp contract(off)` gate tail,
    /// and exact MLX `row_reduce_simple` 18-simdgroup reduction order (0-ULP bit-identical).
    static let messageGateNormKernel = MLXFast.metalKernel(
        name: "inkling2_stage_message_gate_norm",
        inputNames: ["g", "w", "h", "m", "nw"],
        outputNames: ["out"],
        source: #"""
            #pragma clang fp contract(off)
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const int M = g_shape[0];
            const int m0 = int(threadgroup_position_in_grid.x) * BM;
            const int c0 = int(tid) * 4;

            threadgroup float xs[BM][K];
            for (int idx = int(tid); idx < BM * K; idx += 576) {
                const int bm = idx / K;
                const int k = idx % K;
                const int gm = m0 + bm;
                xs[bm][k] = gm < M ? static_cast<float>(g[size_t(gm) * K + k]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float4 af[BM];
            float4 ag[BM];
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                af[bm] = float4(0.0f);
                ag[bm] = float4(0.0f);
            }
            // w is transposed [K, 2, H]: every thread loads 4 consecutive columns coalesced!
            for (int k = 0; k < K; ++k) {
                const vec<WT, 4> vf = *(const device vec<WT, 4>*)(w + size_t(k * 2) * H + c0);
                const vec<WT, 4> vg = *(const device vec<WT, 4>*)(w + size_t(k * 2 + 1) * H + c0);
                const float4 ff = float4(
                    static_cast<float>(vf[0]), static_cast<float>(vf[1]),
                    static_cast<float>(vf[2]), static_cast<float>(vf[3]));
                const float4 fg = float4(
                    static_cast<float>(vg[0]), static_cast<float>(vg[1]),
                    static_cast<float>(vg[2]), static_cast<float>(vg[3]));
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    const float xk = xs[bm][k];
                    af[bm] = fma(float4(xk), ff, af[bm]);
                    ag[bm] = fma(float4(xk), fg, ag[bm]);
                }
            }

            const vec<NW, 4> wv = *(const device vec<NW, 4>*)(nw + c0);
            const float nw0 = static_cast<float>(wv[0]);
            const float nw1 = static_cast<float>(wv[1]);
            const float nw2 = static_cast<float>(wv[2]);
            const float nw3 = static_cast<float>(wv[3]);
            const float invH = 1.0f / float(H);
            const float eps = as_type<float>(EPS);

            threadgroup float sgVals[32];
            threadgroup float rowScale;

            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                const int gm = m0 + bm;
                float4 yv = float4(0.0f);
                float tot = 0.0f;
                if (gm < M) {
                    const size_t off = size_t(gm) * H + c0;
                    const float4 hv = *(const device float4*)(h + off);
                    const float4 mv = *(const device float4*)(m + off);
                    yv.x = (1.0f - metal::precise::tanh(af[bm].x)) * hv.x + metal::precise::tanh(ag[bm].x) * mv.x;
                    yv.y = (1.0f - metal::precise::tanh(af[bm].y)) * hv.y + metal::precise::tanh(ag[bm].y) * mv.y;
                    yv.z = (1.0f - metal::precise::tanh(af[bm].z)) * hv.z + metal::precise::tanh(ag[bm].z) * mv.z;
                    yv.w = (1.0f - metal::precise::tanh(af[bm].w)) * hv.w + metal::precise::tanh(ag[bm].w) * mv.w;
                    // Exact MLX per_thread_row_reduce order: op(in[i], total) for i = 0..3.
                    tot = (yv.x * yv.x) + tot;
                    tot = (yv.y * yv.y) + tot;
                    tot = (yv.z * yv.z) + tot;
                    tot = (yv.w * yv.w) + tot;
                }
                tot = simd_sum(tot);
                if (lane == 0) {
                    sgVals[sg] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float v = lane < 18u ? sgVals[lane] : 0.0f;
                    v = simd_sum(v);
                    if (lane == 0) {
                        rowScale = metal::precise::rsqrt(v * invH + eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (gm < M) {
                    const float sc = rowScale;
                    vec<OT, 4> ov;
                    ov[0] = static_cast<OT>(nw0 * (yv.x * sc));
                    ov[1] = static_cast<OT>(nw1 * (yv.y * sc));
                    ov[2] = static_cast<OT>(nw2 * (yv.z * sc));
                    ov[3] = static_cast<OT>(nw3 * (yv.w * sc));
                    *(device vec<OT, 4>*)(out + size_t(gm) * H + c0) = ov;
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
}
