import Foundation
import MLX
import MLXNN

enum Inkling2PromptV2Stage {
    static let messageGateV2Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_STAGE_MGATE_V2"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    static var active: Bool { Inkling2PromptV2.active && Inkling2StageFusion.active }

    static let floatTypes: Set<DType> = [.bfloat16, .float16, .float32]

    enum Tail {
        case widened
        case added(MLXArray)
        case residual(MLXArray, DType)
    }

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
            var streamTemplate: [(String, any KernelTemplateArg)] = template
            streamTemplate.append(("BT", bt))
            let launch = launches.launch(key) {
                convolutionPrefillKernel.prepare(
                    template: streamTemplate,
                    grid: (((c / 4) + 63) / 64 * 64, chunks * b, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[b, l, c], [b, kernel - 1, c]],
                    outputDTypes: [outputType, x.dtype])
            }
            let out = launch([x, previous, taps, other])
            state.setConvState(slot: slot, kind, out[1], input: x)
            return (out[0], out[1])
        }
        return nil
    }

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
        return nil
    }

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
        let floats: MLXArray = {
            let a = MLXArray([Float](repeating: 0, count: 8))
            eval(a)
            return a
        }()
    }

    static let constants = Constants()


    static let convolutionPrefillKernel = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_stage_convolution_prefill",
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

    static let messageGateKernelV2 = MLXFast.metalKernel(
        name: "inkling2_prompt_v2_stage_message_gate_v2", inputNames: ["x", "w", "h", "m"],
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
