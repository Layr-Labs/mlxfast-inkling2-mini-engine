// Custom M<=8 Q4 g64 MMA block engine for the 3-layer DSpark drafter:
// - Reads each Q4 g64 weight row ONCE across all M<=8 block rows (fixing MLX's
//   qmv fallback that re-reads weights M times below get_qmv_batch_limit).
// - Native bfloat16 8x8x8 simdgroup MMA with FP32 accumulation and exact
//   register-only `simd_shuffle_xor` group sum for affine biases (zero extra loads).
// - Stacked Q|K|V and K|V projections + zero-copy fused Gate|Up+SiLU kernel.
// - Layer-0 static mask-row Q/K/V precomputation (I-070, 8x less Layer-0 QKV).
// - Fused addNorm and 4-tap mixFeatures+RMSNorm kernels.
// Target verification math is completely untouched; only drafter `layers.*` are
// touched (permitted under contract §4.4).
import Foundation
import MLX
import MLXNN

/// Runtime switches for single-build A/B testing of the DSpark block engine.
enum Inkling2DSparkBlockConfig {
    private static func env(_ name: String) -> String? {
        ProcessInfo.processInfo.environment[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static func flagDefaultOn(_ name: String) -> Bool {
        guard let raw = env(name), !raw.isEmpty else { return true }
        return !["0", "off", "false", "no"].contains(raw)
    }

    /// Custom M<=8 Q4 MMA engine for the 3-layer DSpark block (default on).
    static let blockEngineEnabled = flagDefaultOn("DARKBLOOM_INKLING2_DSPARK_BLOCK_ENGINE")

    /// Precompute Layer-0 static mask-row pre-RoPE Q/K/V at load (I-070, default on).
    static let layer0ConstEnabled = flagDefaultOn("DARKBLOOM_INKLING2_DSPARK_LAYER0_CONST")

    /// Fused `addNorm` and `mixFeatures` Metal kernels (default on).
    static let fusedNormsEnabled = flagDefaultOn("DARKBLOOM_INKLING2_DSPARK_FUSED_NORMS")

    /// Minimum active block rows in layers 0..1 (`DARKBLOOM_INKLING2_DSPARK_MIN_BLOCK`,
    /// default 8 = stock full block; set 4 to A/B I-059 narrowing at depths 1..3).
    static let minBlockRows: Int = {
        guard let raw = env("DARKBLOOM_INKLING2_DSPARK_MIN_BLOCK"), !raw.isEmpty,
            let n = Int(raw), n >= 2
        else { return 8 }
        return n
    }()
}

/// Custom Q4 g64 M<=8 MMA + fused SwiGLU + Layer-0 constant cache for DSpark.
final class Inkling2DSparkBlockEngine: @unchecked Sendable {
    struct Q4Weight {
        let weight: MLXArray   // [N, K/8] uint32
        let scales: MLXArray   // [N, K/64] bfloat16
        let biases: MLXArray   // [N, K/64] bfloat16
        let n: Int
        let k: Int

        init?(from linear: Linear) {
            guard let ql = linear as? QuantizedLinear,
                ql.bits == 4, ql.groupSize == 64, ql.mode == .affine,
                let b = ql.biases,
                ql.weight.dtype == .uint32,
                ql.scales.dtype == .bfloat16, b.dtype == .bfloat16
            else { return nil }
            let n = ql.weight.dim(0)
            let k = ql.weight.dim(1) * 8
            guard n % 16 == 0, k % 256 == 0,
                ql.scales.shape == [n, k / 64], b.shape == [n, k / 64]
            else { return nil }
            self.weight = ql.weight
            self.scales = ql.scales
            self.biases = b
            self.n = n
            self.k = k
        }

        init?(stacking parts: [Q4Weight]) {
            guard let first = parts.first else { return nil }
            guard parts.allSatisfy({ $0.k == first.k }) else { return nil }
            let w = concatenated(parts.map(\.weight), axis: 0)
            let s = concatenated(parts.map(\.scales), axis: 0)
            let b = concatenated(parts.map(\.biases), axis: 0)
            eval(w, s, b)
            self.weight = w
            self.scales = s
            self.biases = b
            self.n = w.dim(0)
            self.k = first.k
        }
    }

    struct LayerWeights {
        let qkv: Q4Weight?
        let q: Q4Weight?
        let kv: Q4Weight?
        let o: Q4Weight?
        let gate: Q4Weight?
        let up: Q4Weight?
        let down: Q4Weight?
    }

    struct Layer0MaskCache {
        /// Pre-RoPE normalized Q [1, qHeads, 1, headDim] bf16 for the static mask token.
        let q: MLXArray
        /// Pre-RoPE normalized K [1, kvHeads, 1, headDim] bf16 for the static mask token.
        let k: MLXArray
        /// V [1, kvHeads, 1, headDim] bf16 for the static mask token.
        let v: MLXArray
    }

    let layers: [LayerWeights]
    let layer0Mask: Layer0MaskCache?

    init(model: Inkling2DSparkModel) {
        let c = model.configuration
        var built: [LayerWeights] = []
        for (index, layer) in model.layers.enumerated() {
            let attn = layer.attention
            let q = Q4Weight(from: attn.qProj)
            let k = Q4Weight(from: attn.kProj)
            let v = Q4Weight(from: attn.vProj)
            let o = Q4Weight(from: attn.oProj)
            let gate = Q4Weight(from: layer.mlp.gateProj)
            let up = Q4Weight(from: layer.mlp.upProj)
            let down = Q4Weight(from: layer.mlp.downProj)
            // Layers 0..L-2 project Q|K|V on the same rows; the last layer projects
            // Q on `lastPositions` and K|V on all block rows.
            let isLast = index == model.layers.count - 1
            let qkv: Q4Weight? =
                (!isLast && q != nil && k != nil && v != nil)
                ? Q4Weight(stacking: [q!, k!, v!]) : nil
            let kv: Q4Weight? =
                (isLast && k != nil && v != nil)
                ? Q4Weight(stacking: [k!, v!]) : nil
            built.append(
                LayerWeights(qkv: qkv, q: q, kv: kv, o: o, gate: gate, up: up, down: down))
        }
        self.layers = built

        // Layer-0 static mask precomputation (I-070): rows 1..block-1 are identical
        // copies of `maskEmbedding`, so their pre-RoPE Q/K/V are load-time constants.
        if Inkling2DSparkBlockConfig.layer0ConstEnabled, let layer0 = model.layers.first {
            let maskRow = model.maskEmbedding.reshaped(1, c.hiddenSize).asType(model.dtype)
            let h0 = inkling2DSparkRMS(maskRow, layer0.inputNorm.weight, eps: model.eps)
                .asType(model.dtype)
            let attn = layer0.attention
            let qDim = c.numAttentionHeads * c.headDim
            let kvDim = c.numKeyValueHeads * c.headDim
            let qRaw: MLXArray
            let kRaw: MLXArray
            let vRaw: MLXArray
            if Inkling2DSparkBlockConfig.blockEngineEnabled, let qkvW = built[0].qkv,
                let qkvOut = Self.q4Linear(h0, weight: qkvW)
            {
                qRaw = qkvOut[0..., 0 ..< qDim]
                kRaw = qkvOut[0..., qDim ..< (qDim + kvDim)]
                vRaw = qkvOut[0..., (qDim + kvDim)...]
            } else {
                qRaw = attn.qProj(h0)
                kRaw = attn.kProj(h0)
                vRaw = attn.vProj(h0)
            }
            let qMask = inkling2DSparkRMS(
                qRaw.reshaped(1, 1, c.numAttentionHeads, c.headDim),
                attn.qNorm.weight, eps: model.eps
            ).asType(model.dtype).transposed(0, 2, 1, 3)
            let kMask = inkling2DSparkRMS(
                kRaw.reshaped(1, 1, c.numKeyValueHeads, c.headDim),
                attn.kNorm.weight, eps: model.eps
            ).asType(model.dtype).transposed(0, 2, 1, 3)
            let vMask = vRaw.reshaped(1, 1, c.numKeyValueHeads, c.headDim)
                .transposed(0, 2, 1, 3)
            eval(qMask, kMask, vMask)
            self.layer0Mask = Layer0MaskCache(q: qMask, k: kMask, v: vMask)
        } else {
            self.layer0Mask = nil
        }
    }

    // MARK: Metal Kernels

    /// Q4 affine g64 multi-row (M <= 8 per grid.y slice) MMA kernel:
    /// TN = 2 (16 outputs per simdgroup), NSG = 1, SK = 4 (128 threads/TG, 2 KB TG mem).
    /// Reads each Q4 weight ONCE across all M rows; computes exact per-group activation
    /// sum via `simd_shuffle_xor(4) + simd_shuffle_xor(16)` with zero extra loads.
    private static let q4M8Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q4_m8",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["out"],
        source: """
            const int M = int(x_shape[0]);
            const int rowStart = int(threadgroup_position_in_grid.y) * 8;
            const int count = min(8, M - rowStart);
            if (count <= 0) {
                return;
            }
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int ks = int(simdgroup_index_in_threadgroup);
            const int nb0 = int(threadgroup_position_in_grid.x) * 16;

            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const int pick = fm & 1;

            const size_t xo0 = size_t(rowStart + min(fn, count - 1)) * K;
            const size_t xo1 = size_t(rowStart + min(fn + 1, count - 1)) * K;

            const int r0 = nb0 + fm;
            const int r1 = nb0 + 8 + fm;
            const device uint* wrow0 = w + size_t(r0) * (K / 8);
            const device uint* wrow1 = w + size_t(r1) * (K / 8);
            const device bfloat16_t* srow0 = scales + size_t(r0) * (K / 64);
            const device bfloat16_t* srow1 = scales + size_t(r1) * (K / 64);
            const device bfloat16_t* brow0 = biases + size_t(r0) * (K / 64);
            const device bfloat16_t* brow1 = biases + size_t(r1) * (K / 64);

            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            const uint wLaneOff = uint(fn / 2);
            const int xLaneOff = (fm / 2) * 8;

            for (int g = ks; g < K / 64; g += SK) {
                const device uint* wg0 = wrow0 + size_t(g) * 8u + wLaneOff;
                const device uint* wg1 = wrow1 + size_t(g) * 8u + wLaneOff;
                const uint w0a = wg0[0];
                const uint w0b = wg0[4];
                const uint w1a = wg1[0];
                const uint w1b = wg1[4];
                const float sc0 = float(srow0[g]);
                const float bi0 = float(brow0[g]);
                const float sc1 = float(srow1[g]);
                const float bi1 = float(brow1[g]);

                simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 part1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float sx0 = 0.0f;
                float sx1 = 0.0f;

                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    const int kx = g * 64 + sub * 32 + xLaneOff;
                    const uint4 u4 = *((const device uint4*)(x + xo0 + kx));
                    const uint4 v4 = *((const device uint4*)(x + xo1 + kx));
                    const float4 ulo = float4(
                        as_type<float>(u4.x << 16), as_type<float>(u4.x & 0xFFFF0000u),
                        as_type<float>(u4.y << 16), as_type<float>(u4.y & 0xFFFF0000u));
                    const float4 uhi = float4(
                        as_type<float>(u4.z << 16), as_type<float>(u4.z & 0xFFFF0000u),
                        as_type<float>(u4.w << 16), as_type<float>(u4.w & 0xFFFF0000u));
                    const float4 vlo = float4(
                        as_type<float>(v4.x << 16), as_type<float>(v4.x & 0xFFFF0000u),
                        as_type<float>(v4.y << 16), as_type<float>(v4.y & 0xFFFF0000u));
                    const float4 vhi = float4(
                        as_type<float>(v4.z << 16), as_type<float>(v4.z & 0xFFFF0000u),
                        as_type<float>(v4.w << 16), as_type<float>(v4.w & 0xFFFF0000u));
                    sx0 += (ulo.x + ulo.y) + (ulo.z + ulo.w) + (uhi.x + uhi.y) + (uhi.z + uhi.w);
                    sx1 += (vlo.x + vlo.y) + (vlo.z + vlo.w) + (vhi.x + vhi.y) + (vhi.z + vhi.w);

                    simdgroup_matrix<bfloat16_t, 8, 8> B0, B1, B2, B3;
                    B0.thread_elements()[0] = bfloat16_t(pick ? ulo.y : ulo.x);
                    B0.thread_elements()[1] = bfloat16_t(pick ? vlo.y : vlo.x);
                    B1.thread_elements()[0] = bfloat16_t(pick ? ulo.w : ulo.z);
                    B1.thread_elements()[1] = bfloat16_t(pick ? vlo.w : vlo.z);
                    B2.thread_elements()[0] = bfloat16_t(pick ? uhi.y : uhi.x);
                    B2.thread_elements()[1] = bfloat16_t(pick ? vhi.y : vhi.x);
                    B3.thread_elements()[0] = bfloat16_t(pick ? uhi.w : uhi.z);
                    B3.thread_elements()[1] = bfloat16_t(pick ? vhi.w : vhi.z);

                    const uint wd0 = (sub == 0) ? w0a : w0b;
                    simdgroup_matrix<bfloat16_t, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = bfloat16_t(int((wd0      ) & 0xFu));
                    A0.thread_elements()[1] = bfloat16_t(int((wd0 >>  4) & 0xFu));
                    A1.thread_elements()[0] = bfloat16_t(int((wd0 >>  8) & 0xFu));
                    A1.thread_elements()[1] = bfloat16_t(int((wd0 >> 12) & 0xFu));
                    A2.thread_elements()[0] = bfloat16_t(int((wd0 >> 16) & 0xFu));
                    A2.thread_elements()[1] = bfloat16_t(int((wd0 >> 20) & 0xFu));
                    A3.thread_elements()[0] = bfloat16_t(int((wd0 >> 24) & 0xFu));
                    A3.thread_elements()[1] = bfloat16_t(int((wd0 >> 28) & 0xFu));
                    simdgroup_multiply_accumulate(part0, A0, B0, part0);
                    simdgroup_multiply_accumulate(part0, A1, B1, part0);
                    simdgroup_multiply_accumulate(part0, A2, B2, part0);
                    simdgroup_multiply_accumulate(part0, A3, B3, part0);

                    const uint wd1 = (sub == 0) ? w1a : w1b;
                    A0.thread_elements()[0] = bfloat16_t(int((wd1      ) & 0xFu));
                    A0.thread_elements()[1] = bfloat16_t(int((wd1 >>  4) & 0xFu));
                    A1.thread_elements()[0] = bfloat16_t(int((wd1 >>  8) & 0xFu));
                    A1.thread_elements()[1] = bfloat16_t(int((wd1 >> 12) & 0xFu));
                    A2.thread_elements()[0] = bfloat16_t(int((wd1 >> 16) & 0xFu));
                    A2.thread_elements()[1] = bfloat16_t(int((wd1 >> 20) & 0xFu));
                    A3.thread_elements()[0] = bfloat16_t(int((wd1 >> 24) & 0xFu));
                    A3.thread_elements()[1] = bfloat16_t(int((wd1 >> 28) & 0xFu));
                    simdgroup_multiply_accumulate(part1, A0, B0, part1);
                    simdgroup_multiply_accumulate(part1, A1, B1, part1);
                    simdgroup_multiply_accumulate(part1, A2, B2, part1);
                    simdgroup_multiply_accumulate(part1, A3, B3, part1);
                }

                // Exact 64-element group sum over fm/2 = {0,1,2,3} at constant fn.
                sx0 += simd_shuffle_xor(sx0, 4u);
                sx0 += simd_shuffle_xor(sx0, 16u);
                sx1 += simd_shuffle_xor(sx1, 4u);
                sx1 += simd_shuffle_xor(sx1, 16u);

                acc0.thread_elements()[0] = fma(
                    sc0, part0.thread_elements()[0], fma(bi0, sx0, acc0.thread_elements()[0]));
                acc0.thread_elements()[1] = fma(
                    sc0, part0.thread_elements()[1], fma(bi0, sx1, acc0.thread_elements()[1]));
                acc1.thread_elements()[0] = fma(
                    sc1, part1.thread_elements()[0], fma(bi1, sx0, acc1.thread_elements()[0]));
                acc1.thread_elements()[1] = fma(
                    sc1, part1.thread_elements()[1], fma(bi1, sx1, acc1.thread_elements()[1]));
            }

            threadgroup float buf[SK * 128];
            simdgroup_store(acc0, buf + ks * 128, 8);
            simdgroup_store(acc1, buf + ks * 128 + 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int e = int(tid); e < 128; e += int(threads_per_threadgroup.x)) {
                const int tileIdx = e >> 6;
                const int inTile = e & 63;
                const int nl = inTile >> 3;
                const int c = inTile & 7;
                if (c < count) {
                    float val = buf[e];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) {
                        val += buf[s * 128 + e];
                    }
                    out[size_t(rowStart + c) * N + (nb0 + tileIdx * 8 + nl)] =
                        static_cast<bfloat16_t>(val);
                }
            }
            """,
        header: Inkling2Kernels.header)

    /// Zero-copy fused Gate|Up + SiLU Q4 g64 multi-row MMA kernel:
    /// NSG = 2 (16 outputs/TG), SK = 2 (128 threads/TG, 2 KB TG mem).
    /// Reads `x` once per output block, computes gate and up side-by-side, applies
    /// FP32 `silu(gate) * up`, and stores BF16 `[M, N]` directly.
    private static let q4M8SwiGLUKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q4_m8_swiglu",
        inputNames: ["x", "wGate", "sGate", "bGate", "wUp", "sUp", "bUp"],
        outputNames: ["out"],
        source: """
            const int M = int(x_shape[0]);
            const int rowStart = int(threadgroup_position_in_grid.y) * 8;
            const int count = min(8, M - rowStart);
            if (count <= 0) {
                return;
            }
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int ks = sg % SK;
            const int ns = sg / SK;
            const int tgN = int(threadgroup_position_in_grid.x) * (8 * NSG);
            const int nb = tgN + ns * 8;

            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const int pick = fm & 1;

            const size_t xo0 = size_t(rowStart + min(fn, count - 1)) * K;
            const size_t xo1 = size_t(rowStart + min(fn + 1, count - 1)) * K;

            const int r = nb + fm;
            const device uint* wrowG = wGate + size_t(r) * (K / 8);
            const device uint* wrowU = wUp + size_t(r) * (K / 8);
            const device bfloat16_t* srowG = sGate + size_t(r) * (K / 64);
            const device bfloat16_t* browG = bGate + size_t(r) * (K / 64);
            const device bfloat16_t* srowU = sUp + size_t(r) * (K / 64);
            const device bfloat16_t* browU = bUp + size_t(r) * (K / 64);

            simdgroup_float8x8 accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            const uint wLaneOff = uint(fn / 2);
            const int xLaneOff = (fm / 2) * 8;

            for (int g = ks; g < K / 64; g += SK) {
                const device uint* wg = wrowG + size_t(g) * 8u + wLaneOff;
                const device uint* wu = wrowU + size_t(g) * 8u + wLaneOff;
                const uint wGa = wg[0];
                const uint wGb = wg[4];
                const uint wUa = wu[0];
                const uint wUb = wu[4];
                const float scG = float(srowG[g]);
                const float biG = float(browG[g]);
                const float scU = float(srowU[g]);
                const float biU = float(browU[g]);

                simdgroup_float8x8 partG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 partU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float sx0 = 0.0f;
                float sx1 = 0.0f;

                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    const int kx = g * 64 + sub * 32 + xLaneOff;
                    const uint4 u4 = *((const device uint4*)(x + xo0 + kx));
                    const uint4 v4 = *((const device uint4*)(x + xo1 + kx));
                    const float4 ulo = float4(
                        as_type<float>(u4.x << 16), as_type<float>(u4.x & 0xFFFF0000u),
                        as_type<float>(u4.y << 16), as_type<float>(u4.y & 0xFFFF0000u));
                    const float4 uhi = float4(
                        as_type<float>(u4.z << 16), as_type<float>(u4.z & 0xFFFF0000u),
                        as_type<float>(u4.w << 16), as_type<float>(u4.w & 0xFFFF0000u));
                    const float4 vlo = float4(
                        as_type<float>(v4.x << 16), as_type<float>(v4.x & 0xFFFF0000u),
                        as_type<float>(v4.y << 16), as_type<float>(v4.y & 0xFFFF0000u));
                    const float4 vhi = float4(
                        as_type<float>(v4.z << 16), as_type<float>(v4.z & 0xFFFF0000u),
                        as_type<float>(v4.w << 16), as_type<float>(v4.w & 0xFFFF0000u));
                    sx0 += (ulo.x + ulo.y) + (ulo.z + ulo.w) + (uhi.x + uhi.y) + (uhi.z + uhi.w);
                    sx1 += (vlo.x + vlo.y) + (vlo.z + vlo.w) + (vhi.x + vhi.y) + (vhi.z + vhi.w);

                    simdgroup_matrix<bfloat16_t, 8, 8> B0, B1, B2, B3;
                    B0.thread_elements()[0] = bfloat16_t(pick ? ulo.y : ulo.x);
                    B0.thread_elements()[1] = bfloat16_t(pick ? vlo.y : vlo.x);
                    B1.thread_elements()[0] = bfloat16_t(pick ? ulo.w : ulo.z);
                    B1.thread_elements()[1] = bfloat16_t(pick ? vlo.w : vlo.z);
                    B2.thread_elements()[0] = bfloat16_t(pick ? uhi.y : uhi.x);
                    B2.thread_elements()[1] = bfloat16_t(pick ? vhi.y : vhi.x);
                    B3.thread_elements()[0] = bfloat16_t(pick ? uhi.w : uhi.z);
                    B3.thread_elements()[1] = bfloat16_t(pick ? vhi.w : vhi.z);

                    const uint wdG = (sub == 0) ? wGa : wGb;
                    simdgroup_matrix<bfloat16_t, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = bfloat16_t(int((wdG      ) & 0xFu));
                    A0.thread_elements()[1] = bfloat16_t(int((wdG >>  4) & 0xFu));
                    A1.thread_elements()[0] = bfloat16_t(int((wdG >>  8) & 0xFu));
                    A1.thread_elements()[1] = bfloat16_t(int((wdG >> 12) & 0xFu));
                    A2.thread_elements()[0] = bfloat16_t(int((wdG >> 16) & 0xFu));
                    A2.thread_elements()[1] = bfloat16_t(int((wdG >> 20) & 0xFu));
                    A3.thread_elements()[0] = bfloat16_t(int((wdG >> 24) & 0xFu));
                    A3.thread_elements()[1] = bfloat16_t(int((wdG >> 28) & 0xFu));
                    simdgroup_multiply_accumulate(partG, A0, B0, partG);
                    simdgroup_multiply_accumulate(partG, A1, B1, partG);
                    simdgroup_multiply_accumulate(partG, A2, B2, partG);
                    simdgroup_multiply_accumulate(partG, A3, B3, partG);

                    const uint wdU = (sub == 0) ? wUa : wUb;
                    A0.thread_elements()[0] = bfloat16_t(int((wdU      ) & 0xFu));
                    A0.thread_elements()[1] = bfloat16_t(int((wdU >>  4) & 0xFu));
                    A1.thread_elements()[0] = bfloat16_t(int((wdU >>  8) & 0xFu));
                    A1.thread_elements()[1] = bfloat16_t(int((wdU >> 12) & 0xFu));
                    A2.thread_elements()[0] = bfloat16_t(int((wdU >> 16) & 0xFu));
                    A2.thread_elements()[1] = bfloat16_t(int((wdU >> 20) & 0xFu));
                    A3.thread_elements()[0] = bfloat16_t(int((wdU >> 24) & 0xFu));
                    A3.thread_elements()[1] = bfloat16_t(int((wdU >> 28) & 0xFu));
                    simdgroup_multiply_accumulate(partU, A0, B0, partU);
                    simdgroup_multiply_accumulate(partU, A1, B1, partU);
                    simdgroup_multiply_accumulate(partU, A2, B2, partU);
                    simdgroup_multiply_accumulate(partU, A3, B3, partU);
                }

                sx0 += simd_shuffle_xor(sx0, 4u);
                sx0 += simd_shuffle_xor(sx0, 16u);
                sx1 += simd_shuffle_xor(sx1, 4u);
                sx1 += simd_shuffle_xor(sx1, 16u);

                accG.thread_elements()[0] = fma(
                    scG, partG.thread_elements()[0], fma(biG, sx0, accG.thread_elements()[0]));
                accG.thread_elements()[1] = fma(
                    scG, partG.thread_elements()[1], fma(biG, sx1, accG.thread_elements()[1]));
                accU.thread_elements()[0] = fma(
                    scU, partU.thread_elements()[0], fma(biU, sx0, accU.thread_elements()[0]));
                accU.thread_elements()[1] = fma(
                    scU, partU.thread_elements()[1], fma(biU, sx1, accU.thread_elements()[1]));
            }

            threadgroup float buf[SK * NSG * 128];
            threadgroup float* mine = buf + (ks * NSG + ns) * 128;
            simdgroup_store(accG, mine, 8);
            simdgroup_store(accU, mine + 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int e = int(tid); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                const int sn = e >> 6;
                const int inTile = e & 63;
                const int nl = inTile >> 3;
                const int c = inTile & 7;
                if (c < count) {
                    float gv = buf[(0 * NSG + sn) * 128 + inTile];
                    float uv = buf[(0 * NSG + sn) * 128 + 64 + inTile];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) {
                        gv += buf[(s * NSG + sn) * 128 + inTile];
                        uv += buf[(s * NSG + sn) * 128 + 64 + inTile];
                    }
                    const float siluG = gv / (1.0f + metal::exp(-gv));
                    out[size_t(rowStart + c) * N + (tgN + sn * 8 + nl)] =
                        static_cast<bfloat16_t>(siluG * uv);
                }
            }
            """,
        header: Inkling2Kernels.header)

    /// Fused residual add + FP32 RMSNorm (H = 2304, 256 threads/TG, 9 elems/thread):
    /// Replaces 5 MLX ops (`res.f32 + x.f32`, `rmsNorm`, two casts) with 1 pass.
    private static let addNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_norm",
        inputNames: ["x", "residual", "weight"],
        outputNames: ["normed", "sumOut"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            constexpr int PER = (H + 255) / 256;

            const size_t base = size_t(row) * H;
            float vals[PER];
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < PER; k++) {
                const int i = int(tid) + k * 256;
                if (i < H) {
                    const float v = float(residual[base + i]) + float(x[base + i]);
                    vals[k] = v;
                    sq = fma(v, v, sq);
                }
            }

            sq = simd_sum(sq);
            threadgroup float sgSq[8];
            if (lane == 0u) {
                sgSq[sg] = sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (int s = 0; s < 8; s++) {
                    total += sgSq[s];
                }
                const float eps = as_type<float>(uint(EPS_BITS));
                sgSq[0] = metal::rsqrt(total / float(H) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = sgSq[0];

            #pragma unroll
            for (int k = 0; k < PER; k++) {
                const int i = int(tid) + k * 256;
                if (i < H) {
                    const float v = vals[k];
                    sumOut[base + i] = static_cast<bfloat16_t>(v);
                    normed[base + i] = static_cast<bfloat16_t>(v * inv * float(weight[i]));
                }
            }
            """)

    /// Fused 4-tap feature weighted sum + FP32 RMSNorm (1 TG per token row, 256 threads):
    /// Replaces ~12 MLX ops (`mixFeatures`) with 1 pass.
    private static let mixFeaturesKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_features_rms",
        inputNames: ["features", "alphaRow", "weight"],
        outputNames: ["out"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            constexpr int PER = (H + 255) / 256;

            const float a0 = alphaRow[0];
            const float a1 = alphaRow[1];
            const float a2 = alphaRow[2];
            const float a3 = alphaRow[3];

            const size_t fBase = size_t(row) * (4 * H);
            float vals[PER];
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < PER; k++) {
                const int i = int(tid) + k * 256;
                if (i < H) {
                    float m = float(features[fBase + i]) * a0;
                    m = fma(float(features[fBase + H + i]), a1, m);
                    m = fma(float(features[fBase + 2 * H + i]), a2, m);
                    m = fma(float(features[fBase + 3 * H + i]), a3, m);
                    vals[k] = m;
                    sq = fma(m, m, sq);
                }
            }

            sq = simd_sum(sq);
            threadgroup float sgSq[8];
            if (lane == 0u) {
                sgSq[sg] = sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (int s = 0; s < 8; s++) {
                    total += sgSq[s];
                }
                const float eps = as_type<float>(uint(EPS_BITS));
                sgSq[0] = metal::rsqrt(total / float(H) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = sgSq[0];

            const size_t oBase = size_t(row) * H;
            #pragma unroll
            for (int k = 0; k < PER; k++) {
                const int i = int(tid) + k * 256;
                if (i < H) {
                    out[oBase + i] = static_cast<bfloat16_t>(vals[k] * inv * float(weight[i]));
                }
            }
            """)

    // MARK: Launch Wrappers

    static func q4Linear(_ x: MLXArray, weight w: Q4Weight) -> MLXArray? {
        guard x.dtype == .bfloat16, x.ndim == 2, x.dim(1) == w.k else { return nil }
        let m = x.dim(0)
        guard m > 0 else { return nil }
        let sk = 4
        let gridX = (w.n / 16) * (32 * sk)
        let gridY = (m + 7) / 8
        return q4M8Kernel(
            [x, w.weight, w.scales, w.biases],
            template: [("N", w.n), ("K", w.k), ("SK", sk)],
            grid: (gridX, gridY, 1),
            threadGroup: (32 * sk, 1, 1),
            outputShapes: [[m, w.n]],
            outputDTypes: [.bfloat16])[0]
    }

    static func q4SwiGLU(_ x: MLXArray, gate g: Q4Weight, up u: Q4Weight) -> MLXArray? {
        guard x.dtype == .bfloat16, x.ndim == 2, x.dim(1) == g.k,
            g.n == u.n, g.k == u.k, g.n % 16 == 0, g.k % 128 == 0
        else { return nil }
        let m = x.dim(0)
        guard m > 0 else { return nil }
        let nsg = 2
        let sk = 2
        let gridX = (g.n / (8 * nsg)) * (32 * nsg * sk)
        let gridY = (m + 7) / 8
        return q4M8SwiGLUKernel(
            [x, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases],
            template: [("N", g.n), ("K", g.k), ("NSG", nsg), ("SK", sk)],
            grid: (gridX, gridY, 1),
            threadGroup: (32 * nsg * sk, 1, 1),
            outputShapes: [[m, g.n]],
            outputDTypes: [.bfloat16])[0]
    }

    static func addNorm(
        _ x: MLXArray, _ residual: MLXArray, weight: MLXArray, eps: Float
    ) -> (MLXArray, MLXArray)? {
        guard Inkling2DSparkBlockConfig.fusedNormsEnabled,
            x.dtype == .bfloat16, residual.dtype == .bfloat16, weight.dtype == .bfloat16,
            x.shape == residual.shape, x.ndim >= 2
        else { return nil }
        let h = x.dim(x.ndim - 1)
        guard h == weight.dim(0), h > 0, h <= 4096 else { return nil }
        let rows = x.size / h
        guard rows > 0 else { return nil }
        let x2 = x.reshaped(rows, h)
        let r2 = residual.reshaped(rows, h)
        let out = addNormKernel(
            [x2, r2, weight],
            template: [("H", h), ("EPS_BITS", Int(eps.bitPattern))],
            grid: (rows * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, h], [rows, h]],
            outputDTypes: [.bfloat16, .bfloat16])
        return (out[0].reshaped(x.shape), out[1].reshaped(x.shape))
    }

    static func mixFeaturesRMS(
        _ features: MLXArray, alphaRow: MLXArray, weight: MLXArray,
        featureCount: Int, hiddenSize: Int, eps: Float
    ) -> MLXArray? {
        guard Inkling2DSparkBlockConfig.fusedNormsEnabled,
            featureCount == 4, features.dtype == .bfloat16,
            alphaRow.dtype == .float32, alphaRow.size == 4,
            weight.dtype == .bfloat16, weight.dim(0) == hiddenSize,
            features.ndim == 2, features.dim(1) == 4 * hiddenSize,
            hiddenSize > 0, hiddenSize <= 4096
        else { return nil }
        let n = features.dim(0)
        guard n > 0 else { return nil }
        return mixFeaturesKernel(
            [features, alphaRow.reshaped(4), weight],
            template: [("H", hiddenSize), ("EPS_BITS", Int(eps.bitPattern))],
            grid: (n * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[n, hiddenSize]],
            outputDTypes: [.bfloat16])[0]
    }

    // MARK: Fast Block Forward & Warmup

    func runBlockHidden(
        model: Inkling2DSparkModel,
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        lastPositions: Range<Int>?,
        activeBlock: Int?,
        devicePositions: MLXArray? = nil
    ) -> MLXArray {
        let c = model.configuration
        let batch = anchors.dim(0)
        let block = min(
            c.blockSize,
            max(activeBlock ?? c.blockSize, lastPositions?.upperBound ?? c.blockSize))
        precondition(
            lastPositions.map { $0.lowerBound >= 0 && $0.upperBound <= block } ?? true,
            "blockHidden last rows \(String(describing: lastPositions)) exceed the block")

        let masks = broadcast(
            model.maskEmbedding.reshaped(1, 1, c.hiddenSize),
            to: [batch, block - 1, c.hiddenSize])
        var x = concatenated(
            [anchors.reshaped(batch, 1, c.hiddenSize).asType(model.dtype), masks], axis: 1)
        var residual = x
        var h: MLXArray? = nil
        // Post-verify speculation passes the anchor position on the device (same rule as the stock blockHidden).
        let offsets =
            devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        let qDim = c.numAttentionHeads * c.headDim
        let kvDim = c.numKeyValueHeads * c.headDim
        let useEngine = Inkling2DSparkBlockConfig.blockEngineEnabled

        for (index, layer) in model.layers.enumerated() {
            let lw = layers[index]
            let fullRows = 0 ..< block
            let rows = index == model.layers.count - 1 ? (lastPositions ?? fullRows) : fullRows
            let partial = rows.count != block
            let n = rows.count
            let attention = layer.attention

            var q: MLXArray
            var k: MLXArray
            var v: MLXArray

            if index == 0, !partial, let m0 = layer0Mask, block >= 2 {
                // I-070: project ONLY row 0 (anchor); rows 1..block-1 reuse precomputed mask Q/K/V.
                let anchorIn = anchors.reshaped(batch, 1, c.hiddenSize).asType(model.dtype)
                let hAnchor = inkling2DSparkRMS(anchorIn, layer.inputNorm.weight, eps: model.eps)
                    .asType(model.dtype)
                let qRaw: MLXArray
                let kRaw: MLXArray
                let vRaw: MLXArray
                if useEngine, let qkvW = lw.qkv,
                    let qkvOut = Self.q4Linear(hAnchor.reshaped(batch, c.hiddenSize), weight: qkvW)
                {
                    qRaw = qkvOut[0..., 0 ..< qDim]
                    kRaw = qkvOut[0..., qDim ..< (qDim + kvDim)]
                    vRaw = qkvOut[0..., (qDim + kvDim)...]
                } else {
                    qRaw = attention.qProj(hAnchor)
                    kRaw = attention.kProj(hAnchor)
                    vRaw = attention.vProj(hAnchor)
                }
                let q0 = inkling2DSparkRMS(
                    qRaw.reshaped(batch, 1, c.numAttentionHeads, c.headDim),
                    attention.qNorm.weight, eps: model.eps
                ).asType(model.dtype).transposed(0, 2, 1, 3)
                let k0 = inkling2DSparkRMS(
                    kRaw.reshaped(batch, 1, c.numKeyValueHeads, c.headDim),
                    attention.kNorm.weight, eps: model.eps
                ).asType(model.dtype).transposed(0, 2, 1, 3)
                let v0 = vRaw.reshaped(batch, 1, c.numKeyValueHeads, c.headDim)
                    .transposed(0, 2, 1, 3)
                let qMask = broadcast(
                    m0.q, to: [batch, c.numAttentionHeads, block - 1, c.headDim])
                let kMask = broadcast(
                    m0.k, to: [batch, c.numKeyValueHeads, block - 1, c.headDim])
                let vMask = broadcast(
                    m0.v, to: [batch, c.numKeyValueHeads, block - 1, c.headDim])
                q = concatenated([q0, qMask], axis: 2)
                k = concatenated([k0, kMask], axis: 2)
                v = concatenated([v0, vMask], axis: 2)
            } else {
                let hCur: MLXArray
                if index == 0 {
                    hCur = inkling2DSparkRMS(x, layer.inputNorm.weight, eps: model.eps)
                        .asType(model.dtype)
                } else {
                    let next = model.addNormPair(x, residual, layer.inputNorm.weight)
                    hCur = next.0
                    residual = next.1
                }
                h = hCur
                if !partial, useEngine, let qkvW = lw.qkv,
                    let qkvOut = Self.q4Linear(
                        hCur.reshaped(batch * block, c.hiddenSize), weight: qkvW)
                {
                    let qkv = qkvOut.reshaped(batch, block, qDim + 2 * kvDim)
                    q = qkv[0..., 0..., 0 ..< qDim]
                        .reshaped(batch, block, c.numAttentionHeads, c.headDim)
                    k = qkv[0..., 0..., qDim ..< (qDim + kvDim)]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                    v = qkv[0..., 0..., (qDim + kvDim)...]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        .transposed(0, 2, 1, 3)
                } else {
                    let hQ = partial ? hCur[0..., rows, 0...] : hCur
                    if useEngine, let qW = lw.q,
                        let qOut = Self.q4Linear(hQ.reshaped(batch * n, c.hiddenSize), weight: qW)
                    {
                        q = qOut.reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    } else {
                        q = attention.qProj(hQ).reshaped(batch, n, c.numAttentionHeads, c.headDim)
                    }
                    if useEngine, let kvW = lw.kv,
                        let kvOut = Self.q4Linear(
                            hCur.reshaped(batch * block, c.hiddenSize), weight: kvW)
                    {
                        let kv = kvOut.reshaped(batch, block, 2 * kvDim)
                        k = kv[0..., 0..., 0 ..< kvDim]
                            .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        v = kv[0..., 0..., kvDim...]
                            .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                            .transposed(0, 2, 1, 3)
                    } else {
                        k = attention.kProj(hCur)
                            .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        v = attention.vProj(hCur)
                            .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                            .transposed(0, 2, 1, 3)
                    }
                }
                q = inkling2DSparkRMS(q, attention.qNorm.weight, eps: model.eps)
                    .asType(model.dtype).transposed(0, 2, 1, 3)
                k = inkling2DSparkRMS(k, attention.kNorm.weight, eps: model.eps)
                    .asType(model.dtype).transposed(0, 2, 1, 3)
            }

            let shift = rows.lowerBound
            if batch == 1, devicePositions == nil {
                q = model.rope(q, offset: positions[0] + shift)
                k = model.rope(k, offset: positions[0])
            } else {
                q = model.rope(q, offsets: offsets + MLXArray(Int32(shift)))
                k = model.rope(k, offsets: offsets)
            }
            let context = contexts[index]
            let keys = concatenated([context.keys, k], axis: 2)
            let values = concatenated([context.values, v], axis: 2)
            var mask = context.mask
            if partial, let m = mask, m.ndim == 4, m.dim(2) == block {
                mask = m[0..., 0..., rows, 0...]
            }
            let output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: scale, mask: mask)
            let attnFlat = output.transposed(0, 2, 1, 3).reshaped(batch * n, qDim)
            let attended: MLXArray
            if useEngine, let oW = lw.o, let oOut = Self.q4Linear(attnFlat, weight: oW) {
                attended = oOut.reshaped(batch, n, c.hiddenSize)
            } else {
                attended = attention.oProj(attnFlat.reshaped(batch, n, qDim))
            }

            let resSlice = partial ? residual[0..., rows, 0...] : residual
            let post = model.addNormPair(attended, resSlice, layer.postAttentionNorm.weight)
            let hMlp = post.0
            residual = post.1
            h = hMlp

            let mlpOut: MLXArray
            if useEngine, let gW = lw.gate, let uW = lw.up, let dW = lw.down,
                let act = Self.q4SwiGLU(
                    hMlp.reshaped(batch * n, c.hiddenSize), gate: gW, up: uW),
                let down = Self.q4Linear(act, weight: dW)
            {
                mlpOut = down.reshaped(batch, n, c.hiddenSize)
            } else {
                mlpOut = layer.mlp(hMlp)
            }

            if index == model.layers.count - 1, partial {
                return model.addNormPair(mlpOut, residual, model.norm.weight).0
            }
            x = mlpOut
        }
        _ = h
        return model.addNormPair(x, residual, model.norm.weight).0
    }

    /// Compiles all custom DSpark block Metal pipelines once at load time.
    func warm(model: Inkling2DSparkModel) {
        let c = model.configuration
        var targets: [MLXArray] = []
        let dummyH = MLXArray.zeros([8, c.hiddenSize], dtype: .bfloat16)
        let dummyQ = MLXArray.zeros([8, c.numAttentionHeads * c.headDim], dtype: .bfloat16)
        let dummyI = MLXArray.zeros([8, c.intermediateSize], dtype: .bfloat16)
        if Inkling2DSparkBlockConfig.blockEngineEnabled {
            if let l0 = layers.first {
                if let qkv = l0.qkv, let y = Self.q4Linear(dummyH, weight: qkv) {
                    targets.append(y)
                }
                if let o = l0.o, let y = Self.q4Linear(dummyQ, weight: o) {
                    targets.append(y)
                }
                if let g = l0.gate, let u = l0.up, let y = Self.q4SwiGLU(dummyH, gate: g, up: u) {
                    targets.append(y)
                }
                if let d = l0.down, let y = Self.q4Linear(dummyI, weight: d) {
                    targets.append(y)
                }
            }
            if let lLast = layers.last {
                if let q = lLast.q, let y = Self.q4Linear(dummyH, weight: q) {
                    targets.append(y)
                }
                if let kv = lLast.kv, let y = Self.q4Linear(dummyH, weight: kv) {
                    targets.append(y)
                }
            }
        }
        if Inkling2DSparkBlockConfig.fusedNormsEnabled {
            if let an = Self.addNorm(
                dummyH, dummyH, weight: model.norm.weight, eps: model.eps)
            {
                targets += [an.0, an.1]
            }
            if let alpha = model.fuseAlpha, let l0 = model.layers.first {
                let dummyFeat = MLXArray.zeros([1, c.featureWidth], dtype: .bfloat16)
                if let mf = Self.mixFeaturesRMS(
                    dummyFeat, alphaRow: alpha[0], weight: l0.featureNorm.weight,
                    featureCount: c.featureCount, hiddenSize: c.hiddenSize, eps: model.eps)
                {
                    targets.append(mf)
                }
            }
        }
        if !targets.isEmpty {
            eval(targets)
        }
    }
}
