// Derived from submission 47802376-caf1-4f2f-8990-b7e68548894b's Inkling2BytesCertified.swift (Apache 2.0). Changed for: none; taken unchanged into terrapinelf's union entry.
// Certified-exact greedy token selection over the unembedding.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Picks each row's greedy token without the full `[R, vocab]` product, and proves it equal to the
/// token of the full product (`softcap(rowProduct(h, W))`, first index of the maximum).
///
/// 1. A centered int5 proxy (`-15.5...15.5`, 5 bits + FP16 scale/64) bounds every row's FP32
///    product `|a_j - q_j·h| <= c_j ‖h‖` with `c_j = ‖w_j - q_j‖ + γ(‖q_j‖ + ‖w_j‖)` through
///    monotone softcap envelopes. Greedy mode tracks proxy argmax `j*` and evaluates
///    `softcap(rowProduct(h, w_{j*}))` exactly (1 MMA tile/row) for a 2x tighter `1×` radius.
/// 2. Rows reaching the best lower bound are re-bounded with int8; remaining rows get exact logits
///    from the `rowProduct` MMA tile and the first maximum is returned.
public final class Inkling2CertifiedHead: @unchecked Sendable {
    public let rows: Int
    public let columns: Int
    let weight: MLXArray
    let codes4: MLXArray
    let scales4: MLXArray
    let bound4: MLXArray
    let codes5: MLXArray
    let scales5: MLXArray
    let bound5: MLXArray
    let codes8: MLXArray
    let scales8: MLXArray
    let bound8: MLXArray
    private struct ShortlistQ4 {
        let list: MLXArray
        let codes4: MLXArray
        let scales4: MLXArray
    }
    private let shortlistQ4Lock = NSLock()
    private var cachedShortlistQ4: ShortlistQ4?
    private static let dsparkQ4Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["INKLING2_CERTIFIED_DSPARK_Q4"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// The engine's softcap of every bf16 logit, and its monotone envelopes.
    public let softcapEnvelope: Envelope
    let softcapTable: MLXArray
    let lowerEnvelope: MLXArray
    let upperEnvelope: MLXArray
    /// Number of bf16 grid steps where the GPU softcap decreases (8 on M5: |x| in 236 ... 249).
    public let softcapDecreasingSteps: Int

    public static let group = 64
    /// Exact-stage threadgroups; tiles beyond them loop (grid stride).
    static let exactThreadgroups = 64
    /// Stage-2 simdgroups; list rows beyond them loop.
    static let listSimdgroups = 1024
    /// Stage-2 threadgroups of the MMA proxy; list tiles beyond them loop.
    static let listTileGroups = 256
    /// Adaptive Stage-2 skip threshold: when Stage 1 leaves `<= stage2SkipThreshold` survivors,
    /// Stage 2 `int8` exits in 1 cycle and Stage 3 exact BF16 evaluates `list1` directly.
    static let stage2SkipThreshold: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_SKIP2"]
        return raw.flatMap(Int.init).map { max(0, $0) } ?? 256
    }()

    public struct Selection {
        /// `[R]` int32 tokens.
        public let tokens: MLXArray
        /// `[R]` int32: 1 where the row's full logits would hold a NaN (the engine's non-finite rule).
        public let nonFinite: MLXArray
        /// `[2]` uint32: rows re-bounded by the int8 proxy, rows given exact logits (union over R).
        public let candidateCounts: MLXArray
    }

    /// A map of bf16 values tabulated on all 65,536 bf16 bit patterns, with monotone envelopes, so
    /// bounds `l <= x <= u` on a bf16 value become bounds `lower[l] <= map(x) <= upper[u]` even
    /// where the map (as the GPU evaluates it) is not monotone.
    public struct Envelope: @unchecked Sendable {
        /// `[65536]` float32: the map at every bf16 bit pattern.
        public let table: MLXArray
        /// `[65536]` float32, non-decreasing along the bf16 order (±infinity included): the
        /// minimum of the map over every non-NaN value at or above the pattern's value. NaN at
        /// NaN patterns.
        public let lower: MLXArray
        /// `[65536]` float32, non-decreasing: the maximum of the map over every non-NaN value at or
        /// below the pattern's value. NaN at NaN patterns.
        public let upper: MLXArray
        /// Steps along the bf16 order where the map decreases.
        public let decreasingSteps: Int

        /// Tabulates `transform`, which receives all 65,536 bf16 values as one bf16 `[65536]`
        /// array and must apply the consumer's own ops (same dtypes, same order), so the table
        /// holds exactly what the consumer computes. The result is stored as float32 (exact for
        /// bf16, f16 and f32 results).
        public init(_ transform: (MLXArray) -> MLXArray) {
            let grid = MLXArray(Array(UInt16(0) ... UInt16.max), [65536]).view(dtype: .bfloat16)
            let table = transform(grid).asType(.float32)
            eval(table)
            let f = table.asArray(Float.self)
            let values = grid.asType(.float32).asArray(Float.self)
            // Every non-NaN value, ±infinity included: a bound that rounds to ±infinity still
            // gets a finite or infinite envelope value, never NaN.
            let ordered = (0 ..< 65536).filter { !values[$0].isNaN }
                .sorted { values[$0] < values[$1] || (values[$0] == values[$1] && $0 < $1) }
            var down = [Float](repeating: .nan, count: 65536)
            var up = [Float](repeating: .nan, count: 65536)
            var running = -Float.infinity
            var decreasing = 0
            for (i, index) in ordered.enumerated() {
                if i > 0, f[index] < f[ordered[i - 1]] { decreasing += 1 }
                running = max(running, f[index])
                up[index] = running
            }
            running = .infinity
            for index in ordered.reversed() {
                running = min(running, f[index])
                down[index] = running
            }
            self.table = table
            self.lower = MLXArray(down, [65536])
            self.upper = MLXArray(up, [65536])
            self.decreasingSteps = decreasing
            eval(self.lower, self.upper)
        }

        /// The identity on bf16 values: bounds of the bf16-rounded product itself.
        public static func identity() -> Envelope { Envelope { $0 } }
    }

    /// `weight`: the unembedding `[N, K]` bf16 the engine multiplies (K a multiple of 256).
    /// `softcap`: the engine's FP32 logit transform, evaluated here once on every bf16 value.
    public init(weight: MLXArray, softcap: (MLXArray) -> MLXArray) throws {
        guard weight.ndim == 2, weight.dtype == .bfloat16, weight.dim(1) % 256 == 0 else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs bf16 [N, K], K % 256 == 0")
        }
        rows = weight.dim(0)
        columns = weight.dim(1)
        self.weight = weight
        let bits = weight.view(dtype: .uint16).asArray(UInt16.self)
        let built = bits.withUnsafeBufferPointer {
            Self.buildProxies($0, rows: weight.dim(0), columns: weight.dim(1))
        }
        (codes4, scales4, bound4) = built.p4
        (codes5, scales5, bound5) = built.p5
        (codes8, scales8, bound8) = built.p8

        let envelope = Envelope { softcap($0.asType(.float32)) }
        softcapEnvelope = envelope
        softcapTable = envelope.table
        lowerEnvelope = envelope.lower
        upperEnvelope = envelope.upper
        softcapDecreasingSteps = envelope.decreasingSteps
        eval(
            codes4, scales4, bound4, codes5, scales5, bound5, codes8, scales8, bound8,
            lowerEnvelope, upperEnvelope)
    }

    // MARK: Proxies

    /// Symmetric per-64 proxies (centered int4 `-7.5...7.5`, centered int5 `-15.5...15.5`, and int8)
    /// with FP16 scales and per-row bound constants (rounded up).
    static func buildProxies(_ bits: UnsafeBufferPointer<UInt16>, rows n: Int, columns k: Int) -> (
        p4: (MLXArray, MLXArray, MLXArray),
        p5: (MLXArray, MLXArray, MLXArray),
        p8: (MLXArray, MLXArray, MLXArray)
    ) {
        let groups = k / group
        let tiles = (n + 7) / 8
        var codes4 = [UInt32](repeating: 0, count: tiles * k)
        var codes5 = [UInt32](repeating: 0, count: n * (k / 32 * 5))
        var codes8 = [Int8](repeating: 0, count: n * k)
        var scales4 = [Float16](repeating: 1, count: tiles * groups * 8)
        var scales5 = [Float16](repeating: 1, count: n * groups)
        var scales8 = [Float16](repeating: 1, count: n * groups)
        var bound4 = [Float](repeating: 0, count: n)
        var bound5 = [Float](repeating: 0, count: n)
        var bound8 = [Float](repeating: 0, count: n)
        // Proxy sums: own FMA chains (RNE). Exact sums: MMA accumulation, budgeted at 4 ulp-halves.
        let terms = Double(k + 64)
        let gammaProxy = terms * 0x1p-22 / (1 - terms * 0x1p-22)
        let gammaExact = terms * 0x1p-22 / (1 - terms * 0x1p-22)
        codes4.withUnsafeMutableBufferPointer { c4 in
            codes5.withUnsafeMutableBufferPointer { c5 in
                codes8.withUnsafeMutableBufferPointer { c8 in
                    scales4.withUnsafeMutableBufferPointer { s4 in
                        scales5.withUnsafeMutableBufferPointer { s5 in
                            scales8.withUnsafeMutableBufferPointer { s8 in
                                bound4.withUnsafeMutableBufferPointer { b4 in
                                    bound5.withUnsafeMutableBufferPointer { b5 in
                                        bound8.withUnsafeMutableBufferPointer { b8 in
                                            let pass = ProxyPass(
                                                bits: bits, rows: n, columns: k,
                                                gammaProxy: gammaProxy, gammaExact: gammaExact,
                                                codes4: c4, codes5: c5, codes8: c8,
                                                scales4: s4, scales5: s5, scales8: s8,
                                                bound4: b4, bound5: b5, bound8: b8)
                                            DispatchQueue.concurrentPerform(iterations: (n + 255) / 256) {
                                                pass.run(rowsFrom: $0 * 256, to: min(n, $0 * 256 + 256))
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (
            (MLXArray(codes4, [tiles, k]), MLXArray(scales4, [tiles, groups * 8]), MLXArray(bound4, [n])),
            (
                MLXArray(codes5, [n, k / 32 * 5]), MLXArray(scales5, [n, groups]),
                MLXArray(bound5, [n])
            ),
            (MLXArray(codes8, [n, k]), MLXArray(scales8, [n, groups]), MLXArray(bound8, [n]))
        )
    }

    private struct ProxyPass: @unchecked Sendable {
        let bits: UnsafeBufferPointer<UInt16>
        let rows: Int
        let columns: Int
        let gammaProxy: Double
        let gammaExact: Double
        let codes4: UnsafeMutableBufferPointer<UInt32>
        let codes5: UnsafeMutableBufferPointer<UInt32>
        let codes8: UnsafeMutableBufferPointer<Int8>
        let scales4: UnsafeMutableBufferPointer<Float16>
        let scales5: UnsafeMutableBufferPointer<Float16>
        let scales8: UnsafeMutableBufferPointer<Float16>
        let bound4: UnsafeMutableBufferPointer<Float>
        let bound5: UnsafeMutableBufferPointer<Float>
        let bound8: UnsafeMutableBufferPointer<Float>

        func run(rowsFrom start: Int, to end: Int) {
            let k = columns
            let groups = k / group
            let wordsPerRow5 = k / 32 * 5
            var w = [Double](repeating: 0, count: k)
            var q5 = [UInt64](repeating: 0, count: k)
            for row in start ..< end {
                var wn = 0.0
                for i in 0 ..< k {
                    let value = Double(Float(bitPattern: UInt32(bits[row * k + i]) << 16))
                    w[i] = value
                    wn += value * value
                }
                var err4 = 0.0
                var qn4 = 0.0
                var err5 = 0.0
                var qn5 = 0.0
                var err8 = 0.0
                var qn8 = 0.0
                let tile4 = row >> 3
                let fm4 = row & 7
                let tileCodeBase4 = tile4 * k
                let tileScaleBase4 = tile4 * groups * 8
                for g in 0 ..< groups {
                    let gStart = g * group, gEnd = gStart + group
                    var amax = 0.0
                    for i in gStart ..< gEnd { amax = max(amax, abs(w[i])) }
                    // Centered int4 (-7.5 ... 7.5) with closed-form MSE scale refit, packed directly
                    // in 8-row MMA lane order `[tiles, K/32, 32]` so every 32-lane read is one
                    // 128-byte coalesced cache line for both GEMV (R=1..4) and MMA (R=5..64).
                    var s4_0 = Float16(Float(amax / 7.5))
                    if !(s4_0 > 0) || !s4_0.isFinite { s4_0 = 1 }
                    var bestS4 = s4_0
                    var s4_1 = Float16(Float(amax * 0.88 / 7.5))
                    if s4_1 > 0 && s4_1.isFinite {
                        let inv1 = 1.0 / Double(s4_1)
                        var num = 0.0, den = 0.0
                        for i in gStart ..< gEnd {
                            let q = max(-7.5, min(7.5, floor(w[i] * inv1) + 0.5))
                            num += w[i] * q; den += q * q
                        }
                        if den > 0 { let c = Float16(Float(num / den)); if c > 0 && c.isFinite { s4_1 = c } }
                        let sd0 = Double(s4_0), inv0 = 1.0 / sd0, sd1 = Double(s4_1), inv1b = 1.0 / sd1
                        var e0 = 0.0, e1 = 0.0
                        for i in gStart ..< gEnd {
                            let da = w[i] - max(-7.5, min(7.5, floor(w[i] * inv0) + 0.5)) * sd0
                            let db = w[i] - max(-7.5, min(7.5, floor(w[i] * inv1b) + 0.5)) * sd1
                            e0 += da * da; e1 += db * db
                        }
                        if e1 < e0 { bestS4 = s4_1 }
                    }
                    let sd4 = Double(bestS4), inv4 = 1.0 / sd4
                    for wordIdx in 0 ..< 8 {
                        let b = gStart + wordIdx * 8
                        var packed: UInt32 = 0
                        for t in 0 ..< 8 {
                            let val = w[b + t]
                            let q = max(-7.5, min(7.5, floor(val * inv4) + 0.5))
                            let code = q.isFinite ? max(0, min(15, Int(q + 7.5))) : 8
                            let d = (Double(code) - 7.5) * sd4
                            err4 += (val - d) * (val - d); qn4 += d * d
                            packed |= UInt32(code) << (4 * t)
                        }
                        let halfIdx = wordIdx >> 2
                        let qIdx = wordIdx & 3
                        let lane = ((fm4 & 4) << 2) | ((qIdx & 2) << 2) | ((fm4 & 3) << 1) | (qIdx & 1)
                        codes4[tileCodeBase4 + (g * 2 + halfIdx) * 32 + lane] = packed
                    }
                    scales4[tileScaleBase4 + g * 8 + fm4] = bestS4

                    var s0 = Float16(Float(amax / 15.5))
                    if !(s0 > 0) || !s0.isFinite { s0 = 1 }
                    var bestS5 = s0
                    var s1 = Float16(Float(amax * 0.88 / 15.5))
                    if s1 > 0 && s1.isFinite {
                        let inv1 = 1.0 / Double(s1)
                        var num = 0.0, den = 0.0
                        for i in gStart ..< gEnd {
                            let q = max(-15.5, min(15.5, floor(w[i] * inv1) + 0.5))
                            num += w[i] * q; den += q * q
                        }
                        if den > 0 { let c = Float16(Float(num / den)); if c > 0 && c.isFinite { s1 = c } }
                        let sd0 = Double(s0), inv0 = 1.0 / sd0, sd1 = Double(s1), inv1b = 1.0 / sd1
                        var e0 = 0.0, e1 = 0.0
                        for i in gStart ..< gEnd {
                            let da = w[i] - max(-15.5, min(15.5, floor(w[i] * inv0) + 0.5)) * sd0
                            let db = w[i] - max(-15.5, min(15.5, floor(w[i] * inv1b) + 0.5)) * sd1
                            e0 += da * da; e1 += db * db
                        }
                        if e1 < e0 { bestS5 = s1 }
                    }
                    let sd5 = Double(bestS5), inv5 = 1.0 / sd5
                    for i in gStart ..< gEnd {
                        let q = max(-15.5, min(15.5, floor(w[i] * inv5) + 0.5))
                        let code = q.isFinite ? max(0, min(31, Int(q + 15.5))) : 16
                        let d = (Double(code) - 15.5) * sd5
                        q5[i] = UInt64(code); err5 += (w[i] - d) * (w[i] - d); qn5 += d * d
                    }
                    scales5[row * groups + g] = bestS5
                    var s8 = Float16(Float(amax / 127.0))
                    if !(s8 > 0) || !s8.isFinite { s8 = 1 }
                    let sd8 = Double(s8), inv8 = 1.0 / sd8
                    for i in gStart ..< gEnd {
                        let q = max(-127.0, min(127.0, (w[i] * inv8).rounded()))
                        let iq = q.isFinite ? Int8(q) : 0
                        let d = Double(iq) * sd8
                        codes8[row * k + i] = iq; err8 += (w[i] - d) * (w[i] - d); qn8 += d * d
                    }
                    scales8[row * groups + g] = s8
                }
                let rowBase5 = row * wordsPerRow5
                for h in 0 ..< k / 32 {
                    let b = h * 32
                    var v0: UInt64 = 0, v1: UInt64 = 0, v2: UInt64 = 0, v3: UInt64 = 0
                    for t in 0 ..< 8 {
                        let sh = 5 * t
                        v0 |= q5[b + t] << sh; v1 |= q5[b + 8 + t] << sh
                        v2 |= q5[b + 16 + t] << sh; v3 |= q5[b + 24 + t] << sh
                    }
                    let o = rowBase5 + h * 5
                    codes5[o] = UInt32(truncatingIfNeeded: v0)
                    codes5[o + 1] = UInt32(truncatingIfNeeded: (v0 >> 32) | (v1 << 8))
                    codes5[o + 2] = UInt32(truncatingIfNeeded: (v1 >> 24) | (v2 << 16))
                    codes5[o + 3] = UInt32(truncatingIfNeeded: (v2 >> 16) | (v3 << 24))
                    codes5[o + 4] = UInt32(truncatingIfNeeded: v3 >> 8)
                }
                func constant(_ err: Double, _ qn: Double) -> Float {
                    let c =
                        (err.squareRoot() + gammaProxy * qn.squareRoot()
                            + gammaExact * wn.squareRoot()) * (1 + 1e-6)
                    return Float(c).nextUp
                }
                bound4[row] = constant(err4, qn4)
                bound5[row] = constant(err5, qn5)
                bound8[row] = constant(err8, qn8)
            }
        }
    }

    // MARK: Kernels

    /// Shared helpers for certified proxy bounds, ordered-uint atomic tau max, and vectorized
    /// 6-bit/8-bit proxy weight loads (128-bit uint4 on MMA tiles, 64-bit uint2 on GEMV).
    private static let certifiedHeader = """
        #include <metal_simdgroup_matrix>
        static inline uint ink2_float_to_ord(float f) {
            if (isnan(f)) return 0u;
            const uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }
        static inline float ink2_read_tau(float v) { return v; }
        static inline float ink2_read_tau(uint o) {
            if (o == 0u) return -INFINITY;
            return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
        }
        static inline uint ink2_bf16_to_ord(ushort b) {
            return (b & 0x8000u) ? (0xFFFFu ^ uint(b)) : (uint(b) | 0x8000u);
        }
        static inline ushort ink2_ord_to_bf16(uint o) {
            return ushort((o & 0x8000u) ? (o & 0x7FFFu) : (0xFFFFu ^ o));
        }
        static inline ushort ink2_upper_bf16(float a, float bnd, float hn) {
            if (!isfinite(hn)) return 0x7F80u;
            const float b = bnd * hn, m = (fabs(a) + b) * 1e-6f + 1e-30f;
            float h = (a + b) + m;
            if (isnan(h)) return 0x7F80u;
            uint hb = as_type<uint>(h);
            return ushort((hb + 0x7FFFu + ((hb >> 16) & 1u)) >> 16);
        }
        static inline void ink2_bound_bits(
            float a, float bnd, float hn, thread uint& lb, thread uint& hb) {
            float l = -INFINITY, h = INFINITY;
            if (isfinite(hn)) {
                const float b = bnd * hn, m = (fabs(a) + b) * 1e-6f + 1e-30f;
                l = (a - b) - m; h = (a + b) + m;
                if (isnan(l)) l = -INFINITY;
                if (isnan(h)) h = INFINITY;
            }
            lb = as_type<uint>(l); hb = as_type<uint>(h);
            lb = (lb + 0x7FFFu + ((lb >> 16) & 1u)) >> 16;
            hb = (hb + 0x7FFFu + ((hb >> 16) & 1u)) >> 16;
        }
        static inline __attribute__((always_inline)) void ink2_u4_bf16(
            uint4 u, thread float4& lo, thread float4& hi) {
            lo = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
            hi = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                        as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u));
        }
        static inline __attribute__((always_inline)) float4 ink2_u2_bf16(uint2 u) {
            return float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                          as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
        }
        template <typename T>
        static inline __attribute__((always_inline)) T ink2_f2bf_exact(float f) {
            return as_type<T>(ushort(as_type<uint>(f) >> 16));
        }
        template <typename T>
        static inline __attribute__((always_inline)) void ink2_unpack_a4(
            uint u,
            thread simdgroup_matrix<T, 8, 8>& A0, thread simdgroup_matrix<T, 8, 8>& A1,
            thread simdgroup_matrix<T, 8, 8>& A2, thread simdgroup_matrix<T, 8, 8>& A3) {
            A0.thread_elements()[0] = ink2_f2bf_exact<T>(float(u & 15u) - 7.5f); A0.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 4) & 15u) - 7.5f);
            A1.thread_elements()[0] = ink2_f2bf_exact<T>(float((u >> 8) & 15u) - 7.5f); A1.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 12) & 15u) - 7.5f);
            A2.thread_elements()[0] = ink2_f2bf_exact<T>(float((u >> 16) & 15u) - 7.5f); A2.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 20) & 15u) - 7.5f);
            A3.thread_elements()[0] = ink2_f2bf_exact<T>(float((u >> 24) & 15u) - 7.5f); A3.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 28) & 15u) - 7.5f);
        }
        template <int QB, int K, typename T, typename C>
        static inline __attribute__((always_inline)) void ink2_load_unpack_half(
            const device C* codes, uint row, int grp, int half_, uint q,
            thread simdgroup_matrix<T, 8, 8>& A0, thread simdgroup_matrix<T, 8, 8>& A1,
            thread simdgroup_matrix<T, 8, 8>& A2, thread simdgroup_matrix<T, 8, 8>& A3) {
            if constexpr (QB == 4) {
                const uint u = ((const device uint*)codes)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                A0.thread_elements()[0] = ink2_f2bf_exact<T>(float(u & 15u) - 7.5f); A0.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 4) & 15u) - 7.5f);
                A1.thread_elements()[0] = ink2_f2bf_exact<T>(float((u >> 8) & 15u) - 7.5f); A1.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 12) & 15u) - 7.5f);
                A2.thread_elements()[0] = ink2_f2bf_exact<T>(float((u >> 16) & 15u) - 7.5f); A2.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 20) & 15u) - 7.5f);
                A3.thread_elements()[0] = ink2_f2bf_exact<T>(float((u >> 24) & 15u) - 7.5f); A3.thread_elements()[1] = ink2_f2bf_exact<T>(float((u >> 28) & 15u) - 7.5f);
            } else if constexpr (QB == 5) {
                const device uint* wp = (const device uint*)codes + size_t(row) * (K / 32 * 5) + (grp * 2 + half_) * 5 + q;
                const ulong v40 = (ulong(wp[0]) | (ulong(wp[1]) << 32)) >> (q * 8u);
                const uint lo = uint(v40), hi = uint(v40 >> 20);
                A0.thread_elements()[0] = ink2_f2bf_exact<T>(float(lo & 31u) - 15.5f); A0.thread_elements()[1] = ink2_f2bf_exact<T>(float((lo >> 5) & 31u) - 15.5f);
                A1.thread_elements()[0] = ink2_f2bf_exact<T>(float((lo >> 10) & 31u) - 15.5f); A1.thread_elements()[1] = ink2_f2bf_exact<T>(float((lo >> 15) & 31u) - 15.5f);
                A2.thread_elements()[0] = ink2_f2bf_exact<T>(float(hi & 31u) - 15.5f); A2.thread_elements()[1] = ink2_f2bf_exact<T>(float((hi >> 5) & 31u) - 15.5f);
                A3.thread_elements()[0] = ink2_f2bf_exact<T>(float((hi >> 10) & 31u) - 15.5f); A3.thread_elements()[1] = ink2_f2bf_exact<T>(float((hi >> 15) & 31u) - 15.5f);
            } else {
                const uint2 u = ((const device uint2*)codes)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                const char4 c0 = as_type<char4>(u.x), c1 = as_type<char4>(u.y);
                A0.thread_elements()[0] = static_cast<T>(c0.x); A0.thread_elements()[1] = static_cast<T>(c0.y);
                A1.thread_elements()[0] = static_cast<T>(c0.z); A1.thread_elements()[1] = static_cast<T>(c0.w);
                A2.thread_elements()[0] = static_cast<T>(c1.x); A2.thread_elements()[1] = static_cast<T>(c1.y);
                A3.thread_elements()[0] = static_cast<T>(c1.z); A3.thread_elements()[1] = static_cast<T>(c1.w);
            }
        }
        template <typename T>
        static inline __attribute__((always_inline)) void ink2_mma_b4(
            thread simdgroup_float8x8& part,
            simdgroup_matrix<T, 8, 8> A0, simdgroup_matrix<T, 8, 8> A1,
            simdgroup_matrix<T, 8, 8> A2, simdgroup_matrix<T, 8, 8> A3,
            uint4 u, uint4 v, uint sh) {
            simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
            B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh)); B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
            B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh)); B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
            B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh)); B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
            B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh)); B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
            simdgroup_multiply_accumulate(part, A0, B0, part);
            simdgroup_multiply_accumulate(part, A1, B1, part);
            simdgroup_multiply_accumulate(part, A2, B2, part);
            simdgroup_multiply_accumulate(part, A3, B3, part);
        }
        template <int QB, int K, typename C>
        static inline __attribute__((always_inline)) float ink2_dot_gemv8(
            const device C* codes, uint row, int i, uint lane, float4 xv0, float4 xv1) {
            if constexpr (QB == 4) {
                const uint u = ((const device uint*)codes)[size_t(row) * (K / 8) + i * 32 + lane];
                return dot(float4(u & 15u, (u >> 4) & 15u, (u >> 8) & 15u, (u >> 12) & 15u) - 7.5f, xv0)
                     + dot(float4((u >> 16) & 15u, (u >> 20) & 15u, (u >> 24) & 15u, (u >> 28) & 15u) - 7.5f, xv1);
            } else if constexpr (QB == 5) {
                const uint q = lane & 3u;
                const device uint* wp = (const device uint*)codes + size_t(row) * (K / 32 * 5) + i * 40 + (lane >> 2) * 5 + q;
                const ulong v40 = (ulong(wp[0]) | (ulong(wp[1]) << 32)) >> (q * 8u);
                const uint lo = uint(v40), hi = uint(v40 >> 20);
                return dot(float4(lo & 31u, (lo >> 5) & 31u, (lo >> 10) & 31u, (lo >> 15) & 31u) - 15.5f, xv0)
                     + dot(float4(hi & 31u, (hi >> 5) & 31u, (hi >> 10) & 31u, (hi >> 15) & 31u) - 15.5f, xv1);
            } else {
                const uint2 b = *((const device uint2*)((const device char*)codes + size_t(row) * K + i * 256 + int(lane) * 8));
                return dot(float4(as_type<char4>(b.x)), xv0) + dot(float4(as_type<char4>(b.y)), xv1);
            }
        }
        """ + "\n"

    /// 16-row-per-simdgroup lane-tiled centered int4 GEMV for greedy Stage 1 (`R = 1 ... 4`).
    /// Reads `[tiles, K/32, 32]` uint32 weights (100% coalesced 128-byte cache lines) with 8-way
    /// L1 broadcast of `x[v]`, split low/high 4-nibble accumulation (`42..62 GPR / 0 B spill` on
    /// `applegpu_g17s`), 2-shuffle lane reduction (`^1, ^8`), zero LUT gathers, compact `uint16`
    /// BF16 upper bounds, and 32-bit `(ord14(a), row)` leader reduction into `leaderPack`.
    private static let proxyTiledGemv4Kernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy_tiled_gemv4",
        inputNames: ["codes", "scales", "bound", "x", "norm", "leaderPack"],
        outputNames: ["hi"],
        source: """
        constexpr int NSG = 4;
        constexpr uint ROW_BITS = (N <= 262144) ? 18u : ((N <= 1048576) ? 20u : 22u);
        constexpr uint ROW_MASK = (1u << ROW_BITS) - 1u;
        constexpr uint SCORE_MASK = ~ROW_MASK;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int q = ((qid & 2) * 2 + (int(lane) % 2) * 2) >> 1;
        const uint tiles = (uint(N) + 7u) / 8u;
        const uint tile0 = (threadgroup_position_in_grid.x * uint(NSG) + sg) * 2u;
        uint best[V];
        #pragma unroll
        for (int v = 0; v < V; v++) best[v] = 0u;
        if (tile0 < tiles) {
            const bool has1 = (tile0 + 1u < tiles);
            const uint tile1 = has1 ? (tile0 + 1u) : tile0;
            const device uint* cp0 = codes + size_t(tile0) * K + lane;
            const device half* sp0 = scales + size_t(tile0) * (K / 8) + fm;
            const device uint* cp1 = codes + size_t(tile1) * K + lane;
            const device half* sp1 = scales + size_t(tile1) * (K / 8) + fm;
            float acc0[V], acc1[V];
            #pragma unroll
            for (int v = 0; v < V; v++) { acc0[v] = 0.0f; acc1[v] = 0.0f; }
            #pragma clang loop unroll(disable)
            for (int hg = 0; hg < K / 32; hg++) {
                const float sc0 = float(sp0[(hg >> 1) * 8]), off0 = -7.5f * sc0;
                const float sc1 = float(sp1[(hg >> 1) * 8]), off1 = -7.5f * sc1;
                const uint u0 = cp0[hg * 32];
                const uint u1 = cp1[hg * 32];
                const int kx = hg * 32 + q * 8;
                {
                    const float4 w0a = fma(float4(u0 & 15u, (u0 >> 4) & 15u, (u0 >> 8) & 15u, (u0 >> 12) & 15u), sc0, off0);
                    const float4 w0b = fma(float4(u1 & 15u, (u1 >> 4) & 15u, (u1 >> 8) & 15u, (u1 >> 12) & 15u), sc1, off1);
                    #pragma unroll
                    for (int v = 0; v < V; v++) {
                        const float4 xv0 = ink2_u2_bf16(*((const device uint2*)(x + size_t(v) * K + kx)));
                        acc0[v] += dot(w0a, xv0);
                        acc1[v] += dot(w0b, xv0);
                    }
                }
                {
                    const float4 w1a = fma(float4((u0 >> 16) & 15u, (u0 >> 20) & 15u, (u0 >> 24) & 15u, (u0 >> 28) & 15u), sc0, off0);
                    const float4 w1b = fma(float4((u1 >> 16) & 15u, (u1 >> 20) & 15u, (u1 >> 24) & 15u, (u1 >> 28) & 15u), sc1, off1);
                    #pragma unroll
                    for (int v = 0; v < V; v++) {
                        const float4 xv1 = ink2_u2_bf16(*((const device uint2*)(x + size_t(v) * K + kx + 4)));
                        acc0[v] += dot(w1a, xv1);
                        acc1[v] += dot(w1b, xv1);
                    }
                }
            }
            const uint r0 = tile0 * 8u + uint(fm), r1 = tile1 * 8u + uint(fm);
            const bool vr0 = r0 < uint(N), vr1 = has1 && (r1 < uint(N));
            const float b0 = vr0 ? bound[r0] : 0.0f, b1 = vr1 ? bound[r1] : 0.0f;
            #pragma unroll
            for (int v = 0; v < V; v++) {
                float s0 = acc0[v], s1 = acc1[v];
                s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
                s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
                if (q == 0) {
                    const float hn = norm[v];
                    if (vr0) {
                        hi[size_t(v) * N + r0] = ink2_upper_bf16(s0, b0, hn);
                        const uint ord = ink2_float_to_ord(s0);
                        if (ord != 0u) best[v] = max(best[v], (ord & SCORE_MASK) | (r0 & ROW_MASK));
                    }
                    if (vr1) {
                        hi[size_t(v) * N + r1] = ink2_upper_bf16(s1, b1, hn);
                        const uint ord = ink2_float_to_ord(s1);
                        if (ord != 0u) best[v] = max(best[v], (ord & SCORE_MASK) | (r1 & ROW_MASK));
                    }
                }
            }
        }
        threadgroup uint tgBest[NSG * V];
        #pragma unroll
        for (int v = 0; v < V; v++) {
            uint b = best[v];
            b = max(b, simd_shuffle_xor(b, 2));
            b = max(b, simd_shuffle_xor(b, 4));
            b = max(b, simd_shuffle_xor(b, 16));
            if (lane == 0u) tgBest[sg * V + v] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < V) {
            const uint mx = max(
                max(tgBest[tid], tgBest[V + tid]),
                max(tgBest[2 * V + tid], tgBest[3 * V + tid]));
            device atomic_uint* lpA = reinterpret_cast<device atomic_uint*>(leaderPack);
            if (mx > atomic_load_explicit(&lpA[tid], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&lpA[tid], mx, memory_order_relaxed);
            }
        }
        """,
        header: certifiedHeader,
        mutableInputs: ["leaderPack"])

    /// Lane-tiled centered int4 MMA for greedy Stage 1 (`R = 5 ... 64`): reads `[tiles, K/32, 32]`
    /// uint32 weights (100% coalesced 128-byte cache lines). At `RB == 1` (`R = 5 ... 8`), `NR == 2`
    /// runs 16 weight rows per simdgroup (`54 GPR / 0 B spill` on `applegpu_g17s`) sharing `x` loads.
    private static let proxyTiledMma4Kernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy_tiled_mma4",
        inputNames: ["codes", "scales", "bound", "x", "norm", "leaderPack"],
        outputNames: ["hi"],
        source: """
        constexpr int NSG = 4;
        constexpr uint ROW_BITS = (N <= 262144) ? 18u : ((N <= 1048576) ? 20u : 22u);
        constexpr uint ROW_MASK = (1u << ROW_BITS) - 1u;
        constexpr uint SCORE_MASK = ~ROW_MASK;
        const int R = int(x_shape[0]);
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint sh = uint(fm & 1) * 16u;
        const uint tiles = (uint(N) + 7u) / 8u;
        const uint tile0 = (threadgroup_position_in_grid.x * uint(NSG) + sg) * uint(NR);
        threadgroup uint tgPack[NSG * RB * 8];
        if (tile0 < tiles) {
            if constexpr (RB == 1 && NR == 2) {
                const uint xo0 = uint(min(fn, R - 1) * K);
                const uint xo1 = uint(min(fn + 1, R - 1) * K);
                const bool has1 = (tile0 + 1u < tiles);
                const uint tile1 = has1 ? (tile0 + 1u) : tile0;
                simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const device uint* cp0 = codes + size_t(tile0) * K + lane;
                const device half* sp0 = scales + size_t(tile0) * (K / 8) + fm;
                const device uint* cp1 = codes + size_t(tile1) * K + lane;
                const device half* sp1 = scales + size_t(tile1) * (K / 8) + fm;
                for (int grp = 0; grp < K / 64; grp++) {
                    const float sc0 = float(sp0[grp * 8]);
                    const float sc1 = float(sp1[grp * 8]);
                    simdgroup_float8x8 p0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 p1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        const uint4 xu = *((const device uint4*)(x + xo0 + kx));
                        const uint4 xv = *((const device uint4*)(x + xo1 + kx));
                        simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
                        B0.thread_elements()[0] = as_type<T>(ushort(xu.x >> sh)); B0.thread_elements()[1] = as_type<T>(ushort(xv.x >> sh));
                        B1.thread_elements()[0] = as_type<T>(ushort(xu.y >> sh)); B1.thread_elements()[1] = as_type<T>(ushort(xv.y >> sh));
                        B2.thread_elements()[0] = as_type<T>(ushort(xu.z >> sh)); B2.thread_elements()[1] = as_type<T>(ushort(xv.z >> sh));
                        B3.thread_elements()[0] = as_type<T>(ushort(xu.w >> sh)); B3.thread_elements()[1] = as_type<T>(ushort(xv.w >> sh));
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_unpack_a4<T>(cp0[(grp * 2 + half_) * 32], A0, A1, A2, A3);
                        simdgroup_multiply_accumulate(p0, A0, B0, p0);
                        simdgroup_multiply_accumulate(p0, A1, B1, p0);
                        simdgroup_multiply_accumulate(p0, A2, B2, p0);
                        simdgroup_multiply_accumulate(p0, A3, B3, p0);
                        ink2_unpack_a4<T>(cp1[(grp * 2 + half_) * 32], A0, A1, A2, A3);
                        simdgroup_multiply_accumulate(p1, A0, B0, p1);
                        simdgroup_multiply_accumulate(p1, A1, B1, p1);
                        simdgroup_multiply_accumulate(p1, A2, B2, p1);
                        simdgroup_multiply_accumulate(p1, A3, B3, p1);
                    }
                    acc0.thread_elements()[0] = fma(sc0, p0.thread_elements()[0], acc0.thread_elements()[0]);
                    acc0.thread_elements()[1] = fma(sc0, p0.thread_elements()[1], acc0.thread_elements()[1]);
                    acc1.thread_elements()[0] = fma(sc1, p1.thread_elements()[0], acc1.thread_elements()[0]);
                    acc1.thread_elements()[1] = fma(sc1, p1.thread_elements()[1], acc1.thread_elements()[1]);
                }
                uint bestP0 = 0u, bestP1 = 0u;
                const float n0 = (fn < R) ? norm[fn] : 1.0f;
                const float n1 = (fn + 1 < R) ? norm[fn + 1] : 1.0f;
                #define EMIT_T4(TIDX, ACC) { \
                    const int valid = int(min(8u, uint(N) - (TIDX) * 8u)); \
                    const uint row = (TIDX) * 8u + uint(min(fm, valid - 1)); \
                    const float bnd = (fm < valid) ? bound[row] : 0.0f; \
                    if (fm < valid && fn < R) { \
                        const float a0 = (ACC).thread_elements()[0]; \
                        hi[size_t(fn) * N + row] = ink2_upper_bf16(a0, bnd, n0); \
                        const uint ord = ink2_float_to_ord(a0); \
                        if (ord != 0u) bestP0 = max(bestP0, (ord & SCORE_MASK) | (row & ROW_MASK)); \
                    } \
                    if (fm < valid && fn + 1 < R) { \
                        const float a1 = (ACC).thread_elements()[1]; \
                        hi[size_t(fn + 1) * N + row] = ink2_upper_bf16(a1, bnd, n1); \
                        const uint ord = ink2_float_to_ord(a1); \
                        if (ord != 0u) bestP1 = max(bestP1, (ord & SCORE_MASK) | (row & ROW_MASK)); \
                    } \
                }
                EMIT_T4(tile0, acc0)
                if (has1) EMIT_T4(tile1, acc1)
                #undef EMIT_T4
                bestP0 = max(bestP0, simd_shuffle_xor(bestP0, 2)); bestP0 = max(bestP0, simd_shuffle_xor(bestP0, 4)); bestP0 = max(bestP0, simd_shuffle_xor(bestP0, 16));
                bestP1 = max(bestP1, simd_shuffle_xor(bestP1, 2)); bestP1 = max(bestP1, simd_shuffle_xor(bestP1, 4)); bestP1 = max(bestP1, simd_shuffle_xor(bestP1, 16));
                if (fm == 0) { tgPack[sg * 8 + fn] = bestP0; tgPack[sg * 8 + fn + 1] = bestP1; }
            } else {
                const int valid = int(min(8u, uint(N) - tile0 * 8u));
                const uint row = tile0 * 8u + uint(min(fm, valid - 1));
                const device uint* cp0 = codes + size_t(tile0) * K + lane;
                const device half* sp0 = scales + size_t(tile0) * (K / 8) + fm;
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int grp = 0; grp < K / 64; grp++) {
                    const float sc = float(sp0[grp * 8]);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_unpack_a4<T>(cp0[(grp * 2 + half_) * 32], A0, A1, A2, A3);
                        #pragma unroll
                        for (int t = 0; t < RB; t++) {
                            const uint xo0 = uint(min(t * 8 + fn, R - 1) * K);
                            const uint xo1 = uint(min(t * 8 + fn + 1, R - 1) * K);
                            simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            ink2_mma_b4<T>(pt, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo0 + kx)),
                                *((const device uint4*)(x + xo1 + kx)), sh);
                            acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                            acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                        }
                    }
                }
                const float bnd = (fm < valid) ? bound[row] : 0.0f;
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    const int c0 = t * 8 + fn, c1 = c0 + 1;
                    uint p0 = 0u, p1 = 0u;
                    if (fm < valid && c0 < R) {
                        const float a0 = acc[t].thread_elements()[0];
                        hi[size_t(c0) * N + row] = ink2_upper_bf16(a0, bnd, norm[c0]);
                        const uint ord = ink2_float_to_ord(a0);
                        if (ord != 0u) p0 = (ord & SCORE_MASK) | (row & ROW_MASK);
                    }
                    if (fm < valid && c1 < R) {
                        const float a1 = acc[t].thread_elements()[1];
                        hi[size_t(c1) * N + row] = ink2_upper_bf16(a1, bnd, norm[c1]);
                        const uint ord = ink2_float_to_ord(a1);
                        if (ord != 0u) p1 = (ord & SCORE_MASK) | (row & ROW_MASK);
                    }
                    p0 = max(p0, simd_shuffle_xor(p0, 2)); p0 = max(p0, simd_shuffle_xor(p0, 4)); p0 = max(p0, simd_shuffle_xor(p0, 16));
                    p1 = max(p1, simd_shuffle_xor(p1, 2)); p1 = max(p1, simd_shuffle_xor(p1, 4)); p1 = max(p1, simd_shuffle_xor(p1, 16));
                    if (fm == 0) { tgPack[sg * (RB * 8) + c0] = p0; tgPack[sg * (RB * 8) + c1] = p1; }
                }
            }
        } else if (fm == 0) {
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                tgPack[sg * (RB * 8) + t * 8 + fn] = 0u;
                tgPack[sg * (RB * 8) + t * 8 + fn + 1] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device atomic_uint* lpA = reinterpret_cast<device atomic_uint*>(leaderPack);
        for (int c = int(tid); c < R; c += int(threads_per_threadgroup.x)) {
            const uint mx = max(
                max(tgPack[c], tgPack[RB * 8 + c]),
                max(tgPack[2 * RB * 8 + c], tgPack[3 * RB * 8 + c]));
            if (mx > atomic_load_explicit(&lpA[c], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&lpA[c], mx, memory_order_relaxed);
            }
        }
        """,
        header: certifiedHeader,
        mutableInputs: ["leaderPack"])

    /// Fused `upperNorm`: 1 TG of 256 threads per row, scaled against overflow with 1.001x margin.
    private static let upperNormKernel = MLXFast.metalKernel(
        name: "inkling2_certified_upper_norm",
        inputNames: ["x"],
        outputNames: ["out"],
        source: """
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const device uint4* row4 = (const device uint4*)(x + size_t(r) * K);
        float peak = 0.0f;
        uint bad = 0u;
        for (uint i = tid; i < uint(K / 8); i += 256u) {
            float4 v0, v1;
            ink2_u4_bf16(row4[i], v0, v1);
            const float4 a0 = fabs(v0), a1 = fabs(v1);
            if (any(isnan(v0)) || any(isinf(v0)) || any(a0 > 1e30f) ||
                any(isnan(v1)) || any(isinf(v1)) || any(a1 > 1e30f)) { bad = 1u; }
            const float4 m = max(a0, a1);
            peak = max(peak, max(max(m.x, m.y), max(m.z, m.w)));
        }
        peak = simd_max(peak); bad = simd_or(bad);
        threadgroup float smPeak[8]; threadgroup uint smBad[8];
        if (lane == 0u) { smPeak[sg] = peak; smBad[sg] = bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float p = simd_max((lane < 8u) ? smPeak[lane] : 0.0f);
            uint b = simd_or((lane < 8u) ? smBad[lane] : 0u);
            if (lane == 0u) { smPeak[0] = p; smBad[0] = b; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (smBad[0] != 0u) { if (tid == 0u) out[r] = INFINITY; return; }
        const float scale = (smPeak[0] > 0.0f) ? smPeak[0] : 1.0f;
        float ss = 0.0f;
        for (uint i = tid; i < uint(K / 8); i += 256u) {
            float4 v0, v1;
            ink2_u4_bf16(row4[i], v0, v1);
            v0 /= scale; v1 /= scale;
            ss += dot(v0, v0) + dot(v1, v1);
        }
        ss = simd_sum(ss);
        if (lane == 0u) smPeak[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? smPeak[lane] : 0.0f);
            if (lane == 0u) {
                const float n = scale * sqrt(tot) * 1.001f;
                out[r] = (isnan(n) || isinf(n)) ? INFINITY : n;
            }
        }
        """,
        header: certifiedHeader)

    /// Bounds from a proxy (`V == 1`): all rows (LIST 0) or device list (LIST 1).
    private static let proxyKernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy",
        inputNames: [
            "codes", "scales", "bound", "x", "norm", "lower", "upper", "list", "count", "tauBits",
        ],
        outputNames: ["lo", "hi"],
        source: """
        constexpr int TM = 4, NI = K / 256;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const bool tauMode = tauBits_shape[0] >= 64;
        const uint total = LIST ? count[0] : uint(N);
        if constexpr (LIST && SKIP_BELOW > 0) { if (tauMode && total <= uint(SKIP_BELOW)) return; }
        const uint stride = LIST ? uint(SIMDGROUPS * TM) : uint(N);
        uint bestOrd = 0u;
        for (uint base = (threadgroup_position_in_grid.x * BM + sg) * TM; base < total; base += stride) {
            const uint a0 = min(base, total - 1u), a1 = min(base + 1u, total - 1u);
            const uint a2 = min(base + 2u, total - 1u), a3 = min(base + 3u, total - 1u);
            const uint r0 = LIST ? list[a0] : a0, r1 = LIST ? list[a1] : a1;
            const uint r2 = LIST ? list[a2] : a2, r3 = LIST ? list[a3] : a3;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int i = 0; i < NI; i++) {
                const int k0 = i * 256 + int(lane) * 8, gIdx = k0 / 64;
                float4 xv0, xv1;
                ink2_u4_bf16(*((const device uint4*)(x + k0)), xv0, xv1);
                acc0 = fma(float(scales[size_t(r0) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r0, i, lane, xv0, xv1), acc0);
                acc1 = fma(float(scales[size_t(r1) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r1, i, lane, xv0, xv1), acc1);
                acc2 = fma(float(scales[size_t(r2) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r2, i, lane, xv0, xv1), acc2);
                acc3 = fma(float(scales[size_t(r3) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r3, i, lane, xv0, xv1), acc3);
            }
            acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
            if (lane == 0u) {
                const float hn = norm[0];
                #define EMIT(ti, ri, ai) if (base + uint(ti) < total) { \
                    uint lb, hb; ink2_bound_bits(ai, bound[ri], hn, lb, hb); \
                    const float lv = lower[lb]; \
                    if (tauMode) { bestOrd = max(bestOrd, ink2_float_to_ord(lv)); hi[LIST ? (base + uint(ti)) : (ri)] = upper[hb]; } \
                    else { lo[ri] = lv; hi[ri] = upper[hb]; } }
                EMIT(0, r0, acc0) EMIT(1, r1, acc1) EMIT(2, r2, acc2) EMIT(3, r3, acc3)
                #undef EMIT
            }
        }
        if (tauMode) {
            threadgroup uint tgOrd[BM];
            if (lane == 0u) tgOrd[sg] = bestOrd;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane == 0u) {
                uint mx = tgOrd[0];
                for (int s = 1; s < BM; s++) mx = max(mx, tgOrd[s]);
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                if (mx > atomic_load_explicit(&tauA[0], memory_order_relaxed)) {
                    atomic_fetch_max_explicit(&tauA[0], mx, memory_order_relaxed);
                }
            }
        }
        """,
        header: certifiedHeader,
        mutableInputs: ["tauBits"])

    /// Appends every row with `hi[r, idx] >= tau[r]` for some r to `list` (any order).
    /// Supports compact `uint16` BF16 upper bounds (`HB16`), float32 `tau` or ordered-uint32
    /// `tauBits`, and adaptive pass-through when `FROM_LIST && totalIn <= PASS_BELOW`.
    private static let compactKernel = MLXFast.metalKernel(
        name: "inkling2_certified_compact",
        inputNames: ["hi", "tau", "inList", "inCount"],
        outputNames: ["list", "count"],
        source: """
        const uint totalIn = FROM_LIST ? inCount[0] : uint(N);
        if (threadgroup_position_in_grid.x * 256u >= totalIn) return;
        const uint idx = thread_position_in_grid.x;
        if constexpr (FROM_LIST && PASS_BELOW > 0) {
            if (totalIn <= uint(PASS_BELOW)) {
                if (idx < totalIn) atomic_store_explicit(&list[idx], inList[idx], memory_order_relaxed);
                if (idx == 0u) atomic_store_explicit(&count[0], totalIn, memory_order_relaxed);
                return;
            }
        }
        const int R = int(hi_shape[0]);
        bool keep = false;
        if (idx < totalIn) {
            for (int r = 0; r < R; r++) {
                if constexpr (HB16) {
                    if (ink2_bf16_to_ord(hi[size_t(r) * N + idx]) >= tau[r]) { keep = true; break; }
                } else {
                    if (hi[size_t(r) * N + idx] >= ink2_read_tau(tau[r])) { keep = true; break; }
                }
            }
        }
        const uint vote = keep ? 1u : 0u, total = simd_sum(vote);
        if (total > 0u) {
            const uint off = simd_prefix_exclusive_sum(vote);
            uint base = 0u;
            if (thread_index_in_simdgroup == 0u) {
                base = atomic_fetch_add_explicit(&count[0], total, memory_order_relaxed);
            }
            base = simd_broadcast_first(base);
            if (keep) {
                atomic_store_explicit(&list[base + off], FROM_LIST ? inList[idx] : idx, memory_order_relaxed);
            }
        }
        """,
        header: certifiedHeader,
        atomicOutputs: true)

    /// Proxy bounds through 8x8 bfloat MMA tiles (int5 temperature race & int8 Stage 2).
    /// Stage 2 (`LIST == true`, `SK == 4`, `NSG == 1`) exits in 1 cycle when `tauMode && total <= SKIP_BELOW`.
    private static let proxyTileKernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy_tile",
        inputNames: [
            "codes", "scales", "bound", "x", "norm", "lower", "upper", "list", "count", "tauBits",
        ],
        outputNames: ["lo", "hi"],
        source: """
        constexpr int NSG = LIST ? 1 : 4;
        const int R = int(x_shape[0]);
        const bool tauMode = tauBits_shape[0] >= 64;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
        if constexpr (!LIST) {
            const uint tiles = (uint(N) + 7u) / 8u;
            const uint tile = threadgroup_position_in_grid.x * uint(NSG) + uint(ns);
            const int valid = tile < tiles ? int(min(8u, uint(N) - tile * 8u)) : 0;
            threadgroup float tgMax[NSG * RB * 8];
            if (valid > 0) {
                uint xo[2 * RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
                    xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
                }
                const uint row = tile * 8u + uint(min(fm, valid - 1));
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int grp = 0; grp < K / 64; grp++) {
                    const float sc = float(scales[size_t(row) * (K / 64) + grp]);
                    simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                        if constexpr (RB == 1) {
                            ink2_mma_b4(part0, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[0] + kx)),
                                *((const device uint4*)(x + xo[1] + kx)), sh);
                        } else {
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                ink2_mma_b4(pt, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[2 * t] + kx)),
                                    *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                            }
                        }
                    }
                    if constexpr (RB == 1) {
                        acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                        acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                    }
                }
                const float bnd = (fm < valid) ? bound[row] : 0.0f;
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    const int c0 = t * 8 + fn, c1 = c0 + 1;
                    float l0 = -INFINITY, l1 = -INFINITY;
                    if (fm < valid && c0 < R) {
                        uint lb, hb; ink2_bound_bits(acc[t].thread_elements()[0], bnd, norm[c0], lb, hb);
                        l0 = lower[lb];
                        if (!tauMode) lo[size_t(c0) * N + row] = l0;
                        hi[size_t(c0) * N + row] = upper[hb];
                    }
                    if (fm < valid && c1 < R) {
                        uint lb, hb; ink2_bound_bits(acc[t].thread_elements()[1], bnd, norm[c1], lb, hb);
                        l1 = lower[lb];
                        if (!tauMode) lo[size_t(c1) * N + row] = l1;
                        hi[size_t(c1) * N + row] = upper[hb];
                    }
                    if (tauMode) {
                        l0 = max(l0, simd_shuffle_xor(l0, 2)); l0 = max(l0, simd_shuffle_xor(l0, 4)); l0 = max(l0, simd_shuffle_xor(l0, 16));
                        l1 = max(l1, simd_shuffle_xor(l1, 2)); l1 = max(l1, simd_shuffle_xor(l1, 4)); l1 = max(l1, simd_shuffle_xor(l1, 16));
                        if (fm == 0) {
                            tgMax[ns * (RB * 8) + c0] = l0;
                            tgMax[ns * (RB * 8) + c1] = l1;
                        }
                    }
                }
            } else if (tauMode) {
                if (fm == 0) {
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        tgMax[ns * (RB * 8) + t * 8 + fn] = -INFINITY;
                        tgMax[ns * (RB * 8) + t * 8 + fn + 1] = -INFINITY;
                    }
                }
            }
            if (tauMode) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                for (int c = int(tid); c < R; c += int(threads_per_threadgroup.x)) {
                    const float mx = max(
                        max(tgMax[c], tgMax[RB * 8 + c]),
                        max(tgMax[2 * RB * 8 + c], tgMax[3 * RB * 8 + c]));
                    const uint ord = ink2_float_to_ord(mx);
                    if (ord > atomic_load_explicit(&tauA[c], memory_order_relaxed)) {
                        atomic_fetch_max_explicit(&tauA[c], ord, memory_order_relaxed);
                    }
                }
            }
            return;
        }
        const uint total = count[0];
        if constexpr (SKIP_BELOW > 0) { if (tauMode && total <= uint(SKIP_BELOW)) return; }
        const uint tiles = (total + 7u) / 8u;
        if (threadgroup_position_in_grid.x >= tiles) return;
        threadgroup float buf[SK * RB * 64];
        threadgroup float* mine = buf + ks * RB * 64;
        threadgroup atomic_uint tgTau[RB * 8];
        if (tauMode) {
            for (int c = int(tid); c < R; c += int(threads_per_threadgroup.x)) {
                atomic_store_explicit(&tgTau[c], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint xo[2 * RB];
        #pragma unroll
        for (int t = 0; t < RB; t++) {
            xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
            xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
        }
        for (uint tile = threadgroup_position_in_grid.x; tile < tiles; tile += uint(TILEGROUPS)) {
            const int valid = int(min(8u, total - tile * 8u));
            const uint at_row = tile * 8u + uint(min(fm, valid - 1));
            const uint row = list[at_row];
            simdgroup_float8x8 acc[RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int grp = ks; grp < K / 64; grp += SK) {
                const float sc = float(scales[size_t(row) * (K / 64) + grp]);
                simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (int half_ = 0; half_ < 2; half_++) {
                    const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                    if constexpr (RB == 1) {
                        ink2_mma_b4(part0, A0, A1, A2, A3,
                            *((const device uint4*)(x + xo[0] + kx)),
                            *((const device uint4*)(x + xo[1] + kx)), sh);
                    } else {
                        #pragma unroll
                        for (int t = 0; t < RB; t++) {
                            simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            ink2_mma_b4(pt, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[2 * t] + kx)),
                                *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                            acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                            acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                        }
                    }
                }
                if constexpr (RB == 1) {
                    acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                    acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                }
            }
            #pragma unroll
            for (int t = 0; t < RB; t++) simdgroup_store(acc[t], mine + t * 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cols = RB * 8;
            for (int e = int(tid); e < cols * 8; e += int(threads_per_threadgroup.x)) {
                const int nl = e % 8, c = e / 8;
                float lv = -INFINITY;
                if (c < R && nl < valid) {
                    const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                    float a = buf[at];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) a += buf[s * RB * 64 + at];
                    const uint pos = tile * 8u + uint(nl), orow = list[pos];
                    uint lb, hb; ink2_bound_bits(a, bound[orow], norm[c], lb, hb);
                    lv = lower[lb];
                    if (!tauMode) lo[size_t(c) * N + orow] = lv;
                    hi[size_t(c) * N + (tauMode ? pos : orow)] = upper[hb];
                }
                if (tauMode) {
                    lv = max(lv, simd_shuffle_xor(lv, 1)); lv = max(lv, simd_shuffle_xor(lv, 2)); lv = max(lv, simd_shuffle_xor(lv, 4));
                    if (nl == 0 && c < R) {
                        atomic_fetch_max_explicit(&tgTau[c], ink2_float_to_ord(lv), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tauMode) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
            for (int c = int(tid); c < R; c += int(threads_per_threadgroup.x)) {
                const uint ord = atomic_load_explicit(&tgTau[c], memory_order_relaxed);
                if (ord > atomic_load_explicit(&tauA[c], memory_order_relaxed)) {
                    atomic_fetch_max_explicit(&tauA[c], ord, memory_order_relaxed);
                }
            }
        }
        """,
        header: certifiedHeader,
        mutableInputs: ["tauBits"])

    /// Exact `τ` + ordered-BF16 cutoff (1 TG/row, 23 GPR / 0 B spill on applegpu_g17s): evaluates
    /// `softcap(rowProduct(h[r], w[j*]))` bit-identically on each row's Stage-1 int4 leader, then
    /// binary-searches monotone `upper` for the exact ordered-BF16 cutoff `cutOrd[r]`. `dep` (`hb4`)
    /// enforces strict MLX DAG ordering after Stage-1 in-place `leaderPack` atomics.
    private static let exactTauKernel = MLXFast.metalKernel(
        name: "inkling2_certified_exact_tau",
        inputNames: ["x", "w", "norm", "table", "upper", "leaderPack", "dep"],
        outputNames: ["tauOut", "cutOrd"],
        source: """
        constexpr uint ROW_BITS = (N <= 262144) ? 18u : ((N <= 1048576) ? 20u : 22u);
        constexpr uint ROW_MASK = (1u << ROW_BITS) - 1u;
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const int ks = int(simdgroup_index_in_threadgroup);
        const uint pack = leaderPack[r] | (uint(dep[0]) & 0u);
        const uint jstar = pack & ROW_MASK;
        if (!isfinite(norm[r]) || pack == 0u || jstar >= uint(N)) {
            if (tid == 0u) { tauOut[r] = 0u; cutOrd[r] = 0u; }
            return;
        }
        threadgroup float buf[SK * 64]; threadgroup float* mine = buf + ks * 64;
        const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint sh = uint(fm & 1) * 16u;
        const device T* wrow = w + size_t(jstar) * K; const device T* xrow = x + size_t(r) * K;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int s = ks; s < K / 32; s += SK) {
            const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
            A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
            A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
            A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
            A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
            const uint4 u = *((const device uint4*)(xrow + s * 32 + (fm / 2) * 8));
            ink2_mma_b4(acc, A0, A1, A2, A3, u, u, sh);
        }
        simdgroup_store(acc, mine, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float v = buf[0];
            #pragma unroll
            for (int s = 1; s < SK; s++) v += buf[s * 64];
            const float f = table[as_type<ushort>(static_cast<T>(v))];
            if (isnan(f)) {
                tauOut[r] = 0u; cutOrd[r] = 0u;
            } else {
                tauOut[r] = ink2_float_to_ord(f);
                uint lo = 0x0080u, hi = 0xFF7Fu;
                while (lo < hi) {
                    const uint mid = (lo + hi) >> 1;
                    if (upper[ink2_ord_to_bf16(mid)] >= f) hi = mid;
                    else lo = mid + 1u;
                }
                cutOrd[r] = lo;
            }
        }
        """,
        header: certifiedHeader)

    /// GPU-packs listed BF16 rows into contiguous centered 4-bit (`-7.5...7.5`) for DSpark base.
    private static let packQ4ListedKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_q4_listed",
        inputNames: ["weight", "list"],
        outputNames: ["codes4", "scales4"],
        source: """
        const uint pos = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        if (g >= uint(K / 64)) return;
        const uint lane = thread_index_in_simdgroup;
        const device bfloat16_t* wg = weight + size_t(list[pos]) * K + g * 64u;
        const float w0 = float(wg[lane * 2u]), w1 = float(wg[lane * 2u + 1u]), amax = simd_max(max(fabs(w0), fabs(w1)));
        float s0 = float(half(amax / 7.5f)); if (!(s0 > 0.0f) || !isfinite(s0)) s0 = 1.0f;
        float s1 = float(half(amax * 0.88f / 7.5f)); if (!(s1 > 0.0f) || !isfinite(s1)) s1 = s0;
        const float q0_1 = clamp(floor(w0 / s1) + 0.5f, -7.5f, 7.5f), q1_1 = clamp(floor(w1 / s1) + 0.5f, -7.5f, 7.5f);
        const float num = simd_sum(w0 * q0_1 + w1 * q1_1), den = simd_sum(q0_1 * q0_1 + q1_1 * q1_1);
        if (den > 0.0f) { const float c = float(half(num / den)); if (c > 0.0f && isfinite(c)) s1 = c; }
        const float qa0 = clamp(floor(w0 / s0) + 0.5f, -7.5f, 7.5f), qa1 = clamp(floor(w1 / s0) + 0.5f, -7.5f, 7.5f);
        const float qb0 = clamp(floor(w0 / s1) + 0.5f, -7.5f, 7.5f), qb1 = clamp(floor(w1 / s1) + 0.5f, -7.5f, 7.5f);
        const float d0a = w0 - qa0 * s0, d1a = w1 - qa1 * s0, d0b = w0 - qb0 * s1, d1b = w1 - qb1 * s1;
        const bool u1 = simd_sum(d0b * d0b + d1b * d1b) < simd_sum(d0a * d0a + d1a * d1a);
        const uint b8 = uint(clamp(int((u1 ? qb0 : qa0) + 7.5f), 0, 15)) | (uint(clamp(int((u1 ? qb1 : qa1) + 7.5f), 0, 15)) << 4);
        const uint p1 = simd_shuffle_down(b8, 1), p2 = simd_shuffle_down(b8, 2), p3 = simd_shuffle_down(b8, 3);
        if ((lane & 3u) == 0u) codes4[size_t(pos) * (K / 8) + g * 8u + (lane >> 2)] = b8 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        if (lane == 0u) scales4[size_t(pos) * (K / 64) + g] = half(u1 ? s1 : s0);
        """)

    /// Exact logits of the listed rows: `rowProduct`'s bfloat MMA tile with rows read through the
    /// list (`ink2_mma_tile` with `OPT = bfloat`), split-K partials added in index order, rounded
    /// to T. Writes `[c, row]`.
    private static let exactKernel = MLXFast.metalKernel(
        name: "inkling2_certified_exact",
        inputNames: ["x", "w", "list", "count"],
        outputNames: ["out"],
        source: """
            const int R = int(x_shape[0]);
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int ks = sg % SK;
            threadgroup float buf[SK * RB * 64];
            threadgroup float* mine = buf + ks * RB * 64;
            const uint total = count[0];
            const uint tiles = (total + 7u) / 8u;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
            }
            for (uint tile = threadgroup_position_in_grid.x; tile < tiles; tile += TILEGROUPS) {
                const int valid = int(min(8u, total - tile * 8u));
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                const int wr = min(fm, valid - 1);
                const device T* wrow = w + size_t(list[tile * 8u + uint(wr)]) * K;
                for (int s = ks; s < K / 32; s += SK) {
                    const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = as_type<T>(ushort(aw.x));
                    A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                    A1.thread_elements()[0] = as_type<T>(ushort(aw.y));
                    A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                    A2.thread_elements()[0] = as_type<T>(ushort(aw.z));
                    A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                    A3.thread_elements()[0] = as_type<T>(ushort(aw.w));
                    A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                    const int kx = s * 32 + (fm / 2) * 8;
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        const uint4 u = *((const device uint4*)(x + xo[2 * t] + kx));
                        const uint4 v = *((const device uint4*)(x + xo[2 * t + 1] + kx));
                        simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
                        B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh));
                        B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
                        B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh));
                        B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
                        B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh));
                        B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
                        B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh));
                        B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
                        simdgroup_multiply_accumulate(acc[t], A0, B0, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A1, B1, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A2, B2, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A3, B3, acc[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    simdgroup_store(acc[t], mine + t * 64, 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cols = RB * 8;
                for (int e = int(thread_index_in_threadgroup); e < cols * 8;
                     e += int(threads_per_threadgroup.x)) {
                    const int nl = e % 8;
                    const int c = (e / 8) % cols;
                    if (c >= R || nl >= valid) {
                        continue;
                    }
                    const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                    float value = buf[at];
                    for (int s = 1; s < SK; s++) {
                        value += buf[s * RB * 64 + at];
                    }
                    out[size_t(c) * N + list[tile * 8u + uint(nl)]] = static_cast<T>(value);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        header: "#include <metal_simdgroup_matrix>\n")

    /// Single-pass int6/int8 approximate unembedding for DSpark drafter (`V == 1`, GEMV path).
    /// When `LISTED == true`, scores only the `N` vocabulary rows named by `list` (`[N]` uint32).
    private static let dsparkBaseGemvKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_base_gemv",
        inputNames: ["codes", "scales", "x", "list"],
        outputNames: ["out"],
        source: """
        constexpr int TM = 4, NI = K / 256;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint base = (threadgroup_position_in_grid.x * BM + sg) * TM;
        if (base >= uint(N)) return;
        const uint a0 = min(base, uint(N - 1)), a1 = min(base + 1u, uint(N - 1));
        const uint a2 = min(base + 2u, uint(N - 1)), a3 = min(base + 3u, uint(N - 1));
        const uint r0 = LISTED ? list[a0] : a0, r1 = LISTED ? list[a1] : a1;
        const uint r2 = LISTED ? list[a2] : a2, r3 = LISTED ? list[a3] : a3;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int i = 0; i < NI; i++) {
            const int k0 = i * 256 + int(lane) * 8, gIdx = k0 / 64;
            float4 xv0, xv1;
            ink2_u4_bf16(*((const device uint4*)(x + k0)), xv0, xv1);
            acc0 = fma(float(scales[size_t(r0) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r0, i, lane, xv0, xv1), acc0);
            acc1 = fma(float(scales[size_t(r1) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r1, i, lane, xv0, xv1), acc1);
            acc2 = fma(float(scales[size_t(r2) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r2, i, lane, xv0, xv1), acc2);
            acc3 = fma(float(scales[size_t(r3) * (K / 64) + gIdx]), ink2_dot_gemv8<QB, K>(codes, r3, i, lane, xv0, xv1), acc3);
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
        if (lane == 0u) {
            if (base + 0u < uint(N)) out[base + 0u] = static_cast<bfloat16_t>(acc0);
            if (base + 1u < uint(N)) out[base + 1u] = static_cast<bfloat16_t>(acc1);
            if (base + 2u < uint(N)) out[base + 2u] = static_cast<bfloat16_t>(acc2);
            if (base + 3u < uint(N)) out[base + 3u] = static_cast<bfloat16_t>(acc3);
        }
        """,
        header: certifiedHeader)

    /// Single-pass int6/int8 approximate unembedding for DSpark drafter (`V = 2...64`, bfloat MMA).
    /// `SK = 1, NSG = 4`, zero-shuffle 64-bit group loads (47 GPR on M5M & M3U, 0 B spill), zero
    /// TG memory, zero barriers. When `LISTED == true`, scores only the `N` rows named by `list`.
    private static let dsparkBaseTileKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_base",
        inputNames: ["codes", "scales", "x", "list"],
        outputNames: ["out"],
        source: """
        constexpr int NSG = 4;
        const int R = int(x_shape[0]);
        const uint lane = thread_index_in_simdgroup, ns = simdgroup_index_in_threadgroup;
        const uint tiles = (uint(N) + 7u) / 8u, tile = threadgroup_position_in_grid.x * uint(NSG) + ns;
        if (tile >= tiles) return;
        const int valid = int(min(8u, uint(N) - tile * 8u));
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
        uint xo[2 * RB];
        #pragma unroll
        for (int t = 0; t < RB; t++) {
            xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
            xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
        }
        const uint pos = tile * 8u + uint(min(fm, valid - 1));
        const uint row = LISTED ? list[pos] : pos;
        simdgroup_float8x8 acc[RB];
        #pragma unroll
        for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int grp = 0; grp < K / 64; grp++) {
            const float sc = float(scales[size_t(row) * (K / 64) + grp]);
            simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int half_ = 0; half_ < 2; half_++) {
                const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                if constexpr (RB == 1) {
                    ink2_mma_b4(part0, A0, A1, A2, A3,
                        *((const device uint4*)(x + xo[0] + kx)),
                        *((const device uint4*)(x + xo[1] + kx)), sh);
                } else {
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        ink2_mma_b4(pt, A0, A1, A2, A3,
                            *((const device uint4*)(x + xo[2 * t] + kx)),
                            *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                        acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                        acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                    }
                }
            }
            if constexpr (RB == 1) {
                acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
            }
        }
        if (fm < valid) {
            const uint outPos = tile * 8u + uint(fm);
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                const int c0 = t * 8 + fn;
                if (c0 < R) out[size_t(c0) * N + outPos] = static_cast<T>(acc[t].thread_elements()[0]);
                if (c0 + 1 < R) out[size_t(c0 + 1) * N + outPos] = static_cast<T>(acc[t].thread_elements()[1]);
            }
        }
        """,
        header: certifiedHeader)

    /// Per row r over the listed rows: the non-finite flag (a NaN softcapped logit), and the token
    /// MLX's `argMax` gives: the first NaN if any, else the first index of the maximum. One
    /// threadgroup per row.
    private static let selectKernel = MLXFast.metalKernel(
        name: "inkling2_certified_select",
        inputNames: ["logits", "table", "list", "count"],
        outputNames: ["token", "flag"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count[0];
            float best = -INFINITY;
            uint index = 0xFFFFFFFFu;
            uint firstNaN = 0xFFFFFFFFu;
            for (uint i = tid; i < total; i += THREADS) {
                const uint j = list[i];
                const ushort b = as_type<ushort>(logits[size_t(r) * N + j]);
                const float f = table[b];
                if (isnan(f)) {
                    firstNaN = min(firstNaN, j);
                } else if (f > best || (f == best && j < index)) {
                    best = f;
                    index = j;
                }
            }
            threadgroup float bests[THREADS];
            threadgroup uint indices[THREADS];
            threadgroup uint nans[THREADS];
            bests[tid] = best;
            indices[tid] = index;
            nans[tid] = firstNaN;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
                if (tid < half_) {
                    const float ob = bests[tid + half_];
                    const uint oi = indices[tid + half_];
                    if (ob > bests[tid] || (ob == bests[tid] && oi < indices[tid])) {
                        bests[tid] = ob;
                        indices[tid] = oi;
                    }
                    nans[tid] = min(nans[tid], nans[tid + half_]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                // MLX's argMax takes the first NaN when there is one (the engine then fails the
                // row on its non-finite flag); otherwise the first maximum.
                const bool bad = nans[0] != 0xFFFFFFFFu;
                token[r] = int(bad ? nans[0] : indices[0]);
                flag[r] = bad ? 1 : 0;
            }
            """)

    // MARK: Launches

    /// Research and tests: when true, every launch records the MLX library it needs in
    /// `censusVariants`, keyed the way MLX names a custom kernel library (kernel, template
    /// arguments, each input's dtype and whether it is small enough for the constant address
    /// space, output dtypes). Row counts are runtime values in every kernel, so the set is fixed
    /// for a head: RB (1, 2, 4, 8), QB (6, 8), LIST, the exact stage's two tile-group counts, and
    /// R-sized inputs below or from 8 elements.
    public static var censusEnabled: Bool {
        get { censusLock.withLock { censusOn } }
        set { censusLock.withLock { censusOn = newValue } }
    }
    private static let censusLock = NSLock()
    // Both guarded by `censusLock`: engines on one model launch from several threads while a
    // test may switch the census on or off.
    nonisolated(unsafe) private static var censusOn = false
    nonisolated(unsafe) private static var census = Set<String>()
    public static var censusVariants: Set<String> { censusLock.withLock { census } }

    private static func launch(
        _ kernel: MLXFast.MLXFastKernel, _ name: String, _ inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)], grid: (Int, Int, Int),
        threadGroup: (Int, Int, Int), outputShapes: [[Int]], outputDTypes: [DType],
        initValue: Float? = nil
    ) -> [MLXArray] {
        if censusEnabled {
            var key = name
            for (k, v) in template { key += "_\(k)=\(v)" }
            for a in inputs { key += "_\(a.dtype)" + (a.ndim == 0 ? "s" : a.size < 8 ? "c" : "") }
            for d in outputDTypes { key += "_\(d)" }
            censusLock.withLock { _ = census.insert(key) }
        }
        return kernel(
            inputs, template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes, initValue: initValue)
    }

    /// Compiles every kernel variant this head can use for 1 ... `maxRows` rows (1 <= maxRows <=
    /// 64), greedy, temperature-only and through the public primitives, so no later call of any
    /// row count builds a library mid-request: row counts 1 (one-row proxy), 2 and 8 (R-sized
    /// inputs in constant and device memory), 9, 17 and 33 (the tile widths RB 2, 4, 8).
    public func warm(maxRows: Int = 64) {
        precondition((1 ... 64).contains(maxRows), "warm-up covers 1 ... 64 rows")
        for r in [1, 2, 8, 9, 17, 33] where r <= maxRows {
            let hidden = MLXRandom.normal([r, columns], key: MLXRandom.key(UInt64(r)))
                .asType(.bfloat16)
            let u = MLXRandom.uniform(
                low: Float(0), high: Float(1), [r, rows], key: MLXRandom.key(UInt64(100 + r)))
            let noise = SamplerV2.exponentialNoise(fromUniform: u)
            let greedyRows = (0 ..< r).map { $0 % 2 == 1 }
            let g = greedy(hidden)
            let race = select(
                hidden, greedy: greedyRows,
                temperature: MLXArray.full([r, 1], values: MLXArray(Float(0.8))), noise: noise)
            // The two proxy / list combinations `select` does not use.
            let all = MLXArray(Array(UInt32(0) ..< UInt32(rows)))
            let n = MLXArray([UInt32(rows)])
            let b8 = proxyBounds(hidden, proxy: .int8)
            let b6 = proxyBounds(hidden, proxy: .int6, rows: (all, n))
            eval(g.tokens, g.nonFinite, race.tokens, race.nonFinite, b8.lower, b6.upper)
        }
        // Warm greedy Stage-1 coalesced int4 GEMV for R = 3, 4 (R = 1, 2 warmed above).
        for r in [3, 4] where r <= maxRows {
            let hidden = MLXRandom.normal([r, columns], key: MLXRandom.key(UInt64(r)))
                .asType(.bfloat16)
            let g = greedy(hidden)
            eval(g.tokens, g.nonFinite)
        }
    }

    // MARK: Selection

    /// `hidden`: `[R, K]` bf16 final-norm rows (1 <= R <= 64). Greedy tokens of the full product.
    public func greedy(_ hidden: MLXArray) -> Selection { greedyDetailed(hidden).selection }

    /// `greedy` plus the exact-stage logits `[R, N]` (valid at the listed rows) and that list.
    func greedyDetailed(_ hidden: MLXArray) -> (
        selection: Selection, exact: MLXArray, list: MLXArray, count: MLXArray
    ) {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "certified head needs bf16 [1...64, K]")
        let norm = Self.upperNorm(hidden), empty = MLXArray([UInt32(0)])
        let leaderPack = MLXArray([UInt32](repeating: 0, count: 64), [64])
        // Stage 1: centered int4 bounds (`246.9 MB` vs `304.6 MB` int5) with zero 256 KB LUT
        // gathers, compact `uint16` BF16 upper bounds `hb4`, and 32-bit leader reduction.
        let hb4 = boundsLeader4(hidden, norm, empty: empty, leaderPack: leaderPack)
        // Exact BF16 evaluation of the R leader rows -> certified `tau1` + ordered-BF16 `cutOrd`.
        let (tau1, cutOrd) = exactTau(hidden, norm: norm, leaderPack: leaderPack, dep: hb4)
        let (list1, count1) = compact(
            hb4, cutOrd, inList: empty, inCount: empty, fromList: false, hb16: true)
        // Stage 2: adaptive int8 refinement — exits in 1 cycle when `count1 <= 256` (passing
        // `list1` straight through to exact BF16), else tightens with int8 starting from `tau1`.
        let skipBelow = Self.stage2SkipThreshold
        let hi8 = boundsTau(
            codes8, scales8, bound8, bits: 8, hidden, norm, list: list1, count: count1,
            listed: true, tauBits: tau1, skipBelow: skipBelow)
        let (list2, count2) = compact(
            hi8, tau1, inList: list1, inCount: count1, fromList: true, passBelow: skipBelow)
        // Stage 3: exact logits of remaining rows; first maximum.
        let exact = exactLogits(hidden, list: list2, count: count2)
        let picked = firstMaximum(exact, list: list2, count: count2)
        let selection = Selection(
            tokens: picked.tokens, nonFinite: picked.flags,
            candidateCounts: concatenated([count1, count2], axis: 0))
        return (selection, exact, list2, count2)
    }

    private func exactTau(
        _ hidden: MLXArray, norm: MLXArray, leaderPack: MLXArray, dep: MLXArray
    ) -> (tauBits: MLXArray, cutOrd: MLXArray) {
        let r = hidden.dim(0)
        let sk = Inkling2Kernels.splitK(columns)
        let threads = 32 * sk
        let out = Self.exactTauKernel(
            [hidden, weight, norm, softcapTable, upperEnvelope, leaderPack, dep],
            template: [("T", DType.bfloat16), ("K", columns), ("N", rows), ("SK", sk)],
            grid: (r * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[64], [64]], outputDTypes: [.uint32, .uint32], initValue: 0)
        return (out[0], out[1])
    }

    /// Exact bf16 logits `[R, N]` of the listed rows (other entries are not written).
    private func exactLogits(
        _ hidden: MLXArray, list: MLXArray, count: MLXArray,
        tileGroups: Int = Inkling2CertifiedHead.exactThreadgroups
    ) -> MLXArray {
        let r = hidden.dim(0)
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let sk = Inkling2Kernels.splitK(columns)
        return Self.launch(
            Self.exactKernel, "exactKernel",
            [hidden, weight, list, count],
            template: [
                ("T", DType.bfloat16), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("TILEGROUPS", tileGroups),
            ],
            grid: (tileGroups * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
            outputShapes: [[r, rows]], outputDTypes: [.bfloat16])[0]
    }

    /// Per row: the first maximum of the softcapped listed logits and the non-finite flag.
    private func firstMaximum(_ exact: MLXArray, list: MLXArray, count: MLXArray) -> (
        tokens: MLXArray, flags: MLXArray
    ) {
        let r = exact.dim(0)
        let out = Self.launch(
            Self.selectKernel, "selectKernel",
            [exact, softcapTable, list, count],
            template: [("N", rows), ("THREADS", 256)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r]], outputDTypes: [.int32, .int32])
        return (out[0], out[1])
    }

    /// `‖h‖₂` per row, scaled against overflow and rounded up generously; +inf when a row is
    /// non-finite or larger than 1e30 in magnitude (then every vocabulary row is a candidate).
    /// Padded to at least 8 elements so Metal always binds `norm` in device address space.
    static func upperNorm(_ hidden: MLXArray) -> MLXArray {
        if hidden.ndim == 2, hidden.dtype == .bfloat16, hidden.dim(1) % 8 == 0, hidden.dim(0) > 0 {
            let r = hidden.dim(0)
            return Self.upperNormKernel(
                [hidden],
                template: [("K", hidden.dim(1))],
                grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[max(8, r)]], outputDTypes: [.float32])[0]
        }
        let h = hidden.asType(.float32)
        let peak = abs(h).max(axis: -1)
        let scale = which(peak .> 0, peak, MLXArray(Float(1)))
        let norm =
            scale * sqrt(sum(square(h / scale.expandedDimensions(axis: -1)), axis: -1))
            * Float(1.001)
        let bad = logicalOr(logicalOr(isNaN(norm), isInf(norm)), peak .> Float(1e30))
        return which(bad, MLXArray(Float.infinity), norm)
    }

    /// Greedy Stage-1 lane-tiled centered int4 pass: zero LUT gathers, compact `uint16` BF16 upper
    /// bounds `[R, N]`, and 32-bit `(ord14(a), row)` leader reduction into `leaderPack` (`[64]`).
    /// `R = 1 ... 4` runs 16-row coalesced GEMV (`42..62 GPR / 0 B spill`); `R = 5 ... 64` runs
    /// lane-tiled MMA (`NR = 2` at `R = 5 ... 8`, `54 GPR / 0 B spill`), sharing one `codes4` bank.
    private func boundsLeader4(
        _ x: MLXArray, _ norm: MLXArray, empty: MLXArray, leaderPack: MLXArray
    ) -> MLXArray {
        let r = x.dim(0)
        let tiles = (rows + 7) / 8
        let nsg = 4
        let threads = 32 * nsg
        if r <= 4 {
            let groups = (tiles + 2 * nsg - 1) / (2 * nsg)
            return Self.launch(
                Self.proxyTiledGemv4Kernel, "proxyKernel",
                [codes4, scales4, bound4, x, norm, leaderPack],
                template: [("V", r), ("K", columns), ("N", rows)],
                grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[r, rows]], outputDTypes: [.uint16])[0]
        }
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let nr = rb == 1 ? 2 : 1
        let groups = (tiles + nr * nsg - 1) / (nr * nsg)
        return Self.launch(
            Self.proxyTiledMma4Kernel, "proxyTileKernel",
            [codes4, scales4, bound4, x, norm, leaderPack],
            template: [("T", DType.bfloat16), ("K", columns), ("N", rows), ("RB", rb), ("NR", nr)],
            grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, rows]], outputDTypes: [.uint16])[0]
    }

    /// Greedy proxy pass: skips `lo` DRAM writes, fuses `tau = max(lo)` into `tauBits` (size 64),
    /// and writes dense `hi` for Stage 2 (`listed == true`, zero `-inf` fill).
    private func boundsTau(
        _ codes: MLXArray, _ scales: MLXArray, _ bound: MLXArray, bits: Int, _ x: MLXArray,
        _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool, tauBits: MLXArray,
        skipBelow: Int = 0
    ) -> MLXArray {
        let r = x.dim(0)
        if r == 1 {
            return gemvBounds(
                codes, scales, bound, bits: bits, x, norm, list: list, count: count,
                listed: listed, lower: lowerEnvelope, upper: upperEnvelope, tauBits: tauBits,
                skipBelow: skipBelow).1
        }
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let sk = listed ? 4 : 1
        let nsg = listed ? 1 : 4
        let groups = listed ? Self.listTileGroups : (rows + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * sk * nsg
        return Self.launch(
            Self.proxyTileKernel, "proxyTileKernel",
            [codes, scales, bound, x, norm, lowerEnvelope, upperEnvelope, list, count, tauBits],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("LIST", listed), ("SKIP_BELOW", skipBelow),
                ("TILEGROUPS", Self.listTileGroups),
            ],
            grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1], [r, rows]], outputDTypes: [.float32, .float32])[1]
    }

    /// One row: the gemv-style proxy kernel. Two to 64 rows: the MMA tile kernel, which reads each
    /// proxy row once for all of them.
    private func bounds(
        _ codes: MLXArray, _ scales: MLXArray, _ bound: MLXArray, bits: Int, _ x: MLXArray,
        _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool, envelope: Envelope? = nil
    ) -> (MLXArray, MLXArray) {
        let r = x.dim(0)
        let lowerEnvelope = envelope?.lower ?? self.lowerEnvelope
        let upperEnvelope = envelope?.upper ?? self.upperEnvelope
        let dummyTau = MLXArray([UInt32](repeating: 0, count: 8), [8])
        let skipBelow = listed ? Self.stage2SkipThreshold : 0
        if r == 1 {
            return gemvBounds(
                codes, scales, bound, bits: bits, x, norm, list: list, count: count,
                listed: listed, lower: lowerEnvelope, upper: upperEnvelope, tauBits: dummyTau,
                skipBelow: skipBelow)
        }
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let sk = listed ? 4 : 1
        let nsg = listed ? 1 : 4
        let groups = listed ? Self.listTileGroups : (rows + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * sk * nsg
        let out = Self.launch(
            Self.proxyTileKernel, "proxyTileKernel",
            [codes, scales, bound, x, norm, lowerEnvelope, upperEnvelope, list, count, dummyTau],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("LIST", listed), ("SKIP_BELOW", skipBelow),
                ("TILEGROUPS", Self.listTileGroups),
            ],
            grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, rows], [r, rows]], outputDTypes: [.float32, .float32],
            initValue: listed ? -Float.infinity : nil)
        return (out[0], out[1])
    }

    private func gemvBounds(
        _ codes: MLXArray, _ scales: MLXArray, _ bound: MLXArray, bits: Int, _ x: MLXArray,
        _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool, lower: MLXArray,
        upper: MLXArray, tauBits: MLXArray, skipBelow: Int = 0
    ) -> (MLXArray, MLXArray) {
        let tauMode = tauBits.dim(0) >= 64
        let bm = 4
        let groups =
            listed ? Self.listSimdgroups / bm : (rows + 4 * bm - 1) / (4 * bm)
        let out = Self.launch(
            Self.proxyKernel, "proxyKernel",
            [codes, scales, bound, x, norm, lower, upper, list, count, tauBits],
            template: [
                ("QB", bits), ("V", x.dim(0)), ("K", columns), ("N", rows), ("BM", bm),
                ("LIST", listed), ("SKIP_BELOW", skipBelow), ("SIMDGROUPS", Self.listSimdgroups),
            ],
            grid: (groups * 32, bm, 1), threadGroup: (32, bm, 1),
            outputShapes: [tauMode ? [1] : [x.dim(0), rows], [x.dim(0), rows]],
            outputDTypes: [.float32, .float32],
            initValue: (listed && !tauMode) ? -Float.infinity : nil)
        return (out[0], out[1])
    }

    private static func pad8(_ a: MLXArray) -> MLXArray {
        let flat = a.ndim == 1 ? a : a.reshaped(-1)
        let n = flat.dim(0)
        guard n < 8 else { return flat }
        return concatenated([flat, MLXArray.zeros([8 - n], dtype: flat.dtype)], axis: 0)
    }

    private func compact(
        _ hi: MLXArray, _ tau: MLXArray, inList: MLXArray? = nil, inCount: MLXArray? = nil,
        fromList: Bool = false, hb16: Bool = false, passBelow: Int = 0
    ) -> (MLXArray, MLXArray) {
        let empty = MLXArray([UInt32(0)])
        let out = Self.launch(
            Self.compactKernel, "compactKernel",
            [hi, Self.pad8(tau), inList ?? empty, inCount ?? empty],
            template: [
                ("N", rows), ("FROM_LIST", fromList), ("HB16", hb16), ("PASS_BELOW", passBelow),
            ],
            grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows], [1]], outputDTypes: [.uint32, .uint32], initValue: 0)
        return (out[0], out[1])
    }

    /// Tests only: every temperature-only row takes the full-vocabulary fallback
    /// (`DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK=1`).
    static let forceRaceFallback: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK"] == "1"

    /// Score bounds `F / T - ln(noise)` from F bounds, widened for the float error of this
    /// arithmetic and of the engine's own `F / T` (an upper bound of -inf stays -inf).
    private static let scoreKernel = MLXFast.metalKernel(
        name: "inkling2_certified_scores",
        inputNames: ["lo", "hi", "divisor", "noise"],
        outputNames: ["slo", "shi"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = i / uint(N);
            const float t = divisor[r];
            const float ln = log(noise[i]);
            const float a = lo[i] / t;
            const float b = hi[i] / t;
            slo[i] = (a - ln) - (fabs(a) + fabs(ln)) * 1e-5f - 1e-6f;
            shi[i] = hi[i] == -INFINITY
                ? -INFINITY : (b - ln) + (fabs(b) + fabs(ln)) * 1e-5f + 1e-6f;
            """)

    /// Threadgroups per row in the race certification's first pass.
    static let raceGroups = 32

    /// Race certification, first pass (`raceGroups` threadgroups of 256 per row): over its share of
    /// the vocabulary, each threadgroup keeps the best exact candidate score `F / T - ln(noise)`
    /// (first index on ties), the runner-up among candidates, the largest upper bound of every
    /// other row and whether any of those was NaN.
    private static let racePartialKernel = MLXFast.metalKernel(
        name: "inkling2_certified_race_partial",
        inputNames: ["logits", "table", "mask", "noise", "divisor", "shi1", "shi2", "hi8"],
        outputNames: ["pb1", "pi1", "pb2", "pout", "pbad"],
        source: """
            const uint tg = threadgroup_position_in_grid.x;
            const uint r = tg / uint(G);
            const uint g = tg % uint(G);
            const uint tid = thread_index_in_threadgroup;
            const float t = divisor[r];
            float b1 = -INFINITY;
            uint i1 = 0xFFFFFFFFu;
            float b2 = -INFINITY;
            float out = -INFINITY;
            uint bad = 0u;
            for (uint j = g * 256u + tid; j < uint(N); j += uint(G) * 256u) {
                const size_t at = size_t(r) * N + j;
                if (mask[j] != 0u) {
                    const float f = table[as_type<ushort>(logits[at])];
                    const float sc = f / t - log(noise[at]);
                    bad |= isnan(sc) ? 1u : 0u;
                    if (sc > b1) {
                        b2 = max(b2, b1);
                        b1 = sc;
                        i1 = j;
                    } else {
                        b2 = max(b2, sc);
                    }
                } else {
                    const float h = hi8[at] == -INFINITY ? shi1[at] : min(shi1[at], shi2[at]);
                    bad |= isnan(h) ? 1u : 0u;
                    out = max(out, h);
                }
            }
            threadgroup float tb1[256];
            threadgroup uint ti1[256];
            threadgroup float tb2[256];
            threadgroup float tout[256];
            threadgroup uint tbad[256];
            tb1[tid] = b1;
            ti1[tid] = i1;
            tb2[tid] = b2;
            tout[tid] = out;
            tbad[tid] = bad;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 128u; h > 0u; h >>= 1) {
                if (tid < h) {
                    const float ob1 = tb1[tid + h];
                    const uint oi1 = ti1[tid + h];
                    const float ob2 = tb2[tid + h];
                    if (ob1 > tb1[tid] || (ob1 == tb1[tid] && oi1 < ti1[tid])) {
                        tb2[tid] = max(max(tb2[tid], tb1[tid]), ob2);
                        tb1[tid] = ob1;
                        ti1[tid] = oi1;
                    } else {
                        tb2[tid] = max(tb2[tid], max(ob1, ob2));
                    }
                    tout[tid] = max(tout[tid], tout[tid + h]);
                    tbad[tid] |= tbad[tid + h];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                pb1[tg] = tb1[0];
                pi1[tg] = ti1[0];
                pb2[tg] = tb2[0];
                pout[tg] = tout[0];
                pbad[tg] = tbad[0];
            }
            """)

    /// Race certification, second pass (one thread per row): merges the row's partials; the row
    /// is certified when no score or bound was NaN, the best score and the row's hidden norm are
    /// finite, and the best beats the runner-up and every other row's upper bound by the margin.
    /// Equal best scores leave the runner-up equal to the best, so ties are never certified.
    private static let raceFinalKernel = MLXFast.metalKernel(
        name: "inkling2_certified_race_final",
        inputNames: ["pb1", "pi1", "pb2", "pout", "pbad", "margin", "norm"],
        outputNames: ["best", "certified"],
        source: """
            const uint r = thread_position_in_grid.x;
            float b1 = -INFINITY;
            uint i1 = 0xFFFFFFFFu;
            float b2 = -INFINITY;
            float out = -INFINITY;
            uint bad = 0u;
            for (uint g = 0; g < uint(G); g++) {
                const uint at = r * uint(G) + g;
                const float ob1 = pb1[at];
                const uint oi1 = pi1[at];
                const float ob2 = pb2[at];
                if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) {
                    b2 = max(max(b2, b1), ob2);
                    b1 = ob1;
                    i1 = oi1;
                } else {
                    b2 = max(b2, max(ob1, ob2));
                }
                out = max(out, pout[at]);
                bad |= pbad[at];
            }
            const float m = margin[r];
            const bool ok = bad == 0u && isfinite(b1) && isfinite(norm[r])
                && b1 - b2 > m && b1 - out > m;
            best[r] = int(i1);
            certified[r] = ok ? 1 : 0;
            """)

    /// Marks the listed rows (`[N]` uint32, 1 = listed).
    private static let maskKernel = MLXFast.metalKernel(
        name: "inkling2_certified_mask",
        inputNames: ["list", "count"],
        outputNames: ["mask"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i < count[0]) {
                mask[list[i]] = 1u;
            }
            """)

    private var cachedRowIndices: MLXArray?
    private let indicesLock = NSLock()
    private var rowIndices: MLXArray {
        indicesLock.withLock {
            if let cachedRowIndices { return cachedRowIndices }
            let indices = MLXArray(Array(UInt32(0) ..< UInt32(rows)), [rows])
            cachedRowIndices = indices
            return indices
        }
    }

    /// Tokens for `hidden` (`[R, K]` bf16, 1 <= R <= 64) as the default sampler would draw them
    /// from the full product's logits `F = softcap(rowProduct(h, W))`:
    /// - greedy rows: the first maximum of F (always certified);
    /// - other rows: `argmax(softmax(F / temperature) / noise)` with the sampler's own divisor and
    ///   noise. The bounds become score bounds `F / T - ln(noise)`; the exact candidates' best
    ///   score must beat the runner-up and every other row's upper bound by a margin covering
    ///   `fast::exp` and three roundings, because the softmax normalizer is never known. Rows
    ///   that miss the margin take the sampler's own ops over exact logits of every vocabulary
    ///   row, computed in the same graph (a list of all rows when needed, empty otherwise).
    public func select(
        _ hidden: MLXArray, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?
    ) -> Selection {
        precondition(greedy.count == hidden.dim(0), "one row kind per hidden row")
        guard let noise, greedy.contains(false) else { return self.greedy(hidden) }
        let r = hidden.dim(0)
        let norm = Self.upperNorm(hidden)
        let empty = MLXArray([UInt32(0)])
        let divisor = temperature ?? MLXArray.ones([r, 1], dtype: .float32)
        let greedyRows = MLXArray(greedy).reshaped([r, 1])
        // Margin in log units: fast::exp is within (3 + 2|y|) ulp with |y| <= 60 / T, plus the
        // product, the division and the score arithmetic; greedy rows need none.
        let margin = which(
            greedyRows, MLXArray(Float(0)),
            Float(1e-3) + Float(4 * 0x1p-23) * (Float(3) + Float(240) / divisor)
        ).squeezed(axis: -1)
        let divisorPad = Self.pad8(divisor)
        let marginPad = Self.pad8(margin)
        func scores(_ lo: MLXArray, _ hi: MLXArray) -> (MLXArray, MLXArray) {
            let out = Self.launch(
                Self.scoreKernel, "scoreKernel",
                [lo, hi, divisorPad, noise], template: [("N", rows)],
                grid: (r * rows, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[r, rows], [r, rows]], outputDTypes: [.float32, .float32])
            return (out[0], out[1])
        }

        // Stage 1: centered int5 score bounds for every row.
        let (lo5, hi5) = bounds(
            codes5, scales5, bound5, bits: 5, hidden, norm, list: empty, count: empty,
            listed: false)
        let (sLo1, sHi1) = scores(lo5, hi5)
        let tau1 = sLo1.max(axis: -1)
        let (list1, count1) = compact(sHi1, tau1 - margin)

        // Stage 2: int8 score bounds for the stage-1 rows (-inf elsewhere).
        let (lo8, hi8) = bounds(
            codes8, scales8, bound8, bits: 8, hidden, norm, list: list1, count: count1,
            listed: true)
        let (sLo2, sHi2) = scores(lo8, hi8)
        let tau2 = maximum(tau1, sLo2.max(axis: -1))
        let (list2, count2) = compact(sHi2, tau2 - margin)

        // Stage 3: exact logits of the candidates; greedy rows pick the first maximum of F.
        let exactA = exactLogits(hidden, list: list2, count: count2)
        let picked = firstMaximum(exactA, list: list2, count: count2)

        // Temperature rows: certify the race among exact candidates against every other row.
        let mask = Self.launch(
            Self.maskKernel, "maskKernel",
            [list2, count2], template: [("N", rows)],
            grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0)[0]
        let groups = Self.raceGroups
        let partial = Self.launch(
            Self.racePartialKernel, "racePartialKernel",
            [exactA, softcapTable, mask, noise, divisorPad, sHi1, sHi2, hi8],
            template: [("N", rows), ("G", groups)],
            grid: (r * groups * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r * groups], [r * groups], [r * groups], [r * groups], [r * groups]],
            outputDTypes: [.float32, .uint32, .float32, .float32, .uint32])
        let verdict = Self.launch(
            Self.raceFinalKernel, "raceFinalKernel",
            partial + [marginPad, norm], template: [("G", groups)],
            grid: (r, 1, 1), threadGroup: (r, 1, 1),
            outputShapes: [[r], [r]], outputDTypes: [.int32, .int32])
        let best = verdict[0]
        let certified = verdict[1] .!= Int32(0)
        let resolved = logicalOr(
            greedyRows.squeezed(axis: -1), Self.forceRaceFallback ? MLXArray(false) : certified)

        // Fallback: every vocabulary row exact (only when some row is unresolved), then the
        // sampler's ops: softmax(F / T) / noise, first maximum; non-finite flags of F.
        let fallbackCount = which(
            any(logicalNot(resolved)), MLXArray([UInt32(rows)]), MLXArray([UInt32(0)]))
        // One tile per threadgroup: the full pass runs at rowProduct's parallelism, and an empty
        // list costs one early exit per threadgroup.
        let exactB = exactLogits(
            hidden, list: rowIndices, count: fallbackCount, tileGroups: (rows + 7) / 8)
        let fB = softcapTable[exactB.view(dtype: .uint16).asType(.int32)]
        let xB = temperature.map { fB / $0 } ?? fB
        let fullToken = argMax(softmax(xB, axis: -1) / noise, axis: -1).asType(.int32)
        let fullFlag = isNaN(sum(fB - fB, axes: [1])).asType(.int32)

        let race = which(Self.forceRaceFallback ? MLXArray(false) : certified, best, fullToken)
        let tokens = which(greedyRows.squeezed(axis: -1), picked.tokens, race)
        let flags = which(resolved, picked.flags, fullFlag)
        return Selection(
            tokens: tokens, nonFinite: flags,
            candidateCounts: concatenated([count1, count2, fallbackCount], axis: 0))
    }

    // MARK: Primitives for other readers of the unembedding

    /// Which in-memory proxy of the unembedding bounds the products.
    public enum Proxy: Sendable {
        /// Symmetric int6 codes per 64 columns (0.375 of the bf16 bytes); meant for every row.
        case int6
        /// Symmetric int8 codes per 64 columns (0.5 of the bf16 bytes); tighter, meant for the
        /// rows a first pass left in reach.
        case int8
    }

    /// Bounds of `envelope.table[bf16(a)]` for every listed vocabulary row j, where
    /// `a = hidden[r] · w_j` is accumulated in FP32 in any order (`rowProduct`'s MMA tile, or a
    /// GEMM with FP32 accumulation; products of bf16 values are exact) and rounded to bf16 to
    /// nearest even.
    ///
    /// - `hidden`: `[R, K]` bf16, 1 <= R <= 64. One proxy read serves all R rows.
    /// - `envelope`: nil for the head's softcap (bounds of the engine's logits);
    ///   `Envelope.identity()` for bounds of the bf16 product itself; any other `Envelope` for
    ///   bounds of that map of it.
    /// - `rows`: nil bounds every vocabulary row; otherwise only the first `count[0]` entries of
    ///   the `[N]` uint32 list, and every other entry of both outputs is -inf.
    ///
    /// Returns `[R, N]` float32 `(lower, upper)`. A hidden row that is non-finite or holds a value
    /// above 1e30 in magnitude gets the envelope's extremes (the map's minimum and maximum over
    /// every non-NaN bf16 value: -inf and +inf for the identity), so every vocabulary row stays in
    /// reach of `candidates`.
    public func proxyBounds(
        _ hidden: MLXArray, proxy: Proxy = .int6, envelope: Envelope? = nil,
        rows list: (indices: MLXArray, count: MLXArray)? = nil
    ) -> (lower: MLXArray, upper: MLXArray) {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "proxy bounds need bf16 [1...64, K]")
        let empty = MLXArray([UInt32(0)])
        let (codes, scales, bound, bits) =
            proxy == .int6 ? (codes5, scales5, bound5, 5) : (codes8, scales8, bound8, 8)
        let out = bounds(
            codes, scales, bound, bits: bits, hidden, Self.upperNorm(hidden),
            list: list?.indices ?? empty, count: list?.count ?? empty, listed: list != nil,
            envelope: envelope)
        return (out.0, out.1)
    }

    /// The vocabulary rows j with `upper[r, j] >= threshold[r]` for some row r (`[R, N]` and `[R]`
    /// float32), as a device list: `indices` `[N]` uint32 (any order; the first `count[0]` are
    /// valid) and `count` `[1]` uint32. No host round trip.
    public func candidates(upper: MLXArray, atLeast threshold: MLXArray) -> (
        indices: MLXArray, count: MLXArray
    ) {
        precondition(
            upper.ndim == 2 && upper.dim(1) == rows && threshold.shape == [upper.dim(0)],
            "candidates need [R, N] upper bounds and [R] thresholds")
        let out = compact(upper.asType(.float32), threshold.asType(.float32))
        return (out.0, out.1)
    }

    /// The bf16 products `hidden[r] · w_j` of the listed vocabulary rows (the first `count[0]`
    /// entries of `indices`, `[N]` uint32), bit-equal to
    /// `Inkling2Kernels.rowProduct(hidden, transposedWeight: weight)` at those entries: the same
    /// MMA tile and K order, reading weight rows through the list. `hidden`: `[R, K]` bf16,
    /// 1 <= R <= 64. Returns `[R, N]` bf16; entries off the list are not written (undefined).
    public func exactProducts(_ hidden: MLXArray, indices: MLXArray, count: MLXArray) -> MLXArray {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)) && indices.shape == [rows]
                && indices.dtype == .uint32 && count.shape == [1] && count.dtype == .uint32,
            "exact products need bf16 [1...64, K], a [N] uint32 list and a [1] uint32 count")
        return exactLogits(hidden, list: indices, count: count)
    }

    /// Caches (by list identity) a contiguous centered 4-bit proxy of `list` rows.
    private func shortlistQ4(for list: MLXArray) -> (codes: MLXArray, scales: MLXArray) {
        shortlistQ4Lock.withLock {
            if let c = cachedShortlistQ4, c.list === list { return (c.codes4, c.scales4) }
            let m = list.dim(0), groups = columns / Self.group
            let out = Self.packQ4ListedKernel(
                [weight, list], template: [("K", columns)],
                grid: (((groups + 3) / 4) * 128, m, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, columns / 8], [m, groups]], outputDTypes: [.uint32, .float16])
            eval(out[0], out[1])
            cachedShortlistQ4 = ShortlistQ4(list: list, codes4: out[0], scales4: out[1])
            return (out[0], out[1])
        }
    }

    /// Single-pass approximate unembedding `rows @ W_q^T` (`[V, N]` or `[V, M]` bf16) for DSpark.
    /// Listed non-8-bit calls lazily GPU-pack contiguous centered 4-bit rows (`-32%` DRAM vs int6);
    /// unlisted or 5/8-bit calls reuse shared `codes5`/`codes8`.
    public func approximateBaseLogits(
        _ inputRows: MLXArray, bits: Int = 6, rows list: MLXArray? = nil
    ) -> MLXArray {
        precondition(
            (bits == 4 || bits == 5 || bits == 6 || bits == 8) && inputRows.ndim == 2
                && inputRows.dim(1) == columns && inputRows.dtype == .bfloat16 && inputRows.dim(0) > 0,
            "approximateBaseLogits needs bits 4, 5, 6 or 8 and bf16 [V, K]")
        if let list { precondition(list.ndim == 1 && list.dtype == .uint32 && list.dim(0) > 0) }
        let (codes, scales, effectiveBits, listed, listInput): (MLXArray, MLXArray, Int, Bool, MLXArray)
        let empty = MLXArray([UInt32(0)]), outCols = list?.dim(0) ?? rows
        if bits == 8 {
            (codes, scales, effectiveBits, listed, listInput) = (codes8, scales8, 8, list != nil, list ?? empty)
        } else if let list, Self.dsparkQ4Enabled && bits != 5 {
            let q4 = shortlistQ4(for: list)
            (codes, scales, effectiveBits, listed, listInput) = (q4.codes, q4.scales, 4, false, empty)
        } else {
            (codes, scales, effectiveBits, listed, listInput) = (codes5, scales5, 5, list != nil, list ?? empty)
        }
        let v = inputRows.dim(0)
        if v == 1 {
            let bm = 4, groups = (outCols + 4 * bm - 1) / (4 * bm)
            return Self.dsparkBaseGemvKernel(
                [codes, scales, inputRows, listInput],
                template: [("QB", effectiveBits), ("K", columns), ("N", outCols), ("BM", bm), ("LISTED", listed)],
                grid: (groups * 32, bm, 1), threadGroup: (32, bm, 1),
                outputShapes: [[1, outCols]], outputDTypes: [.bfloat16])[0]
        }
        if v <= 64 {
            return approximateBaseLogitsChunk(
                inputRows, codes: codes, scales: scales, bits: effectiveBits, list: listInput,
                outCols: outCols, listed: listed)
        }
        return concatenated(stride(from: 0, to: v, by: 64).map { start in
            approximateBaseLogitsChunk(
                inputRows[start ..< min(start + 64, v)], codes: codes, scales: scales,
                bits: effectiveBits, list: listInput, outCols: outCols, listed: listed)
        }, axis: 0)
    }

    /// Optional-returning entry point for DSpark base logits (full vocab or listed shortlist rows).
    public func dsparkBaseLogits(_ x: MLXArray, bits: Int = 6, rows: MLXArray? = nil) -> MLXArray? {
        guard (bits == 4 || bits == 5 || bits == 6 || bits == 8), x.ndim == 2,
            x.dim(1) == columns, x.dtype == .bfloat16, x.dim(0) > 0
        else { return nil }
        if let rows, !(rows.ndim == 1 && rows.dtype == .uint32 && rows.dim(0) > 0) { return nil }
        return approximateBaseLogits(x, bits: bits, rows: rows)
    }

    /// Single-pass int6 approximate unembedding `rows @ W_int6^T` (`[V, N]` bf16).
    public func approximateBaseLogitsInt6(_ inputRows: MLXArray) -> MLXArray {
        approximateBaseLogits(inputRows, bits: 6)
    }

    /// Single-pass int8 approximate unembedding `rows @ W_int8^T` (`[V, N]` bf16).
    public func approximateBaseLogitsInt8(_ inputRows: MLXArray) -> MLXArray {
        approximateBaseLogits(inputRows, bits: 8)
    }

    private func approximateBaseLogitsChunk(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, bits: Int, list: MLXArray, outCols: Int,
        listed: Bool
    ) -> MLXArray {
        let r = x.dim(0)
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let nsg = 4
        let groups = (outCols + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * nsg
        return Self.dsparkBaseTileKernel(
            [codes, scales, x, list],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", outCols), ("RB", rb),
                ("LISTED", listed),
            ],
            grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, outCols]], outputDTypes: [.bfloat16])[0]
    }

    // MARK: Research check

    /// Compares certified tokens with the full product (`softcap(rowProduct(h, W))`, first maximum)
    /// on `hidden` (`[P, K]` bf16), `rowsPerCall` rows at a time, and checks that the softcap table
    /// and the exact-stage logits equal the full product's bits. Returns counters.
    public func selfCheck(_ hidden: MLXArray, rowsPerCall: Int, cap: Float) -> [String: Int] {
        var out = [
            "positions": 0, "token_mismatch": 0, "flag_mismatch": 0, "table_mismatch": 0,
            "exact_bit_mismatch": 0, "exact_rows_checked": 0, "stage2_rows_max": 0,
            "exact_rows_max": 0, "stage2_rows_sum": 0, "exact_rows_sum": 0,
        ]
        let p = hidden.dim(0)
        for start in stride(from: 0, to: p, by: rowsPerCall) {
            let h = hidden[start ..< min(p, start + rowsPerCall)]
            let r = h.dim(0)
            let full = Inkling2Kernels.$override.withValue(true) {
                Inkling2Kernels.rowProduct(h, transposedWeight: weight)!
            }
            let logits = Inkling2Math.softcap(full.asType(.float32), cap)
            let reference = argMax(logits, axis: -1).asType(.int32)
            let referenceFlags = CBv2NonFiniteLogitsMirror.flags(logits)
            let detailed = greedyDetailed(h)
            let viaTable = softcapTable[full.view(dtype: .uint16).asType(.int32)]
            eval(
                reference, referenceFlags, detailed.selection.tokens, detailed.selection.nonFinite,
                detailed.exact, detailed.list, detailed.count, viaTable, logits,
                detailed.selection.candidateCounts)
            out["positions"]! += r
            out["token_mismatch"]! += Int(
                sum((reference .!= detailed.selection.tokens).asType(.int32)).item(Int32.self))
            out["flag_mismatch"]! += Int(
                sum((referenceFlags .!= detailed.selection.nonFinite).asType(.int32)).item(
                    Int32.self))
            out["table_mismatch"]! += Int(
                sum((viaTable.view(dtype: .uint32) .!= logits.view(dtype: .uint32)).asType(.int32))
                    .item(Int32.self))
            let counts = detailed.selection.candidateCounts.asArray(UInt32.self).map(Int.init)
            out["stage2_rows_max"] = max(out["stage2_rows_max"]!, counts[0])
            out["exact_rows_max"] = max(out["exact_rows_max"]!, counts[1])
            out["stage2_rows_sum"]! += counts[0]
            out["exact_rows_sum"]! += counts[1]
            let listed = detailed.list[0 ..< counts[1]].asType(.int32)
            let mine = take(detailed.exact, listed, axis: 1).view(dtype: .uint16)
            let theirs = take(full, listed, axis: 1).view(dtype: .uint16)
            out["exact_bit_mismatch"]! += Int(
                sum((mine .!= theirs).asType(.int32)).item(Int32.self))
            out["exact_rows_checked"]! += counts[1] * r
        }
        return out
    }
}

extension Inkling2CertifiedHead {
    /// Research check for temperature-only rows: `select` against the default sampler's ops on the
    /// full product (`argmax(softmax(F / T) / noise)`, noise from keyed uniforms), `rowsPerCall`
    /// rows at a time. Counts token and flag mismatches and calls that needed the fallback.
    public func selfCheckRace(
        _ hidden: MLXArray, rowsPerCall: Int, cap: Float, temperature: Float, seed: UInt64
    ) -> [String: Int] {
        var out = [
            "positions": 0, "token_mismatch": 0, "flag_mismatch": 0, "fallback_calls": 0,
            "calls": 0, "exact_rows_sum": 0, "exact_rows_max": 0,
        ]
        let p = hidden.dim(0)
        for start in stride(from: 0, to: p, by: rowsPerCall) {
            let h = hidden[start ..< min(p, start + rowsPerCall)]
            let r = h.dim(0)
            let full = Inkling2Kernels.$override.withValue(true) {
                Inkling2Kernels.rowProduct(h, transposedWeight: weight)!
            }
            let f = Inkling2Math.softcap(full.asType(.float32), cap)
            let t = MLXArray.full([r, 1], values: MLXArray(temperature))
            let u = MLXRandom.uniform(
                low: Float(0), high: Float(1), [r, rows], key: MLXRandom.key(seed &+ UInt64(start)))
            let noise = SamplerV2.exponentialNoise(fromUniform: u)
            let reference = argMax(softmax(f / t, axis: -1) / noise, axis: -1).asType(.int32)
            let referenceFlags = CBv2NonFiniteLogitsMirror.flags(f)
            let s = select(
                h, greedy: Array(repeating: false, count: r), temperature: t, noise: noise)
            eval(reference, referenceFlags, s.tokens, s.nonFinite, s.candidateCounts)
            let counts = s.candidateCounts.asArray(UInt32.self).map(Int.init)
            out["positions"]! += r
            out["calls"]! += 1
            out["token_mismatch"]! += Int(
                sum((reference .!= s.tokens).asType(.int32)).item(Int32.self))
            out["flag_mismatch"]! += Int(
                sum((referenceFlags .!= s.nonFinite).asType(.int32)).item(Int32.self))
            out["fallback_calls"]! += counts[2] > 0 ? 1 : 0
            out["exact_rows_sum"]! += counts[1]
            out["exact_rows_max"] = max(out["exact_rows_max"]!, counts[1])
        }
        return out
    }
}

/// The engine's non-finite rule (`CBv2NonFiniteLogits.flags`), for the research check.
enum CBv2NonFiniteLogitsMirror {
    static func flags(_ logits: MLXArray) -> MLXArray {
        isNaN(sum(logits - logits, axes: [1])).asType(.int32)
    }
}

/// Lazily built certified head of one model (built once, under a lock).
final class Inkling2CertifiedHeadCell: @unchecked Sendable {
    private let lock = NSLock()
    private var head: Inkling2CertifiedHead?
    private var failed = false

    func get(_ make: () throws -> Inkling2CertifiedHead) -> Inkling2CertifiedHead? {
        lock.withLock {
            if let head { return head }
            if failed { return nil }
            do {
                head = try make()
            } catch {
                failed = true
            }
            return head
        }
    }
}

extension Inkling2Model: CBv2CertifiedTokenModel {
    /// `DARKBLOOM_INKLING2_CERTIFIED=0` keeps every step on the full product.
    static let certifiedEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Largest decode batch that takes the certified path (`DARKBLOOM_INKLING2_CERTIFIED_ROWS`).
    /// M5 Max (2026-11-21, idle GPU, decode kernels on): greedy steps save 1.19 / 0.91 / 0.83 /
    /// 0.69 / 0.57 / 0.45 / 0.36 / 0.29 ms at 1-8 rows and cost 0.62 ms at 16.
    static let certifiedRowLimit: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_ROWS"]
        return raw.flatMap(Int.init).map { max(0, min($0, 64)) } ?? 8
    }()

    /// Largest step with temperature-only rows that takes the certified path
    /// (`DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS`). Same M5 Max run, fused race kernels: 0.84 / 0.67 /
    /// 0.72 / 0.65 / 0.66 / 0.63 / 0.63 / 0.62 ms saved at 1-8 rows, about break-even at 16.
    static let certifiedRaceRowLimit: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS"]
        return raw.flatMap(Int.init).map { max(0, min($0, 64)) } ?? 8
    }()

    public var cbv2SupportsCertifiedTokens: Bool { Self.certifiedEnabled }

    public var cbv2CertifiedVocabularySize: Int { lmHead.weight.dim(0) }

    /// The certified head of this model, built from `lm_head` on first use.
    func certifiedHeadIfSupported() -> Inkling2CertifiedHead? {
        guard Self.certifiedEnabled, type(of: lmHead) == Linear.self, lmHead.bias == nil,
            lmHead.weight.dtype == .bfloat16
        else { return nil }
        let cap = configuration.text.finalLogitSoftcap
        return certifiedHead.get({
            try Inkling2CertifiedHead(weight: lmHead.weight) { Inkling2Math.softcap($0, cap) }
        })
    }

    /// Builds the head and compiles every kernel variant it can use for 1 ... 64 rows (decode rows,
    /// verify windows and the drafter's primitives alike), so no request pays the build or a
    /// compile.
    public func cbv2WarmCertifiedTokens() {
        certifiedHeadIfSupported()?.warm()
    }

    /// Placeholder logits when this forward's `CBv2CertifiedTokenRequest` is fulfilled from
    /// `hidden` (`[B, W, K]`: decode steps, `W` 1, and greedy verify windows, one request row per
    /// window position in row-major order); nil when the full product must run. The full product it stands in
    /// for is `softcap(rowProduct(hidden, lm_head))`, so the offer is taken only where `logits`
    /// would use `rowProduct`.
    func certifiedLogits(_ hidden: MLXArray) -> MLXArray? {
        guard let request = CBv2CertifiedTokenRequest.current, !request.isFulfilled,
            Inkling2RowExact.active, Inkling2Kernels.active,
            hidden.ndim == 3, hidden.dim(0) * hidden.dim(1) == request.rows,
            request.rows <= Self.certifiedRowLimit, hidden.dtype == .bfloat16,
            !request.greedy.contains(false) || request.rows <= Self.certifiedRaceRowLimit,
            lmHead.weight.dim(1) == hidden.dim(2),
            request.vocabularySize == lmHead.weight.dim(0),
            let head = certifiedHeadIfSupported()
        else { return nil }
        let selection = head.select(
            hidden.dim(1) == 1 ? hidden[0..., 0, 0...] : hidden.reshaped(request.rows, hidden.dim(2)),
            greedy: request.greedy, temperature: request.temperature, noise: request.noise)
        request.fulfill(
            tokens: selection.tokens, nonFinite: selection.nonFinite,
            candidateCounts: selection.candidateCounts)
        return MLXArray.zeros([hidden.dim(0), hidden.dim(1), 1], dtype: .float32)
    }
}
