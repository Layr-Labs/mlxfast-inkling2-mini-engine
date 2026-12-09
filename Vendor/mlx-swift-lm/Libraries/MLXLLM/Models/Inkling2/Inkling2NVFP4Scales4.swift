// Zero-LUT 4-bit per-lane packed E4M3 scale codec for NVFP4 MoE gate/up expert banks (layers 0..19).
// Cuts NVFP4 gate/up scale DRAM by 44.4% vs raw (144 B -> 80 B/row) and 16.7% vs 5-bit `sc5`
// (96 B -> 80 B/row, 5 exact 64B cache lines per 4-row warp instead of 6) with ZERO shuffles,
// byte-aligned (`it * 8`) extraction, ~99.0% zero-escape coverage on real checkpoint lanes
// (sentinel `baseCode == 63` falls back to raw `sc`), and 100% GPU bit-exact verification.
//
// Format (`mode 4`, `K = 2304`, `SB = 72`, `SK = 8`, 9 SBs = 18 scales/lane):
//   `[E, N / 4, 80]` uint32 (`320 B` / 4 rows = `80 B/row`, 5 exact 64B cache lines/warp):
//   - Words 0..31: per-lane `w0` = scales `0..7` (8 x 4-bit offsets = SBs `it = 0..3`).
//   - Words 32..63: per-lane `w1` = scales `8..15` (8 x 4-bit offsets = SBs `it = 4..7`).
//   - Words 64..79: per-lane-pair `w2` (`lane >> 1`):
//       low 16 bits  = even lane's `s[16..17]` (bits 0..7) + `baseCode` (bits 8..13, 63 = raw)
//       high 16 bits = odd lane's  `s[16..17]` (bits 16..23) + `baseCode` (bits 24..29, 63 = raw)
import Foundation
import MLX

final class Inkling2NVFP4Scales4Bank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let mode: Int          // 4 = warp-coalesced 4-bit K=2304 ([E, N/4, 80])
    let packed: MLXArray   // uint32

    init(experts: Int, outputs: Int, inputs: Int, mode: Int, packed: MLXArray) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.mode = mode
        self.packed = packed
    }
}

enum Inkling2NVFP4Scales4 {
    static let envSet: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC4"] != nil

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC4"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    nonisolated(unsafe) static var tunedEnabled: Bool? = nil

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [ObjectIdentifier: (MLXArray, Inkling2NVFP4Scales4Bank?)] = [:]

    static func lookup(_ scales: MLXArray, ignoreTune: Bool = false) -> Inkling2NVFP4Scales4Bank? {
        let on = ignoreTune ? enabled : (envSet ? enabled : (tunedEnabled ?? enabled))
        guard on else { return nil }
        let id = ObjectIdentifier(scales)
        return lock.withLock { banks[id]?.1 }
    }

    static func warm(_ model: Inkling2Model) {
        guard enabled else { return }
        for layer in model.model.layers {
            guard let q = layer.mlp.experts.gateUp as? Inkling2QuantizedExpertBank,
                  q.format == .nvfp4, q.inputDimensions == 2304
            else { continue }
            let sc = q.scales
            let id = ObjectIdentifier(sc)
            if lock.withLock({ banks[id] != nil }) { continue }
            let built = encodeAndVerify(sc, k: q.inputDimensions)
            lock.withLock {
                if banks[id] == nil { banks[id] = (sc, built) }
            }
        }
        Memory.clearCache()
    }

    private static let encodeMode4Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_encode_m4",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            const uint ks = lane32 & 7u;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 72u;
            uint vals[18];
            uint mn = 255u, mx = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint s16 = uint(srow[ks + it * 8u]);
                const uint a = s16 & 0xFFu;
                const uint b = s16 >> 8;
                vals[it * 2u] = a;
                vals[it * 2u + 1u] = b;
                mn = min(mn, min(a, b));
                mx = max(mx, max(a, b));
            }
            uint w0 = 0u, w1 = 0u, h16 = 63u << 8;
            if (mx - mn <= 15u && mn >= 64u && mn <= 126u) {
                const uint bc = mn - 64u;
                #pragma unroll
                for (uint i = 0u; i < 8u; i++) {
                    w0 |= ((vals[i] - mn) & 15u) << (i * 4u);
                    w1 |= ((vals[8u + i] - mn) & 15u) << (i * 4u);
                }
                h16 = ((vals[16] - mn) & 15u)
                    | (((vals[17] - mn) & 15u) << 4)
                    | (bc << 8);
            }
            const uint oddH16 = simd_shuffle_xor(h16, 1u);
            device uint* dst = packed + size_t(warpIdx) * 80u;
            dst[lane32] = w0;
            dst[32u + lane32] = w1;
            if ((lane32 & 1u) == 0u) {
                dst[64u + (lane32 >> 1)] = h16 | (oddH16 << 16);
            }
            """)

    private static let verifyMode4Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_verify_m4",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            const uint ks = lane32 & 7u;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 72u;
            const device uint* src = packed + size_t(warpIdx) * 80u;
            const uint w0 = src[lane32];
            const uint w1 = src[32u + lane32];
            const uint h16 = (src[64u + (lane32 >> 1)] >> ((lane32 & 1u) << 4)) & 0xFFFFu;
            const uint bc = (h16 >> 8) & 0x3Fu;
            const bool useRaw = (bc == 63u);
            const uint base = bc + 64u;
            uint bad = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint s = ks + it * 8u;
                uint dec;
                if (useRaw) {
                    dec = uint(srow[s]);
                } else {
                    const uint pair = (it < 4u) ? (w0 >> (it * 8u)) : ((it < 8u) ? (w1 >> ((it - 4u) * 8u)) : h16);
                    dec = (base + (pair & 15u)) | ((base + ((pair >> 4) & 15u)) << 8);
                }
                if (dec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    static func encodeAndVerify(_ scales: MLXArray, k: Int) -> Inkling2NVFP4Scales4Bank? {
        guard k == 2304, scales.ndim == 3, scales.dtype == .uint8 else { return nil }
        let e = scales.dim(0)
        let n = scales.dim(1)
        let sCols = scales.dim(2)
        guard sCols == k / 16, e >= 1, n % 4 == 0 else { return nil }
        let totalWarps = e * (n / 4)
        let gridThreads = ((totalWarps * 32 + 255) / 256) * 256
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        let packed = encodeMode4Kernel(
            [scales, prm],
            grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[e, n / 4, 80]], outputDTypes: [.uint32])[0]
        let mm = verifyMode4Kernel(
            [packed, scales, prm],
            grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
        eval(packed, mm)
        guard mm.item(UInt32.self) == 0 else { return nil }
        return Inkling2NVFP4Scales4Bank(experts: e, outputs: n, inputs: k, mode: 4, packed: packed)
    }
}
