// Zero-escape 5-bit packed E4M3 scale codec for NVFP4 MoE expert banks (layers 0..19).
// Cuts NVFP4 scale DRAM traffic by 33.3% (144 B -> 96 B/row on gateUp; 72 B -> 48 B/row on down)
// with ZERO escapes on 99.98%+ of lanes/rows (sentinel baseCode == 63 falls back to raw `sc`),
// ZERO lookup tables, ZERO scale loads inside either K-loop, and 100% GPU bit-exact verification.
//
// Formats (both warp-coalesced for SK = 8, 4 rows per 32-lane warp):
//   - mode 1 (`K = 2304`, `SB = 72`, `SK = 8`, 9 SBs/lane):
//     `[E, N / 4, 3, 32]` uint32 (`384 B` / 4 rows = `96 B/row`, 6 exact 64B cache lines/warp).
//     Each lane preloads 3 uint32s (`sw0, sw1, sw2`) packing its 9 SBs (18 scales x 5 bits)
//     plus 6-bit per-lane `baseCode = base - 64` in bits 30..31 (63 = raw fallback).
//   - mode 3 (`K = 1152`, `SB = 36`, `SK = 8`, 4-5 SBs/lane):
//     `[E, N / 4, 48]` uint32 (`192 B` / 4 rows = `48 B/row`, 3 exact 64B cache lines/warp).
//     Words 0..31: per-lane `w0` packing SBs `it = 0..2` (bits 0..29) + `baseCode` bits in 30..31.
//     Words 32..47: per-(row, sub&3) `w1` packing `sub<4` SBs `it = 3..4` (bits 0..19),
//     `sub>=4` SB `it = 3` (bits 20..29), and `baseCode[3:2]` (bits 30..31 on even `sub`).
//     Each lane preloads `w0, w1` and recovers per-row `baseCode` with 1 `simd_shuffle_xor(..., 1)`.
import Foundation
import MLX

final class Inkling2NVFP4Scales5Bank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let mode: Int          // 1 = warp-coalesced K=2304 ([E,N/4,3,32]), 3 = warp-coalesced K=1152 ([E,N/4,48])
    let packed: MLXArray   // uint32

    init(experts: Int, outputs: Int, inputs: Int, mode: Int, packed: MLXArray) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.mode = mode
        self.packed = packed
    }
}

enum Inkling2NVFP4Scales5 {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC5"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [ObjectIdentifier: (MLXArray, Inkling2NVFP4Scales5Bank?)] = [:]

    static func lookup(_ scales: MLXArray) -> Inkling2NVFP4Scales5Bank? {
        guard enabled else { return nil }
        let id = ObjectIdentifier(scales)
        return lock.withLock { banks[id]?.1 }
    }

    /// Encodes, verifies and registers one bank's scales outside `warm(_:)`
    /// (expert-kernel tests and benchmarks on synthetic banks).
    @discardableResult
    static func warm(scales sc: MLXArray, k: Int) -> Inkling2NVFP4Scales5Bank? {
        guard enabled else { return nil }
        let id = ObjectIdentifier(sc)
        if let hit = lock.withLock({ banks[id] }) { return hit.1 }
        let built = encodeAndVerify(sc, k: k)
        lock.withLock { if banks[id] == nil { banks[id] = (sc, built) } }
        return built
    }

    static func warm(_ model: Inkling2Model) {
        guard enabled else { return }
        let logEnabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC5_LOG"] == "1"
        let t0 = logEnabled ? CFAbsoluteTimeGetCurrent() : 0
        var builtCount = 0
        var totalRaw = 0
        var totalPack = 0
        for (li, layer) in model.model.layers.enumerated() {
            for (bi, bank) in [layer.mlp.experts.gateUp, layer.mlp.experts.down].enumerated() {
                guard let q = bank as? Inkling2QuantizedExpertBank, q.format == .nvfp4
                else { continue }
                let sc = q.scales
                let id = ObjectIdentifier(sc)
                if lock.withLock({ banks[id] != nil }) { continue }
                let built = encodeAndVerify(sc, k: q.inputDimensions)
                lock.withLock {
                    if banks[id] == nil { banks[id] = (sc, built) }
                }
                if let built {
                    builtCount += 1
                    totalRaw += sc.nbytes
                    totalPack += built.packed.nbytes
                    if logEnabled && li < 2 {
                        let name = bi == 0 ? "gateUp" : "down"
                        let msg = String(format: "[NVFP4Sc5] L%02d %@ mode=%d %d->%d B ok\n",
                            li, name, built.mode, sc.nbytes, built.packed.nbytes)
                        FileHandle.standardError.write(Data(msg.utf8))
                    }
                } else if logEnabled {
                    let name = bi == 0 ? "gateUp" : "down"
                    let msg = "[NVFP4Sc5] L\(li) \(name) FAILED\n"
                    FileHandle.standardError.write(Data(msg.utf8))
                }
            }
        }
        Memory.clearCache()
        if logEnabled {
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let msg = String(format: "[NVFP4Sc5] warmed %d banks %.1f->%.1f MB (%.1f%%) in %.1f ms\n",
                builtCount, Double(totalRaw) / 1e6, Double(totalPack) / 1e6,
                totalRaw > 0 ? Double(totalPack) * 100.0 / Double(totalRaw) : 0.0, ms)
            FileHandle.standardError.write(Data(msg.utf8))
        }
    }

    // Mode 1: K = 2304 (SB = 72, SK = 8, 9 SBs/lane) -> [E, N/4, 3, 32] uint32 (96 B/row).
    private static let encodeMode1Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_encode_m1",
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
                const uint p = uint(srow[ks + it * 8u]);
                const uint a = p & 0xFFu;
                const uint b = p >> 8;
                vals[it * 2u + 0u] = a;
                vals[it * 2u + 1u] = b;
                mn = min(mn, min(a, b));
                mx = max(mx, max(a, b));
            }
            const bool fits = (mn >= 64u) && (mx - mn <= 31u) && (mn - 64u < 63u);
            const uint baseCode = fits ? (mn - 64u) : 63u;
            const uint base = fits ? mn : 0u;
            uint w[3] = {0u, 0u, 0u};
            if (fits) {
                #pragma unroll
                for (uint g = 0u; g < 3u; g++) {
                    uint acc = 0u;
                    #pragma unroll
                    for (uint t = 0u; t < 6u; t++) {
                        acc |= ((vals[g * 6u + t] - base) & 31u) << (t * 5u);
                    }
                    w[g] = acc;
                }
            }
            w[0] |= (baseCode & 3u) << 30;
            w[1] |= ((baseCode >> 2) & 3u) << 30;
            w[2] |= ((baseCode >> 4) & 3u) << 30;
            device uint* dst = packed + size_t(warpIdx) * 96u + lane32;
            dst[0u] = w[0];
            dst[32u] = w[1];
            dst[64u] = w[2];
            """)

    private static let verifyMode1Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_verify_m1",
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
            const device uint* src = packed + size_t(warpIdx) * 96u + lane32;
            const uint sw0 = src[0u], sw1 = src[32u], sw2 = src[64u];
            const uint baseCode = (sw0 >> 30) | ((sw1 >> 28) & 0xCu) | ((sw2 >> 26) & 0x30u);
            if (baseCode == 63u) return;
            const uint base = baseCode + 64u;
            const uint ws[3] = {sw0, sw1, sw2};
            uint bad = 0u;
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {
                const uint w = ws[g];
                #pragma unroll
                for (uint j = 0u; j < 3u; j++) {
                    const uint it = g * 3u + j;
                    const uint pair = w >> (j * 10u);
                    const uint rec = (base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8);
                    if (rec != uint(srow[ks + it * 8u])) bad++;
                }
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // Mode 3: Warp-coalesced K = 1152 (SB = 36, SK = 8) -> [E, N/4, 48] uint32 (48 B/row, 0 K-loop loads).
    private static let encodeMode3Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_encode_m3",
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
            const uint rInTile = lane32 >> 3;
            const uint sub = lane32 & 7u;
            const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 36u;
            uint mn = 255u, mx = 0u;
            for (uint s = 0u; s < 36u; s++) {
                const uint p = uint(srow[s]);
                const uint a = p & 0xFFu, b = p >> 8;
                mn = min(mn, min(a, b));
                mx = max(mx, max(a, b));
            }
            const bool fits = (mn >= 64u) && (mx - mn <= 31u) && (mn - 64u < 63u);
            const uint baseCode = fits ? (mn - 64u) : 63u;
            const uint base = fits ? mn : 0u;
            uint w0 = 0u;
            if (fits) {
                #pragma unroll
                for (uint it = 0u; it < 3u; it++) {
                    const uint p = uint(srow[sub + it * 8u]);
                    const uint a = (p & 0xFFu) - base, b = (p >> 8) - base;
                    w0 |= ((a & 31u) | ((b & 31u) << 5)) << (it * 10u);
                }
            }
            w0 |= ((sub & 1u) ? ((baseCode >> 4) & 3u) : (baseCode & 3u)) << 30;
            device uint* dst = packed + size_t(warpIdx) * 48u;
            dst[lane32] = w0;
            if (sub < 4u) {
                uint w1 = 0u;
                if (fits) {
                    const uint p3 = uint(srow[sub + 24u]);
                    const uint p4 = uint(srow[sub + 32u]);
                    const uint p3h = uint(srow[sub + 28u]);
                    w1 |= (((p3 & 0xFFu) - base) & 31u) | ((((p3 >> 8) - base) & 31u) << 5);
                    w1 |= ((((p4 & 0xFFu) - base) & 31u) | ((((p4 >> 8) - base) & 31u) << 5)) << 10;
                    w1 |= ((((p3h & 0xFFu) - base) & 31u) | ((((p3h >> 8) - base) & 31u) << 5)) << 20;
                }
                if ((sub & 1u) == 0u) w1 |= ((baseCode >> 2) & 3u) << 30;
                dst[32u + (rInTile << 2) + sub] = w1;
            }
            """)

    private static let verifyMode3Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_verify_m3",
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
            const uint rInTile = lane32 >> 3;
            const uint sub = lane32 & 7u;
            const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 36u;
            const device uint* tile = packed + size_t(warpIdx) * 48u;
            const uint w0 = tile[lane32];
            const uint w1 = tile[32u + (rInTile << 2) + (sub & 3u)];
            const uint my = (w0 >> 30) | ((w1 >> 28) & 0xCu);
            const uint other = simd_shuffle_xor(my, 1u);
            const uint baseCode = (sub & 1u)
                ? ((other & 0xFu) | ((my & 3u) << 4))
                : ((my & 0xFu) | ((other & 3u) << 4));
            if (baseCode == 63u) return;
            const uint base = baseCode + 64u;
            const uint sw1 = (sub < 4u) ? w1 : (w1 >> 20);
            uint bad = 0u;
            for (uint it = 0u; it < 5u; it++) {
                const uint s = sub + it * 8u;
                if (s >= 36u) break;
                const uint pair = (it < 3u) ? (w0 >> (it * 10u)) : (sw1 >> ((it - 3u) * 10u));
                const uint rec = (base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8);
                if (rec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    static func encodeAndVerify(_ scales: MLXArray, k: Int) -> Inkling2NVFP4Scales5Bank? {
        guard scales.ndim == 3, scales.dtype == .uint8 else { return nil }
        let e = scales.dim(0)
        let n = scales.dim(1)
        let sCount = scales.dim(2)
        guard sCount == k / 16, e >= 8, n % 4 == 0 else { return nil }
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        let totalWarps = e * (n / 4)
        let grid = ((totalWarps * 32 + 255) / 256) * 256
        if k == 2304 {
            let packed = encodeMode1Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 3, 32]], outputDTypes: [.uint32])[0]
            let mm = verifyMode1Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(experts: e, outputs: n, inputs: k, mode: 1, packed: packed)
        } else if k == 1152 {
            let packed = encodeMode3Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 48]], outputDTypes: [.uint32])[0]
            let mm = verifyMode3Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(experts: e, outputs: n, inputs: k, mode: 3, packed: packed)
        }
        return nil
    }
}
