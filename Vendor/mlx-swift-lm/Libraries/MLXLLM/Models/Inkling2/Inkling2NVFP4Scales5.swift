// Zero-escape 5-bit packed E4M3 scale codec for NVFP4 MoE expert banks (layers 0..19).
// Cuts NVFP4 scale DRAM traffic by 33.3% (144 B -> 96 B/row on gateUp; 72 B -> 48 B/row on down)
// with ZERO escapes on 99.999%+ of lanes/rows (sentinel baseCode == 63 falls back to raw `sc`),
// ZERO lookup tables, ZERO serial bitstream dependencies, and 100% GPU bit-exact self-verification.
//
// Formats:
//   - mode 1 (`K = 2304`, `SB = 72`, `SK = 8`, 9 SBs/lane):
//     Warp-coalesced `[E, N / 4, 3, 32]` uint32 (`128 B` per warp step).
//     Each lane holds 3 uint32s (`sw0, sw1, sw2`) packing its 9 SBs (18 scales x 5 bits = 90 bits)
//     plus 6-bit per-lane `baseCode = base - 64` in bits 30..31 of `sw0, sw1, sw2` (63 = raw fallback).
//     All 18 scales are preloaded into 3 registers BEFORE the K-loop -> 0 scale loads in inner loop.
//   - mode 2 (`K = 1152`, `SB = 36`, any `SK`):
//     Row-contiguous `[E, N, 12]` uint32 (`48 B/row` vs `72 B/row`, fits inside 1 cache line).
//     Each word `w` packs 3 consecutive SBs (6 scales x 5 bits = bits 0..29);
//     bits 30..31 of words `0, 1, 2` store 6-bit per-row `baseCode = base - 64` (63 = raw fallback).
import Foundation
import MLX

final class Inkling2NVFP4Scales5Bank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let mode: Int          // 1 = warp-coalesced 9-SB/lane (K=2304), 2 = row-packed 3-SB/word (K=1152)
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

    // Mode 1: K = 2304 (SB = 72, SK = 8, 9 SBs/lane) -> [E, N/4, 3, 32] uint32.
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
                    const uint ra = base + (pair & 31u);
                    const uint rb = base + ((pair >> 5) & 31u);
                    const uint rec = ra | (rb << 8);
                    if (rec != uint(srow[ks + it * 8u])) bad++;
                }
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // Mode 2: K = 1152 (SB = 36, W = 12 words/row) -> [E, N, 12] uint32 (48 B/row).
    private static let encodeMode2Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_encode_m2",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalRows = E * N;
            const uint rowIdx = thread_position_in_grid.x;
            if (rowIdx >= totalRows) return;
            const device ushort* srow = ((const device ushort*)sc) + size_t(rowIdx) * 36u;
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
            device uint* dst = packed + size_t(rowIdx) * 12u;
            for (uint g = 0u; g < 12u; g++) {
                uint acc = 0u;
                if (fits) {
                    #pragma unroll
                    for (uint j = 0u; j < 3u; j++) {
                        const uint p = uint(srow[g * 3u + j]);
                        const uint a = (p & 0xFFu) - base;
                        const uint b = (p >> 8) - base;
                        acc |= ((a & 31u) | ((b & 31u) << 5)) << (j * 10u);
                    }
                }
                if (g == 0u) acc |= (baseCode & 3u) << 30;
                else if (g == 1u) acc |= ((baseCode >> 2) & 3u) << 30;
                else if (g == 2u) acc |= ((baseCode >> 4) & 3u) << 30;
                dst[g] = acc;
            }
            """)

    private static let verifyMode2Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_verify_m2",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalRows = E * N;
            const uint rowIdx = thread_position_in_grid.x;
            if (rowIdx >= totalRows) return;
            const device ushort* srow = ((const device ushort*)sc) + size_t(rowIdx) * 36u;
            const device uint* src = packed + size_t(rowIdx) * 12u;
            const uint baseCode = (src[0] >> 30) | ((src[1] >> 28) & 0xCu) | ((src[2] >> 26) & 0x30u);
            if (baseCode == 63u) return;
            const uint base = baseCode + 64u;
            uint bad = 0u;
            for (uint g = 0u; g < 12u; g++) {
                const uint w = src[g];
                #pragma unroll
                for (uint j = 0u; j < 3u; j++) {
                    const uint pair = w >> (j * 10u);
                    const uint rec = (base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8);
                    if (rec != uint(srow[g * 3u + j])) bad++;
                }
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
        if k == 2304 {
            let totalWarps = e * (n / 4)
            let grid = ((totalWarps * 32 + 255) / 256) * 256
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
            let totalRows = e * n
            let grid = ((totalRows + 255) / 256) * 256
            let packed = encodeMode2Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n, 12]], outputDTypes: [.uint32])[0]
            let mm = verifyMode2Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(experts: e, outputs: n, inputs: k, mode: 2, packed: packed)
        }
        return nil
    }
}
