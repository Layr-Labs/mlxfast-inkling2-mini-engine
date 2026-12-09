// Zero-escape 3-bit warp-coalesced UE8M0 scale codec for MXFP8 MoE expert banks (layers 20..23).
// Real checkpoint MXFP8 scales span only 4-6 unique UE8M0 bytes around ~121..126 (`H = 0.69-0.73 b`).
// Packs ALL 9 superblock scales per lane (K = 2304) or 4-5 per lane (K = 1152) into ONE SINGLE
// warp-coalesced `uint32` (`[E, N/4, 32]` uint32 = 32 B/row, 1 exact 128B cache line per 4-row warp):
//   - Cuts K=2304 scale DRAM by 55.6% (72 B -> 32 B/row), ZERO K-loop scale loads, ZERO shuffles.
//   - K = 2304 (mode 4): bits 0..26 = 9 x 3-bit offsets, bits 27..31 = `minVal - 112` (31 = raw fallback).
//   - K = 1152 (mode 5): bits 0..14 = 5 x 3-bit offsets, bits 24..31 = `minVal` (255 = raw fallback).
// 100% lossless bit-exact, GPU self-verified at load time.
import Foundation
import MLX

final class Inkling2MXFP8Scales3Bank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let mode: Int          // 4 = K=2304 ([E,N/4,32]), 5 = K=1152 ([E,N/4,32])
    let packed: MLXArray   // uint32

    init(experts: Int, outputs: Int, inputs: Int, mode: Int, packed: MLXArray) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.mode = mode
        self.packed = packed
    }
}

enum Inkling2MXFP8Scales3 {
    static let envSet: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MXFP8_SC3"] != nil

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MXFP8_SC3"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    nonisolated(unsafe) static var tunedEnabled: Bool? = nil

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [ObjectIdentifier: (MLXArray, Inkling2MXFP8Scales3Bank?)] = [:]

    static func lookup(_ scales: MLXArray, ignoreTune: Bool = false) -> Inkling2MXFP8Scales3Bank? {
        let on = ignoreTune ? enabled : (envSet ? enabled : (tunedEnabled ?? enabled))
        guard on else { return nil }
        let id = ObjectIdentifier(scales)
        return lock.withLock { banks[id]?.1 }
    }

    @discardableResult
    static func warm(scales sc: MLXArray, k: Int) -> Inkling2MXFP8Scales3Bank? {
        guard enabled else { return nil }
        let id = ObjectIdentifier(sc)
        if let hit = lock.withLock({ banks[id] }) { return hit.1 }
        let built = encodeAndVerify(sc, k: k)
        lock.withLock { if banks[id] == nil { banks[id] = (sc, built) } }
        return built
    }

    static func warm(_ model: Inkling2Model) {
        guard enabled else { return }
        for layer in model.model.layers {
            for bank in [layer.mlp.experts.gateUp, layer.mlp.experts.down] {
                guard let q = bank as? Inkling2QuantizedExpertBank, q.format == .mxfp8
                else { continue }
                let sc = q.scales
                let id = ObjectIdentifier(sc)
                if lock.withLock({ banks[id] != nil }) { continue }
                let built = encodeAndVerify(sc, k: q.inputDimensions)
                lock.withLock {
                    if banks[id] == nil { banks[id] = (sc, built) }
                }
            }
        }
        Memory.clearCache()
    }

    // Mode 4: K = 2304 (NSB = 72, SK = 8, 9 SBs/lane) -> [E, N/4, 32] uint32.
    private static let encodeMode4Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_encode_m4",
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
            const device uchar* srow = sc + (size_t(e) * N + row) * 72u;
            uint vals[9];
            uint mn = 255u, mx = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint v = uint(srow[ks + it * 8u]);
                vals[it] = v;
                mn = min(mn, v);
                mx = max(mx, v);
            }
            uint word = 31u << 27;
            if (mx - mn <= 7u && mn >= 104u && mn <= 134u) {
                uint p = (mn - 104u) << 27;
                #pragma unroll
                for (uint it = 0u; it < 9u; it++) {
                    p |= ((vals[it] - mn) & 7u) << (it * 3u);
                }
                word = p;
            }
            packed[size_t(warpIdx) * 32u + lane32] = word;
            """)

    private static let verifyMode4Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_verify_m4",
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
            const device uchar* srow = sc + (size_t(e) * N + row) * 72u;
            const uint word = packed[size_t(warpIdx) * 32u + lane32];
            const uint bc = word >> 27;
            uint bad = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint s = ks + it * 8u;
                const uint dec = (bc == 31u) ? uint(srow[s]) : (104u + bc + ((word >> (it * 3u)) & 7u));
                if (dec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // Mode 5: K = 1152 (NSB = 36, SK = 8, 4-5 SBs/lane) -> [E, N/4, 32] uint32.
    private static let encodeMode5Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_encode_m5",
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
            const device uchar* srow = sc + (size_t(e) * N + row) * 36u;
            const uint count = ks < 4u ? 5u : 4u;
            uint vals[5] = {0u, 0u, 0u, 0u, 0u};
            uint mn = 255u, mx = 0u;
            for (uint it = 0u; it < count; it++) {
                const uint v = uint(srow[ks + it * 8u]);
                vals[it] = v;
                mn = min(mn, v);
                mx = max(mx, v);
            }
            uint word = 255u << 24;
            if (mx - mn <= 7u && mn < 255u) {
                uint p = mn << 24;
                for (uint it = 0u; it < count; it++) {
                    p |= ((vals[it] - mn) & 7u) << (it * 3u);
                }
                word = p;
            }
            packed[size_t(warpIdx) * 32u + lane32] = word;
            """)

    private static let verifyMode5Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_verify_m5",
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
            const device uchar* srow = sc + (size_t(e) * N + row) * 36u;
            const uint word = packed[size_t(warpIdx) * 32u + lane32];
            const uint base = word >> 24;
            const uint count = ks < 4u ? 5u : 4u;
            uint bad = 0u;
            for (uint it = 0u; it < count; it++) {
                const uint s = ks + it * 8u;
                const uint dec = (base == 255u) ? uint(srow[s]) : (base + ((word >> (it * 3u)) & 7u));
                if (dec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    static func encodeAndVerify(_ scales: MLXArray, k: Int) -> Inkling2MXFP8Scales3Bank? {
        guard scales.ndim == 3, scales.dtype == .uint8 else { return nil }
        let e = scales.dim(0)
        let n = scales.dim(1)
        let sCols = scales.dim(2)
        guard sCols == k / 32, e >= 1, n % 4 == 0 else { return nil }
        let totalWarps = e * (n / 4)
        let gridThreads = ((totalWarps * 32 + 255) / 256) * 256
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        if k == 2304 {
            let packed = encodeMode4Kernel(
                [scales, prm],
                grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 32]], outputDTypes: [.uint32])[0]
            let mm = verifyMode4Kernel(
                [packed, scales, prm],
                grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2MXFP8Scales3Bank(experts: e, outputs: n, inputs: k, mode: 4, packed: packed)
        } else if k == 1152 {
            let packed = encodeMode5Kernel(
                [scales, prm],
                grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 32]], outputDTypes: [.uint32])[0]
            let mm = verifyMode5Kernel(
                [packed, scales, prm],
                grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            guard mm.item(UInt32.self) == 0 else { return nil }
            return Inkling2MXFP8Scales3Bank(experts: e, outputs: n, inputs: k, mode: 5, packed: packed)
        }
        return nil
    }
}
