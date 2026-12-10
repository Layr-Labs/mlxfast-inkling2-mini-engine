// Zero-escape packed scale codecs for MoE expert banks:
//   - NVFP4 (layers 0..19): 5-bit packed E4M3 scales (-33.3% scale DRAM, 0 K-loop loads).
//     mode 1 (K=2304): [E, N/4, 3, 32] uint32 (96 B/row); mode 3 (K=1152): [E, N/4, 48] uint32 (48 B/row).
//   - NVFP4 SC4: 4-bit packed E4M3 scales (-16.7% scale DRAM vs SC5).
//     mode 2 (K=2304): [E, N/4, 80] uint32 (80 B/row, per-lane base).
//     mode 6 (K=1152 down): [E, N/4, 40] uint32 (40 B/row, per-row base; [36] = 4x 6-bit row bases,
//     [37..39] = 0; 0 simd_shuffle in the K-loop preload). Adopted when all rows fit; otherwise an
//     all-fit SC5 (mode 3) bank is kept, and SC4 with overflow is used only when SC5 overflows too.
//   - MXFP8 (layers 20..23): 3-bit packed E8M0 exponent scales (-55.6% scale DRAM, 0 K-loop loads).
//     mode 4 (K=2304): [E, N/4, 32] uint32 (32 B/row, 2 cache lines/warp, per-row base in bits 27..30).
//     mode 5 (K=1152): [E, N/4, 32] uint16 (16 B/row, 1 cache line/warp, per-row base in bits 12..15 of sub 4,5).
// All codecs are 100% lossless, GPU bit-exact verified (mismatches == 0), with sentinel raw fallback.
import Foundation
import MLX

final class Inkling2NVFP4Scales5Bank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let mode: Int          // 1/3 = NVFP4 5-bit, 2/6 = NVFP4 4-bit (K=2304/1152), 4/5 = MXFP8 3-bit
    let packed: MLXArray   // uint32 (modes 1, 2, 3, 4, 6) or uint16 (mode 5)
    let allFit: Bool       // true when 0 rows overflowed to raw fallback (verified on GPU)

    init(
        experts: Int, outputs: Int, inputs: Int, mode: Int, packed: MLXArray, allFit: Bool = false
    ) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.mode = mode
        self.packed = packed
        self.allFit = allFit
    }

    /// MXFP8 3-bit banks (modes 4/5). NVFP4 modes are 1, 2, 3 and 6.
    var isMxfp8: Bool { mode == 4 || mode == 5 }
}

enum Inkling2NVFP4Scales5 {
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC5"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    static let sc4Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC4"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    static let mxSc3Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MXFP8_SC3"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Same-process A/B override for the K = 1152 NVFP4 SC4 down codec (mode 6; tests/ABBA).
    /// `nil` follows `sc4Enabled` (default on). Banks are cached per setting, so `warm` and the
    /// forward pass must run under the same value (or call `clearCacheForTesting()`).
    @TaskLocal static var sc4DownOverride: Bool? = nil
    static var sc4DownActive: Bool { sc4DownOverride ?? sc4Enabled }

    private struct CacheKey: Hashable {
        let id: ObjectIdentifier
        let sc4Down: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [CacheKey: (MLXArray, Inkling2NVFP4Scales5Bank?)] = [:]

    /// Only K = 1152 NVFP4 banks depend on `sc4DownActive`; every other bank is keyed `true`.
    private static func cacheKey(_ scales: MLXArray, k: Int, format: Inkling2ExpertFormat) -> CacheKey {
        CacheKey(id: ObjectIdentifier(scales), sc4Down: (format == .nvfp4 && k == 1152) ? sc4DownActive : true)
    }

    static func lookup(_ scales: MLXArray) -> Inkling2NVFP4Scales5Bank? {
        guard enabled || mxSc3Enabled else { return nil }
        let id = ObjectIdentifier(scales)
        let sc4Down = sc4DownActive
        let bank: Inkling2NVFP4Scales5Bank? = lock.withLock {
            if let hit = banks[CacheKey(id: id, sc4Down: sc4Down)]?.1 { return hit }
            // SC4-down off: banks that do not depend on it are stored under `true`.
            if !sc4Down, let other = banks[CacheKey(id: id, sc4Down: true)]?.1,
                other.isMxfp8 || other.inputs != 1152
            {
                return other
            }
            return nil
        }
        guard let bank else { return nil }
        return (bank.isMxfp8 ? mxSc3Enabled : enabled) ? bank : nil
    }

    /// Drops every cached packed bank (tests switching `sc4DownOverride` on the same scales).
    static func clearCacheForTesting() {
        lock.withLock { banks.removeAll() }
    }

    static func lookupNVFP4(_ scales: MLXArray, k: Int? = nil) -> Inkling2NVFP4Scales5Bank? {
        guard enabled, let bank = lookup(scales), !bank.isMxfp8 else { return nil }
        guard k == nil || bank.inputs == k else { return nil }
        let modeMatchesK =
            ((bank.mode == 1 || bank.mode == 2) && bank.inputs == 2304)
            || ((bank.mode == 3 || bank.mode == 6) && bank.inputs == 1152)
        return modeMatchesK ? bank : nil
    }

    static func lookupMXFP8(_ scales: MLXArray, k: Int? = nil) -> Inkling2NVFP4Scales5Bank? {
        guard mxSc3Enabled, let bank = lookup(scales), bank.isMxfp8 else { return nil }
        return (k == nil || bank.inputs == k) ? bank : nil
    }

    static func lookup(
        _ scales: MLXArray, format: Inkling2ExpertFormat, k: Int
    ) -> Inkling2NVFP4Scales5Bank? {
        switch format {
        case .nvfp4:
            return lookupNVFP4(scales, k: k)
        case .mxfp8:
            guard let b = lookupMXFP8(scales, k: k) else { return nil }
            return ((b.mode == 4 && k == 2304) || (b.mode == 5 && k == 1152)) ? b : nil
        case .dense:
            return nil
        }
    }

    static func lookup(_ bank: Inkling2QuantizedExpertBank) -> Inkling2NVFP4Scales5Bank? {
        lookup(bank.scales, format: bank.format, k: bank.inputDimensions)
    }

    /// Encodes, verifies and registers one bank's scales outside `warm(_:)`
    /// (expert-kernel tests and benchmarks on synthetic banks).
    @discardableResult
    static func warm(
        scales sc: MLXArray, k: Int, format: Inkling2ExpertFormat = .nvfp4
    ) -> Inkling2NVFP4Scales5Bank? {
        guard (format == .mxfp8 ? mxSc3Enabled : enabled) else { return nil }
        let key = cacheKey(sc, k: k, format: format)
        if let hit = lock.withLock({ banks[key] }) { return hit.1 }
        let built = encodeAndVerify(sc, k: k, format: format, allowSC4Down: key.sc4Down)
        lock.withLock { if banks[key] == nil { banks[key] = (sc, built) } }
        return built
    }

    static func warm(_ model: Inkling2Model) {
        guard enabled || mxSc3Enabled else { return }
        let logEnabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_NVFP4_SC5_LOG"] == "1"
        let t0 = logEnabled ? CFAbsoluteTimeGetCurrent() : 0
        var builtCount = 0
        var totalRaw = 0
        var totalPack = 0
        for (li, layer) in model.model.layers.enumerated() {
            for (bi, bank) in [layer.mlp.experts.gateUp, layer.mlp.experts.down].enumerated() {
                guard let q = bank as? Inkling2QuantizedExpertBank,
                    (q.format == .nvfp4 && enabled) || (q.format == .mxfp8 && mxSc3Enabled)
                else { continue }
                let sc = q.scales
                let key = cacheKey(sc, k: q.inputDimensions, format: q.format)
                if lock.withLock({ banks[key] != nil }) { continue }
                let built = encodeAndVerify(
                    sc, k: q.inputDimensions, format: q.format, allowSC4Down: key.sc4Down)
                lock.withLock {
                    if banks[key] == nil { banks[key] = (sc, built) }
                }
                if let built {
                    builtCount += 1
                    totalRaw += sc.nbytes
                    totalPack += built.packed.nbytes
                    if logEnabled && (li < 2 || q.format == .mxfp8) {
                        let name = bi == 0 ? "gateUp" : "down"
                        let msg = String(format: "[ExpertSc] L%02d %@ mode=%d allFit=%d %d->%d B ok\n",
                            li, name, built.mode, built.allFit ? 1 : 0, sc.nbytes, built.packed.nbytes)
                        FileHandle.standardError.write(Data(msg.utf8))
                    }
                } else if logEnabled {
                    let name = bi == 0 ? "gateUp" : "down"
                    let msg = "[ExpertSc] L\(li) \(name) FAILED\n"
                    FileHandle.standardError.write(Data(msg.utf8))
                }
            }
        }
        Memory.clearCache()
        if builtCount > 0 {
            Inkling2MoEPrefill.warm(model)
        }
        if logEnabled {
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let msg = String(format: "[ExpertSc] warmed %d banks %.1f->%.1f MB (%.1f%%) in %.1f ms\n",
                builtCount, Double(totalRaw) / 1e6, Double(totalPack) / 1e6,
                totalRaw > 0 ? Double(totalPack) * 100.0 / Double(totalRaw) : 0.0, ms)
            FileHandle.standardError.write(Data(msg.utf8))
        }
    }

    // Mode 2: NVFP4 4-bit K = 2304 (SB = 72, SK = 8, 9 SBs/lane) -> [E, N/4, 80] uint32 (80 B/row, -16.7% vs SC5).
    private static let encodeMode2Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_encode_m2",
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
            if (mx - mn <= 15u && mn >= 64u && mx < 127u && mn <= 126u) {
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

    private static let verifyMode2Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_verify_m2",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["stats"],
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
            uint rowOvf = (bc == 63u) ? 1u : 0u;
            rowOvf |= simd_shuffle_xor(rowOvf, 1u);
            rowOvf |= simd_shuffle_xor(rowOvf, 2u);
            rowOvf |= simd_shuffle_xor(rowOvf, 4u);
            if (ks == 0u && rowOvf != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
            }
            if (bc == 63u) {
                return;
            }
            const uint base = bc + 64u;
            uint bad = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint s = ks + it * 8u;
                const uint pair = (it < 4u) ? (w0 >> (it * 8u)) : ((it < 8u) ? (w1 >> ((it - 4u) * 8u)) : h16);
                const uint dec = (base + (pair & 15u)) | ((base + ((pair >> 4) & 15u)) << 8);
                if (dec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)stats, bad, memory_order_relaxed);
            }
            """)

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
            const bool fits = (mn >= 64u) && (mx < 127u) && (mx - mn <= 31u) && (mn - 64u < 63u);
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
            if (baseCode == 63u) {
                atomic_fetch_add_explicit((device atomic_uint*)(mismatches + 1), 1u, memory_order_relaxed);
                return;
            }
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
            const bool fits = (mn >= 64u) && (mx < 127u) && (mx - mn <= 31u) && (mn - 64u < 63u);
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
            if (baseCode == 63u) {
                if (sub == 0u) atomic_fetch_add_explicit((device atomic_uint*)(mismatches + 1), 1u, memory_order_relaxed);
                return;
            }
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

    // Mode 6 (SC4 down): K = 1152 (SB = 36, SK = 8) -> [E, N/4, 40] uint32 (40 B/row), per-row base.
    //   [0..31]  w0 = it 0..3 byte-aligned nibble pairs of each lane,
    //   [32 + r] byte `sub` = it 4 nibble pair of row r, lane sub < 4,
    //   [36]     byte r = 6-bit baseCode of row r (63 = raw fallback), [37..39] = 0.
    private static let encodeMode6Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_encode_m6",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
const uint E = prm[0], N = prm[1], totalWarps = E * (N >> 2);
const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane32 = gtid & 31u;
if (warpIdx >= totalWarps) return;
const uint tilesPerE = N >> 2, e = warpIdx / tilesPerE, rInTile = lane32 >> 3, sub = lane32 & 7u;
const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 36u;
uint vals[10];
uint mn = 255u, mx = 0u;
#pragma unroll
for (uint it = 0u; it < 5u; it++) {
    if (it < 4u || sub < 4u) {
        const uint p = uint(srow[sub + it * 8u]);
        const uint a = p & 0xFFu, b = p >> 8;
        vals[it * 2u + 0u] = a;
        vals[it * 2u + 1u] = b;
        mn = min(mn, min(a, b));
        mx = max(mx, max(a, b));
    } else {
        vals[it * 2u + 0u] = 0u;
        vals[it * 2u + 1u] = 0u;
    }
}
mn = min(mn, simd_shuffle_xor(mn, 1u)); mn = min(mn, simd_shuffle_xor(mn, 2u)); mn = min(mn, simd_shuffle_xor(mn, 4u));
mx = max(mx, simd_shuffle_xor(mx, 1u)); mx = max(mx, simd_shuffle_xor(mx, 2u)); mx = max(mx, simd_shuffle_xor(mx, 4u));
const bool fits = (mn >= 64u) && (mx < 127u) && (mx - mn <= 15u) && (mn - 64u < 63u);
const uint baseCode = fits ? (mn - 64u) : 63u;
const uint base = fits ? mn : 0u;
uint w0 = 0u, p4 = 0u;
if (fits) {
    #pragma unroll
    for (uint it = 0u; it < 4u; it++) {
        w0 |= ((vals[it * 2u] - base) | ((vals[it * 2u + 1u] - base) << 4)) << (it * 8u);
    }
    if (sub < 4u) p4 = ((vals[8] - base) | ((vals[9] - base) << 4)) << (sub * 8u);
}
p4 |= simd_shuffle_xor(p4, 1u);
p4 |= simd_shuffle_xor(p4, 2u);
const uint b0 = simd_shuffle(baseCode, ushort(0)), b1 = simd_shuffle(baseCode, ushort(8));
const uint b2 = simd_shuffle(baseCode, ushort(16)), b3 = simd_shuffle(baseCode, ushort(24));
device uint* dst = packed + size_t(warpIdx) * 40u;
dst[lane32] = w0;
if (sub == 0u) dst[32u + rInTile] = p4;
if (lane32 == 0u) dst[36u] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
else if (lane32 < 4u) dst[36u + lane32] = 0u;
""")

    // stats[0] = mismatches, stats[1] = overflow rows.
    private static let verifyMode6Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_verify_m6",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["stats"],
        source: """
const uint E = prm[0], N = prm[1], totalWarps = E * (N >> 2);
const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane32 = gtid & 31u;
if (warpIdx >= totalWarps) return;
const uint tilesPerE = N >> 2, e = warpIdx / tilesPerE, rInTile = lane32 >> 3, sub = lane32 & 7u;
const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 36u;
const device uint* tile = packed + size_t(warpIdx) * 40u;
const uint w0 = tile[lane32];
const uint sw1 = (sub < 4u) ? ((tile[32u + rInTile] >> (sub << 3)) & 0xFFu) : 0u;
const uint baseCode = (tile[36u] >> (rInTile << 3)) & 0x3Fu;
if (baseCode == 63u) {
    if (sub == 0u) atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
    return;
}
const uint base = baseCode + 64u;
uint bad = 0u;
#pragma unroll
for (uint it = 0u; it < 5u; it++) {
    const uint s = sub + it * 8u;
    if (s >= 36u) break;
    const uint pair = (it < 4u) ? (w0 >> (it * 8u)) : sw1;
    const uint rec = (base + (pair & 15u)) | ((base + ((pair >> 4) & 15u)) << 8);
    if (rec != uint(srow[s])) bad++;
}
if (bad != 0u) atomic_fetch_add_explicit((device atomic_uint*)stats, bad, memory_order_relaxed);
""")

    // Modes 4 & 5: MXFP8 3-bit E8M0 scales (K=2304 -> [E,N/4,32] u32; K=1152 -> [E,N/4,32] u16).
    private static let encodeMxSc3Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_encode",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
const uint E = prm[0], N = prm[1], totalWarps = E * (N >> 2);
const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane32 = gtid & 31u;
if (warpIdx >= totalWarps) return;
const uint tilesPerE = N >> 2, e = warpIdx / tilesPerE, sub = lane32 & 7u;
const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
constexpr uint SB = (MODE == 4) ? 72u : 36u, IT = (MODE == 4) ? 9u : 5u;
const device uchar* srow = sc + (size_t(e) * N + row) * SB;
uint mn = 255u, mx = 0u, vals[IT];
#pragma unroll
for (uint it = 0u; it < IT; it++) {
    const uint s = sub + it * 8u;
    if (MODE == 4 || s < SB) { const uint v = uint(srow[s]); vals[it] = v; mn = min(mn, v); mx = max(mx, v); }
    else vals[it] = 0u;
}
mn = min(mn, simd_shuffle_xor(mn, 1u)); mn = min(mn, simd_shuffle_xor(mn, 2u)); mn = min(mn, simd_shuffle_xor(mn, 4u));
mx = max(mx, simd_shuffle_xor(mx, 1u)); mx = max(mx, simd_shuffle_xor(mx, 2u)); mx = max(mx, simd_shuffle_xor(mx, 4u));
const bool fits = (mx - mn <= 7u) && (mn < 255u);
const uint base = fits ? mn : 255u;
uint w = 0u;
if (fits) {
    #pragma unroll
    for (uint it = 0u; it < IT; it++) {
        if (MODE == 4 || sub + it * 8u < SB) w |= ((vals[it] - base) & 7u) << (it * 3u);
    }
}
if constexpr (MODE == 4) {
    w |= ((sub & 1u) ? ((base >> 4) & 0xFu) : (base & 0xFu)) << 27;
    packed[size_t(warpIdx) * 32u + lane32] = w;
} else {
    if (sub == 4u) w |= (base & 0xFu) << 12;
    else if (sub == 5u) w |= ((base >> 4) & 0xFu) << 12;
    packed[size_t(warpIdx) * 32u + lane32] = ushort(w);
}
""")

    private static let verifyMxSc3Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_verify",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["stats"],
        source: """
const uint E = prm[0], N = prm[1], totalWarps = E * (N >> 2);
const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane32 = gtid & 31u;
if (warpIdx >= totalWarps) return;
const uint tilesPerE = N >> 2, e = warpIdx / tilesPerE, rInTile = lane32 >> 3, sub = lane32 & 7u;
const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
constexpr uint SB = (MODE == 4) ? 72u : 36u, IT = (MODE == 4) ? 9u : 5u;
const device uchar* srow = sc + (size_t(e) * N + row) * SB;
const uint w = uint(packed[size_t(warpIdx) * 32u + lane32]);
uint base;
if constexpr (MODE == 4) {
    const uint nib = (w >> 27) & 0xFu, other = simd_shuffle_xor(nib, 1u);
    base = (sub & 1u) ? (other | (nib << 4)) : (nib | (other << 4));
} else {
    const uint nib = w >> 12;
    base = simd_shuffle(nib, ushort((rInTile << 3) | 4u)) | (simd_shuffle(nib, ushort((rInTile << 3) | 5u)) << 4);
}
if (base == 255u) {
    if (sub == 0u) atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
    return;
}
uint bad = 0u, sw = w;
#pragma unroll
for (uint it = 0u; it < IT; it++, sw >>= 3) {
    const uint s = sub + it * 8u;
    if ((MODE == 4 || s < SB) && (base + (sw & 7u)) != uint(srow[s])) bad++;
}
if (bad != 0u) atomic_fetch_add_explicit((device atomic_uint*)stats, bad, memory_order_relaxed);
""")

    static func encodeAndVerify(
        _ scales: MLXArray, k: Int, format: Inkling2ExpertFormat = .nvfp4
    ) -> Inkling2NVFP4Scales5Bank? {
        encodeAndVerify(scales, k: k, format: format, allowSC4Down: sc4DownActive)
    }

    /// `allowSC4Down` enables the K = 1152 SC4 codec (mode 6). Selection keeps the all-fit
    /// hierarchy: all-fit SC4 > all-fit SC5 > SC4 with <= 1/32 overflow rows > SC5 with overflow.
    static func encodeAndVerify(
        _ scales: MLXArray, k: Int, format: Inkling2ExpertFormat, allowSC4Down: Bool
    ) -> Inkling2NVFP4Scales5Bank? {
        guard scales.ndim == 3, scales.dtype == .uint8 else { return nil }
        let (e, n, sCount) = (scales.dim(0), scales.dim(1), scales.dim(2))
        guard e >= 8, n % 4 == 0 else { return nil }
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        let grid = ((e * (n / 4) * 32 + 255) / 256) * 256
        if format == .mxfp8 {
            guard sCount == k / 32, k == 2304 || k == 1152 else { return nil }
            let mode = k == 2304 ? 4 : 5
            let dt: DType = mode == 4 ? .uint32 : .uint16
            let packed = encodeMxSc3Kernel(
                [scales, prm], template: [("MODE", mode)],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 32]], outputDTypes: [dt])[0]
            let stats = verifyMxSc3Kernel(
                [packed, scales, prm], template: [("MODE", mode)],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, stats)
            let st = stats.asArray(UInt32.self)
            guard st[0] == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(
                experts: e, outputs: n, inputs: k, mode: mode, packed: packed, allFit: st[1] == 0)
        }
        guard sCount == k / 16 else { return nil }
        if k == 2304 {
            if sc4Enabled {
                let p4 = encodeMode2Kernel(
                    [scales, prm],
                    grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[e, n / 4, 80]], outputDTypes: [.uint32])[0]
                let st4 = verifyMode2Kernel(
                    [p4, scales, prm],
                    grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(p4, st4)
                let arr = st4.asArray(UInt32.self)
                let totalRows = UInt64(e) * UInt64(n)
                if arr[0] == 0 && UInt64(arr[1]) * 32 <= totalRows {
                    return Inkling2NVFP4Scales5Bank(
                        experts: e, outputs: n, inputs: k, mode: 2, packed: p4, allFit: arr[1] == 0)
                }
            }
            let packed = encodeMode1Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 3, 32]], outputDTypes: [.uint32])[0]
            let mm = verifyMode1Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            let st1 = mm.asArray(UInt32.self)
            guard st1[0] == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(
                experts: e, outputs: n, inputs: k, mode: 1, packed: packed, allFit: st1[1] == 0)
        } else if k == 1152 {
            var sc4Fallback: Inkling2NVFP4Scales5Bank? = nil
            if allowSC4Down {
                let p6 = encodeMode6Kernel(
                    [scales, prm],
                    grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[e, n / 4, 40]], outputDTypes: [.uint32])[0]
                let st6 = verifyMode6Kernel(
                    [p6, scales, prm],
                    grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(p6, st6)
                let arr = st6.asArray(UInt32.self)
                if arr[0] == 0 && arr[1] == 0 {
                    return Inkling2NVFP4Scales5Bank(
                        experts: e, outputs: n, inputs: k, mode: 6, packed: p6, allFit: true)
                }
                let totalRows = UInt64(e) * UInt64(n)
                if arr[0] == 0 && UInt64(arr[1]) * 32 <= totalRows {
                    sc4Fallback = Inkling2NVFP4Scales5Bank(
                        experts: e, outputs: n, inputs: k, mode: 6, packed: p6, allFit: false)
                }
            }
            let packed = encodeMode3Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 48]], outputDTypes: [.uint32])[0]
            let mm = verifyMode3Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            let st3 = mm.asArray(UInt32.self)
            guard st3[0] == 0 else { return sc4Fallback }
            // Never trade an all-fit SC5 bank for an SC4 bank with overflow rows.
            if st3[1] == 0 {
                return Inkling2NVFP4Scales5Bank(
                    experts: e, outputs: n, inputs: k, mode: 3, packed: packed, allFit: true)
            }
            return sc4Fallback ?? Inkling2NVFP4Scales5Bank(
                experts: e, outputs: n, inputs: k, mode: 3, packed: packed, allFit: false)
        }
        return nil
    }
}
