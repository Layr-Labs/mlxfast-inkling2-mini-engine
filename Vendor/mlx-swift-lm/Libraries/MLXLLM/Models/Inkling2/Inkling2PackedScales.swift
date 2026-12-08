// Lossless zero-escape 5-bit per-row packed NVFP4 E4M3 block scales (0-ULP bit-verified on GPU).
// Every 3 superblocks (6 scales) pack into one 32-bit word (10 bits/SB, 30 bits/word):
// 96 B/row for w13 (vs 144 B), 48 B/row for w2 (vs 72 B) -> -33.3% scale DRAM (~117 MB/round)
// with ZERO escape buffers, ZERO offsets, and per-row `0xFF` raw fallback for >31-span outliers.
import Foundation
import MLX

/// Zero-escape 5-bit per-row packed representation of an NVFP4 `[E, N, K/16]` uint8 scale bank.
/// Rows with `max(row) - min(row) <= 31` (16x E4M3 dynamic range, ~100% of real LLM rows) store
/// `rowBase[r] = min(row)` (`<= 127`) and 3 superblocks per `uint32`. Rare outlier rows with
/// `span > 31` store `rowBase[r] = 0xFF` and fall back to reading raw `sc` with 0-ULP exactness.
final class Inkling2PackedScales: @unchecked Sendable {
    /// `[E, N, (K/32 + 2) / 3]` uint32: each uint32 packs 3 superblocks (6 x 5-bit deltas = 30 bits).
    let packed: MLXArray
    /// `[E * N]` uint8: per-row minimum scale code (`<= 127`), or `0xFF` for raw `sc` fallback.
    let rowBase: MLXArray

    /// `DARKBLOOM_INKLING2_PACKED_SCALES=0` disables 5-bit NVFP4 scale packing.
    nonisolated(unsafe) static var enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PACKED_SCALES"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    var byteCount: Int {
        packed.nbytes + rowBase.nbytes
    }

    private init(packed: MLXArray, rowBase: MLXArray) {
        self.packed = packed
        self.rowBase = rowBase
    }

    static let decodeHelper = """

        // Zero-branch decode of superblock `s` (two 5-bit scale deltas packed 3 SBs per uint32).
        // Uses exact multiply-shift for s/3 (exact for all s in 0..8191) to avoid integer division.
        inline uint ink2e_decode_packed5_scale_pair(
            const device uint* psrow, uint base, int s) {
            const uint us = uint(s);
            const uint q = (us * 21846u) >> 16;
            const uint rem = us - q * 3u;
            const uint p10 = (psrow[q] >> (rem * 10u)) & 0x3FFu;
            const uint s0 = base + (p10 & 31u);
            const uint s1 = base + (p10 >> 5);
            return s0 | (s1 << 8);
        }
        """

    private static let packAndVerifyKernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_scales_pack5_verify",
        inputNames: ["scales", "prm"],
        outputNames: ["packed", "rowBase", "bad", "fallback"],
        source: """
            const uint totalRows = prm[0];
            const uint ns = prm[1];
            const uint wordsPerRow = prm[2];
            const uint r = thread_position_in_grid.x;
            if (r >= totalRows) {
                return;
            }
            const uint nsb = ns >> 1;
            const device uchar* srow = scales + size_t(r) * size_t(ns);
            device uint* prow = packed + size_t(r) * size_t(wordsPerRow);
            uint mn = 255u;
            uint mx = 0u;
            for (uint c = 0u; c < ns; c++) {
                const uint v = uint(srow[c]);
                mn = min(mn, v);
                mx = max(mx, v);
            }
            if (mx > mn + 31u || mn == 255u) {
                rowBase[r] = 255u;
                bad[r] = 0u;
                fallback[r] = 1u;
                for (uint w = 0u; w < wordsPerRow; w++) {
                    prow[w] = 0u;
                }
                return;
            }
            rowBase[r] = uchar(mn);
            fallback[r] = 0u;
            for (uint w = 0u; w < wordsPerRow; w++) {
                uint acc = 0u;
                for (uint j = 0u; j < 3u; j++) {
                    const uint s = w * 3u + j;
                    if (s < nsb) {
                        const uint d0 = uint(srow[s * 2u]) - mn;
                        const uint d1 = uint(srow[s * 2u + 1u]) - mn;
                        acc |= (d0 | (d1 << 5)) << (j * 10u);
                    }
                }
                prow[w] = acc;
            }
            uint err = 0u;
            for (uint s = 0u; s < nsb; s++) {
                const uint pair = ink2e_decode_packed5_scale_pair(prow, mn, int(s));
                if ((pair & 0xFFu) != uint(srow[s * 2u])
                    || (pair >> 8) != uint(srow[s * 2u + 1u]))
                {
                    err = 1u;
                    break;
                }
            }
            bad[r] = uchar(err);
            """,
        header: decodeHelper)

    /// Encodes and bit-verifies a batch of NVFP4 `[E, N, NS]` uint8 scale banks in 1 GPU sync/chunk.
    static func encodeBatch(_ banks: [Inkling2QuantizedExpertBank]) -> [Inkling2PackedScales?] {
        var results = [Inkling2PackedScales?](repeating: nil, count: banks.count)
        guard enabled else { return results }
        let chunkSize = 10
        var start = 0
        while start < banks.count {
            let end = min(start + chunkSize, banks.count)
            struct Built {
                let index: Int
                let totalRows: Int
                let packed: MLXArray
                let rowBase: MLXArray
                let badSum: MLXArray
                let fbSum: MLXArray
            }
            var built: [Built] = []
            var toEval: [MLXArray] = []
            for i in start ..< end {
                let bank = banks[i]
                guard bank.format == .nvfp4 else { continue }
                let s = contiguous(bank.scales)
                guard s.ndim == 3, s.dtype == .uint8 else { continue }
                let e = s.dim(0), n = s.dim(1), ns = s.dim(2)
                guard ns >= 6, ns % 2 == 0 else { continue }
                let nsb = ns / 2
                let wordsPerRow = (nsb + 2) / 3
                let totalRows = e * n
                let prm = MLXArray(
                    [UInt32(totalRows), UInt32(ns), UInt32(wordsPerRow), 0, 0, 0, 0, 0], [8])
                let tg = 256
                let grid = ((totalRows + tg - 1) / tg) * tg
                let out = packAndVerifyKernel(
                    [s, prm], grid: (grid, 1, 1), threadGroup: (tg, 1, 1),
                    outputShapes: [[e, n, wordsPerRow], [totalRows], [totalRows], [totalRows]],
                    outputDTypes: [.uint32, .uint8, .uint8, .uint8])
                let badSum = out[2].asType(.uint32).sum()
                let fbSum = out[3].asType(.uint32).sum()
                built.append(
                    Built(
                        index: i, totalRows: totalRows, packed: out[0], rowBase: out[1],
                        badSum: badSum, fbSum: fbSum))
                toEval.append(out[0])
                toEval.append(out[1])
                toEval.append(badSum)
                toEval.append(fbSum)
            }
            if !toEval.isEmpty {
                eval(toEval)
                for b in built {
                    // Require 0 verification mismatches and < 15% fallback rows.
                    if b.badSum.item(UInt32.self) == 0,
                        Int(b.fbSum.item(UInt32.self)) * 100 <= b.totalRows * 15
                    {
                        results[b.index] = Inkling2PackedScales(
                            packed: b.packed, rowBase: b.rowBase)
                    }
                }
            }
            start = end
        }
        return results
    }

    /// Pre-encodes all NVFP4 expert banks in `model` during `prepare()`.
    static func warm(_ model: Inkling2Model) {
        guard enabled else { return }
        var banks: [Inkling2QuantizedExpertBank] = []
        for layer in model.model.layers {
            if let q = layer.mlp.experts.gateUp as? Inkling2QuantizedExpertBank,
                q.format == .nvfp4, q.packedScales == nil
            {
                banks.append(q)
            }
            if let q = layer.mlp.experts.down as? Inkling2QuantizedExpertBank,
                q.format == .nvfp4, q.packedScales == nil
            {
                banks.append(q)
            }
        }
        guard !banks.isEmpty else { return }
        let encoded = encodeBatch(banks)
        for (bank, packed) in zip(banks, encoded) {
            bank.packedScales = packed
        }
    }
}
