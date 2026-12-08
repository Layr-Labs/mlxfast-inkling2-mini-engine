// psc5: lossless 5-bit per-row packed NVFP4 E4M3 block scales. Three superblocks
// (6 x 5-bit deltas) per uint32 cut scale DRAM by a third (96 B vs 144 B per w13 row).
import Foundation
import MLX

/// The psc5 form of an NVFP4 `[E, N, K/16]` uint8 scale bank. A row whose bytes span
/// at most 31 stores `rowBase = min`; a wider row stores `0xFF` and the kernels read
/// its raw bytes instead. `decode` and `prefill` are this model's autotuned choices
/// (`Inkling2HardwareAutotuner`), set in `prepare()` before any serving call.
final class Inkling2PackedScales: @unchecked Sendable {
    /// `[E, N, (K/32 + 2) / 3]` uint32, 10 bits per superblock.
    let packed: MLXArray
    /// `[E * N]` uint8: the row minimum (`<= 127`), or `0xFF` for the raw fallback.
    let rowBase: MLXArray
    /// The decode grouped GEMVs read these scales.
    var decode = false
    /// The prefill grouped GEMMs read these scales.
    var prefill = false

    /// `DARKBLOOM_INKLING2_PACKED_SCALES`: `1` keeps psc5 on every path whose output
    /// bits match without timing it, `0` never builds it; unset leaves it to the race.
    static let forced: Bool? = {
        switch ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PACKED_SCALES"]?
            .lowercased()
        {
        case "1", "true", "on", "yes": return true
        case "0", "false", "off", "no": return false
        default: return nil
        }
    }()

    /// Autotuner hook: each expert launch that may read psc5 reports whether it did,
    /// while a `packedScalesOverride` is bound.
    @TaskLocal static var dispatchProbe: (@Sendable (Bool) -> Void)? = nil

    var byteCount: Int { packed.nbytes + rowBase.nbytes }

    func matches(experts: Int, outputs: Int, inputs: Int) -> Bool {
        packed.shape == [experts, outputs, (inputs / 32 + 2) / 3]
            && rowBase.size == experts * outputs
    }

    private init(packed: MLXArray, rowBase: MLXArray) {
        self.packed = packed
        self.rowBase = rowBase
    }

    /// The scale bytes of superblock `s` (low byte first); `s / 3` by multiply-shift,
    /// exact for every `s < 32768`.
    static let decodeHelper = """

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

    /// One scale byte: byte `hi` (0 or 1) of superblock `sb`.
    static let decodeSingleHelper = """

        inline uint ink2e_decode_packed5_single(
            const device uint* psrow, uint base, uint sb, uint hi) {
            const uint q = (sb * 21846u) >> 16;
            const uint p10 = (psrow[q] >> ((sb - q * 3u) * 10u)) & 0x3FFu;
            return base + ((p10 >> (hi * 5u)) & 31u);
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
            const auto srow = scales + size_t(r) * size_t(ns);
            device uint* prow = packed + size_t(r) * size_t(wordsPerRow);
            uint mn = 255u;
            uint mx = 0u;
            for (uint c = 0u; c < ns; c++) {
                const uint v = uint(srow[c]);
                mn = min(mn, v);
                mx = max(mx, v);
            }
            if (mx > mn + 31u || mn == 255u) {
                rowBase[r] = uchar(255u);
                bad[r] = uchar(0u);
                fallback[r] = uchar(1u);
                for (uint w = 0u; w < wordsPerRow; w++) {
                    prow[w] = 0u;
                }
                return;
            }
            rowBase[r] = uchar(mn);
            fallback[r] = uchar(0u);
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
                const uint lo = ink2e_decode_packed5_single(prow, mn, s, 0u);
                const uint hi = ink2e_decode_packed5_single(prow, mn, s, 1u);
                if ((pair & 0xFFu) != uint(srow[s * 2u]) || (pair >> 8) != uint(srow[s * 2u + 1u])
                    || lo != uint(srow[s * 2u]) || hi != uint(srow[s * 2u + 1u]))
                {
                    err = 1u;
                    break;
                }
            }
            bad[r] = uchar(err);
            """,
        header: decodeHelper + decodeSingleHelper)

    /// Encodes NVFP4 banks on the GPU, decoding every row back to check it, ten per
    /// sync. A bank with a mismatch or more than 15% fallback rows gets nil. With `box`
    /// (inside `MLX.withError`), an MLX error throws before any result is read.
    static func encodeBatch(_ banks: [Inkling2QuantizedExpertBank], box: ErrorBox? = nil) throws
        -> [Inkling2PackedScales?]
    {
        var results = [Inkling2PackedScales?](repeating: nil, count: banks.count)
        guard forced != false else { return results }
        struct Built {
            let index: Int
            let totalRows: Int
            let packed: MLXArray
            let rowBase: MLXArray
            let badSum: MLXArray
            let fallbackSum: MLXArray
        }
        let chunkSize = 10
        var start = 0
        while start < banks.count {
            let end = min(start + chunkSize, banks.count)
            var built: [Built] = []
            for i in start ..< end {
                let bank = banks[i]
                guard bank.format == .nvfp4, bank.scales.ndim == 3, bank.scales.dtype == .uint8
                else { continue }
                let s = contiguous(bank.scales)
                let (e, n, ns) = (s.dim(0), s.dim(1), s.dim(2))
                guard ns >= 6, ns % 2 == 0, ns / 2 < 32768, e * n > 0 else { continue }
                let wordsPerRow = (ns / 2 + 2) / 3
                let totalRows = e * n
                let prm = MLXArray(
                    [UInt32(totalRows), UInt32(ns), UInt32(wordsPerRow), 0, 0, 0, 0, 0], [8])
                let tg = 256
                let out = packAndVerifyKernel(
                    [s, prm], grid: ((totalRows + tg - 1) / tg * tg, 1, 1),
                    threadGroup: (tg, 1, 1),
                    outputShapes: [[e, n, wordsPerRow], [totalRows], [totalRows], [totalRows]],
                    outputDTypes: [.uint32, .uint8, .uint8, .uint8])
                try box?.check()
                guard out.count == 4 else { continue }
                built.append(
                    Built(
                        index: i, totalRows: totalRows, packed: out[0], rowBase: out[1],
                        badSum: out[2].asType(.uint32).sum(),
                        fallbackSum: out[3].asType(.uint32).sum()))
            }
            if !built.isEmpty {
                eval(built.flatMap { [$0.packed, $0.rowBase, $0.badSum, $0.fallbackSum] })
                try box?.check()
                for b in built where b.badSum.size == 1 && b.fallbackSum.size == 1 {
                    let bad = b.badSum.item(UInt32.self)
                    try box?.check()
                    let fallback = b.fallbackSum.item(UInt32.self)
                    try box?.check()
                    guard bad == 0, Int(fallback) * 100 <= b.totalRows * 15 else { continue }
                    results[b.index] = Inkling2PackedScales(packed: b.packed, rowBase: b.rowBase)
                }
            }
            start = end
        }
        return results
    }
}
