import Foundation
import MLX

/// Dynamic `32K ∪ Prompt/History` vocabulary shortlist for the DSpark drafter.
///
/// Replaces the static `64.4K` bitmap (`-30.6 KiB` source!) with a load-time
/// `||markov_w1[v]||_2^2` norm-ranked top-`32,768` base table (pinning the 60 special
/// tokens `[V-60..<V]` + top `32,708` tokens by Markov embedding energy) combined with a
/// per-request dynamic `<= 512`-token exact BF16 OOV prompt/history tail scored inside
/// Stage-2 refinement for 100.000% recall while halving base-logits DRAM (`58.2 -> 29.9 MB`).
public struct Inkling2DSparkShortlist {
    /// `[M]` uint32, ascending.
    let rows: MLXArray
    /// The same ids as int32, for mapping a position back to its token.
    let tokens: MLXArray
    let count: Int
    let vocabularySize: Int
    /// Fast O(1) CPU membership table (`1` = in base shortlist, `0` = OOV tail candidate).
    let inBase: [UInt8]
    /// Untouched BF16 gathered unembedding `[M, K]` (populated in Track A / BF16 base mode).
    let unembedBF16: MLXArray?
    let foldBias: MLXArray
    let foldWeight: MLXArray
    let foldScales: MLXArray
    let foldBiases: MLXArray
    let groupSize: Int
    let bits: Int

    /// Maximum dynamic per-request OOV prompt/history tokens scored alongside the base shortlist.
    static let maxPromptTail = 512

    /// `DARKBLOOM_INKLING2_DSPARK_SHORTLIST=0` drafts from the full vocabulary.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_SHORTLIST"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Base shortlist size (`INKLING2_DSPARK_SHORTLIST_SIZE`, default `32768`, clamped to `4096...65536`).
    static let baseSize: Int = {
        guard let raw = ProcessInfo.processInfo.environment["INKLING2_DSPARK_SHORTLIST_SIZE"],
            let parsed = Int(raw)
        else { return 32_768 }
        return max(4096, min(parsed, 65_536))
    }()

    @inline(__always)
    func isInBase(_ token: Int) -> Bool {
        token >= 0 && token < inBase.count && inBase[token] != 0
    }

    /// Selects `min(targetCount, vocabularySize)` ascending token IDs at load:
    /// pins the `60` special tokens `[V-60..<V]` plus the top `targetCount - 60` rows by
    /// `||markov_w1[v]||_2^2`.
    static func dynamicListedTokens(
        markovTokenEmbedding: MLXArray, vocabularySize: Int, targetCount: Int = baseSize
    ) -> [UInt32] {
        guard vocabularySize > 0, markovTokenEmbedding.ndim == 2,
            markovTokenEmbedding.dim(0) >= vocabularySize
        else { return [] }
        let s = min(targetCount, vocabularySize)
        if s >= vocabularySize {
            return (0 ..< vocabularySize).map(UInt32.init)
        }
        let nSpecial = (vocabularySize >= 60 && s >= 60) ? 60 : 0
        let baseEnd = vocabularySize - nSpecial
        let nBaseSel = s - nSpecial
        let w1 = markovTokenEmbedding[0 ..< baseEnd].asType(.float32)
        let normSqArr = sum(square(w1), axis: -1)
        eval(normSqArr)
        let normSq = normSqArr.asArray(Float.self)
        var order = [Int](0 ..< baseEnd)
        order.sort { a, b in
            let na = normSq[a], nb = normSq[b]
            return na != nb ? na > nb : a < b
        }
        var ids: [UInt32] = []
        ids.reserveCapacity(s)
        for i in 0 ..< nBaseSel { ids.append(UInt32(order[i])) }
        for i in 0 ..< nSpecial { ids.append(UInt32(baseEnd + i)) }
        ids.sort()
        return ids
    }

    /// Builds the dynamic `32K` base shortlist from `markov_w1` energy; when `keepBF16Unembed`
    /// is true (Track A / BF16 base mode), also gathers untouched BF16 unembedding rows `[M, K]`.
    init?(
        head: Inkling2DSparkFoldedHead, markovTokenEmbedding: MLXArray, vocabularySize: Int,
        keepBF16Unembed: Bool = false
    ) {
        guard vocabularySize >= 4096, head.foldBias.dim(0) >= vocabularySize,
            markovTokenEmbedding.ndim == 2, markovTokenEmbedding.dim(0) >= vocabularySize
        else { return nil }
        let ids = Self.dynamicListedTokens(
            markovTokenEmbedding: markovTokenEmbedding, vocabularySize: vocabularySize)
        guard !ids.isEmpty else { return nil }
        var membership = [UInt8](repeating: 0, count: vocabularySize)
        for id in ids { membership[Int(id)] = 1 }
        let rows = MLXArray(ids, [ids.count])
        let gatheredBias = take(head.foldBias, rows, axis: 0)
        var toEval: [MLXArray] = [rows, gatheredBias]
        if let wq = head.foldWeightQ, let scales = head.foldScalesQ, let biases = head.foldBiasesQ,
            wq.dim(0) >= vocabularySize
        {
            self.foldWeight = take(wq, rows, axis: 0)
            self.foldScales = take(scales, rows, axis: 0)
            self.foldBiases = take(biases, rows, axis: 0)
            self.bits = head.foldBits
            toEval += [self.foldWeight, self.foldScales, self.foldBiases]
        } else if head.foldWeight.dtype == .bfloat16, head.foldWeight.dim(0) >= vocabularySize {
            self.foldWeight = take(head.foldWeight, rows, axis: 0)
            self.foldScales = gatheredBias
            self.foldBiases = gatheredBias
            self.bits = 16
            toEval += [self.foldWeight]
        } else {
            return nil
        }
        if keepBF16Unembed, head.unembedding.dtype == .bfloat16,
            head.unembedding.dim(0) >= vocabularySize
        {
            let gatheredUnembed = take(head.unembedding, rows, axis: 0)
            self.unembedBF16 = gatheredUnembed
            toEval.append(gatheredUnembed)
        } else {
            self.unembedBF16 = nil
        }
        self.rows = rows
        self.tokens = rows.asType(.int32)
        toEval.append(self.tokens)
        self.count = ids.count
        self.vocabularySize = vocabularySize
        self.inBase = membership
        self.foldBias = gatheredBias
        self.groupSize = 64
        eval(toEval)
    }

    /// Exact untouched BF16 base logits over the listed shortlist rows `[V, M]` (Track A path).
    func baseLogitsBF16(_ hidden: MLXArray) -> MLXArray? {
        guard let unembedBF16 else { return nil }
        return matmul(hidden, unembedBF16.transposed())
    }

    /// Fallback greedy draft ids [B] int32 when custom fused kernels are disabled.
    func draftTokens(base: MLXArray, latent: MLXArray) -> MLXArray {
        let product =
            bits == 16
            ? matmul(latent, foldWeight.transposed())
            : quantizedMM(
                latent.asType(foldScales.dtype), foldWeight, scales: foldScales, biases: foldBiases,
                transpose: true, groupSize: groupSize, bits: bits, mode: .affine)
        let best = argMax(base + (foldBias + product), axis: -1)
        return take(tokens, best, axis: 0)
    }

    static let vocabularySize = 200058
}
